# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stdlib WebSocket client and Decider adapter for ``vllm-omni`` ``/v1/video/chat/stream``."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import socket
import ssl
import struct
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from rpent.inference.decider import (
    DECIDER_SYSTEM_PROMPT,
    Answer,
    Decider,
    Question,
    build_decider_query_prompt,
    parse_decider_answers,
    validate_questions,
)
from rpent.inference.preupload import is_static_ref_image
from rpent.session import ObservationRing, ObsFrame
from rpent.utils.logging import get_logger

logger = get_logger("inference.omni_stream")

_WS_MAGIC = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_OP_CONT, _OP_TEXT, _OP_CLOSE, _OP_PING, _OP_PONG = 0x0, 0x1, 0x8, 0x9, 0xA


class OmniStreamError(RuntimeError):
    """Raised when the ``vllm-omni`` WebSocket handshake or query fails."""


class _ServerErrorEvent(OmniStreamError):
    """Explicit server ``error`` event or query timeout that must not retry."""


def _recv_http_header(sock: socket.socket) -> bytes:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise OmniStreamError("EOF during WebSocket HTTP upgrade")
        buf.extend(chunk)
        if len(buf) > 65536:
            raise OmniStreamError("WebSocket upgrade response headers too large")
    return bytes(buf)


def _pack_frame(opcode: int, payload: bytes) -> bytes:
    length = len(payload)
    mask = os.urandom(4)
    if length < 126:
        header = bytes([0x80 | opcode, 0x80 | length])
    elif length < 65536:
        header = struct.pack("!BBH", 0x80 | opcode, 0xFE, length)
    else:
        header = struct.pack("!BBQ", 0x80 | opcode, 0xFF, length)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return header + mask + masked


class _OmniWebSocket:
    """Minimal synchronous RFC 6455 text WebSocket connection over stdlib sockets."""

    def __init__(
        self,
        ws_url: str,
        *,
        timeout_s: float = 5.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(ws_url.strip())
        if parsed.scheme not in {"ws", "wss"} or not parsed.hostname:
            raise ValueError(f"invalid omni ws_url: {ws_url!r}")
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((parsed.hostname, port), timeout=timeout_s)
        try:
            raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        sock: socket.socket = (
            ssl.create_default_context().wrap_socket(
                raw_sock, server_hostname=parsed.hostname
            )
            if parsed.scheme == "wss"
            else raw_sock
        )
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected = base64.b64encode(
            hashlib.sha1(key.encode("ascii") + _WS_MAGIC).digest()
        ).decode("ascii")
        host_hdr = (
            f"[{parsed.hostname}]:{port}"
            if ":" in parsed.hostname
            else f"{parsed.hostname}:{port}"
        )
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_hdr}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        for hk, hv in (headers or {}).items():
            req_lines.append(f"{hk}: {hv}")
        sock.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1"))

        head_raw = _recv_http_header(sock)
        hdr_part, _, rest = head_raw.partition(b"\r\n\r\n")
        status_line = hdr_part.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        if " 101 " not in status_line:
            sock.close()
            raise OmniStreamError(f"WebSocket upgrade rejected: {status_line}")
        hdrs = {
            k.strip().lower(): v.strip()
            for line in hdr_part.split(b"\r\n")[1:]
            if b":" in line
            for k, _, v in [line.decode("latin-1", errors="replace").partition(":")]
        }
        if hdrs.get("sec-websocket-accept") != expected:
            sock.close()
            raise OmniStreamError("invalid Sec-WebSocket-Accept header")
        self._sock = sock
        self._rx_buf = bytearray(rest)
        self._tx_lock = threading.Lock()
        self._closed = False

    def _read_bytes(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._rx_buf)))
            if not chunk:
                raise OmniStreamError("unexpected EOF on omni WebSocket")
            self._rx_buf.extend(chunk)
        out = bytes(self._rx_buf[:n])
        del self._rx_buf[:n]
        return out

    def send_text(self, text: str) -> None:
        """Send one masked text frame."""
        frame = _pack_frame(_OP_TEXT, text.encode("utf-8"))
        with self._tx_lock:
            if self._closed:
                raise OmniStreamError("WebSocket is closed")
            self._sock.sendall(frame)

    def recv_text(self, *, timeout_s: float) -> str:
        """Read one complete server text message, auto-replying to control pings."""
        self._sock.settimeout(timeout_s)
        fragments: list[bytes] = []
        while True:
            b0, b1 = self._read_bytes(2)
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            length = b1 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", self._read_bytes(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", self._read_bytes(8))
            mask = self._read_bytes(4) if (b1 & 0x80) else None
            payload = self._read_bytes(length)
            if mask is not None:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))

            if opcode == _OP_PING:
                with self._tx_lock:
                    if not self._closed:
                        self._sock.sendall(_pack_frame(_OP_PONG, payload))
                continue
            if opcode == _OP_PONG:
                continue
            if opcode == _OP_CLOSE:
                raise OmniStreamError("server closed omni WebSocket")
            if opcode in (_OP_TEXT, _OP_CONT):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8")

    def close(self) -> None:
        """Send close frame and close socket."""
        with self._tx_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._sock.sendall(_pack_frame(_OP_CLOSE, b""))
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass


def _extract_observer_frame_bytes(frame: ObsFrame) -> bytes | None:
    """Select one dynamic observer camera frame from ``ObsFrame`` for streaming."""
    cands: list[tuple[dict[str, Any], bytes]] = []
    for idx, img in enumerate(frame.images):
        raw_meta = frame.image_metas[idx] if idx < len(frame.image_metas) else {}
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        cam = str(meta.get("camera") or f"cam_{idx}")
        if is_static_ref_image(cam, meta) or not img:
            continue
        cands.append((meta, img))
    if cands:
        for meta, img in cands:
            if meta.get("observer_primary"):
                return img
        for meta, img in cands:
            if str(meta.get("camera") or "") == "scene_cam":
                return img
        return cands[0][1]

    for clip in frame.videos:
        if clip.frames:
            from PIL import Image

            buf = io.BytesIO()
            Image.fromarray(clip.frames[-1]).save(buf, format="JPEG", quality=85)
            return buf.getvalue()
    return None


class OmniVideoStreamSession:
    """Persistent ``/v1/video/chat/stream`` client streaming frames from ``ObservationRing``."""

    def __init__(
        self,
        ws_url: str,
        *,
        model: str | None = None,
        modalities: Sequence[str] = ("text",),
        system_prompt: str | None = None,
        connect_timeout_s: float = 5.0,
        query_timeout_s: float = 10.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.ws_url = ws_url
        self.model = model
        self.modalities = tuple(str(m) for m in modalities)
        self.system_prompt = system_prompt
        self.connect_timeout_s = float(connect_timeout_s)
        self.query_timeout_s = float(query_timeout_s)
        self.headers = dict(headers) if headers else {}

        self._ws_lock = threading.Lock()
        self._query_lock = threading.Lock()
        self._ws: _OmniWebSocket | None = None
        self._frames_sent = 0
        self._last_frame_sha = ""
        self._last_frame_bytes: bytes | None = None

        self._cond = threading.Condition()
        self._pending_frame: ObsFrame | None = None
        self._unregs: list[Callable[[], None]] = []
        self._attached = False
        self._closed = False
        self._sender_th: threading.Thread | None = None

    @property
    def frames_sent(self) -> int:
        """Return total number of ``video.frame`` packets sent over the session."""
        with self._ws_lock:
            return self._frames_sent

    @property
    def attached(self) -> bool:
        """Whether this session is subscribed to an ``ObservationRing``."""
        with self._cond:
            return self._attached

    @property
    def last_frame_sha(self) -> str:
        """SHA-256 hex digest of the most recently transmitted video frame."""
        with self._ws_lock:
            return self._last_frame_sha

    def _ensure_connected(self) -> _OmniWebSocket:
        with self._ws_lock:
            if self._closed:
                raise OmniStreamError("OmniVideoStreamSession is closed")
            if self._ws is None:
                ws = _OmniWebSocket(
                    self.ws_url,
                    timeout_s=self.connect_timeout_s,
                    headers=self.headers,
                )
                cfg: dict[str, Any] = {
                    "type": "session.config",
                    "modalities": list(self.modalities),
                }
                if self.model:
                    cfg["model"] = self.model
                if self.system_prompt:
                    cfg["system_prompt"] = self.system_prompt
                ws.send_text(json.dumps(cfg))
                self._ws = ws
            return self._ws

    def _reset_ws(self, ws: _OmniWebSocket | None) -> None:
        with self._ws_lock:
            if self._ws is ws and ws is not None:
                self._ws = None
                ws.close()

    def attach(self, ring: ObservationRing) -> Callable[[], None]:
        """Subscribe to ``ring`` and stream latest dynamic frames on a background thread."""
        with self._cond:
            if self._closed:
                return lambda: None
            self._attached = True
            if self._sender_th is None:
                self._sender_th = threading.Thread(
                    target=self._sender_loop,
                    name="rpent-omni-frame-sender",
                    daemon=True,
                )
                self._sender_th.start()
        unreg = ring.add_listener(self._on_ring_frame)
        with self._cond:
            self._unregs.append(unreg)
            if self._pending_frame is None and (nw := ring.newest()) is not None:
                self._pending_frame = nw
                self._cond.notify()
        return unreg

    def _on_ring_frame(self, frame: ObsFrame) -> None:
        with self._cond:
            if not self._closed:
                self._pending_frame = frame
                self._cond.notify()

    def _sender_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending_frame is None and not self._closed:
                    self._cond.wait(timeout=0.5)
                if self._closed:
                    return
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue
            try:
                raw = _extract_observer_frame_bytes(frame)
                if raw:
                    self.push_video_frame(raw)
            except Exception as exc:
                logger.debug("Omni video.frame push failed: %s", exc)

    def push_video_frame(self, image_bytes: bytes) -> None:
        """Send one incremental ``video.frame`` payload over the WebSocket."""
        if not image_bytes:
            return
        digest = hashlib.sha256(image_bytes).hexdigest()
        payload = json.dumps(
            {
                "type": "video.frame",
                "data": base64.b64encode(image_bytes).decode("ascii"),
            }
        )
        ws = self._ensure_connected()
        try:
            ws.send_text(payload)
        except Exception:
            self._reset_ws(ws)
            ws = self._ensure_connected()
            ws.send_text(payload)
        with self._ws_lock:
            self._frames_sent += 1
            self._last_frame_sha = digest
            self._last_frame_bytes = image_bytes

    def push_audio_chunk(self, pcm16_bytes: bytes) -> None:
        """Send one PCM16 16kHz mono ``audio.chunk`` payload over the WebSocket."""
        if not pcm16_bytes:
            return
        payload = json.dumps(
            {
                "type": "audio.chunk",
                "data": base64.b64encode(pcm16_bytes).decode("ascii"),
            }
        )
        ws = self._ensure_connected()
        ws.send_text(payload)

    def query_text(self, prompt: str, *, timeout_s: float | None = None) -> str:
        """Run one ``video.query`` turn over the streamed context and return reply text."""
        eff_to = float(timeout_s) if timeout_s is not None else self.query_timeout_s
        req = json.dumps({"type": "video.query", "text": prompt})
        deadline = time.monotonic() + eff_to
        with self._query_lock:
            for attempt in range(2):
                ws = self._ensure_connected()
                parts: list[str] = []
                try:
                    if attempt > 0:
                        with self._ws_lock:
                            cached = self._last_frame_bytes
                        if cached:
                            ws.send_text(
                                json.dumps(
                                    {
                                        "type": "video.frame",
                                        "data": base64.b64encode(cached).decode(
                                            "ascii"
                                        ),
                                    }
                                )
                            )
                    ws.send_text(req)
                    while True:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise _ServerErrorEvent(
                                f"omni video.query timed out after {eff_to:.1f}s"
                            )
                        ev = json.loads(ws.recv_text(timeout_s=rem))
                        etype = str(ev.get("type") or "")
                        if etype == "response.text.delta":
                            parts.append(str(ev.get("delta") or ev.get("text") or ""))
                        elif etype == "response.text.done":
                            final = ev.get("text")
                            if isinstance(final, str) and final:
                                return final
                            return "".join(parts)
                        elif etype in ("response.done", "done"):
                            return "".join(parts)
                        elif etype == "session.done":
                            if parts:
                                return "".join(parts)
                            raise OmniStreamError(
                                "omni session closed after idle timeout"
                            )
                        elif etype == "error":
                            raise _ServerErrorEvent(
                                str(ev.get("message") or ev.get("error") or ev)
                            )
                except _ServerErrorEvent:
                    raise
                except (OmniStreamError, OSError):
                    self._reset_ws(ws)
                    if attempt == 0 and not parts and time.monotonic() < deadline:
                        continue
                    raise
        raise OmniStreamError("omni video.query failed after reconnect")

    def close(self) -> None:
        """Detach ring listeners, stop background sender, and close the WebSocket."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            unregs = list(self._unregs)
            self._unregs.clear()
            self._cond.notify_all()
        for unreg in unregs:
            try:
                unreg()
            except Exception:
                pass
        if self._sender_th is not None and self._sender_th.is_alive():
            self._sender_th.join(timeout=2.0)
        with self._ws_lock:
            ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.send_text(json.dumps({"type": "video.done"}))
            except Exception:
                pass
            ws.close()


class OmniStreamDecider(Decider):
    """``Decider`` backed by a live streaming ``OmniVideoStreamSession``."""

    streams_live_video = True

    def __init__(
        self,
        session: OmniVideoStreamSession,
        *,
        borrow_session: bool = False,
        timeout_s: float = 10.0,
    ) -> None:
        self._session = session
        self._borrow = borrow_session
        self.timeout_s = float(timeout_s)
        name = session.model or "vllm-omni"
        self._backend = f"omni:{name}"

    def decide(
        self,
        questions: Sequence[Question],
        *,
        text: str = "",
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> list[Answer]:
        """Evaluate ``questions`` against frames streamed into ``vllm-omni``."""
        del frame_refs, videos, video_refs
        validate_questions(questions)
        t0 = time.perf_counter()
        if images:
            latest = images[-1]
            if not self._session.attached:
                if hashlib.sha256(latest).hexdigest() != self._session.last_frame_sha:
                    self._session.push_video_frame(latest)
            elif self._session.frames_sent == 0:
                self._session.push_video_frame(latest)
        prompt = build_decider_query_prompt(questions, text=text, state=state)
        if not self._session.system_prompt:
            prompt = f"{DECIDER_SYSTEM_PROMPT}\n{prompt}"
        raw_reply = self._session.query_text(prompt, timeout_s=self.timeout_s)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return parse_decider_answers(questions, raw_reply, ms, self._backend)

    def close(self) -> None:
        """Close the underlying stream session when owned by this decider."""
        if not self._borrow:
            self._session.close()


__all__ = [
    "OmniStreamDecider",
    "OmniStreamError",
    "OmniVideoStreamSession",
]
