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

"""Unit tests for native ``vllm-omni`` WebSocket video streaming and decider integration."""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.cli.policy import planner_policy
from rpent.dashboard.events import NullDashboardEventSink
from rpent.inference import (
    InferenceConfig,
    OmniStreamDecider,
    OmniVideoStreamSession,
    VideoPreUploader,
    build_inference_context,
    needs_replan,
    step_done,
)
from rpent.inference import preupload as preupload_mod
from rpent.session import EnvState, ObservationRing, ObsFrame, VideoClip
from rpent.stateless import ApiStatelessBackend, SilkyLoopConfig, StatelessCodeLoop
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

_WS_MAGIC = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_send(conn: socket.socket, opcode: int, payload: bytes) -> None:
    n = len(payload)
    if n < 126:
        hdr = bytes([0x80 | opcode, n])
    elif n < 65536:
        hdr = struct.pack("!BBH", 0x80 | opcode, 126, n)
    else:
        hdr = struct.pack("!BBQ", 0x80 | opcode, 127, n)
    conn.sendall(hdr + payload)


def _ws_recv(conn: socket.socket, buf: bytearray) -> tuple[int, bytes]:
    def _read(k: int) -> bytes:
        while len(buf) < k:
            chunk = conn.recv(max(4096, k - len(buf)))
            if not chunk:
                raise EOFError("eof")
            buf.extend(chunk)
        out = bytes(buf[:k])
        del buf[:k]
        return out

    b0, b1 = _read(2)
    op = b0 & 0x0F
    length = b1 & 0x7F
    if length == 126:
        (length,) = struct.unpack("!H", _read(2))
    elif length == 127:
        (length,) = struct.unpack("!Q", _read(8))
    mask = _read(4) if (b1 & 0x80) else None
    data = _read(length)
    if mask is not None:
        data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
    return op, data


class _OmniTestServer:
    def __init__(
        self, *, reply_prob: float = 0.05, idle_close_once: bool = False
    ) -> None:
        self.events: list[dict[str, Any]] = []
        self.conn_events: list[list[dict[str, Any]]] = []
        self.conn_count = 0
        self.pongs: list[bytes] = []
        self.reply_prob = reply_prob
        self.idle_close_once = idle_close_once
        self._lock = threading.Lock()
        self._srv: ThreadingHTTPServer | None = None
        self.port = 0

    def start(self) -> _OmniTestServer:
        parent = self

        class _H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None:
                return

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/v1/video/chat/stream":
                    key = self.headers.get("Sec-WebSocket-Key", "")
                    acc = base64.b64encode(
                        hashlib.sha1(key.encode("ascii") + _WS_MAGIC).digest()
                    ).decode("ascii")
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", acc)
                    self.end_headers()
                    conn = self.connection
                    conn.settimeout(5.0)
                    rx_buf = bytearray()
                    with parent._lock:
                        parent.conn_count += 1
                        conn_idx = parent.conn_count
                        cur_events: list[dict[str, Any]] = []
                        parent.conn_events.append(cur_events)
                    try:
                        while True:
                            op, raw = _ws_recv(conn, rx_buf)
                            if op == 0x8:
                                break
                            if op == 0xA:
                                with parent._lock:
                                    parent.pongs.append(raw)
                                continue
                            if op != 0x1:
                                continue
                            ev = json.loads(raw.decode("utf-8"))
                            with parent._lock:
                                parent.events.append(ev)
                                cur_events.append(ev)
                            if (
                                parent.idle_close_once
                                and conn_idx == 1
                                and ev.get("type") == "video.frame"
                            ):
                                _ws_send(
                                    conn,
                                    0x1,
                                    json.dumps({"type": "session.done"}).encode(),
                                )
                                break
                            if ev.get("type") == "video.query":
                                _ws_send(conn, 0x9, b"hb")
                                _ws_send(
                                    conn,
                                    0x1,
                                    json.dumps({"type": "response.start"}).encode(),
                                )
                                req_obj = json.loads(ev["text"].splitlines()[-1])
                                ans = [
                                    (
                                        {"name": q["name"], "score": 0.0}
                                        if q.get("kind") == "score"
                                        else {
                                            "name": q["name"],
                                            "probability": parent.reply_prob,
                                        }
                                    )
                                    for q in req_obj["questions"]
                                ]
                                full = json.dumps({"answers": ans})
                                _ws_send(
                                    conn,
                                    0x1,
                                    json.dumps(
                                        {
                                            "type": "response.text.delta",
                                            "delta": full[:8],
                                        }
                                    ).encode(),
                                )
                                _ws_send(
                                    conn,
                                    0x1,
                                    json.dumps(
                                        {"type": "response.text.done", "text": full}
                                    ).encode(),
                                )
                            elif ev.get("type") == "video.done":
                                break
                    except (EOFError, OSError):
                        pass
                    return

                if self.path == "/v1/ruainfer/manifest":
                    base = f"http://127.0.0.1:{parent.port}"
                    self._send_json(
                        200,
                        {
                            "protocol_version": "1.0",
                            "roles": {
                                "planner": {
                                    "url": f"{base}/v1",
                                    "protocol": "openai_http",
                                    "model_id": "planner-m",
                                },
                                "observer": {
                                    "url": f"{base}/v1",
                                    "protocol": "omni_stream",
                                    "ws_url": "/v1/video/chat/stream",
                                    "model_id": "qwen2.5-omni-7b",
                                    "capabilities": ["video_stream"],
                                },
                            },
                        },
                    )
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if self.path == "/v1/ruainfer/media":
                    self._send_json(200, {"url": "http://127.0.0.1/media/staged.png"})
                elif self.path == "/v1/ruainfer/evict":
                    self._send_json(200, {"ok": True})
                elif self.path.endswith("/chat/completions"):
                    code = "robo.act(step=1)\nrobo.finish(status='success', summary='ok')\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in (
                        {
                            "choices": [
                                {"delta": {"content": code}, "finish_reason": None}
                            ]
                        },
                        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    ):
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self._send_json(404, {"error": "not found"})

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.port = self._srv.server_port
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()


def test_discovery_parses_omni_stream_and_config_ws_url() -> None:
    cfg = InferenceConfig.from_args(
        {
            "observer_ws_url": "ws://127.0.0.1:9999/v1/video/chat/stream",
            "observer_model": "omni-7b",
        }
    )
    assert cfg.observer is not None
    assert cfg.observer.protocol == "omni_stream"
    assert cfg.observer.ws_stream_url == "ws://127.0.0.1:9999/v1/video/chat/stream"

    srv = _OmniTestServer().start()
    try:
        ctx = build_inference_context(
            InferenceConfig(ruainfer_url=f"http://127.0.0.1:{srv.port}")
        )
        assert ctx.observer is not None and ctx.observer.protocol == "omni_stream"
        assert (
            ctx.observer.ws_stream_url
            == f"ws://127.0.0.1:{srv.port}/v1/video/chat/stream"
        )
        sess = ctx.build_omni_stream_session()
        assert sess is not None and sess.model == "qwen2.5-omni-7b"
        sess.close()
        ctx.close()
    finally:
        srv.stop()


def test_omni_session_ring_streams_dynamic_primary_and_skips_mp4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv = _OmniTestServer(reply_prob=0.12).start()
    mp4_calls = 0

    def _forbid_mp4(*_: Any, **__: Any) -> bytes:
        nonlocal mp4_calls
        mp4_calls += 1
        raise AssertionError(
            "encode_clip_mp4 should not run when omni_stream is active"
        )

    monkeypatch.setattr(preupload_mod, "encode_clip_mp4", _forbid_mp4)
    try:
        ws_url = f"ws://127.0.0.1:{srv.port}/v1/video/chat/stream"
        ring = ObservationRing(size=4)
        sess = OmniVideoStreamSession(ws_url, model="omni-test", modalities=("text",))
        unreg = sess.attach(ring)
        uploader = VideoPreUploader(encode_observer_clips=False)
        unreg_up = uploader.attach(ring)
        clip = VideoClip(
            camera="scene_cam",
            mp4_bytes=b"",
            fps=4,
            num_frames=4,
            frames=(np.zeros((16, 16, 3), np.uint8),),
        )
        frame = ObsFrame(
            t=0.1,
            images=(b"TARGET_PNG", b"CANVAS_BYTES", b"SCENE_PRIMARY_BYTES"),
            image_metas=(
                {"camera": "target", "static": True},
                {"camera": "canvas_cam"},
                {"camera": "scene_cam", "observer_primary": True},
            ),
            videos=(clip,),
            changed=True,
        )
        ring.push(frame, apply_gate=False)
        deadline = time.monotonic() + 2.0
        while sess.frames_sent < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sess.frames_sent == 1

        sess.push_audio_chunk(b"\x01\x00\x02\x00")
        dec = OmniStreamDecider(sess, borrow_session=True, timeout_s=3.0)
        assert dec.streams_live_video is True
        ans = dec.decide([needs_replan()], text="move smoothly")
        assert len(ans) == 1 and ans[0].probability == pytest.approx(0.12)
        assert ans[0].backend == "omni:omni-test"
        assert mp4_calls == 0

        unreg()
        unreg_up()
        dec.close()
        sess.close()
        uploader.close()

        types = [ev["type"] for ev in srv.events]
        assert types[0] == "session.config"
        assert "video.frame" in types and "audio.chunk" in types
        vframes = [ev for ev in srv.events if ev["type"] == "video.frame"]
        assert base64.b64decode(vframes[0]["data"]) == b"SCENE_PRIMARY_BYTES"
        assert srv.pongs == [b"hb"]
    finally:
        srv.stop()


class _MiniSimToolkit(Toolkit):
    def __init__(self, state_dir: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(state_dir),
            memory=None,
            action_model_available=False,
        )
        self.ring = ObservationRing(size=4)
        self.ring.push(
            ObsFrame(
                t=0.0,
                images=(b"PNG_SCENE",),
                image_metas=({"camera": "scene_cam", "observer_primary": True},),
                videos=(
                    VideoClip(
                        camera="scene_cam",
                        mp4_bytes=b"",
                        fps=4,
                        num_frames=4,
                        frames=(np.zeros((16, 16, 3), np.uint8),),
                    ),
                ),
            ),
            apply_gate=False,
        )
        self.add_tool(self.act)
        self.add_tool(self.finish, replace=True)

    @property
    def observation_ring(self) -> ObservationRing:
        return self.ring

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        del command, elapsed_s
        return ToolResult(data=result)

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        return [{"camera": "scene_cam", "observer_primary": True}], [b"PNG_SCENE"]

    @tool
    def act(self, step: int) -> ToolResult:
        """Perform one test step."""
        self.ring.push(
            ObsFrame(
                t=float(step),
                images=(b"PNG_ACT",),
                image_metas=({"camera": "scene_cam", "observer_primary": True},),
            ),
            apply_gate=False,
        )
        return ToolResult(data={"result": {"status": "completed", "step": step}})

    @tool(readonly=True)
    def finish(self, status: str, summary: str) -> ToolResult:
        """Complete task."""
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish",
            }
        )


def test_stateless_code_loop_uses_omni_stream_without_mp4_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    srv = _OmniTestServer(reply_prob=0.02).start()
    monkeypatch.setattr(
        preupload_mod,
        "encode_clip_mp4",
        lambda *_, **__: (_ for _ in ()).throw(AssertionError("unexpected MP4 encode")),
    )
    try:
        ctx = build_inference_context(
            InferenceConfig(ruainfer_url=f"http://127.0.0.1:{srv.port}")
        )
        loop = StatelessCodeLoop(
            backend=ApiStatelessBackend(
                base_url=f"http://127.0.0.1:{srv.port}/v1", model="planner-m"
            ),
            output_dir=tmp_path,
            config=SilkyLoopConfig(max_turns=1, enable_observer=True),
            inference_ctx=ctx,
            owns_inference_ctx=True,
        )
        import argparse

        args = argparse.Namespace(
            planner="stateless",
            policy_mode="code",
            no_am=True,
            code_timeout_s=10.0,
            code_max_calls=10,
            no_images=False,
        )
        tk = _MiniSimToolkit(tmp_path / "tk")
        with planner_policy(tk, args, tmp_path / "pol", {}) as (policy, _):
            res = loop.solve(
                system_prompt="sys",
                user_message="run act and finish",
                toolkit=policy,
                max_turns=1,
            )
        loop.close()
        assert res.stop_reason == "finish"
        types = {ev["type"] for ev in srv.events}
        assert {"session.config", "video.frame", "video.done"} <= types
        assert any(q.name == "step_done" for q in (step_done("x"),))
    finally:
        srv.stop()


def test_omni_stream_recovers_from_idle_session_done() -> None:
    srv = _OmniTestServer(reply_prob=0.09, idle_close_once=True).start()
    try:
        ws_url = f"ws://127.0.0.1:{srv.port}/v1/video/chat/stream"
        sess = OmniVideoStreamSession(ws_url, model="omni-test", modalities=("text",))
        sess.push_video_frame(b"FRAME_1")
        time.sleep(0.05)
        dec = OmniStreamDecider(sess, borrow_session=False, timeout_s=3.0)
        ans = dec.decide([needs_replan()], text="after idle close")
        dec.close()
        assert srv.conn_count == 2
        assert [e["type"] for e in srv.conn_events[1][:3]] == [
            "session.config",
            "video.frame",
            "video.query",
        ]
        assert len(ans) == 1 and ans[0].probability == pytest.approx(0.09)
    finally:
        srv.stop()


def test_preupload_bounds_dynamic_sha_cache_and_tags_static_meta() -> None:
    uploads: list[tuple[str, str, dict[str, Any] | None]] = []

    class _FakeInf:
        supports_media_upload = True

        def put_media(
            self,
            media_id: str,
            raw_bytes: bytes,
            *,
            media_type: str = "video/mp4",
            camera: str = "primary",
            meta: dict[str, Any] | None = None,
            timeout_s: float = 5.0,
        ) -> str:
            del raw_bytes, media_type, timeout_s
            uploads.append((media_id, camera, dict(meta) if meta else None))
            return f"ruainfer://media/{media_id}"

    uploader = VideoPreUploader(
        inference_ctx=_FakeInf(),  # type: ignore[arg-type]
        encode_observer_clips=False,
    )
    target_bytes = b"TARGET_STATIC_BYTES"
    dyn0_bytes = b"DYN_FRAME_0"
    for i in range(40):
        dyn = dyn0_bytes if i == 0 else f"DYN_FRAME_{i}".encode()
        frame = ObsFrame(
            t=float(i),
            images=(target_bytes, dyn),
            image_metas=({"camera": "target"}, {"camera": "scene_cam"}),
        )
        uploader.resolve_planner_images(frame, wait_timeout_s=2.0)

    target_uploads = [u for u in uploads if u[1] == "target"]
    assert len(target_uploads) == 1
    assert target_uploads[0][2] == {"camera": "target", "static": True}

    revisit = ObsFrame(
        t=99.0,
        images=(target_bytes, dyn0_bytes),
        image_metas=({"camera": "target"}, {"camera": "scene_cam"}),
    )
    uploader.resolve_planner_images(revisit, wait_timeout_s=2.0)
    assert len([u for u in uploads if u[1] == "target"]) == 1
    assert len([u for u in uploads if u[1] == "scene_cam"]) == 41
    uploader.close()
