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

"""OpenAI-compatible streaming/batch stateless code backend and VoiceIntentGate."""

from __future__ import annotations

import codecs
import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rpent.inference.decider import Decider, addressed_to_agent, intent_complete
from rpent.inference.transport import (
    auth_headers,
    build_vision_content,
    chat_completions_url,
    open_url_stream,
    post_chat_completion,
)
from rpent.stateless.contracts import (
    BackendTurnResult,
    StreamChunk,
    TurnImage,
    TurnVideo,
)


def iter_sse_data_events(byte_chunks: Iterable[bytes]) -> Iterator[str]:
    """Decode UTF-8 SSE byte chunks safely across split multibyte boundaries."""
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf, lines = "", []

    def _take(line: str) -> str | None:
        s = line.rstrip("\r")
        if not s:
            if not lines:
                return None
            ev = "\n".join(lines)
            lines.clear()
            return ev
        if s.startswith("data:"):
            v = s[5:]
            lines.append(v[1:] if v.startswith(" ") else v)
        return None

    for raw in byte_chunks:
        buf += dec.decode(raw, final=False)
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if (ev := _take(line)) is not None:
                yield ev
    for line in (buf + dec.decode(b"", final=True)).splitlines():
        if (ev := _take(line)) is not None:
            yield ev
    if lines:
        yield "\n".join(lines)


class ApiStatelessBackend:
    """OpenAI-compatible ``/chat/completions`` backend supporting SSE and batch."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        if not base_url.strip() or not model.strip():
            raise ValueError("base_url and model must be non-empty")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.url, self.model = chat_completions_url(base_url), model
        self.timeout_s, self.temperature = float(timeout_s), float(temperature)
        self.enable_thinking = bool(enable_thinking)
        self.extra_body, self._headers = dict(extra_body or {}), auth_headers(api_key)

    def _payload(
        self,
        sys_p: str,
        usr_t: str,
        imgs: Sequence[TurnImage],
        vids: Sequence[TurnVideo],
        max_t: int,
        stream: bool,
    ) -> dict[str, Any]:
        refs = [i.frame_ref for i in imgs if i.frame_ref]
        raws = [i.png_bytes for i in imgs if not i.frame_ref and i.png_bytes]
        vrefs = [v.video_ref for v in vids if v.video_ref]
        vraws = [v.mp4_bytes for v in vids if not v.video_ref and v.mp4_bytes]
        u_c = build_vision_content(
            usr_t, images=raws, frame_refs=refs, videos=vraws, video_refs=vrefs
        )
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": u_c},
            ],
            "temperature": self.temperature,
            "max_tokens": int(max_t),
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        body.update(self.extra_body)
        return body

    def stream_turn(
        self,
        *,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage] = (),
        videos: Sequence[TurnVideo] = (),
        max_tokens: int = 2048,
        timeout_s: float | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream SSE token deltas from ``/chat/completions``."""
        pl = self._payload(system_prompt, user_text, images, videos, max_tokens, True)
        raw = json.dumps(pl, ensure_ascii=False).encode("utf-8")
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **self._headers,
        }
        req = urllib.request.Request(self.url, data=raw, headers=hdrs, method="POST")
        eff = self.timeout_s if timeout_s is None else float(timeout_s)
        try:
            resp = open_url_stream(req, timeout_s=eff)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"stateless stream HTTP {exc.code}: {detail}") from exc
        headers_t, usage = time.monotonic(), None
        with resp:
            if int(resp.status) != 200:
                raise RuntimeError(f"stateless stream HTTP {resp.status}")
            for event in iter_sse_data_events(iter(lambda: resp.read(1024), b"")):
                if event.strip() == "[DONE]":
                    yield StreamChunk("", True, headers_t, time.monotonic(), usage)
                    return
                try:
                    parsed = json.loads(event)
                except json.JSONDecodeError:
                    continue
                if not isinstance(parsed, Mapping):
                    continue
                if isinstance(parsed.get("usage"), Mapping):
                    usage = dict(parsed["usage"])
                cs = parsed.get("choices")
                if not isinstance(cs, list) or not cs or not isinstance(cs[0], Mapping):
                    continue
                delta = cs[0].get("delta")
                piece = delta.get("content") if isinstance(delta, Mapping) else None
                if isinstance(piece, str) and piece:
                    yield StreamChunk(piece, False, headers_t, time.monotonic())
            yield StreamChunk("", True, headers_t, time.monotonic(), usage)

    def generate_turn(
        self,
        *,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage] = (),
        videos: Sequence[TurnVideo] = (),
        max_tokens: int = 2048,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Execute a non-streaming ``/chat/completions`` turn."""
        body = self._payload(
            system_prompt, user_text, images, videos, max_tokens, False
        )
        eff = self.timeout_s if timeout_s is None else float(timeout_s)
        content, usage = post_chat_completion(
            self.url,
            body,
            headers=self._headers,
            timeout_s=eff,
            label="stateless batch",
        )
        done_t = time.monotonic()
        return BackendTurnResult(content, done_t, done_t, usage)


@dataclass(frozen=True)
class VoiceGateDecision:
    """Result of evaluating a partial full-duplex utterance."""

    trigger: bool
    addressed_p: float
    complete_p: float
    backend: str = ""


class VoiceIntentGate:
    """Gate partial utterances via ``addressed_to_agent`` and ``intent_complete``."""

    def __init__(
        self,
        *,
        decider: Decider,
        addressed_threshold: float = 0.6,
        complete_threshold: float = 0.7,
    ) -> None:
        for k, v in (
            ("addressed_threshold", addressed_threshold),
            ("complete_threshold", complete_threshold),
        ):
            if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                raise ValueError(f"{k} must be in [0, 1]")
        self.decider = decider
        self.addressed_threshold = addressed_threshold
        self.complete_threshold = complete_threshold

    def evaluate(
        self,
        utterance: str,
        *,
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> VoiceGateDecision:
        """Evaluate whether ``utterance`` should trigger a control turn now."""
        if not utterance or not utterance.strip():
            return VoiceGateDecision(False, 0.0, 0.0, "empty")
        a_addr, a_comp = self.decider.decide(
            [addressed_to_agent(), intent_complete()],
            text=utterance,
            images=images,
            frame_refs=frame_refs,
            videos=videos,
            video_refs=video_refs,
            state=state,
        )
        pa = a_addr.probability or 0.0
        pc = a_comp.probability or 0.0
        trig = pa >= self.addressed_threshold and pc >= self.complete_threshold
        return VoiceGateDecision(trig, pa, pc, a_comp.backend or a_addr.backend)
