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

"""Full-duplex incremental ``python(code=...)`` SSE streaming backend for Lento V3.

Preserves byte-for-byte wire compatibility with ``ApiStatelessBackend`` while
parsing streamed tool-call JSON (or Qwen XML ``<tool_call>``) incrementally,
coalescing pure-Python setup statements into ``robo.*`` boundaries, dispatching
complete statements into ``DuplexTurnExecutor`` during generation, and aborting
the SSE socket on exceptions, interrupts, or finish.
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.planner.base import REASONING_EFFORTS
from rpent.planner.capabilities import ModelRequestOverrides
from rpent.stateless.backends import _image_media_type, _parse_context_length_error
from rpent.stateless.contracts import (
    DEFAULT_MAX_INPUT_TOKENS,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    BackendTurnResult,
    TurnImage,
    check_input_budget,
)
from rpent.stateless.duplex_executor import DuplexExecutionResult, DuplexTurnExecutor
from rpent.stateless.duplex_pipeline import (
    InterTurnSpeculator,
    SpeculativeTurnHandle,
    StreamDoneCallback,
)
from rpent.utils.logging import get_logger
from rpent.utils.streaming import (
    IncrementalJsonCodeDecoder,
    IncrementalStatementParser,
    ParsedStatement,
    StatementCoalescer,
)
from rpent.utils.telemetry import ActionTiming, SessionClock

if TYPE_CHECKING:
    from rpent.inference.discovery import InferenceContext
    from rpent.inference.registry import RoleEndpointConfig

logger = get_logger("stateless.duplex_stream")

__all__ = [
    "DuplexExecutionResult",
    "DuplexTurnExecutor",
    "InterTurnSpeculator",
    "SpeculativeTurnHandle",
    "StreamingApiStatelessBackend",
    "normalize_chat_url",
]


class StreamingApiStatelessBackend:
    """SSE full-duplex backend compatible with ``StatelessCodeLoop`` and Lento V3."""

    transport_name = "api"

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        api_key: str | None = None,
        planner_endpoint: RoleEndpointConfig | None = None,
        inference_context: InferenceContext | None = None,
        max_tokens: int = 8192,
        reasoning_effort: str = "none",
        tool_choice: str | None = None,
        model_overrides: ModelRequestOverrides | None = None,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        no_images: bool = False,
        timeout_s: float = 600.0,
        output_dir: str | Path | None = None,
        coalesce_pure_python: bool = True,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if max_tokens < 1 or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("max_tokens and timeout_s must be positive")
        if tool_choice is not None and tool_choice not in {
            "auto",
            "required",
            "python",
        }:
            raise ValueError(
                f"unsupported tool_choice {tool_choice!r}; expected 'auto', 'required', or 'python'"
            )
        self.url = normalize_chat_url(base_url)
        parts = urllib.parse.urlsplit(self.url)
        self._scheme = parts.scheme or "http"
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if self._scheme == "https" else 80)
        self._path = parts.path + (f"?{parts.query}" if parts.query else "")
        self.model_name = model_name
        self.api_key = api_key
        self.planner_endpoint = planner_endpoint
        self._inference_context = inference_context
        self._session_id: str | None = None
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.tool_choice = tool_choice
        self.model_overrides = model_overrides
        self.max_input_tokens = max_input_tokens
        self.no_images = no_images
        self.timeout_s = float(timeout_s)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.coalesce_pure_python = coalesce_pure_python

        self._headers = _build_auth_headers(api_key)
        self._conn_lock = threading.Lock()
        self._active_conns: set[http.client.HTTPConnection] = set()
        self._active_aborts: set[threading.Event] = set()
        self._cancel_event = threading.Event()
        self._closed = False

    def attach_capture(self, state: Any, conversation_id: str) -> None:
        del state, conversation_id

    def set_session_id(self, session_id: str | None) -> None:
        self._session_id = session_id

    def cancel(self) -> None:
        self._cancel_event.set()
        self.cancel_turn()

    def cancel_turn(self) -> bool:
        with self._conn_lock:
            aborts = list(self._active_aborts)
            conns = list(self._active_conns)
        fired = False
        for abort in aborts:
            if not abort.is_set():
                abort.set()
                fired = True
        for conn in conns:
            self._close_conn(conn)
        return fired

    def close(self) -> None:
        self._closed = True
        self.cancel()

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Standard non-executing streaming fallback satisfying ``StatelessBackend``."""
        result, _ = self.submit_and_execute_turn(
            turn=turn,
            next_cell_index=next_cell_index,
            system_prompt=system_prompt,
            user_text=user_text,
            images=images,
            timeout_s=timeout_s,
            executor=None,
            clock=SessionClock(),
            timings=[],
            frame_t=0.0,
        )
        return result

    def start_speculative_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        clock: SessionClock,
        frame_t: float,
        timeout_s: float | None = None,
        snapshot_obs_id: str | None = None,
        snapshot_calls_count: int = 0,
        snapshot_alert_count: int = 0,
    ) -> SpeculativeTurnHandle:
        """Start streaming Turn ``k+1`` in buffer-only mode until explicitly committed."""
        handle = SpeculativeTurnHandle(
            backend=self,
            turn=turn,
            next_cell_index=next_cell_index,
            system_prompt=system_prompt,
            user_text=user_text,
            images=list(images),
            clock=clock,
            frame_t=frame_t,
            timeout_s=self.timeout_s if timeout_s is None else float(timeout_s),
            snapshot_obs_id=snapshot_obs_id,
            snapshot_calls_count=snapshot_calls_count,
            snapshot_alert_count=snapshot_alert_count,
        )
        handle.start()
        return handle

    def submit_and_execute_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
        executor: DuplexTurnExecutor | None = None,
        clock: SessionClock | None = None,
        timings: list[ActionTiming] | None = None,
        frame_t: float = 0.0,
        on_stream_done: StreamDoneCallback | None = None,
    ) -> tuple[BackendTurnResult, DuplexExecutionResult | None]:
        """Stream one turn, dispatching complete Python statements live to ``executor``."""
        if self._closed or self._cancel_event.is_set():
            return (
                BackendTurnResult(code=None, status="cancelled", error="cancelled"),
                None,
            )
        check_input_budget(
            self.max_input_tokens,
            system_prompt,
            user_text,
            *(img.label for img in images if not self.no_images),
        )
        active_clock = clock or SessionClock()
        active_timings = timings if timings is not None else []
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        abort_ev = threading.Event()
        req_t = active_clock.now()
        if executor is not None:
            executor.begin_turn(
                turn=turn,
                frame_t=frame_t,
                req_t=req_t,
                abort_event=abort_ev,
                clock=active_clock,
            )

        def _dispatch_live(st: ParsedStatement, tm: ActionTiming) -> None:
            if executor is not None:
                active_timings.append(tm)
                executor.submit(st, tm)

        outcome = self._stream_sse_turn(
            turn=turn,
            next_cell_index=next_cell_index,
            system_prompt=system_prompt,
            user_text=user_text,
            images=images,
            timeout_s=eff_timeout,
            clock=active_clock,
            frame_t=frame_t,
            req_t=req_t,
            abort_ev=abort_ev,
            dispatch_fn=_dispatch_live,
            on_stream_done=on_stream_done,
        )
        duplex_exec = (
            executor.finish_turn(
                stream_done_t=outcome.stream_done_t,
                first_token_t=outcome.first_token_t,
                coalesced_count=outcome.coalesced_count,
                stream_aborted=outcome.stream_aborted,
            )
            if executor is not None
            else None
        )
        return _finalize_turn_result(outcome, duplex_exec=duplex_exec), duplex_exec

    def _stream_sse_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float,
        clock: SessionClock,
        frame_t: float,
        req_t: float,
        abort_ev: threading.Event,
        dispatch_fn: Callable[[ParsedStatement, ActionTiming], None],
        on_conn: Callable[[http.client.HTTPConnection], None] | None = None,
        on_stream_done: StreamDoneCallback | None = None,
    ) -> _StreamOutcome:
        started_mono = time.monotonic()
        body_bytes = json.dumps(
            self._build_body(system_prompt, user_text, images)
        ).encode("utf-8")
        headers = {**self._headers, "Connection": "close"}

        st = _SseParseState(
            turn=turn,
            frame_t=frame_t,
            req_t=req_t,
            coalescer=StatementCoalescer() if self.coalesce_pure_python else None,
        )
        status, error_text, retryable, stream_aborted = "completed", None, False, False
        error_meta: dict[str, Any] = {}
        conn: http.client.HTTPConnection | None = None
        with self._conn_lock:
            self._active_aborts.add(abort_ev)
        try:
            if abort_ev.is_set() or self._cancel_event.is_set():
                status, error_text, stream_aborted = "cancelled", "cancelled", True
                resp = None
            else:
                conn, resp = self._open_response(
                    body_bytes, headers, timeout_s, abort_ev, on_conn
                )
                if resp is None:
                    status, error_text, stream_aborted = "cancelled", "cancelled", True
            if resp is not None and resp.status >= 400:
                detail = resp.read().decode("utf-8", errors="replace")[:800]
                self._close_conn(conn)
                overflow = _parse_context_length_error(detail)
                status, error_text = "error", f"HTTP {resp.status}: {detail}"
                retryable = overflow is None and resp.status in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }
                if overflow is not None:
                    error_meta.update(overflow)
            elif resp is not None:
                stream_aborted = self._consume_sse(
                    resp, conn, st, clock, abort_ev, dispatch_fn
                )
            stream_done_t = clock.now()
            if status == "completed" and not stream_aborted and not abort_ev.is_set():
                st.flush(stream_done_t, abort_ev, self._cancel_event, dispatch_fn)
        except Exception as exc:
            stream_done_t = clock.now()
            if self._cancel_event.is_set():
                status, error_text, stream_aborted = "cancelled", "cancelled", True
            elif abort_ev.is_set():
                stream_aborted = True
            else:
                status, error_text = "error", f"{type(exc).__name__}: {exc}"
                retryable = isinstance(
                    exc,
                    (TimeoutError, ConnectionError, OSError, http.client.HTTPException),
                )
        finally:
            if conn is not None:
                self._close_conn(conn)
            with self._conn_lock:
                self._active_aborts.discard(abort_ev)

        code = _resolve_final_code(st.raw_args_parts, st.dispatched_sources)
        if status == "completed" and (
            self._cancel_event.is_set() or (stream_aborted and code is None)
        ):
            status, error_text = "cancelled", "cancelled"
        if status == "completed" and code is None:
            status = "no_code"
            if st.finish_reason == "length":
                error_text = "model response truncated (finish_reason=length)"
                error_meta["no_code_reason"] = "response_truncated"
            else:
                error_text = (
                    f"expected python tool call; got tool={st.tool_name!r}, "
                    f"finish_reason={st.finish_reason!r}"
                )
        if on_stream_done is not None:
            try:
                on_stream_done(code, status, stream_aborted, stream_done_t)
            except Exception:
                logger.debug("on_stream_done callback failed", exc_info=True)
        return _StreamOutcome(
            turn=turn,
            next_cell_index=next_cell_index,
            code=code,
            tool_call_id=st.tool_call_id,
            input_tokens=st.input_tokens,
            cached_input_tokens=st.cached_input_tokens,
            output_tokens=st.output_tokens,
            status=status,
            error=error_text,
            retryable=retryable,
            assistant_text="".join(st.prose_parts).strip() or None,
            elapsed_s=round(time.monotonic() - started_mono, 4),
            metadata=error_meta,
            stream_done_t=stream_done_t,
            first_token_t=st.first_token_t,
            coalesced_count=st.coalescer.coalesced_count if st.coalescer else 0,
            stream_aborted=stream_aborted,
        )

    def _open_response(
        self,
        body_bytes: bytes,
        headers: dict[str, str],
        timeout_s: float,
        abort_ev: threading.Event,
        on_conn: Callable[[http.client.HTTPConnection], None] | None,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse | None]:
        cls = (
            http.client.HTTPSConnection
            if self._scheme == "https"
            else http.client.HTTPConnection
        )
        conn = cls(self._host, self._port, timeout=max(1.0, timeout_s))
        with self._conn_lock:
            self._active_conns.add(conn)
        if on_conn is not None:
            on_conn(conn)
        try:
            conn.request("POST", self._path, body=body_bytes, headers=headers)
            return conn, conn.getresponse()
        except (http.client.HTTPException, OSError):
            self._close_conn(conn)
            if abort_ev.is_set() or self._cancel_event.is_set():
                return conn, None
            raise

    def _consume_sse(
        self,
        resp: http.client.HTTPResponse,
        conn: http.client.HTTPConnection | None,
        st: _SseParseState,
        clock: SessionClock,
        abort_ev: threading.Event,
        dispatch_fn: Callable[[ParsedStatement, ActionTiming], None],
    ) -> bool:
        headers_t = clock.from_mono(time.monotonic())
        while True:
            if abort_ev.is_set() or self._cancel_event.is_set():
                return True
            try:
                raw = resp.readline()
            except (http.client.HTTPException, OSError):
                if conn is not None:
                    self._close_conn(conn)
                if abort_ev.is_set() or self._cancel_event.is_set():
                    return True
                raise
            if not raw:
                return False
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return False
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            st.ingest(
                obj, clock.now(), headers_t, abort_ev, self._cancel_event, dispatch_fn
            )

    def _build_body(
        self, system_prompt: str, user_text: str, images: Sequence[TurnImage]
    ) -> dict[str, Any]:
        """Build an OpenAI ``/v1/chat/completions`` payload matching ``ApiStatelessBackend``."""
        if images and not self.no_images:
            user_content: Any = [{"type": "text", "text": user_text}]
            for img in images:
                if img.label:
                    user_content.append({"type": "text", "text": img.label})
                mime = _image_media_type(img.png_bytes)
                url = f"data:{mime};base64," + base64.b64encode(img.png_bytes).decode(
                    "ascii"
                )
                user_content.append({"type": "image_url", "image_url": {"url": url}})
        else:
            user_content = user_text

        tc_mode = self.tool_choice or (
            "auto" if "qwen" in self.model_name.lower() else "python"
        )
        tool_choice: Any = (
            tc_mode
            if tc_mode in {"auto", "required"}
            else {"type": "function", "function": {"name": PYTHON_TOOL_NAME}}
        )
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": PYTHON_TOOL_NAME,
                        "description": PYTHON_TOOL_DESCRIPTION,
                        "parameters": dict(PYTHON_TOOL_SCHEMA),
                    },
                }
            ],
            "tool_choice": tool_choice,
            "parallel_tool_calls": False,
            "max_tokens": int(self.max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        ov = self.model_overrides
        extra = dict(ov.extra_body) if ov is not None and ov.extra_body else {}
        if "qwen" in self.model_name.lower() and "chat_template_kwargs" not in extra:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        body.update(extra)
        if ov is not None:
            for key in (
                "temperature",
                "top_p",
                "presence_penalty",
                "seed",
                "parallel_tool_calls",
            ):
                if (val := getattr(ov, key)) is not None:
                    body[key] = val
        return body

    def _close_conn(self, target: http.client.HTTPConnection) -> None:
        with self._conn_lock:
            self._active_conns.discard(target)
        try:
            target.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Internal SSE parsing state and pure helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StreamOutcome:
    turn: int
    next_cell_index: int
    code: str | None
    tool_call_id: str | None
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    status: str
    error: str | None
    retryable: bool
    assistant_text: str | None
    elapsed_s: float
    metadata: dict[str, Any]
    stream_done_t: float
    first_token_t: float | None
    coalesced_count: int
    stream_aborted: bool


class _SseParseState:
    def __init__(
        self,
        *,
        turn: int,
        frame_t: float,
        req_t: float,
        coalescer: StatementCoalescer | None,
    ) -> None:
        self.turn, self.frame_t, self.req_t = turn, frame_t, req_t
        self.parser = IncrementalStatementParser()
        self.json_decoder = IncrementalJsonCodeDecoder(self.parser)
        self.coalescer = coalescer
        self.raw_args_parts: list[str] = []
        self.prose_parts: list[str] = []
        self.dispatched_sources: list[str] = []
        self.tool_call_id: str | None = None
        self.tool_name = ""
        self.finish_reason: str | None = None
        self.saw_tool_args = self.saw_xml_tool = self.xml_active = False
        self.xml_buf = ""
        self.input_tokens = self.cached_input_tokens = self.output_tokens = 0
        self.headers_t: float | None = None
        self.first_token_t: float | None = None

    def ingest(
        self,
        obj: Mapping[str, Any],
        now_t: float,
        headers_t: float,
        abort_ev: threading.Event,
        cancel_ev: threading.Event,
        dispatch_fn: Callable[[ParsedStatement, ActionTiming], None],
    ) -> None:
        if isinstance(usage := obj.get("usage"), Mapping):
            if isinstance(usage.get("prompt_tokens"), int):
                self.input_tokens = int(usage["prompt_tokens"])
            if isinstance(usage.get("completion_tokens"), int):
                self.output_tokens = int(usage["completion_tokens"])
            pdet = usage.get("prompt_tokens_details")
            if isinstance(pdet, Mapping) and isinstance(pdet.get("cached_tokens"), int):
                self.cached_input_tokens = int(pdet["cached_tokens"])
        choices = obj.get("choices") or []
        if not choices:
            return
        choice0 = choices[0]
        if choice0.get("finish_reason"):
            self.finish_reason = str(choice0["finish_reason"])
        delta = choice0.get("delta") or {}
        text_delta = str(delta.get("content") or "")
        args_delta = ""
        tcs = delta.get("tool_calls") or []
        if tcs and isinstance(tcs[0], Mapping):
            if tcs[0].get("id") and self.tool_call_id is None:
                self.tool_call_id = str(tcs[0]["id"])
            if isinstance(fn := tcs[0].get("function"), Mapping):
                if fn.get("name"):
                    self.tool_name = str(fn["name"])
                args_delta = str(fn.get("arguments") or "")
        if (text_delta or args_delta) and self.first_token_t is None:
            self.headers_t, self.first_token_t = headers_t, now_t
        stmts: list[ParsedStatement] = []
        if args_delta:
            self.saw_tool_args = True
            self.raw_args_parts.append(args_delta)
            stmts.extend(self.json_decoder.feed(args_delta, now=now_t))
        if text_delta:
            if not self.saw_tool_args:
                xml_part, prose_part, self.xml_active, self.xml_buf = _split_xml_tool(
                    text_delta, xml_active=self.xml_active, buf=self.xml_buf
                )
                if prose_part:
                    self.prose_parts.append(prose_part)
                if xml_part:
                    self.saw_xml_tool = True
                    stmts.extend(self.parser.feed(xml_part, now=now_t))
            else:
                self.prose_parts.append(text_delta)
        if stmts:
            self._emit(stmts, False, abort_ev, cancel_ev, dispatch_fn)

    def flush(
        self,
        stream_done_t: float,
        abort_ev: threading.Event,
        cancel_ev: threading.Event,
        dispatch_fn: Callable[[ParsedStatement, ActionTiming], None],
    ) -> None:
        if self.xml_buf:
            if self.xml_active:
                self.saw_xml_tool = True
                self._emit(
                    self.parser.feed(self.xml_buf, now=stream_done_t),
                    False,
                    abort_ev,
                    cancel_ev,
                    dispatch_fn,
                )
            else:
                self.prose_parts.append(self.xml_buf)
        tail = (
            self.json_decoder.flush(now=stream_done_t)
            if self.saw_tool_args
            else (self.parser.flush(now=stream_done_t) if self.saw_xml_tool else [])
        )
        if self.coalescer is not None:
            flushed: list[ParsedStatement] = []
            for item in tail:
                flushed.extend(self.coalescer.push(item))
            flushed.extend(self.coalescer.flush())
            tail = flushed
        index = len(self.dispatched_sources) + len(tail)
        if index and (rest := self.parser.unparsed_tail.rstrip()):
            # The loop runs a program whole only if no statement was streamed.
            # Otherwise run the rest here, indentation included, so that the
            # model sees its syntax error.
            tail.append(ParsedStatement(index, rest, done_t=stream_done_t))
        if tail:
            self._emit(tail, True, abort_ev, cancel_ev, dispatch_fn)

    def _emit(
        self,
        stmts: Sequence[ParsedStatement],
        flush: bool,
        abort_ev: threading.Event,
        cancel_ev: threading.Event,
        dispatch_fn: Callable[[ParsedStatement, ActionTiming], None],
    ) -> None:
        ready = (
            [r for s in stmts for r in self.coalescer.push(s)]
            if self.coalescer is not None and not flush
            else list(stmts)
        )
        for stmt in ready:
            if abort_ev.is_set() or cancel_ev.is_set():
                break
            self.dispatched_sources.append(stmt.source)
            dispatch_fn(
                stmt,
                ActionTiming(
                    turn=self.turn,
                    index=stmt.index,
                    command=stmt.source,
                    frame_t=self.frame_t,
                    request_t=self.req_t,
                    headers_t=self.headers_t,
                    statement_start_t=stmt.start_t,
                    statement_done_t=stmt.done_t,
                ),
            )


def _finalize_turn_result(
    outcome: _StreamOutcome, *, duplex_exec: DuplexExecutionResult | None
) -> BackendTurnResult:
    inline = bool(duplex_exec and duplex_exec.statements_executed > 0)
    accepted_cell = (
        {
            "accepted": True,
            "cell_id": f"cell_{outcome.next_cell_index:06d}",
            "planner_turn": outcome.turn,
            "motion_attempted": inline,
            "execution": "streamed_inline" if inline else "pending_host_execution",
        }
        if outcome.code is not None
        else None
    )
    return BackendTurnResult(
        code=outcome.code,
        accepted_cell=accepted_cell,
        tool_call_id=outcome.tool_call_id
        or (f"stream_t{outcome.turn}" if outcome.code is not None else None),
        input_tokens=outcome.input_tokens,
        cached_input_tokens=outcome.cached_input_tokens,
        output_tokens=outcome.output_tokens,
        requests=1,
        status=outcome.status,
        error=outcome.error,
        retryable=outcome.retryable,
        assistant_text=outcome.assistant_text,
        elapsed_s=outcome.elapsed_s,
        metadata=dict(outcome.metadata),
    )


def normalize_chat_url(base_url: str) -> str:
    """Resolve an OpenAI-compatible ``/v1/chat/completions`` URL."""
    u = base_url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    return f"{u}/chat/completions" if u.endswith("/v1") else f"{u}/v1/chat/completions"


def _build_auth_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _resolve_final_code(
    raw_args_parts: Sequence[str], dispatched_sources: Sequence[str]
) -> str | None:
    if dispatched_sources:
        return "\n".join(dispatched_sources)
    joined = "".join(raw_args_parts).strip()
    if not joined:
        return None
    try:
        parsed = json.loads(joined)
        if isinstance(parsed, Mapping) and isinstance(parsed.get("code"), str):
            code = parsed["code"]
            return code if code.strip() else None
    except json.JSONDecodeError:
        return None
    return None


_XML_OPEN_TAG, _XML_CLOSE_TAG = "<tool_call>", "</tool_call>"


def _split_xml_tool(
    chunk: str, *, xml_active: bool, buf: str
) -> tuple[str, str, bool, str]:
    """Separate prose commentary from unparsed Qwen XML ``<tool_call>`` blocks."""
    data = buf + chunk
    prose: list[str] = []
    xml: list[str] = []
    pos = 0
    while pos < len(data):
        if xml_active:
            end_idx = data.find(_XML_CLOSE_TAG, pos)
            if end_idx == -1:
                xml.append(data[pos:])
                return "".join(xml), "".join(prose), True, ""
            xml.append(data[pos : end_idx + len(_XML_CLOSE_TAG)])
            pos, xml_active = end_idx + len(_XML_CLOSE_TAG), False
        else:
            start_idx = data.find(_XML_OPEN_TAG, pos)
            if start_idx == -1:
                max_k = min(len(_XML_OPEN_TAG) - 1, len(data) - pos)
                tail_hold = next(
                    (
                        k
                        for k in range(max_k, 0, -1)
                        if _XML_OPEN_TAG.startswith(data[-k:])
                    ),
                    0,
                )
                if tail_hold:
                    prose.append(data[pos:-tail_hold])
                    return "".join(xml), "".join(prose), False, data[-tail_hold:]
                prose.append(data[pos:])
                return "".join(xml), "".join(prose), False, ""
            prose.append(data[pos:start_idx])
            pos, xml_active = start_idx, True
    return "".join(xml), "".join(prose), xml_active, ""
