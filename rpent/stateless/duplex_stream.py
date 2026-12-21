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

"""Full-duplex incremental ``python(code=...)`` streaming backend for Lento V3.

Preserves byte-for-byte wire compatibility with ``ApiStatelessBackend`` while
parsing streamed tool-call JSON (or Qwen XML ``<tool_call>``) incrementally,
coalescing pure-Python setup statements into ``robo.*`` boundaries, dispatching
complete statements into one persistent executor thread during generation, and
aborting the SSE socket immediately on exceptions, interrupts, or finish.
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import queue
import re
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.base import REASONING_EFFORTS
from rpent.planner.capabilities import ModelRequestOverrides
from rpent.stateless.backends import _image_media_type, _parse_context_length_error
from rpent.stateless.contracts import (
    DEFAULT_MAX_INPUT_TOKENS,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    BackendTurnResult,
    StatelessLimits,
    TurnImage,
    check_input_budget,
)
from rpent.stateless.history import build_fitted_turn_context
from rpent.tools.base import ToolResult
from rpent.utils.logging import get_logger
from rpent.utils.streaming import (
    IncrementalJsonCodeDecoder,
    IncrementalStatementParser,
    ParsedStatement,
    PrefetchHint,
    StatementCoalescer,
)
from rpent.utils.telemetry import ActionTiming, SessionClock, TurnOverlapSpan

if TYPE_CHECKING:
    from rpent.inference.discovery import InferenceContext
    from rpent.inference.registry import RoleEndpointConfig

logger = get_logger("stateless.duplex_stream")


# ---------------------------------------------------------------------------
# 1. Public result, persistent executor, and streaming backend (top-down)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DuplexExecutionResult:
    """Aggregated outcome of all streamed statements executed during one turn."""

    exec_result: ToolResult
    cell_meta: dict[str, Any]
    cell_calls: list[dict[str, Any]]
    verdict: dict[str, Any] | None
    exec_elapsed_s: float
    overlap_span: TurnOverlapSpan
    statements_executed: int
    coalesced_statements: int
    stream_aborted: bool
    prefetch_hints: int
    execution_uncertain: bool


class DuplexTurnExecutor:
    """Single persistent background thread executing streamed Python statements.

    Linux ``PR_SET_PDEATHSIG`` ties ``CodeSession``'s worker subprocess to the
    OS thread that spawned it; routing every turn's statements through one
    long-lived thread avoids spurious namespace resets across turns.
    """

    def __init__(
        self,
        toolkit: CodePolicyTools,
        *,
        stop_event: threading.Event,
    ) -> None:
        self._toolkit = toolkit
        self._stop_event = stop_event
        self._queue: _ExecQueue = queue.Queue()
        self._active: _TurnExecState | None = None
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="lento-duplex-exec",
            daemon=True,
        )
        self._thread.start()

    def begin_turn(
        self,
        *,
        turn: int,
        frame_t: float,
        req_t: float,
        abort_event: threading.Event,
        clock: SessionClock | None = None,
    ) -> None:
        self._active = _TurnExecState(
            turn=turn,
            frame_t=frame_t,
            req_t=req_t,
            abort=abort_event,
            clock=clock or SessionClock(),
        )

    def submit(self, stmt: ParsedStatement, timing: ActionTiming) -> None:
        state = self._active
        if state is None or state.abort.is_set():
            return
        self._queue.put((stmt, timing, state))

    def finish_turn(
        self,
        *,
        stream_done_t: float,
        first_token_t: float | None,
        coalesced_count: int,
        stream_aborted: bool,
        prefetch_hints: int,
    ) -> DuplexExecutionResult:
        state = self._active
        if state is None:
            raise RuntimeError("finish_turn called without an active turn")
        done = threading.Event()
        self._queue.put(done)
        done.wait()
        self._active = None

        exec_elapsed_s = 0.0
        if state.first_exec_start_t is not None and state.last_exec_done_t is not None:
            exec_elapsed_s = max(0.0, state.last_exec_done_t - state.first_exec_start_t)

        cell_meta = dict(state.last_meta)
        cell_meta["stdout"] = "".join(state.stdout_parts)
        cell_meta["stderr"] = "".join(state.stderr_parts)
        cell_meta["exception"] = (
            dict(state.last_exception) if state.last_exception is not None else None
        )
        cell_meta["interrupted"] = state.interrupted
        cell_meta["timed_out"] = state.timed_out
        cell_meta["observer_interrupted"] = state.observer_interrupted
        cell_meta["namespace_reset"] = state.namespace_reset
        cell_meta["primitive_call_count"] = len(state.cell_calls)
        cell_meta["elapsed_s"] = round(exec_elapsed_s, 4)
        cell_meta["finished"] = state.verdict is not None
        if state.last_tool_result is not None:
            cell_meta["last_tool_result"] = dict(state.last_tool_result)
        if state.last_result_data.get("code") == "tool_cancelled":
            cell_meta["code"] = "tool_cancelled"
        if state.last_is_error and "error" not in cell_meta:
            if "error" in state.last_result_data:
                cell_meta["error"] = state.last_result_data["error"]
            elif state.last_exception is not None:
                cell_meta["error"] = dict(state.last_exception)

        exec_result = ToolResult(
            data=dict(state.verdict) if state.verdict is not None else dict(cell_meta),
            execution_uncertain=state.execution_uncertain,
        )
        span = TurnOverlapSpan(
            turn=state.turn,
            frame_t=state.frame_t,
            request_t=state.req_t,
            first_token_t=first_token_t,
            stream_done_t=stream_done_t,
            first_exec_start_t=state.first_exec_start_t,
            last_exec_done_t=state.last_exec_done_t,
        )
        return DuplexExecutionResult(
            exec_result=exec_result,
            cell_meta=cell_meta,
            cell_calls=list(state.cell_calls),
            verdict=dict(state.verdict) if state.verdict is not None else None,
            exec_elapsed_s=exec_elapsed_s,
            overlap_span=span,
            statements_executed=state.statements_executed,
            coalesced_statements=coalesced_count,
            stream_aborted=stream_aborted,
            prefetch_hints=prefetch_hints,
            execution_uncertain=state.execution_uncertain,
        )

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5.0)

    def _worker_loop(self) -> None:
        while (item := self._queue.get()) is not None:
            if isinstance(item, threading.Event):
                item.set()
                continue
            stmt, tm, state = item
            if state.abort.is_set() or self._stop_event.is_set():
                state.abort.set()
                continue
            tm.exec_start_t = state.clock.now()
            if state.first_exec_start_t is None:
                state.first_exec_start_t = tm.exec_start_t
            res = self._toolkit.execute_tool("python", {"code": stmt.source})
            done_t = state.clock.now()
            tm.exec_done_t = tm.feedback_t = done_t
            state.last_exec_done_t = done_t
            state.statements_executed += 1
            if bool(getattr(res, "execution_uncertain", False)):
                state.execution_uncertain = True

            data = res.data if isinstance(res.data, Mapping) else {}
            last_meta = self._toolkit.last_cell_result or dict(data)
            state.last_meta = dict(last_meta)
            state.last_result_data = dict(data)
            state.last_is_error = bool(res.is_error)
            if calls := self._toolkit.last_cell_calls:
                state.cell_calls.extend(calls)

            if stdout := str(last_meta.get("stdout") or data.get("stdout") or ""):
                state.stdout_parts.append(stdout)
            if stderr := str(last_meta.get("stderr") or data.get("stderr") or ""):
                state.stderr_parts.append(stderr)
            ltr = last_meta.get("last_tool_result") or data.get("last_tool_result")
            if isinstance(ltr, Mapping):
                state.last_tool_result = dict(ltr)

            state.interrupted = state.interrupted or bool(
                last_meta.get("interrupted", False)
            )
            state.timed_out = state.timed_out or bool(last_meta.get("timed_out", False))
            state.observer_interrupted = state.observer_interrupted or bool(
                last_meta.get("observer_interrupted", False)
            )
            state.namespace_reset = state.namespace_reset or bool(
                last_meta.get("namespace_reset", False)
            )

            verdict = self._toolkit.finish_result
            if verdict is None and data.get("_finish") is True and not res.is_error:
                verdict = dict(data)
            if verdict is not None:
                state.verdict = dict(verdict)
                state.abort.set()
                continue

            exc = last_meta.get("exception")
            if isinstance(exc, Mapping):
                state.last_exception = dict(exc)
                state.abort.set()
                continue
            if (
                state.interrupted
                or state.timed_out
                or state.observer_interrupted
                or data.get("code") == "tool_cancelled"
                or self._stop_event.is_set()
            ):
                state.abort.set()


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
        prefetch_fn: Callable[[PrefetchHint], Any] | None = None,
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
        self._prefetch_fn = prefetch_fn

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

    def _resolved_tool_choice(self) -> str:
        if self.tool_choice is not None:
            return self.tool_choice
        if "qwen" in self.model_name.lower():
            return "auto"
        return "python"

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
        del next_cell_index
        result, _ = self.submit_and_execute_turn(
            turn=turn,
            next_cell_index=turn,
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
        on_stream_done: Callable[[str | None, str, bool, float], None] | None = None,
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
        duplex_exec: DuplexExecutionResult | None = None
        if executor is not None:
            duplex_exec = executor.finish_turn(
                stream_done_t=outcome.stream_done_t,
                first_token_t=outcome.first_token_t,
                coalesced_count=outcome.coalesced_count,
                stream_aborted=outcome.stream_aborted,
                prefetch_hints=outcome.prefetch_hints,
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
        on_stream_done: Callable[[str | None, str, bool, float], None] | None = None,
    ) -> _StreamOutcome:
        started_mono = time.monotonic()
        body = self._build_body(system_prompt, user_text, images)
        body_bytes = json.dumps(body).encode("utf-8")
        headers = {**self._headers, "Connection": "close"}

        parser = IncrementalStatementParser()
        json_decoder = IncrementalJsonCodeDecoder(parser)
        coalescer = StatementCoalescer() if self.coalesce_pure_python else None
        raw_args_parts: list[str] = []
        prose_parts: list[str] = []
        tool_call_id: str | None = None
        tool_name = ""
        saw_tool_args = False
        saw_xml_tool = False
        xml_active = False
        xml_buf = ""
        finish_reason: str | None = None
        input_tokens = 0
        cached_input_tokens = 0
        output_tokens = 0
        headers_t: float | None = None
        first_token_t: float | None = None
        stream_aborted = False
        prefetch_count = 0
        dispatched_sources: list[str] = []
        error_text: str | None = None
        error_meta: dict[str, Any] = {}
        retryable = False
        status = "completed"
        stream_done_t = req_t

        def _dispatch_stmts(
            stmts: Sequence[ParsedStatement], *, flush: bool = False
        ) -> None:
            nonlocal prefetch_count
            hints = parser.drain_prefetch_hints()
            if hints:
                prefetch_count += len(hints)
                if self._prefetch_fn is not None:
                    for hint in hints:
                        threading.Thread(
                            target=_safe_prefetch,
                            args=(self._prefetch_fn, hint),
                            name="lento-prefetch",
                            daemon=True,
                        ).start()
            ready: list[ParsedStatement] = []
            if coalescer is not None and not flush:
                for st in stmts:
                    ready.extend(coalescer.push(st))
            else:
                ready = list(stmts)
            for st in ready:
                if abort_ev.is_set() or self._cancel_event.is_set():
                    break
                dispatched_sources.append(st.source)
                tm = ActionTiming(
                    turn=turn,
                    index=st.index,
                    command=st.source,
                    frame_t=frame_t,
                    request_t=req_t,
                    headers_t=headers_t,
                    statement_start_t=st.start_t,
                    statement_done_t=st.done_t,
                )
                dispatch_fn(st, tm)

        conn: http.client.HTTPConnection | None = None
        with self._conn_lock:
            self._active_aborts.add(abort_ev)
        try:
            if abort_ev.is_set() or self._cancel_event.is_set():
                stream_aborted = True
                status = "cancelled"
                error_text = "cancelled"
                resp = None
            else:
                conn = self._new_conn(timeout_s)
                with self._conn_lock:
                    self._active_conns.add(conn)
                if on_conn is not None:
                    on_conn(conn)
                try:
                    conn.request("POST", self._path, body=body_bytes, headers=headers)
                    resp = conn.getresponse()
                except (http.client.HTTPException, OSError):
                    self._close_conn(conn)
                    if abort_ev.is_set() or self._cancel_event.is_set():
                        stream_aborted = True
                        status = "cancelled"
                        error_text = "cancelled"
                        resp = None
                    else:
                        raise

            if resp is not None and resp.status >= 400:
                detail = resp.read().decode("utf-8", errors="replace")[:800]
                self._close_conn(conn)
                overflow = _parse_context_length_error(detail)
                status = "error"
                error_text = f"HTTP {resp.status}: {detail}"
                retryable = resp.status in {429, 500, 502, 503, 504}
                if overflow is not None:
                    error_meta.update(overflow)
                    retryable = False
            elif resp is not None:
                ht = clock.from_mono(time.monotonic())
                while True:
                    if abort_ev.is_set() or self._cancel_event.is_set():
                        stream_aborted = True
                        break
                    try:
                        raw = resp.readline()
                    except (http.client.HTTPException, OSError):
                        self._close_conn(conn)
                        if abort_ev.is_set() or self._cancel_event.is_set():
                            stream_aborted = True
                            break
                        raise
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    usage = obj.get("usage")
                    if isinstance(usage, Mapping):
                        if isinstance(usage.get("prompt_tokens"), int):
                            input_tokens = int(usage["prompt_tokens"])
                        if isinstance(usage.get("completion_tokens"), int):
                            output_tokens = int(usage["completion_tokens"])
                        pdet = usage.get("prompt_tokens_details")
                        if isinstance(pdet, Mapping) and isinstance(
                            pdet.get("cached_tokens"), int
                        ):
                            cached_input_tokens = int(pdet["cached_tokens"])
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    choice0 = choices[0]
                    if choice0.get("finish_reason"):
                        finish_reason = str(choice0["finish_reason"])
                    delta = choice0.get("delta") or {}
                    now_t = clock.now()
                    text_delta = str(delta.get("content") or "")
                    tcs = delta.get("tool_calls") or []
                    args_delta = ""
                    if tcs and isinstance(tcs[0], Mapping):
                        if tcs[0].get("id") and tool_call_id is None:
                            tool_call_id = str(tcs[0]["id"])
                        fn = tcs[0].get("function") or {}
                        if isinstance(fn, Mapping):
                            if fn.get("name"):
                                tool_name = str(fn["name"])
                            args_delta = str(fn.get("arguments") or "")
                    if (text_delta or args_delta) and first_token_t is None:
                        headers_t = ht
                        first_token_t = now_t
                    stmts: list[ParsedStatement] = []
                    if args_delta:
                        saw_tool_args = True
                        raw_args_parts.append(args_delta)
                        stmts.extend(json_decoder.feed(args_delta, now=now_t))
                    if text_delta:
                        if not saw_tool_args:
                            xml_part, prose_part, xml_active, xml_buf = _split_xml_tool(
                                text_delta, xml_active=xml_active, buf=xml_buf
                            )
                            if prose_part:
                                prose_parts.append(prose_part)
                            if xml_part:
                                saw_xml_tool = True
                                stmts.extend(parser.feed(xml_part, now=now_t))
                        else:
                            prose_parts.append(text_delta)
                    if stmts:
                        _dispatch_stmts(stmts)

            stream_done_t = clock.now()
            if status == "completed" and not stream_aborted and not abort_ev.is_set():
                if xml_buf:
                    if xml_active:
                        saw_xml_tool = True
                        _dispatch_stmts(parser.feed(xml_buf, now=stream_done_t))
                    else:
                        prose_parts.append(xml_buf)
                tail = (
                    json_decoder.flush(now=stream_done_t)
                    if saw_tool_args
                    else (parser.flush(now=stream_done_t) if saw_xml_tool else [])
                )
                if coalescer is not None:
                    flushed: list[ParsedStatement] = []
                    for st in tail:
                        flushed.extend(coalescer.push(st))
                    flushed.extend(coalescer.flush())
                    tail = flushed
                if tail:
                    _dispatch_stmts(tail, flush=True)
        except Exception as exc:
            stream_done_t = clock.now()
            if self._cancel_event.is_set():
                stream_aborted = True
                status = "cancelled"
                error_text = "cancelled"
            elif abort_ev.is_set():
                stream_aborted = True
            else:
                status = "error"
                error_text = f"{type(exc).__name__}: {exc}"
                retryable = isinstance(
                    exc,
                    (TimeoutError, ConnectionError, OSError, http.client.HTTPException),
                )
        finally:
            if conn is not None:
                self._close_conn(conn)
            with self._conn_lock:
                self._active_aborts.discard(abort_ev)

        code = _resolve_final_code(raw_args_parts, dispatched_sources)
        if status == "completed" and (
            self._cancel_event.is_set() or (stream_aborted and code is None)
        ):
            status = "cancelled"
            error_text = "cancelled"
        if status == "completed" and code is None:
            status = "no_code"
            if finish_reason == "length":
                error_text = "model response truncated (finish_reason=length)"
                error_meta["no_code_reason"] = "response_truncated"
            else:
                error_text = (
                    f"expected python tool call; got tool={tool_name!r}, "
                    f"finish_reason={finish_reason!r}"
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
            tool_call_id=tool_call_id,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            status=status,
            error=error_text,
            retryable=retryable,
            assistant_text="".join(prose_parts).strip() or None,
            elapsed_s=round(time.monotonic() - started_mono, 4),
            metadata=error_meta,
            stream_done_t=stream_done_t,
            first_token_t=first_token_t,
            coalesced_count=coalescer.coalesced_count if coalescer is not None else 0,
            stream_aborted=stream_aborted,
            prefetch_hints=prefetch_count,
        )

    def _build_body(
        self,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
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

        tc_mode = self._resolved_tool_choice()
        if tc_mode in {"auto", "required"}:
            tool_choice: Any = tc_mode
        else:
            tool_choice = {"type": "function", "function": {"name": PYTHON_TOOL_NAME}}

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
        extra_body = dict(ov.extra_body) if ov is not None and ov.extra_body else {}
        if (
            "qwen" in self.model_name.lower()
            and "chat_template_kwargs" not in extra_body
        ):
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        if extra_body:
            body.update(extra_body)
        if ov is not None:
            if ov.temperature is not None:
                body["temperature"] = ov.temperature
            if ov.top_p is not None:
                body["top_p"] = ov.top_p
            if ov.presence_penalty is not None:
                body["presence_penalty"] = ov.presence_penalty
            if ov.seed is not None:
                body["seed"] = ov.seed
            if ov.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = ov.parallel_tool_calls
        return body

    def _new_conn(self, timeout_s: float) -> http.client.HTTPConnection:
        cls = (
            http.client.HTTPSConnection
            if self._scheme == "https"
            else http.client.HTTPConnection
        )
        return cls(self._host, self._port, timeout=max(1.0, timeout_s))

    def _close_conn(self, target: http.client.HTTPConnection) -> None:
        with self._conn_lock:
            self._active_conns.discard(target)
        try:
            target.close()
        except Exception:
            pass


class SpeculativeTurnHandle:
    """Buffer-only background SSE stream for an inter-turn pre-triggered turn.

    Strict safety invariant: zero statements reach ``DuplexTurnExecutor`` until
    ``commit(...)`` is called after Turn ``k`` passes the validity gate.
    """

    def __init__(
        self,
        *,
        backend: StreamingApiStatelessBackend,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: list[TurnImage],
        clock: SessionClock,
        frame_t: float,
        timeout_s: float,
        snapshot_obs_id: str | None = None,
        snapshot_calls_count: int = 0,
        snapshot_alert_count: int = 0,
    ) -> None:
        self._backend = backend
        self.turn = turn
        self.next_cell_index = next_cell_index
        self.system_prompt = system_prompt
        self.user_text = user_text
        self.images = images
        self._clock = clock
        self.frame_t = frame_t
        self._timeout_s = timeout_s
        self.snapshot_obs_id = snapshot_obs_id
        self.snapshot_calls_count = snapshot_calls_count
        self.snapshot_alert_count = snapshot_alert_count

        self.abort_event = threading.Event()
        self.request_t: float = clock.now()
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._buffered: list[tuple[ParsedStatement, ActionTiming]] = []
        self._timings: list[ActionTiming] = []
        self._committed = False
        self._cancelled = False
        self._executor: DuplexTurnExecutor | None = None
        self._live_timings: list[ActionTiming] | None = None
        self._on_stream_done: Callable[[str | None, str, bool, float], None] | None = (
            None
        )
        self._outcome: _StreamOutcome | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"lento-spec-t{turn}",
            daemon=True,
        )

    def start(self) -> None:
        self.request_t = self._clock.now()
        self._thread.start()

    @property
    def is_done(self) -> bool:
        return self._done.is_set()

    @property
    def status(self) -> str | None:
        return self._outcome.status if self._outcome is not None else None

    @property
    def stream_done_t(self) -> float | None:
        return self._outcome.stream_done_t if self._outcome is not None else None

    @property
    def first_token_t(self) -> float | None:
        return self._outcome.first_token_t if self._outcome is not None else None

    def _set_conn(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            self._conn = conn
            cancelled = self._cancelled
        if cancelled:
            self._backend._close_conn(conn)

    def _buffer_or_dispatch(self, st: ParsedStatement, tm: ActionTiming) -> None:
        with self._lock:
            if self._cancelled:
                return
            if self._committed and self._executor is not None:
                if self._live_timings is not None:
                    self._live_timings.append(tm)
                self._executor.submit(st, tm)
                return
            self._buffered.append((st, tm))
            self._timings.append(tm)

    def _run(self) -> None:
        try:
            outcome = self._backend._stream_sse_turn(
                turn=self.turn,
                next_cell_index=self.next_cell_index,
                system_prompt=self.system_prompt,
                user_text=self.user_text,
                images=self.images,
                timeout_s=self._timeout_s,
                clock=self._clock,
                frame_t=self.frame_t,
                req_t=self.request_t,
                abort_ev=self.abort_event,
                dispatch_fn=self._buffer_or_dispatch,
                on_conn=self._set_conn,
            )
            with self._lock:
                self._outcome = outcome
                cb = (
                    self._on_stream_done
                    if self._committed and not self._cancelled
                    else None
                )
                self._on_stream_done = None
            if cb is not None:
                try:
                    cb(
                        outcome.code,
                        outcome.status,
                        outcome.stream_aborted,
                        outcome.stream_done_t,
                    )
                except Exception:
                    logger.debug("speculative on_stream_done failed", exc_info=True)
        finally:
            self._done.set()

    def cancel(self, reason: str = "cancelled") -> None:
        del reason
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            self._on_stream_done = None
            self._buffered.clear()
            conn = self._conn
            self._conn = None
        self.abort_event.set()
        if conn is not None:
            self._backend._close_conn(conn)
        if threading.current_thread() is not self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def commit(
        self,
        *,
        executor: DuplexTurnExecutor,
        clock: SessionClock,
        timings: list[ActionTiming],
        on_stream_done: Callable[[str | None, str, bool, float], None] | None = None,
    ) -> tuple[BackendTurnResult, DuplexExecutionResult | None]:
        """Atomically drain buffered statements and stream remaining tokens into ``executor``."""
        cb_now: Callable[[str | None, str, bool, float], None] | None = None
        outcome_now: _StreamOutcome | None = None
        with self._lock:
            if self._cancelled:
                return (
                    BackendTurnResult(code=None, status="cancelled", error="cancelled"),
                    None,
                )
            self._committed = True
            self._executor = executor
            self._live_timings = timings
            if self._outcome is not None:
                cb_now = on_stream_done
                outcome_now = self._outcome
            else:
                self._on_stream_done = on_stream_done
            executor.begin_turn(
                turn=self.turn,
                frame_t=self.frame_t,
                req_t=self.request_t,
                abort_event=self.abort_event,
                clock=clock,
            )
            timings.extend(self._timings)
            buffered = list(self._buffered)
            self._buffered.clear()
            for st, tm in buffered:
                executor.submit(st, tm)

        if cb_now is not None and outcome_now is not None:
            try:
                cb_now(
                    outcome_now.code,
                    outcome_now.status,
                    outcome_now.stream_aborted,
                    outcome_now.stream_done_t,
                )
            except Exception:
                logger.debug("speculative commit on_stream_done failed", exc_info=True)

        self._done.wait()
        outcome = self._outcome
        if outcome is None:
            duplex_exec = executor.finish_turn(
                stream_done_t=clock.now(),
                first_token_t=None,
                coalesced_count=0,
                stream_aborted=True,
                prefetch_hints=0,
            )
            return (
                BackendTurnResult(code=None, status="cancelled", error="cancelled"),
                duplex_exec,
            )
        duplex_exec = executor.finish_turn(
            stream_done_t=outcome.stream_done_t,
            first_token_t=outcome.first_token_t,
            coalesced_count=outcome.coalesced_count,
            stream_aborted=outcome.stream_aborted,
            prefetch_hints=outcome.prefetch_hints,
        )
        return _finalize_turn_result(outcome, duplex_exec=duplex_exec), duplex_exec


class InterTurnSpeculator:
    """Adaptive inter-turn speculative pre-trigger coordinator.

    Launches Turn ``k+1``'s SSE request during the tail of Turn ``k``'s robot
    execution (once Turn ``k``'s stream completes) so TTFT and thinking overlap
    with ongoing motion. Statements remain buffered until Turn ``k`` finishes
    cleanly and passes the validity gate.
    """

    def __init__(
        self,
        backend: StreamingApiStatelessBackend,
        *,
        mode: Literal["adaptive", "strict"] = "adaptive",
        ema_alpha: float = 0.4,
        format_image_label: Callable[[Mapping[str, Any], int], str] | None = None,
    ) -> None:
        if mode not in {"adaptive", "strict"}:
            raise ValueError(f"unsupported duplex_pipeline_mode: {mode!r}")
        self._backend = backend
        self.mode = mode
        self._ema_alpha = ema_alpha
        self._format_image_label = format_image_label
        self._lock = threading.Lock()

        self.ema_plan_s: float | None = None
        self.ema_exec_s: float | None = None
        self.speculations_launched = 0
        self.speculations_committed = 0
        self.speculations_discarded = 0
        self.discard_reasons: dict[str, int] = {}
        self.total_inter_turn_overlap_ms = 0.0

        self._ctx: _SpecTurnContext | None = None
        self._pending: SpeculativeTurnHandle | None = None
        self._timer: threading.Timer | None = None
        self._stream_done = False
        self._stream_done_t = 0.0
        self._active_code: str | None = None
        self._triggered = False
        self._turn_tainted = False
        self._taint_reason: str | None = None
        self._completed_calls: list[dict[str, Any]] = []
        self._latest_state: dict[str, Any] | None = None
        self._latest_images: list[TurnImage] | None = None
        self._closed = False

    def begin_turn(
        self,
        *,
        turn: int,
        cell_index: int,
        frame_t: float,
        base_state: dict[str, Any],
        base_images: Sequence[TurnImage],
        base_cell_records: Sequence[dict[str, Any]],
        active_alerts: Sequence[dict[str, Any]],
        limits: StatelessLimits,
        namespace_epoch: int,
        system_prompt: str,
        compaction_start_idx: int,
        stale_measurements_cutoff: int,
        full_feedback_layout: str | None,
        target_budget: int,
        max_input_tokens: int,
        ensure_ascii: bool,
        next_turn: int,
        next_cell_index: int,
        clock: SessionClock,
        can_speculate: bool,
        attempt_timeout_s: float | None,
    ) -> None:
        self._cancel_timer()
        with self._lock:
            self._ctx = _SpecTurnContext(
                turn=turn,
                cell_index=cell_index,
                frame_t=frame_t,
                base_state=dict(base_state),
                base_images=list(base_images),
                base_cell_records=list(base_cell_records),
                active_alerts=list(active_alerts),
                limits=limits,
                namespace_epoch=namespace_epoch,
                system_prompt=system_prompt,
                compaction_start_idx=compaction_start_idx,
                stale_measurements_cutoff=stale_measurements_cutoff,
                full_feedback_layout=full_feedback_layout,
                target_budget=target_budget,
                max_input_tokens=max_input_tokens,
                ensure_ascii=ensure_ascii,
                next_turn=next_turn,
                next_cell_index=next_cell_index,
                clock=clock,
                can_speculate=can_speculate,
                attempt_timeout_s=attempt_timeout_s,
            )
            self._stream_done = False
            self._stream_done_t = 0.0
            self._active_code = None
            self._triggered = False
            self._turn_tainted = False
            self._taint_reason = None
            self._completed_calls = []
            self._latest_state = None
            self._latest_images = None

    def on_stream_done(
        self,
        code: str | None,
        status: str,
        stream_aborted: bool,
        stream_done_t: float,
    ) -> None:
        """Called as soon as Turn ``k``'s SSE stream finishes (before actions drain)."""
        with self._lock:
            ctx = self._ctx
            if ctx is None or self._closed:
                return
            self._stream_done = True
            self._stream_done_t = stream_done_t
            self._active_code = code
            if (
                not ctx.can_speculate
                or status != "completed"
                or stream_aborted
                or not code
                or self._turn_tainted
                or self._triggered
                or _code_requests_finish(code)
            ):
                return
            lead_wait_s = self._compute_lead_wait_s()
        if lead_wait_s <= 0.0:
            self._launch_speculative()
            return
        timer = threading.Timer(lead_wait_s, self._launch_speculative)
        timer.daemon = True
        with self._lock:
            if self._closed or self._triggered or self._turn_tainted:
                return
            self._timer = timer
        timer.start()

    def on_act_completed(
        self,
        entry: dict[str, Any],
        provide_images: Callable[[], tuple[list[dict[str, Any]], list[bytes]]],
    ) -> None:
        """Track completed ACTs, taint on error, and refresh snapshot lazily on trigger."""
        with self._lock:
            if self._ctx is None or self._closed:
                return
            self._completed_calls.append(dict(entry))
            if _act_entry_has_error(entry):
                self._turn_tainted = True
                self._taint_reason = "act_error"
                pending, self._pending = self._pending, None
                timer, self._timer = self._timer, None
                should_store = False
            else:
                pending = None
                timer = None
                should_store = (
                    self._ctx.can_speculate
                    and not self._triggered
                    and not self._turn_tainted
                )
        if timer is not None:
            timer.cancel()
        if pending is not None:
            self._discard_handle(pending, "act_error")
            return
        if not should_store:
            return
        result_dict = entry.get("result")
        state = result_dict.get("state") if isinstance(result_dict, Mapping) else None
        if isinstance(state, Mapping):
            imgs: list[TurnImage] | None = None
            if not self._backend.no_images:
                try:
                    raw_metas, pngs = provide_images()
                    imgs = [
                        TurnImage(
                            label=(
                                self._format_image_label(
                                    dict(raw_metas[i])
                                    if i < len(raw_metas)
                                    and isinstance(raw_metas[i], Mapping)
                                    else {},
                                    i,
                                )
                                if self._format_image_label is not None
                                else str(
                                    raw_metas[i].get("label") or f"cam_{i}"
                                    if i < len(raw_metas)
                                    and isinstance(raw_metas[i], Mapping)
                                    else f"cam_{i}"
                                )
                            ),
                            png_bytes=png,
                            meta=(
                                dict(raw_metas[i])
                                if i < len(raw_metas)
                                and isinstance(raw_metas[i], Mapping)
                                else {}
                            ),
                        )
                        for i, png in enumerate(pngs)
                    ]
                except Exception:
                    logger.debug(
                        "speculative snapshot image fetch failed", exc_info=True
                    )
            with self._lock:
                if not self._triggered and not self._turn_tainted:
                    self._latest_state = dict(state)
                    if imgs:
                        self._latest_images = imgs

    def finish_turn_exec(
        self,
        *,
        plan_elapsed_s: float,
        exec_elapsed_s: float,
        aborted: bool,
        verdict: Mapping[str, Any] | None,
    ) -> None:
        self._cancel_timer()
        with self._lock:
            if plan_elapsed_s > 0:
                self.ema_plan_s = (
                    plan_elapsed_s
                    if self.ema_plan_s is None
                    else (
                        self._ema_alpha * plan_elapsed_s
                        + (1.0 - self._ema_alpha) * self.ema_plan_s
                    )
                )
            # Skip Turn 1 for ema_exec_s so one-time worker/sandbox cold start
            # does not over-delay Turn 2's speculative pre-trigger.
            is_cold_turn = self._ctx is not None and self._ctx.turn == 1
            if exec_elapsed_s > 0 and not is_cold_turn:
                self.ema_exec_s = (
                    exec_elapsed_s
                    if self.ema_exec_s is None
                    else (
                        self._ema_alpha * exec_elapsed_s
                        + (1.0 - self._ema_alpha) * self.ema_exec_s
                    )
                )
            pending = None
            reason = None
            if verdict is not None:
                pending, self._pending = self._pending, None
                reason = "turn_finished"
            elif aborted or self._turn_tainted:
                pending, self._pending = self._pending, None
                reason = self._taint_reason or "turn_aborted"
            self._ctx = None
        if pending is not None and reason is not None:
            self._discard_handle(pending, reason)

    def pop_and_validate(
        self,
        *,
        current_alerts_count: int,
        turn_k_cell_meta: Mapping[str, Any] | None,
        turn_k_cell_calls: Sequence[Mapping[str, Any]],
        turn_k_verdict: Mapping[str, Any] | None,
        turn_k_execution_certain: bool,
        turn_k_exec_done_t: float,
    ) -> tuple[SpeculativeTurnHandle | None, float, str | None]:
        with self._lock:
            handle, self._pending = self._pending, None
        if handle is None:
            return None, 0.0, None
        reason: str | None = None
        if turn_k_verdict is not None:
            reason = "turn_finished"
        elif not turn_k_execution_certain:
            reason = "execution_uncertain"
        elif turn_k_cell_meta is not None and (
            isinstance(turn_k_cell_meta.get("exception"), Mapping)
            or bool(turn_k_cell_meta.get("interrupted"))
            or bool(turn_k_cell_meta.get("timed_out"))
            or bool(turn_k_cell_meta.get("observer_interrupted"))
            or bool(turn_k_cell_meta.get("namespace_reset"))
        ):
            reason = "cell_abnormal"
        elif current_alerts_count != handle.snapshot_alert_count:
            reason = "new_observer_alert"
        elif handle._cancelled or handle.status in {"cancelled", "error", "no_code"}:
            reason = f"speculative_{handle.status or 'cancelled'}"
        else:
            delta_calls = turn_k_cell_calls[handle.snapshot_calls_count :]
            if any(_act_entry_has_error(c) for c in delta_calls):
                reason = "delta_act_error"
            elif self.mode == "strict" and delta_calls:
                reason = "strict_delta_acts"
        if reason is not None:
            self._discard_handle(handle, reason)
            return None, 0.0, reason

        end_t = (
            min(turn_k_exec_done_t, handle.stream_done_t)
            if handle.stream_done_t is not None
            else turn_k_exec_done_t
        )
        overlap_ms = max(0.0, (end_t - handle.request_t) * 1000.0)
        with self._lock:
            self.speculations_committed += 1
            self.total_inter_turn_overlap_ms += overlap_ms
        return handle, overlap_ms, None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pending, self._pending = self._pending, None
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
        if pending is not None:
            pending.cancel("close")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "launched": self.speculations_launched,
                "committed": self.speculations_committed,
                "discarded": self.speculations_discarded,
                "discard_reasons": dict(self.discard_reasons),
                "total_inter_turn_overlap_ms": round(
                    self.total_inter_turn_overlap_ms, 2
                ),
                "ema_plan_s": round(self.ema_plan_s, 3)
                if self.ema_plan_s is not None
                else None,
                "ema_exec_s": round(self.ema_exec_s, 3)
                if self.ema_exec_s is not None
                else None,
            }

    def _compute_lead_wait_s(self) -> float:
        if self.ema_plan_s is None or self.ema_exec_s is None:
            return 0.0
        raw = max(0.0, self.ema_exec_s - 1.25 * self.ema_plan_s)
        return min(raw, 0.8 * self.ema_exec_s)

    def _cancel_timer(self) -> None:
        with self._lock:
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()

    def _discard_handle(self, handle: SpeculativeTurnHandle, reason: str) -> None:
        handle.cancel(reason)
        with self._lock:
            self.speculations_discarded += 1
            self.discard_reasons[reason] = self.discard_reasons.get(reason, 0) + 1

    def _launch_speculative(self) -> None:
        with self._lock:
            ctx = self._ctx
            if (
                self._closed
                or ctx is None
                or not ctx.can_speculate
                or not self._stream_done
                or self._triggered
                or self._turn_tainted
                or not self._active_code
                or _code_requests_finish(self._active_code)
            ):
                return
            self._triggered = True
            self._timer = None
            obs_state = (
                dict(self._latest_state)
                if self._latest_state is not None
                else dict(ctx.base_state)
            )
            if ctx.stale_measurements_cutoff > 0 and isinstance(
                obs_state.get("measurements"), list
            ):
                obs_state["measurements"] = list(
                    obs_state["measurements"][ctx.stale_measurements_cutoff :]
                )
            images = (
                list(self._latest_images)
                if self._latest_images is not None
                else list(ctx.base_images)
            )
            calls_snapshot = list(self._completed_calls)
            active_code = self._active_code
            alert_count = len(ctx.active_alerts)
            snapshot_obs_id = (
                str(obs_state.get("observation_id"))
                if obs_state.get("observation_id") is not None
                else None
            )

        tentative_cell: dict[str, Any] = {
            "cell_id": f"cell_{ctx.cell_index:06d}",
            "cell": ctx.cell_index,
            "planner_turn": ctx.turn,
            "code": active_code,
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "observer_interrupted": False,
            "namespace_reset": False,
            "stop_reason": "in_flight",
            "in_flight": True,
            "primitive_call_count": len(calls_snapshot),
            "elapsed_s": 0.0,
            "calls": calls_snapshot,
        }
        try:
            _, user_text, _ = build_fitted_turn_context(
                state=obs_state,
                limits=ctx.limits,
                namespace_epoch=ctx.namespace_epoch,
                cell_records=[*ctx.base_cell_records, tentative_cell],
                observer_alerts=ctx.active_alerts or None,
                system_prompt=ctx.system_prompt,
                image_count=len(images),
                target_input_tokens=ctx.target_budget,
                full_feedback_layout=ctx.full_feedback_layout,
                ensure_ascii=ctx.ensure_ascii,
                min_omitted_cells=ctx.compaction_start_idx,
            )
            check_input_budget(
                ctx.max_input_tokens,
                ctx.system_prompt,
                user_text,
                *(img.label for img in images if not self._backend.no_images),
            )
        except Exception as exc:
            logger.debug("Skipping speculative pre-trigger: %s", exc)
            return

        handle = self._backend.start_speculative_turn(
            turn=ctx.next_turn,
            next_cell_index=ctx.next_cell_index,
            system_prompt=ctx.system_prompt,
            user_text=user_text,
            images=images,
            clock=ctx.clock,
            frame_t=ctx.clock.now(),
            timeout_s=ctx.attempt_timeout_s,
            snapshot_obs_id=snapshot_obs_id,
            snapshot_calls_count=len(calls_snapshot),
            snapshot_alert_count=alert_count,
        )
        with self._lock:
            if self._closed or self._ctx is None or self._turn_tainted:
                stale = True
            else:
                self._pending = handle
                self.speculations_launched += 1
                stale = False
        if stale:
            self._discard_handle(handle, "cancelled_on_launch")


# ---------------------------------------------------------------------------
# 2. Internal records and pure helpers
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
    prefetch_hints: int


@dataclass
class _SpecTurnContext:
    turn: int
    cell_index: int
    frame_t: float
    base_state: dict[str, Any]
    base_images: list[TurnImage]
    base_cell_records: list[dict[str, Any]]
    active_alerts: list[dict[str, Any]]
    limits: StatelessLimits
    namespace_epoch: int
    system_prompt: str
    compaction_start_idx: int
    stale_measurements_cutoff: int
    full_feedback_layout: str | None
    target_budget: int
    max_input_tokens: int
    ensure_ascii: bool
    next_turn: int
    next_cell_index: int
    clock: SessionClock
    can_speculate: bool
    attempt_timeout_s: float | None


def _finalize_turn_result(
    outcome: _StreamOutcome, *, duplex_exec: DuplexExecutionResult | None
) -> BackendTurnResult:
    accepted_cell = (
        {
            "accepted": True,
            "cell_id": f"cell_{outcome.next_cell_index:06d}",
            "planner_turn": outcome.turn,
            "motion_attempted": bool(
                duplex_exec and duplex_exec.statements_executed > 0
            ),
            "execution": (
                "streamed_inline"
                if duplex_exec and duplex_exec.statements_executed > 0
                else "pending_host_execution"
            ),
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


_FINISH_CALL_RE = re.compile(r"\b(?:robo\.)?finish\s*\(")


def _code_requests_finish(code: str) -> bool:
    return bool(_FINISH_CALL_RE.search(code))


def _act_entry_has_error(entry: Mapping[str, Any]) -> bool:
    if entry.get("error"):
        return True
    res = entry.get("result")
    if isinstance(res, Mapping):
        if res.get("error") is not None:
            return True
        inner = res.get("result")
        if isinstance(inner, Mapping):
            if inner.get("error") is not None:
                return True
            st = inner.get("status")
            if isinstance(st, str) and st not in {"completed", "ok"}:
                return True
            ex = inner.get("execution")
            if isinstance(ex, Mapping) and ex.get("stopped") is not None:
                return True
    return False


@dataclass
class _TurnExecState:
    turn: int
    frame_t: float
    req_t: float
    abort: threading.Event
    clock: SessionClock = field(default_factory=SessionClock)
    cell_calls: list[dict[str, Any]] = field(default_factory=list)
    stdout_parts: list[str] = field(default_factory=list)
    stderr_parts: list[str] = field(default_factory=list)
    last_meta: dict[str, Any] = field(default_factory=dict)
    last_result_data: dict[str, Any] = field(default_factory=dict)
    last_tool_result: dict[str, Any] | None = None
    last_exception: dict[str, Any] | None = None
    last_is_error: bool = False
    verdict: dict[str, Any] | None = None
    interrupted: bool = False
    timed_out: bool = False
    observer_interrupted: bool = False
    namespace_reset: bool = False
    execution_uncertain: bool = False
    statements_executed: int = 0
    first_exec_start_t: float | None = None
    last_exec_done_t: float | None = None


_ExecQueue = queue.Queue[
    tuple[ParsedStatement, ActionTiming, _TurnExecState] | threading.Event | None
]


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


_XML_OPEN_TAG = "<tool_call>"
_XML_CLOSE_TAG = "</tool_call>"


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
            pos = end_idx + len(_XML_CLOSE_TAG)
            xml_active = False
        else:
            start_idx = data.find(_XML_OPEN_TAG, pos)
            if start_idx == -1:
                tail_hold = 0
                max_k = min(len(_XML_OPEN_TAG) - 1, len(data) - pos)
                for k in range(max_k, 0, -1):
                    if _XML_OPEN_TAG.startswith(data[-k:]):
                        tail_hold = k
                        break
                if tail_hold:
                    prose.append(data[pos:-tail_hold])
                    return "".join(xml), "".join(prose), False, data[-tail_hold:]
                prose.append(data[pos:])
                return "".join(xml), "".join(prose), False, ""
            prose.append(data[pos:start_idx])
            pos = start_idx
            xml_active = True
    return "".join(xml), "".join(prose), xml_active, ""


def _safe_prefetch(fn: Callable[[PrefetchHint], Any], hint: PrefetchHint) -> None:
    try:
        fn(hint)
    except Exception as exc:
        logger.debug("speculative prefetch failed (%s): %s", hint.prompt, exc)
