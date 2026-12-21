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

"""Persistent single-thread executor for streamed Python statements."""

from __future__ import annotations

import queue
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.tools.base import ToolResult
from rpent.utils.streaming import ParsedStatement
from rpent.utils.telemetry import ActionTiming, SessionClock, TurnOverlapSpan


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
    execution_uncertain: bool


class DuplexTurnExecutor:
    """Single persistent background thread executing streamed Python statements.

    Linux ``PR_SET_PDEATHSIG`` ties ``CodeSession``'s worker subprocess to the
    OS thread that spawned it; routing every turn's statements through one
    long-lived thread avoids spurious namespace resets across turns.
    """

    def __init__(
        self, toolkit: CodePolicyTools, *, stop_event: threading.Event
    ) -> None:
        self._toolkit = toolkit
        self._stop_event = stop_event
        self._queue: _ExecQueue = queue.Queue()
        self._active: _TurnExecState | None = None
        self._thread = threading.Thread(
            target=self._worker_loop, name="lento-duplex-exec", daemon=True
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
    ) -> DuplexExecutionResult:
        state = self._active
        if state is None:
            raise RuntimeError("finish_turn called without an active turn")
        done = threading.Event()
        self._queue.put(done)
        done.wait()
        self._active = None

        exec_elapsed_s = (
            max(0.0, state.last_exec_done_t - state.first_exec_start_t)
            if state.first_exec_start_t is not None
            and state.last_exec_done_t is not None
            else 0.0
        )
        cell_meta = _build_cell_meta(state, exec_elapsed_s)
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
            self._run_stmt(stmt, tm, state)

    def _run_stmt(
        self, stmt: ParsedStatement, tm: ActionTiming, state: _TurnExecState
    ) -> None:
        tm.exec_start_t = state.clock.now()
        if state.first_exec_start_t is None:
            state.first_exec_start_t = tm.exec_start_t
        res = self._toolkit.execute_tool("python", {"code": stmt.source})
        done_t = state.clock.now()
        tm.exec_done_t = tm.feedback_t = state.last_exec_done_t = done_t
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

        for key in (
            "interrupted",
            "timed_out",
            "observer_interrupted",
            "namespace_reset",
        ):
            if last_meta.get(key, False):
                setattr(state, key, True)

        verdict = self._toolkit.finish_result
        if verdict is None and data.get("_finish") is True and not res.is_error:
            verdict = dict(data)
        if verdict is not None:
            state.verdict = dict(verdict)
            state.abort.set()
            return

        if isinstance(exc := last_meta.get("exception"), Mapping):
            state.last_exception = dict(exc)
            state.abort.set()
        elif (
            state.interrupted
            or state.timed_out
            or state.observer_interrupted
            or data.get("code") == "tool_cancelled"
            or self._stop_event.is_set()
        ):
            state.abort.set()


def _build_cell_meta(state: _TurnExecState, exec_elapsed_s: float) -> dict[str, Any]:
    cell_meta = dict(state.last_meta)
    cell_meta.update(
        stdout="".join(state.stdout_parts),
        stderr="".join(state.stderr_parts),
        exception=dict(state.last_exception) if state.last_exception else None,
        interrupted=state.interrupted,
        timed_out=state.timed_out,
        observer_interrupted=state.observer_interrupted,
        namespace_reset=state.namespace_reset,
        primitive_call_count=len(state.cell_calls),
        elapsed_s=round(exec_elapsed_s, 4),
        finished=state.verdict is not None,
    )
    if state.last_tool_result is not None:
        cell_meta["last_tool_result"] = dict(state.last_tool_result)
    if state.last_result_data.get("code") == "tool_cancelled":
        cell_meta["code"] = "tool_cancelled"
    if state.last_is_error and "error" not in cell_meta:
        if "error" in state.last_result_data:
            cell_meta["error"] = state.last_result_data["error"]
        elif state.last_exception is not None:
            cell_meta["error"] = dict(state.last_exception)
    return cell_meta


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
