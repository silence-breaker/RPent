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

"""Opt-in inter-turn speculative pre-triggering for long-action duplex turns."""

from __future__ import annotations

import http.client
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from rpent.stateless.contracts import BackendTurnResult, TurnImage
from rpent.stateless.duplex_executor import DuplexExecutionResult, DuplexTurnExecutor
from rpent.utils.logging import get_logger
from rpent.utils.streaming import ParsedStatement
from rpent.utils.telemetry import ActionTiming, SessionClock

if TYPE_CHECKING:
    from rpent.stateless.duplex_stream import (
        StreamingApiStatelessBackend,
        _StreamOutcome,
    )

logger = get_logger("stateless.duplex_pipeline")

StreamDoneCallback = Callable[[str | None, str, bool, float], None]
PromptBuilder = Callable[[dict[str, Any], list[TurnImage], dict[str, Any]], str]
ImageSnapProvider = Callable[[], tuple[list[dict[str, Any]], list[bytes]]]

_FINISH_CALL_RE = re.compile(r"\b(?:robo\.)?finish\s*\(")


class SpeculativeTurnHandle:
    """Buffer-only background SSE stream for an inter-turn pre-triggered turn.

    Zero statements reach ``DuplexTurnExecutor`` until ``commit(...)`` is called
    after Turn ``k`` passes the validity gate.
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
        self._committed = self._cancelled = False
        self._executor: DuplexTurnExecutor | None = None
        self._live_timings: list[ActionTiming] | None = None
        self._on_stream_done: StreamDoneCallback | None = None
        self._outcome: _StreamOutcome | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"lento-spec-t{turn}", daemon=True
        )

    def start(self) -> None:
        self.request_t = self._clock.now()
        self._thread.start()

    @property
    def status(self) -> str | None:
        return self._outcome.status if self._outcome is not None else None

    @property
    def stream_done_t(self) -> float | None:
        return self._outcome.stream_done_t if self._outcome is not None else None

    def cancel(self, reason: str = "cancelled") -> None:
        del reason
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            self._on_stream_done = None
            self._buffered.clear()
            conn, self._conn = self._conn, None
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
        on_stream_done: StreamDoneCallback | None = None,
    ) -> tuple[BackendTurnResult, DuplexExecutionResult | None]:
        """Drain buffered statements and stream remaining tokens into ``executor``."""
        from rpent.stateless.duplex_stream import _finalize_turn_result

        cb_now: StreamDoneCallback | None = None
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
                cb_now, outcome_now = on_stream_done, self._outcome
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
            buffered, self._buffered = list(self._buffered), []
            for st, tm in buffered:
                executor.submit(st, tm)

        if cb_now is not None and outcome_now is not None:
            _invoke_stream_done(cb_now, outcome_now)

        self._done.wait()
        outcome = self._outcome
        if outcome is None:
            duplex_exec = executor.finish_turn(
                stream_done_t=clock.now(),
                first_token_t=None,
                coalesced_count=0,
                stream_aborted=True,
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
        )
        return _finalize_turn_result(outcome, duplex_exec=duplex_exec), duplex_exec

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
                _invoke_stream_done(cb, outcome)
        finally:
            self._done.set()


class InterTurnSpeculator:
    """Adaptive inter-turn speculative pre-trigger coordinator."""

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
        self._stream_done = self._triggered = self._turn_tainted = self._closed = False
        self._taint_reason: str | None = None
        self._active_code: str | None = None
        self._completed_calls: list[dict[str, Any]] = []
        self._latest_state: dict[str, Any] | None = None
        self._latest_images: list[TurnImage] | None = None

    def begin_turn(
        self,
        *,
        turn: int,
        cell_index: int,
        base_state: Mapping[str, Any],
        base_images: Sequence[TurnImage],
        system_prompt: str,
        active_alerts_count: int,
        build_prompt: PromptBuilder,
        clock: SessionClock,
        can_speculate: bool,
        attempt_timeout_s: float | None,
    ) -> None:
        self._cancel_timer()
        with self._lock:
            self._ctx = _SpecTurnContext(
                turn=turn,
                cell_index=cell_index,
                base_state=dict(base_state),
                base_images=list(base_images),
                system_prompt=system_prompt,
                active_alerts_count=active_alerts_count,
                build_prompt=build_prompt,
                clock=clock,
                can_speculate=can_speculate,
                attempt_timeout_s=attempt_timeout_s,
            )
            self._stream_done = self._triggered = self._turn_tainted = False
            self._taint_reason = self._active_code = None
            self._completed_calls = []
            self._latest_state = self._latest_images = None

    def on_stream_done(
        self, code: str | None, status: str, stream_aborted: bool, stream_done_t: float
    ) -> None:
        del stream_done_t
        with self._lock:
            ctx = self._ctx
            if ctx is None or self._closed:
                return
            self._stream_done = True
            self._active_code = code
            if (
                not ctx.can_speculate
                or status != "completed"
                or stream_aborted
                or not code
                or self._turn_tainted
                or self._triggered
                or _FINISH_CALL_RE.search(code)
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
        self, entry: dict[str, Any], provide_images: ImageSnapProvider
    ) -> None:
        with self._lock:
            if self._ctx is None or self._closed:
                return
            self._completed_calls.append(dict(entry))
            if _act_entry_has_error(entry):
                self._turn_tainted, self._taint_reason = True, "act_error"
                pending, self._pending = self._pending, None
                timer, self._timer = self._timer, None
                should_store = False
            else:
                pending = timer = None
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
        result_dict = entry.get("result")
        state = result_dict.get("state") if isinstance(result_dict, Mapping) else None
        if not should_store or not isinstance(state, Mapping):
            return
        imgs = self._snapshot_images(provide_images)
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
                self.ema_plan_s = self._update_ema(self.ema_plan_s, plan_elapsed_s)
            # Skip Turn 1 for ema_exec_s so worker/sandbox cold start doesn't skew Turn 2.
            is_cold_turn = self._ctx is not None and self._ctx.turn == 1
            if exec_elapsed_s > 0 and not is_cold_turn:
                self.ema_exec_s = self._update_ema(self.ema_exec_s, exec_elapsed_s)
            pending = reason = None
            if verdict is not None:
                pending, self._pending, reason = self._pending, None, "turn_finished"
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
        reason = self._invalid_reason(
            handle,
            current_alerts_count=current_alerts_count,
            turn_k_cell_meta=turn_k_cell_meta,
            turn_k_cell_calls=turn_k_cell_calls,
            turn_k_verdict=turn_k_verdict,
            turn_k_execution_certain=turn_k_execution_certain,
        )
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

    def _update_ema(self, prev: float | None, value: float) -> float:
        return (
            value
            if prev is None
            else self._ema_alpha * value + (1.0 - self._ema_alpha) * prev
        )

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

    def _snapshot_images(self, provide_images: ImageSnapProvider) -> list[TurnImage]:
        if self._backend.no_images:
            return []
        try:
            raw_metas, pngs = provide_images()
        except Exception:
            logger.debug("speculative snapshot image fetch failed", exc_info=True)
            return []
        return _build_turn_images(raw_metas, pngs, self._format_image_label)

    def _invalid_reason(
        self,
        handle: SpeculativeTurnHandle,
        *,
        current_alerts_count: int,
        turn_k_cell_meta: Mapping[str, Any] | None,
        turn_k_cell_calls: Sequence[Mapping[str, Any]],
        turn_k_verdict: Mapping[str, Any] | None,
        turn_k_execution_certain: bool,
    ) -> str | None:
        if turn_k_verdict is not None:
            return "turn_finished"
        if not turn_k_execution_certain:
            return "execution_uncertain"
        if turn_k_cell_meta is not None and (
            isinstance(turn_k_cell_meta.get("exception"), Mapping)
            or any(
                bool(turn_k_cell_meta.get(k))
                for k in (
                    "interrupted",
                    "timed_out",
                    "observer_interrupted",
                    "namespace_reset",
                )
            )
        ):
            return "cell_abnormal"
        if current_alerts_count != handle.snapshot_alert_count:
            return "new_observer_alert"
        if handle._cancelled or handle.status in {"cancelled", "error", "no_code"}:
            return f"speculative_{handle.status or 'cancelled'}"
        delta_calls = turn_k_cell_calls[handle.snapshot_calls_count :]
        if any(_act_entry_has_error(c) for c in delta_calls):
            return "delta_act_error"
        if self.mode == "strict" and delta_calls:
            return "strict_delta_acts"
        return None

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
                or _FINISH_CALL_RE.search(self._active_code)
            ):
                return
            self._triggered, self._timer = True, None
            obs_state = dict(self._latest_state or ctx.base_state)
            images = list(self._latest_images or ctx.base_images)
            calls_snapshot = list(self._completed_calls)
            active_code = self._active_code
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
            user_text = ctx.build_prompt(obs_state, images, tentative_cell)
        except Exception as exc:
            logger.debug("Skipping speculative pre-trigger: %s", exc)
            return
        obs_id = obs_state.get("observation_id")
        handle = self._backend.start_speculative_turn(
            turn=ctx.turn + 1,
            next_cell_index=ctx.cell_index + 1,
            system_prompt=ctx.system_prompt,
            user_text=user_text,
            images=images,
            clock=ctx.clock,
            frame_t=ctx.clock.now(),
            timeout_s=ctx.attempt_timeout_s,
            snapshot_obs_id=str(obs_id) if obs_id is not None else None,
            snapshot_calls_count=len(calls_snapshot),
            snapshot_alert_count=ctx.active_alerts_count,
        )
        with self._lock:
            stale = self._closed or self._ctx is None or self._turn_tainted
            if not stale:
                self._pending = handle
                self.speculations_launched += 1
        if stale:
            self._discard_handle(handle, "cancelled_on_launch")


@dataclass
class _SpecTurnContext:
    turn: int
    cell_index: int
    base_state: dict[str, Any]
    base_images: list[TurnImage]
    system_prompt: str
    active_alerts_count: int
    build_prompt: PromptBuilder
    clock: SessionClock
    can_speculate: bool
    attempt_timeout_s: float | None


def _invoke_stream_done(cb: StreamDoneCallback, outcome: _StreamOutcome) -> None:
    try:
        cb(outcome.code, outcome.status, outcome.stream_aborted, outcome.stream_done_t)
    except Exception:
        logger.debug("on_stream_done callback failed", exc_info=True)


def _build_turn_images(
    raw_metas: Sequence[Mapping[str, Any]],
    pngs: Sequence[bytes],
    format_label: Callable[[Mapping[str, Any], int], str] | None,
) -> list[TurnImage]:
    out: list[TurnImage] = []
    for idx, png in enumerate(pngs):
        meta = (
            dict(raw_metas[idx])
            if idx < len(raw_metas) and isinstance(raw_metas[idx], Mapping)
            else {}
        )
        label = (
            format_label(meta, idx)
            if format_label is not None
            else str(meta.get("label") or f"cam_{idx}")
        )
        out.append(TurnImage(label=label, png_bytes=png, meta=meta))
    return out


def _act_entry_has_error(entry: Mapping[str, Any]) -> bool:
    if entry.get("error"):
        return True
    res = entry.get("result")
    if not isinstance(res, Mapping):
        return False
    if res.get("error") is not None:
        return True
    inner = res.get("result")
    if not isinstance(inner, Mapping):
        return False
    if inner.get("error") is not None:
        return True
    st = inner.get("status")
    if isinstance(st, str) and st not in {"completed", "ok"}:
        return True
    ex = inner.get("execution")
    return isinstance(ex, Mapping) and ex.get("stopped") is not None
