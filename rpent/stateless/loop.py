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

"""Silky streaming stateless code-policy planner loop (Dual-Track C)."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rpent.code_policy import CodePolicyTools
from rpent.evaluation import write_json_atomic
from rpent.inference import (
    CompositeDecider,
    Decider,
    InferenceContext,
    ProprioceptiveLocalDecider,
)
from rpent.planner.base import Planner, PlannerCancellation, PlannerResult
from rpent.planner.stop import resolve_stop_info
from rpent.prompt.stateless_code import (
    stateless_code_api_reference,
    stateless_system_prompt,
)
from rpent.session import (
    ActionTiming,
    ObservationRing,
    ObsFrame,
    SessionClock,
    format_timing_table,
)
from rpent.stateless.async_observer import AsyncEnvironmentObserver, AsyncObserverConfig
from rpent.stateless.backends import VoiceIntentGate
from rpent.stateless.contracts import DEFAULT_MAX_CELLS, StatelessBackend, TurnImage
from rpent.stateless.history import build_turn_context, project_export_row
from rpent.stateless.preplan import (
    PreplanTask,
    is_preplan_valid,
    launch_tail_preplan,
    should_start_preplan,
)
from rpent.stateless.safety_gate import (
    EmbodiedSafetyGate,
    SafetyVerdict,
    WorkspaceBounds,
)
from rpent.stateless.stream_parser import ParsedStatement
from rpent.stateless.turn_exec import (
    ExecItem,
    LoopContext,
    TurnOutcome,
    capture_observation,
    exec_worker,
    prepare_turn_media,
    pump_stream,
    run_instant_turn,
    setup_loop_observer_transport,
    start_early_done_check,
)
from rpent.tools import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("stateless.loop")


@dataclass(frozen=True)
class SilkyLoopConfig:
    """Runtime toggles and budgets for ``StatelessCodeLoop``."""

    max_turns: int = DEFAULT_MAX_CELLS
    max_seconds: float = 1200.0
    max_tokens: int = 2048
    enable_thinking: bool = False
    enable_instant: bool = True
    enable_observer: bool = True
    early_done_threshold: float | None = 0.8
    risk_threshold: float = 0.7
    confirmations: bool = False
    settle_window_s: float = 0.12
    settle_timeout_s: float = 1.5
    evict_on_turn_end: bool = True
    tail_preplan_lead_s: float = 5.5
    tail_drift_tolerance_m: float = 0.035

    def __post_init__(self) -> None:
        if self.max_turns <= 0 or self.max_tokens <= 0:
            raise ValueError("max_turns and max_tokens must be positive")
        if not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive")
        thr = self.early_done_threshold
        if thr is not None and not 0.0 <= thr <= 1.0:
            raise ValueError("early_done_threshold must be in [0, 1]")
        for k in ("tail_preplan_lead_s", "tail_drift_tolerance_m"):
            v = vars(self)[k]
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{k} must be finite and non-negative")


def _safe_solved(tk: Toolkit) -> bool | None:
    try:
        raw = tk.solved()
    except NotImplementedError:
        return None
    return None if raw is None else bool(raw)


class StatelessCodeLoop(Planner):
    """Silky Dual-Track C streaming stateless code-policy planner loop."""

    def __init__(
        self,
        *,
        backend: StatelessBackend,
        output_dir: str | Path,
        config: SilkyLoopConfig | None = None,
        obs_ring: ObservationRing | None = None,
        decider: Decider | None = None,
        safety_gate: EmbodiedSafetyGate | None = None,
        workspace_bounds: WorkspaceBounds | None = None,
        voice_gate: VoiceIntentGate | None = None,
        inference_ctx: InferenceContext | None = None,
        owns_inference_ctx: bool = False,
        observer_config: AsyncObserverConfig | None = None,
        clock: SessionClock | None = None,
    ) -> None:
        self._backend = backend
        self._out_dir = Path(output_dir) / "stateless"
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._cfg, self._ring = config or SilkyLoopConfig(), obs_ring
        self._inf, self._owns_inf = inference_ctx, bool(owns_inference_ctx)
        self._explicit_decider = decider is not None
        if decider is not None:
            self._decider: Decider = decider
        elif inference_ctx is not None:
            self._decider = inference_ctx.build_decider(
                timeout_s=5.0, enable_thinking=self._cfg.enable_thinking
            )
        else:
            self._decider = CompositeDecider(local=ProprioceptiveLocalDecider())
        self._gate, self._bounds = safety_gate, workspace_bounds
        self._vgate, self._obs_cfg, self._clock = voice_gate, observer_config, clock

    def close(self) -> None:
        """Release any planner-owned ``InferenceContext`` resources."""
        if self._owns_inf and self._inf is not None:
            self._inf.close()

    def __enter__(self) -> StatelessCodeLoop:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _setup(
        self,
        tk: Toolkit,
        sys_prompt: str,
        task: str,
        max_t: int,
        deadline: float,
        cancellation: PlannerCancellation | None,
    ) -> LoopContext:
        is_cp = isinstance(tk, CodePolicyTools)
        decls = tk.robot_tools() if is_cp else tk.list_tools()
        ring = self._ring if self._ring is not None else tk.observation_ring
        clock = self._clock or tk.session_clock or SessionClock()
        decider, omni_sess, uploader = setup_loop_observer_transport(
            inference_ctx=self._inf,
            ring=ring,
            clock=clock,
            base_decider=self._decider,
            explicit_decider=self._explicit_decider,
        )
        raw_b = tk.workspace_safety_bounds()
        b = self._bounds or (WorkspaceBounds.from_mapping(raw_b) if raw_b else None)
        gate = self._gate or EmbodiedSafetyGate(
            bounds=b,
            decider=decider,
            risk_threshold=self._cfg.risk_threshold,
            confirmations=self._cfg.confirmations,
        )
        prompt = sys_prompt.strip()
        if not prompt:
            if is_cp:
                pfx = tk.data_tool_prefix or "data_"
                api = stateless_code_api_reference(
                    decls, tk.data_tools(), data_prefix=pfx
                )
            else:
                api = stateless_code_api_reference(decls)
            prompt = stateless_system_prompt(api)
        obs: AsyncEnvironmentObserver | None = None
        if self._cfg.enable_observer and is_cp:
            obs = AsyncEnvironmentObserver(
                policy=tk, decider=decider, obs_ring=ring, config=self._obs_cfg
            )
            obs.attach()
        return LoopContext(
            toolkit=tk,
            ring=ring,
            clock=clock,
            decider=decider,
            gate=gate,
            owns_gate=self._gate is None,
            exec_q=queue.Queue(16),
            observer=obs,
            uploader=uploader,
            omni_session=omni_sess,
            ppool=ThreadPoolExecutor(max_workers=1, thread_name_prefix="rpent-preplan"),
            timings=[],
            tool_params={d.name: tuple(d.args_schema.model_fields) for d in decls},
            sid=f"stateless-{int(clock.t0_wall * 1000)}",
            prompt=prompt,
            task=task,
            max_t=max_t,
            deadline=deadline,
            cancellation=cancellation,
        )

    def _evict_once(self, ctx: LoopContext, turn: int, out: TurnOutcome) -> None:
        if out.evicted:
            return
        inf = self._inf
        if inf and self._cfg.evict_on_turn_end and inf.config.evict_on_turn_end:
            inf.evict_planner(session_id=ctx.sid, turn=turn)
            out.evicted = True

    def _enqueue_item(
        self,
        ctx: LoopContext,
        queued: list[ExecItem],
        out: TurnOutcome,
        stmt: ParsedStatement,
        tm: ActionTiming,
        fut: Future[SafetyVerdict],
    ) -> None:
        h, b = (ctx.p_hold, ctx.p_box) if not queued else (None, None)
        it = ExecItem(stmt, tm, ctx.abort, out, fut=fut, hold=h, ebox=b)
        queued.append(it)
        ctx.timings.append(tm)
        ctx.exec_q.put(it)

    def _finish_turn_exec(
        self,
        ctx: LoopContext,
        turn: int,
        queued: list[ExecItem],
        out: TurnOutcome,
        obs: ObsFrame | None,
        start_seq: int,
    ) -> PreplanTask | None:
        self._evict_once(ctx, turn, out)
        next_pp: PreplanTask | None = None
        for it in queued:
            while not it.done.is_set():
                if next_pp is None and should_start_preplan(
                    lead_s=self._cfg.tail_preplan_lead_s,
                    turn=turn,
                    max_turns=ctx.max_t,
                    aborted=ctx.abort.is_set(),
                    cancelled=bool(ctx.cancellation and ctx.cancellation.cancelled),
                    queued=queued,
                    timings=ctx.timings,
                    ring=ctx.ring,
                    start_seq=start_seq,
                ):
                    next_pp = launch_tail_preplan(
                        pool=ctx.ppool,
                        ring=ctx.ring,
                        timings=ctx.timings,
                        history=ctx.hist,
                        task_text=ctx.task,
                        next_turn=turn + 1,
                        queued=queued,
                        fallback_obs=obs,
                        deadline=ctx.deadline,
                        turn_media_fn=lambda o, t: prepare_turn_media(
                            ctx, self._inf, o, t
                        ),
                        pump_stream_fn=lambda **kw: pump_stream(
                            ctx,
                            backend=self._backend,
                            max_tokens=self._cfg.max_tokens,
                            **kw,
                        ),
                    )
                it.done.wait(timeout=0.02)
        if not queued and ctx.p_hold is not None:
            ctx.p_hold.wait()
            if ctx.p_box and ctx.p_box.get("triggered"):
                out.early_done, out.early_prob = True, ctx.p_box.get("prob")
        return next_pp

    def _run_model(
        self,
        ctx: LoopContext,
        turn: int,
        u_txt: str,
        t_imgs: list[TurnImage],
        obs: ObsFrame | None,
        obs_st: Mapping[str, Any],
        p0: float | None,
        p1: float | None,
        rem_s: float,
    ) -> tuple[TurnOutcome, PreplanTask | None]:
        out, queued = TurnOutcome(), []
        start_seq = ctx.ring.seq if ctx.ring is not None else 0
        last_seq, obs_t = (obs.seq if obs else 0), (obs.t if obs else ctx.clock.now())

        def _check_obs(ptxt: str) -> bool:
            nonlocal last_seq
            if ctx.abort.is_set():
                return True
            if ctx.observer is None or queued:
                return False
            ctx.observer.set_active_plan(ptxt)
            mid = None
            if ctx.ring is None:
                mid = ctx.observer.check_mid_stream(ptxt, state=obs_st)
            elif (nw := ctx.ring.newest()) and nw.seq > last_seq:
                if ctx.ring.changed_after(obs_t):
                    last_seq = nw.seq
                    mid = ctx.observer.check_mid_stream(ptxt, frame=nw, state=obs_st)
            if mid is not None and mid.needs_replan:
                ctx.abort.set()
                out.interrupted, out.observer_reason = True, mid.reason
                return True
            return False

        pump_stream(
            ctx,
            backend=self._backend,
            max_tokens=self._cfg.max_tokens,
            turn=turn,
            u_txt=u_txt,
            t_imgs=t_imgs,
            obs=obs,
            obs_st=obs_st,
            p0=p0,
            p1=p1,
            rem_s=rem_s,
            stop_ev=ctx.abort,
            on_ready=lambda s, t, f: self._enqueue_item(ctx, queued, out, s, t, f),
            on_stream_stmt=_check_obs,
        )
        return out, self._finish_turn_exec(ctx, turn, queued, out, obs, start_seq)

    def _run_preplanned(
        self, ctx: LoopContext, preplan: PreplanTask, turn: int, obs: ObsFrame | None
    ) -> tuple[TurnOutcome, PreplanTask | None]:
        out, queued, idx = TurnOutcome(), [], 0
        start_seq = ctx.ring.seq if ctx.ring is not None else 0
        while True:
            with preplan.lock:
                batch = preplan.staged[idx:]
                idx = len(preplan.staged)
                is_done = preplan.done.is_set()
                if not is_done and not ctx.abort.is_set():
                    preplan.new_item.clear()
            for stmt, tm, fut in batch:
                if ctx.abort.is_set():
                    break
                self._enqueue_item(ctx, queued, out, stmt, tm, fut)
            if is_done or ctx.abort.is_set():
                break
            preplan.new_item.wait(timeout=0.02)
        if ctx.abort.is_set():
            preplan.cancel.set()
        if preplan.error and not ctx.abort.is_set():
            out.errors.append(preplan.error)
        return out, self._finish_turn_exec(ctx, turn, queued, out, obs, start_seq)

    def _shutdown(
        self, ctx: LoopContext, exec_th: threading.Thread, epool: ThreadPoolExecutor
    ) -> None:
        while True:
            try:
                dropped = ctx.exec_q.get_nowait()
            except queue.Empty:
                break
            if dropped is not None:
                dropped.abort.set()
                dropped.done.set()
        ctx.exec_q.put(None)
        exec_th.join(timeout=5.0)
        epool.shutdown(wait=True)
        ctx.ppool.shutdown(wait=True)
        ctx.uploader.close()
        if ctx.observer is not None:
            ctx.observer.close()
        if ctx.omni_session is not None:
            ctx.omni_session.close()
        if ctx.owns_gate:
            ctx.gate.close()

    def _write_artifacts(
        self,
        ctx: LoopContext,
        toolkit: Toolkit,
        *,
        turns_used: int,
        instant_hits: int,
        early_trig: bool,
        early_prob: float | None,
        preplan_hits: int,
        preplan_discards: int,
        stop_reason: str,
        err_msg: str | None,
        fin: dict[str, Any] | None,
    ) -> PlannerResult:
        sinfo = resolve_stop_info(
            None, reason=stop_reason, error=err_msg, finish_result=fin
        )
        msgs = [project_export_row(e) for e in ctx.hist]
        stats: dict[str, Any] = {
            "turns_used": turns_used,
            "statements_executed": sum(len(e.statements) for e in ctx.hist),
            "instant_hits": instant_hits,
            "safety_denials": sum(len(e.safety_denials) for e in ctx.hist),
            "observer_interrupts": sum(1 for e in ctx.hist if e.interrupted),
            "early_done_triggered": early_trig,
            "early_done_probability": early_prob,
            "tail_preplan_hits": preplan_hits,
            "tail_preplan_discards": preplan_discards,
            "environment_success": _safe_solved(toolkit),
        }
        ls = [
            json.dumps(t.to_dict(), ensure_ascii=False, default=str)
            for t in ctx.timings
        ]
        (self._out_dir / "timings.jsonl").write_text(
            ("\n".join(ls) + "\n") if ls else "", "utf-8"
        )
        rep = {
            **stats,
            "stop_reason": stop_reason,
            "stop_info": sinfo,
            "finish_result": fin,
            "error": err_msg,
            "timing_table": format_timing_table(ctx.timings),
            "history": msgs,
        }
        write_json_atomic(self._out_dir / "report.json", rep)
        return PlannerResult(
            finish_result=fin,
            messages=msgs,
            error=err_msg,
            stats=stats,
            stop_info=sinfo,
            stop_reason=stop_reason,
        )

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: Any = None,
        cancellation: PlannerCancellation | None = None,
    ) -> PlannerResult:
        """Run the Silky Dual-Track C streaming code-policy loop."""
        del dashboard_interaction
        max_t = min(max_turns, self._cfg.max_turns)
        deadline = time.monotonic() + self._cfg.max_seconds
        ctx = self._setup(
            toolkit, system_prompt, user_message, max_t, deadline, cancellation
        )
        fin: dict[str, Any] | None = None
        stop_reason, err_msg = "budget", None
        instant_hits = turns_used = preplan_hits = preplan_discards = 0
        early_trig, early_prob = False, None
        abort_lock, aborts = threading.Lock(), []
        pending_pp: PreplanTask | None = None

        def _discard_pp(pp: PreplanTask | None) -> None:
            nonlocal preplan_discards
            if pp is not None:
                pp.cancel.set()
                preplan_discards += 1

        def _on_cancel() -> None:
            with abort_lock:
                for ev in aborts:
                    ev.set()
            if pending_pp is not None:
                pending_pp.cancel.set()
            toolkit.cancel_active_and_wait()

        unreg = cancellation.register(_on_cancel) if cancellation else None
        exec_th = threading.Thread(
            target=exec_worker, args=(ctx,), name="rpent-exec", daemon=True
        )
        exec_th.start()
        epool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rpent-early")

        try:
            utt: str | None = user_message
            for turn in range(1, max_t + 1):
                if cancellation and cancellation.cancelled:
                    _discard_pp(pending_pp)
                    pending_pp, stop_reason = None, "cancelled"
                    break
                if (rem_s := deadline - time.monotonic()) <= 0:
                    _discard_pp(pending_pp)
                    pending_pp, stop_reason = None, "timeout"
                    break
                if turn > 1 and utt is None and input_queue is not None:
                    try:
                        utt = input_queue.get_nowait()
                    except queue.Empty:
                        utt = None
                if (
                    self._vgate
                    and utt is not None
                    and not self._vgate.evaluate(utt).trigger
                ):
                    _discard_pp(pending_pp)
                    pending_pp = None
                    if input_queue is None:
                        stop_reason = "completed"
                        break
                    try:
                        utt = input_queue.get(timeout=min(0.2, max(0.01, rem_s)))
                    except queue.Empty:
                        utt = None
                    if utt is None:
                        stop_reason = "completed"
                        break
                    continue

                turns_used = turn
                obs = capture_observation(ctx)
                if ctx.timings and ctx.timings[-1].feedback_t is None:
                    if ctx.timings[-1].exec_done_t is not None:
                        ctx.timings[-1].feedback_t = ctx.clock.now()

                ctx.abort = threading.Event()
                with abort_lock:
                    aborts[:] = [ctx.abort]
                if cancellation and cancellation.cancelled:
                    ctx.abort.set()
                    _discard_pp(pending_pp)
                    pending_pp, stop_reason = None, "cancelled"
                    break

                use_pp: PreplanTask | None = None
                if pending_pp is not None:
                    cand, pending_pp = pending_pp, None
                    if (
                        utt is None
                        and cand.turn == turn
                        and is_preplan_valid(
                            ctx.ring,
                            cand,
                            drift_tolerance_m=self._cfg.tail_drift_tolerance_m,
                        )
                    ):
                        use_pp = cand
                    else:
                        _discard_pp(cand)

                out: TurnOutcome | None = None
                next_pp: PreplanTask | None = None
                obs_st: dict[str, Any] = dict(obs.state) if obs else {}
                if use_pp is not None:
                    preplan_hits += 1
                    obs_st = use_pp.obs_st or obs_st
                    out, next_pp = self._run_preplanned(ctx, use_pp, turn, obs)
                else:
                    if self._cfg.enable_instant and utt is not None:
                        out = run_instant_turn(ctx, turn, utt, obs)
                    if out is not None:
                        instant_hits += 1
                    else:
                        t_imgs, obs_st, p0, p1 = prepare_turn_media(
                            ctx, self._inf, obs, turn
                        )
                        note = utt if utt and utt != user_message else None
                        u_txt = build_turn_context(
                            task=user_message,
                            turn=turn,
                            history=ctx.hist,
                            observation_state=obs_st,
                            steering_note=note,
                        )
                        out, next_pp = self._run_model(
                            ctx, turn, u_txt, t_imgs, obs, obs_st, p0, p1, rem_s
                        )
                ctx.p_hold = ctx.p_box = utt = None

                clean = (
                    not out.errors
                    and not out.denials
                    and not out.interrupted
                    and out.finish_result is None
                    and not out.early_done
                    and not (cancellation and cancellation.cancelled)
                )
                if next_pp is not None:
                    if clean:
                        pending_pp = next_pp
                    else:
                        _discard_pp(next_pp)

                if cancellation and cancellation.cancelled:
                    stop_reason = "cancelled"
                    break
                if out.early_done:
                    early_trig, early_prob, stop_reason = (
                        True,
                        out.early_prob,
                        "early_done",
                    )
                    break

                ctx.hist.append(out.to_entry(turn))
                self._evict_once(ctx, turn, out)
                if out.finish_result is not None:
                    fin, stop_reason = out.finish_result, "finish"
                    break

                post = obs
                if (
                    pending_pp is None
                    and ctx.ring is not None
                    and out.exec_count > 0
                    and ctx.timings
                ):
                    if (ed := ctx.timings[-1].exec_done_t) is not None:
                        to = min(
                            self._cfg.settle_timeout_s,
                            max(0.01, deadline - time.monotonic()),
                        )
                        if s := ctx.ring.wait_settled_after(
                            ed, self._cfg.settle_window_s, to
                        ):
                            post = s
                if self._cfg.early_done_threshold is not None and turn < max_t:
                    if out.exec_count > 0 and not out.errors and not out.interrupted:
                        pst = {**obs_st, **(post.state if post and post.state else {})}
                        if out.last_tool_result:
                            pst["last_tool_result"] = out.last_tool_result
                        ctx.p_hold, ctx.p_box = start_early_done_check(
                            epool,
                            ctx.decider,
                            self._cfg.early_done_threshold,
                            user_message,
                            post,
                            pst,
                        )
        except Exception as exc:
            err_msg, stop_reason = f"{type(exc).__name__}: {exc}", "planner_error"
            logger.exception("StatelessCodeLoop failed")
        finally:
            if pending_pp is not None:
                pending_pp.cancel.set()
            if unreg is not None:
                unreg()
            with abort_lock:
                for ev in aborts:
                    ev.set()
                aborts.clear()
            self._shutdown(ctx, exec_th, epool)

        return self._write_artifacts(
            ctx,
            toolkit,
            turns_used=turns_used,
            instant_hits=instant_hits,
            early_trig=early_trig,
            early_prob=early_prob,
            preplan_hits=preplan_hits,
            preplan_discards=preplan_discards,
            stop_reason=stop_reason,
            err_msg=err_msg,
            fin=fin,
        )
