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

"""Silky streaming stateless code-policy planner loop."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.inference.decider import (
    CompositeDecider,
    Decider,
    ProprioceptiveLocalDecider,
    step_done,
)
from rpent.inference.discovery import InferenceContext
from rpent.planner.base import Planner, PlannerCancellation, PlannerResult
from rpent.planner.stop import resolve_stop_info
from rpent.prompt.stateless_code import (
    stateless_code_api_reference,
    stateless_system_prompt,
)
from rpent.session.clock import ActionTiming, SessionClock, format_timing_table
from rpent.session.obs_ring import ObservationRing, ObsFrame
from rpent.stateless.async_observer import AsyncEnvironmentObserver, AsyncObserverConfig
from rpent.stateless.backends import VoiceIntentGate
from rpent.stateless.contracts import (
    DEFAULT_MAX_CELLS,
    PYTHON_TOOL_NAME,
    StatelessBackend,
    TurnImage,
    extract_code_block,
)
from rpent.stateless.history import HistoryEntry, build_turn_context, project_export_row
from rpent.stateless.instant import LastInstantMotion, parse_instant, plan_instant
from rpent.stateless.safety_gate import (
    EmbodiedSafetyGate,
    SafetyVerdict,
    WorkspaceBounds,
)
from rpent.stateless.stream_parser import IncrementalStatementParser, ParsedStatement
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("stateless.loop")


@dataclass(frozen=True)
class SilkyLoopConfig:
    """Runtime toggles and budgets for ``StatelessCodeLoop``."""

    max_turns: int = DEFAULT_MAX_CELLS
    max_seconds: float = 1200.0
    max_tokens: int = 2048
    stream_statements: bool = True
    enable_thinking: bool = False
    enable_instant: bool = True
    enable_observer: bool = True
    early_done_threshold: float | None = 0.8
    risk_threshold: float = 0.7
    confirmations: bool = False
    settle_window_s: float = 0.12
    settle_timeout_s: float = 1.5
    evict_on_turn_end: bool = True

    def __post_init__(self) -> None:
        if self.max_turns <= 0 or self.max_tokens <= 0:
            raise ValueError("max_turns and max_tokens must be positive")
        if not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive")
        thr = self.early_done_threshold
        if thr is not None and not 0.0 <= thr <= 1.0:
            raise ValueError("early_done_threshold must be in [0, 1]")


@dataclass
class _TurnOut:
    stmts: list[str] = field(default_factory=list)
    stdout: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    denials: list[str] = field(default_factory=list)
    last_tool_result: dict[str, Any] | None = None
    finish_result: dict[str, Any] | None = None
    interrupted: bool = False
    observer_reason: str | None = None
    early_done: bool = False
    early_prob: float | None = None
    instant: bool = False
    exec_count: int = 0

    def to_entry(self, turn: int) -> HistoryEntry:
        err = "; ".join(self.errors) if self.errors else None
        st, so, dn = tuple(self.stmts), "".join(self.stdout), tuple(self.denials)
        intr, rsn = self.interrupted, self.observer_reason
        return HistoryEntry(
            turn, st, so, err, intr, rsn, dn, self.last_tool_result, self.instant
        )


@dataclass
class _ExecItem:
    stmt: ParsedStatement
    timing: ActionTiming
    abort: threading.Event
    out: _TurnOut
    fut: Future[SafetyVerdict] | None = None
    verdict: SafetyVerdict | None = None
    hold: threading.Event | None = None
    ebox: dict[str, Any] | None = None
    done: threading.Event = field(default_factory=threading.Event)


@dataclass
class _RunCtx:
    toolkit: Toolkit
    ring: ObservationRing | None
    clock: SessionClock
    gate: EmbodiedSafetyGate
    owns_gate: bool
    exec_q: queue.Queue[_ExecItem | None]
    observer: AsyncEnvironmentObserver | None
    timings: list[ActionTiming]
    tool_params: dict[str, tuple[str, ...]]
    sid: str
    prompt: str
    abort: threading.Event = field(default_factory=threading.Event)
    p_hold: threading.Event | None = None
    p_box: dict[str, Any] | None = None
    last_m: LastInstantMotion | None = None


def _media(obs: ObsFrame | None) -> tuple[tuple[bytes, ...], tuple[str, ...]]:
    return (obs.images, (obs.frame_ref,) if obs.frame_ref else ()) if obs else ((), ())


def _safe_solved(tk: Toolkit) -> bool | None:
    try:
        raw = tk.solved()
    except NotImplementedError:
        return None
    return None if raw is None else bool(raw)


def _turn_images(
    obs: ObsFrame | None, inf: InferenceContext | None, sid: str, turn: int
) -> tuple[list[TurnImage], dict[str, Any]]:
    if obs is None:
        return [], {}
    st, ms = dict(obs.state), obs.image_metas
    cams = [
        str(ms[i].get("camera", f"cam_{i}")) if i < len(ms) else f"cam_{i}"
        for i in range(len(obs.images))
    ]
    refs: dict[str, str] = {}
    if inf and inf.supports_observation_store and obs.images and obs.frame_ref is None:
        fs = dict(zip(cams, obs.images, strict=True))
        kw = {
            "observation_id": f"{sid}-t{turn}-s{obs.seq}",
            "seq": obs.seq,
            "state": st,
        }
        up = inf.put_observation(sid, frames=fs, timestamp_s=obs.t, **kw)
        refs = up.frame_refs if up is not None else {}
    imgs: list[TurnImage] = []
    for i, png in enumerate(obs.images):
        ref = refs.get(cams[i]) or (obs.frame_ref if i == 0 else None)
        imgs.append(TurnImage(cams[i], png, ref, dict(ms[i]) if i < len(ms) else {}))
    return imgs, st


class StatelessCodeLoop(Planner):
    """Silky streaming stateless code-policy planner loop."""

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
        if decider is not None:
            self._decider: Decider = decider
        elif inference_ctx is not None:
            et = self._cfg.enable_thinking
            self._decider = inference_ctx.build_decider(
                timeout_s=5.0, enable_thinking=et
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

    def _setup(self, tk: Toolkit, sys_prompt: str) -> _RunCtx:
        is_cp = isinstance(tk, CodePolicyTools)
        decls = tk.robot_tools() if is_cp else tk.list_tools()
        ring = self._ring if self._ring is not None else tk.observation_ring
        clock = self._clock or tk.session_clock or SessionClock()
        raw_b = tk.workspace_safety_bounds()
        b = self._bounds or (WorkspaceBounds.from_mapping(raw_b) if raw_b else None)
        rt, cf = self._cfg.risk_threshold, self._cfg.confirmations
        gate = self._gate or EmbodiedSafetyGate(
            bounds=b, decider=self._decider, risk_threshold=rt, confirmations=cf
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
                policy=tk, decider=self._decider, obs_ring=ring, config=self._obs_cfg
            )
            obs.attach()
        tp = {d.name: tuple(d.args_schema.model_fields) for d in decls}
        sid = f"stateless-{int(clock.t0_wall * 1000)}"
        q: queue.Queue[_ExecItem | None] = queue.Queue(16)
        return _RunCtx(
            tk, ring, clock, gate, self._gate is None, q, obs, [], tp, sid, prompt
        )

    def _capture(self, ctx: _RunCtx) -> ObsFrame | None:
        if ctx.ring is not None and (nw := ctx.ring.newest()) is not None:
            return nw
        tk = ctx.toolkit
        if isinstance(tk, CodePolicyTools) and tk.has_underlying_tool("observe"):
            r = tk.execute_host_tool("observe", {})
            if not r.is_error and r.data.get("code") != "tool_cancelled":
                raw = r.data.get("images")
                ok = isinstance(raw, list)
                ms = tuple(
                    dict(raw[i])
                    if ok and i < len(raw) and isinstance(raw[i], Mapping)
                    else {}
                    for i in range(len(r.images))
                )
                return ObsFrame(ctx.clock.now(), tuple(r.images), ms, dict(r.data))
        mlist, imgs = tk.capture_live_observation_images()
        if not imgs:
            return None
        return ObsFrame(ctx.clock.now(), tuple(imgs), tuple(dict(m) for m in mlist))

    def _exec_worker(self, ctx: _RunCtx) -> None:
        while (item := ctx.exec_q.get()) is not None:
            try:
                self._exec_one(ctx, item)
            finally:
                item.done.set()

    def _exec_one(self, ctx: _RunCtx, it: _ExecItem) -> None:
        out = it.out
        if it.hold is not None:
            it.hold.wait()
            if it.ebox and it.ebox.get("triggered"):
                it.abort.set()
                out.early_done, out.early_prob = True, it.ebox.get("prob")
                return
        if it.verdict is not None:
            assessed = it.verdict
        elif it.fut is not None:
            assessed = it.fut.result()
        else:
            assessed = SafetyVerdict("allow")
        v = ctx.gate.finalize(it.stmt.source, assessed)
        st = it.timing.safety_start_t
        it.timing.safety_done_t = (
            st + v.decision_ms / 1000.0 if st is not None else ctx.clock.now()
        )
        it.timing.extra.update(safety_action=v.action, safety_risk=v.risk)
        if it.abort.is_set():
            return
        if v.action != "allow":
            it.abort.set()
            out.denials.append(f"{it.stmt.source}: {v.reason or 'denied'}")
            return
        if ctx.observer is not None:
            ctx.observer.set_active_plan(it.stmt.source)
        it.timing.exec_start_t = ctx.clock.now()
        d = ctx.toolkit.execute_tool(PYTHON_TOOL_NAME, {"code": it.stmt.source}).data
        it.timing.exec_done_t = ctx.clock.now()
        out.exec_count += 1
        out.stmts.append(it.stmt.source)
        if d.get("_finish") is True:
            it.abort.set()
            out.finish_result = dict(d)
            return
        if s := str(d.get("stdout", "")):
            out.stdout.append(s)
        if d.get("last_tool_result") is not None:
            out.last_tool_result = d["last_tool_result"]
        if d.get("observer_interrupted"):
            it.abort.set()
            out.interrupted = True
            out.observer_reason = str(d["reason"]) if d.get("reason") else None
        elif d.get("interrupted"):
            it.abort.set()
            out.errors.append(str(d.get("reason") or "cell interrupted"))
        elif isinstance(exc := d.get("exception"), Mapping):
            it.abort.set()
            out.errors.append(f"{exc.get('type', 'Error')}: {exc.get('message', '')}")

    def _run_instant(
        self, ctx: _RunCtx, turn: int, utt: str, obs: ObsFrame | None
    ) -> _TurnOut | None:
        now = ctx.clock.now()
        intent = parse_instant(utt, last_motion=ctx.last_m, now=now)
        if intent is None:
            return None
        plan = plan_instant(intent, ctx.tool_params, last_motion=ctx.last_m)
        if plan is None:
            return None
        imgs, refs = _media(obs)
        st, ft = (obs.state if obs else {}), (obs.t if obs else None)
        tm = ActionTiming(turn, 0, plan.code, frame_t=ft, request_t=now)
        tm.statement_start_t = tm.statement_done_t = tm.safety_start_t = now
        tm.extra = {"instant": True, "instant_kind": intent.kind}
        out = _TurnOut(instant=True)
        v = ctx.gate.assess(plan.code, images=imgs, frame_refs=refs, state=st)
        ps = ParsedStatement(0, plan.code, now, now)
        it = _ExecItem(ps, tm, ctx.abort, out, verdict=v)
        ctx.timings.append(tm)
        ctx.exec_q.put(it)
        it.done.wait()
        if plan.delta_xyz and out.exec_count > 0 and not out.errors and not out.denials:
            ctx.last_m = LastInstantMotion(
                ctx.clock.now(), plan.tool_name, plan.delta_xyz
            )
        return out

    def _run_model(
        self,
        ctx: _RunCtx,
        turn: int,
        u_txt: str,
        t_imgs: list[TurnImage],
        obs: ObsFrame | None,
        rem_s: float,
    ) -> _TurnOut:
        out, req_t = _TurnOut(), ctx.clock.now()
        ft, st = (obs.t, obs.state) if obs else (None, {})
        raw_imgs = tuple(i.png_bytes for i in t_imgs if i.png_bytes)
        refs = tuple(i.frame_ref for i in t_imgs if i.frame_ref)
        queued: list[_ExecItem] = []

        def _enq(stmt: ParsedStatement, ht: float | None) -> None:
            if ctx.abort.is_set():
                return
            first = not queued
            tm = ActionTiming(
                turn, stmt.index, stmt.source, frame_t=ft, request_t=req_t
            )
            tm.headers_t, tm.statement_start_t = ht, stmt.start_t
            tm.statement_done_t, tm.safety_start_t = stmt.done_t, ctx.clock.now()
            fut = ctx.gate.submit_assess(
                stmt.source, images=raw_imgs, frame_refs=refs, state=st
            )
            h, b = (ctx.p_hold, ctx.p_box) if first else (None, None)
            it = _ExecItem(stmt, tm, ctx.abort, out, fut=fut, hold=h, ebox=b)
            queued.append(it)
            ctx.timings.append(tm)
            ctx.exec_q.put(it)

        bkw = {
            "system_prompt": ctx.prompt,
            "user_text": u_txt,
            "images": t_imgs,
            "max_tokens": self._cfg.max_tokens,
            "timeout_s": rem_s,
        }
        if self._cfg.stream_statements:
            parser, ht, acc = IncrementalStatementParser(), None, []
            last_seq, obs_t = (obs.seq if obs else 0), (obs.t if obs else req_t)
            for ch in self._backend.stream_turn(**bkw):
                if ctx.abort.is_set():
                    break
                if ht is None and ch.headers_t is not None:
                    ht = ctx.clock.from_mono(ch.headers_t)
                if not ch.text:
                    continue
                acc.append(ch.text)
                for stmt in parser.feed(ch.text, now=ctx.clock.now()):
                    if ctx.observer is not None:
                        ptxt = "".join(acc)
                        ctx.observer.set_active_plan(ptxt)
                        mid = None
                        if ctx.ring is None:
                            mid = ctx.observer.check_mid_stream(ptxt, state=st)
                        elif (nw := ctx.ring.newest()) and nw.seq > last_seq:
                            if ctx.ring.changed_after(obs_t):
                                last_seq = nw.seq
                                mid = ctx.observer.check_mid_stream(
                                    ptxt, frame=nw, state=st
                                )
                        if mid is not None and mid.needs_replan:
                            ctx.abort.set()
                            out.interrupted, out.observer_reason = True, mid.reason
                            break
                    _enq(stmt, ht)
            if not ctx.abort.is_set():
                for stmt in parser.flush(now=ctx.clock.now()):
                    _enq(stmt, ht)
        else:
            res = self._backend.generate_turn(**bkw)
            if code := extract_code_block(res.text):
                ht = ctx.clock.from_mono(res.headers_t) if res.headers_t else None
                dt = ctx.clock.from_mono(res.done_t) if res.done_t else ctx.clock.now()
                _enq(ParsedStatement(0, code, ht or req_t, dt), ht)

        for it in queued:
            it.done.wait()
        if not queued and ctx.p_hold is not None:
            ctx.p_hold.wait()
            if ctx.p_box and ctx.p_box.get("triggered"):
                out.early_done, out.early_prob = True, ctx.p_box.get("prob")
        return out

    def _start_early(
        self,
        pool: ThreadPoolExecutor,
        task: str,
        obs: ObsFrame | None,
        st: Mapping[str, Any],
    ) -> tuple[threading.Event, dict[str, Any]]:
        hold, box = threading.Event(), {"triggered": False, "prob": None}
        thr = self._cfg.early_done_threshold
        assert thr is not None
        imgs, refs = _media(obs)

        def _check() -> None:
            try:
                ans = self._decider.decide(
                    [step_done(task)], text=task, images=imgs, frame_refs=refs, state=st
                )[0]
                p = ans.probability if ans.probability is not None else 0.0
                box["prob"], box["triggered"] = p, p >= thr
            except Exception:
                logger.warning("Speculative early_done check failed", exc_info=True)
            finally:
                hold.set()

        pool.submit(_check)
        return hold, box

    def _shutdown(
        self, ctx: _RunCtx, exec_th: threading.Thread, epool: ThreadPoolExecutor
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
        if ctx.observer is not None:
            ctx.observer.close()
        if ctx.owns_gate:
            ctx.gate.close()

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
        """Run the Silky streaming stateless code-policy loop until done or budget."""
        del dashboard_interaction
        max_t = min(max_turns, self._cfg.max_turns)
        ctx = self._setup(toolkit, system_prompt)
        deadline = time.monotonic() + self._cfg.max_seconds
        hist: list[HistoryEntry] = []
        fin: dict[str, Any] | None = None
        stop_reason, err_msg = "budget", None
        instant_hits = turns_used = 0
        early_trig, early_prob = False, None
        abort_lock, aborts = threading.Lock(), []

        def _on_cancel() -> None:
            with abort_lock:
                for ev in aborts:
                    ev.set()
            toolkit.cancel_active_and_wait()

        unreg = cancellation.register(_on_cancel) if cancellation else None
        exec_th = threading.Thread(
            target=self._exec_worker, args=(ctx,), name="rpent-exec", daemon=True
        )
        exec_th.start()
        epool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rpent-early")

        try:
            utt: str | None = user_message
            for turn in range(1, max_t + 1):
                if cancellation and cancellation.cancelled:
                    stop_reason = "cancelled"
                    break
                if (rem_s := deadline - time.monotonic()) <= 0:
                    stop_reason = "timeout"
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
                obs = self._capture(ctx)
                t_imgs, obs_st = _turn_images(obs, self._inf, ctx.sid, turn)
                if ctx.timings and ctx.timings[-1].feedback_t is None:
                    if ctx.timings[-1].exec_done_t is not None:
                        ctx.timings[-1].feedback_t = ctx.clock.now()

                ctx.abort = threading.Event()
                with abort_lock:
                    aborts[:] = [ctx.abort]
                if cancellation and cancellation.cancelled:
                    ctx.abort.set()
                    stop_reason = "cancelled"
                    break

                out = None
                if self._cfg.enable_instant and utt is not None:
                    out = self._run_instant(ctx, turn, utt, obs)
                if out is not None:
                    instant_hits += 1
                else:
                    note = utt if utt and utt != user_message else None
                    u_txt = build_turn_context(
                        task=user_message,
                        turn=turn,
                        history=hist,
                        observation_state=obs_st,
                        steering_note=note,
                    )
                    out = self._run_model(ctx, turn, u_txt, t_imgs, obs, rem_s)
                ctx.p_hold = ctx.p_box = utt = None

                if cancellation and cancellation.cancelled:
                    stop_reason = "cancelled"
                    break
                if out.early_done:
                    early_trig, early_prob = True, out.early_prob
                    stop_reason = "early_done"
                    break

                hist.append(out.to_entry(turn))
                inf = self._inf
                if inf and self._cfg.evict_on_turn_end and inf.config.evict_on_turn_end:
                    inf.evict_planner(session_id=ctx.sid, turn=turn)
                if out.finish_result is not None:
                    fin, stop_reason = out.finish_result, "finish"
                    break

                post = obs
                if ctx.ring is not None and out.exec_count > 0 and ctx.timings:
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
                        ctx.p_hold, ctx.p_box = self._start_early(
                            epool, user_message, post, pst
                        )
        except Exception as exc:
            err_msg, stop_reason = f"{type(exc).__name__}: {exc}", "planner_error"
            logger.exception("StatelessCodeLoop failed")
        finally:
            if unreg is not None:
                unreg()
            with abort_lock:
                for ev in aborts:
                    ev.set()
                aborts.clear()
            self._shutdown(ctx, exec_th, epool)

        sinfo = resolve_stop_info(
            None, reason=stop_reason, error=err_msg, finish_result=fin
        )
        msgs = [project_export_row(e) for e in hist]
        stats: dict[str, Any] = {
            "turns_used": turns_used,
            "statements_executed": sum(len(e.statements) for e in hist),
            "instant_hits": instant_hits,
            "safety_denials": sum(len(e.safety_denials) for e in hist),
            "observer_interrupts": sum(1 for e in hist if e.interrupted),
            "early_done_triggered": early_trig,
            "early_done_probability": early_prob,
            "environment_success": _safe_solved(toolkit),
            "stream_statements": self._cfg.stream_statements,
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
        (self._out_dir / "report.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False, default=str) + "\n", "utf-8"
        )
        return PlannerResult(
            finish_result=fin,
            messages=msgs,
            error=err_msg,
            stats=stats,
            stop_info=sinfo,
            stop_reason=stop_reason,
        )
