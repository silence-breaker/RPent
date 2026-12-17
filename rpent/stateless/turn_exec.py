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

"""Per-turn execution, stream pumping, Dual-Track media Staging, and instant micro-actions."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from rpent.code_policy import CodePolicyTools
from rpent.inference import (
    Decider,
    InferenceContext,
    OmniVideoStreamSession,
    VideoPreUploader,
    resolve_observer_media,
    step_done,
)
from rpent.planner.base import PlannerCancellation
from rpent.session import ActionTiming, ObservationRing, ObsFrame, SessionClock
from rpent.stateless.async_observer import AsyncEnvironmentObserver
from rpent.stateless.contracts import PYTHON_TOOL_NAME, StatelessBackend, TurnImage
from rpent.stateless.history import HistoryEntry
from rpent.stateless.instant import LastInstantMotion, parse_instant, plan_instant
from rpent.stateless.safety_gate import EmbodiedSafetyGate, SafetyVerdict
from rpent.stateless.stream_parser import IncrementalStatementParser, ParsedStatement
from rpent.tools import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("stateless.turn_exec")


@dataclass
class TurnOutcome:
    """Mutable outcome accumulated during a single planner/execution turn."""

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
    evicted: bool = False

    def to_entry(self, turn: int) -> HistoryEntry:
        """Convert this turn outcome into a compact ``HistoryEntry``."""
        err = "; ".join(self.errors) if self.errors else None
        return HistoryEntry(
            turn,
            tuple(self.stmts),
            "".join(self.stdout),
            err,
            self.interrupted,
            self.observer_reason,
            tuple(self.denials),
            self.last_tool_result,
            self.instant,
        )


@dataclass
class ExecItem:
    """Queued statement execution work item shared with the background worker."""

    stmt: ParsedStatement
    timing: ActionTiming
    abort: threading.Event
    out: TurnOutcome
    fut: Future[SafetyVerdict] | None = None
    verdict: SafetyVerdict | None = None
    hold: threading.Event | None = None
    ebox: dict[str, Any] | None = None
    done: threading.Event = field(default_factory=threading.Event)


@dataclass
class LoopContext:
    """Per-run execution state shared across helper functions of ``StatelessCodeLoop``."""

    toolkit: Toolkit
    ring: ObservationRing | None
    clock: SessionClock
    decider: Decider
    gate: EmbodiedSafetyGate
    owns_gate: bool
    exec_q: queue.Queue[ExecItem | None]
    observer: AsyncEnvironmentObserver | None
    uploader: VideoPreUploader
    ppool: ThreadPoolExecutor
    timings: list[ActionTiming]
    tool_params: dict[str, tuple[str, ...]]
    sid: str
    prompt: str
    task: str
    max_t: int
    deadline: float
    cancellation: PlannerCancellation | None
    omni_session: OmniVideoStreamSession | None = None
    hist: list[HistoryEntry] = field(default_factory=list)
    abort: threading.Event = field(default_factory=threading.Event)
    p_hold: threading.Event | None = None
    p_box: dict[str, Any] | None = None
    last_m: LastInstantMotion | None = None


def setup_loop_observer_transport(
    *,
    inference_ctx: InferenceContext | None,
    ring: ObservationRing | None,
    clock: SessionClock,
    base_decider: Decider,
    explicit_decider: bool,
    timeout_s: float = 5.0,
) -> tuple[Decider, OmniVideoStreamSession | None, VideoPreUploader]:
    """Wire live ``vllm-omni`` video streaming when advertised, else clip pre-upload."""
    omni_sess: OmniVideoStreamSession | None = None
    decider = base_decider
    if not explicit_decider and inference_ctx is not None:
        omni_sess = inference_ctx.build_omni_stream_session()
        if omni_sess is not None:
            if ring is not None:
                omni_sess.attach(ring)
            decider = inference_ctx.build_decider(
                omni_session=omni_sess, timeout_s=timeout_s
            )
    uploader = VideoPreUploader(
        inference_ctx=inference_ctx,
        clock=clock,
        encode_observer_clips=omni_sess is None,
    )
    if ring is not None:
        uploader.attach(ring)
    return decider, omni_sess, uploader


def capture_observation(ctx: LoopContext) -> ObsFrame | None:
    """Return the latest ``ObservationRing`` frame or capture a fresh host snapshot."""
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


def _upload_obs_fallback(
    obs: ObsFrame,
    inf: InferenceContext | None,
    sid: str,
    turn: int,
    st: dict[str, Any],
) -> dict[str, str]:
    if not (
        inf and inf.supports_observation_store and obs.images and obs.frame_ref is None
    ):
        return {}
    ms = obs.image_metas
    cams = [
        str(ms[i].get("camera", f"cam_{i}")) if i < len(ms) else f"cam_{i}"
        for i in range(len(obs.images))
    ]
    fs = dict(zip(cams, obs.images, strict=True))
    kw = {"observation_id": f"{sid}-t{turn}-s{obs.seq}", "seq": obs.seq, "state": st}
    up = inf.put_observation(sid, frames=fs, timestamp_s=obs.t, **kw)
    return up.frame_refs if up is not None else {}


def prepare_turn_media(
    ctx: LoopContext,
    inf: InferenceContext | None,
    obs: ObsFrame | None,
    turn: int,
) -> tuple[list[TurnImage], dict[str, Any], float | None, float | None]:
    """Resolve pre-uploaded planner PNGs and perception timing for ``turn``."""
    if obs is None:
        return [], {}, None, None
    st = dict(obs.state)
    if obs.eef_pos is not None:
        st.setdefault("eef_pos", list(obs.eef_pos))
    ms = obs.image_metas
    s_imgs, p0, p1 = ctx.uploader.resolve_planner_images(obs)
    if (
        obs.images
        and obs.frame_ref is None
        and not any(m.remote_uploaded for m in s_imgs)
        and (refs := _upload_obs_fallback(obs, inf, ctx.sid, turn, st))
    ):
        imgs_fb: list[TurnImage] = []
        for i, png in enumerate(obs.images):
            meta = dict(ms[i]) if i < len(ms) else {}
            cam = str(meta.get("camera", f"cam_{i}"))
            imgs_fb.append(TurnImage(cam, png, refs.get(cam), meta))
        return imgs_fb, st, p0, p1
    metas = {
        str(ms[i].get("camera", f"cam_{i}")): dict(ms[i])
        for i in range(len(ms))
        if isinstance(ms[i], Mapping)
    }
    t_imgs = [TurnImage(m.camera, b"", m.url, metas.get(m.camera, {})) for m in s_imgs]
    return t_imgs, st, p0, p1


def exec_one(ctx: LoopContext, it: ExecItem) -> None:
    """Await safety verdict, execute one statement in the REPL worker, and record telemetry."""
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


def exec_worker(ctx: LoopContext) -> None:
    """Drain ``ctx.exec_q`` sequentially until sentinel ``None`` arrives."""
    while (item := ctx.exec_q.get()) is not None:
        try:
            exec_one(ctx, item)
        finally:
            item.done.set()


def run_instant_turn(
    ctx: LoopContext, turn: int, utt: str, obs: ObsFrame | None
) -> TurnOutcome | None:
    """Attempt Tier-0 deterministic instant micro-action execution for ``utt``."""
    now = ctx.clock.now()
    intent = parse_instant(utt, last_motion=ctx.last_m, now=now)
    if intent is None:
        return None
    plan = plan_instant(intent, ctx.tool_params, last_motion=ctx.last_m)
    if plan is None:
        return None
    use_clips = ctx.omni_session is None and not getattr(
        ctx.decider, "streams_live_video", False
    )
    imgs, refs, vids, vrefs = resolve_observer_media(obs, include_videos=use_clips)
    st = dict(obs.state) if obs else {}
    if obs is not None and obs.eef_pos is not None:
        st.setdefault("eef_pos", list(obs.eef_pos))
    tm = ActionTiming(turn, 0, plan.code, frame_t=obs.t if obs else None, request_t=now)
    tm.statement_start_t = tm.statement_done_t = tm.safety_start_t = now
    tm.extra = {"instant": True, "instant_kind": intent.kind}
    out = TurnOutcome(instant=True)
    v = ctx.gate.assess(
        plan.code,
        images=imgs,
        frame_refs=refs,
        videos=vids,
        video_refs=vrefs,
        state=st,
    )
    it = ExecItem(
        ParsedStatement(0, plan.code, now, now), tm, ctx.abort, out, verdict=v
    )
    ctx.timings.append(tm)
    ctx.exec_q.put(it)
    it.done.wait()
    if plan.delta_xyz and out.exec_count > 0 and not out.errors and not out.denials:
        ctx.last_m = LastInstantMotion(ctx.clock.now(), plan.tool_name, plan.delta_xyz)
    return out


def pump_stream(
    ctx: LoopContext,
    *,
    backend: StatelessBackend,
    max_tokens: int,
    turn: int,
    u_txt: str,
    t_imgs: list[TurnImage],
    obs: ObsFrame | None,
    obs_st: Mapping[str, Any],
    p0: float | None,
    p1: float | None,
    rem_s: float,
    stop_ev: threading.Event,
    on_ready: Callable[[ParsedStatement, ActionTiming, Future[SafetyVerdict]], None],
    on_stream_stmt: Callable[[str], bool] | None = None,
    preplanned: bool = False,
) -> None:
    """Stream SSE tokens from ``backend``, parse statements, and submit safety checks."""
    req_t = ctx.clock.now()
    ft = obs.t if obs is not None else None
    p0_c = min(p0, req_t) if p0 is not None else None
    p1_c = min(p1, req_t) if p1 is not None else None
    use_clips = ctx.omni_session is None and not getattr(
        ctx.decider, "streams_live_video", False
    )
    s_imgs, s_refs, s_vids, s_vrefs = resolve_observer_media(
        obs, turn_images=t_imgs, include_videos=use_clips
    )

    def _emit(stmt: ParsedStatement, ht: float | None) -> None:
        if stop_ev.is_set():
            return
        tm = ActionTiming(
            turn,
            stmt.index,
            stmt.source,
            frame_t=ft,
            perception_start_t=p0_c,
            perception_done_t=p1_c,
            request_t=req_t,
        )
        tm.headers_t, tm.statement_start_t = ht, stmt.start_t
        tm.statement_done_t, tm.safety_start_t = stmt.done_t, ctx.clock.now()
        if preplanned:
            tm.extra["tail_preplanned"] = True
        fut = ctx.gate.submit_assess(
            stmt.source,
            images=s_imgs,
            frame_refs=s_refs,
            videos=s_vids,
            video_refs=s_vrefs,
            state=obs_st,
        )
        on_ready(stmt, tm, fut)

    parser, ht, acc = IncrementalStatementParser(), None, []
    stream = backend.stream_turn(
        system_prompt=ctx.prompt,
        user_text=u_txt,
        images=t_imgs,
        max_tokens=max_tokens,
        timeout_s=rem_s,
    )
    try:
        for ch in stream:
            if stop_ev.is_set():
                break
            if ht is None and ch.headers_t is not None:
                ht = ctx.clock.from_mono(ch.headers_t)
            if not ch.text:
                continue
            acc.append(ch.text)
            for stmt in parser.feed(ch.text, now=ctx.clock.now()):
                if on_stream_stmt is not None and on_stream_stmt("".join(acc)):
                    break
                _emit(stmt, ht)
            if stop_ev.is_set():
                break
    finally:
        if isinstance(stream, Generator):
            stream.close()
    if not stop_ev.is_set():
        for stmt in parser.flush(now=ctx.clock.now()):
            _emit(stmt, ht)


def start_early_done_check(
    pool: ThreadPoolExecutor,
    decider: Decider,
    threshold: float,
    task: str,
    obs: ObsFrame | None,
    st: Mapping[str, Any],
) -> tuple[threading.Event, dict[str, Any]]:
    """Run speculative background ``step_done`` evaluation for the next turn."""
    hold, box = threading.Event(), {"triggered": False, "prob": None}
    use_clips = not getattr(decider, "streams_live_video", False)
    imgs, refs, vids, vrefs = resolve_observer_media(obs, include_videos=use_clips)

    def _check() -> None:
        try:
            ans = decider.decide(
                [step_done(task)],
                text=task,
                images=imgs,
                frame_refs=refs,
                videos=vids,
                video_refs=vrefs,
                state=st,
            )[0]
            p = ans.probability if ans.probability is not None else 0.0
            box["prob"], box["triggered"] = p, p >= threshold
        except Exception:
            logger.warning("Speculative early_done check failed", exc_info=True)
        finally:
            hold.set()

    pool.submit(_check)
    return hold, box
