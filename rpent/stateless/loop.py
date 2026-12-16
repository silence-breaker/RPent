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

import inspect
import json
import math
import queue
import statistics
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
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
from rpent.inference.preupload import (
    VideoPreUploader,
    _is_static_ref_image,
    snapshot_video_payloads,
)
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
    TurnVideo,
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
    prefer_video_stream: bool = True
    preupload_media: bool = True
    tail_preplan: bool = True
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
    evicted: bool = False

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
class _PreplanTask:
    turn: int
    anchor_eef: tuple[float, ...] | None
    obs: ObsFrame | None
    obs_st: dict[str, Any]
    unstarted_at_launch: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    new_item: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    staged: list[tuple[ParsedStatement, ActionTiming, Future[SafetyVerdict]]] = field(
        default_factory=list
    )
    error: str | None = None


@dataclass
class _RunCtx:
    toolkit: Toolkit
    ring: ObservationRing | None
    clock: SessionClock
    gate: EmbodiedSafetyGate
    owns_gate: bool
    exec_q: queue.Queue[_ExecItem | None]
    observer: AsyncEnvironmentObserver | None
    uploader: VideoPreUploader | None
    ppool: ThreadPoolExecutor
    timings: list[ActionTiming]
    tool_params: dict[str, tuple[str, ...]]
    sid: str
    prompt: str
    task: str
    max_t: int
    deadline: float
    cancellation: PlannerCancellation | None
    hist: list[HistoryEntry] = field(default_factory=list)
    abort: threading.Event = field(default_factory=threading.Event)
    p_hold: threading.Event | None = None
    p_box: dict[str, Any] | None = None
    last_m: LastInstantMotion | None = None


def _accepts_videos(fn: Any) -> bool:
    params = inspect.signature(fn).parameters
    return "videos" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _frame_media(
    obs: ObsFrame | None,
) -> tuple[tuple[bytes, ...], tuple[str, ...], tuple[bytes, ...], tuple[str, ...]]:
    if obs is None:
        return (), (), (), ()
    vids, vrefs = snapshot_video_payloads(obs)
    if vids or vrefs:
        return (), (), vids, vrefs
    refs = (obs.frame_ref,) if obs.frame_ref else ()
    return obs.images, refs, (), ()


def _vec3_finite(cand: Any) -> tuple[float, ...] | None:
    if (
        isinstance(cand, Sequence)
        and not isinstance(cand, (str, bytes))
        and len(cand) >= 3
    ):
        vals = tuple(float(v) for v in cand[:3])
        if all(math.isfinite(v) for v in vals):
            return vals
    return None


def _extract_eef(obs: ObsFrame | None) -> tuple[float, ...] | None:
    if obs is None:
        return None
    if (v := _vec3_finite(obs.eef_pos)) is not None:
        return v
    if isinstance(obs.state, Mapping):
        rob = obs.state.get("robot")
        cands = (
            obs.state.get("eef_pos"),
            obs.state.get("ee_pos"),
            rob.get("eef_position_world_m") if isinstance(rob, Mapping) else None,
        )
        for cand in cands:
            if (v := _vec3_finite(cand)) is not None:
                return v
    return None


def _cursor_eef(obs: ObsFrame | None) -> tuple[float, ...] | None:
    if obs is not None and isinstance(obs.motion_cursor, Mapping):
        for key in ("predicted_eef", "target_eef"):
            if (v := _vec3_finite(obs.motion_cursor.get(key))) is not None:
                return v
    return None


def _anchor_eef(
    nw: ObsFrame | None, fallback: ObsFrame | None
) -> tuple[float, ...] | None:
    return _cursor_eef(nw) or _extract_eef(nw) or _extract_eef(fallback)


def _est_unstarted_wall_s(
    queued: Sequence[_ExecItem], timings: Sequence[ActionTiming]
) -> tuple[int, float]:
    durs = [
        tm.exec_done_t - tm.exec_start_t
        for tm in timings
        if tm.exec_start_t is not None
        and tm.exec_done_t is not None
        and (tm.exec_done_t - tm.exec_start_t) >= 0.2
    ]
    med_motion = statistics.median(durs) if durs else 3.0
    cnt, total = 0, 0.0
    for q_it in queued:
        if not q_it.done.is_set() and q_it.timing.exec_start_t is None:
            cnt += 1
            src = q_it.stmt.source.lstrip()
            if "robo.ground" in src and "move_" not in src:
                total += 1.2
            elif any(
                tok in src for tok in ("move_", "go(", "delta(", "mark(", "stroke(")
            ) or (
                "robo." in src and "robo.finish" not in src and "robo.ground" not in src
            ):
                total += med_motion
            else:
                total += 0.02
    return cnt, total


def _safe_solved(tk: Toolkit) -> bool | None:
    try:
        raw = tk.solved()
    except NotImplementedError:
        return None
    return None if raw is None else bool(raw)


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
        self._stream_videos = _accepts_videos(backend.stream_turn)
        self._batch_videos = _accepts_videos(backend.generate_turn)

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
    ) -> _RunCtx:
        is_cp = isinstance(tk, CodePolicyTools)
        decls = tk.robot_tools() if is_cp else tk.list_tools()
        ring = self._ring if self._ring is not None else tk.observation_ring
        clock = self._clock or tk.session_clock or SessionClock()
        raw_b = tk.workspace_safety_bounds()
        b = self._bounds or (WorkspaceBounds.from_mapping(raw_b) if raw_b else None)
        if self._bounds is None and b is not None and not self._cfg.stream_statements:
            cap = tk.max_calls if is_cp else b.max_calls_per_statement
            b = replace(b, max_calls_per_statement=max(b.max_calls_per_statement, cap))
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
        uploader: VideoPreUploader | None = None
        if self._cfg.preupload_media:
            uploader = VideoPreUploader(inference_ctx=self._inf, clock=clock)
            if ring is not None:
                uploader.attach(ring)
        ppool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rpent-preplan")
        tp = {d.name: tuple(d.args_schema.model_fields) for d in decls}
        sid = f"stateless-{int(clock.t0_wall * 1000)}"
        q: queue.Queue[_ExecItem | None] = queue.Queue(16)
        return _RunCtx(
            tk,
            ring,
            clock,
            gate,
            self._gate is None,
            q,
            obs,
            uploader,
            ppool,
            [],
            tp,
            sid,
            prompt,
            task,
            max_t,
            deadline,
            cancellation,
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

    def _turn_media(
        self, ctx: _RunCtx, obs: ObsFrame | None, turn: int
    ) -> tuple[
        list[TurnImage], list[TurnVideo], dict[str, Any], float | None, float | None
    ]:
        if obs is None:
            return [], [], {}, None, None
        st = dict(obs.state)
        if obs.eef_pos is not None:
            st.setdefault("eef_pos", list(obs.eef_pos))
        ms, prefer_v = obs.image_metas, self._cfg.prefer_video_stream
        t_vids: list[TurnVideo] = []
        t_imgs: list[TurnImage] = []
        if ctx.uploader is not None:
            s_imgs, s_vids, p0, p1 = ctx.uploader.resolve_frame_media(
                obs, prefer_video=prefer_v
            )
            if prefer_v:
                by_cam = {c.camera: c for c in obs.videos}
                for sm in s_vids:
                    c = by_cam.get(sm.camera)
                    t_vids.append(
                        TurnVideo(
                            sm.camera,
                            b"",
                            sm.url,
                            c.fps if c else 10,
                            c.num_frames if c else 0,
                        )
                    )
            if (
                not t_vids
                and obs.images
                and obs.frame_ref is None
                and not any(m.remote_uploaded for m in s_imgs)
                and (refs := _upload_obs_fallback(obs, self._inf, ctx.sid, turn, st))
            ):
                for i, png in enumerate(obs.images):
                    meta = dict(ms[i]) if i < len(ms) else {}
                    cam = str(meta.get("camera", f"cam_{i}"))
                    t_imgs.append(TurnImage(cam, png, refs.get(cam), meta))
                return t_imgs, t_vids, st, p0, p1
            metas = {
                str(ms[i].get("camera", f"cam_{i}")): dict(ms[i])
                for i in range(len(ms))
                if isinstance(ms[i], Mapping)
            }
            t_imgs = [
                TurnImage(m.camera, b"", m.url, metas.get(m.camera, {})) for m in s_imgs
            ]
            return t_imgs, t_vids, st, p0, p1

        if prefer_v and obs.videos:
            vmap = obs.video_refs.copy()
            for c in obs.videos:
                ref = vmap.get(c.camera) or c.video_ref
                t_vids.append(
                    TurnVideo(
                        c.camera, b"" if ref else c.mp4_bytes, ref, c.fps, c.num_frames
                    )
                )
        refs = {} if t_vids else _upload_obs_fallback(obs, self._inf, ctx.sid, turn, st)
        for i, png in enumerate(obs.images):
            meta = dict(ms[i]) if i < len(ms) else {}
            cam = str(meta.get("camera", f"cam_{i}"))
            if t_vids and not _is_static_ref_image(cam, meta):
                continue
            ref = refs.get(cam) or (obs.frame_ref if i == 0 else None)
            t_imgs.append(TurnImage(cam, png, ref, meta))
        return t_imgs, t_vids, st, None, None

    def _evict_once(self, ctx: _RunCtx, turn: int, out: _TurnOut) -> None:
        if out.evicted:
            return
        inf = self._inf
        if inf and self._cfg.evict_on_turn_end and inf.config.evict_on_turn_end:
            inf.evict_planner(session_id=ctx.sid, turn=turn)
            out.evicted = True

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
        imgs, refs, vids, vrefs = _frame_media(obs)
        st = dict(obs.state) if obs else {}
        if obs is not None and obs.eef_pos is not None:
            st.setdefault("eef_pos", list(obs.eef_pos))
        ft = obs.t if obs else None
        tm = ActionTiming(turn, 0, plan.code, frame_t=ft, request_t=now)
        tm.statement_start_t = tm.statement_done_t = tm.safety_start_t = now
        tm.extra = {"instant": True, "instant_kind": intent.kind}
        out = _TurnOut(instant=True)
        v = ctx.gate.assess(
            plan.code,
            images=imgs,
            frame_refs=refs,
            videos=vids,
            video_refs=vrefs,
            state=st,
        )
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

    def _pump_backend(
        self,
        ctx: _RunCtx,
        *,
        turn: int,
        u_txt: str,
        t_imgs: list[TurnImage],
        t_vids: list[TurnVideo],
        obs: ObsFrame | None,
        obs_st: Mapping[str, Any],
        p0: float | None,
        p1: float | None,
        rem_s: float,
        stop_ev: threading.Event,
        on_ready: Callable[
            [ParsedStatement, ActionTiming, Future[SafetyVerdict]], None
        ],
        on_stream_stmt: Callable[[str], bool] | None = None,
        preplanned: bool = False,
    ) -> None:
        req_t = ctx.clock.now()
        ft = obs.t if obs is not None else None
        p0_c = min(p0, req_t) if p0 is not None else None
        p1_c = min(p1, req_t) if p1 is not None else None
        obs_vids, obs_vrefs = snapshot_video_payloads(obs)
        if obs_vids or obs_vrefs:
            s_imgs, s_refs, s_vids, s_vrefs = (), (), obs_vids, obs_vrefs
        else:
            s_imgs = tuple(i.png_bytes for i in t_imgs if i.png_bytes)
            s_refs = tuple(i.frame_ref for i in t_imgs if i.frame_ref)
            s_vids = tuple(v.mp4_bytes for v in t_vids if v.mp4_bytes)
            s_vrefs = tuple(v.video_ref for v in t_vids if v.video_ref)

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

        bkw: dict[str, Any] = {
            "system_prompt": ctx.prompt,
            "user_text": u_txt,
            "images": t_imgs,
            "max_tokens": self._cfg.max_tokens,
            "timeout_s": rem_s,
        }
        if self._cfg.stream_statements:
            if self._stream_videos:
                bkw["videos"] = t_vids
            parser, ht, acc = IncrementalStatementParser(), None, []
            stream = self._backend.stream_turn(**bkw)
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
            finally:
                if isinstance(stream, Generator):
                    stream.close()
            if not stop_ev.is_set():
                for stmt in parser.flush(now=ctx.clock.now()):
                    _emit(stmt, ht)
        else:
            if self._batch_videos:
                bkw["videos"] = t_vids
            res = self._backend.generate_turn(**bkw)
            if not stop_ev.is_set() and (code := extract_code_block(res.text)):
                ht = ctx.clock.from_mono(res.headers_t) if res.headers_t else None
                dt = ctx.clock.from_mono(res.done_t) if res.done_t else ctx.clock.now()
                _emit(ParsedStatement(0, code, ht or req_t, dt), ht)

    def _should_start_preplan(
        self, ctx: _RunCtx, turn: int, queued: list[_ExecItem], start_seq: int
    ) -> bool:
        if not self._cfg.tail_preplan or turn >= ctx.max_t or ctx.abort.is_set():
            return False
        if ctx.cancellation is not None and ctx.cancellation.cancelled:
            return False
        unfinished = sum(1 for q_it in queued if not q_it.done.is_set())
        if unfinished == 0 or not any(
            q_it.timing.exec_start_t is not None and not q_it.done.is_set()
            for q_it in queued
        ):
            return False
        unstarted_cnt, est_unstarted_s = _est_unstarted_wall_s(queued, ctx.timings)
        if unstarted_cnt > 3:
            return False
        if ctx.ring is not None:
            nw = ctx.ring.newest()
            if nw is None or nw.seq <= start_seq:
                return False
            mc = nw.motion_cursor if isinstance(nw.motion_cursor, Mapping) else {}
            rem = mc.get("wall_remaining_s")
            if not (isinstance(rem, (int, float)) and math.isfinite(rem)):
                rem = mc.get("remaining_s")
            if isinstance(rem, (int, float)) and math.isfinite(rem):
                return (
                    max(0.0, float(rem)) + est_unstarted_s
                ) <= self._cfg.tail_preplan_lead_s
        return unfinished <= 2

    def _start_tail_preplan(
        self,
        ctx: _RunCtx,
        next_turn: int,
        queued: list[_ExecItem],
        fallback_obs: ObsFrame | None,
    ) -> _PreplanTask:
        nw = ctx.ring.newest() if ctx.ring is not None else None
        obs = nw if nw is not None else fallback_obs
        anchor = _anchor_eef(nw, obs)
        prov = HistoryEntry(
            turn=next_turn - 1,
            statements=tuple(q_it.stmt.source for q_it in queued),
            extra={"provisional": True},
        )
        hist_snap = [*ctx.hist, prov]
        unstarted_cnt, _ = _est_unstarted_wall_s(queued, ctx.timings)
        task = _PreplanTask(
            next_turn,
            anchor,
            obs,
            dict(obs.state) if obs else {},
            unstarted_at_launch=unstarted_cnt,
        )

        def _stage(
            stmt: ParsedStatement, tm: ActionTiming, fut: Future[SafetyVerdict]
        ) -> None:
            with task.lock:
                task.staged.append((stmt, tm, fut))
                task.new_item.set()

        def _worker() -> None:
            try:
                if task.cancel.is_set():
                    return
                t_imgs, t_vids, obs_st, p0, p1 = self._turn_media(ctx, obs, next_turn)
                if anchor is not None and unstarted_cnt == 0:
                    obs_st["predicted_eef"] = list(anchor)
                task.obs_st = obs_st
                u_txt = build_turn_context(
                    task=ctx.task,
                    turn=next_turn,
                    history=hist_snap,
                    observation_state=obs_st,
                )
                rem_s = max(0.05, ctx.deadline - time.monotonic())
                self._pump_backend(
                    ctx,
                    turn=next_turn,
                    u_txt=u_txt,
                    t_imgs=t_imgs,
                    t_vids=t_vids,
                    obs=obs,
                    obs_st=obs_st,
                    p0=p0,
                    p1=p1,
                    rem_s=rem_s,
                    stop_ev=task.cancel,
                    on_ready=_stage,
                    preplanned=True,
                )
            except Exception as exc:
                task.error = f"{type(exc).__name__}: {exc}"
                logger.warning("Tail pre-plan for turn %d failed: %s", next_turn, exc)
            finally:
                with task.lock:
                    task.done.set()
                    task.new_item.set()

        ctx.ppool.submit(_worker)
        return task

    def _enqueue_item(
        self,
        ctx: _RunCtx,
        queued: list[_ExecItem],
        out: _TurnOut,
        stmt: ParsedStatement,
        tm: ActionTiming,
        fut: Future[SafetyVerdict],
    ) -> None:
        h, b = (ctx.p_hold, ctx.p_box) if not queued else (None, None)
        it = _ExecItem(stmt, tm, ctx.abort, out, fut=fut, hold=h, ebox=b)
        queued.append(it)
        ctx.timings.append(tm)
        ctx.exec_q.put(it)

    def _finish_turn_exec(
        self,
        ctx: _RunCtx,
        turn: int,
        queued: list[_ExecItem],
        out: _TurnOut,
        obs: ObsFrame | None,
        start_seq: int,
    ) -> _PreplanTask | None:
        self._evict_once(ctx, turn, out)
        next_pp: _PreplanTask | None = None
        for it in queued:
            while not it.done.is_set():
                if next_pp is None and self._should_start_preplan(
                    ctx, turn, queued, start_seq
                ):
                    next_pp = self._start_tail_preplan(ctx, turn + 1, queued, obs)
                it.done.wait(timeout=0.02)
        if not queued and ctx.p_hold is not None:
            ctx.p_hold.wait()
            if ctx.p_box and ctx.p_box.get("triggered"):
                out.early_done, out.early_prob = True, ctx.p_box.get("prob")
        return next_pp

    def _run_model(
        self,
        ctx: _RunCtx,
        turn: int,
        u_txt: str,
        t_imgs: list[TurnImage],
        t_vids: list[TurnVideo],
        obs: ObsFrame | None,
        obs_st: Mapping[str, Any],
        p0: float | None,
        p1: float | None,
        rem_s: float,
    ) -> tuple[_TurnOut, _PreplanTask | None]:
        out, queued = _TurnOut(), []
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

        self._pump_backend(
            ctx,
            turn=turn,
            u_txt=u_txt,
            t_imgs=t_imgs,
            t_vids=t_vids,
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
        self, ctx: _RunCtx, preplan: _PreplanTask, turn: int, obs: ObsFrame | None
    ) -> tuple[_TurnOut, _PreplanTask | None]:
        out, queued, idx = _TurnOut(), [], 0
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

    def _preplan_valid(self, ctx: _RunCtx, preplan: _PreplanTask) -> bool:
        with preplan.lock:
            if preplan.done.is_set() and (preplan.error or not preplan.staged):
                return False
        if (
            preplan.unstarted_at_launch == 0
            and preplan.anchor_eef is not None
            and ctx.ring is not None
        ):
            nw_end = ctx.ring.newest()
            actual = _extract_eef(nw_end)
            expected = _cursor_eef(nw_end) or preplan.anchor_eef
            if actual is not None:
                drift = math.dist(expected[:3], actual[:3])
                if drift > self._cfg.tail_drift_tolerance_m:
                    logger.info(
                        "Tail pre-plan rollback: EEF drift %.4fm > %.4fm",
                        drift,
                        self._cfg.tail_drift_tolerance_m,
                    )
                    return False
        return True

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
        imgs, refs, vids, vrefs = _frame_media(obs)

        def _check() -> None:
            try:
                ans = self._decider.decide(
                    [step_done(task)],
                    text=task,
                    images=imgs,
                    frame_refs=refs,
                    videos=vids,
                    video_refs=vrefs,
                    state=st,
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
        ctx.ppool.shutdown(wait=True)
        if ctx.uploader is not None:
            ctx.uploader.close()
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
        deadline = time.monotonic() + self._cfg.max_seconds
        ctx = self._setup(
            toolkit, system_prompt, user_message, max_t, deadline, cancellation
        )
        hist = ctx.hist
        fin: dict[str, Any] | None = None
        stop_reason, err_msg = "budget", None
        instant_hits = turns_used = preplan_hits = preplan_discards = 0
        early_trig, early_prob = False, None
        abort_lock, aborts = threading.Lock(), []
        pending_pp: _PreplanTask | None = None

        def _discard_pp(pp: _PreplanTask | None) -> None:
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
            target=self._exec_worker, args=(ctx,), name="rpent-exec", daemon=True
        )
        exec_th.start()
        epool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rpent-early")

        try:
            utt: str | None = user_message
            for turn in range(1, max_t + 1):
                if cancellation and cancellation.cancelled:
                    _discard_pp(pending_pp)
                    pending_pp = None
                    stop_reason = "cancelled"
                    break
                if (rem_s := deadline - time.monotonic()) <= 0:
                    _discard_pp(pending_pp)
                    pending_pp = None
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
                obs = self._capture(ctx)
                if ctx.timings and ctx.timings[-1].feedback_t is None:
                    if ctx.timings[-1].exec_done_t is not None:
                        ctx.timings[-1].feedback_t = ctx.clock.now()

                ctx.abort = threading.Event()
                with abort_lock:
                    aborts[:] = [ctx.abort]
                if cancellation and cancellation.cancelled:
                    ctx.abort.set()
                    _discard_pp(pending_pp)
                    pending_pp = None
                    stop_reason = "cancelled"
                    break

                use_pp: _PreplanTask | None = None
                if pending_pp is not None:
                    cand, pending_pp = pending_pp, None
                    if (
                        utt is None
                        and cand.turn == turn
                        and self._preplan_valid(ctx, cand)
                    ):
                        use_pp = cand
                    else:
                        _discard_pp(cand)

                out: _TurnOut | None = None
                next_pp: _PreplanTask | None = None
                obs_st: dict[str, Any] = dict(obs.state) if obs else {}
                if use_pp is not None:
                    preplan_hits += 1
                    obs_st = use_pp.obs_st or obs_st
                    out, next_pp = self._run_preplanned(ctx, use_pp, turn, obs)
                else:
                    if self._cfg.enable_instant and utt is not None:
                        out = self._run_instant(ctx, turn, utt, obs)
                    if out is not None:
                        instant_hits += 1
                    else:
                        t_imgs, t_vids, obs_st, p0, p1 = self._turn_media(
                            ctx, obs, turn
                        )
                        note = utt if utt and utt != user_message else None
                        u_txt = build_turn_context(
                            task=user_message,
                            turn=turn,
                            history=hist,
                            observation_state=obs_st,
                            steering_note=note,
                        )
                        out, next_pp = self._run_model(
                            ctx, turn, u_txt, t_imgs, t_vids, obs, obs_st, p0, p1, rem_s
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

                hist.append(out.to_entry(turn))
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
                        ctx.p_hold, ctx.p_box = self._start_early(
                            epool, user_message, post, pst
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
            "tail_preplan_hits": preplan_hits,
            "tail_preplan_discards": preplan_discards,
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
