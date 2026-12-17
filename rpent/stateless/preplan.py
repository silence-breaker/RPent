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

"""Cross-turn tail pre-planning and EEF-drift rollback helpers."""

from __future__ import annotations

import ast
import math
import statistics
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from rpent.session import ActionTiming, ObservationRing, ObsFrame
from rpent.stateless.history import HistoryEntry, build_turn_context
from rpent.stateless.safety_gate import SafetyVerdict
from rpent.stateless.stream_parser import ParsedStatement
from rpent.utils.logging import get_logger

logger = get_logger("stateless.preplan")
_NON_MOTION_TOOLS = frozenset(
    "finish observe snapshot status state read get_state get_pose "
    "list_objects describe ground view_env_state".split()
)


@dataclass
class PreplanTask:
    """Background next-turn pre-planning state overlapped with active execution."""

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


def extract_obs_eef(obs: ObsFrame | None) -> tuple[float, ...] | None:
    """Extract the finite 3D end-effector coordinate from ``obs``, if available."""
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


def anchor_eef(
    newest: ObsFrame | None, fallback: ObsFrame | None
) -> tuple[float, ...] | None:
    """Return predicted/target cursor EEF or fallback observed EEF for drift checks."""
    return _cursor_eef(newest) or extract_obs_eef(newest) or extract_obs_eef(fallback)


def _statement_wall_s(source: str, med_motion: float) -> float:
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return 0.02
    attrs = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "robo"
    ]
    if not attrs:
        return 0.02
    if any(a not in _NON_MOTION_TOOLS for a in attrs):
        return med_motion
    if "ground" in attrs:
        return 1.2
    return 0.02


def estimate_unstarted_wall_s(
    queued: Sequence[Any], timings: Sequence[ActionTiming]
) -> tuple[int, float]:
    """Estimate count and expected wall duration of queued unstarted statements."""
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
            total += _statement_wall_s(q_it.stmt.source, med_motion)
    return cnt, total


def should_start_preplan(
    *,
    lead_s: float,
    turn: int,
    max_turns: int,
    aborted: bool,
    cancelled: bool,
    queued: Sequence[Any],
    timings: Sequence[ActionTiming],
    ring: ObservationRing | None,
    start_seq: int,
) -> bool:
    """Return ``True`` when the active turn is within ``lead_s`` of completion."""
    if lead_s <= 0.0 or turn >= max_turns or aborted or cancelled:
        return False
    unfinished = sum(1 for q_it in queued if not q_it.done.is_set())
    if unfinished == 0 or not any(
        q_it.timing.exec_start_t is not None and not q_it.done.is_set()
        for q_it in queued
    ):
        return False
    unstarted_cnt, est_unstarted_s = estimate_unstarted_wall_s(queued, timings)
    if unstarted_cnt > 3:
        return False
    if ring is not None:
        nw = ring.newest()
        if nw is None or nw.seq <= start_seq:
            return False
        mc = nw.motion_cursor if isinstance(nw.motion_cursor, Mapping) else {}
        rem = mc.get("wall_remaining_s")
        if not (isinstance(rem, (int, float)) and math.isfinite(rem)):
            rem = mc.get("remaining_s")
        if isinstance(rem, (int, float)) and math.isfinite(rem):
            return (max(0.0, float(rem)) + est_unstarted_s) <= lead_s
    return unfinished <= 2


def is_preplan_valid(
    ring: ObservationRing | None,
    preplan: PreplanTask,
    *,
    drift_tolerance_m: float,
) -> bool:
    """Verify a speculative pre-plan is non-empty and within EEF drift tolerance."""
    with preplan.lock:
        if preplan.done.is_set() and (preplan.error or not preplan.staged):
            return False
    if (
        preplan.unstarted_at_launch == 0
        and preplan.anchor_eef is not None
        and ring is not None
    ):
        nw_end = ring.newest()
        actual = extract_obs_eef(nw_end)
        expected = _cursor_eef(nw_end) or preplan.anchor_eef
        if actual is not None:
            drift = math.dist(expected[:3], actual[:3])
            if drift > drift_tolerance_m:
                logger.info(
                    "Tail pre-plan rollback: EEF drift %.4fm > %.4fm",
                    drift,
                    drift_tolerance_m,
                )
                return False
    return True


def launch_tail_preplan(
    *,
    pool: ThreadPoolExecutor,
    ring: ObservationRing | None,
    timings: Sequence[ActionTiming],
    history: Sequence[HistoryEntry],
    task_text: str,
    next_turn: int,
    queued: Sequence[Any],
    fallback_obs: ObsFrame | None,
    deadline: float,
    turn_media_fn: Callable[
        [ObsFrame | None, int],
        tuple[list[Any], dict[str, Any], float | None, float | None],
    ],
    pump_stream_fn: Callable[..., None],
) -> PreplanTask:
    """Launch background streaming pre-planning for ``next_turn``."""
    nw = ring.newest() if ring is not None else None
    obs = nw if nw is not None else fallback_obs
    anchor = anchor_eef(nw, obs)
    prov = HistoryEntry(
        turn=next_turn - 1,
        statements=tuple(q_it.stmt.source for q_it in queued),
        extra={"provisional": True},
    )
    hist_snap = [*history, prov]
    unstarted_cnt, _ = estimate_unstarted_wall_s(queued, timings)
    task = PreplanTask(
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
            t_imgs, obs_st, p0, p1 = turn_media_fn(obs, next_turn)
            if anchor is not None and unstarted_cnt == 0:
                obs_st["predicted_eef"] = list(anchor)
            task.obs_st = obs_st
            u_txt = build_turn_context(
                task=task_text,
                turn=next_turn,
                history=hist_snap,
                observation_state=obs_st,
            )
            rem_s = max(0.05, deadline - time.monotonic())
            pump_stream_fn(
                turn=next_turn,
                u_txt=u_txt,
                t_imgs=t_imgs,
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

    pool.submit(_worker)
    return task
