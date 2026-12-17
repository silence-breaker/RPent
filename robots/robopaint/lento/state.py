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

"""Stateless state dict, Dual-Track step commit, failure receipts, and metrics."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from components.tools.lento import (
    STATE_SCHEMA,
    StepArtifactRefs,
    cancelled_result,
    format_non_motion_receipt,
    format_terminal_record,
)
from robots.robopaint.env_client import RoboPaintEnvClient
from robots.robopaint.lento import motion as motion_mod
from robots.robopaint.lento import observation as obs_mod
from rpent.session import EnvState, ObservationRing, ObsFrame, SessionClock, StepRecord
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

logger = get_logger("robopaint_lento_state")


def build_state_dict(
    *,
    task_instruction: str,
    available_primitives: Sequence[str],
    pointing_mode: str,
    obs_id: str | None,
    robot: dict[str, Any] | None,
    measurements: list[dict[str, Any]],
    actions_executed: int,
    refs: list[dict[str, Any]],
    task_success: bool = False,
    env_terminal: bool = False,
    rec: StepRecord | None = None,
) -> dict[str, Any]:
    """Assemble the serialized RoboPaint ``data.state()`` dictionary."""
    st: dict[str, Any] = {
        "schema": STATE_SCHEMA,
        "task": task_instruction,
        "available_primitives": list(available_primitives),
        "pointing_mode": "molmo" if pointing_mode == "molmo" else "astra",
        "observation_id": obs_id,
        "robot": robot,
        "semantic_map": None,
        "measurements": deepcopy(measurements),
        "actions_executed": actions_executed,
        "task_success": task_success,
        "observation_refs": refs,
        "environment_terminal": env_terminal,
    }
    if rec is not None and robot is not None:
        st["episode_id"] = rec.state["episode_id"]
        st["control_steps"] = robot["control_steps"]
        st["step_idx"] = rec.step_idx
    return st


def snapshot_state(
    env: RoboPaintEnvClient,
    frame: ObsFrame,
    refs_cache: StepArtifactRefs,
    target_extra: tuple[tuple[str, str, str, Any, Any], ...],
    *,
    task_instruction: str,
    available_primitives: Sequence[str],
    pointing_mode: str,
    measurements: list[dict[str, Any]],
    actions_executed: int,
    is_state_unknown: bool,
    task_status: dict[str, Any] | None = None,
    check_status: bool = True,
    fallback_id: str | None = None,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Snapshot the latest RoboPaint state dictionary from cached observation artifacts."""
    rec = frame.record
    if task_status is None and check_status and not is_state_unknown:
        task_status = env.task_status()
    try:
        v = env.last_verdict
        refs = refs_cache.refs_for_step(
            rec, obs_mod.ROBOPAINT_CAMERAS, extra_items=target_extra
        )
        robot = deepcopy(rec.state["robot"])
        oid = rec.state["observation_id"]
    except Exception as exc:
        if not allow_missing:
            raise
        logger.warning("Failed to prepare the last observation: %s", exc)
        v, robot, refs, oid = None, None, [], fallback_id
    return build_state_dict(
        task_instruction=task_instruction,
        available_primitives=available_primitives,
        pointing_mode=pointing_mode,
        obs_id=oid,
        robot=robot,
        measurements=measurements,
        actions_executed=actions_executed,
        refs=refs,
        task_success=bool(v and v["task_success"]),
        env_terminal=bool(task_status and task_status.get("episode_done")),
    )


def build_fail_result(
    reason: str,
    error: str,
    *,
    state: dict[str, Any],
    obs_id: str | None,
    summary: str | None = None,
    started: float | None = None,
    motion: dict[str, Any] | None = None,
    images: bool = False,
) -> ToolResult:
    """Build a structured terminal, motion-error, or observe-error ``ToolResult``."""
    unknown = reason == "execution_state_unknown"
    term = format_terminal_record(
        stop_reason=reason, status="failure", summary=summary or error
    )
    if images:
        return ToolResult(
            data={"state": state, "images": [], **term}, execution_uncertain=unknown
        )
    if motion is not None:
        return ToolResult(
            data={"result": motion, "state": state, **term},
            execution_uncertain=unknown,
        )
    status = "infrastructure_error" if unknown else "execution_failed"
    return format_non_motion_receipt(
        status,
        error,
        obs_id,
        state,
        started=started or time.perf_counter(),
        terminal=term,
        uncertain=unknown,
    )


def check_terminal_guard(
    env: RoboPaintEnvClient, stop_reason: str | None
) -> tuple[str, str, str, dict[str, Any]] | None:
    """Return ``(reason, error, summary, task_status)`` if the episode has ended."""
    fin = stop_reason == "finish_requested"
    st: dict[str, Any] = (
        {}
        if fin
        else (
            {"episode_done": True}
            if stop_reason == "environment_terminal"
            else env.task_status()
        )
    )
    if not fin and not st.get("episode_done"):
        return None
    rsn = "finish_requested" if fin else "environment_terminal"
    err = (
        "episode already finished; no action executed"
        if fin
        else "episode terminal; no action executed"
    )
    msg = (
        "Episode already finished; no further actions accepted."
        if fin
        else "Environment reached terminal state."
    )
    return rsn, err, msg, st


def build_non_motion_result(
    action: str,
    *,
    obs_id: str,
    point: dict[str, Any] | None,
    args: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble receipt dict for ``finish``, ``ground``, or localization failure."""
    if action == "finish":
        return {
            "status": "completed",
            "task_success": False,
            "grading_pending": True,
            "finish_requested": args["status"],
            "summary": args["summary"],
            "motion_attempted": False,
            "observation_id": obs_id,
        }
    if action == "ground":
        assert point is not None
        st = "completed" if point["found"] else "localization_failed"
        return {**point, "status": st, "motion_attempted": False}
    assert point is not None
    return {
        "status": "localization_failed",
        "grounding": point,
        "error": point.get("error") or "target not localized",
        "motion_attempted": False,
        "observation_id": obs_id,
    }


def record_step_receipt(
    env_state: EnvState,
    frame: obs_mod.PaintFrame,
    *,
    task_instruction: str,
    command: dict[str, Any],
    result: dict[str, Any],
    capture_failed: bool = False,
) -> None:
    """Write a non-mutating action or capture-failure receipt into ``EnvState``."""
    rec = frame.record
    extras: dict[str, Any] = {
        "task": task_instruction,
        "observation_step": rec.step_idx,
    }
    if capture_failed:
        extras["capture_failed"] = True
    with env_state.record_step(
        state=rec.state,
        command=command,
        result=result,
        elapsed_s=round(result["elapsed_s"], 4),
        extras=extras,
    ):
        pass


def commit_step_observation(
    prep: dict[str, Any],
    *,
    env_state: EnvState,
    spec: Mapping[str, Any],
    refs_cache: StepArtifactRefs,
    obs_ring: ObservationRing,
    clock: SessionClock,
    target_rgb: np.ndarray,
    target_png: bytes,
    target_extra: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    task_instruction: str,
    state_cfg: tuple[Sequence[str], str, list[dict[str, Any]], int],
    safety_bounds: obs_mod.RoboPaintSafetyBounds | None,
    clip_buf: motion_mod.DualTrackClipBuffer,
    command: dict[str, Any],
    result: dict[str, Any] | None = None,
    elapsed_s: float = 0.0,
    clip_meta: Mapping[str, Any] | None = None,
    motion_cursor: Mapping[str, Any] | None = None,
) -> tuple[StepRecord, obs_mod.PaintFrame, obs_mod.RoboPaintSafetyBounds]:
    """Persist camera PNGs, refresh artifact tokens, and push a Dual-Track ``ObsFrame``."""
    arrays = prep["arrays"]
    if result is not None:
        refs_cache.check_capacity(
            sum(a.nbytes for c in arrays.values() for a in c.values())
        )
    with env_state.record_step(
        state=prep["state"],
        command=command,
        result=result or {},
        elapsed_s=round(elapsed_s, 4),
        extras={"task": task_instruction},
    ) as step:
        for cam, rgb in prep["raw_rgbs"].items():
            if env_state.save(f"{cam}.png", rgb) is None:
                raise OSError(f"failed to save {cam}.png")
    rec = env_state.get(step)
    refs_cache.clear(keep_step=step)
    refs_cache.put_step(step, arrays)
    refs = refs_cache.refs_for_step(
        rec, obs_mod.ROBOPAINT_CAMERAS, extra_items=target_extra
    )
    frame = obs_mod.PaintFrame(rec, prep["raw_rgbs"], target_rgb, target_png=target_png)
    robot = deepcopy(rec.state["robot"])
    bounds = safety_bounds
    if bounds is None:
        sz = float(robot["eef_position_world_m"][2])
        bounds = obs_mod.derive_safety_bounds(spec, arrays, start_z_m=sz)
    avail, pmode, meas, acts = state_cfg
    st = build_state_dict(
        task_instruction=task_instruction,
        available_primitives=avail,
        pointing_mode=pmode,
        obs_id=rec.state["observation_id"],
        robot=robot,
        measurements=meas,
        actions_executed=acts,
        refs=refs,
        rec=rec,
    )
    eef = tuple(float(v) for v in robot["eef_position_world_m"])
    jnt = tuple(float(v) for v in robot["joint_positions_rad"])
    cmeta = dict(clip_meta or {})
    clips = clip_buf.push_scene_frame(
        prep["raw_rgbs"].get(motion_mod.DUAL_OBSERVER_CAMERA),
        start_step=int(cmeta.get("start_step", 0)),
        end_step=int(cmeta.get("end_step", 0)),
        t_start=float(cmeta.get("t_start", 0.0)),
        t_end=float(cmeta.get("t_end", clock.now())),
    )
    meta_list, png_list = frame.images()
    obs_frame = ObsFrame(
        t=clock.now(),
        images=tuple(png_list),
        image_metas=tuple(meta_list),
        state=st,
        eef_pos=eef,
        joint_pos=jnt,
        frame_ref=None,
        videos=clips,
        motion_cursor=dict(motion_cursor or {}),
        changed=True,
    )
    obs_ring.push(obs_frame, apply_gate=False)
    return rec, frame, bounds


def finalize_motion_capture(
    env: RoboPaintEnvClient,
    env_state: EnvState,
    frame: obs_mod.PaintFrame,
    *,
    task_id: str,
    task_instruction: str,
    pointing_mode: str,
    command: dict[str, Any],
    motion: dict[str, Any],
    elapsed_s: float,
    commit_fn: Callable[..., StepRecord],
    set_stop_reason: Callable[[str], None],
    fail_fn: Callable[..., ToolResult],
    snapshot_fn: Callable[..., dict[str, Any]],
) -> ToolResult:
    """Capture, commit, and format the post-motion result for ``get_env_state``."""
    status: dict[str, Any] | None = None
    started = motion.pop("_started")
    last_res = motion.pop("_submit_result", None)
    clip_meta = motion.pop("_clip_meta", None)
    cursor = motion.pop("_motion_cursor", None)
    prev = frame.record.state["observation_id"]
    interrupted = motion["status"] == "interrupted"

    def _mark_infra(err: str) -> None:
        if "error" in motion and "execution_error" not in motion:
            motion["execution_error"] = motion["error"]
        motion.update(status="infrastructure_error", error=err)

    try:
        val_depth = pointing_mode == "molmo"
        prep = obs_mod.prepare_step_from_result(
            env, last_res, task_id=task_id, validate_depth=val_depth
        )
        if prep is None:
            prep = obs_mod.prepare_step_capture(
                env, task_id=task_id, validate_depth=val_depth
            )
        motion.update(
            observation_id=prep["state"]["observation_id"],
            elapsed_s=time.perf_counter() - started,
        )
        if not interrupted and motion["status"] != "infrastructure_error":
            try:
                status = env.task_status()
            except ToolCancelled as exc:
                interrupted = True
                motion.update(status="interrupted", error=str(exc))
            except Exception as exc:
                _mark_infra(
                    f"post-motion status query failed: {type(exc).__name__}: {exc}"
                )
        commit_fn(
            prep,
            command=command,
            result=motion,
            elapsed_s=elapsed_s,
            clip_meta=clip_meta,
            motion_cursor=cursor,
        )
    except Exception as exc:
        motion["observation_id"] = prev
        motion.setdefault("elapsed_s", time.perf_counter() - started)
        _mark_infra(f"post-motion capture failed: {exc}")
        try:
            record_step_receipt(
                env_state,
                frame,
                task_instruction=task_instruction,
                command=command,
                result=motion,
                capture_failed=True,
            )
        except Exception as write_err:
            logger.error("Failed to record capture error: %s", write_err)

    if interrupted:
        certain = motion["status"] == "interrupted"
        if not certain:
            set_stop_reason("execution_state_unknown")
        return cancelled_result(
            ToolCancelled(motion.get("execution_error", motion["error"])),
            state_certain=certain,
        )
    if motion.get("status") == "infrastructure_error":
        return fail_fn(
            "execution_state_unknown", motion["error"], obs_id=prev, motion=motion
        )
    data = {"result": motion, "state": snapshot_fn(task_status=status)}
    if status and status.get("episode_done"):
        set_stop_reason("environment_terminal")
        data.update(
            format_terminal_record(
                stop_reason="environment_terminal",
                status="failure",
                summary="RoboPaint service reached terminal state.",
            )
        )
    return ToolResult(data=data)


def build_evaluation_metrics(
    env: RoboPaintEnvClient,
    frame: obs_mod.PaintFrame,
    *,
    collect_python: str | None,
    target_path: Path,
    target_sha256: str,
    target_rgb: np.ndarray,
    actions_executed: int,
    captures: int,
    is_state_unknown: bool,
) -> dict[str, Any]:
    """Assemble finalization metrics and deferred-grading inputs for RoboPaint."""
    v, rec = env.last_verdict, frame.record
    arts = v.get("artifacts") if v else None
    copied = (
        dict(arts)
        if isinstance(arts, dict)
        else {"native_verdict": None, "episode_video": None}
    )
    out: dict[str, Any] = {
        "protocol": env.protocol,
        "environment_meta": dict(env.environment_meta),
        "has_local_grader": env.has_local_grader,
        "grading_pending": v is None,
        "is_state_unknown": is_state_unknown,
        "control_steps": (
            v.get("control_steps") if v else rec.state["robot"]["control_steps"]
        ),
        "actions_executed": actions_executed,
        "observation_captures": captures,
        "model_camera_size": obs_mod.ROBOPAINT_MODEL_IMAGE_SIZE,
        "camera_sizes": {
            **rec.state["native_sizes"],
            "target": list(target_rgb.shape[1::-1]),
        },
        "target_image": str(target_path),
        "target_image_sha256": target_sha256,
        "native_verdict": v.get("native_verdict") if v else None,
        "copied_artifacts": copied,
        "collect_script": str(env.collect_script) if env.collect_script else None,
        "data_dir": str(env.data_dir) if env.data_dir else None,
        "collect_timeout": env.collect_timeout,
        "grading_episode": env.grading_episode,
        "collect_python": collect_python,
    }
    if v and "video_copy_error" in v:
        out["video_copy_error"] = v["video_copy_error"]
    return out
