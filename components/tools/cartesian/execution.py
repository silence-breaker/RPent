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

"""Execution lifecycle helpers for ``CartesianRobotToolkit``: commit, slicing, and recovery."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from components.tools.cartesian.state_format import (
    CartesianStepFrame,
    StepArtifactRefs,
    cancelled_result,
    format_non_motion_receipt,
    format_terminal_record,
    ground_on_step,
)
from components.tools.cartesian.streaming import (
    CartesianSafetyBounds,
    ContinuousCameraStreamer,
    DualTrackStreamBuffer,
    build_intermediate_obs_frame,
    orientation_error_rad,
    prepare_cartesian_trajectory,
    quat_xyzw_to_wxyz,
    slice_se3_trajectory,
)
from rpent.session import EnvState, ObservationRing, ObsFrame, SessionClock, StepRecord
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

logger = get_logger("tools.cartesian.execution")


def build_fail_result(
    reason: str,
    error: str,
    *,
    obs_id: str | None,
    state: dict[str, Any],
    summary: str | None = None,
    started: float | None = None,
    motion: dict[str, Any] | None = None,
    images: bool = False,
) -> ToolResult:
    """Build a structured failure, motion-error, or observe-error ``ToolResult``."""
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


def commit_prepared_step(
    prep: dict[str, Any],
    *,
    env_state: EnvState,
    refs_cache: StepArtifactRefs,
    obs_ring: ObservationRing,
    clock: SessionClock,
    cameras: tuple[str, ...],
    observer_camera: str | None,
    model_image_size: int,
    camera_labels: Mapping[str, str],
    static_obs_entries: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    static_frame_entries: tuple[
        tuple[str, np.ndarray, bytes | None, dict[str, Any]], ...
    ],
    task_instruction: str,
    safety_bounds: CartesianSafetyBounds | None,
    derive_bounds_fn: Callable[[Mapping[str, Any]], CartesianSafetyBounds],
    state_builder: Callable[
        [str, dict[str, Any], list[dict[str, Any]], StepRecord], dict[str, Any]
    ],
    clip_buf: DualTrackStreamBuffer,
    command: dict[str, Any],
    result: dict[str, Any] | None = None,
    elapsed_s: float = 0.0,
    clip_meta: Mapping[str, Any] | None = None,
    motion_cursor: Mapping[str, Any] | None = None,
) -> tuple[StepRecord, CartesianStepFrame, CartesianSafetyBounds]:
    """Persist camera PNGs, refresh artifact refs, and push a Dual-Track ``ObsFrame``."""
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
    refs = refs_cache.refs_for_step(rec, cameras, extra_items=static_obs_entries)
    frame = CartesianStepFrame(
        rec,
        prep["raw_rgbs"],
        model_image_size=model_image_size,
        observer_camera=observer_camera,
        camera_labels=camera_labels,
        static_frames=static_frame_entries,
    )
    bounds = safety_bounds if safety_bounds is not None else derive_bounds_fn(prep)
    robot = deepcopy(rec.state["robot"])
    st = state_builder(rec.state["observation_id"], robot, refs, rec)
    eef = tuple(float(v) for v in robot["eef_position_world_m"])
    jnt_raw = robot.get("joint_positions_rad")
    jnt = tuple(float(v) for v in jnt_raw) if jnt_raw is not None else None
    cmeta = dict(clip_meta or {})
    obs_rgb = prep["raw_rgbs"].get(observer_camera) if observer_camera else None
    clips = clip_buf.push_observer_frame(
        obs_rgb,
        start_step=int(cmeta.get("start_step", 0)),
        end_step=int(cmeta.get("end_step", 0)),
        t_start=float(cmeta.get("t_start", 0.0)),
        t_end=float(cmeta.get("t_end", clock.now())),
    )
    metas, pngs = frame.images()
    obs_ring.push(
        ObsFrame(
            t=clock.now(),
            images=tuple(pngs),
            image_metas=tuple(metas),
            state=st,
            eef_pos=eef,
            joint_pos=jnt,
            videos=clips,
            motion_cursor=dict(motion_cursor or {}),
            changed=True,
        ),
        apply_gate=False,
    )
    return rec, frame, bounds


def run_micro_sliced_motion(
    *,
    action: str,
    path: np.ndarray,
    intended_xyz: Sequence[float],
    started: float,
    point: dict[str, Any] | None,
    base_frame: CartesianStepFrame,
    cameras: tuple[str, ...],
    slice_cameras: tuple[str, ...],
    micro_slice_steps: int,
    control_hz: float,
    clock: SessionClock,
    obs_ring: ObservationRing,
    refs_cache: StepArtifactRefs,
    static_obs_entries: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    clip_buf: DualTrackStreamBuffer,
    state_builder: Callable[
        [str, dict[str, Any], list[dict[str, Any]]], dict[str, Any]
    ],
    submit_slice_fn: Callable[..., Mapping[str, Any]],
    check_cancel_fn: Callable[[], None],
    notify_step_fn: Callable[[Mapping[str, Any]], None] | None,
) -> dict[str, Any]:
    """Stream micro-sliced SE(3) chunks and emit intermediate Dual-Track ``ObsFrame``s."""
    payload: dict[str, Any] = {"motion_attempted": True, "_started": started}
    if point is not None:
        payload["grounding"] = point
    slices = slice_se3_trajectory(path, micro_slice_steps=micro_slice_steps)
    total_exec = total_ctrl = 0
    rem = len(path)
    res: Mapping[str, Any] = {}
    t0, last_res, last_stop = [clock.now()], None, None
    cmeta_box: list[dict[str, Any]] = [{}]
    cur_box: list[dict[str, Any]] = [{}]
    try:
        for idx, sub in enumerate(slices):
            if idx > 0:
                check_cancel_fn()
            is_last = idx == len(slices) - 1
            cams = tuple(cameras) if is_last else tuple(slice_cameras)
            res = submit_slice_fn(
                primitive=action,
                slice_rows=sub,
                slice_index=idx,
                slice_count=len(slices),
                slice_cameras=cams,
                is_last=is_last,
            )
            last_res = res.get("raw_result", res)
            ex = int(res.get("executed_rows", len(sub)))
            total_exec += ex
            total_ctrl += int(res.get("control_steps_chunk", 0))
            last_stop = res.get("stopped")
            rem = 0 if last_stop is not None else max(0, rem - len(sub))
            t_now = clock.now()
            end_s, cur, cmeta, frame = build_intermediate_obs_frame(
                {
                    **res,
                    "slice_index": idx,
                    "slice_count": len(slices),
                    "executed_rows": ex,
                    "total_executed_rows": total_exec,
                    "remaining_rows": rem,
                },
                action=action,
                cameras=cameras,
                started=started,
                t_start=t0[0],
                t_now=t_now,
                cum_rows=total_exec - ex,
                intended_xyz=intended_xyz,
                base_frame=base_frame,
                refs_cache=refs_cache,
                static_obs_entries=static_obs_entries,
                clip_buf=clip_buf,
                state_builder=state_builder,
                control_hz=control_hz,
            )
            t0[0], cur_box[0], cmeta_box[0] = t_now, cur, cmeta
            if frame is not None:
                obs_ring.push(frame, apply_gate=False)
            if last_stop is not None:
                break
        end = path[-1, :3]
        act_xyz = res.get("eef_position_world_m") or end.tolist()
        act_xyzw = res.get("eef_quaternion_xyzw")
        act_wxyz = quat_xyzw_to_wxyz(act_xyzw) if act_xyzw else path[-1, 3:].tolist()
        ex_info = {
            "ok": last_stop is None and total_exec == len(path),
            "executed_rows": total_exec,
            "requested_rows": len(path),
            "stopped": last_stop,
            "control_steps": total_ctrl,
            "slice_count": len(slices),
            "final_dist_m": float(np.linalg.norm(end - np.asarray(act_xyz, float))),
            "orientation_error_rad": orientation_error_rad(path[-1, 3:], act_wxyz),
            **dict(res.get("execution_extra") or {}),
        }
        if notify_step_fn is not None:
            notify_step_fn(
                {
                    "action": action,
                    "target_xyz": [float(v) for v in intended_xyz],
                    "execution": ex_info,
                    "t": clock.now(),
                }
            )
        payload.update(
            status="completed" if ex_info["ok"] else "execution_failed",
            native_tool=action,
            native_arguments={
                "action_type": "ee_pose",
                "rows": len(path),
                "dt_s": 1.0 / control_hz,
                "target_position_world_m": end.tolist(),
            },
            execution=ex_info,
            _submit_result=last_res,
            _clip_meta=cmeta_box[0],
            _motion_cursor=cur_box[0],
        )
    except ToolCancelled as exc:
        payload.update(
            status="interrupted",
            error=str(exc),
            _clip_meta=cmeta_box[0],
            _motion_cursor=cur_box[0],
        )
    except Exception as exc:
        payload.update(
            status="infrastructure_error", error=f"{type(exc).__name__}: {exc}"
        )
    return payload


def finalize_motion_result(
    *,
    env_state: EnvState,
    base_frame: CartesianStepFrame,
    task_instruction: str,
    command: dict[str, Any],
    motion: dict[str, Any],
    elapsed_s: float,
    capture_from_submit_fn: Callable[[Any], dict[str, Any] | None],
    capture_driver_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
    query_status_fn: Callable[[], dict[str, Any]],
    commit_fn: Callable[..., StepRecord],
    set_stop_reason_fn: Callable[[str], None],
    fail_fn: Callable[..., ToolResult],
    snapshot_fn: Callable[..., dict[str, Any]],
) -> ToolResult:
    """Capture post-motion state, commit the step, and build the final ``ToolResult``."""
    started = motion.pop("_started")
    last_res = motion.pop("_submit_result", None)
    clip_meta = motion.pop("_clip_meta", None)
    cursor = motion.pop("_motion_cursor", None)
    prev = base_frame.record.state["observation_id"]
    interrupted = motion["status"] == "interrupted"
    status: dict[str, Any] | None = None

    def _mark_infra(err: str) -> None:
        if "error" in motion and "execution_error" not in motion:
            motion["execution_error"] = motion["error"]
        motion.update(status="infrastructure_error", error=err)

    try:
        prep = capture_from_submit_fn(last_res)
        if prep is None:
            prep = capture_driver_fn(command)
        motion.update(
            observation_id=prep["state"]["observation_id"],
            elapsed_s=time.perf_counter() - started,
        )
        if not interrupted and motion["status"] != "infrastructure_error":
            try:
                status = query_status_fn()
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
        rec = base_frame.record
        try:
            with env_state.record_step(
                state=rec.state,
                command=command,
                result=motion,
                elapsed_s=round(motion["elapsed_s"], 4),
                extras={
                    "task": task_instruction,
                    "observation_step": rec.step_idx,
                    "capture_failed": True,
                },
            ):
                pass
        except Exception as write_err:
            logger.error("Failed to record capture error: %s", write_err)

    if interrupted:
        certain = motion["status"] == "interrupted"
        if not certain:
            set_stop_reason_fn("execution_state_unknown")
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
        set_stop_reason_fn("environment_terminal")
        data.update(
            format_terminal_record(
                stop_reason="environment_terminal",
                status="failure",
                summary="Robot environment reached terminal state.",
            )
        )
    return ToolResult(data=data)


def start_continuous_stream_helper(
    *,
    sample_fn: Callable[[], Mapping[str, Any] | None],
    action: str,
    intended_xyz: Sequence[float],
    started: float,
    base_frame: CartesianStepFrame,
    cameras: tuple[str, ...],
    control_hz: float,
    clock: SessionClock,
    obs_ring: ObservationRing,
    refs_cache: StepArtifactRefs,
    static_obs_entries: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    clip_buf: DualTrackStreamBuffer,
    state_builder: Callable[
        [str, dict[str, Any], list[dict[str, Any]]], dict[str, Any]
    ],
    fps_hz: float = 4.0,
) -> tuple[ContinuousCameraStreamer, list[dict[str, Any]], list[dict[str, Any]]]:
    """Start push-mode ``ContinuousCameraStreamer`` publishing frames into ``obs_ring``."""
    t0, cum_rows, last_meta, last_cursor = [clock.now()], [0], [{}], [{}]

    def _emit(chunk: Mapping[str, Any]) -> None:
        now = clock.now()
        end_s, cur, cmeta, frame = build_intermediate_obs_frame(
            chunk,
            action=action,
            cameras=cameras,
            started=started,
            t_start=t0[0],
            t_now=now,
            cum_rows=cum_rows[0],
            intended_xyz=intended_xyz,
            base_frame=base_frame,
            refs_cache=refs_cache,
            static_obs_entries=static_obs_entries,
            clip_buf=clip_buf,
            state_builder=state_builder,
            control_hz=control_hz,
        )
        t0[0], cum_rows[0], last_meta[0], last_cursor[0] = now, end_s, cmeta, cur
        if frame is not None:
            obs_ring.push(frame, apply_gate=False)

    streamer = ContinuousCameraStreamer(
        sample_fn=sample_fn, emit_fn=_emit, fps_hz=fps_hz, clock=clock
    ).start()
    return streamer, last_meta, last_cursor


def run_non_motion_action(
    action: str,
    *,
    obs_id: str,
    started: float,
    before: StepRecord,
    env_state: EnvState,
    task_instruction: str,
    point: dict[str, Any] | None,
    target: Any | None,
    args: Mapping[str, Any],
    snapshot_fn: Callable[..., dict[str, Any]],
    on_finish_fn: Callable[[str, str], None],
    set_stop_fn: Callable[[str], None],
    on_counted_fn: Callable[[], None],
) -> ToolResult:
    """Execute and persist ``finish``, ``ground``, or a grounding failure receipt."""
    if action == "finish":
        on_finish_fn(str(args["status"]), str(args["summary"]))
        res: dict[str, Any] = {
            "status": "completed",
            "task_success": False,
            "grading_pending": True,
            "finish_requested": args["status"],
            "summary": args["summary"],
            "motion_attempted": False,
            "observation_id": obs_id,
        }
    elif action == "ground":
        assert point is not None
        res = {
            **point,
            "status": "completed" if point["found"] else "localization_failed",
            "motion_attempted": False,
        }
    else:
        assert point is not None
        res = {
            "status": "localization_failed",
            "grounding": point,
            "error": point.get("error") or "target not localized",
            "motion_attempted": False,
            "observation_id": obs_id,
        }
    on_counted_fn()
    res["elapsed_s"] = time.perf_counter() - started
    cmd: dict[str, Any] = {"action": action, **args}
    if target is not None:
        cmd["target"] = target.model_dump(mode="json")
    with env_state.record_step(
        state=before.state,
        command=cmd,
        result=res,
        elapsed_s=round(res["elapsed_s"], 4),
        extras={"task": task_instruction, "observation_step": before.step_idx},
    ):
        pass
    data: dict[str, Any] = {"result": res, "state": snapshot_fn()}
    if action == "finish":
        set_stop_fn("finish_requested")
        data.update(
            format_terminal_record(
                stop_reason="finish_requested",
                status=str(args["status"]),
                summary=str(args["summary"]),
            )
        )
    return ToolResult(data=data)


def prepare_and_ground_action(
    *,
    action: str,
    target: Any | None,
    args: dict[str, Any],
    before: StepRecord,
    refs_cache: StepArtifactRefs,
    default_ground_camera: str,
    cameras: tuple[str, ...],
    molmo_client: Any,
    safety_bounds: CartesianSafetyBounds,
    current_step_fn: Callable[[], int],
    append_measurement_fn: Callable[[dict[str, Any]], None],
) -> tuple[
    dict[str, Any] | None, Sequence[float] | None, np.ndarray | None, str | None
]:
    """Resolve optional Molmo grounding and validate/build SE(3) path when moving."""
    pt: dict[str, Any] | None = None
    if target is not None:
        cam = getattr(target, "camera", None) or default_ground_camera
        pt = ground_on_step(
            before,
            refs_cache,
            camera=cam,
            cameras=cameras,
            molmo_client=molmo_client,
            query=target.query,
            is_still_current=lambda: current_step_fn() == before.step_idx,
        )
        if pt.get("found"):
            append_measurement_fn(deepcopy(pt))
    if action in ("finish", "ground", "actuate_gripper") or (
        pt is not None and not pt["found"]
    ):
        return pt, None, None, None
    if pt is not None:
        args["xyz"] = (np.asarray(pt["world_xyz"], float) + target.offset_xyz).tolist()
    intended, path, err = prepare_cartesian_trajectory(
        action, robot_state=before.state["robot"], bounds=safety_bounds, args=args
    )
    return pt, intended, path, err


def snapshot_cartesian_state(
    *,
    frame: CartesianStepFrame,
    refs_cache: StepArtifactRefs,
    cameras: tuple[str, ...],
    static_obs_entries: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    is_state_unknown: bool,
    query_status_fn: Callable[[], dict[str, Any]],
    query_verdict_fn: Callable[[], Mapping[str, Any] | None],
    state_builder: Callable[..., dict[str, Any]],
    task_status: dict[str, Any] | None = None,
    check_status: bool = True,
    fallback_id: str | None = None,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Snapshot serialized Cartesian state from cached observation artifacts."""
    rec = frame.record
    if task_status is None and check_status and not is_state_unknown:
        task_status = query_status_fn()
    try:
        v = query_verdict_fn()
        refs = refs_cache.refs_for_step(rec, cameras, extra_items=static_obs_entries)
        robot = deepcopy(rec.state["robot"])
        oid = rec.state["observation_id"]
    except Exception as exc:
        if not allow_missing:
            raise
        logger.warning("Failed to prepare last observation: %s", exc)
        v, robot, refs, oid = None, None, [], fallback_id
    return state_builder(
        oid,
        robot,
        refs,
        task_success=bool(v and v.get("task_success")),
        env_terminal=bool(task_status and task_status.get("episode_done")),
    )


def format_cartesian_error(
    reason: str,
    error: str,
    *,
    frame: CartesianStepFrame,
    snapshot_fn: Callable[..., dict[str, Any]],
    set_unknown_fn: Callable[[], None],
    **kw: Any,
) -> ToolResult:
    """Build a failure ``ToolResult`` and transition to ``execution_state_unknown`` if needed."""
    if reason == "execution_state_unknown":
        set_unknown_fn()
    oid = (
        str(frame.record.state.get("observation_id") or "")
        if kw.get("obs_id") is None
        else kw.pop("obs_id")
    )
    st = kw.pop("state", None)
    if st is None:
        st = snapshot_fn(check_status=False, allow_missing=True, fallback_id=oid)
    return build_fail_result(reason, error, obs_id=oid, state=st, **kw)
