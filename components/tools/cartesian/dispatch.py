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

"""Guarded tool dispatch helpers for ``CartesianRobotToolkit``."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from components.tools.cartesian.execution import (
    prepare_and_ground_action,
    run_non_motion_action,
)
from components.tools.cartesian.state_format import (
    MOLMO_DIRECT_XYZ_ERROR,
    StepArtifactRefs,
    build_camera_schemas,
    cancelled_result,
    format_non_motion_receipt,
    is_unit_quaternion,
)
from components.tools.cartesian.streaming import CartesianSafetyBounds
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled, ToolLimitExceeded


def register_cartesian_tools(
    *,
    cameras: tuple[str, ...],
    default_ground_camera: str,
    pointing_mode: str,
    supports_gripper: bool,
    move_pose_molmo: Any,
    move_pose_numeric: Any,
    move_delta: Any,
    actuate_gripper: Any,
    ground_molmo: Any,
    finish: Any,
    data_state: Any,
    data_read: Any,
    observe: Any,
    add_tool_fn: Callable[..., None],
) -> list[str]:
    """Build camera-constrained schemas and register primitive/data tools."""
    move_m, ground_m = build_camera_schemas(cameras, default_ground_camera)
    pose = (
        replace(move_pose_molmo, args_schema=move_m)
        if pointing_mode == "molmo"
        else move_pose_numeric
    )
    grip = (actuate_gripper,) if supports_gripper else ()
    ground = (
        (replace(ground_molmo, args_schema=ground_m),)
        if pointing_mode == "molmo"
        else ()
    )
    meas = "accumulated grounding measurements." if ground else "Always empty."
    ds = replace(
        data_state,
        description=(
            "Read-only current-state dict: observation_id, robot, semantic_map "
            f"(null), measurements ({meas}), observation_refs, environment_terminal."
        ),
    )
    actions = [pose, move_delta, *grip, *ground, finish]
    for item in (*actions, ds, data_read, observe):
        add_tool_fn(item, replace=(item.name == "finish"))
    return [a.name for a in actions]


def execute_guarded_tool(
    *,
    name: str,
    input_dict: dict[str, Any],
    act_tool_names: frozenset[str],
    closed: bool,
    pointing_mode: str,
    super_execute_fn: Callable[[str, dict[str, Any]], ToolResult],
    serialized_arg_error_fn: Callable[[str], ToolResult],
    set_unknown_fn: Callable[[], None],
) -> ToolResult:
    """Enforce Molmo-mode XYZ prohibition, schema serialization, and unknown lock."""
    is_act = name in act_tool_names
    if closed:
        return cancelled_result(RuntimeError("Toolkit is closed."))
    if (
        is_act
        and name == "move_pose"
        and pointing_mode == "molmo"
        and "xyz" in input_dict
    ):
        res = serialized_arg_error_fn(MOLMO_DIRECT_XYZ_ERROR)
    else:
        try:
            res = super_execute_fn(name, input_dict)
        except BaseException:
            if is_act:
                set_unknown_fn()
            raise
        if (
            is_act
            and not res.execution_uncertain
            and res.data.get("error") == f"bad arguments for {name}"
            and "errors" in res.data
        ):
            res = serialized_arg_error_fn(
                f"bad arguments for {name}: {res.data['errors']}"
            )
    if res.execution_uncertain:
        set_unknown_fn()
    return res


def dispatch_cartesian_action(
    *,
    action: str,
    target: Any | None,
    args: dict[str, Any],
    is_state_unknown: bool,
    stop_reason: str | None,
    before: StepRecord,
    env_state: EnvState,
    refs_cache: StepArtifactRefs,
    default_ground_camera: str,
    cameras: tuple[str, ...],
    molmo_client: Any,
    safety_bounds: CartesianSafetyBounds,
    task_instruction: str,
    query_status_fn: Callable[[], dict[str, Any]],
    snapshot_fn: Callable[..., dict[str, Any]],
    unknown_error_fn: Callable[[float], ToolResult],
    arg_error_fn: Callable[[str], ToolResult],
    fail_fn: Callable[..., ToolResult],
    set_stop_fn: Callable[[str], None],
    on_record_finish_fn: Callable[[str, str], None],
    execute_gripper_fn: Callable[[Any], dict[str, Any]],
    execute_motion_fn: Callable[..., dict[str, Any]],
    current_step_fn: Callable[[], int],
    append_measurement_fn: Callable[[dict[str, Any]], None],
    on_counted_fn: Callable[[], None],
    mark_attempted_fn: Callable[[], None],
    clear_ring_cache_fn: Callable[[], None],
    recapture_fn: Callable[[], bool],
    get_frame_fn: Callable[[], Any],
) -> ToolResult:
    """Validate guards, ground Molmo target if needed, and run motion or receipt."""
    started = time.perf_counter()
    obs_id = before.state["observation_id"]
    attempted = counted = False
    try:
        if is_state_unknown:
            return unknown_error_fn(started)
        fin_req = stop_reason == "finish_requested"
        st = (
            {}
            if fin_req
            else (
                {"episode_done": True}
                if stop_reason == "environment_terminal"
                else query_status_fn()
            )
        )
        if fin_req or st.get("episode_done"):
            rsn = "finish_requested" if fin_req else "environment_terminal"
            set_stop_fn(rsn)
            return fail_fn(
                rsn,
                "episode already finished; no action executed"
                if fin_req
                else "episode terminal; no action executed",
                summary="Episode finished or terminal; no further actions accepted.",
                started=started,
                state=snapshot_fn(task_status=st),
            )
        attempted = True
        mark_attempted_fn()
        try:
            pt, intended, path, err = prepare_and_ground_action(
                action=action,
                target=target,
                args=args,
                before=before,
                refs_cache=refs_cache,
                default_ground_camera=default_ground_camera,
                cameras=cameras,
                molmo_client=molmo_client,
                safety_bounds=safety_bounds,
                current_step_fn=current_step_fn,
                append_measurement_fn=append_measurement_fn,
            )
        except (ValueError, TypeError) as exc:
            return arg_error_fn(str(exc))

        if action in ("finish", "ground") or (pt is not None and not pt["found"]):
            counted = True
            return run_non_motion_action(
                action,
                obs_id=obs_id,
                started=started,
                before=before,
                env_state=env_state,
                task_instruction=task_instruction,
                point=pt,
                target=target,
                args=args,
                snapshot_fn=snapshot_fn,
                on_finish_fn=on_record_finish_fn,
                set_stop_fn=set_stop_fn,
                on_counted_fn=on_counted_fn,
            )
        if action == "actuate_gripper":
            clear_ring_cache_fn()
            g_cmd = args["gripper_action"]
            grip_res = execute_gripper_fn(g_cmd)
            return ToolResult(
                data={
                    "_motion": {
                        "motion_attempted": True,
                        "_started": started,
                        "status": grip_res.get("status", "completed"),
                        "native_tool": "actuate_gripper",
                        "native_arguments": {"action": g_cmd},
                        "execution": dict(grip_res.get("execution") or grip_res),
                    }
                }
            )
        if err is not None or path is None or intended is None:
            return arg_error_fn(err or "invalid Cartesian trajectory")
        clear_ring_cache_fn()
        intended_seq: Sequence[float] = intended
        payload = execute_motion_fn(
            action=action,
            path=path,
            intended_xyz=intended_seq,
            started=started,
            point=pt,
            base_frame=get_frame_fn(),
        )
        return ToolResult(data={"_motion": payload})
    except ToolCancelled as exc:
        return cancelled_result(exc, state_certain=recapture_fn())
    except Exception as exc:
        if attempted and not counted:
            on_counted_fn()
        return fail_fn(
            "execution_state_unknown",
            f"{type(exc).__name__}: {exc}",
            obs_id=obs_id,
            started=started,
        )


def build_arg_error_result(
    message: str,
    *,
    is_state_unknown: bool,
    frame: Any,
    unknown_error_fn: Callable[[float], ToolResult],
    snapshot_fn: Callable[..., dict[str, Any]],
    recapture_fn: Callable[[], bool],
    fail_fn: Callable[..., ToolResult],
) -> ToolResult:
    """Serialize a validation/argument error without corrupting state lock ordering."""
    started = time.perf_counter()
    if is_state_unknown:
        return unknown_error_fn(started)
    try:
        oid = frame.record.state["observation_id"]
        return format_non_motion_receipt("argument_error", message, oid, snapshot_fn())
    except ToolCancelled as exc:
        return cancelled_result(exc, state_certain=recapture_fn())
    except Exception as exc:
        return fail_fn(
            "execution_state_unknown",
            f"{type(exc).__name__}: {exc}",
            obs_id=None,
            started=started,
        )


def build_observe_result(
    *,
    is_state_unknown: bool,
    frame: Any,
    refs_cache: StepArtifactRefs,
    acts_since_observe: bool,
    last_observed_step: int,
    unknown_error_fn: Callable[..., ToolResult],
    snapshot_fn: Callable[..., dict[str, Any]],
    recapture_fn: Callable[[], bool],
    fail_fn: Callable[..., ToolResult],
    mark_observed_fn: Callable[[int], None],
) -> ToolResult:
    """Snapshot host state and PNG views for ``observe()``."""
    if is_state_unknown:
        return unknown_error_fn(time.perf_counter(), images=True)
    try:
        step = frame.record.step_idx
        if acts_since_observe or step != last_observed_step:
            refs_cache.clear(keep_step=step)
            mark_observed_fn(step)
        st = snapshot_fn()
    except ToolCancelled as exc:
        if not recapture_fn():
            return fail_fn("execution_state_unknown", str(exc), images=True)
        return cancelled_result(exc, state_certain=True)
    metas, pngs = frame.images()
    return ToolResult(data={"state": st, "images": metas}, images=pngs)


def recapture_after_cancel(
    *,
    closed: bool,
    is_state_unknown: bool,
    capture_fn: Callable[[dict[str, Any]], Any],
    set_unknown_fn: Callable[[], None],
    log_warning_fn: Callable[..., None],
) -> bool:
    """Attempt one clean post-cancel observation recapture."""
    if closed or is_state_unknown:
        return False
    try:
        capture_fn({"action": "post_cancel_recapture"})
        return True
    except Exception as exc:
        log_warning_fn("Failed to recapture after cancellation: %s", exc)
        set_unknown_fn()
        return False


def serialized_arg_error(
    message: str,
    *,
    tool_op_fn: Callable[..., Any],
    lock: Any,
    arg_error_fn: Callable[[str], ToolResult],
) -> ToolResult:
    """Emit an argument error while holding the toolkit operation and state lock."""
    try:
        with tool_op_fn(readonly=True), lock:
            return arg_error_fn(message)
    except ToolLimitExceeded as exc:
        return ToolResult(data={"error": str(exc), "code": "tool_limit"})
    except ToolCancelled as exc:
        return cancelled_result(exc)


def validate_move_pose_error(
    xyz: Any | None, target: Any | None, quaternion_xyzw: Any | None
) -> str | None:
    """Validate basic ``move_pose`` inputs, returning an error message if invalid."""
    if xyz is None and target is None and quaternion_xyzw is None:
        return "provide xyz, target or quaternion_xyzw"
    if quaternion_xyzw is not None and not is_unit_quaternion(quaternion_xyzw):
        return "quaternion_xyzw must be unit length"
    return None
