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

"""Closed-loop articulated hinged-door open/close skill using RGB-D arc kinematics."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.rgbd.geometry.manipulation import (
    fit_hinged_door_plane,
    measure_hinged_door_geometry,
    measure_hinged_handle_grasp,
)
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.primitives import (
    PANDA_SPEC,
    LiberoPrimitives,
    carry_hops,
    move_pose_clear,
)
from robots.libero.skills.base import (
    SkillBinding,
    SkillContext,
    bind_skill_tool,
    error_result,
    parse_skill_markdown,
    resolve_pixel_or_ground,
    validate_active_frame,
)
from rpent.tools import ToolResult, tool

_SKILL_SPEC = parse_skill_markdown(Path(__file__).with_name("SKILL.md"))

_ARC_STEP_DEG = 22.0
_MAX_OPEN_SWEEP_DEG = 135.0
_MAX_CLOSE_SWEEP_DEG = 110.0
_STALL_DISP_M = 0.010


def _rotate_xy_about(xy: np.ndarray, pivot_xy: np.ndarray, rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    rel = xy - pivot_xy
    return np.array(
        [pivot_xy[0] + c * rel[0] - s * rel[1], pivot_xy[1] + s * rel[0] + c * rel[1]],
        dtype=float,
    )


def _door_payload(
    env: Any,
    phase: str,
    radius_m: float,
    moves: list[dict[str, Any]],
    **extra: Any,
) -> ToolResult:
    status = "succeeded" if env.terminated else "needs_continuation"
    if env.truncated and not env.terminated:
        status = "truncated"
    return ToolResult(
        data={
            "status": status,
            "phase": phase,
            "radius_m": round(radius_m, 4),
            **extra,
            "moves": moves,
            "terminated": env.terminated,
            "truncated": env.truncated,
        }
    )


def _open_hinged_door(
    primitives: LiberoPrimitives,
    handle_xyz: np.ndarray,
    cam_normal: np.ndarray,
    geom: dict[str, Any],
    cur_eef: np.ndarray,
    sweep_deg: float | None,
    moves: list[dict[str, Any]],
) -> ToolResult:
    env = primitives.env
    hinge_dir = geom["hinge_dir"]
    radius_m = float(geom["radius_m"])
    swing_sign = float(geom["swing_sign"])
    up = np.array([0.0, 0.0, 1.0])

    grasp_z, _, yaw_grasp = measure_hinged_handle_grasp(
        geom, handle_xyz, cam_normal, gripper=PANDA_SPEC
    )
    pivot_xy = (
        handle_xyz[:2] + geom["pivot_depth"] * cam_normal[:2] + radius_m * hinge_dir[:2]
    )
    grasp = (
        np.array([handle_xyz[0], handle_xyz[1], grasp_z], dtype=float)
        + 0.004 * cam_normal
    )
    ready = grasp + PANDA_SPEC.carry_lift_m * up

    phase = "approach"
    carry_z = max(float(cur_eef[2]), float(ready[2]))
    if carry_hops(primitives, cur_eef, ready[:2], carry_z, -1.0, moves):
        return _door_payload(env, phase, radius_m, moves)
    moves.append(
        {
            "stage": "orient",
            **move_pose_clear(
                primitives,
                ready.tolist(),
                yaw_grasp,
                gripper=-1.0,
                tol=0.012,
                ori_tol=PANDA_SPEC.ori_tol_rad,
                step_clip=PANDA_SPEC.step_clip_fast_m,
                max_steps=90,
            ),
        }
    )
    if env.terminated or env.truncated:
        return _door_payload(env, phase, radius_m, moves)
    moves.append(
        {
            "stage": "contact",
            **primitives.move_to(
                xyz=grasp.tolist(),
                gripper=-1.0,
                tol=PANDA_SPEC.pos_tol_fine_m,
                step_clip=0.015,
                max_steps=75,
            ).data,
        }
    )
    if env.terminated or env.truncated:
        return _door_payload(env, phase, radius_m, moves)

    phase = "grasp"
    primitives.set_gripper(gripper=1.0, steps=15)
    if env.terminated or env.truncated:
        return _door_payload(env, phase, radius_m, moves)

    phase = "sweep"
    target_deg = sweep_deg if sweep_deg is not None else _MAX_OPEN_SWEEP_DEG
    n_steps = max(1, int(np.ceil(target_deg / _ARC_STEP_DEG)))
    sweep_rad = swing_sign * float(np.deg2rad(target_deg))
    prev_pos = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
    final_theta = 0.0
    for idx in range(1, n_steps + 1):
        theta = (idx / n_steps) * sweep_rad
        arc_xy = _rotate_xy_about(grasp[:2], pivot_xy, theta)
        res = primitives.move_to(
            xyz=[float(arc_xy[0]), float(arc_xy[1]), float(grasp[2])],
            gripper=1.0,
            tol=0.020,
            step_clip=0.022,
            max_steps=80,
        ).data
        moves.append({"stage": "arc", **res})
        final_theta = theta
        cur_pos = np.asarray(res.get("final_eef_pos", prev_pos), dtype=float)
        disp = float(np.linalg.norm(cur_pos - prev_pos))
        prev_pos = cur_pos
        if env.terminated or env.truncated:
            break
        if sweep_deg is None and idx > 1 and disp < _STALL_DISP_M:
            break

    if not (env.terminated or env.truncated):
        phase = "release"
        primitives.release(max_steps=15)
        out_xy = _rotate_xy_about(
            grasp[:2] + 0.05 * cam_normal[:2], pivot_xy, final_theta
        )
        primitives.move_to(
            xyz=[
                float(out_xy[0]),
                float(out_xy[1]),
                float(grasp[2]) + PANDA_SPEC.carry_lift_m,
            ],
            gripper=-1.0,
            tol=0.020,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=40,
        )
    return _door_payload(
        env,
        phase,
        radius_m,
        moves,
        action="open",
        handle_xyz=handle_xyz.round(4).tolist(),
        sweep_deg=round(float(np.rad2deg(abs(final_theta))), 1),
    )


def _close_hinged_door(
    primitives: LiberoPrimitives,
    handle_xyz: np.ndarray,
    geom: dict[str, Any],
    cur_eef: np.ndarray,
    sweep_deg: float | None,
    moves: list[dict[str, Any]],
) -> ToolResult:
    env = primitives.env
    hinge_dir = geom["hinge_dir"]
    radius_m = float(geom["radius_m"])
    swing_sign = float(geom["swing_sign"])
    close_dir = geom["close_dir"]
    pivot_xy = handle_xyz[:2] + radius_m * hinge_dir[:2]
    shift_out = max(0.0, float(geom.get("free_ext", 0.0)) - PANDA_SPEC.finger_length_m)
    push_anchor_xy = handle_xyz[:2] - shift_out * hinge_dir[:2]
    outer_xy = push_anchor_xy - (PANDA_SPEC.palm_half_width_m + 0.015) * close_dir[:2]
    push_z = float(
        min(geom["door_mid_z"], geom["door_top_z"] - PANDA_SPEC.finger_length_m)
    )
    ready_z = max(
        float(cur_eef[2]), float(geom["door_top_z"]) + PANDA_SPEC.carry_lift_m
    )

    phase = "approach"
    primitives.set_gripper(gripper=1.0, steps=8)
    if carry_hops(primitives, cur_eef, outer_xy, ready_z, 1.0, moves):
        return _door_payload(env, phase, radius_m, moves)
    yaw = float(np.arctan2(close_dir[1], close_dir[0]))
    ready_res = move_pose_clear(
        primitives,
        [float(outer_xy[0]), float(outer_xy[1]), ready_z],
        yaw,
        gripper=1.0,
        tol=0.015,
        ori_tol=0.12,
        step_clip=0.022,
    )
    moves.append({"stage": "ready", **ready_res})
    lower_res: dict[str, Any] = {}
    if not (env.terminated or env.truncated):
        lower_res = primitives.move_to(
            xyz=[float(outer_xy[0]), float(outer_xy[1]), push_z],
            gripper=1.0,
            tol=0.012,
            step_clip=0.020,
            max_steps=70,
        ).data
        moves.append({"stage": "lower", **lower_res})
    if not (env.terminated or env.truncated) and (
        ready_res.get("final_dist_m", 0.0) > 0.045
        or lower_res.get("final_dist_m", 0.0) > 0.045
    ):
        return _door_payload(
            env,
            phase,
            radius_m,
            moves,
            action="close",
            error="Could not reach door close approach pose",
            handle_xyz=handle_xyz.round(4).tolist(),
        )

    phase = "sweep"
    target_deg = sweep_deg if sweep_deg is not None else _MAX_CLOSE_SWEEP_DEG
    n_steps = max(1, int(np.ceil(target_deg / _ARC_STEP_DEG)))
    close_rad = swing_sign * float(np.deg2rad(target_deg))
    prev_pos = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
    final_theta = 0.0
    for idx in range(1, n_steps + 1):
        if env.terminated or env.truncated:
            break
        theta = (idx / n_steps) * close_rad
        wp_xy = _rotate_xy_about(outer_xy, pivot_xy, theta)
        res = primitives.move_to(
            xyz=[float(wp_xy[0]), float(wp_xy[1]), push_z],
            gripper=1.0,
            tol=PANDA_SPEC.pos_tol_coarse_m,
            step_clip=0.022,
            max_steps=80,
        ).data
        moves.append({"stage": "arc_push", **res})
        final_theta = theta
        cur_pos = np.asarray(res.get("final_eef_pos", prev_pos), dtype=float)
        disp = float(np.linalg.norm(cur_pos - prev_pos))
        prev_pos = cur_pos
        if env.terminated or env.truncated:
            break
        if sweep_deg is None and idx > 1 and disp < _STALL_DISP_M:
            break

    if not (env.terminated or env.truncated):
        phase = "release"
        primitives.release(max_steps=12)
        cur_p = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
        away = cur_p[:2] - 0.06 * close_dir[:2]
        primitives.move_to(
            xyz=[float(away[0]), float(away[1]), ready_z],
            gripper=-1.0,
            tol=0.020,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=40,
        )
    return _door_payload(
        env,
        phase,
        radius_m,
        moves,
        action="close",
        handle_xyz=handle_xyz.round(4).tolist(),
        sweep_deg=round(float(np.rad2deg(abs(final_theta))), 1),
    )


@tool(name="hinged_door", exclude=("context",))
def hinged_door(
    observation: RGBDFrameRef,
    action: Literal["open", "close"] = "open",
    handle_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    door_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    target: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    hinge_side: Literal["left", "right"] | None = None,
    sweep_deg: Annotated[float, Field(ge=20.0, le=150.0)] | None = None,
    context: SkillContext,
) -> ToolResult:
    """Open or close a side-hinged door using measured RGB-D door radius and closed-loop arc sweep.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        action: 'open' grasps handle and sweeps outward; 'close' pushes door face inward.
        handle_point: Confirmed [row, col] on the door handle (or outer door edge when open).
        door_point: Optional [row, col] on the flat door face toward the hinge.
        target: Optional handle description when Molmo is connected.
        hinge_side: Optional hinge location ('left' or 'right'); auto-detected from 3D geometry.
        sweep_deg: Optional sweep arc angle in degrees (omit for closed-loop stop/success exit).
    """
    primitives = context.primitives
    env = primitives.env
    checked = validate_active_frame(
        context.state, env, observation, cameras=("agentview",)
    )
    if isinstance(checked, str):
        return error_result("localize", checked)
    _, world = checked

    resolved = resolve_pixel_or_ground(
        context,
        observation,
        world.shape[:2],
        query=target,
        point=handle_point,
        role="handle",
    )
    if isinstance(resolved, str):
        return error_result("localize", resolved)
    handle_point = resolved

    raw_now = env.raw_obs()
    cur_eef = np.asarray(raw_now["robot0_eef_pos"], dtype=float)
    cam_pos = cur_eef
    try:
        meta = context.state.load("agentview_metadata.json", step=observation.step)
        cam_pos = np.asarray(meta["extrinsic_cam2world"], dtype=float)[:3, 3]
    except Exception:
        pass

    fitted = fit_hinged_door_plane(
        world,
        handle_point,
        door_point,
        cam_pos,
        require_protrusion=(action == "open"),
        gripper=PANDA_SPEC,
    )
    if fitted is None:
        return error_result(
            "localize", "Could not fit vertical door plane at handle_point"
        )
    handle_xyz, cam_normal, door_xyz = fitted
    geom = measure_hinged_door_geometry(
        world, handle_xyz, cam_normal, door_xyz, action, hinge_side
    )
    moves: list[dict[str, Any]] = []
    if action == "open":
        return _open_hinged_door(
            primitives, handle_xyz, cam_normal, geom, cur_eef, sweep_deg, moves
        )
    return _close_hinged_door(primitives, handle_xyz, geom, cur_eef, sweep_deg, moves)


def bind_hinged_door(context: SkillContext) -> SkillBinding:
    """Bind the hinged-door skill to the session's robot tools."""
    return bind_skill_tool(
        _SKILL_SPEC,
        hinged_door.with_handler(partial(hinged_door, context=context)),
        context,
    )
