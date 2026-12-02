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

"""Closed-loop rotary knob skill (stove dials and rotary switches)."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.common import (
    PANDA_SPEC,
    carry_hops,
    choose_clear_yaw,
    move_pose_clear,
    validate_active_frame,
)
from robots.libero.skills.registry import SkillBinding, SkillContext
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

TURN_KNOB_CAPABILITY = "Turn a rotary knob or stove dial with adaptive height grasp and closed-loop rotation."
PIXEL_KNOB_INPUT = "Pass knob_point=[row, col] on the knob."
SEMANTIC_KNOB_INPUT = "Pass knob description (or knob_point to override)."

_PROBE_RAD = 0.30
_STEP_RAD = 0.38
_STOP_MIN_YAW_RAD = 0.08
_MAX_WRIST_SWEEP_RAD = float(np.deg2rad(150.0))


def _error_result(phase: str, error: str) -> ToolResult:
    return ToolResult(data={"phase": phase, "error": error}, capture_observation=False)


def _measure_knob_geometry(
    world: np.ndarray, knob_point: list[int]
) -> tuple[np.ndarray, float, float | None, float] | str:
    """Measure knob top position, deck height, adaptive grasp Z, and optional ridge yaw."""
    row, col = knob_point
    h, w = world.shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        return "knob_point is outside the observation"
    r = max(4, h // 64)
    patch = world[max(0, row - r) : row + r + 1, max(0, col - r) : col + r + 1].astype(
        np.float64
    )
    pts = patch.reshape(-1, 3)
    valid = pts[np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 0)]
    if len(valid) < 8:
        return "Selected knob_point has insufficient valid depth"
    center_px = world[row, col].astype(np.float64)
    if not (np.isfinite(center_px).all() and np.abs(center_px).sum() > 0):
        center_px = np.median(valid, axis=0)
    near = valid[np.linalg.norm(valid[:, :2] - center_px[:2], axis=1) < 0.04]
    if len(near) < 6:
        near = valid
    knob_top_z = float(np.percentile(near[:, 2], 95))
    rough_xy = np.median(near[:, :2], axis=0)

    # Measure surrounding mounting deck from an annular ring around the knob.
    ring_r = max(r * 3, h // 16)
    ring_patch = world[
        max(0, row - ring_r) : row + ring_r + 1, max(0, col - ring_r) : col + ring_r + 1
    ].astype(np.float64)
    ring_pts = ring_patch.reshape(-1, 3)
    ring_valid = ring_pts[
        np.isfinite(ring_pts).all(axis=1) & (np.abs(ring_pts).sum(axis=1) > 0)
    ]
    dxy_ring = np.linalg.norm(ring_valid[:, :2] - rough_xy, axis=1)
    annulus = ring_valid[
        (dxy_ring >= 0.03)
        & (dxy_ring <= 0.08)
        & (ring_valid[:, 2] > knob_top_z - 0.08)
        & (ring_valid[:, 2] < knob_top_z - 0.004)
    ]
    if len(annulus) >= 10:
        deck_z = float(np.median(annulus[:, 2]))
        knob_height = max(0.006, knob_top_z - deck_z)
    else:
        deck_z = float(np.percentile(near[:, 2], 10))
        knob_height = max(knob_top_z - deck_z, 2.0 * PANDA_SPEC.finger_engage_m)

    # Align palm_x along any elongated knob ridge using points elevated above deck_z.
    elevated_mask = (dxy_ring < 0.04) & (ring_valid[:, 2] > deck_z + 0.004)
    ridge = (
        ring_valid[elevated_mask]
        if int(np.count_nonzero(elevated_mask)) >= 6
        else near[near[:, 2] >= max(deck_z + 0.004, knob_top_z - 0.5 * knob_height)]
    )
    bar_yaw: float | None = None
    knob_xy = np.median(ridge[:, :2], axis=0) if len(ridge) >= 4 else rough_xy
    if len(ridge) >= 6:
        centered = ridge[:, :2] - ridge[:, :2].mean(axis=0)
        _, svals, vh = np.linalg.svd(centered, full_matrices=False)
        if svals[1] > 1e-6 and svals[0] / svals[1] >= 1.5:
            bar_yaw = float(np.arctan2(vh[0, 1], vh[0, 0]))

    knob_xyz = np.array([float(knob_xy[0]), float(knob_xy[1]), knob_top_z], dtype=float)
    engage = min(0.5 * knob_height, PANDA_SPEC.finger_engage_m)
    grasp_z = max(deck_z + PANDA_SPEC.pos_tol_fine_m, knob_top_z - engage)
    return knob_xyz, grasp_z, bar_yaw, knob_height


def _achieved_yaw(rot_data: dict[str, Any], requested_rad: float) -> float:
    if "start_yaw" in rot_data and "final_yaw" in rot_data:
        delta = (
            float(rot_data["final_yaw"]) - float(rot_data["start_yaw"]) + np.pi
        ) % (2.0 * np.pi) - np.pi
        return abs(delta)
    return abs(requested_rad)


@tool(name="turn_knob", exclude=("context",))
def turn_knob(
    observation: RGBDFrameRef,
    knob_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    knob: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    direction: Literal["auto", "ccw", "cw", "on", "off"] = "auto",
    angle_deg: Annotated[float, Field(ge=15.0, le=180.0)] | None = None,
    context: SkillContext,
) -> ToolResult:
    """Turn a rotary knob or stove dial with compliance probing and closed-loop rotation.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        knob_point: Confirmed [row, col] on the knob.
        knob: Optional knob description when Molmo is connected.
        direction: Requested rotation ('auto' probes compliance and reverses if blocked;
            'ccw'/'cw' force direction; 'on'/'off' prefer +yaw/-yaw with stop reversal).
        angle_deg: Optional target angle in degrees (omit to turn closed-loop until stop/success).
    """
    primitives = context.primitives
    env = primitives.env
    checked = validate_active_frame(
        context.state, env, observation, cameras=("agentview",)
    )
    if isinstance(checked, str):
        return _error_result("localize", checked)
    _, world = checked
    suffix = "_high" if observation.resolution == "high" else ""

    if context.grounder is not None and knob is not None:
        image_bytes = context.state.load_bytes(
            f"agentview{suffix}.png", step=observation.step
        )
        try:
            grounded = context.grounder.ground(image_bytes, knob)
        except (RpcError, TimeoutError) as exc:
            return _error_result("localize", f"Knob localization failed: {exc}")
        context.check_cancelled()
        h, w = world.shape[:2]
        if (
            not grounded.found
            or grounded.point_xy is None
            or grounded.image_size != (w, h)
            or not np.isfinite(grounded.point_xy).all()
        ):
            return _error_result(
                "localize", "Confirm knob_point=[row, col] on this frame and retry"
            )
        col, row = map(round, grounded.point_xy)
        knob_point = [row, col]
    elif knob_point is None:
        return _error_result(
            "localize",
            "Provide knob_point=[row, col]"
            if context.grounder is None
            else "Provide knob or knob_point=[row, col]",
        )

    located = _measure_knob_geometry(world, knob_point)
    if isinstance(located, str):
        return _error_result("localize", located)
    knob_xyz, grasp_z, bar_yaw, knob_height = located

    above = [
        float(knob_xyz[0]),
        float(knob_xyz[1]),
        float(knob_xyz[2]) + PANDA_SPEC.carry_lift_m,
    ]
    grasp = [float(knob_xyz[0]), float(knob_xyz[1]), grasp_z]
    raw_now = env.raw_obs()
    cur_eef = np.asarray(raw_now["robot0_eef_pos"], dtype=float)
    cur_quat = raw_now.get("robot0_eef_quat")
    if bar_yaw is None:
        yaw, _ = choose_clear_yaw(
            world,
            [above, grasp],
            cur_quat,
            z_floor=grasp_z + PANDA_SPEC.palm_clearance_z_m,
            z_ceil=float(knob_xyz[2]) + 0.40,
            cell_m=0.01,
        )
    else:
        yaw = bar_yaw

    moves: list[dict[str, Any]] = []
    phase = "approach"
    carry_z = max(float(cur_eef[2]), above[2] + 0.02)
    if carry_hops(primitives, cur_eef, above[:2], carry_z, -1.0, moves):
        return ToolResult(
            data={
                "status": "succeeded" if env.terminated else "truncated",
                "phase": phase,
                "knob_xyz": knob_xyz.round(4).tolist(),
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
            }
        )

    orient_res = move_pose_clear(
        primitives,
        above,
        yaw,
        gripper=-1.0,
        tol=0.012,
        ori_tol=PANDA_SPEC.ori_tol_rad,
        step_clip=0.022,
    )
    moves.append({"stage": "orient", **orient_res})
    if env.terminated or env.truncated:
        return ToolResult(
            data={
                "status": "succeeded" if env.terminated else "truncated",
                "phase": phase,
                "knob_xyz": knob_xyz.round(4).tolist(),
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
            }
        )

    descend_res = primitives.move_to(
        xyz=grasp,
        gripper=-1.0,
        tol=PANDA_SPEC.pos_tol_fine_m,
        step_clip=PANDA_SPEC.step_clip_fine_m,
        max_steps=70,
    ).data
    moves.append({"stage": "descend", **descend_res})
    if env.terminated or env.truncated:
        return ToolResult(
            data={
                "status": "succeeded" if env.terminated else "truncated",
                "phase": phase,
                "knob_xyz": knob_xyz.round(4).tolist(),
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
            }
        )

    phase = "grasp"
    primitives.set_gripper(gripper=1.0, steps=12)
    if env.terminated or env.truncated:
        return ToolResult(
            data={
                "status": "succeeded" if env.terminated else "truncated",
                "phase": phase,
                "knob_xyz": knob_xyz.round(4).tolist(),
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
            }
        )

    phase = "turn"
    if direction in ("ccw", "cw"):
        sign = 1.0 if direction == "ccw" else -1.0
        allow_reverse = False
    else:
        sign = -1.0 if direction == "off" else 1.0
        allow_reverse = True

    target_rad = (
        float(np.deg2rad(angle_deg)) if angle_deg is not None else _MAX_WRIST_SWEEP_RAD
    )
    total_achieved = 0.0
    first_step = True
    while not (env.terminated or env.truncated):
        remaining = target_rad - total_achieved
        if remaining <= 0.05 or total_achieved >= _MAX_WRIST_SWEEP_RAD:
            break
        req_mag = min(_PROBE_RAD if first_step else _STEP_RAD, remaining)
        req_delta = sign * req_mag
        rot_res = primitives.rotate_wrist(
            delta_yaw=req_delta, gripper=1.0, max_steps=75, step_clip=0.15
        ).data
        moves.append({"stage": "rotate", **rot_res})
        achieved = _achieved_yaw(rot_res, req_delta)
        if env.terminated or env.truncated:
            total_achieved += achieved
            break
        if first_step and allow_reverse and achieved < _STOP_MIN_YAW_RAD:
            sign = -sign
            first_step = False
            continue
        first_step = False
        total_achieved += achieved
        if achieved < _STOP_MIN_YAW_RAD:
            break

    if not (env.terminated or env.truncated):
        phase = "release"
        primitives.release(max_steps=15)
        primitives.move_to(
            xyz=above,
            gripper=-1.0,
            tol=PANDA_SPEC.pos_tol_coarse_m,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=40,
        )

    status = "succeeded" if env.terminated else "needs_continuation"
    if env.truncated and not env.terminated:
        status = "truncated"
    return ToolResult(
        data={
            "status": status,
            "phase": phase,
            "knob_xyz": knob_xyz.round(4).tolist(),
            "knob_height_m": round(knob_height, 4),
            "grasp_z": round(grasp_z, 4),
            "direction": direction,
            "achieved_deg": round(float(np.rad2deg(total_achieved)), 1),
            "moves": moves,
            "terminated": env.terminated,
            "truncated": env.truncated,
        }
    )


def bind_turn_knob(context: SkillContext) -> SkillBinding:
    """Bind the rotary knob skill to the session's robot tools."""
    guide = PIXEL_KNOB_INPUT if context.grounder is None else SEMANTIC_KNOB_INPUT
    return SkillBinding(
        replace(
            turn_knob.with_handler(partial(turn_knob, context=context)),
            description=f"{guide}\n{turn_knob.description}",
        ),
        f"{TURN_KNOB_CAPABILITY} {guide}",
    )
