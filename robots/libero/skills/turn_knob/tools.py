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
    choose_clear_yaw,
    move_pose_clear,
    validate_active_frame,
)
from robots.libero.skills.registry import SkillBinding, SkillContext
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

TURN_KNOB_CAPABILITY = (
    "Turn a rotary knob or stove dial by top-down grasping and rotating the wrist."
)
PIXEL_KNOB_INPUT = "Pass knob_point=[row, col] on the knob."
SEMANTIC_KNOB_INPUT = "Pass knob description (or knob_point to override)."


def _error_result(phase: str, error: str) -> ToolResult:
    return ToolResult(data={"phase": phase, "error": error}, capture_observation=False)


def _locate_knob(
    world: np.ndarray, knob_point: list[int]
) -> tuple[np.ndarray, float, float | None] | str:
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
    near = valid[np.linalg.norm(valid[:, :2] - center_px[:2], axis=1) < 0.045]
    if len(near) < 6:
        near = valid
    top_z = float(np.percentile(near[:, 2], 95))
    support_z = float(np.percentile(near[:, 2], 10))
    # Align palm_x along any elongated top ridge so fingers straddle its sides.
    ridge = near[near[:, 2] >= max(support_z + 0.008, top_z - 0.015)]
    bar_yaw: float | None = None
    knob_xy = np.median(ridge[:, :2], axis=0) if len(ridge) >= 4 else center_px[:2]
    if len(ridge) >= 6:
        centered = ridge[:, :2] - ridge[:, :2].mean(axis=0)
        _, svals, vh = np.linalg.svd(centered, full_matrices=False)
        if svals[1] > 1e-6 and svals[0] / svals[1] >= 1.5:
            bar_yaw = float(np.arctan2(vh[0, 1], vh[0, 0]))
    knob_xyz = np.array([float(knob_xy[0]), float(knob_xy[1]), top_z], dtype=float)
    grasp_z = max(support_z + 0.014, top_z - 0.010)
    return knob_xyz, grasp_z, bar_yaw


@tool(name="turn_knob", exclude=("context",))
def turn_knob(
    observation: RGBDFrameRef,
    knob_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    knob: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    direction: Literal["on", "off"] = "on",
    angle_deg: Annotated[float, Field(ge=20.0, le=180.0)] = 95.0,
    context: SkillContext,
) -> ToolResult:
    """Turn a stove dial or rotary knob on or off from a calibrated agentview frame.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        knob_point: Confirmed [row, col] on the knob.
        knob: Optional knob description when Molmo is connected.
        direction: Requested actuation direction ('on' rotates CCW, 'off' rotates CW).
        angle_deg: Target rotation angle in degrees.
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

    located = _locate_knob(world, knob_point)
    if isinstance(located, str):
        return _error_result("localize", located)
    knob_xyz, grasp_z, bar_yaw = located

    above = [float(knob_xyz[0]), float(knob_xyz[1]), float(knob_xyz[2]) + 0.08]
    grasp = [float(knob_xyz[0]), float(knob_xyz[1]), grasp_z]
    raw_now = env.raw_obs()
    cur_eef = np.asarray(raw_now["robot0_eef_pos"], dtype=float)
    cur_quat = raw_now.get("robot0_eef_quat")
    if bar_yaw is None:
        yaw, _ = choose_clear_yaw(
            world,
            [above, grasp],
            cur_quat,
            z_floor=grasp_z + 0.025,
            z_ceil=float(knob_xyz[2]) + 0.40,
        )
    else:
        yaw = bar_yaw

    moves: list[dict[str, Any]] = []
    phase = "approach"
    carry_z = max(float(cur_eef[2]), above[2] + 0.02)
    xy_delta = np.subtract(above[:2], cur_eef[:2])
    xy_dist = float(np.linalg.norm(xy_delta))
    if xy_dist > 0.20:
        hops = int(np.ceil(xy_dist / 0.20))
        for i in range(1, hops):
            frac = i / hops
            wp = [
                float(cur_eef[0] + frac * xy_delta[0]),
                float(cur_eef[1] + frac * xy_delta[1]),
                carry_z,
            ]
            moves.append(
                {
                    "stage": "carry",
                    **primitives.move_to(
                        xyz=wp, gripper=-1.0, tol=0.022, step_clip=0.025, max_steps=45
                    ).data,
                }
            )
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

    orient_res = move_pose_clear(
        primitives,
        [above[0], above[1], above[2]],
        yaw,
        gripper=-1.0,
        tol=0.012,
        ori_tol=0.10,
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
        xyz=grasp, gripper=-1.0, tol=0.008, step_clip=0.012, max_steps=70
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
    sign = 1.0 if direction == "on" else -1.0
    total_rad = sign * float(np.deg2rad(angle_deg))
    n_rot = max(1, int(np.ceil(abs(total_rad) / 1.05)))
    step_rad = total_rad / n_rot
    for _ in range(n_rot):
        rot_res = primitives.rotate_wrist(
            delta_yaw=step_rad, gripper=1.0, max_steps=75, step_clip=0.15
        ).data
        moves.append({"stage": "rotate", **rot_res})
        if env.terminated or env.truncated:
            break

    if not (env.terminated or env.truncated):
        phase = "release"
        primitives.release(max_steps=15)
        primitives.move_to(
            xyz=above, gripper=-1.0, tol=0.018, step_clip=0.025, max_steps=40
        )

    status = "succeeded" if env.terminated else "needs_continuation"
    if env.truncated and not env.terminated:
        status = "truncated"
    return ToolResult(
        data={
            "status": status,
            "phase": phase,
            "knob_xyz": knob_xyz.round(4).tolist(),
            "direction": direction,
            "angle_deg": float(angle_deg),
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
