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

"""Compose LIBERO primitives for a push from a calibrated surface point."""

from __future__ import annotations

from functools import partial
from typing import Annotated

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.registry import SkillBinding, SkillContext
from robots.libero.tools import probe_depth
from rpent.tools import ToolResult, tool

PUSH_CAPABILITY = (
    "Push a visible contact surface along a horizontal line with an empty gripper."
)


@tool(exclude=("context",))
def push(
    observation: RGBDFrameRef,
    contact_point: Annotated[list[int], Field(min_length=2, max_length=2)],
    direction_xy: Annotated[list[float], Field(min_length=2, max_length=2)],
    travel_m: Annotated[float, Field(ge=0.015, le=0.22)] = 0.18,
    approach_m: Annotated[float, Field(ge=0.035, le=0.12)] = 0.085,
    *,
    context: SkillContext,
) -> ToolResult:
    """Push a visible surface with an empty gripper and a clear approach.

    Choose a contact point on the side facing away from the destination.
    For a sliding panel, push inward along its slide axis. For a tabletop
    object, choose an exposed edge and a clear path to the target region.
    For a crowded approach, use a shorter approach_m if the descent is clear.
    Use the returned observation to check displacement and native termination.
    The recovery payload describes the attempted waypoint and gripper command.

    Args:
        observation: Current calibrated frame from the overview or last action.
        contact_point: Visible [row, col] on the side or edge to push.
        direction_xy: Push direction in world XY coordinates. It is normalized.
        travel_m: Maximum push travel in metres.
        approach_m: Distance behind the surface at the descent waypoint, in metres.
    """
    state, primitives = context.state, context.primitives
    env = primitives.env
    if observation.step != state.latest_step or env.terminated or env.truncated:
        return ToolResult(
            data={
                "phase": "localize",
                "error": "Use a current frame in an active episode",
            },
            capture_observation=False,
        )
    direction = np.array([*direction_xy, 0.0], dtype=float)
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-6:
        return ToolResult(
            data={
                "phase": "localize",
                "error": "Provide a finite nonzero XY direction",
            },
            capture_observation=False,
        )
    direction /= norm
    depth = probe_depth(observation, points={"contact": contact_point}, state=state)
    point = depth.data.get("points", {}).get("contact")
    if not isinstance(point, list):
        error = point["error"] if isinstance(point, dict) else depth.data["error"]
        return ToolResult(
            data={"phase": "localize", "error": error},
            capture_observation=False,
        )

    raw = env.raw_obs()
    current = np.asarray(raw["robot0_eef_pos"], dtype=float)
    approach = np.asarray(point) - approach_m * direction
    above = approach.copy()
    above[2] = max(current[2], approach[2] + 0.14)
    contact = np.asarray(point) - 0.025 * direction
    target = contact + travel_m * direction
    moves = []
    phase = "close_gripper"
    waypoint = current

    def outcome(error: str | None = None) -> ToolResult:
        data = {
            "phase": phase,
            "moves": moves,
            "contact_xyz": point,
            "push_direction": direction.tolist(),
            "terminated": env.terminated,
            "truncated": env.truncated,
        }
        if not (env.terminated or env.truncated):
            data.update(
                status="needs_continuation",
                recovery={"target_xyz": waypoint.tolist(), "gripper_command": 1},
            )
            if error is not None:
                data["error"] = error
        return ToolResult(data=data)

    primitives.set_gripper(gripper=1.0, steps=14)
    if env.terminated or env.truncated:
        return outcome()
    aperture = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
    if aperture > 0.008:
        return outcome("Check the gripper is empty before pushing")

    ready = current.copy()
    ready[2] = above[2]
    segments = max(1, int(np.ceil(np.linalg.norm(above[:2] - current[:2]) / 0.20)))
    route = [
        ("clearance", ready, 0.012, 0.025, 100),
        *(
            ("approach", ready + t * (above - ready), 0.012, 0.025, 100)
            for t in np.linspace(1 / segments, 1, segments)
        ),
        ("descend", approach, 0.012, 0.014, 100),
        ("contact", contact, 0.010, 0.010, 85),
        ("push", target, 0.012, 0.012, 120),
    ]
    top_down = Rotation.from_quat(raw["robot0_eef_quat"]).as_matrix()[2, 2] < -0.98
    for phase, waypoint, tolerance, clip, steps in route:
        if phase == "descend" and not top_down:
            oriented = primitives.move_pose(
                xyz=above.tolist(),
                target_quat=[1.0, 0.0, 0.0, 0.0],
                gripper=1.0,
            )
            moves.append({"stage": "orient", **oriented.data})
            if env.terminated or env.truncated:
                return outcome()
            if (
                oriented.is_error
                or oriented.data["final_dist_m"] > 0.012
                or oriented.data["final_rotation_error_rad"] > 0.05
            ):
                phase, waypoint = "orient", above
                return outcome("Top-down approach pose did not converge")
        motion = primitives.move_to(
            xyz=waypoint.tolist(),
            gripper=1.0,
            tol=tolerance,
            step_clip=clip,
            max_steps=steps,
        )
        moves.append({"stage": phase, **motion.data})
        if env.terminated or env.truncated:
            return outcome()
        if motion.is_error or motion.data["final_dist_m"] > tolerance:
            return outcome(f"Motion did not converge during {phase}")
    return outcome()


def bind_push(context: SkillContext) -> SkillBinding:
    """Bind the push skill to the current session's robot tools."""
    return SkillBinding(
        push.with_handler(partial(push, context=context)), PUSH_CAPABILITY
    )
