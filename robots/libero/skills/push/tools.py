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

from dataclasses import replace
from functools import partial
from io import BytesIO
from typing import Annotated

import numpy as np
from PIL import Image
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.registry import SkillBinding, SkillContext
from robots.libero.tools import back_project, recorded_rgbd_frame, top_down_palm_blocked
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

PUSH_CAPABILITY = (
    "Push a visible contact surface along a horizontal line with an empty gripper."
)
PIXEL_CONTACT = "Pass contact_point=[row, col] on the side or edge to push."
SEMANTIC_CONTACT = "Describe the side or edge to push with contact."


def _localization_error(error: str) -> ToolResult:
    return ToolResult(
        data={"phase": "localize", "error": error}, capture_observation=False
    )


def _descent_yaw(
    world: np.ndarray, approach: np.ndarray, above_z: float, heading: float
) -> float:
    stride = max(1, min(world.shape[:2]) // 512)
    nearby = world[::stride, ::stride].reshape(-1, 3) - approach
    raised = (
        (np.abs(nearby[:, :2]).max(axis=1) < 0.125)
        & (nearby[:, 2] > 0.030)
        & (nearby[:, 2] < above_z - approach[2] + 0.15)
    )
    obstacles = nearby[raised, :2]
    for offset in (0, -30, 30, -60, 60, 90):
        yaw = heading + np.deg2rad(offset)
        if not top_down_palm_blocked(obstacles, yaw):
            return float(yaw)
    return heading


@tool(exclude=("context",))
def push(
    observation: RGBDFrameRef,
    contact_point: Annotated[list[int], Field(min_length=2, max_length=2)]
    | None = None,
    *,
    direction_xy: Annotated[list[float], Field(min_length=2, max_length=2)],
    contact: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    travel_m: Annotated[float, Field(ge=0.015, le=0.22)] = 0.18,
    approach_m: Annotated[float, Field(ge=0.035, le=0.12)] = 0.085,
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
        contact: Describe the contact surface when Molmo is connected. Pass
            contact_point alone to retry with a confirmed pixel.
        travel_m: Maximum push travel in metres.
        approach_m: Distance behind the surface at the descent waypoint, in metres.
    """
    state, primitives = context.state, context.primitives
    env = primitives.env
    record = state.latest_record()
    if (
        record is None
        or env.terminated
        or env.truncated
        or observation.camera not in ("agentview", "wrist")
        or observation.resolution not in ("high", "low")
        or recorded_rgbd_frame(
            state, record, observation.camera, observation.resolution
        )
        != observation
    ):
        return _localization_error(
            "Use a current calibrated frame in an active episode"
        )
    direction = np.array([*direction_xy, 0.0], dtype=float)
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-6:
        return _localization_error("Provide a finite nonzero XY direction")
    direction /= norm
    if context.grounder is not None and contact is not None:
        suffix = "_high" if observation.resolution == "high" else ""
        image = state.load_bytes(
            f"{observation.camera}{suffix}.png", step=observation.step
        )
        with Image.open(BytesIO(image)) as png:
            size = png.size
        try:
            grounded = context.grounder.ground(image, contact)
        except (RpcError, TimeoutError) as exc:
            return _localization_error(f"Contact localization failed: {exc}")
        context.check_cancelled()
        if (
            not grounded.found
            or grounded.point_xy is None
            or grounded.image_size != size
            or not np.isfinite(grounded.point_xy).all()
        ):
            return _localization_error(
                "Confirm the contact on this frame and retry with contact_point alone"
            )
        col, row = map(round, grounded.point_xy)
        contact_point = [row, col]
    if contact_point is None:
        return _localization_error(
            "Provide contact_point=[row, col] when Molmo is unavailable"
            if context.grounder is None
            else "Provide contact or contact_point=[row, col]"
        )
    arrays: dict[str, np.ndarray] = {}
    depth = back_project(
        step=observation.step,
        camera=observation.camera,
        resolution=observation.resolution,
        row=contact_point[0],
        col=contact_point[1],
        state=state,
        arrays=arrays,
    )
    if depth.is_error:
        return _localization_error(depth.data["error"])
    point = depth.data["world_xyz"]

    raw = env.raw_obs()
    current = np.asarray(raw["robot0_eef_pos"], dtype=float)
    approach = np.asarray(point) - approach_m * direction
    above = approach.copy()
    above[2] = max(current[2], approach[2] + 0.14)
    contact_pose = np.asarray(point) - 0.025 * direction
    target = contact_pose + travel_m * direction
    rotation = Rotation.from_quat(raw["robot0_eef_quat"]).as_matrix()
    heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    yaw = _descent_yaw(
        arrays[depth.data["source_artifact"]], approach, above[2], heading
    )
    needs_orientation = rotation[2, 2] >= -0.98 or yaw != heading
    moves = []
    phase = "close_gripper"
    waypoint = current

    def outcome(error: str | None = None) -> ToolResult:
        data = {
            "phase": phase,
            "moves": moves,
            "contact_xyz": point,
            "contact_point": contact_point,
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
        ("contact", contact_pose, 0.010, 0.010, 85),
        ("push", target, 0.012, 0.012, 120),
    ]
    for phase, waypoint, tolerance, clip, steps in route:
        if phase == "descend" and needs_orientation:
            phase, waypoint = "orient", above
            oriented = primitives.move_pose(
                xyz=above.tolist(),
                target_quat=Rotation.from_euler("xz", [np.pi, yaw]).as_quat().tolist(),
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
                return outcome("Top-down approach pose did not converge")
            phase, waypoint = "descend", approach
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
    guide = PIXEL_CONTACT if context.grounder is None else SEMANTIC_CONTACT
    return SkillBinding(
        replace(
            push.with_handler(partial(push, context=context)),
            description=f"{guide}\n{push.description}",
        ),
        f"{PUSH_CAPABILITY} {guide}",
    )
