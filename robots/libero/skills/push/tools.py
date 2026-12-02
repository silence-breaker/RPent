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

"""Locate a push contact and guide the planner's primitive calls."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from io import BytesIO
from typing import Annotated

import numpy as np
from PIL import Image
from pydantic import Field
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.registry import SkillBinding, SkillContext
from robots.libero.tools import (
    back_project,
    probe_depth,
    recorded_rgbd_frame,
    top_down_palm_overlap,
)
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

PUSH_CAPABILITY = (
    "For a push, mark the contact and a point inside the moving body on "
    "the current image. Use the validated contact and wrist candidates."
)
PIXEL_CONTACT = "Pass contact_point=[row, col] on the side or edge to push."
SEMANTIC_CONTACT = "Describe the side or edge to push with contact."


def _localization_error(error: str) -> ToolResult:
    return ToolResult(
        data={"phase": "localize", "error": error}, capture_observation=False
    )


def _depth_wrist_yaw(
    world: np.ndarray, contact_xyz: list[float], current_quat: list[float] | None
) -> tuple[float, int] | None:
    stride = max(1, min(world.shape[:2]) // 512)
    relative = world[::stride, ::stride, :3].reshape(-1, 3) - contact_xyz
    raised = relative[
        (np.abs(relative[:, :2]).max(axis=1) < 0.13) & (relative[:, 2] > 0.030),
        :2,
    ]
    if not raised.size:
        return None

    heading = 0.0
    if current_quat is not None:
        hand_x = Rotation.from_quat(current_quat).as_matrix()[:2, 0]
        heading = np.arctan2(hand_x[1], hand_x[0])
    offsets = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)
    yaw_options = heading + np.deg2rad(offsets)
    overlap = [top_down_palm_overlap(raised, yaw) for yaw in yaw_options]
    best = int(np.argmin(overlap))
    return float(yaw_options[best]), overlap[best]


def _confirm_contact(
    context: SkillContext,
    observation: RGBDFrameRef,
    body_point: list[int],
    contact_point: list[int],
    world: np.ndarray,
) -> list[int] | str:
    sam3 = context.sam3_client
    assert sam3 is not None
    suffix = "_high" if observation.resolution == "high" else ""
    image = context.state.load_bytes(
        f"{observation.camera}{suffix}.png", step=observation.step
    )
    try:
        body = sam3.segment(image, point=body_point)
    except (RpcError, TimeoutError) as exc:
        return f"Body segmentation failed: {exc}"
    context.check_cancelled()
    mask = body.mask
    if (
        not body.found
        or mask is None
        or mask.shape != world.shape[:2]
        or not mask[tuple(body_point)]
    ):
        return "Mark a visible interior pixel on the moving body"
    plausible = mask & np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
    pixels = np.argwhere(plausible)
    if not pixels.size:
        return "The selected body has no valid depth samples"
    extent = np.ptp(pixels, axis=0)
    if extent.min() > 64:
        # Masks can include background at the silhouette. Use nearby interior depth.
        inset = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        interior = plausible & (inset >= extent.min() / 64)
        if interior.any():
            plausible = interior
            pixels = np.argwhere(plausible)
    if plausible[tuple(contact_point)]:
        return contact_point
    distances = np.square(pixels - contact_point).sum(axis=1)
    closest = int(np.argmin(distances))
    if distances[closest] > (extent @ extent) / 36:
        return "Contact pixel is far from the moving body; choose a visible edge"
    return pixels[closest].tolist()


@tool(readonly=True, exclude=("context",))
def push(
    observation: RGBDFrameRef,
    contact_point: Annotated[list[int], Field(min_length=2, max_length=2)]
    | None = None,
    *,
    contact: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    points: dict[str, Annotated[list[int], Field(min_length=2, max_length=2)]]
    | None = None,
    windows: dict[str, Annotated[list[int], Field(min_length=4, max_length=4)]]
    | None = None,
    obstacle_edge: Annotated[list[str], Field(min_length=2, max_length=2)]
    | None = None,
    context: SkillContext,
) -> ToolResult:
    """Measure a visible contact for a push without moving the robot.

    In the first cell, mark the visible push edge and include points["body"]
    on the object or panel to move. With SAM3, this validates the contact
    and corrects nearby misses. Use the returned contact_xyz and contact_point.
    Measure the reference edge, destination and a separate clear
    descent area. If the destination reference needs segmentation, call
    segment with its name and a fallback_point on its visible surface, then
    measure it in the same cell. For "in front of", mark free support surface
    outside the fixture's front edge. For a sliding panel, measure the
    opening and fixed frame to infer its closing direction.

    For low contact near an obstacle, approach from open space. If descending
    beside a horizontal support, use a measured clear patch for the high
    waypoint and descent. Keep the pushing finger above the support and
    align it with the side or rim. Close the empty gripper with set_gripper.

    For a top-down approach near an obstacle, use a returned
    wrist_quaternions_xyzw candidate as move_pose(target_quat=...).
    The wrist candidates minimize visible palm overlap at the contact.
    When wrist_visible_overlap is nonzero, check the approach and select
    a clearer contact or path if needed. To align to a chosen edge,
    pass two separated measured point names as obstacle_edge.
    Choose the turning path with clearance from the current wrist pose.
    Compare final_dist_m and final_rotation_error_rad in log.result with
    the requested tolerances. If the approach stalls, change the wrist
    orientation or contact edge before repeating. A crowded contact edge
    may require first moving the body into open space.

    Group the measured approach and its checks in one cell. After initial
    contact, verify displacement in the latest frame. If the wrist moved
    and the body stopped following, locate its new edge and re-establish
    contact before another push. Aim through the updated body's center
    toward the goal. Check native termination.

    Args:
        observation: Current calibrated frame from the overview or last action.
        contact_point: Visible [row, col] on the side or edge to push.
        contact: Describe the contact surface when Molmo is connected. Pass
            contact_point alone to retry with a confirmed pixel.
        points: Named [row, col] pixels for task geometry on this frame.
            Use "body" for a visible interior pixel on the object to move.
        windows: Named [row_start, row_end, col_start, col_end] regions with
            exclusive ends. Points and windows share up to 31 extra samples.
        obstacle_edge: Names of two points on a horizontal obstacle edge in
            points. Returns two top-down XYZW wrist quaternion candidates
            with the palm's long axis parallel to the measured edge.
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
    if points is not None and "contact" in points:
        return _localization_error("Use contact_point for the push contact pixel")
    arrays: dict[str, np.ndarray] = {}
    depth = probe_depth(
        observation,
        points={**(points or {}), "contact": contact_point},
        windows=windows,
        state=state,
        arrays=arrays,
    )
    if depth.is_error:
        return _localization_error(depth.data["error"])
    measured = depth.data["points"]
    contact_xyz = measured.pop("contact")
    if isinstance(contact_xyz, dict):
        return _localization_error(contact_xyz["error"])
    suffix = "_high" if observation.resolution == "high" else ""
    world = arrays[f"{observation.camera}_world{suffix}.npz"]
    original_contact = contact_point
    if context.sam3_client is not None and "body" in measured:
        if isinstance(measured["body"], dict):
            return _localization_error(measured["body"]["error"])
        confirmed = _confirm_contact(
            context, observation, points["body"], contact_point, world
        )
        if isinstance(confirmed, str):
            return _localization_error(confirmed)
        if confirmed != contact_point:
            contact_point = confirmed
            projected = back_project(
                row=confirmed[0],
                col=confirmed[1],
                step=observation.step,
                camera=observation.camera,
                resolution=observation.resolution,
                state=state,
                arrays=arrays,
            )
            if projected.is_error:
                return _localization_error(projected.data["error"])
            contact_xyz = projected.data["world_xyz"]
    result = {
        "observation": depth.data["observation"],
        "contact_xyz": contact_xyz,
        "contact_point": contact_point,
    }
    if contact_point != original_contact:
        result["original_contact_point"] = original_contact
    if points:
        result["points"] = measured
    if windows:
        result["windows"] = depth.data["windows"]
    yaw = None
    if obstacle_edge is not None:
        start, end = (measured.get(name) for name in obstacle_edge)
        if isinstance(start, list) and isinstance(end, list):
            dx, dy = np.subtract(end[:2], start[:2])
            if dx != 0 or dy != 0:
                yaw = np.arctan2(dx, -dy)
        if yaw is None:
            result["wrist_alignment_error"] = (
                "Choose two measured edge points with distinct world XY positions"
            )
    else:
        estimate = _depth_wrist_yaw(
            world, contact_xyz, record.state.get("robot0_eef_quat")
        )
        if estimate is not None:
            yaw, result["wrist_visible_overlap"] = estimate
    if yaw is not None:
        rotations = Rotation.from_euler("xz", [[np.pi, yaw], [np.pi, yaw + np.pi]])
        result["wrist_quaternions_xyzw"] = rotations.as_quat().tolist()
    return ToolResult(
        data=result,
        capture_observation=False,
    )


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
