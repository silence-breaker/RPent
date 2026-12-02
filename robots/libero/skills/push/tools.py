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

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.registry import SkillBinding, SkillContext
from robots.libero.tools import back_project, recorded_rgbd_frame
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

PUSH_CAPABILITY = (
    "For sliding an object or closing a panel, measure a visible push contact "
    "and use the motion primitives."
)
PIXEL_CONTACT = "Pass contact_point=[row, col] on the side or edge to push."
SEMANTIC_CONTACT = "Describe the side or edge to push with contact."


def _localization_error(error: str) -> ToolResult:
    return ToolResult(
        data={"phase": "localize", "error": error}, capture_observation=False
    )


@tool(readonly=True, exclude=("context",))
def push(
    observation: RGBDFrameRef,
    contact_point: Annotated[list[int], Field(min_length=2, max_length=2)]
    | None = None,
    *,
    contact: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    context: SkillContext,
) -> ToolResult:
    """Measure a visible contact for a push without moving the robot.

    In the first cell, use the overview to identify the moving body and the
    destination or slide axis. Use segment with a short object name if the
    reference is ambiguous. For "in front of" a fixture, locate the free
    support surface outside its front edge, using visible features to infer
    the fixture's front. For a panel, infer its closing direction from the
    opening and the fixed frame. Batch points for the moving body, destination,
    and nearby obstacles with probe_depth. Use measured geometry to set the
    direction and displacement.

    Choose a visible push edge and a separate descent point on a broad patch
    of unobstructed support surface. Use probe_depth on the descent point and
    its surroundings to check clearance for the gripper and wrist. When the
    direct line starts against a fixture, choose the edge accessible from
    the open patch and move the body into free space before redirecting it.
    Close an empty gripper with set_gripper. Move high above the measured
    descent point, descend there, then move laterally to the contact. For a
    thin object, align the pushing finger with the measured side or rim
    and keep the finger above the support surface.

    Run the measured approach in the same cell. After each move_to or
    move_pose, read final_dist_m from log.result when the response contains
    an observation. On a stall, stop that route and choose a different
    descent point or wrist pose. Make an initial contact move, then measure
    the body's position in the latest RGB-D frame to verify it moved with
    the gripper. Use the remaining object-to-goal displacement for further
    pushes and check the native termination flag.

    Args:
        observation: Current calibrated frame from the overview or last action.
        contact_point: Visible [row, col] on the side or edge to push.
        contact: Describe the contact surface when Molmo is connected. Pass
            contact_point alone to retry with a confirmed pixel.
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
    depth = back_project(
        step=observation.step,
        camera=observation.camera,
        resolution=observation.resolution,
        row=contact_point[0],
        col=contact_point[1],
        state=state,
    )
    if depth.is_error:
        return _localization_error(depth.data["error"])
    return ToolResult(
        data={
            "observation": observation.model_dump(),
            "contact_xyz": depth.data["world_xyz"],
            "contact_point": contact_point,
        },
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
