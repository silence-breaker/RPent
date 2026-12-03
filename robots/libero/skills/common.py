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

"""Temporary compatibility wrapper during LIBERO skill refactoring."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from components.tools.rgbd.geometry.manipulation import (
    choose_clear_yaw as _geom_choose_clear_yaw,
)
from components.tools.rgbd.geometry.manipulation import (
    corridor_obstacle_cells as _geom_corridor_obstacle_cells,
)
from components.tools.rgbd.geometry.manipulation import (
    corridor_palm_overlap as _geom_corridor_palm_overlap,
)
from components.tools.rgbd.geometry.manipulation import (
    extract_mask_body,
    fit_vertical_plane,
    overhead_obstacle_cells,
)
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.perception import recorded_rgbd_frame
from robots.libero.primitives import (
    PANDA_SPEC,
    RobotSpec,
    carry_hops,
    is_top_down,
    move_pose_clear,
    top_down_quat,
)
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client
    from rpent.session import EnvState, StepRecord


def validate_active_frame(
    state: EnvState,
    env: Any,
    observation: RGBDFrameRef,
    *,
    cameras: tuple[str, ...] = ("agentview", "wrist"),
) -> tuple[StepRecord, np.ndarray] | str:
    """Validate an active episode frame reference and return its record and world map."""
    record = state.latest_record()
    if (
        record is None
        or env.terminated
        or env.truncated
        or observation.camera not in cameras
        or observation.resolution not in ("high", "low")
        or recorded_rgbd_frame(
            state, record, observation.camera, observation.resolution
        )
        != observation
    ):
        return "Use a current calibrated frame in an active episode"
    suffix = "_high" if observation.resolution == "high" else ""
    world = state.load(f"{observation.camera}_world{suffix}.npz", step=observation.step)
    return record, world


def segment_body(
    sam3_client: Sam3Client,
    state: EnvState,
    observation: RGBDFrameRef,
    world: np.ndarray,
    *,
    point: list[int] | None = None,
    prompt: str | None = None,
    image_bytes: bytes | None = None,
    check_cancelled: Callable[[], None] = lambda: None,
) -> dict[str, Any] | str:
    """Segment a target body and extract inset depth samples, center, rim, and table height."""
    if image_bytes is None:
        suffix = "_high" if observation.resolution == "high" else ""
        image_bytes = state.load_bytes(
            f"{observation.camera}{suffix}.png", step=observation.step
        )
    try:
        result = sam3_client.segment(
            image_bytes, text_prompt=prompt if point is None else None, point=point
        )
    except (RpcError, TimeoutError) as exc:
        return f"Body segmentation failed: {exc}"
    check_cancelled()
    mask = result.mask
    if (
        not result.found
        or mask is None
        or mask.shape != world.shape[:2]
        or (point is not None and not mask[tuple(point)])
    ):
        return "Mark a visible interior pixel on the moving body"
    body = extract_mask_body(mask, world)
    if body is None:
        return "The selected body has no valid depth samples"
    return body


def corridor_palm_overlap(
    world: np.ndarray,
    waypoints: Any,
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
) -> int:
    return _geom_corridor_palm_overlap(
        world,
        waypoints,
        yaw,
        exclude_mask=exclude_mask,
        z_floor=z_floor,
        z_ceil=z_ceil,
        gripper=PANDA_SPEC,
    )


def corridor_obstacle_cells(
    world: np.ndarray,
    waypoints: Any,
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float = 0.01,
) -> int:
    return _geom_corridor_obstacle_cells(
        world,
        waypoints,
        yaw,
        exclude_mask=exclude_mask,
        z_floor=z_floor,
        z_ceil=z_ceil,
        cell_m=cell_m,
        gripper=PANDA_SPEC,
    )


def choose_clear_yaw(
    world: np.ndarray,
    waypoints: Any,
    current_quat: Any,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float | None = None,
) -> tuple[float, int]:
    return _geom_choose_clear_yaw(
        world,
        waypoints,
        current_quat,
        exclude_mask=exclude_mask,
        z_floor=z_floor,
        z_ceil=z_ceil,
        cell_m=cell_m,
        gripper=PANDA_SPEC,
    )


__all__ = [
    "PANDA_SPEC",
    "RobotSpec",
    "carry_hops",
    "choose_clear_yaw",
    "corridor_obstacle_cells",
    "corridor_palm_overlap",
    "fit_vertical_plane",
    "is_top_down",
    "move_pose_clear",
    "overhead_obstacle_cells",
    "segment_body",
    "top_down_quat",
    "validate_active_frame",
]
