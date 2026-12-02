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

"""Shared atomic geometry, perception, and clearance helpers for LIBERO skills."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.tools import (
    _grasp_support_height,
    recorded_rgbd_frame,
    top_down_palm_overlap,
)
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client
    from robots.libero.tools import LiberoPrimitives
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
    plausible = mask & np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
    pixels = np.argwhere(plausible)
    if not pixels.size:
        return "The selected body has no valid depth samples"
    extent = np.ptp(pixels, axis=0)
    if extent.min() > 64:
        # Masks can include background at the silhouette; restrict to interior depth.
        inset = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        interior = plausible & (inset >= extent.min() / 64)
        if interior.any():
            plausible = interior
            pixels = np.argwhere(plausible)
    samples = world[plausible].astype(np.float64)
    body_xyz = np.median(samples, axis=0)
    rim_z = float(np.percentile(samples[:, 2], 90))
    rows, cols = np.where(mask)
    table_z = _grasp_support_height(mask, world, rows, cols, rim_z)
    if table_z is None:
        table_z = float(np.percentile(samples[:, 2], 10))
    return {
        "mask": mask,
        "plausible": plausible,
        "pixels": pixels,
        "samples": samples,
        "extent": extent,
        "body_xyz": body_xyz,
        "rim_z": rim_z,
        "table_z": float(table_z),
    }


def _corridor_samples(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    exclude_mask: np.ndarray | None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    stride = max(1, min(world.shape[:2]) // 256)
    sub_world = world[::stride, ::stride, :3]
    valid = np.isfinite(sub_world).all(axis=2) & (np.abs(sub_world).sum(axis=2) > 0)
    if exclude_mask is not None:
        valid &= ~exclude_mask[::stride, ::stride]
    if z_floor is not None:
        valid &= sub_world[..., 2] > z_floor
    if z_ceil is not None:
        valid &= sub_world[..., 2] < z_ceil
    scene_pts = sub_world[valid]
    pts_list = [np.asarray(wp, dtype=np.float64) for wp in waypoints]
    expanded: list[np.ndarray] = []
    for idx, wp in enumerate(pts_list):
        expanded.append(wp)
        if idx + 1 < len(pts_list):
            expanded.append(0.5 * (wp + pts_list[idx + 1]))
    return scene_pts, expanded


def _overlap_for_yaw(
    scene_pts: np.ndarray,
    expanded: list[np.ndarray],
    yaw: float,
    z_floor: float | None,
    z_ceil: float | None,
) -> int:
    if not scene_pts.size:
        return 0
    total = 0
    for wp in expanded:
        rel = scene_pts - wp
        near = np.abs(rel[:, :2]).max(axis=1) < 0.13
        wp_floor = float(wp[2]) + 0.030
        if z_floor is not None:
            wp_floor = max(z_floor, wp_floor)
        near &= scene_pts[:, 2] > wp_floor
        raised = rel[near, :2]
        if raised.size:
            total += top_down_palm_overlap(raised, yaw)
    return int(total)


def corridor_palm_overlap(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
) -> int:
    """Count raised obstacle points inside the Panda palm along a waypoint corridor."""
    scene_pts, expanded = _corridor_samples(
        world, waypoints, exclude_mask, z_floor, z_ceil
    )
    return _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, z_ceil)


def choose_clear_yaw(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    current_quat: Sequence[float] | None,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
) -> tuple[float, int]:
    """Select the top-down wrist yaw with minimal obstacle overlap across the corridor."""
    heading = 0.0
    if current_quat is not None:
        hand_x = Rotation.from_quat(current_quat).as_matrix()[:2, 0]
        heading = float(np.arctan2(hand_x[1], hand_x[0]))
    offsets = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)
    yaw_options = [float(heading + np.deg2rad(off)) for off in offsets]
    scene_pts, expanded = _corridor_samples(
        world, waypoints, exclude_mask, z_floor, z_ceil
    )
    overlaps = [
        _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, z_ceil)
        for yaw in yaw_options
    ]
    best = int(np.argmin(overlaps))
    return yaw_options[best], overlaps[best]


def top_down_quat(yaw: float, current_quat: Sequence[float] | None) -> list[float]:
    """Return the closest top-down XYZW quaternion aligned with ``yaw``."""
    candidates = Rotation.from_euler("xz", [[np.pi, yaw], [np.pi, yaw + np.pi]])
    if current_quat is not None:
        cur = Rotation.from_quat(current_quat)
        chosen = min(candidates, key=lambda rot: (rot * cur.inv()).magnitude())
        return chosen.as_quat().tolist()
    return candidates[0].as_quat().tolist()


def move_pose_clear(
    primitives: LiberoPrimitives,
    xyz: Sequence[float],
    yaw: float,
    *,
    gripper: float,
    tol: float = 0.008,
    ori_tol: float = 0.08,
    step_clip: float = 0.020,
    max_steps: int = 100,
) -> dict[str, Any]:
    """Servo to ``xyz`` with a top-down wrist aligned to ``yaw``."""
    raw = primitives.env.raw_obs()
    quat = top_down_quat(yaw, raw.get("robot0_eef_quat"))
    return primitives.move_pose(
        xyz=[float(v) for v in xyz],
        target_quat=quat,
        gripper=gripper,
        tol=tol,
        ori_tol=ori_tol,
        step_clip=step_clip,
        max_steps=max_steps,
    ).data
