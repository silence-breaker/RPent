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

"""Robot-agnostic RGB-D manipulation geometry extracted from depth and segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class GripperGeometry:
    """Kinematic footprint and engagement tolerances of a parallel-jaw gripper."""

    gripper_max_open_m: float = 0.08
    finger_length_m: float = 0.045
    finger_engage_m: float = 0.012
    palm_half_width_m: float = 0.065
    palm_half_x_m: float = 0.042
    palm_half_y_m: float = 0.113
    palm_clearance_z_m: float = 0.030
    wrist_clearance_height_m: float = 0.20


DEFAULT_GRIPPER = GripperGeometry()
_RIM_OBSTACLE_TILT_DEG = 15.0


@dataclass(frozen=True)
class PullGeometry:
    """Measured vertical panel front, handle anchor, outward pull axis, and protrusion."""

    surface: np.ndarray
    handle: np.ndarray
    axis: np.ndarray
    protrusion: float


def finite_points(points: np.ndarray) -> np.ndarray:
    """Filter out NaN/inf and origin dummy rows from an (N, 3) point array."""
    pts = np.asarray(points, dtype=np.float64)
    return pts[np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 1e-6)]


def world_patch(world: np.ndarray, point: Sequence[int], radius: int) -> np.ndarray:
    """Extract a flattened RGB-D world patch around ``[row, col]``."""
    row, col = int(point[0]), int(point[1])
    height, width = world.shape[:2]
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError("Selected pixel is outside the calibrated image")
    return (
        world[
            max(0, row - radius) : row + radius + 1,
            max(0, col - radius) : col + radius + 1,
        ]
        .reshape(-1, 3)
        .astype(np.float64)
    )


def estimate_support_height(
    mask: np.ndarray,
    world_map: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    top_z: float,
) -> float | None:
    """Estimate a horizontal support surface from pixels surrounding a mask."""
    margin = max(2, int(round(min(np.ptp(rows), np.ptp(cols)) * 0.2)))
    for padding in (margin, 2 * margin):
        row_slice = slice(max(0, rows.min() - padding), rows.max() + padding + 1)
        col_slice = slice(max(0, cols.min() - padding), cols.max() + padding + 1)
        nearby = world_map[row_slice, col_slice][~mask[row_slice, col_slice]]
        valid = np.isfinite(nearby).all(axis=1) & (np.abs(nearby).sum(axis=1) > 1e-6)
        heights = nearby[valid, 2]
        if heights.size >= 20:
            low = np.percentile(heights, 25)
            plane = heights[np.abs(heights - low) <= 0.002]
            if low <= top_z - 0.004 and plane.size >= max(20, heights.size * 0.25):
                return float(np.median(plane))
    return None


def extract_mask_body(mask: np.ndarray, world: np.ndarray) -> dict[str, Any] | None:
    """Extract inset depth samples, center, rim height, and support height for a mask."""
    plausible = mask & np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
    pixels = np.argwhere(plausible)
    if not pixels.size:
        return None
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
    table_z = estimate_support_height(mask, world, rows, cols, rim_z)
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


def palm_inside_mask(
    relative_xy: np.ndarray,
    yaw: float,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> np.ndarray:
    """Return a boolean mask of points inside the oriented top-down palm box."""
    palm_x = np.array([np.cos(yaw), np.sin(yaw)])
    jaw_axis = np.array([-palm_x[1], palm_x[0]])
    return (np.abs(relative_xy @ palm_x) < gripper.palm_half_x_m) & (
        np.abs(relative_xy @ jaw_axis) < gripper.palm_half_y_m
    )


def top_down_palm_overlap(
    relative_xy: np.ndarray,
    yaw: float,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> int:
    """Count raised scene samples inside the gripper palm footprint."""
    return int(np.count_nonzero(palm_inside_mask(relative_xy, yaw, gripper)))


def top_down_palm_blocked(
    relative_xy: np.ndarray,
    yaw: float,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> bool:
    """Check raised scene samples against the gripper palm footprint."""
    return top_down_palm_overlap(relative_xy, yaw, gripper) >= 8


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
    *,
    cell_m: float | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> int:
    if not scene_pts.size:
        return 0
    total = 0
    box_half = gripper.palm_half_width_m * 2.0
    for wp in expanded:
        rel = scene_pts - wp
        near = np.abs(rel[:, :2]).max(axis=1) < box_half
        wp_floor = float(wp[2]) + gripper.palm_clearance_z_m
        if z_floor is not None:
            wp_floor = max(z_floor, wp_floor)
        near &= scene_pts[:, 2] > wp_floor
        raised = rel[near, :2]
        if not raised.size:
            continue
        if cell_m is None:
            total += top_down_palm_overlap(raised, yaw, gripper)
        else:
            inside = palm_inside_mask(raised, yaw, gripper)
            if inside.any():
                occ_xy = scene_pts[near][inside, :2]
                total += int(
                    len(np.unique(np.floor(occ_xy / cell_m).astype(int), axis=0))
                )
    return int(total)


def corridor_palm_overlap(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> int:
    """Count raised obstacle points inside the palm along a waypoint corridor."""
    scene_pts, expanded = _corridor_samples(
        world, waypoints, exclude_mask, z_floor, z_ceil
    )
    return _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, gripper=gripper)


def corridor_obstacle_cells(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float = 0.01,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> int:
    """Count resolution-independent occupied XY cells inside the palm along waypoints."""
    scene_pts, expanded = _corridor_samples(
        world, waypoints, exclude_mask, z_floor, z_ceil
    )
    return _overlap_for_yaw(
        scene_pts, expanded, yaw, z_floor, cell_m=cell_m, gripper=gripper
    )


def overhead_obstacle_cells(
    world: np.ndarray,
    xy: Sequence[float],
    z_low: float,
    z_high: float,
    radius_m: float,
    *,
    cell_m: float = 0.01,
    exclude_xy: Sequence[float] | None = None,
    exclude_radius_m: float = 0.10,
) -> int:
    """Count unique occupied XY cells above ``xy`` within ``(z_low, z_high)``."""
    pts = world.reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 0)
    pts = pts[valid].astype(np.float64)
    if not pts.size:
        return 0
    in_cyl = (
        (
            np.linalg.norm(pts[:, :2] - np.asarray(xy[:2], dtype=np.float64), axis=1)
            < radius_m
        )
        & (pts[:, 2] > z_low)
        & (pts[:, 2] < z_high)
    )
    if exclude_xy is not None:
        in_cyl &= (
            np.linalg.norm(
                pts[:, :2] - np.asarray(exclude_xy[:2], dtype=np.float64), axis=1
            )
            >= exclude_radius_m
        )
    if not in_cyl.any():
        return 0
    return int(len(np.unique(np.floor(pts[in_cyl, :2] / cell_m).astype(int), axis=0)))


def choose_clear_yaw(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    current_quat: Sequence[float] | None,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> tuple[float, int]:
    """Select the top-down wrist yaw with minimal obstacle overlap across the corridor."""
    heading = 0.0
    if current_quat is not None:
        current_rot = Rotation.from_quat(current_quat)
        palm_x = current_rot.as_matrix()[:, 0]
        if float(np.hypot(palm_x[0], palm_x[1])) > 1e-3:
            heading = float(np.arctan2(palm_x[1], palm_x[0]))
    scene_pts, expanded = _corridor_samples(
        world, waypoints, exclude_mask, z_floor, z_ceil
    )
    best: tuple[tuple[int, int], float, int] | None = None
    for offset in (0, 30, -30, 60, -60, 90):
        yaw = float((heading + np.deg2rad(offset) + np.pi) % (2.0 * np.pi) - np.pi)
        overlap = _overlap_for_yaw(
            scene_pts, expanded, yaw, z_floor, cell_m=cell_m, gripper=gripper
        )
        if overlap == 0:
            return yaw, 0
        score = (overlap, abs(offset))
        if best is None or score < best[0]:
            best = (score, yaw, overlap)
    assert best is not None
    return best[1], best[2]


def clear_top_grasp_yaw(
    mask: np.ndarray,
    world: np.ndarray,
    source: np.ndarray,
    pick: Sequence[float],
    current_quat: Sequence[float],
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> float | None:
    """Pick a collision-clear top-grasp wrist yaw near ``pick`` when obstacles sit beside the palm."""
    heading = Rotation.from_quat(current_quat).as_matrix()[:2, 0]
    current_yaw = float(np.arctan2(heading[1], heading[0]))
    waypoints = [
        [float(pick[0]), float(pick[1]), float(pick[2])],
        [float(pick[0]), float(pick[1]), float(pick[2]) + 0.06],
        [float(pick[0]), float(pick[1]), float(pick[2]) + 0.12],
    ]
    z_floor = float(pick[2]) + 0.025
    z_ceil = float(pick[2]) + 0.28
    max_jaw = gripper.gripper_max_open_m * 0.90
    best: tuple[tuple[int, int], float | None] | None = None
    for offset in (0, -15, 15, -30, 30, -45, 45, -60, 60, -75, 75, 90):
        yaw = current_yaw + np.deg2rad(offset)
        if offset != 0:
            jaw_axis = np.array([-np.sin(yaw), np.cos(yaw)])
            jaw_span = np.ptp(np.percentile(source[:, :2] @ jaw_axis, [3, 97]))
            if jaw_span > max_jaw:
                continue
        overlap = corridor_palm_overlap(
            world,
            waypoints,
            yaw,
            exclude_mask=mask,
            z_floor=z_floor,
            z_ceil=z_ceil,
            gripper=gripper,
        )
        if overlap < 8:
            return None if offset == 0 else float(yaw)
        score = (overlap, abs(offset))
        if best is None or score < best[0]:
            best = (score, None if offset == 0 else float(yaw))
    return best[1] if best is not None else None


def fit_vertical_plane(
    world: np.ndarray,
    anchors: Sequence[Sequence[int]],
    cam_pos: Sequence[float],
    *,
    max_z_diff: float = 0.11,
    max_xy_dist: float = 0.30,
    ref_xyz: Sequence[float] | None = None,
    require_protrusion: bool = False,
    max_plane_dist: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a camera-facing vertical surface plane around ``anchors`` via SVD consensus."""
    h, w = world.shape[:2]
    cam_xy = np.asarray(cam_pos[:2], dtype=np.float64)
    ref = np.asarray(ref_xyz, dtype=np.float64) if ref_xyz is not None else None
    half = max(4, h // 128)
    step_r = max(8, h // 48)
    step_c = max(8, w // 56)

    def _plane_at(pt: Sequence[int]) -> tuple[np.ndarray, np.ndarray] | None:
        r0, c0 = int(pt[0]), int(pt[1])
        raw = world_patch(world, [r0, c0], half)
        pts = finite_points(raw)
        if len(pts) < 16:
            return None
        med = np.median(pts, axis=0)
        pts = pts[np.linalg.norm(pts - med, axis=1) < 0.08]
        if len(pts) < 16:
            return None
        _, scale, basis = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
        cand = basis[-1].astype(float)
        if abs(cand[2]) > 0.20 or scale[1] < 0.020 or scale[1] < 3.0 * scale[2]:
            return None
        cand[2] = 0.0
        cand /= np.linalg.norm(cand)
        if float((cam_xy - med[:2]) @ cand[:2]) < 0:
            cand = -cand
        return med, cand

    cands: list[tuple[np.ndarray, np.ndarray]] = []
    for base in anchors:
        br, bc = int(base[0]), int(base[1])
        for dr in (0, -step_r, step_r, -2 * step_r, 2 * step_r):
            for dc in (
                0,
                -step_c,
                step_c,
                -2 * step_c,
                2 * step_c,
                -3 * step_c,
                3 * step_c,
            ):
                rr, cc = br + dr, bc + dc
                if not (0 <= rr < h and 0 <= cc < w):
                    continue
                fit = _plane_at((rr, cc))
                if fit is None:
                    continue
                med, ax = fit
                if ref is not None:
                    if (
                        abs(float(med[2] - ref[2])) > max_z_diff
                        or float(np.linalg.norm(med[:2] - ref[:2])) > max_xy_dist
                    ):
                        continue
                    if (
                        require_protrusion
                        and float((ref[:2] - med[:2]) @ ax[:2]) < 0.012
                    ):
                        continue
                    if (
                        max_plane_dist is not None
                        and abs(float((ref[:2] - med[:2]) @ ax[:2])) > max_plane_dist
                    ):
                        continue
                cands.append((med, ax))
    if not cands:
        return None
    axes = np.stack([c[1] for c in cands])
    agree = (axes @ axes.T) > 0.96
    best_idx = int(agree.sum(axis=1).argmax())
    keep = agree[best_idx]
    normal = np.median(axes[keep], axis=0)
    normal[2] = 0.0
    norm = float(np.linalg.norm(normal))
    if norm < 1e-4:
        return None
    normal /= norm
    surf = np.median([c[0] for c, k in zip(cands, keep) if k], axis=0)
    if float((cam_xy - surf[:2]) @ normal[:2]) < 0:
        normal = -normal
    if (
        ref is not None
        and max_plane_dist is not None
        and abs(float((ref[:2] - surf[:2]) @ normal[:2])) > max_plane_dist
    ):
        return None
    return surf, normal


def fit_vertical_front(
    face: np.ndarray,
    center: np.ndarray,
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> PullGeometry:
    """Fit a vertical sliding face patch relative to a protruding handle center."""
    if len(face) < 12:
        raise ValueError("Insufficient depth on the front")
    surface = np.median(face, axis=0)
    face = face[np.linalg.norm(face - surface, axis=1) < 0.06]
    if len(face) < 12 or np.linalg.norm(center - surface) > 0.20:
        raise ValueError("Select a flat front patch beside the handle")
    _, scale, basis = np.linalg.svd(face - face.mean(axis=0), full_matrices=False)
    axis = basis[-1].astype(float)
    if abs(axis[2]) > 0.20 or scale[1] < 3 * scale[2] or scale[1] < 0.012:
        raise ValueError("Selected patch does not define a vertical front plane")
    axis[2] = 0.0
    axis /= np.linalg.norm(axis)
    protrusion = float((center - surface) @ axis)
    if not 0.009 <= abs(protrusion) <= gripper.finger_length_m + 0.005:
        raise ValueError("Handle depth is inconsistent with the selected front")
    return PullGeometry(surface, center, axis * np.sign(protrusion), abs(protrusion))


def measure_pull_geometry(
    world: np.ndarray,
    handle_point: Sequence[int],
    face_point: Sequence[int] | None = None,
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> PullGeometry:
    """Fit a vertical face around ``handle_point`` and locate its protruding handle."""
    handle_patch = world_patch(world, handle_point, max(1, world.shape[0] // 256))
    anchor = world[int(handle_point[0]), int(handle_point[1])].astype(np.float64)
    handle = finite_points(
        handle_patch[np.linalg.norm(handle_patch - anchor, axis=1) < 0.012]
    )
    if len(handle) < 3:
        raise ValueError("Insufficient depth on the handle")
    center = np.median(handle, axis=0)
    radius = max(2, world.shape[0] // 100)
    if face_point is not None:
        return fit_vertical_front(
            finite_points(world_patch(world, face_point, radius)),
            center,
            gripper=gripper,
        )

    row, col = int(handle_point[0]), int(handle_point[1])
    height, width = world.shape[:2]
    candidates = []
    for r in range(max(0, row - 7 * radius), min(height, row + 7 * radius + 1), radius):
        for c in range(
            max(0, col - 7 * radius), min(width, col + 7 * radius + 1), radius
        ):
            if abs(float(world[r, c, 2]) - center[2]) > 0.023:
                continue
            try:
                candidate = fit_vertical_front(
                    finite_points(world_patch(world, [r, c], radius)),
                    center,
                    gripper=gripper,
                )
            except ValueError:
                continue
            distance = np.linalg.norm(candidate.surface - center)
            if distance <= 0.11 and abs(candidate.surface[2] - center[2]) <= 0.023:
                candidates.append(candidate)

    if candidates:
        axes = np.stack([candidate.axis for candidate in candidates])
        offsets = np.array([candidate.protrusion for candidate in candidates])
        agreement = (axes @ axes.T > 0.985) & (
            np.abs(offsets[:, None] - offsets) < 0.008
        )
        votes = agreement.sum(axis=1)
        best = votes.argmax()
        if votes[best] >= 3 and 2 * votes[best] > len(candidates):
            consistent = agreement[best]
            axis = np.median(axes[consistent], axis=0)
            axis /= np.linalg.norm(axis)
            protrusion = float(np.median(offsets[consistent]))
            surface = min(
                (
                    candidate.surface
                    for candidate, keep in zip(candidates, consistent, strict=True)
                    if keep
                ),
                key=lambda point: abs(np.linalg.norm(point - center) - 0.04),
            )
            surface = surface + (float((center - surface) @ axis) - protrusion) * axis
            return PullGeometry(surface, center, axis, protrusion)
    raise ValueError(
        "Front plane is ambiguous. Select face_point on the same moving panel"
    )


def nearby_handle_front(
    world: np.ndarray,
    point: Sequence[int],
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> tuple[list[int], PullGeometry] | None:
    """Search a small neighborhood around ``point`` for a consistent handle+front fit."""
    row, col = int(point[0]), int(point[1])
    height, width = world.shape[:2]
    if not (0 <= row < height and 0 <= col < width):
        return None
    stride = max(1, min(height, width) // 64)
    candidates = []
    for dr in (-stride, 0, stride):
        for dc in (-stride, 0, stride):
            if dr == dc == 0:
                continue
            sample = [row + dr, col + dc]
            try:
                geometry = measure_pull_geometry(world, sample, gripper=gripper)
            except ValueError:
                continue
            candidates.append((dr * dr + dc * dc, sample, geometry))
    for _, sample, geometry in sorted(candidates, key=lambda candidate: candidate[0]):
        if any(
            float(geometry.axis @ other.axis) < -0.985
            and abs(float((other.handle - geometry.surface) @ geometry.axis)) < 0.008
            and abs(float((other.surface - geometry.handle) @ geometry.axis)) < 0.008
            for _, _, other in candidates
        ):
            continue
        votes = sum(
            float(geometry.axis @ other.axis) > 0.985
            and abs(float((other.surface - geometry.surface) @ geometry.axis)) < 0.008
            and abs(float(other.handle[2] - geometry.handle[2])) < 0.012
            for _, _, other in candidates
        )
        if votes >= 3 and 2 * votes > len(candidates):
            return sample, geometry
    return None


def front_band_shifts(
    world: np.ndarray, geometry: PullGeometry, expected_m: float
) -> dict[float, float]:
    """Measure surface depth along two vertical bands above and below the handle."""
    delta = world.reshape(-1, 3) - geometry.surface
    axis = geometry.axis
    depth = delta[:, 0] * axis[0] + delta[:, 1] * axis[1]
    tangent = delta[:, 0] * axis[1] - delta[:, 1] * axis[0]
    height = delta[:, 2]
    nearby = (abs(tangent) < 0.045) & (abs(depth - expected_m) < 0.012)
    shifts = {}
    for level in (-0.022, 0.022):
        band = nearby & (abs(height - level) < 0.010)
        if np.count_nonzero(band) < 20:
            continue
        shift = float(np.median(depth[band]))
        on_plane = band & (abs(depth - shift) < 0.004)
        if (
            np.count_nonzero(on_plane) >= 12
            and np.ptp(tangent[on_plane]) >= 0.012
            and np.ptp(height[on_plane]) >= 0.008
        ):
            shifts[level] = shift
    return shifts


def low_handle_grasp_pose(
    world: np.ndarray, geometry: PullGeometry
) -> tuple[np.ndarray, Rotation] | None:
    """Compute a side-tilted grasp pose when a horizontal bar sits above a low support."""
    points = finite_points(world[::2, ::2].reshape(-1, 3))
    delta = points - geometry.handle
    lateral = np.cross(geometry.axis, [0, 0, 1])
    tangent = delta @ lateral
    outward = delta @ geometry.axis
    below = delta[:, 2]
    support = below[
        (outward > 0.04)
        & (outward < 0.20)
        & (np.abs(tangent) < 0.09)
        & (below < -0.025)
        & (below > -0.20)
    ]
    if len(support) < 25 or np.percentile(support, 20) < -0.080:
        return None
    bar = tangent[
        (np.abs(outward) < 0.008) & (np.abs(below) < 0.009) & (np.abs(tangent) < 0.12)
    ]
    if len(bar) < 35:
        return None
    left, right = np.percentile(bar, [3, 97])
    if not 0.045 <= right - left <= 0.125:
        return None
    contact = geometry.handle + (left + 0.85 * (right - left)) * lateral
    contact = contact + 0.002 * geometry.axis
    up = np.array([0.0, 0.0, 1.0])
    front = Rotation.from_matrix(np.column_stack((lateral, up, -geometry.axis)))
    wrist = (
        Rotation.from_rotvec(np.deg2rad(10) * lateral)
        * front
        * Rotation.from_euler("z", -np.pi / 2)
    )
    return contact, wrist


def connected_surface_extent(
    plane_t: np.ndarray,
    direction: float,
    *,
    bin_m: float = 0.02,
    max_gap_bins: int = 2,
    min_bin_pts: int = 4,
) -> tuple[float, int]:
    """Walk outward along a coordinate axis from 0 until the planar surface ends."""
    vals = plane_t * direction
    vals = vals[vals >= -0.01]
    if not len(vals):
        return 0.0, 0
    max_b = int(np.ceil(min(0.60, float(vals.max())) / bin_m)) + 1
    counts = np.bincount(
        np.clip((vals / bin_m).astype(int), 0, max_b), minlength=max_b + 1
    )
    gap = 0
    farthest = 0
    total = 0
    for b in range(max_b + 1):
        if counts[b] >= min_bin_pts:
            farthest = b
            total += int(counts[b])
            gap = 0
        else:
            gap += 1
            if gap > max_gap_bins:
                break
    return float((farthest + 0.5) * bin_m), total


def snap_off_tabletop(
    world: np.ndarray, pt: Sequence[int], table_z: float
) -> list[int] | None:
    """Shift a pixel near a tabletop boundary onto the nearest elevated vertical structure."""
    h, w = world.shape[:2]
    r = max(3, h // 80)
    pt_i = [int(pt[0]), int(pt[1])]
    valid = finite_points(world_patch(world, pt_i, r))
    if len(valid) and float(np.median(valid[:, 2])) > table_z + 0.035:
        return pt_i
    rad = max(8, int(0.04 * min(h, w)))
    r0, r1 = max(0, pt_i[0] - rad), min(h, pt_i[0] + rad + 1)
    c0, c1 = max(0, pt_i[1] - rad), min(w, pt_i[1] + rad + 1)
    sub = world[r0:r1, c0:c1]
    elevated = (
        np.isfinite(sub).all(axis=2)
        & (np.abs(sub).sum(axis=2) > 0)
        & (sub[..., 2] >= table_z + 0.045)
    )
    if not elevated.any():
        return None
    rr, cc = np.where(elevated)
    dr = r0 + rr - pt_i[0]
    dc = c0 + cc - pt_i[1]
    idx = int(np.argmin(dr * dr + dc * dc))
    return [int(r0 + rr[idx]), int(c0 + cc[idx])]


def body_side_normal(
    world: np.ndarray, handle_xyz: np.ndarray, cam_normal: np.ndarray
) -> np.ndarray:
    """Determine which side of an open door holds the cabinet body for closing."""
    stride = max(1, min(world.shape[:2]) // 160)
    sub = finite_points(world[::stride, ::stride, :3].reshape(-1, 3))
    band = sub[np.abs(sub[:, 2] - handle_xyz[2]) < 0.12]
    rel = band[:, :2] - handle_xyz[:2]
    dist = np.linalg.norm(rel, axis=1)
    near = rel[(dist > 0.08) & (dist < 0.45)]
    if not len(near):
        return cam_normal
    along = near @ cam_normal[:2]
    pos_score = int(np.count_nonzero(along > 0.06))
    neg_score = int(np.count_nonzero(along < -0.06))
    return -cam_normal if neg_score > pos_score else cam_normal


def fit_hinged_door_plane(
    world: np.ndarray,
    handle_point: Sequence[int],
    door_point: Sequence[int] | None,
    cam_pos: Sequence[float],
    *,
    require_protrusion: bool = False,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Fit a camera-facing door plane and elevated handle point from RGB-D."""
    h, w = world.shape[:2]
    r = max(3, h // 80)
    hp = [int(handle_point[0]), int(handle_point[1])]
    dp = [int(door_point[0]), int(door_point[1])] if door_point is not None else None
    for pt in [hp] + ([dp] if dp is not None else []):
        if not (0 <= pt[0] < h and 0 <= pt[1] < w):
            return None
    stride = max(1, min(h, w) // 128)
    sub_z = world[::stride, ::stride, 2]
    fin_z = sub_z[np.isfinite(sub_z)]
    if not len(fin_z):
        return None
    z_bins = np.floor(fin_z / 0.01).astype(int)
    bin_vals, bin_counts = np.unique(z_bins, return_counts=True)
    max_idx = int(np.argmax(bin_counts))
    mode_z = float(np.median(fin_z[z_bins == int(bin_vals[max_idx])]))
    table_z: float | None = (
        mode_z
        if (
            bin_counts[max_idx] / len(fin_z) >= 0.20
            and mode_z <= float(np.percentile(fin_z, 50)) + 0.01
        )
        else None
    )
    if table_z is not None:
        snapped_handle = snap_off_tabletop(world, hp, table_z)
        if snapped_handle is None:
            return None
        hp = snapped_handle
        if dp is not None:
            dp = snap_off_tabletop(world, dp, table_z)
    anchors = [hp] + ([dp] if dp is not None else [])

    h_valid = finite_points(world_patch(world, hp, r))
    if not len(h_valid):
        return None
    h_elev = (
        h_valid[h_valid[:, 2] >= table_z + 0.035] if table_z is not None else h_valid
    )
    handle_xyz = np.median(h_elev if len(h_elev) else h_valid, axis=0)

    door_xyz: np.ndarray | None = None
    if dp is not None:
        d_valid = finite_points(world_patch(world, dp, r))
        if len(d_valid):
            d_elev = (
                d_valid[d_valid[:, 2] >= table_z + 0.035]
                if table_z is not None
                else d_valid
            )
            door_xyz = np.median(d_elev if len(d_elev) else d_valid, axis=0)

    bases = list(anchors) if require_protrusion else list(reversed(anchors))
    fit = fit_vertical_plane(
        world,
        bases,
        cam_pos,
        ref_xyz=handle_xyz,
        require_protrusion=require_protrusion,
    )
    normal: np.ndarray | None = fit[1] if fit is not None else None
    if normal is None and require_protrusion:
        fallback_fit = fit_vertical_plane(
            world, bases, cam_pos, ref_xyz=handle_xyz, require_protrusion=False
        )
        if fallback_fit is not None:
            plane_med, cand_normal = fallback_fit
            s_step = max(1, min(h, w) // 512)
            valid = finite_points(world[::s_step, ::s_step, :3].reshape(-1, 3))
            if table_z is not None:
                valid = valid[valid[:, 2] >= table_z + 0.035]
            near = valid[
                (np.linalg.norm(valid[:, :2] - handle_xyz[:2], axis=1) < 0.14)
                & (np.abs(valid[:, 2] - handle_xyz[2]) < 0.12)
            ]
            prot = near[(near - plane_med) @ cand_normal >= 0.012]
            if len(prot) >= 12:
                handle_xyz = np.median(prot, axis=0)
                normal = cand_normal
    if normal is None:
        try:
            normal = measure_pull_geometry(world, hp, dp, gripper=gripper).axis
        except ValueError:
            if dp is None:
                nearby = nearby_handle_front(world, hp, gripper=gripper)
                if nearby is not None:
                    normal = nearby[1].axis
    if normal is None:
        return None
    axis = np.asarray(normal, dtype=float).copy()
    axis[2] = 0.0
    norm = float(np.linalg.norm(axis))
    if norm < 1e-4:
        return None
    axis /= norm
    if table_z is not None and float(handle_xyz[2]) < table_z + 0.035:
        return None
    if float((np.asarray(cam_pos[:2], dtype=float) - handle_xyz[:2]) @ axis[:2]) < 0:
        axis = -axis
    return handle_xyz, axis, door_xyz


def measure_hinged_door_geometry(
    world: np.ndarray,
    handle_xyz: np.ndarray,
    cam_normal: np.ndarray,
    door_xyz: np.ndarray | None,
    action: str,
    hinge_side: str | None,
) -> dict[str, Any]:
    """Infer door plane offset, hinge direction, radius, height, and sweep sign."""
    up = np.array([0.0, 0.0, 1.0])
    tangent = np.array([-cam_normal[1], cam_normal[0], 0.0], dtype=float)
    tangent /= np.linalg.norm(tangent)

    stride = max(1, min(world.shape[:2]) // 512)
    sub = finite_points(world[::stride, ::stride, :3].reshape(-1, 3))

    local = sub[np.linalg.norm(sub[:, :2] - handle_xyz[:2], axis=1) < 0.35]
    table_z = (
        float(np.percentile(local[:, 2], 5))
        if len(local) >= 20
        else float(handle_xyz[2] - 0.15)
    )
    above_table = sub[:, 2] > table_z + 0.025

    rel = sub - handle_xyz
    dz = rel[:, 2]
    dt = rel @ tangent
    dn = rel @ cam_normal
    slab = (
        above_table
        & (np.abs(dz) < 0.08)
        & (np.abs(dt) < 0.60)
        & (dn > -0.10)
        & (dn < 0.05)
    )

    plane_dn = -0.025 if action == "open" else 0.0
    pos_ext, pos_n = 0.0, 0
    neg_ext, neg_n = 0.0, 0
    door_top_z = float(handle_xyz[2] + 0.06)
    door_mid_z = float(handle_xyz[2])
    if slab.any():
        bins = np.linspace(-0.08, 0.04, 25)
        hist, edges = np.histogram(dn[slab], bins=bins)
        peak_i = int(np.argmax(hist))
        if int(hist[peak_i]) > 0:
            plane_dn = float(0.5 * (edges[peak_i] + edges[peak_i + 1]))
        plane_t = dt[slab & (np.abs(dn - plane_dn) < 0.020)]
        min_pts = max(2, world.shape[0] // 256)
        pos_ext, pos_n = connected_surface_extent(plane_t, 1.0, min_bin_pts=min_pts)
        neg_ext, neg_n = connected_surface_extent(plane_t, -1.0, min_bin_pts=min_pts)
        door_z_pts = sub[
            above_table
            & (np.abs(dn - plane_dn) < 0.020)
            & (np.abs(dt) < 0.45)
            & (np.abs(dz) < 0.25)
        ]
        if len(door_z_pts) >= 12:
            dz_plane = door_z_pts[:, 2] - float(handle_xyz[2])
            up_ext, _ = connected_surface_extent(
                dz_plane, 1.0, bin_m=0.02, max_gap_bins=1, min_bin_pts=min_pts
            )
            dn_ext, _ = connected_surface_extent(
                dz_plane, -1.0, bin_m=0.02, max_gap_bins=1, min_bin_pts=min_pts
            )
            z_band = door_z_pts[
                (dz_plane >= -dn_ext - 0.01) & (dz_plane <= up_ext + 0.01), 2
            ]
            if len(z_band) >= 12:
                z_lo, z_hi = np.percentile(z_band, [2, 98])
                door_top_z = float(z_hi)
                door_mid_z = float(0.5 * (z_lo + z_hi))

    left_hinge = np.cross(cam_normal, up)
    preferred_dir = -left_hinge if hinge_side == "right" else left_hinge
    pos_side = float(tangent[:2] @ preferred_dir[:2]) >= 0
    close_dir = (
        body_side_normal(world, handle_xyz, cam_normal)
        if action == "close"
        else cam_normal
    )

    if action == "close":
        dn_c = rel @ close_dir
        pos_junc = int(
            np.count_nonzero(
                (sub[:, 2] > table_z + 0.035)
                & (np.abs(dt - pos_ext) < 0.08)
                & (dn_c > 0.02)
                & (dn_c < 0.16)
                & (np.abs(dz) < 0.12)
            )
        )
        neg_junc = int(
            np.count_nonzero(
                (sub[:, 2] > table_z + 0.035)
                & (np.abs(dt + neg_ext) < 0.08)
                & (dn_c > 0.02)
                & (dn_c < 0.16)
                & (np.abs(dz) < 0.12)
            )
        )
        body_mask = (
            (sub[:, 2] > table_z + 0.035)
            & (dn_c > 0.06)
            & (dn_c < 0.35)
            & (np.abs(dt) < 0.50)
        )
        pos_body = int(np.count_nonzero(dt[body_mask] > 0.03))
        neg_body = int(np.count_nonzero(dt[body_mask] < -0.03))
        high_ext, low_ext = max(pos_ext, neg_ext), min(pos_ext, neg_ext)
        if max(pos_junc, neg_junc) >= 15 and max(pos_junc, neg_junc) >= 2 * max(
            min(pos_junc, neg_junc), 1
        ):
            choose_pos = pos_junc >= neg_junc
        elif max(pos_body, neg_body) >= 15 and max(pos_body, neg_body) >= 2 * max(
            min(pos_body, neg_body), 1
        ):
            choose_pos = pos_body >= neg_body
        elif high_ext >= 0.10 and high_ext >= 1.8 * max(low_ext, 1e-4):
            choose_pos = pos_ext >= neg_ext
        elif (
            door_xyz is not None
            and abs(float((door_xyz - handle_xyz) @ tangent)) > 0.03
        ):
            choose_pos = float((door_xyz - handle_xyz) @ tangent) > 0
        else:
            choose_pos = pos_side if hinge_side is not None else (pos_n >= neg_n)
    else:
        if (
            hinge_side is None
            and door_xyz is not None
            and abs(float(door_xyz[2] - handle_xyz[2])) <= 0.06
            and abs(float((door_xyz[:2] - handle_xyz[:2]) @ cam_normal[:2])) <= 0.06
            and abs(float((door_xyz - handle_xyz) @ tangent)) > 0.03
        ):
            choose_pos = float((door_xyz - handle_xyz) @ tangent) > 0
        elif (
            hinge_side is not None
            and min(pos_ext, neg_ext) > 0.0
            and (max(pos_ext, neg_ext) / max(min(pos_ext, neg_ext), 1e-4) < 1.35)
        ):
            choose_pos = pos_side
        elif max(pos_ext, neg_ext) >= 0.10:
            choose_pos = (
                pos_ext > neg_ext
                if abs(pos_ext - neg_ext) >= 0.03
                else (pos_n >= neg_n)
            )
        else:
            choose_pos = pos_side

    hinge_dir = tangent if choose_pos else -tangent
    measured_ext = pos_ext if choose_pos else neg_ext
    free_ext = neg_ext if choose_pos else pos_ext
    radius_m = float(np.clip(measured_ext, 0.10, 0.60))

    if action == "close" and slab.any():
        dn_c = rel @ close_dir
        t_hinge = rel @ hinge_dir
        body_junc = t_hinge[
            (sub[:, 2] >= door_mid_z - 0.02)
            & (np.abs(dz) < 0.12)
            & (dn_c > 0.04)
            & (dn_c < 0.22)
            & (t_hinge >= max(0.10, 0.5 * measured_ext))
            & (t_hinge <= measured_ext + 0.03)
        ]
        if len(body_junc) >= 12:
            junc_p50 = float(np.percentile(body_junc, 50))
            if junc_p50 >= 0.10:
                radius_m = float(np.clip(min(radius_m, junc_p50), 0.10, 0.60))

    sweep_dir = close_dir if action == "close" else cam_normal
    swing_sign = 1.0 if float(np.cross(sweep_dir[:2], hinge_dir[:2])) >= 0 else -1.0
    pivot_depth = min(plane_dn - 0.02, -0.02)
    return {
        "sub": sub,
        "tangent": tangent,
        "plane_dn": plane_dn,
        "hinge_dir": hinge_dir,
        "radius_m": radius_m,
        "close_dir": close_dir,
        "swing_sign": swing_sign,
        "pivot_depth": pivot_depth,
        "door_top_z": door_top_z,
        "door_mid_z": door_mid_z,
        "free_ext": free_ext,
    }


def measure_hinged_handle_grasp(
    geom: dict[str, Any],
    handle_xyz: np.ndarray,
    cam_normal: np.ndarray,
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> tuple[float, float, float]:
    """Measure protruding handle cluster to derive grasp Z, protrusion, and yaw."""
    sub = geom["sub"]
    tangent = geom["tangent"]
    plane_dn = geom["plane_dn"]
    rel = sub - handle_xyz
    dt = rel @ tangent
    dn = rel @ cam_normal
    dz = rel[:, 2]
    h_mask = (
        (np.abs(dz) < 0.16)
        & (np.abs(dt) < 0.035)
        & (dn > plane_dn + 0.010)
        & (dn < 0.08)
    )
    pts = sub[h_mask]
    if len(pts) < 6:
        return (
            float(handle_xyz[2]),
            0.0,
            float(np.arctan2(cam_normal[1], cam_normal[0])),
        )
    z_lo, z_hi = np.percentile(pts[:, 2], [2, 98])
    span_z = float(z_hi - z_lo)
    span_t = float(np.percentile(dt[h_mask], 98) - np.percentile(dt[h_mask], 2))
    protrusion = float(max(0.0, np.median(dn[h_mask] - plane_dn)))
    if span_z > 1.3 * max(span_t, 0.01):
        grasp_z = float(max(0.5 * (z_lo + z_hi), z_hi - gripper.finger_engage_m))
        yaw_grasp = float(np.arctan2(cam_normal[1], cam_normal[0]))
    else:
        grasp_z = float(0.5 * (z_lo + z_hi))
        yaw_grasp = float(np.arctan2(tangent[1], tangent[0]))
    return grasp_z, protrusion, yaw_grasp


def measure_knob_pedestal(
    world: np.ndarray,
    knob_point: Sequence[int],
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    min_deck_clearance_m: float = 0.008,
) -> tuple[np.ndarray, float, float | None, float] | str:
    """Measure knob top position, deck height, adaptive grasp Z, and optional ridge yaw."""
    row, col = int(knob_point[0]), int(knob_point[1])
    h, w = world.shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        return "knob_point is outside the observation"
    r = max(4, h // 64)
    valid = finite_points(world_patch(world, [row, col], r))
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

    ring_r = max(r * 3, h // 16)
    ring_valid = finite_points(world_patch(world, [row, col], ring_r))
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
        knob_height = max(knob_top_z - deck_z, 2.0 * gripper.finger_engage_m)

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
    engage = min(0.5 * knob_height, gripper.finger_engage_m)
    grasp_z = max(deck_z + min_deck_clearance_m, knob_top_z - engage)
    return knob_xyz, grasp_z, bar_yaw, knob_height


def measure_rim_or_support(
    points: np.ndarray,
    measure: str,
    support_z: float | None,
    approach_xyz: Sequence[float] | None,
    *,
    world_map: np.ndarray | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    rim_obstacle_tilt_deg: float = _RIM_OBSTACLE_TILT_DEG,
) -> dict[str, Any]:
    """Measure either a flat support surface or an unobstructed rim grasp."""
    bounds = np.percentile(points[:, :2], [3, 97], axis=0)
    center = bounds.mean(axis=0)
    span = bounds[1] - bounds[0]
    if np.any(span < 0.035) or np.any(span > 0.45):
        return {"error": "Expected a visible rim or support with measurable width"}
    distance = np.linalg.norm((points[:, :2] - center) / span, axis=1)
    interior = points[distance < 0.22]
    if len(interior) < 20:
        return {"error": "Interior depth is occluded or too sparse"}
    if measure == "support_surface":
        z = float(np.median(interior[:, 2]))
        if np.ptp(np.percentile(interior[:, 2], [20, 80])) > 0.012:
            return {"error": "Destination does not have a flat central support"}
        return {"xyz": [*center.tolist(), z], "span_xy_m": span.tolist()}

    rim_z = float(np.percentile(points[:, 2], 97))
    interior_z = float(np.median(interior[:, 2]))
    strict_hollow = (
        support_z is not None
        and rim_z - support_z >= 0.018
        and rim_z - interior_z >= 0.012
        and approach_xyz is not None
    )
    shallow_rim = (
        not strict_hollow
        and measure == "adaptive_grasp"
        and support_z is not None
        and approach_xyz is not None
        and float(min(span)) > gripper.gripper_max_open_m * 0.90
        and rim_z - support_z >= 0.008
        and rim_z - interior_z >= 0.004
    )
    if not (strict_hollow or shallow_rim):
        return {"error": "No supported hollow rim with visible inside depth"}
    if shallow_rim:
        rim = points[(points[:, 2] >= rim_z - 0.010) & (distance > 0.35)]
        min_rim_pts = 25
    else:
        rim = points[(points[:, 2] >= rim_z - 0.008) & (distance > 0.32)]
        min_rim_pts = 30
    if len(rim) < min_rim_pts:
        return {"error": "Too few visible points on the rim"}

    rim_xy = rim[:, :2].astype(float)
    rim_med = np.median(rim_xy, axis=0)
    cov = np.cov((rim_xy - rim_xy.mean(axis=0)).T)
    _, evecs = np.linalg.eigh(cov)
    minor_dir, major_dir = evecs[:, 0], evecs[:, 1]
    minor_span = float(np.ptp(np.percentile(rim_xy @ minor_dir, [5, 95])))
    major_span = float(np.ptp(np.percentile(rim_xy @ major_dir, [5, 95])))
    if minor_span < gripper.gripper_max_open_m * 0.65 and major_span >= max(
        0.045, 2.0 * minor_span
    ):
        body_center = np.median(points[:, :2].astype(float), axis=0)
        if float((body_center - rim_med) @ major_dir) < 0:
            major_dir = -major_dir
        proj = (rim_xy - rim_med) @ major_dir
        target_proj = float(np.percentile(proj, 70))
        band = rim_xy[np.abs(proj - target_proj) <= 0.015]
        contact = np.median(band, axis=0) if len(band) >= 5 else rim_med
        jaw_angle = float(np.arctan2(minor_dir[1], minor_dir[0]))
        yaw = (jaw_angle % np.pi) - np.pi / 2
        return {
            "xyz": [*contact.tolist(), max(support_z + 0.015, rim_z - 0.015)],
            "center_xy": body_center.tolist(),
            "span_xy_m": span.tolist(),
            "support_z": support_z,
            "yaw": yaw,
        }

    radial = rim[:, :2] - center
    unit = radial / np.linalg.norm(radial, axis=1, keepdims=True)
    towards = np.asarray(approach_xyz[:2], dtype=float) - center
    towards_unit = towards / max(float(np.linalg.norm(towards)), 1e-6)
    alignment = unit @ towards_unit
    nearest = radial[alignment >= np.percentile(alignment, 97)]
    contact = center + np.median(nearest, axis=0)
    cells_xy = np.empty((0, 2), dtype=float)
    if world_map is not None:
        z_low = rim_z + 0.015
        z_high = z_low + gripper.wrist_clearance_height_m
        finite = np.isfinite(world_map).all(axis=-1)
        in_z = finite & (world_map[..., 2] >= z_low) & (world_map[..., 2] <= z_high)
        raised = world_map[in_z]
        if len(approach_xyz) >= 3 and float(approach_xyz[2]) > rim_z - 0.035:
            near_eef = (
                np.hypot(
                    raised[:, 0] - float(approach_xyz[0]),
                    raised[:, 1] - float(approach_xyz[1]),
                )
                <= 0.09
            )
            raised = raised[
                ~(near_eef & (raised[:, 2] > float(approach_xyz[2]) - 0.06))
            ]
        if len(raised):
            cells_xy = (
                np.unique(np.floor(raised[:, :2] / 0.01).astype(int), axis=0) * 0.01
                + 0.005
            )

        def rim_palm_cells(cand_raw: np.ndarray) -> int:
            if not len(cells_xy):
                return 0
            cand_vec = cand_raw - center
            cand_norm = float(np.linalg.norm(cand_vec))
            if cand_norm < 1e-6:
                return 0
            cand_angle = float(np.arctan2(cand_vec[1], cand_vec[0]))
            cand_yaw = (cand_angle % np.pi) - np.pi / 2
            cand_contact = center + cand_vec * 0.82
            return top_down_palm_overlap(cells_xy - cand_contact, cand_yaw, gripper)

        if rim_palm_cells(contact) >= 2:
            angles = np.arctan2(unit[:, 1], unit[:, 0])
            sector_idx = np.floor(
                ((angles + np.pi) % (2 * np.pi)) / (np.pi / 12)
            ).astype(int)
            best_choice: tuple[tuple[int, float], np.ndarray] | None = None
            for sec in range(24):
                mask_sec = sector_idx == sec
                if int(np.count_nonzero(mask_sec)) < 3:
                    continue
                cand_raw = center + np.median(radial[mask_sec], axis=0)
                cand_vec = cand_raw - center
                cand_norm = float(np.linalg.norm(cand_vec))
                if cand_norm < 1e-6:
                    continue
                cand_unit = cand_vec / cand_norm
                score = (
                    rim_palm_cells(cand_raw),
                    -float(cand_unit @ towards_unit),
                )
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, cand_raw)
            if best_choice is not None:
                contact = best_choice[1]

    radial_angle = float(np.arctan2(*(contact - center)[::-1]))
    yaw = (radial_angle % np.pi) - np.pi / 2
    contact = center + (contact - center) * 0.82
    tilt_away_xy = None
    grasp_z = (
        max(support_z + 0.008, rim_z - 0.010)
        if shallow_rim
        else max(support_z + 0.018, rim_z - 0.015)
    )
    if world_map is not None and len(cells_xy):
        inside = palm_inside_mask(cells_xy - contact, yaw, gripper)
        if inside.any():
            away = contact - np.median(cells_xy[inside], axis=0)
            away_norm = float(np.linalg.norm(away))
            if away_norm > 1e-4:
                away_unit = away / away_norm
                jaw_axis = np.array([-np.sin(yaw), np.cos(yaw)])
                tilt_away_xy = away_unit.round(4).tolist()
                jaw_z_lift = (
                    0.5
                    * gripper.gripper_max_open_m
                    * float(np.sin(np.deg2rad(rim_obstacle_tilt_deg)))
                    * abs(float(jaw_axis @ away_unit))
                )
                grasp_z = max(
                    support_z + 0.006 + jaw_z_lift,
                    rim_z - 0.015 - jaw_z_lift,
                )
    return {
        "xyz": [*contact.tolist(), grasp_z],
        "center_xy": center.tolist(),
        "span_xy_m": span.tolist(),
        "support_z": support_z,
        "yaw": yaw,
        **({"tilt_away_xy": tilt_away_xy} if tilt_away_xy is not None else {}),
    }


def measure_transfer_pose(
    points: np.ndarray,
    measure: Literal[
        "top_grasp", "container_opening", "adaptive_grasp", "support_surface"
    ],
    *,
    support_z: float | None = None,
    approach_xyz: Sequence[float] | None = None,
    world_map: np.ndarray | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    rim_obstacle_tilt_deg: float = _RIM_OBSTACLE_TILT_DEG,
) -> dict[str, Any]:
    """Compute a grasp pose, container opening, or support placement pose from mask points."""
    if measure in ("adaptive_grasp", "support_surface"):
        measured = measure_rim_or_support(
            points,
            measure,
            support_z,
            approach_xyz,
            world_map=world_map,
            gripper=gripper,
            rim_obstacle_tilt_deg=rim_obstacle_tilt_deg,
        )
        if measure == "support_surface" or "xyz" in measured:
            return measured
        measure = "top_grasp"
    if measure == "top_grasp":
        top_z = float(np.percentile(points[:, 2], 95))
        surface = points[points[:, 2] >= top_z - 0.015]
        z = top_z - 0.025
        if support_z is not None and support_z < top_z:
            z = max(z, (support_z + top_z) / 2)
    else:
        rim_band_z, rim_z = np.percentile(points[:, 2], [70, 95])
        surface = points[points[:, 2] >= rim_band_z]
        z = rim_z + 0.035
    if len(surface) < 20:
        return {"error": "Too few valid surface pixels"}
    xy_bounds = np.percentile(surface[:, :2], [5, 95], axis=0)
    spans = xy_bounds[1] - xy_bounds[0]
    top_yaw: dict[str, float] = {}
    if measure == "top_grasp":
        surf_xy = surface[:, :2].astype(float)
        cov = np.cov((surf_xy - surf_xy.mean(axis=0)).T)
        _, evecs = np.linalg.eigh(cov)
        minor_dir, major_dir = evecs[:, 0], evecs[:, 1]
        minor_span = float(np.ptp(np.percentile(surf_xy @ minor_dir, [5, 95])))
        major_span = float(np.ptp(np.percentile(surf_xy @ major_dir, [5, 95])))
        max_minor = max(0.10, gripper.gripper_max_open_m * 1.25)
        if (
            minor_span < 0.008
            or minor_span > max_minor
            or major_span < 0.008
            or major_span > 0.35
        ):
            return {
                "error": "Surface dimensions are outside the expected range",
                "span_xy_m": spans.round(4).tolist(),
            }
        if (
            (support_z is None or top_z - support_z > 0.035)
            and minor_span < gripper.gripper_max_open_m * 0.80
            and major_span >= max(0.035, 1.4 * minor_span)
        ):
            jaw_angle = float(np.arctan2(minor_dir[1], minor_dir[0]))
            top_yaw["yaw"] = round(float((jaw_angle % np.pi) - np.pi / 2), 4)
    elif np.any(spans < 0.04) or np.any(spans > 0.50):
        return {
            "error": "Surface dimensions are outside the expected range",
            "span_xy_m": spans.round(4).tolist(),
        }
    xy = xy_bounds.mean(axis=0)
    return {
        "xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z), 4)],
        "span_xy_m": spans.round(4).tolist(),
        **({"support_z": support_z} if measure == "top_grasp" else {}),
        **top_yaw,
    }


def measure_mask_world(
    mask: np.ndarray,
    world_map: np.ndarray,
    min_valid: int = 10,
    *,
    measure: Literal[
        "top_grasp", "container_opening", "adaptive_grasp", "support_surface"
    ]
    | None = None,
    approach_xyz: Sequence[float] | None = None,
    approach_quat: Sequence[float] | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    rim_obstacle_tilt_deg: float = _RIM_OBSTACLE_TILT_DEG,
) -> dict[str, Any]:
    """Project a 2D segmentation mask to world coordinates and optional grasp measurement."""
    if world_map.ndim != 3 or world_map.shape[2] < 3:
        return {
            "world_xyz": None,
            "world_error": f"invalid world map shape: {tuple(world_map.shape)}",
            "n_pixels": int(mask.sum()),
            "n_valid": 0,
            "mask_resized_to_world_shape": False,
        }
    if mask.shape != world_map.shape[:2]:
        return {
            "world_xyz": None,
            "world_error": (
                f"mask/world shape mismatch: mask={tuple(mask.shape)}, "
                f"world={tuple(world_map.shape[:2])}"
            ),
            "n_pixels": int(mask.sum()),
            "n_valid": 0,
            "mask_resized_to_world_shape": False,
        }
    ys, xs = np.where(mask)
    if ys.size == 0:
        return {"world_xyz": None, "world_error": "empty mask"}

    pts = finite_points(world_map[ys, xs])
    result: dict[str, Any] = {
        "centroid_pixel": [
            int(round(float(np.median(xs)))),
            int(round(float(np.median(ys)))),
        ],
        "n_pixels": int(mask.sum()),
        "n_valid": int(pts.shape[0]),
        "mask_resized_to_world_shape": False,
    }
    if pts.shape[0] < min_valid:
        result.update(
            {
                "world_xyz": None,
                "world_error": f"too few valid depth pixels ({int(pts.shape[0])})",
            }
        )
        return result

    result["world_xyz"] = [
        round(float(np.median(pts[:, 0])), 4),
        round(float(np.median(pts[:, 1])), 4),
        round(float(np.median(pts[:, 2])), 4),
    ]
    if measure is not None:
        support_z = (
            estimate_support_height(
                mask, world_map, ys, xs, float(np.percentile(pts[:, 2], 95))
            )
            if measure in ("top_grasp", "adaptive_grasp")
            else None
        )
        measurement = measure_transfer_pose(
            pts[:, :3],
            measure,
            support_z=support_z,
            approach_xyz=approach_xyz,
            world_map=world_map,
            gripper=gripper,
            rim_obstacle_tilt_deg=rim_obstacle_tilt_deg,
        )
        if (
            measure == "adaptive_grasp"
            and approach_quat is not None
            and support_z is not None
            and "xyz" in measurement
            and "yaw" not in measurement
            and np.percentile(pts[:, 2], 95) - support_z <= 0.035
        ):
            yaw = clear_top_grasp_yaw(
                mask, world_map, pts, measurement["xyz"], approach_quat, gripper=gripper
            )
            if yaw is not None:
                measurement["yaw"] = yaw
        result["measurement"] = measurement
    return result
