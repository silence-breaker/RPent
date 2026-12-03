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
from dataclasses import dataclass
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


@dataclass(frozen=True)
class RobotSpec:
    """Physical morphology and controller tolerances for the Panda manipulator."""

    gripper_max_open_m: float = 0.08
    finger_length_m: float = 0.045
    finger_engage_m: float = 0.012
    palm_half_width_m: float = 0.065
    palm_half_x_m: float = 0.042
    palm_half_y_m: float = 0.113
    palm_clearance_z_m: float = 0.030
    carry_hop_m: float = 0.20
    carry_lift_m: float = 0.08
    pos_tol_fine_m: float = 0.008
    pos_tol_coarse_m: float = 0.018
    ori_tol_rad: float = 0.10
    step_clip_fine_m: float = 0.012
    step_clip_fast_m: float = 0.025
    wrist_clearance_height_m: float = 0.20
    max_linear_reach_m: float = 0.30


PANDA_SPEC = RobotSpec()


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


def _palm_inside_mask(relative_xy: np.ndarray, yaw: float) -> np.ndarray:
    palm_x = np.array([np.cos(yaw), np.sin(yaw)])
    jaw_axis = np.array([-palm_x[1], palm_x[0]])
    return (np.abs(relative_xy @ palm_x) < PANDA_SPEC.palm_half_x_m) & (
        np.abs(relative_xy @ jaw_axis) < PANDA_SPEC.palm_half_y_m
    )


def _overlap_for_yaw(
    scene_pts: np.ndarray,
    expanded: list[np.ndarray],
    yaw: float,
    z_floor: float | None,
    z_ceil: float | None,
    *,
    cell_m: float | None = None,
) -> int:
    if not scene_pts.size:
        return 0
    total = 0
    box_half = PANDA_SPEC.palm_half_width_m * 2.0
    for wp in expanded:
        rel = scene_pts - wp
        near = np.abs(rel[:, :2]).max(axis=1) < box_half
        wp_floor = float(wp[2]) + PANDA_SPEC.palm_clearance_z_m
        if z_floor is not None:
            wp_floor = max(z_floor, wp_floor)
        near &= scene_pts[:, 2] > wp_floor
        raised = rel[near, :2]
        if not raised.size:
            continue
        if cell_m is None:
            total += top_down_palm_overlap(raised, yaw)
        else:
            inside = _palm_inside_mask(raised, yaw)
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
) -> int:
    """Count raised obstacle points inside the Panda palm along a waypoint corridor."""
    scene_pts, expanded = _corridor_samples(
        world, waypoints, exclude_mask, z_floor, z_ceil
    )
    return _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, z_ceil)


def corridor_obstacle_cells(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float = 0.01,
) -> int:
    """Count resolution-independent occupied XY cells inside the Panda palm along waypoints."""
    scene_pts, expanded = _corridor_samples(
        world, waypoints, exclude_mask, z_floor, z_ceil
    )
    return _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, z_ceil, cell_m=cell_m)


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


def is_top_down(quat: Sequence[float] | None, *, max_tilt_rad: float = 0.25) -> bool:
    """Return True if ``quat`` keeps tool Z pointing downward within ``max_tilt_rad``."""
    if quat is None:
        return True
    tool_z = Rotation.from_quat(quat).as_matrix()[:, 2]
    return bool(float(tool_z[2]) < -float(np.cos(max_tilt_rad)))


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
        raw = (
            world[max(0, r0 - half) : r0 + half + 1, max(0, c0 - half) : c0 + half + 1]
            .reshape(-1, 3)
            .astype(np.float64)
        )
        pts = raw[np.isfinite(raw).all(axis=1) & (np.abs(raw).sum(axis=1) > 0)]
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


def choose_clear_yaw(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    current_quat: Sequence[float] | None,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float | None = None,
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
            scene_pts, expanded, yaw, z_floor, z_ceil, cell_m=cell_m
        )
        if overlap == 0:
            return yaw, 0
        score = (overlap, abs(offset))
        if best is None or score < best[0]:
            best = (score, yaw, overlap)
    assert best is not None
    return best[1], best[2]


def top_down_quat(
    yaw: float, current_quat: Sequence[float] | None = None
) -> list[float]:
    """Build a top-down wrist quaternion aligned with ``yaw`` closest to ``current_quat``."""
    candidates = [
        Rotation.from_euler("z", candidate) * Rotation.from_euler("x", np.pi)
        for candidate in (yaw, yaw + np.pi)
    ]
    if current_quat is None:
        return candidates[0].as_quat().tolist()
    current = Rotation.from_quat(current_quat)
    best = min(candidates, key=lambda rot: (rot * current.inv()).magnitude())
    return best.as_quat().tolist()


def carry_hops(
    primitives: LiberoPrimitives,
    cur_eef: Sequence[float],
    target_xy: Sequence[float],
    carry_z: float,
    gripper: float,
    moves: list[dict[str, Any]] | None = None,
    *,
    hop_m: float = PANDA_SPEC.carry_hop_m,
) -> bool:
    """Lift to ``carry_z`` if below and hop toward ``target_xy`` in bounded steps."""
    env = primitives.env
    cur = np.asarray(cur_eef, dtype=float)
    tgt = np.asarray(target_xy, dtype=float)

    def _record(stage: str, res: dict[str, Any]) -> bool:
        if moves is not None:
            moves.append({"stage": stage, **res})
        return bool(env.terminated or env.truncated)

    if cur[2] < carry_z - PANDA_SPEC.pos_tol_coarse_m:
        res = primitives.move_to(
            xyz=[float(cur[0]), float(cur[1]), float(carry_z)],
            gripper=gripper,
            tol=PANDA_SPEC.pos_tol_coarse_m,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=45,
        ).data
        if _record("lift", res):
            return True
    xy_delta = tgt - cur[:2]
    xy_dist = float(np.linalg.norm(xy_delta))
    if xy_dist <= hop_m:
        return False
    hops = int(np.ceil(xy_dist / hop_m))
    for idx in range(1, hops):
        frac = idx / hops
        wp = [
            float(cur[0] + frac * xy_delta[0]),
            float(cur[1] + frac * xy_delta[1]),
            float(carry_z),
        ]
        res = primitives.move_to(
            xyz=wp,
            gripper=gripper,
            tol=0.022,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=45,
        ).data
        if _record("carry", res):
            return True
    return False


def move_pose_clear(
    primitives: LiberoPrimitives,
    xyz: Sequence[float],
    yaw: float,
    *,
    gripper: float,
    tol: float = PANDA_SPEC.pos_tol_fine_m,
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
