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

"""Perception-driven closed-loop arc skill for side-hinged doors."""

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
    fit_vertical_plane,
    move_pose_clear,
    validate_active_frame,
)
from robots.libero.skills.linear_pull.tools import _nearby_handle, measure_pull_geometry
from robots.libero.skills.registry import SkillBinding, SkillContext
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

HINGED_DOOR_CAPABILITY = "Open or close a side-hinged door (such as a microwave) with RGB-D hinge inference and closed-loop arc sweep."
PIXEL_DOOR_INPUT = "Pass handle_point=[row, col] on the door handle (and optional door_point=[row, col])."
SEMANTIC_DOOR_INPUT = "Pass target description (or handle_point to override)."

_ARC_STEP_DEG = 22.0
_MAX_OPEN_SWEEP_DEG = 135.0
_MAX_CLOSE_SWEEP_DEG = 110.0
_STALL_DISP_M = 0.010


def _error_result(phase: str, error: str) -> ToolResult:
    return ToolResult(data={"phase": phase, "error": error}, capture_observation=False)


def _rotate_xy_about(xy: np.ndarray, pivot_xy: np.ndarray, rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    rel = xy - pivot_xy
    return np.array(
        [pivot_xy[0] + c * rel[0] - s * rel[1], pivot_xy[1] + s * rel[0] + c * rel[1]],
        dtype=float,
    )


def _snap_off_tabletop(
    world: np.ndarray, pt: list[int], table_z: float
) -> list[int] | None:
    h, w = world.shape[:2]
    r = max(3, h // 80)
    patch = world[
        max(0, pt[0] - r) : pt[0] + r + 1,
        max(0, pt[1] - r) : pt[1] + r + 1,
    ].reshape(-1, 3)
    valid = patch[np.isfinite(patch).all(axis=1) & (np.abs(patch).sum(axis=1) > 0)]
    if len(valid) and float(np.median(valid[:, 2])) > table_z + 0.035:
        return pt
    rad = max(8, int(0.04 * min(h, w)))
    r0, r1 = max(0, pt[0] - rad), min(h, pt[0] + rad + 1)
    c0, c1 = max(0, pt[1] - rad), min(w, pt[1] + rad + 1)
    sub = world[r0:r1, c0:c1]
    elevated = (
        np.isfinite(sub).all(axis=2)
        & (np.abs(sub).sum(axis=2) > 0)
        & (sub[..., 2] >= table_z + 0.045)
    )
    if not elevated.any():
        return None
    rr, cc = np.where(elevated)
    dr = r0 + rr - pt[0]
    dc = c0 + cc - pt[1]
    idx = int(np.argmin(dr * dr + dc * dc))
    return [int(r0 + rr[idx]), int(c0 + cc[idx])]


def _fit_door_plane(
    world: np.ndarray,
    handle_point: list[int],
    door_point: list[int] | None,
    cam_pos: np.ndarray,
    *,
    require_protrusion: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    h, w = world.shape[:2]
    r = max(3, h // 80)
    for pt in [handle_point] + ([door_point] if door_point is not None else []):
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
        snapped_handle = _snap_off_tabletop(world, handle_point, table_z)
        if snapped_handle is None:
            return None
        handle_point = snapped_handle
        if door_point is not None:
            door_point = _snap_off_tabletop(world, door_point, table_z)
    anchors = [handle_point] + ([door_point] if door_point is not None else [])

    h_patch = world[
        max(0, handle_point[0] - r) : handle_point[0] + r + 1,
        max(0, handle_point[1] - r) : handle_point[1] + r + 1,
    ].reshape(-1, 3)
    h_valid = h_patch[
        np.isfinite(h_patch).all(axis=1) & (np.abs(h_patch).sum(axis=1) > 0)
    ]
    if not len(h_valid):
        return None
    h_elev = (
        h_valid[h_valid[:, 2] >= table_z + 0.035] if table_z is not None else h_valid
    )
    handle_xyz = np.median(
        (h_elev if len(h_elev) else h_valid).astype(np.float64), axis=0
    )

    door_xyz: np.ndarray | None = None
    if door_point is not None:
        d_patch = world[
            max(0, door_point[0] - r) : door_point[0] + r + 1,
            max(0, door_point[1] - r) : door_point[1] + r + 1,
        ].reshape(-1, 3)
        d_valid = d_patch[
            np.isfinite(d_patch).all(axis=1) & (np.abs(d_patch).sum(axis=1) > 0)
        ]
        if len(d_valid):
            d_elev = (
                d_valid[d_valid[:, 2] >= table_z + 0.035]
                if table_z is not None
                else d_valid
            )
            door_xyz = np.median(
                (d_elev if len(d_elev) else d_valid).astype(np.float64), axis=0
            )

    bases = list(anchors) if require_protrusion else list(reversed(anchors))
    fit = fit_vertical_plane(
        world,
        bases,
        cam_pos,
        ref_xyz=handle_xyz,
        require_protrusion=require_protrusion,
    )
    normal: np.ndarray | None = fit[1] if fit is not None else None
    # When user clicked near the handle edge on the flat door, recover the protruding handle bar.
    if normal is None and require_protrusion:
        fallback_fit = fit_vertical_plane(
            world, bases, cam_pos, ref_xyz=handle_xyz, require_protrusion=False
        )
        if fallback_fit is not None:
            plane_med, cand_normal = fallback_fit
            stride = max(1, min(h, w) // 512)
            sub = world[::stride, ::stride, :3].reshape(-1, 3).astype(np.float64)
            valid = sub[np.isfinite(sub).all(axis=1) & (np.abs(sub).sum(axis=1) > 0)]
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
            normal = measure_pull_geometry(world, handle_point, door_point).axis
        except ValueError:
            if door_point is None:
                nearby = _nearby_handle(world, handle_point)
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
    if float((cam_pos[:2] - handle_xyz[:2]) @ axis[:2]) < 0:
        axis = -axis
    return handle_xyz, axis, door_xyz


def _body_side_normal(
    world: np.ndarray, handle_xyz: np.ndarray, cam_normal: np.ndarray
) -> np.ndarray:
    """Determine which side of an open door holds the appliance body for closing."""
    stride = max(1, min(world.shape[:2]) // 160)
    sub = world[::stride, ::stride, :3].reshape(-1, 3).astype(np.float64)
    valid = sub[np.isfinite(sub).all(axis=1) & (np.abs(sub).sum(axis=1) > 0)]
    band = valid[np.abs(valid[:, 2] - handle_xyz[2]) < 0.12]
    rel = band[:, :2] - handle_xyz[:2]
    dist = np.linalg.norm(rel, axis=1)
    near = rel[(dist > 0.08) & (dist < 0.45)]
    if not len(near):
        return cam_normal
    along = near @ cam_normal[:2]
    pos_score = int(np.count_nonzero(along > 0.06))
    neg_score = int(np.count_nonzero(along < -0.06))
    return -cam_normal if neg_score > pos_score else cam_normal


def _connected_extent(
    plane_t: np.ndarray,
    direction: float,
    *,
    bin_m: float = 0.02,
    max_gap_bins: int = 2,
    min_bin_pts: int = 4,
) -> tuple[float, int]:
    """Walk outward along the door tangent from handle t=0 until the surface ends."""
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


def _measure_door_geometry(
    world: np.ndarray,
    handle_xyz: np.ndarray,
    cam_normal: np.ndarray,
    door_xyz: np.ndarray | None,
    action: str,
    hinge_side: str | None,
) -> dict[str, Any]:
    """Infer door plane offset, hinge direction, radius, height, and sweep sign from RGB-D."""
    up = np.array([0.0, 0.0, 1.0])
    tangent = np.array([-cam_normal[1], cam_normal[0], 0.0], dtype=float)
    tangent /= np.linalg.norm(tangent)

    stride = max(1, min(world.shape[:2]) // 512)
    sub = world[::stride, ::stride, :3].reshape(-1, 3).astype(np.float64)
    sub = sub[np.isfinite(sub).all(axis=1) & (np.abs(sub).sum(axis=1) > 0)]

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
        pos_ext, pos_n = _connected_extent(plane_t, 1.0, min_bin_pts=min_pts)
        neg_ext, neg_n = _connected_extent(plane_t, -1.0, min_bin_pts=min_pts)
        door_z_pts = sub[
            above_table
            & (np.abs(dn - plane_dn) < 0.020)
            & (np.abs(dt) < 0.45)
            & (np.abs(dz) < 0.25)
        ]
        if len(door_z_pts) >= 12:
            dz_plane = door_z_pts[:, 2] - float(handle_xyz[2])
            up_ext, _ = _connected_extent(
                dz_plane, 1.0, bin_m=0.02, max_gap_bins=1, min_bin_pts=min_pts
            )
            dn_ext, _ = _connected_extent(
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
        _body_side_normal(world, handle_xyz, cam_normal)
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


def _measure_handle_grasp(
    geom: dict[str, Any],
    handle_xyz: np.ndarray,
    cam_normal: np.ndarray,
) -> tuple[float, float, float]:
    """Measure protruding handle cluster to derive top/center grasp Z, protrusion, and yaw."""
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
        grasp_z = float(max(0.5 * (z_lo + z_hi), z_hi - PANDA_SPEC.finger_engage_m))
        yaw_grasp = float(np.arctan2(cam_normal[1], cam_normal[0]))
    else:
        grasp_z = float(0.5 * (z_lo + z_hi))
        yaw_grasp = float(np.arctan2(tangent[1], tangent[0]))
    return grasp_z, protrusion, yaw_grasp


@tool(name="hinged_door", exclude=("context",))
def hinged_door(
    observation: RGBDFrameRef,
    action: Literal["open", "close"] = "open",
    handle_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    door_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    target: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    hinge_side: Literal["left", "right"] | None = None,
    sweep_deg: Annotated[float, Field(ge=20.0, le=150.0)] | None = None,
    context: SkillContext,
) -> ToolResult:
    """Open or close a side-hinged door using measured RGB-D door radius and closed-loop arc sweep.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        action: 'open' grasps handle and sweeps outward; 'close' pushes door face inward.
        handle_point: Confirmed [row, col] on the door handle (or outer door edge when open).
        door_point: Optional [row, col] on the flat door face toward the hinge.
        target: Optional handle description when Molmo is connected.
        hinge_side: Optional hinge location ('left' or 'right'); auto-detected from 3D geometry.
        sweep_deg: Optional sweep arc angle in degrees (omit for closed-loop stop/success exit).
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

    if context.grounder is not None and target is not None:
        image_bytes = context.state.load_bytes(
            f"agentview{suffix}.png", step=observation.step
        )
        try:
            grounded = context.grounder.ground(image_bytes, target)
        except (RpcError, TimeoutError) as exc:
            return _error_result("localize", f"Handle localization failed: {exc}")
        context.check_cancelled()
        h, w = world.shape[:2]
        if (
            not grounded.found
            or grounded.point_xy is None
            or grounded.image_size != (w, h)
            or not np.isfinite(grounded.point_xy).all()
        ):
            return _error_result(
                "localize", "Confirm handle_point=[row, col] on this frame and retry"
            )
        col, row = map(round, grounded.point_xy)
        handle_point = [row, col]
    elif handle_point is None:
        return _error_result(
            "localize",
            "Provide handle_point=[row, col]"
            if context.grounder is None
            else "Provide target or handle_point=[row, col]",
        )

    raw_now = env.raw_obs()
    cur_eef = np.asarray(raw_now["robot0_eef_pos"], dtype=float)
    cam_pos = cur_eef
    try:
        meta = context.state.load("agentview_metadata.json", step=observation.step)
        cam_pos = np.asarray(meta["extrinsic_cam2world"], dtype=float)[:3, 3]
    except Exception:
        pass

    fitted = _fit_door_plane(
        world, handle_point, door_point, cam_pos, require_protrusion=(action == "open")
    )
    if fitted is None:
        return _error_result(
            "localize", "Could not fit vertical door plane at handle_point"
        )
    handle_xyz, cam_normal, door_xyz = fitted
    geom = _measure_door_geometry(
        world, handle_xyz, cam_normal, door_xyz, action, hinge_side
    )
    hinge_dir = geom["hinge_dir"]
    radius_m = geom["radius_m"]
    swing_sign = geom["swing_sign"]
    up = np.array([0.0, 0.0, 1.0])
    moves: list[dict[str, Any]] = []

    if action == "open":
        grasp_z, _, yaw_grasp = _measure_handle_grasp(geom, handle_xyz, cam_normal)
        pivot_xy = (
            handle_xyz[:2]
            + geom["pivot_depth"] * cam_normal[:2]
            + radius_m * hinge_dir[:2]
        )
        grasp = (
            np.array([handle_xyz[0], handle_xyz[1], grasp_z], dtype=float)
            + 0.004 * cam_normal
        )
        ready = grasp + PANDA_SPEC.carry_lift_m * up

        phase = "approach"
        carry_z = max(float(cur_eef[2]), float(ready[2]))
        if carry_hops(primitives, cur_eef, ready[:2], carry_z, -1.0, moves):
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
                    "radius_m": round(radius_m, 4),
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        moves.append(
            {
                "stage": "orient",
                **move_pose_clear(
                    primitives,
                    ready.tolist(),
                    yaw_grasp,
                    gripper=-1.0,
                    tol=0.012,
                    ori_tol=PANDA_SPEC.ori_tol_rad,
                    step_clip=PANDA_SPEC.step_clip_fast_m,
                    max_steps=90,
                ),
            }
        )
        if env.terminated or env.truncated:
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
                    "radius_m": round(radius_m, 4),
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        moves.append(
            {
                "stage": "contact",
                **primitives.move_to(
                    xyz=grasp.tolist(),
                    gripper=-1.0,
                    tol=PANDA_SPEC.pos_tol_fine_m,
                    step_clip=0.015,
                    max_steps=75,
                ).data,
            }
        )
        if env.terminated or env.truncated:
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
                    "radius_m": round(radius_m, 4),
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )

        phase = "grasp"
        primitives.set_gripper(gripper=1.0, steps=15)
        if env.terminated or env.truncated:
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
                    "radius_m": round(radius_m, 4),
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )

        phase = "sweep"
        target_deg = sweep_deg if sweep_deg is not None else _MAX_OPEN_SWEEP_DEG
        n_steps = max(1, int(np.ceil(target_deg / _ARC_STEP_DEG)))
        sweep_rad = swing_sign * float(np.deg2rad(target_deg))
        prev_pos = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
        final_theta = 0.0
        for idx in range(1, n_steps + 1):
            theta = (idx / n_steps) * sweep_rad
            arc_xy = _rotate_xy_about(grasp[:2], pivot_xy, theta)
            res = primitives.move_to(
                xyz=[float(arc_xy[0]), float(arc_xy[1]), float(grasp[2])],
                gripper=1.0,
                tol=0.020,
                step_clip=0.022,
                max_steps=80,
            ).data
            moves.append({"stage": "arc", **res})
            final_theta = theta
            cur_pos = np.asarray(res.get("final_eef_pos", prev_pos), dtype=float)
            disp = float(np.linalg.norm(cur_pos - prev_pos))
            prev_pos = cur_pos
            if env.terminated or env.truncated:
                break
            if sweep_deg is None and idx > 1 and disp < _STALL_DISP_M:
                break

        if not (env.terminated or env.truncated):
            phase = "release"
            primitives.release(max_steps=15)
            out_xy = _rotate_xy_about(
                grasp[:2] + 0.05 * cam_normal[:2], pivot_xy, final_theta
            )
            primitives.move_to(
                xyz=[
                    float(out_xy[0]),
                    float(out_xy[1]),
                    float(grasp[2]) + PANDA_SPEC.carry_lift_m,
                ],
                gripper=-1.0,
                tol=0.020,
                step_clip=PANDA_SPEC.step_clip_fast_m,
                max_steps=40,
            )
    else:
        close_dir = geom["close_dir"]
        pivot_xy = handle_xyz[:2] + radius_m * hinge_dir[:2]
        shift_out = max(
            0.0, float(geom.get("free_ext", 0.0)) - PANDA_SPEC.finger_length_m
        )
        push_anchor_xy = handle_xyz[:2] - shift_out * hinge_dir[:2]
        outer_xy = (
            push_anchor_xy - (PANDA_SPEC.palm_half_width_m + 0.015) * close_dir[:2]
        )
        push_z = float(
            min(geom["door_mid_z"], geom["door_top_z"] - PANDA_SPEC.finger_length_m)
        )
        ready_z = max(
            float(cur_eef[2]),
            float(geom["door_top_z"]) + PANDA_SPEC.carry_lift_m,
        )

        phase = "approach"
        primitives.set_gripper(gripper=1.0, steps=8)
        if carry_hops(primitives, cur_eef, outer_xy, ready_z, 1.0, moves):
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
                    "radius_m": round(radius_m, 4),
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        yaw = float(np.arctan2(close_dir[1], close_dir[0]))
        ready_res = move_pose_clear(
            primitives,
            [float(outer_xy[0]), float(outer_xy[1]), ready_z],
            yaw,
            gripper=1.0,
            tol=0.015,
            ori_tol=0.12,
            step_clip=0.022,
        )
        moves.append({"stage": "ready", **ready_res})
        lower_res: dict[str, Any] = {}
        if not (env.terminated or env.truncated):
            lower_res = primitives.move_to(
                xyz=[float(outer_xy[0]), float(outer_xy[1]), push_z],
                gripper=1.0,
                tol=0.012,
                step_clip=0.020,
                max_steps=70,
            ).data
            moves.append({"stage": "lower", **lower_res})
        if not (env.terminated or env.truncated) and (
            ready_res.get("final_dist_m", 0.0) > 0.045
            or lower_res.get("final_dist_m", 0.0) > 0.045
        ):
            return ToolResult(
                data={
                    "status": "needs_continuation",
                    "phase": phase,
                    "action": action,
                    "error": "Could not reach door close approach pose",
                    "handle_xyz": handle_xyz.round(4).tolist(),
                    "radius_m": round(radius_m, 4),
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        phase = "sweep"
        target_deg = sweep_deg if sweep_deg is not None else _MAX_CLOSE_SWEEP_DEG
        n_steps = max(1, int(np.ceil(target_deg / _ARC_STEP_DEG)))
        close_rad = swing_sign * float(np.deg2rad(target_deg))
        prev_pos = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
        for idx in range(1, n_steps + 1):
            if env.terminated or env.truncated:
                break
            theta = (idx / n_steps) * close_rad
            wp_xy = _rotate_xy_about(outer_xy, pivot_xy, theta)
            res = primitives.move_to(
                xyz=[float(wp_xy[0]), float(wp_xy[1]), push_z],
                gripper=1.0,
                tol=PANDA_SPEC.pos_tol_coarse_m,
                step_clip=0.022,
                max_steps=80,
            ).data
            moves.append({"stage": "arc_push", **res})
            cur_pos = np.asarray(res.get("final_eef_pos", prev_pos), dtype=float)
            disp = float(np.linalg.norm(cur_pos - prev_pos))
            prev_pos = cur_pos
            if sweep_deg is None and idx > 1 and disp < _STALL_DISP_M:
                break

    status = "succeeded" if env.terminated else "needs_continuation"
    if env.truncated and not env.terminated:
        status = "truncated"
    return ToolResult(
        data={
            "status": status,
            "phase": phase,
            "action": action,
            "handle_xyz": handle_xyz.round(4).tolist(),
            "radius_m": round(radius_m, 4),
            "moves": moves,
            "terminated": env.terminated,
            "truncated": env.truncated,
        }
    )


def bind_hinged_door(context: SkillContext) -> SkillBinding:
    """Bind the hinged door skill to the session's robot tools."""
    guide = PIXEL_DOOR_INPUT if context.grounder is None else SEMANTIC_DOOR_INPUT
    return SkillBinding(
        replace(
            hinged_door.with_handler(partial(hinged_door, context=context)),
            description=f"{guide}\n{hinged_door.description}",
        ),
        f"{HINGED_DOOR_CAPABILITY} {guide}",
    )
