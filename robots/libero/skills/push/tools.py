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

"""Closed-loop 2-DoF tabletop push skill with corridor clearance and visual servoing."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from io import BytesIO
from time import monotonic
from typing import Annotated, Any

import numpy as np
from PIL import Image
from pydantic import Field

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.common import (
    PANDA_SPEC,
    carry_hops,
    choose_clear_yaw,
    move_pose_clear,
    segment_body,
    validate_active_frame,
)
from robots.libero.skills.registry import SkillBinding, SkillContext
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

PUSH_CAPABILITY = (
    "Push a loose tabletop object to a target region. Close-looped with "
    "obstacle clearance and visual re-centering."
)
PIXEL_PUSH_INPUT = (
    "Pass body_point=[row, col] and goal_point=[row, col] (plus optional "
    "body='...' object name for robust re-tracking across strokes). Place "
    "goal_point on the clear flat tabletop target region itself (for 'front "
    "of X', click the tabletop area directly in front of X, not on top of "
    "the raised appliance X). If status is needs_continuation, trust the "
    "returned body_pixel / latest agentview frame and re-call push directly."
)
SEMANTIC_PUSH_INPUT = "Pass body and goal descriptions (or pixel points to override)."

_REAR_ANGLES_DEG = (0, -15, 15, -30, 30, -45, 45)
_ESCAPE_ANGLES_DEG = (-60, 60, -90, 90)
# Resolution-independent 1cm^2 cell thresholds across corridor samples and forward lane.
_CORRIDOR_CELL_M = 0.01
_CORRIDOR_BLOCKED_CELLS = 18
_FWD_BLOCKED_CELLS = 4


def _error_result(
    phase: str, error: str, *, capture: bool = False, **extra: Any
) -> ToolResult:
    return ToolResult(
        data={"phase": phase, "error": error, **extra},
        capture_observation=capture,
    )


def _ground_point(
    context: SkillContext,
    image_bytes: bytes,
    size: tuple[int, int],
    query: str,
    role: str,
) -> list[int] | str:
    assert context.grounder is not None
    try:
        grounded = context.grounder.ground(image_bytes, query)
    except (RpcError, TimeoutError) as exc:
        return f"{role} localization failed: {exc}"
    context.check_cancelled()
    if (
        not grounded.found
        or grounded.point_xy is None
        or grounded.image_size != size
        or not np.isfinite(grounded.point_xy).all()
    ):
        return f"Confirm {role}_point=[row, col] on this frame and retry"
    col, row = map(round, grounded.point_xy)
    return [row, col]


def _patch_body(world: np.ndarray, body_point: list[int]) -> dict[str, Any] | str:
    row, col = body_point
    h, w = world.shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        return "body_point is outside the image"
    mask = np.zeros((h, w), dtype=bool)
    mask[max(0, row - 6) : row + 7, max(0, col - 6) : col + 7] = True
    plausible = mask & np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
    samples = world[plausible].astype(np.float64)
    if not samples.size:
        return "Selected body_point has no valid depth"
    body_xyz = np.median(samples, axis=0)
    rim_z = float(np.percentile(samples[:, 2], 90))
    table_z = float(np.percentile(samples[:, 2], 10))
    return {
        "mask": mask,
        "samples": samples,
        "body_xyz": body_xyz,
        "rim_z": rim_z,
        "table_z": table_z,
    }


def _rotate_2d(vec: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]], dtype=float)


def _forward_obstacles(
    scene_pts: np.ndarray,
    body_xy: np.ndarray,
    dir_xy: np.ndarray,
    goal_xy: np.ndarray,
    body_front_m: float,
    body_half_perp_m: float,
    lookahead_m: float,
    z_floor: float,
    z_ceil: float,
) -> int:
    if not scene_pts.size or lookahead_m <= 0.01:
        return 0
    raised = scene_pts[(scene_pts[:, 2] > z_floor) & (scene_pts[:, 2] < z_ceil), :2]
    if not raised.size:
        return 0
    rel = raised - body_xy
    along = rel @ dir_xy
    perp = np.abs(rel[:, 0] * (-dir_xy[1]) + rel[:, 1] * dir_xy[0])
    before_goal = ((raised - goal_xy) @ dir_xy) < -0.02
    blocked = (
        (along > body_front_m)
        & (along < body_front_m + lookahead_m)
        & (perp < body_half_perp_m)
        & before_goal
    )
    if not blocked.any():
        return 0
    return int(
        len(np.unique(np.floor(raised[blocked] / _CORRIDOR_CELL_M).astype(int), axis=0))
    )


def _plan_stroke(
    static_world: np.ndarray,
    static_exclude: np.ndarray,
    body: dict[str, Any],
    goal_xyz: np.ndarray,
    current_quat: list[float] | None,
    *,
    force_escape: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, bool]:
    samples = body["samples"]
    body_xyz = body["body_xyz"]
    rim_z = float(body["rim_z"])
    table_z = float(body["table_z"])

    remaining = goal_xyz[:2] - body_xyz[:2]
    dist = float(np.linalg.norm(remaining))
    u = remaining / max(dist, 1e-6)
    push_z = float(
        np.clip(rim_z - 0.002, table_z + PANDA_SPEC.pos_tol_fine_m, rim_z + 0.002)
    )
    above_z = max(
        table_z + PANDA_SPEC.carry_lift_m + 0.05, rim_z + PANDA_SPEC.carry_lift_m
    )
    # Panda palm sits above push_z; pushed body hits any object >=25 mm above table.
    fwd_floor = table_z + 0.025
    z_floor = max(table_z + 0.048, push_z + PANDA_SPEC.palm_clearance_z_m + 0.002)
    z_ceil = table_z + 0.55

    stride = max(1, min(static_world.shape[:2]) // 256)
    sub = static_world[::stride, ::stride, :3]
    valid = (
        np.isfinite(sub).all(axis=2)
        & (np.abs(sub).sum(axis=2) > 0)
        & (~static_exclude[::stride, ::stride])
    )
    scene_pts = sub[valid]

    lookahead = float(min(dist, PANDA_SPEC.carry_hop_m))

    def evaluate(angles: tuple[int, ...], is_escape: bool):
        best = None
        standoffs = (PANDA_SPEC.finger_engage_m, 0.0)
        for deg in angles:
            dir_xy = _rotate_2d(u, deg)
            perp_vec = np.array([-dir_xy[1], dir_xy[0]])
            rel_s = samples[:, :2] - body_xyz[:2]
            along_s = rel_s @ dir_xy
            perp_s = rel_s @ perp_vec
            rear_proj = float(np.percentile(along_s, 20))
            front_proj = float(max(0.02, np.percentile(along_s, 90)))
            half_perp = float(
                np.clip(
                    0.5 * (np.percentile(perp_s, 95) - np.percentile(perp_s, 5)),
                    0.025,
                    0.12,
                )
            )
            edge_xy = body_xyz[:2] + rear_proj * dir_xy
            closest = int(np.square(samples[:, :2] - edge_xy).sum(axis=1).argmin())
            c_xy = samples[closest, :2]
            fwd_obs = _forward_obstacles(
                scene_pts,
                body_xyz[:2],
                dir_xy,
                goal_xyz[:2],
                front_proj,
                half_perp,
                lookahead,
                fwd_floor,
                z_ceil,
            )
            for standoff in standoffs:
                contact = np.array([c_xy[0], c_xy[1], push_z])
                pre = np.array(
                    [
                        c_xy[0] - standoff * dir_xy[0],
                        c_xy[1] - standoff * dir_xy[1],
                        push_z,
                    ]
                )
                above = np.array([pre[0], pre[1], above_z])
                yaw, overlap = choose_clear_yaw(
                    static_world,
                    [above, pre, contact],
                    current_quat,
                    exclude_mask=static_exclude,
                    z_floor=z_floor,
                    z_ceil=z_ceil,
                    cell_m=_CORRIDOR_CELL_M,
                )
                score = (
                    overlap >= _CORRIDOR_BLOCKED_CELLS,
                    fwd_obs > _FWD_BLOCKED_CELLS,
                    abs(deg),
                    overlap,
                    fwd_obs,
                    -standoff,
                )
                if best is None or score < best[0]:
                    best = (
                        score,
                        above,
                        pre,
                        contact,
                        dir_xy,
                        yaw,
                        overlap,
                        is_escape,
                        fwd_obs,
                    )
        return best

    if force_escape:
        escape_best = evaluate(_ESCAPE_ANGLES_DEG, True)
        if escape_best is not None:
            return escape_best[1:8]
    rear_best = evaluate(_REAR_ANGLES_DEG, False)
    assert rear_best is not None
    if rear_best[6] >= _CORRIDOR_BLOCKED_CELLS or rear_best[8] > _FWD_BLOCKED_CELLS:
        escape_best = evaluate(_ESCAPE_ANGLES_DEG, True)
        if escape_best is not None:
            esc_key = (
                escape_best[6] >= _CORRIDOR_BLOCKED_CELLS,
                escape_best[8] > _FWD_BLOCKED_CELLS,
                escape_best[6],
                escape_best[8],
            )
            rear_key = (
                rear_best[6] >= _CORRIDOR_BLOCKED_CELLS,
                rear_best[8] > _FWD_BLOCKED_CELLS,
                rear_best[6],
                rear_best[8],
            )
            if esc_key < rear_key:
                return escape_best[1:8]
    return rear_best[1:8]


def _project_pixel(
    world_xyz: np.ndarray, calibration: dict[str, Any], shape: tuple[int, int]
) -> list[int] | None:
    extrinsic = np.asarray(calibration["extrinsic_cam2world"], dtype=float)
    cam = extrinsic[:3, :3].T @ (world_xyz - extrinsic[:3, 3])
    if cam[2] <= 0:
        return None
    proj = np.asarray(calibration["intrinsic_K"], dtype=float) @ cam
    col, row = np.rint(proj[:2] / proj[2]).astype(int)
    if 0 <= row < shape[0] and 0 <= col < shape[1]:
        return [int(row), int(col)]
    return None


def _refresh_body(
    context: SkillContext,
    observation: RGBDFrameRef,
    size: int,
    prev_xyz: np.ndarray,
    predicted_xyz: np.ndarray,
    fallback_point: list[int],
    body_desc: str | None,
    init_area: int,
    init_table_z: float,
    init_rim_z: float,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    primitives = context.primitives
    rgb = primitives.env.render_camera("agentview", height=size, width=size)
    world, cal = primitives.camera_world_map("agentview", size)
    buf = BytesIO()
    Image.fromarray(np.asarray(rgb[::-1], dtype=np.uint8)).save(buf, format="PNG")
    image_bytes = buf.getvalue()

    sam3 = context.sam3_client
    if sam3 is None:
        return None
    pts = []
    for xyz in (0.5 * (prev_xyz + predicted_xyz), predicted_xyz, prev_xyz):
        px = _project_pixel(xyz, cal, (size, size))
        if px is not None and px not in pts:
            pts.append(px)
    if fallback_point not in pts:
        pts.append(fallback_point)
    candidates = list(pts)
    base = pts[0] if pts else fallback_point
    for dr, dc in ((-14, 0), (14, 0), (0, -14), (0, 14)):
        r, c = base[0] + dr, base[1] + dc
        if 0 <= r < size and 0 <= c < size and [r, c] not in candidates:
            candidates.append([r, c])

    max_step_jump = max(
        0.12, float(np.linalg.norm(predicted_xyz[:2] - prev_xyz[:2])) + 0.05
    )

    def _valid_object(res: dict[str, Any]) -> bool:
        area = int(res["mask"].sum())
        rim_z = float(res["rim_z"])
        body_xy = res["body_xyz"][:2]
        jump_xy = float(np.linalg.norm(body_xy - prev_xyz[:2]))
        pred_err = float(np.linalg.norm(body_xy - predicted_xyz[:2]))
        return (
            0.30 * init_area <= area <= 2.5 * init_area
            and init_table_z + 0.006 <= rim_z <= init_rim_z + 0.025
            and jump_xy <= max_step_jump
            and min(jump_xy, pred_err) <= 0.11
        )

    for pt in candidates:
        res = segment_body(
            sam3,
            context.state,
            observation,
            world,
            point=pt,
            image_bytes=image_bytes,
            check_cancelled=context.check_cancelled,
        )
        if isinstance(res, dict) and _valid_object(res):
            return world, res
    if body_desc is not None:
        res = segment_body(
            sam3,
            context.state,
            observation,
            world,
            prompt=body_desc,
            image_bytes=image_bytes,
            check_cancelled=context.check_cancelled,
        )
        if isinstance(res, dict) and _valid_object(res):
            return world, res
    return None


@tool(name="push", exclude=("context",))
def push(
    observation: RGBDFrameRef,
    body_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    goal_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    body: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    goal: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    max_strokes: Annotated[int, Field(ge=1, le=5)] = 4,
    context: SkillContext,
) -> ToolResult:
    """Push a visible tabletop object to a target region in a closed loop.

    Use in the first cell when a loose object needs sliding across a surface.
    Automatically picks a clear wrist yaw, clears nearby obstacles, and re-aims
    between strokes using fresh RGB-D observations. If status is
    needs_continuation, inspect remaining_xy and re-call on the latest frame.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        body_point: Visible [row, col] inside the object to push.
        goal_point: Visible [row, col] of the target support location.
        body: Description of the moving object (used with Molmo).
        goal: Description of the destination region (used with Molmo).
        max_strokes: Maximum push-and-recenter cycles (default 4).
    """
    state, primitives = context.state, context.primitives
    env = primitives.env
    validated = validate_active_frame(state, env, observation, cameras=("agentview",))
    if isinstance(validated, str):
        return _error_result("localize", validated)
    record, world = validated

    suffix = "_high" if observation.resolution == "high" else ""
    image_bytes = state.load_bytes(
        f"{observation.camera}{suffix}.png", step=observation.step
    )
    img_size = (world.shape[1], world.shape[0])
    if context.grounder is not None:
        if body_point is None and body is not None:
            res = _ground_point(context, image_bytes, img_size, body, "body")
            if isinstance(res, str):
                return _error_result("localize", res)
            body_point = res
        if goal_point is None and goal is not None:
            res = _ground_point(context, image_bytes, img_size, goal, "goal")
            if isinstance(res, str):
                return _error_result("localize", res)
            goal_point = res
    if body_point is None or goal_point is None:
        return _error_result(
            "localize",
            "Provide body_point and goal_point"
            if context.grounder is None
            else "Provide body/goal or body_point/goal_point",
        )

    gr, gc = goal_point
    h, w = world.shape[:2]
    if not (0 <= gr < h and 0 <= gc < w):
        return _error_result("localize", "goal_point is outside the image")
    g_patch = world[max(0, gr - 2) : gr + 3, max(0, gc - 2) : gc + 3].reshape(-1, 3)
    g_valid = g_patch[
        np.isfinite(g_patch).all(axis=1) & (np.abs(g_patch).sum(axis=1) > 0)
    ]
    if not g_valid.size:
        return _error_result("localize", "goal_point has no valid depth")
    goal_xyz = np.median(g_valid.astype(np.float64), axis=0)

    body_info: dict[str, Any] | str
    if context.sam3_client is not None:
        body_info = segment_body(
            context.sam3_client,
            state,
            observation,
            world,
            point=body_point,
            image_bytes=image_bytes,
            check_cancelled=context.check_cancelled,
        )
    else:
        body_info = _patch_body(world, body_point)
    if isinstance(body_info, str):
        return _error_result("localize", body_info)
    if float(body_info["rim_z"]) - float(body_info["table_z"]) < 0.004:
        table_ref = float(body_info["table_z"])
        retried: dict[str, Any] | str | None = None
        if context.sam3_client is not None and body is not None:
            retried = segment_body(
                context.sam3_client,
                state,
                observation,
                world,
                prompt=body,
                image_bytes=image_bytes,
                check_cancelled=context.check_cancelled,
            )
        if not (
            isinstance(retried, dict)
            and float(retried["rim_z"]) - float(retried["table_z"]) >= 0.004
        ):
            rad = max(6, int(0.025 * min(h, w)))
            r0 = max(0, body_point[0] - rad)
            r1 = min(h, body_point[0] + rad + 1)
            c0 = max(0, body_point[1] - rad)
            c1 = min(w, body_point[1] + rad + 1)
            sub = world[r0:r1, c0:c1]
            elev = (
                np.isfinite(sub).all(axis=2)
                & (np.abs(sub).sum(axis=2) > 0)
                & (sub[..., 2] >= table_ref + 0.006)
            )
            if elev.any():
                rr, cc = np.where(elev)
                dr = r0 + rr - body_point[0]
                dc = c0 + cc - body_point[1]
                k = int(np.argmin(dr * dr + dc * dc))
                snap_pt = [int(r0 + rr[k]), int(c0 + cc[k])]
                if context.sam3_client is not None:
                    retried = segment_body(
                        context.sam3_client,
                        state,
                        observation,
                        world,
                        point=snap_pt,
                        image_bytes=image_bytes,
                        check_cancelled=context.check_cancelled,
                    )
                else:
                    retried = _patch_body(world, snap_pt)
        if (
            isinstance(retried, dict)
            and float(retried["rim_z"]) - float(retried["table_z"]) >= 0.004
        ):
            body_info = retried
        else:
            return _error_result(
                "localize",
                "Selected body_point is on the flat support surface; confirm [row, col] (row=y, col=x) on the object and retry",
            )

    static_world = world
    static_exclude = body_info["mask"]
    initial_table_z = float(body_info["table_z"])
    initial_rim_z = float(body_info["rim_z"])
    initial_area = int(body_info["mask"].sum())
    strokes: list[dict[str, Any]] = []
    started = monotonic()
    phase = "approach"
    error_msg: str | None = None
    primitives.set_gripper(gripper=1.0, steps=8)
    if env.terminated or env.truncated:
        return ToolResult(
            data={
                "status": "succeeded" if env.terminated else "truncated",
                "phase": "approach",
                "terminated": env.terminated,
                "truncated": env.truncated,
                "strokes": strokes,
            }
        )

    prev_body_xy: np.ndarray | None = None
    prev_was_escape = False
    for stroke_idx in range(max_strokes):
        if stroke_idx > 0 and monotonic() - started > 165.0:
            break
        body_info["table_z"] = initial_table_z
        body_xyz = body_info["body_xyz"]
        remaining = goal_xyz[:2] - body_xyz[:2]
        dist = float(np.linalg.norm(remaining))
        if dist < PANDA_SPEC.pos_tol_coarse_m:
            break
        force_escape = (
            prev_body_xy is not None
            and not prev_was_escape
            and float(np.linalg.norm(body_xyz[:2] - prev_body_xy)) < 0.015
            and dist >= 0.04
        )
        raw_now = env.raw_obs()
        cur_eef = np.asarray(raw_now["robot0_eef_pos"], dtype=float)
        cur_quat = raw_now.get("robot0_eef_quat")
        above, pre, contact, dir_xy, yaw, overlap, is_escape = _plan_stroke(
            static_world,
            static_exclude,
            body_info,
            goal_xyz,
            cur_quat,
            force_escape=force_escape,
        )
        prev_body_xy = body_xyz[:2].copy()
        prev_was_escape = is_escape
        phase = "approach"
        # Translate in <=0.20 m hops at high carry height before descending or turning wrist.
        carry_z = max(float(cur_eef[2]), float(above[2]))
        if carry_hops(primitives, cur_eef, above[:2], carry_z, 1.0, None):
            break
        above_high = [float(above[0]), float(above[1]), carry_z]
        above_res = move_pose_clear(
            primitives,
            above_high,
            yaw,
            gripper=1.0,
            tol=0.015,
            ori_tol=0.12,
            step_clip=0.025,
        )
        if not (env.terminated or env.truncated) and above_res["final_dist_m"] > 0.025:
            above_res = primitives.move_to(
                xyz=above_high, gripper=1.0, tol=0.015, step_clip=0.025, max_steps=35
            ).data
        stroke_log: dict[str, Any] = {
            "stroke": stroke_idx,
            "escape": is_escape,
            "overlap": overlap,
            "above_dist_m": above_res["final_dist_m"],
        }
        if env.terminated or env.truncated:
            strokes.append(stroke_log)
            break
        if above_res["final_dist_m"] > 0.035:
            error_msg = "Above waypoint stalled before descent"
            strokes.append(stroke_log)
            break

        pre_res = primitives.move_to(
            xyz=pre.tolist(), gripper=1.0, tol=0.012, step_clip=0.024, max_steps=60
        ).data
        stroke_log["pre_dist_m"] = pre_res["final_dist_m"]
        if env.terminated or env.truncated:
            strokes.append(stroke_log)
            break
        if pre_res["final_dist_m"] > 0.020:
            error_msg = "Descent to pre-contact stalled near obstacle"
            strokes.append(stroke_log)
            break

        phase = "push"
        body_radial = float(
            np.percentile(
                np.linalg.norm(body_info["samples"][:, :2] - body_xyz[:2], axis=1), 90
            )
        )
        escape_dist = float(np.clip(2.0 * body_radial, 0.06, PANDA_SPEC.carry_hop_m))
        push_dist = (
            escape_dist
            if is_escape
            else min(dist + PANDA_SPEC.pos_tol_coarse_m, PANDA_SPEC.carry_hop_m)
        )
        push_end = contact + np.array(
            [dir_xy[0] * push_dist, dir_xy[1] * push_dist, 0.0]
        )
        push_res = primitives.move_to(
            xyz=push_end.tolist(), gripper=1.0, tol=0.010, step_clip=0.022, max_steps=70
        ).data
        stroke_log["push_dist_m"] = push_res["final_dist_m"]
        stroke_log["stalled"] = push_res.get("stalled", False)
        strokes.append(stroke_log)
        if env.terminated or env.truncated:
            break

        if stroke_idx + 1 < max_strokes and context.sam3_client is not None:
            cur_eef = np.asarray(push_res["final_eef_pos"], dtype=float)
            predicted = body_xyz.copy()
            pushed_xy = cur_eef[:2] - contact[:2]
            if float(pushed_xy @ dir_xy) > 0:
                predicted[:2] += pushed_xy
            retreat_z = max(
                cur_eef[2] + 0.14,
                initial_table_z + PANDA_SPEC.wrist_clearance_height_m + 0.03,
            )
            rx = float(cur_eef[0] - 0.10 * dir_xy[0])
            ry = float(cur_eef[1] - 0.10 * dir_xy[1])
            primitives.move_to(
                xyz=[rx, ry, retreat_z],
                gripper=1.0,
                tol=0.022,
                step_clip=0.030,
                max_steps=35,
            )
            if env.terminated or env.truncated:
                break
            refreshed = _refresh_body(
                context,
                observation,
                world.shape[0],
                body_xyz,
                predicted,
                body_point,
                body,
                initial_area,
                initial_table_z,
                initial_rim_z,
            )
            if refreshed is None:
                error_msg = "Lost visual tracking of body after stroke"
                break
            world, body_info = refreshed
            stroke_log["new_body_xyz"] = body_info["body_xyz"].round(4).tolist()

    final_body = body_info["body_xyz"]
    final_rem = (goal_xyz[:2] - final_body[:2]).round(4).tolist()
    status = "succeeded" if env.terminated else "needs_continuation"
    if env.truncated and not env.terminated:
        status = "truncated"
    pixels_out = body_info.get("pixels")
    body_pixel = (
        [
            int(round(float(np.median(pixels_out[:, 0])))),
            int(round(float(np.median(pixels_out[:, 1])))),
        ]
        if pixels_out is not None and len(pixels_out)
        else None
    )
    data: dict[str, Any] = {
        "status": status,
        "phase": phase,
        "body_xyz": final_body.round(4).tolist(),
        **({"body_pixel": body_pixel} if body_pixel is not None else {}),
        "goal_xyz": goal_xyz.round(4).tolist(),
        "remaining_xy": final_rem,
        "strokes": strokes,
        "terminated": env.terminated,
        "truncated": env.truncated,
    }
    if error_msg and not env.terminated:
        data["error"] = error_msg
        data["next_hint"] = (
            "Re-call push from the latest frame or clear blocking obstacles."
        )
    elif status == "needs_continuation":
        px_note = f" with body_point={body_pixel}" if body_pixel is not None else ""
        data["next_hint"] = (
            f"Re-call push on the latest agentview frame{px_note} "
            "(and updated goal_point if needed) to finish remaining_xy."
        )
    return ToolResult(data=data)


def bind_push(context: SkillContext) -> SkillBinding:
    """Bind the closed-loop push skill to the session's robot tools."""
    guide = PIXEL_PUSH_INPUT if context.grounder is None else SEMANTIC_PUSH_INPUT
    return SkillBinding(
        replace(
            push.with_handler(partial(push, context=context)),
            description=f"{guide}\n{push.description}",
        ),
        f"{PUSH_CAPABILITY} {guide}",
    )
