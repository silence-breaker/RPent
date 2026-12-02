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

"""Arc-trajectory hinged door skill (microwave and swing doors)."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.common import move_pose_clear, validate_active_frame
from robots.libero.skills.linear_pull.tools import _nearby_handle, measure_pull_geometry
from robots.libero.skills.registry import SkillBinding, SkillContext
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

HINGED_DOOR_CAPABILITY = (
    "Open or close a side-hinged door (such as a microwave) along a rotary arc."
)
PIXEL_DOOR_INPUT = "Pass handle_point=[row, col] on the door handle (and optional door_point=[row, col])."
SEMANTIC_DOOR_INPUT = "Pass target description (or handle_point to override)."

_DEFAULT_RADIUS_M = 0.235


def _error_result(phase: str, error: str) -> ToolResult:
    return ToolResult(data={"phase": phase, "error": error}, capture_observation=False)


def _rotate_xy_about(xy: np.ndarray, pivot_xy: np.ndarray, rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    rel = xy - pivot_xy
    return np.array(
        [pivot_xy[0] + c * rel[0] - s * rel[1], pivot_xy[1] + s * rel[0] + c * rel[1]],
        dtype=float,
    )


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
    anchors = [handle_point] + ([door_point] if door_point is not None else [])
    for pt in anchors:
        rr, cc = pt
        if not (0 <= rr < h and 0 <= cc < w):
            return None

    h_patch = world[
        max(0, handle_point[0] - r) : handle_point[0] + r + 1,
        max(0, handle_point[1] - r) : handle_point[1] + r + 1,
    ].reshape(-1, 3)
    h_valid = h_patch[
        np.isfinite(h_patch).all(axis=1) & (np.abs(h_patch).sum(axis=1) > 0)
    ]
    if not len(h_valid):
        return None
    handle_xyz = np.median(h_valid.astype(np.float64), axis=0)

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
            door_xyz = np.median(d_valid.astype(np.float64), axis=0)

    def _plane_at(pt: list[int], half: int) -> tuple[np.ndarray, np.ndarray] | None:
        raw_pts = (
            world[
                max(0, pt[0] - half) : pt[0] + half + 1,
                max(0, pt[1] - half) : pt[1] + half + 1,
            ]
            .reshape(-1, 3)
            .astype(np.float64)
        )
        pts = raw_pts[
            np.isfinite(raw_pts).all(axis=1) & (np.abs(raw_pts).sum(axis=1) > 0)
        ]
        if len(pts) < 16:
            return None
        med = np.median(pts, axis=0)
        pts = pts[np.linalg.norm(pts - med, axis=1) < 0.08]
        if len(pts) < 16:
            return None
        _, scale, basis = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
        cand = basis[-1].astype(float)
        # Reject curved/tiny handle cylinders and horizontal floors/tops.
        if abs(cand[2]) > 0.20 or scale[1] < 0.020 or scale[1] < 3.0 * scale[2]:
            return None
        cand[2] = 0.0
        cand /= np.linalg.norm(cand)
        if float((cam_pos[:2] - med[:2]) @ cand[:2]) < 0:
            cand = -cand
        return med, cand

    normal: np.ndarray | None = None
    # Prefer solid flat vertical patches around door_point / handle_point over thin handle bars.
    step_r = max(8, h // 48)
    step_c = max(8, w // 56)
    grid_pts: list[list[int]] = []
    bases = list(anchors) if require_protrusion else list(reversed(anchors))
    for base in bases:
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
                rr, cc = base[0] + dr, base[1] + dc
                if 0 <= rr < h and 0 <= cc < w:
                    grid_pts.append([rr, cc])
    plane_cands = []
    half = max(4, h // 128)
    for gp in grid_pts:
        fit = _plane_at(gp, half)
        if fit is None:
            continue
        med, ax = fit
        if (
            abs(float(med[2] - handle_xyz[2])) > 0.11
            or float(np.linalg.norm(med[:2] - handle_xyz[:2])) > 0.30
        ):
            continue
        if require_protrusion and float((handle_xyz[:2] - med[:2]) @ ax[:2]) < 0.012:
            continue
        plane_cands.append((med, ax))
    if plane_cands:
        axes = np.stack([c[1] for c in plane_cands])
        agree = (axes @ axes.T) > 0.96
        best_idx = int(agree.sum(axis=1).argmax())
        normal = np.median(axes[agree[best_idx]], axis=0)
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
    pos = int(np.count_nonzero(along > 0.06))
    neg = int(np.count_nonzero(along < -0.06))
    return cam_normal if pos >= neg else -cam_normal


def _carry_hops(
    primitives: Any,
    cur_eef: np.ndarray,
    target_xy: np.ndarray,
    carry_z: float,
    gripper: float,
    moves: list[dict[str, Any]],
) -> bool:
    env = primitives.env
    delta = target_xy - cur_eef[:2]
    dist = float(np.linalg.norm(delta))
    if dist <= 0.20:
        return False
    hops = int(np.ceil(dist / 0.20))
    for i in range(1, hops):
        frac = i / hops
        wp = [
            float(cur_eef[0] + frac * delta[0]),
            float(cur_eef[1] + frac * delta[1]),
            carry_z,
        ]
        moves.append(
            {
                "stage": "carry",
                **primitives.move_to(
                    xyz=wp, gripper=gripper, tol=0.022, step_clip=0.025, max_steps=45
                ).data,
            }
        )
        if env.terminated or env.truncated:
            return True
    return False


@tool(name="hinged_door", exclude=("context",))
def hinged_door(
    observation: RGBDFrameRef,
    action: Literal["open", "close"],
    handle_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    door_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    target: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
    | None = None,
    hinge_side: Literal["left", "right"] | None = None,
    sweep_deg: Annotated[float, Field(ge=25.0, le=125.0)] = 105.0,
    context: SkillContext,
) -> ToolResult:
    """Open or close a side-hinged door along a rotary arc from calibrated agentview.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        action: Whether to 'open' or 'close' the hinged door.
        handle_point: Confirmed [row, col] on the door handle.
        door_point: Optional [row, col] on the door panel toward the hinge.
        target: Optional handle description when Molmo is connected.
        hinge_side: Optional viewer-perspective hinge side ('left' or 'right').
        sweep_deg: Arc sweep angle in degrees around the vertical hinge.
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
    up = np.array([0.0, 0.0, 1.0])
    moves: list[dict[str, Any]] = []

    if action == "open":
        hinge_dir = np.cross(cam_normal, up)
        if hinge_side == "right":
            hinge_dir = -hinge_dir
        elif (
            hinge_side is None
            and door_xyz is not None
            and abs(float(door_xyz[2] - handle_xyz[2])) <= 0.05
            and abs(float((door_xyz[:2] - handle_xyz[:2]) @ cam_normal[:2])) <= 0.06
        ):
            tangential = door_xyz - handle_xyz
            tangential -= float(tangential @ cam_normal) * cam_normal
            tangential[2] = 0.0
            if float(np.linalg.norm(tangential)) >= 0.05:
                hinge_dir = tangential / float(np.linalg.norm(tangential))
        pivot_xy = (
            handle_xyz[:2] - 0.055 * cam_normal[:2] + _DEFAULT_RADIUS_M * hinge_dir[:2]
        )
        swing_sign = (
            1.0 if float(np.cross(cam_normal[:2], hinge_dir[:2])) >= 0 else -1.0
        )

        # Top-down grasp on the protruding vertical handle bar: align jaw_axis
        # parallel to the door face so fingers straddle the bar front/back-clear.
        grasp = handle_xyz + 0.004 * cam_normal + 0.045 * up
        ready = grasp + 0.10 * up
        yaw_grasp = float(np.arctan2(cam_normal[1], cam_normal[0]))

        phase = "approach"
        carry_z = max(float(cur_eef[2]), float(ready[2]))
        if _carry_hops(primitives, cur_eef, ready[:2], carry_z, -1.0, moves):
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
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
                    ori_tol=0.10,
                    step_clip=0.025,
                    max_steps=90,
                ),
            }
        )
        if env.terminated or env.truncated:
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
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
                    tol=0.008,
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
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )

        phase = "sweep"
        sweep_rad = swing_sign * float(np.deg2rad(sweep_deg))
        for frac in (0.25, 0.50, 0.75, 1.0):
            theta = frac * sweep_rad
            arc_xy = _rotate_xy_about(grasp[:2], pivot_xy, theta)
            res = primitives.move_to(
                xyz=[float(arc_xy[0]), float(arc_xy[1]), float(grasp[2])],
                gripper=1.0,
                tol=0.020,
                step_clip=0.022,
                max_steps=80,
            ).data
            moves.append({"stage": "arc", **res})
            if env.terminated or env.truncated:
                break

        if not (env.terminated or env.truncated):
            phase = "release"
            primitives.release(max_steps=15)
            out_xy = _rotate_xy_about(
                grasp[:2] + 0.05 * cam_normal[:2], pivot_xy, sweep_rad
            )
            primitives.move_to(
                xyz=[float(out_xy[0]), float(out_xy[1]), float(grasp[2]) + 0.08],
                gripper=-1.0,
                tol=0.020,
                step_clip=0.025,
                max_steps=40,
            )
    else:
        close_dir = _body_side_normal(world, handle_xyz, cam_normal)
        swing_sign = -1.0 if hinge_side == "right" else 1.0
        hinge_vec = (
            np.cross(up, close_dir) if swing_sign > 0 else np.cross(close_dir, up)
        )
        pivot_xy = handle_xyz[:2] + _DEFAULT_RADIUS_M * hinge_vec[:2]
        outer_xy = handle_xyz[:2] - 0.055 * close_dir[:2]
        ready_z = max(float(cur_eef[2]), float(handle_xyz[2]) + 0.11)

        phase = "approach"
        primitives.set_gripper(gripper=1.0, steps=8)
        if _carry_hops(primitives, cur_eef, outer_xy, ready_z, 1.0, moves):
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": phase,
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        yaw = float(np.arctan2(close_dir[1], close_dir[0]))
        moves.append(
            {
                "stage": "ready",
                **move_pose_clear(
                    primitives,
                    [
                        float(outer_xy[0]),
                        float(outer_xy[1]),
                        float(handle_xyz[2]) + 0.09,
                    ],
                    yaw,
                    gripper=1.0,
                    tol=0.015,
                    ori_tol=0.12,
                    step_clip=0.022,
                ),
            }
        )
        if not (env.terminated or env.truncated):
            moves.append(
                {
                    "stage": "lower",
                    **primitives.move_to(
                        xyz=[
                            float(outer_xy[0]),
                            float(outer_xy[1]),
                            float(handle_xyz[2]),
                        ],
                        gripper=1.0,
                        tol=0.012,
                        step_clip=0.020,
                        max_steps=70,
                    ).data,
                }
            )
        phase = "sweep"
        close_rad = swing_sign * float(np.deg2rad(max(sweep_deg, 95.0)))
        for frac in (1.0 / 3.0, 2.0 / 3.0, 1.0):
            if env.terminated or env.truncated:
                break
            wp_xy = _rotate_xy_about(outer_xy, pivot_xy, frac * close_rad)
            res = primitives.move_to(
                xyz=[float(wp_xy[0]), float(wp_xy[1]), float(handle_xyz[2])],
                gripper=1.0,
                tol=0.018,
                step_clip=0.022,
                max_steps=80,
            ).data
            moves.append({"stage": "arc_push", **res})

    status = "succeeded" if env.terminated else "needs_continuation"
    if env.truncated and not env.terminated:
        status = "truncated"
    return ToolResult(
        data={
            "status": status,
            "phase": phase,
            "action": action,
            "handle_xyz": handle_xyz.round(4).tolist(),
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
