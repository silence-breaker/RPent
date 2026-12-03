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

"""Linear sliding drawer/panel pull and close skills using RGB-D front geometry."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.tools.rgbd.geometry.manipulation import (
    PullGeometry,
    finite_points,
    fit_vertical_plane,
    front_band_shifts,
    low_handle_grasp_pose,
    measure_pull_geometry,
    nearby_handle_front,
    overhead_obstacle_cells,
    world_patch,
)
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.primitives import (
    PANDA_SPEC,
    LiberoPrimitives,
    carry_hops,
    is_top_down,
    move_pose_clear,
    top_down_quat,
)
from robots.libero.skills.base import (
    SkillBinding,
    SkillContext,
    bind_skill_tool,
    error_result,
    parse_skill_markdown,
    validate_active_frame,
)
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from rpent.session import EnvState

_SKILL_SPEC = parse_skill_markdown(Path(__file__).with_name("SKILL.md"))


def _linear_stops(
    first_stop_m: float,
    step_m: float,
    max_reach_m: float,
    travel_m: float | None,
) -> tuple[float, ...]:
    """Build an incremental closed-loop travel schedule bounded by arm reach."""
    if travel_m is not None:
        return (
            (first_stop_m, travel_m) if travel_m > first_stop_m + 0.015 else (travel_m,)
        )
    stops: list[float] = [round(first_stop_m, 4)]
    cur = first_stop_m
    while cur + 1e-6 < max_reach_m:
        cur = min(cur + step_m, max_reach_m)
        stops.append(round(cur, 4))
    return tuple(stops)


class LinearPullSkill:
    """Execute bounded straight pull and close actions using a calibrated camera."""

    def __init__(
        self,
        state: EnvState,
        primitives: LiberoPrimitives,
        *,
        grounder: VisualGrounder | None = None,
    ) -> None:
        self._state = state
        self._primitives = primitives
        self._grounder = grounder

    @tool(name="pull")
    def pull(
        self,
        observation: RGBDFrameRef,
        handle: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
        | None = None,
        handle_point: Annotated[list[int], Field(min_length=2, max_length=2)]
        | None = None,
        face_point: Annotated[list[int], Field(min_length=2, max_length=2)]
        | None = None,
        travel_m: Annotated[float, Field(ge=0.035, le=0.35)] | None = None,
    ) -> ToolResult:
        """Grasp a visible horizontal handle on a sliding front and pull outward.

        Args:
            observation: Current calibrated agentview RGB-D frame reference.
            handle: Describe the handle and its sliding panel when using Molmo.
                With Molmo, a description takes precedence over handle_point.
            handle_point: Confirmed [row, col] on the handle. Required without
                Molmo. For a pixel-based retry, supply the point alone.
            face_point: Optional [row, col] on the same front if plane fitting is ambiguous.
            travel_m: Optional pull distance upper bound in metres (omit for closed-loop stop).
        """
        world = self._current_world(observation)
        if isinstance(world, ToolResult):
            return world
        if self._grounder is not None and handle is not None:
            suffix = "_high" if observation.resolution == "high" else ""
            image = self._state.load_bytes(
                f"agentview{suffix}.png", step=observation.step
            )
            try:
                grounded = self._grounder.ground(image, handle)
            except (RpcError, TimeoutError) as exc:
                return error_result("localize", f"Handle localization failed: {exc}")
            height, width = world.shape[:2]
            if (
                not grounded.found
                or grounded.point_xy is None
                or grounded.image_size != (width, height)
                or not np.isfinite(grounded.point_xy).all()
            ):
                return error_result(
                    "localize",
                    "Confirm the handle on this frame and retry with handle_point alone",
                )
            col, row = map(round, grounded.point_xy)
            handle_point = [row, col]
        elif handle_point is None:
            return error_result(
                "localize",
                "Provide handle_point=[row, col] when Molmo is unavailable"
                if self._grounder is None
                else "Provide handle or handle_point=[row, col]",
            )
        result = self._pull_from_pixels(world, handle_point, face_point, travel_m)
        result.data["handle_point"] = handle_point
        return result

    def _current_world(self, observation: RGBDFrameRef) -> np.ndarray | ToolResult:
        checked = validate_active_frame(
            self._state, self._primitives.env, observation, cameras=("agentview",)
        )
        if isinstance(checked, str):
            return error_result("localize", checked)
        return checked[1]

    def _pull_from_pixels(
        self,
        world: np.ndarray,
        handle_point: list[int],
        face_point: list[int] | None,
        travel_m: float | None,
    ) -> ToolResult:
        refined_point = None
        try:
            geometry = measure_pull_geometry(
                world, handle_point, face_point, gripper=PANDA_SPEC
            )
            if geometry.protrusion < 0.018:
                h, w = world.shape[:2]
                stride = max(1, min(h, w) // 64)
                hr, hc = handle_point
                best_center: tuple[list[int], PullGeometry] | None = None
                for dr in (-stride, 0, stride):
                    for dc in (-stride, 0, stride):
                        if dr == dc == 0:
                            continue
                        cand = [hr + dr, hc + dc]
                        if not (0 <= cand[0] < h and 0 <= cand[1] < w):
                            continue
                        try:
                            other = measure_pull_geometry(
                                world, cand, face_point, gripper=PANDA_SPEC
                            )
                        except ValueError:
                            continue
                        if (
                            float(other.axis @ geometry.axis) > 0.985
                            and abs(
                                float(
                                    (other.surface - geometry.surface) @ geometry.axis
                                )
                            )
                            < 0.008
                            and abs(float(other.handle[2] - geometry.handle[2])) < 0.012
                        ):
                            if (
                                best_center is None
                                or other.protrusion > best_center[1].protrusion
                            ):
                                best_center = (cand, other)
                if (
                    best_center is not None
                    and best_center[1].protrusion > geometry.protrusion + 0.004
                ):
                    refined_point, geometry = best_center
        except ValueError as exc:
            nearby = (
                nearby_handle_front(world, handle_point, gripper=PANDA_SPEC)
                if face_point is None
                else None
            )
            if nearby is None and face_point is not None:
                h, w = world.shape[:2]
                stride = max(1, min(h, w) // 64)
                hr, hc = handle_point
                for dr in (-stride, 0, stride):
                    for dc in (-stride, 0, stride):
                        if dr == dc == 0:
                            continue
                        cand = [hr + dr, hc + dc]
                        if not (0 <= cand[0] < h and 0 <= cand[1] < w):
                            continue
                        try:
                            nearby = (
                                cand,
                                measure_pull_geometry(
                                    world, cand, face_point, gripper=PANDA_SPEC
                                ),
                            )
                            break
                        except ValueError:
                            continue
                    if nearby is not None:
                        break
            if nearby is None:
                return error_result("localize", str(exc))
            refined_point, geometry = nearby
        result = self._pull(
            geometry,
            travel_m,
            low_handle_grasp_pose(world, geometry),
            front_band_shifts(world, geometry, 0.0),
        )
        if refined_point is not None:
            result.data["refined_handle_point"] = refined_point
        return result

    def _pull_approach(
        self,
        ready: np.ndarray,
        rotation: Rotation,
        waypoints: tuple[tuple[str, np.ndarray, float], ...],
        moves: list[dict[str, Any]],
        *,
        orientation_stage: str = "orient",
    ) -> tuple[str | None, str, np.ndarray]:
        primitives = self._primitives
        env = primitives.env
        quat = rotation.as_quat().tolist()
        move = primitives.move_pose(
            xyz=ready.tolist(),
            target_quat=quat,
            gripper=-1,
            tol=0.008,
            ori_tol=0.08,
            step_clip=0.025,
            max_steps=100,
        ).data
        moves.append({"stage": orientation_stage, **move})
        if env.terminated or env.truncated:
            return None, orientation_stage, ready
        if move["final_dist_m"] > 0.012 or move["final_rotation_error_rad"] > 0.10:
            return "Wrist orientation did not converge", orientation_stage, ready
        for idx, (stage_name, target, tolerance) in enumerate(waypoints):
            clip = 0.009 if idx + 1 == len(waypoints) else 0.015
            move = primitives.move_to(
                xyz=target.tolist(),
                gripper=-1,
                tol=0.006,
                step_clip=clip,
                max_steps=80,
            ).data
            moves.append({"stage": stage_name, **move})
            if env.terminated or env.truncated:
                return None, stage_name, target
            observed = Rotation.from_quat(env.raw_obs()["robot0_eef_quat"])
            if move["final_dist_m"] > tolerance:
                return (
                    f"Translation did not converge during {stage_name}",
                    stage_name,
                    target,
                )
            if (rotation * observed.inv()).magnitude() > 0.20:
                return (
                    f"Wrist orientation drifted during {stage_name}",
                    stage_name,
                    target,
                )
        return None, waypoints[-1][0], waypoints[-1][1]

    def _retract_after_pull(self, axis: np.ndarray, up: np.ndarray) -> None:
        primitives = self._primitives
        env = primitives.env
        if (
            env.terminated
            or env.truncated
            or not hasattr(primitives, "move_pose")
            or is_top_down(env.raw_obs().get("robot0_eef_quat"))
        ):
            return
        cur_eef = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
        clear_xyz = (
            cur_eef + PANDA_SPEC.palm_half_width_m * axis + PANDA_SPEC.carry_lift_m * up
        )
        primitives.move_to(
            xyz=clear_xyz.tolist(),
            gripper=-1,
            tol=PANDA_SPEC.pos_tol_coarse_m,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=45,
        )
        home_pos = None
        home_quat = None
        try:
            step0_state = self._state.get(0).state
            if isinstance(step0_state, dict):
                home_pos = step0_state.get("robot0_eef_pos")
                home_quat = step0_state.get("robot0_eef_quat")
        except Exception:
            pass
        if not (env.terminated or env.truncated):
            if home_quat is not None and is_top_down(home_quat):
                primitives.move_pose(
                    xyz=clear_xyz.tolist(),
                    target_quat=list(home_quat),
                    gripper=-1,
                    tol=PANDA_SPEC.pos_tol_coarse_m,
                    ori_tol=PANDA_SPEC.ori_tol_rad,
                    step_clip=PANDA_SPEC.step_clip_fast_m,
                    max_steps=100,
                )
            else:
                move_pose_clear(
                    primitives,
                    clear_xyz.tolist(),
                    0.0,
                    gripper=-1,
                    tol=PANDA_SPEC.pos_tol_coarse_m,
                    ori_tol=PANDA_SPEC.ori_tol_rad,
                    step_clip=PANDA_SPEC.step_clip_fast_m,
                    max_steps=80,
                )
        if home_pos is not None and not (env.terminated or env.truncated):
            cur_after = np.asarray(
                env.raw_obs().get("robot0_eef_pos", clear_xyz), dtype=float
            )
            retreat_z = max(float(clear_xyz[2]), float(home_pos[2]))
            if not carry_hops(
                primitives,
                cur_after,
                np.asarray(home_pos[:2], dtype=float),
                retreat_z,
                -1.0,
                None,
            ) and not (env.terminated or env.truncated):
                primitives.move_to(
                    xyz=[float(home_pos[0]), float(home_pos[1]), retreat_z],
                    gripper=-1,
                    tol=PANDA_SPEC.pos_tol_coarse_m,
                    step_clip=PANDA_SPEC.step_clip_fast_m,
                    max_steps=60,
                )

    def _pull(
        self,
        geometry: PullGeometry,
        travel_m: float | None,
        low_grasp: tuple[np.ndarray, Rotation] | None,
        front_bands: dict[float, float],
    ) -> ToolResult:
        primitives = self._primitives
        env = primitives.env
        axis = geometry.axis
        up = np.array([0.0, 0.0, 1.0])
        lateral = np.cross(axis, up)
        current_quat = env.raw_obs()["robot0_eef_quat"]
        poses = [
            Rotation.from_matrix(np.column_stack((sign * lateral, sign * up, -axis)))
            for sign in (1, -1)
        ]
        current_rotation = Rotation.from_quat(current_quat)
        rotation = min(
            poses, key=lambda pose: (pose * current_rotation.inv()).magnitude()
        )
        grasp = (
            geometry.handle
            - min(PANDA_SPEC.finger_engage_m + 0.006, geometry.protrusion * 0.55) * axis
        )
        pregrasp = geometry.handle + PANDA_SPEC.palm_half_width_m * axis
        ready = (
            geometry.handle
            + (PANDA_SPEC.palm_half_width_m + 0.04) * axis
            + (PANDA_SPEC.carry_lift_m + 0.04) * up
        )
        lowered = ready - (PANDA_SPEC.carry_lift_m + 0.04) * up
        if low_grasp is not None:
            grasp, rotation = low_grasp
            ready = grasp + 0.10 * axis + 0.12 * up
        moves: list[dict[str, Any]] = []
        phase = "approach"
        stage = "clearance"
        target = ready
        travel_confirmed = 0.0

        def outcome(error: str | None = None, **details: float) -> ToolResult:
            data = {
                "phase": phase,
                "stage": stage,
                "handle_xyz": geometry.handle.tolist(),
                "pull_axis": axis.tolist(),
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
                **details,
            }
            if error and not env.terminated:
                data["error"] = error
            if (error or phase == "release") and not (env.terminated or env.truncated):
                data["status"] = "needs_continuation"
                data["recovery"] = {
                    "target_xyz": target.tolist(),
                    "target_quat": rotation.as_quat().tolist(),
                    "gripper_command": -1 if phase in ("approach", "release") else 1,
                    "observed_travel_m": travel_confirmed,
                }
            return ToolResult(data=data)

        if low_grasp is not None:
            diagonal = grasp + 0.032 * axis + 0.035 * up
            side_waypoints = (
                ("side_align", diagonal, 0.012),
                ("side_contact", grasp, 0.012),
            )
            error, stage, target = self._pull_approach(
                ready, rotation, side_waypoints, moves, orientation_stage="side_orient"
            )
            if error and stage == "side_orient":
                ready = ready + 0.055 * up
                error, stage, target = self._pull_approach(
                    ready,
                    rotation,
                    side_waypoints,
                    moves,
                    orientation_stage="raised_side_orient",
                )
        else:
            error, stage, target = self._pull_approach(
                ready,
                rotation,
                (
                    ("lower", lowered, 0.008),
                    ("pregrasp", pregrasp, 0.008),
                    ("contact", grasp, 0.008),
                ),
                moves,
            )
        if error and stage == "lower" and moves[-1]["final_dist_m"] > 0.025:
            stage = "retreat"
            retreat_tgt = np.asarray(env.raw_obs()["robot0_eef_pos"]).copy()
            retreat_tgt[2] = ready[2]
            target = retreat_tgt
            move = primitives.move_to(
                xyz=retreat_tgt.tolist(),
                gripper=-1,
                tol=0.012,
                step_clip=0.010,
                max_steps=80,
            ).data
            moves.append({"stage": stage, **move})
            if env.terminated or env.truncated:
                return outcome()
            if move["final_dist_m"] > 0.015:
                return outcome("Could not retreat to the clearance height")
            rotation = (
                Rotation.from_rotvec(np.deg2rad(15) * lateral)
                * rotation
                * Rotation.from_euler("z", np.pi)
            )
            stage, target = "reorient", ready
            observed = Rotation.from_quat(env.raw_obs()["robot0_eef_quat"])
            half = Rotation.from_rotvec((rotation * observed.inv()).as_rotvec() * 0.5)
            move = primitives.move_pose(
                xyz=ready.tolist(),
                target_quat=(half * observed).as_quat().tolist(),
                gripper=-1,
                tol=0.008,
                ori_tol=0.10,
                max_steps=120,
            ).data
            moves.append({"stage": stage, **move})
            if env.terminated or env.truncated:
                return outcome()
            if move["final_dist_m"] > 0.012 or move["final_rotation_error_rad"] > 0.15:
                return outcome("Intermediate wrist orientation did not converge")
            grasp = geometry.handle - min(0.006, geometry.protrusion * 0.25) * axis
            grasp += 0.005 * up
            diagonal = grasp + 0.032 * axis + 0.035 * up
            error, stage, target = self._pull_approach(
                ready,
                rotation,
                (
                    ("tilted_align", diagonal, 0.012),
                    ("tilted_contact", grasp, 0.016),
                ),
                moves,
                orientation_stage="tilted_orient",
            )
        if env.terminated or env.truncated:
            return outcome()
        if error:
            return outcome(error)

        phase = "grasp"
        stage = "close"
        primitives.set_gripper(gripper=1, steps=15)
        if env.terminated or env.truncated:
            return outcome()
        aperture = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
        if not 0.006 <= aperture <= 0.060:
            return outcome(
                "Finger separation does not indicate a held handle", aperture_m=aperture
            )

        phase = "pull"
        stage = "translate"
        stops = _linear_stops(0.045, 0.06, PANDA_SPEC.max_linear_reach_m, travel_m)
        recovered_stall = False
        for step_idx, travel in enumerate(stops):
            target = grasp + travel * axis
            move = primitives.move_to(
                xyz=target.tolist(),
                gripper=1,
                tol=PANDA_SPEC.pos_tol_fine_m + 0.002,
                step_clip=PANDA_SPEC.step_clip_fine_m,
                max_steps=90,
            ).data
            moves.append({"stage": stage, **move})
            if env.terminated or env.truncated:
                return outcome()
            aperture = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
            if move["final_dist_m"] > 0.012 or aperture < 0.006:
                if (
                    travel_m is None
                    and step_idx > 0
                    and travel_confirmed >= 0.035
                    and aperture >= 0.006
                ):
                    break
                if (
                    step_idx == 0
                    and not recovered_stall
                    and move["final_dist_m"] > 0.012
                    and aperture >= 0.006
                ):
                    recovered_stall = True
                    primitives.release(max_steps=10)
                    if env.terminated or env.truncated:
                        return outcome()
                    grasp = grasp + 0.008 * axis
                    backoff = primitives.move_to(
                        xyz=grasp.tolist(),
                        gripper=-1,
                        tol=PANDA_SPEC.pos_tol_fine_m,
                        step_clip=PANDA_SPEC.step_clip_fine_m,
                        max_steps=50,
                    ).data
                    moves.append({"stage": "recenter", **backoff})
                    if env.terminated or env.truncated:
                        return outcome()
                    primitives.set_gripper(gripper=1, steps=15)
                    if env.terminated or env.truncated:
                        return outcome()
                    aperture = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
                    if aperture >= 0.006:
                        target = grasp + travel * axis
                        move = primitives.move_to(
                            xyz=target.tolist(),
                            gripper=1,
                            tol=PANDA_SPEC.pos_tol_fine_m + 0.002,
                            step_clip=PANDA_SPEC.step_clip_fine_m,
                            max_steps=90,
                        ).data
                        moves.append({"stage": stage, **move})
                        if env.terminated or env.truncated:
                            return outcome()
                        aperture = float(
                            np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum()
                        )
                if move["final_dist_m"] > 0.012 or aperture < 0.006:
                    return outcome(
                        "Grip lost or pull stalled",
                        target_travel_m=float(travel),
                        aperture_m=aperture,
                        final_dist_m=float(move["final_dist_m"]),
                    )
            achieved_m = float((np.asarray(move["final_eef_pos"]) - grasp) @ axis)
            measured_disp = self._front_displacement(geometry, achieved_m, front_bands)
            if measured_disp is None:
                if travel_m is None and step_idx > 0:
                    break
                return outcome(
                    "Depth does not confirm that the front moved with the grip",
                    travel_m=float(travel),
                )
            if (
                travel_m is None
                and step_idx > 0
                and measured_disp - travel_confirmed < 0.010
            ):
                travel_confirmed = measured_disp
                break
            travel_confirmed = measured_disp

        phase = "release"
        stage = "open"
        primitives.release(max_steps=15)
        self._retract_after_pull(axis, up)
        return outcome(travel_m=travel_m, observed_travel_m=travel_confirmed)

    def _front_displacement(
        self, geometry: PullGeometry, achieved_m: float, front_bands: dict[float, float]
    ) -> float | None:
        world, calibration = self._primitives.camera_world_map("agentview", 512)
        measured = front_band_shifts(world, geometry, achieved_m)
        shifts = [
            shift - front_bands[level]
            for level, shift in measured.items()
            if level in front_bands and shift - front_bands[level] >= 0.012
        ]
        if len(shifts) == 2:
            return (
                float(np.mean(shifts)) if abs(shifts[0] - shifts[1]) <= 0.008 else None
            )
        if len(front_bands) == 2 and not shifts:
            return None
        expected = geometry.surface + achieved_m * geometry.axis
        extrinsic = np.asarray(calibration["extrinsic_cam2world"])
        camera = extrinsic[:3, :3].T @ (expected - extrinsic[:3, 3])
        projection = np.asarray(calibration["intrinsic_K"]) @ camera
        if camera[2] <= 0:
            return None
        col, row = np.rint(projection[:2] / projection[2]).astype(int)
        if not (0 <= row < world.shape[0] and 0 <= col < world.shape[1]):
            return None
        patch = finite_points(world_patch(world, [row, col], 18))
        delta = patch - geometry.surface
        distance = delta @ geometry.axis
        lateral = delta - distance[:, None] * geometry.axis
        in_window = (np.linalg.norm(lateral, axis=1) < 0.030) & (
            abs(distance - achieved_m) < 0.012
        )
        nearby = distance[in_window]
        if len(nearby) < 20:
            return None
        observed = float(np.median(nearby))
        on_plane = in_window & (abs(distance - observed) < 0.007)
        support = lateral[on_plane]
        tangent = np.cross(geometry.axis, [0, 0, 1])
        if (
            len(support) < 12
            or observed < 0.012
            or (shifts and abs(observed - shifts[0]) > 0.008)
            or np.ptp(support @ tangent) < 0.012
            or np.ptp(support[:, 2]) < 0.008
        ):
            return None
        return observed

    @tool(name="close_panel")
    def close_panel(
        self,
        observation: RGBDFrameRef,
        panel: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
        | None = None,
        panel_point: Annotated[list[int], Field(min_length=2, max_length=2)]
        | None = None,
        face_point: Annotated[list[int], Field(min_length=2, max_length=2)]
        | None = None,
        travel_m: Annotated[float, Field(ge=0.04, le=0.35)] | None = None,
    ) -> ToolResult:
        """Close a visible sliding panel or drawer by pushing its front face inward.

        Args:
            observation: Current calibrated agentview RGB-D frame reference.
            panel: Describe the sliding front when using Molmo.
            panel_point: Confirmed [row, col] on the sliding front or handle.
            face_point: Optional [row, col] on the flat front face if ambiguous.
            travel_m: Optional inward push upper bound in metres (omit for closed-loop stop).
        """
        world = self._current_world(observation)
        if isinstance(world, ToolResult):
            return world
        if self._grounder is not None and panel is not None:
            suffix = "_high" if observation.resolution == "high" else ""
            image = self._state.load_bytes(
                f"agentview{suffix}.png", step=observation.step
            )
            try:
                grounded = self._grounder.ground(image, panel)
            except (RpcError, TimeoutError) as exc:
                return error_result("localize", f"Panel localization failed: {exc}")
            height, width = world.shape[:2]
            if (
                not grounded.found
                or grounded.point_xy is None
                or grounded.image_size != (width, height)
                or not np.isfinite(grounded.point_xy).all()
            ):
                return error_result(
                    "localize",
                    "Confirm the panel on this frame and retry with panel_point alone",
                )
            col, row = map(round, grounded.point_xy)
            panel_point = [row, col]
        elif panel_point is None:
            return error_result(
                "localize",
                "Provide panel_point=[row, col] when Molmo is unavailable"
                if self._grounder is None
                else "Provide panel or panel_point=[row, col]",
            )
        return self._close_from_pixels(world, panel_point, face_point, travel_m)

    def _close_from_pixels(
        self,
        world: np.ndarray,
        panel_point: list[int],
        face_point: list[int] | None,
        travel_m: float | None,
    ) -> ToolResult:
        env = self._primitives.env
        eef_pos = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
        cam_pos = eef_pos
        try:
            meta = self._state.load(
                "agentview_metadata.json", step=self._state.latest_step
            )
            cam_pos = np.asarray(meta["extrinsic_cam2world"], dtype=float)[:3, 3]
        except Exception:
            pass

        geometry: PullGeometry | None = None
        try:
            geometry = measure_pull_geometry(
                world, panel_point, face_point, gripper=PANDA_SPEC
            )
        except ValueError:
            if face_point is None:
                nearby = nearby_handle_front(world, panel_point, gripper=PANDA_SPEC)
                if nearby is not None:
                    _, geometry = nearby
        if geometry is None:
            anchors = [panel_point] + ([face_point] if face_point is not None else [])
            ref_pts = finite_points(
                world_patch(world, panel_point, max(3, world.shape[0] // 80))
            )
            ref_xyz = np.median(ref_pts, axis=0) if len(ref_pts) else None
            fit = fit_vertical_plane(
                world, anchors, cam_pos, ref_xyz=ref_xyz, max_plane_dist=0.05
            )
            if fit is None and ref_xyz is not None:
                fit = fit_vertical_plane(
                    world,
                    anchors,
                    cam_pos,
                    ref_xyz=ref_xyz,
                    max_xy_dist=0.35,
                    max_plane_dist=0.05,
                )
            if fit is not None:
                surf, ax = fit
                use_ref = (
                    ref_xyz is not None
                    and float(ref_xyz[2])
                    >= float(surf[2]) - PANDA_SPEC.pos_tol_coarse_m
                    and abs(float((ref_xyz[:2] - surf[:2]) @ ax[:2])) <= 0.04
                )
                geometry = PullGeometry(surf, ref_xyz if use_ref else surf, ax, 0.0)
        if geometry is None:
            return error_result(
                "localize",
                "Could not fit vertical front plane at panel_point; click directly on "
                "the protruding bar handle (not the drawer top rim or interior), or "
                "segment(prompt='drawer handle') and pass "
                "panel_point=[int((y1+y2)/2), int((x1+x2)/2)].",
            )

        axis = geometry.axis.copy()
        cam_delta = cam_pos[:2] - geometry.surface[:2]
        cos_cam = float(cam_delta @ axis[:2]) / max(
            float(np.linalg.norm(cam_delta)), 1e-6
        )
        if (geometry.protrusion <= 0.005 and cos_cam < 0.0) or cos_cam < -0.25:
            axis = -axis
        up = np.array([0.0, 0.0, 1.0])
        yaw = float(np.arctan2(axis[1], axis[0]))

        anchor = geometry.surface.copy()
        anchor[2] = float(geometry.handle[2])
        z_low = float(anchor[2]) + PANDA_SPEC.finger_length_m
        z_high = z_low + PANDA_SPEC.wrist_clearance_height_m
        overhead_blocked = (
            max(
                overhead_obstacle_cells(
                    world,
                    (anchor[:2] - d * axis[:2]).tolist(),
                    z_low,
                    z_high,
                    PANDA_SPEC.palm_half_width_m,
                )
                for d in (0.06, 0.12, 0.18)
            )
            >= 4
        )
        if overhead_blocked:
            base_quat = top_down_quat(yaw, env.raw_obs()["robot0_eef_quat"])
            tilt_rot = Rotation.from_rotvec(np.deg2rad(38.0) * np.cross(up, axis))
            tilt_quat = (tilt_rot * Rotation.from_quat(base_quat)).as_quat().tolist()
            ready = (
                anchor
                + (PANDA_SPEC.palm_half_width_m + 0.03) * axis
                + PANDA_SPEC.carry_lift_m * up
            )
        else:
            tilt_quat = None
            ready = (
                anchor
                + (PANDA_SPEC.palm_half_width_m + 0.02) * axis
                + PANDA_SPEC.carry_lift_m * up
            )
        pre_contact = anchor + PANDA_SPEC.finger_length_m * axis
        front_bands = front_band_shifts(world, geometry, 0.0)

        moves: list[dict[str, Any]] = []
        self._primitives.set_gripper(gripper=1.0, steps=8)
        if env.terminated or env.truncated:
            return ToolResult(
                data={
                    "phase": "approach",
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        carry_z = max(float(eef_pos[2]), float(ready[2]))
        if carry_hops(self._primitives, eef_pos, ready[:2], carry_z, 1.0, None):
            return ToolResult(
                data={
                    "status": "succeeded" if env.terminated else "truncated",
                    "phase": "approach",
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        if tilt_quat is not None:
            move = self._primitives.move_pose(
                xyz=ready.tolist(),
                target_quat=tilt_quat,
                gripper=1.0,
                tol=0.012,
                ori_tol=PANDA_SPEC.ori_tol_rad,
                step_clip=PANDA_SPEC.step_clip_fast_m,
                max_steps=100,
            ).data
        else:
            move = move_pose_clear(
                self._primitives,
                ready,
                yaw,
                gripper=1.0,
                tol=0.012,
                ori_tol=0.10,
                step_clip=0.025,
                max_steps=100,
            )
        moves.append({"stage": "ready", **move})
        if env.terminated or env.truncated or move["final_dist_m"] > 0.025:
            return ToolResult(
                data={
                    "phase": "approach",
                    "stage": "ready",
                    "surface_normal": np.round(axis, 3).tolist(),
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                    **(
                        {}
                        if env.terminated
                        else {
                            "error": (
                                "Close approach did not converge; never run probe_depth "
                                "or back_project sweeps -- re-click directly on the open "
                                "drawer's bar handle (or call segment(prompt='drawer handle', "
                                "step=0) and convert box=[x1,y1,x2,y2] to "
                                "panel_point=[int((y1+y2)/2), int((x1+x2)/2)]) and re-call close_panel."
                            )
                        }
                    ),
                }
            )
        move = self._primitives.move_to(
            xyz=pre_contact.tolist(),
            gripper=1.0,
            tol=0.010,
            step_clip=0.015,
            max_steps=80,
        ).data
        moves.append({"stage": "align", **move})
        if env.terminated or env.truncated or move["final_dist_m"] > 0.025:
            return ToolResult(
                data={
                    "phase": "approach",
                    "stage": "align",
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                    **(
                        {}
                        if env.terminated
                        else {
                            "error": (
                                "Could not align in front of panel; never run probe_depth "
                                "or back_project sweeps -- re-click directly on the flat front face "
                                "adjacent to the handle or the center of the protruding bar handle and re-call close_panel."
                            )
                        }
                    ),
                }
            )

        observed_inward = 0.0
        prev_inward = 0.0
        close_steps = _linear_stops(0.06, 0.06, PANDA_SPEC.max_linear_reach_m, travel_m)
        for step_idx, travel in enumerate(close_steps):
            target = anchor - travel * axis
            move = self._primitives.move_to(
                xyz=target.tolist(),
                gripper=1.0,
                tol=PANDA_SPEC.pos_tol_fine_m + 0.002,
                step_clip=PANDA_SPEC.step_clip_fine_m,
                max_steps=90,
            ).data
            moves.append({"stage": "push", **move})
            if env.terminated or env.truncated:
                break
            expected_pos = float(
                (np.asarray(move["final_eef_pos"]) - geometry.surface) @ axis
            )
            inward_now = -expected_pos
            world_now, _ = self._primitives.camera_world_map("agentview", 512)
            measured = front_band_shifts(world_now, geometry, expected_pos)
            shifts = [
                front_bands[lvl] - s
                for lvl, s in measured.items()
                if lvl in front_bands and front_bands[lvl] - s >= 0.010
            ]
            if shifts:
                observed_inward = float(np.mean(shifts))
            step_progress = inward_now - prev_inward
            prev_inward = max(prev_inward, inward_now)
            if (move.get("stalled") and inward_now >= 0.04) or (
                travel_m is None and step_idx > 0 and step_progress < 0.010
            ):
                break

        if not (env.terminated or env.truncated):
            retreat = (
                np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
                + PANDA_SPEC.palm_half_width_m * axis
                + PANDA_SPEC.palm_half_width_m * up
            )
            self._primitives.move_to(
                xyz=retreat.tolist(),
                gripper=1.0,
                tol=PANDA_SPEC.pos_tol_coarse_m,
                step_clip=PANDA_SPEC.step_clip_fast_m,
                max_steps=50,
            )
            if tilt_quat is not None and not (env.terminated or env.truncated):
                move_pose_clear(
                    self._primitives,
                    retreat,
                    yaw,
                    gripper=1.0,
                    tol=PANDA_SPEC.pos_tol_coarse_m,
                    ori_tol=PANDA_SPEC.ori_tol_rad,
                    step_clip=PANDA_SPEC.step_clip_fast_m,
                    max_steps=60,
                )
            world_after, _ = self._primitives.camera_world_map("agentview", 512)
            measured_after = front_band_shifts(world_after, geometry, -prev_inward)
            shifts_after = [
                front_bands[lvl] - s
                for lvl, s in measured_after.items()
                if lvl in front_bands and front_bands[lvl] - s >= 0.010
            ]
            if shifts_after:
                observed_inward = max(observed_inward, float(np.mean(shifts_after)))
        if observed_inward < 0.010 and prev_inward >= 0.020:
            observed_inward = prev_inward
        return ToolResult(
            data={
                "status": "succeeded" if env.terminated else "needs_continuation",
                "phase": "close",
                "panel_point": panel_point,
                "observed_inward_m": round(observed_inward, 4),
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
            }
        )


def bind_pull(context: SkillContext) -> SkillBinding:
    """Bind the linear pull tool and describe its active localization inputs."""
    skill = LinearPullSkill(
        context.state, context.primitives, grounder=context.grounder
    )
    return bind_skill_tool(_SKILL_SPEC, skill.pull, context, tool_name="pull")


def bind_close_panel(context: SkillContext) -> SkillBinding:
    """Bind the close_panel skill to the current session's robot tools."""
    skill = LinearPullSkill(
        context.state, context.primitives, grounder=context.grounder
    )
    return bind_skill_tool(
        _SKILL_SPEC, skill.close_panel, context, tool_name="close_panel"
    )
