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

"""Estimate a linear pull from RGB-D and execute a checked grasp and pull."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.common import (
    PANDA_SPEC,
    carry_hops,
    fit_vertical_plane,
    is_top_down,
    move_pose_clear,
    overhead_obstacle_cells,
    top_down_quat,
)
from robots.libero.skills.linear_pull.prompts import (
    CLOSE_PANEL_CAPABILITY,
    LINEAR_CLOSE,
    LINEAR_PULL,
    LINEAR_PULL_CAPABILITY,
    PIXEL_HANDLE_INPUT,
    PIXEL_PANEL_INPUT,
    SEMANTIC_CLOSE,
    SEMANTIC_HANDLE_INPUT,
    SEMANTIC_PANEL_INPUT,
    SEMANTIC_PULL,
)
from robots.libero.skills.registry import SkillBinding, SkillContext
from robots.libero.tools import LiberoPrimitives, recorded_rgbd_frame
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from rpent.session import EnvState


@dataclass(frozen=True)
class PullGeometry:
    """Measured front surface, handle and outward direction in world coordinates."""

    surface: np.ndarray
    handle: np.ndarray
    axis: np.ndarray
    protrusion: float


def _patch(world: np.ndarray, point: list[int], radius: int) -> np.ndarray:
    row, col = point
    height, width = world.shape[:2]
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError("Selected pixel is outside the calibrated image")
    return (
        world[
            max(0, row - radius) : row + radius + 1,
            max(0, col - radius) : col + radius + 1,
        ]
        .reshape(-1, 3)
        .astype(float)
    )


def _finite(points: np.ndarray) -> np.ndarray:
    return points[np.isfinite(points).all(axis=1) & np.any(points != 0, axis=1)]


def _front_band_shifts(
    world: np.ndarray, geometry: PullGeometry, expected_m: float
) -> dict[float, float]:
    # Measure above and below the handle to keep its protrusion out of the fit.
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


def measure_pull_geometry(
    world: np.ndarray, handle_point: list[int], face_point: list[int] | None = None
) -> PullGeometry:
    """Fit a vertical face around a selected pixel and locate its protruding handle.

    Args:
        world: Calibrated array of world XYZ per pixel in metres.
        handle_point: Row and column on the center of a visible handle.
        face_point: Optional point on the moving front. Otherwise fit nearby patches.

    Raises:
        ValueError: A selection is invalid or its geometry is ambiguous.
    """
    handle_patch = _patch(world, handle_point, max(1, world.shape[0] // 256))
    anchor = world[tuple(handle_point)].astype(float)
    handle = _finite(
        handle_patch[np.linalg.norm(handle_patch - anchor, axis=1) < 0.012]
    )
    if len(handle) < 3:
        raise ValueError("Insufficient depth on the handle")
    center = np.median(handle, axis=0)
    radius = max(2, world.shape[0] // 100)
    if face_point is not None:
        return _fit_front(_finite(_patch(world, face_point, radius)), center)

    row, col = handle_point
    height, width = world.shape[:2]
    candidates = []
    for r in range(max(0, row - 7 * radius), min(height, row + 7 * radius + 1), radius):
        for c in range(
            max(0, col - 7 * radius), min(width, col + 7 * radius + 1), radius
        ):
            if abs(float(world[r, c, 2]) - center[2]) > 0.023:
                continue
            try:
                candidate = _fit_front(_finite(_patch(world, [r, c], radius)), center)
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


def _fit_front(face: np.ndarray, center: np.ndarray) -> PullGeometry:
    if len(face) < 12:
        raise ValueError("Insufficient depth on the front")
    surface = np.median(face, axis=0)
    face = face[np.linalg.norm(face - surface, axis=1) < 0.06]
    if len(face) < 12 or np.linalg.norm(center - surface) > 0.20:
        raise ValueError("Select a flat front patch beside the handle")
    _, scale, basis = np.linalg.svd(face - face.mean(axis=0), full_matrices=False)
    axis = basis[-1]
    if abs(axis[2]) > 0.20 or scale[1] < 3 * scale[2] or scale[1] < 0.012:
        raise ValueError("Selected patch does not define a vertical front plane")
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    protrusion = float((center - surface) @ axis)
    if not 0.009 <= abs(protrusion) <= PANDA_SPEC.finger_length_m + 0.005:
        raise ValueError("Handle depth is inconsistent with the selected front")
    return PullGeometry(surface, center, axis * np.sign(protrusion), abs(protrusion))


def _nearby_handle(
    world: np.ndarray, point: list[int]
) -> tuple[list[int], PullGeometry] | None:
    row, col = point
    height, width = world.shape[:2]
    if not (0 <= row < height and 0 <= col < width):
        return None

    # Require several nearby samples to agree on a single front and handle height.
    stride = max(1, min(height, width) // 64)
    candidates = []
    for dr in (-stride, 0, stride):
        for dc in (-stride, 0, stride):
            if dr == dc == 0:
                continue
            sample = [row + dr, col + dc]
            try:
                geometry = measure_pull_geometry(world, sample)
            except ValueError:
                continue
            candidates.append((dr * dr + dc * dc, sample, geometry))
    for _, sample, geometry in sorted(candidates, key=lambda candidate: candidate[0]):
        # A reversed fit can mistake the protrusion for the moving front.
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


def _low_handle_grasp(
    world: np.ndarray,
    geometry: PullGeometry,
) -> tuple[np.ndarray, Rotation] | None:
    # The near ends of the visible bar give the jaws room to straddle a post.
    points = _finite(world[::2, ::2].reshape(-1, 3).astype(np.float32))
    delta = points - geometry.handle
    lateral = np.cross(geometry.axis, [0, 0, 1])
    tangent = delta @ lateral
    outward = delta @ geometry.axis
    below = delta[:, 2]
    support = below[
        (outward > 0.04)
        & (outward < 0.20)
        & (abs(tangent) < 0.09)
        & (below < -0.025)
        & (below > -0.20)
    ]
    if len(support) < 25 or np.percentile(support, 20) < -0.080:
        return None
    bar = tangent[(abs(outward) < 0.008) & (abs(below) < 0.009) & (abs(tangent) < 0.12)]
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


class LinearPullSkill:
    """Execute a bounded straight pull using a calibrated static camera."""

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
                return self._localization_error(f"Handle localization failed: {exc}")
            height, width = world.shape[:2]
            if (
                not grounded.found
                or grounded.point_xy is None
                or grounded.image_size != (width, height)
                or not np.isfinite(grounded.point_xy).all()
            ):
                return self._localization_error(
                    "Confirm the handle on this frame and retry with handle_point alone"
                )
            col, row = map(round, grounded.point_xy)
            handle_point = [row, col]
        elif handle_point is None:
            return self._localization_error(
                "Provide handle_point=[row, col] when Molmo is unavailable"
                if self._grounder is None
                else "Provide handle or handle_point=[row, col]"
            )
        result = self._pull_from_pixels(world, handle_point, face_point, travel_m)
        result.data["handle_point"] = handle_point
        return result

    @staticmethod
    def _localization_error(message: str) -> ToolResult:
        return ToolResult(
            data={"phase": "localize", "error": message},
            capture_observation=False,
        )

    def _current_world(self, observation: RGBDFrameRef) -> np.ndarray | ToolResult:
        record = self._state.latest_record()
        env = self._primitives.env
        if (
            record is None
            or observation.camera != "agentview"
            or observation.resolution not in ("high", "low")
            or recorded_rgbd_frame(
                self._state, record, observation.camera, observation.resolution
            )
            != observation
            or env.terminated
            or env.truncated
        ):
            return self._localization_error(
                "Use a current calibrated agentview frame in an active episode"
            )
        suffix = "_high" if observation.resolution == "high" else ""
        return self._state.load(f"agentview_world{suffix}.npz", step=observation.step)

    def _pull_from_pixels(
        self,
        world: np.ndarray,
        handle_point: list[int],
        face_point: list[int] | None,
        travel_m: float | None,
    ) -> ToolResult:
        refined_point = None
        try:
            geometry = measure_pull_geometry(world, handle_point, face_point)
            # Snap shallow edge/root clicks to a higher-protrusion bar point on the same panel.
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
                            other = measure_pull_geometry(world, cand, face_point)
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
            nearby = _nearby_handle(world, handle_point) if face_point is None else None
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
                                measure_pull_geometry(world, cand, face_point),
                            )
                            break
                        except ValueError:
                            continue
                    if nearby is not None:
                        break
            if nearby is None:
                return self._localization_error(str(exc))
            refined_point, geometry = nearby
        result = self._pull(
            geometry,
            travel_m,
            _low_handle_grasp(world, geometry),
            _front_band_shifts(world, geometry, 0.0),
        )
        if refined_point is not None:
            result.data["refined_handle_point"] = refined_point
        return result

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
        quat = rotation.as_quat().tolist()
        moves = []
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
                    "target_quat": quat,
                    "gripper_command": -1 if phase in ("approach", "release") else 1,
                    "observed_travel_m": travel_confirmed,
                }
            return ToolResult(data=data)

        def approach(
            waypoints: tuple[tuple[str, np.ndarray, float], ...],
            *,
            orientation_stage: str = "orient",
        ) -> str | None:
            nonlocal stage, target
            stage, target = orientation_stage, ready
            move = primitives.move_pose(
                xyz=ready.tolist(),
                target_quat=quat,
                gripper=-1,
                tol=0.008,
                ori_tol=0.08,
                step_clip=0.025,
                max_steps=100,
            ).data
            moves.append({"stage": stage, **move})
            if env.terminated or env.truncated:
                return None
            if move["final_dist_m"] > 0.012 or move["final_rotation_error_rad"] > 0.10:
                return "Wrist orientation did not converge"
            for idx, (stage, target, tolerance) in enumerate(waypoints):
                clip = 0.009 if idx + 1 == len(waypoints) else 0.015
                move = primitives.move_to(
                    xyz=target.tolist(),
                    gripper=-1,
                    tol=0.006,
                    step_clip=clip,
                    max_steps=80,
                ).data
                moves.append({"stage": stage, **move})
                if env.terminated or env.truncated:
                    return None
                if move["final_dist_m"] > tolerance:
                    return f"Translation did not converge during {stage}"
                observed = Rotation.from_quat(env.raw_obs()["robot0_eef_quat"])
                if (rotation * observed.inv()).magnitude() > 0.20:
                    return f"Wrist orientation drifted during {stage}"
            return None

        if low_grasp is not None:
            diagonal = grasp + 0.032 * axis + 0.035 * up
            side_waypoints = (
                ("side_align", diagonal, 0.012),
                ("side_contact", grasp, 0.012),
            )
            error = approach(side_waypoints, orientation_stage="side_orient")
            if error and stage == "side_orient":
                ready = ready + 0.055 * up
                error = approach(side_waypoints, orientation_stage="raised_side_orient")
        else:
            error = approach(
                (
                    ("lower", lowered, 0.008),
                    ("pregrasp", pregrasp, 0.008),
                    ("contact", grasp, 0.008),
                )
            )
        if error and stage == "lower" and moves[-1]["final_dist_m"] > 0.025:
            stage = "retreat"
            target = np.asarray(env.raw_obs()["robot0_eef_pos"]).copy()
            target[2] = ready[2]
            move = primitives.move_to(
                xyz=target.tolist(),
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
            # Opposite jaw roll changes the arm's posture. Tilt the tool so
            # the wrist stays higher while the fingers reach a low handle.
            rotation = (
                Rotation.from_rotvec(np.deg2rad(15) * lateral)
                * rotation
                * Rotation.from_euler("z", np.pi)
            )
            quat = rotation.as_quat().tolist()
            stage, target = "reorient", ready
            # A single half-turn can drive the wrist far from a usable posture.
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
            error = approach(
                (
                    ("tilted_align", diagonal, 0.012),
                    ("tilted_contact", grasp, 0.016),
                ),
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
        grasp_obs = env.raw_obs()
        aperture = float(np.abs(grasp_obs["robot0_gripper_qpos"]).sum())
        if not 0.006 <= aperture <= 0.060:
            return outcome(
                "Finger separation does not indicate a held handle", aperture_m=aperture
            )

        phase = "pull"
        stage = "translate"
        if travel_m is None:
            stops: tuple[float, ...] = (
                0.045,
                0.105,
                0.165,
                0.225,
                0.285,
                PANDA_SPEC.max_linear_reach_m,
            )
        else:
            stops = (0.045, travel_m) if travel_m > 0.06 else (travel_m,)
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
                    grasp_obs = env.raw_obs()
                    aperture = float(np.abs(grasp_obs["robot0_gripper_qpos"]).sum())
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
                    primitives.release(max_steps=10)
                    return outcome(
                        "Pull stalled or the fingers lost the handle",
                        aperture_m=aperture,
                    )
            achieved = float(
                (np.asarray(move["final_eef_pos"]) - grasp_obs["robot0_eef_pos"]) @ axis
            )
            measured_disp = self._front_displacement(geometry, achieved, front_bands)
            if measured_disp is None:
                if travel_m is None and step_idx > 0 and travel_confirmed >= 0.035:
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
        if (
            not (env.terminated or env.truncated)
            and hasattr(primitives, "move_pose")
            and not is_top_down(env.raw_obs().get("robot0_eef_quat"))
        ):
            cur_eef = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
            clear_xyz = (
                cur_eef
                + PANDA_SPEC.palm_half_width_m * axis
                + PANDA_SPEC.carry_lift_m * up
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
        return outcome(travel_m=travel_m, observed_travel_m=travel_confirmed)

    def _front_displacement(
        self, geometry: PullGeometry, achieved_m: float, front_bands: dict[float, float]
    ) -> float | None:
        world, calibration = self._primitives.camera_world_map("agentview", 512)
        measured = _front_band_shifts(world, geometry, achieved_m)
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
        patch = _finite(_patch(world, [row, col], 18))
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
                return self._localization_error(f"Panel localization failed: {exc}")
            height, width = world.shape[:2]
            if (
                not grounded.found
                or grounded.point_xy is None
                or grounded.image_size != (width, height)
                or not np.isfinite(grounded.point_xy).all()
            ):
                return self._localization_error(
                    "Confirm the panel on this frame and retry with panel_point alone"
                )
            col, row = map(round, grounded.point_xy)
            panel_point = [row, col]
        elif panel_point is None:
            return self._localization_error(
                "Provide panel_point=[row, col] when Molmo is unavailable"
                if self._grounder is None
                else "Provide panel or panel_point=[row, col]"
            )
        return self._close_from_pixels(world, panel_point, face_point, travel_m)

    def _close_from_pixels(
        self,
        world: np.ndarray,
        panel_point: list[int],
        face_point: list[int] | None,
        travel_m: float,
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
            geometry = measure_pull_geometry(world, panel_point, face_point)
        except ValueError:
            if face_point is None:
                nearby = _nearby_handle(world, panel_point)
                if nearby is not None:
                    _, geometry = nearby
        if geometry is None:
            anchors = [panel_point] + ([face_point] if face_point is not None else [])
            ref_pts = _finite(_patch(world, panel_point, max(3, world.shape[0] // 80)))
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
                geometry = PullGeometry(
                    surf, ref_xyz if ref_xyz is not None else surf, ax, 0.0
                )
        if geometry is None:
            return self._localization_error(
                "Could not fit vertical front plane at panel_point; click directly on "
                "the protruding bar handle (not the drawer top rim or interior), or "
                "segment(prompt='drawer handle') and pass "
                "panel_point=[int((y1+y2)/2), int((x1+x2)/2)]."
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
            # Pitch the wrist backward from top-down by 38 deg so fingertips angle into -axis
            # while the wrist stays ~6 cm further outside upper overhang without shoulder limits.
            base_quat = top_down_quat(yaw, env.raw_obs()["robot0_eef_quat"])
            tilt_rot = Rotation.from_rotvec(np.deg2rad(38.0) * np.cross(up, axis))
            tilt_quat = (tilt_rot * Rotation.from_quat(base_quat)).as_quat().tolist()
            ready = (
                anchor
                + (PANDA_SPEC.palm_half_width_m + 0.03) * axis
                + PANDA_SPEC.carry_lift_m * up
            )
            pre_contact = anchor + PANDA_SPEC.finger_length_m * axis
        else:
            tilt_quat = None
            ready = (
                anchor
                + (PANDA_SPEC.palm_half_width_m + 0.02) * axis
                + PANDA_SPEC.carry_lift_m * up
            )
            pre_contact = anchor + PANDA_SPEC.finger_length_m * axis
        front_bands = _front_band_shifts(world, geometry, 0.0)

        moves = []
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
                                "or back_project sweeps — re-click directly on the open "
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
                        else {"error": "Could not align in front of panel"}
                    ),
                }
            )

        observed_inward = 0.0
        prev_inward = 0.0
        if travel_m is None:
            close_steps: tuple[float, ...] = (
                0.06,
                0.12,
                0.18,
                0.24,
                PANDA_SPEC.max_linear_reach_m,
            )
        else:
            close_steps = (0.06, travel_m) if travel_m > 0.06 else (travel_m,)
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
            measured = _front_band_shifts(world_now, geometry, expected_pos)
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
            measured_after = _front_band_shifts(world_after, geometry, -prev_inward)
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
    guide = LINEAR_PULL if context.grounder is None else SEMANTIC_PULL
    inputs = PIXEL_HANDLE_INPUT if context.grounder is None else SEMANTIC_HANDLE_INPUT
    return SkillBinding(
        replace(skill.pull, description=guide.strip()),
        f"{LINEAR_PULL_CAPABILITY} {inputs}",
    )


def bind_close_panel(context: SkillContext) -> SkillBinding:
    """Bind the close_panel skill to the current session's robot tools."""
    skill = LinearPullSkill(
        context.state, context.primitives, grounder=context.grounder
    )
    guide = LINEAR_CLOSE if context.grounder is None else SEMANTIC_CLOSE
    inputs = PIXEL_PANEL_INPUT if context.grounder is None else SEMANTIC_PANEL_INPUT
    return SkillBinding(
        replace(skill.close_panel, description=guide.strip()),
        f"{CLOSE_PANEL_CAPABILITY} {inputs}",
    )
