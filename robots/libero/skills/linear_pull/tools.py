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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.tools import LiberoPrimitives, recorded_rgbd_frame
from rpent.tools import ToolResult, tool

if TYPE_CHECKING:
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


def measure_pull_geometry(
    world: np.ndarray, handle_point: list[int], face_point: list[int]
) -> PullGeometry:
    """Fit a vertical face around a selected pixel and locate its protruding handle.

    Args:
        world: Calibrated array of world XYZ per pixel in metres.
        handle_point: Row and column on the center of a visible handle.
        face_point: Row and column on the same moving front, beside the handle.

    Raises:
        ValueError: A selection is invalid or its geometry is ambiguous.
    """
    face = _finite(_patch(world, face_point, max(2, world.shape[0] // 100)))
    handle_patch = _patch(world, handle_point, max(1, world.shape[0] // 256))
    anchor = world[tuple(handle_point)].astype(float)
    handle = _finite(
        handle_patch[np.linalg.norm(handle_patch - anchor, axis=1) < 0.012]
    )
    if len(face) < 12 or len(handle) < 3:
        raise ValueError("Insufficient depth on the front or handle")
    surface = np.median(face, axis=0)
    center = np.median(handle, axis=0)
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
    if not 0.009 <= abs(protrusion) <= 0.075:
        raise ValueError("Handle depth is inconsistent with the selected front")
    return PullGeometry(surface, center, axis * np.sign(protrusion), abs(protrusion))


class LinearPullSkill:
    """Execute a bounded straight pull using a calibrated static camera."""

    def __init__(self, state: EnvState, primitives: LiberoPrimitives) -> None:
        self._state = state
        self._primitives = primitives

    @tool(name="pull_from_image")
    def pull_from_image(
        self,
        observation: RGBDFrameRef,
        handle_point: Annotated[list[int], Field(min_length=2, max_length=2)],
        face_point: Annotated[list[int], Field(min_length=2, max_length=2)],
        travel_m: Annotated[float, Field(ge=0.035, le=0.22)] = 0.18,
    ) -> ToolResult:
        """Grasp a visible horizontal bar on a sliding front and pull it outward.

        Args:
            observation: Current calibrated agentview RGB-D frame reference.
            handle_point: [row, col] centered on the exposed handle bar.
            face_point: [row, col] on the same moving front, beside the bar.
            travel_m: Upper bound on the pull distance in metres.
        """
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
            return ToolResult(
                data={
                    "phase": "localize",
                    "error": "Use a current calibrated agentview frame in an active episode",
                },
                capture_observation=False,
            )
        suffix = "_high" if observation.resolution == "high" else ""
        world = self._state.load(f"agentview_world{suffix}.npz", step=observation.step)
        try:
            geometry = measure_pull_geometry(world, handle_point, face_point)
        except ValueError as exc:
            return ToolResult(
                data={"phase": "localize", "error": str(exc)},
                capture_observation=False,
            )
        return self._pull(geometry, travel_m)

    def _pull(self, geometry: PullGeometry, travel_m: float) -> ToolResult:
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
        quat = (
            min(poses, key=lambda pose: (pose * current_rotation.inv()).magnitude())
            .as_quat()
            .tolist()
        )
        grasp = geometry.handle - min(0.018, geometry.protrusion * 0.55) * axis
        pregrasp = geometry.handle + 0.065 * axis
        ready = pregrasp + 0.07 * up
        moves = []
        phase = "approach"

        def outcome(error: str | None = None, **details: float) -> ToolResult:
            data = {
                "phase": phase,
                "handle_xyz": geometry.handle.tolist(),
                "pull_axis": axis.tolist(),
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
                **details,
            }
            if error and not env.terminated:
                data["error"] = error
            return ToolResult(data=data)

        for target in (ready, pregrasp, grasp):
            move = primitives.move_pose(
                xyz=target.tolist(),
                target_quat=quat,
                gripper=-1,
                tol=0.006,
                ori_tol=0.12,
                step_clip=0.018,
                max_steps=120,
            ).data
            moves.append(move)
            if env.terminated or env.truncated:
                return outcome()
            if move["final_dist_m"] > 0.008 or move["final_rotation_error_rad"] > 0.20:
                return outcome("Pregrasp pose did not converge")

        phase = "grasp"
        primitives.set_gripper(gripper=1, steps=15)
        if env.terminated or env.truncated:
            return outcome()
        aperture = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
        if not 0.006 <= aperture <= 0.060:
            return outcome(
                "Finger separation does not indicate a held handle", aperture_m=aperture
            )

        phase = "pull"
        for travel in np.linspace(0.035, travel_m, num=4):
            target = grasp + travel * axis
            move = primitives.move_to(
                xyz=target.tolist(),
                gripper=1,
                tol=0.006,
                step_clip=0.008,
                max_steps=90,
            ).data
            moves.append(move)
            if env.terminated or env.truncated:
                return outcome()
            aperture = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
            if move["final_dist_m"] > 0.012 or aperture < 0.006:
                return outcome(
                    "Pull stalled or the fingers lost the handle", aperture_m=aperture
                )
            displacement = self._front_displacement(geometry, travel)
            if displacement is None:
                return outcome(
                    "Depth does not confirm that the front moved with the grip",
                    travel_m=float(travel),
                )
        phase = "release"
        primitives.release(max_steps=15)
        return outcome(travel_m=travel_m, observed_travel_m=displacement)

    def _front_displacement(
        self, geometry: PullGeometry, travel_m: float
    ) -> float | None:
        world, calibration = self._primitives.camera_world_map("agentview", 512)
        expected = geometry.surface + travel_m * geometry.axis
        extrinsic = np.asarray(calibration["extrinsic_cam2world"])
        camera = extrinsic[:3, :3].T @ (expected - extrinsic[:3, 3])
        projection = np.asarray(calibration["intrinsic_K"]) @ camera
        col, row = np.rint(projection[:2] / projection[2]).astype(int)
        if camera[2] <= 0 or not (
            0 <= row < world.shape[0] and 0 <= col < world.shape[1]
        ):
            return None
        patch = _finite(_patch(world, [row, col], 18))
        delta = patch - geometry.surface
        distance = delta @ geometry.axis
        lateral = delta - distance[:, None] * geometry.axis
        in_window = (np.linalg.norm(lateral, axis=1) < 0.030) & (
            abs(distance - travel_m) < 0.019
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
            or np.ptp(support @ tangent) < 0.012
            or np.ptp(support[:, 2]) < 0.008
        ):
            return None
        return observed
