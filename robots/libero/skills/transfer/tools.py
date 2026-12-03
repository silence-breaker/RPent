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

"""Composed tabletop transfer tools over recorded LIBERO observations."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from io import BytesIO
from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field

from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero import tools as libero_tools
from robots.libero.skills.common import (
    PANDA_SPEC,
    is_top_down,
    move_pose_clear,
    overhead_obstacle_cells,
)
from robots.libero.skills.registry import SkillBinding, SkillContext
from robots.libero.skills.transfer.prompts import (
    PIXEL_TRANSFER_INPUT,
    SEMANTIC_TRANSFER,
    SEMANTIC_TRANSFER_INPUT,
    TRANSFER_CAPABILITY,
    TRANSFER_SKILL,
)
from rpent.tools import ToolResult, tool
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from rpent.session import EnvState


def _prefer_text_over_occluded_point(
    target_point: list[int],
    point_res: ToolResult,
    text_res: ToolResult,
) -> bool:
    """Return True when text segmentation finds the clicked target behind an occluder."""
    text_measure = text_res.data.get("measurement") or {}
    if (
        text_res.is_error
        or "xyz" not in text_measure
        or float(text_res.data.get("score") or 0.0) < 0.45
    ):
        return False
    box = text_res.data.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    x1, y1, x2, y2 = (float(v) for v in box)
    row, col = float(target_point[0]), float(target_point[1])
    margin = max(12.0, 0.15 * max(x2 - x1, y2 - y1))
    if not (x1 - margin <= col <= x2 + margin and y1 - margin <= row <= y2 + margin):
        return False
    point_measure = point_res.data.get("measurement") or {}
    if point_res.is_error or "xyz" not in point_measure:
        return True
    if abs(float(point_measure["xyz"][2]) - float(text_measure["xyz"][2])) > 0.04:
        return True
    point_xyz = point_res.data.get("world_xyz")
    text_xyz = text_res.data.get("world_xyz")
    if point_xyz is None or text_xyz is None:
        return False
    return float(np.linalg.norm(np.subtract(point_xyz, text_xyz))) > 0.08


def _destination_label(description: str, object_names: list[str]) -> str:
    words = f" {' '.join(re.findall(r'[a-z0-9]+', description.lower()))} "
    labels = [
        re.sub(r"_\d+$", "", name).replace("_", " ").lower() for name in object_names
    ]
    matching = [label for label in labels if f" {label} " in words]
    return matching[0] if len(matching) == 1 else description


class TransferSkill:
    """Compose same-frame localization and checked tabletop pick-and-place."""

    def __init__(
        self,
        *,
        state: EnvState,
        primitives: libero_tools.LiberoPrimitives,
        sam3_client: Sam3Client,
        grounder: VisualGrounder | None,
        check_cancelled: Callable[[], None],
    ) -> None:
        self.state = state
        self._primitives = primitives
        self._sam3_client = sam3_client
        self._grounder = grounder
        self._check_cancelled = check_cancelled

    def _transfer_from_pixels(
        self,
        observation: RGBDFrameRef,
        target_point: list[int],
        destination: str,
        clearance_z: float | None,
        relation: Literal["in", "on"],
        destination_point: list[int] | None,
        *,
        target: str | None = None,
    ) -> ToolResult:
        record = self.state.get(observation.step)
        step = observation.step
        destination = _destination_label(
            destination, record.state.get("object_names", [])
        )
        source_role = "adaptive_grasp"
        destination_role = (
            "support_surface" if relation == "on" else "container_opening"
        )
        measurements = {}
        for role, options in (
            (source_role, {"point": target_point}),
            (
                destination_role,
                {"point": destination_point}
                if destination_point is not None
                else {"prompt": destination},
            ),
        ):
            self._check_cancelled()
            result = self._primitives.segment(
                state=self.state,
                step=step,
                camera=observation.camera,
                resolution=observation.resolution,
                measure=role,
                **options,
            )
            if role == source_role and target:
                text_result = self._primitives.segment(
                    state=self.state,
                    step=step,
                    camera=observation.camera,
                    resolution=observation.resolution,
                    measure=source_role,
                    prompt=target,
                )
                if _prefer_text_over_occluded_point(target_point, result, text_result):
                    result = text_result
            elif (
                role == destination_role
                and destination_point is not None
                and destination
            ):
                dest_measure = result.data.get("measurement") or {}
                if result.is_error or "xyz" not in dest_measure:
                    text_result = self._primitives.segment(
                        state=self.state,
                        step=step,
                        camera=observation.camera,
                        resolution=observation.resolution,
                        measure=destination_role,
                        prompt=destination,
                    )
                    if _prefer_text_over_occluded_point(
                        destination_point, result, text_result
                    ):
                        result = text_result
            measure = result.data.get("measurement") or {}
            if result.is_error or "xyz" not in measure:
                return ToolResult(
                    data={
                        "error": f"{role} measurement unavailable",
                        "phase": "localize",
                        "measurement": measure,
                        "segment": result.data,
                    },
                    capture_observation=False,
                )
            measurements[role] = measure
        return self._execute_measurements(
            step, measurements, clearance_z, observation=observation
        )

    def _execute_measurements(
        self,
        step: int,
        measurements: dict[str, dict[str, Any]],
        clearance_z: float | None,
        *,
        observation: RGBDFrameRef | None = None,
    ) -> ToolResult:
        grasp = measurements["adaptive_grasp"]
        pick = np.asarray(grasp["xyz"])
        destination_role = (
            "support_surface"
            if "support_surface" in measurements
            else "container_opening"
        )
        place = np.asarray(measurements[destination_role]["xyz"])
        place[:2] += pick[:2] - grasp.get("center_xy", pick[:2])
        if destination_role == "support_surface":
            source_height = grasp.get("support_z")
            if source_height is None:
                return ToolResult(
                    data={
                        "error": "Source support height unavailable",
                        "phase": "localize",
                    },
                    capture_observation=False,
                )
            place[2] += pick[2] - source_height + 0.012
        span = measurements[destination_role].get("span_xy_m")
        opening_radius = 0.5 * float(min(span)) if span else 0.0
        src_span = grasp.get("span_xy_m")
        narrow_source = bool(src_span and min(src_span) < 0.020)
        return self._execute_transfer(
            step,
            {"top_grasp": pick.tolist(), destination_role: place.tolist()},
            clearance_z,
            target_yaw=grasp.get("yaw"),
            tilt_away_xy=grasp.get("tilt_away_xy"),
            observation=observation,
            opening_radius_m=opening_radius,
            narrow_source=narrow_source,
        )

    def _transfer_frame_error(self, observation: RGBDFrameRef) -> ToolResult | None:
        record = self.state.latest_record()
        step = observation.step
        if (
            record is None
            or step != record.step_idx
            or observation.episode != record.extras.get("episode_id")
        ):
            return ToolResult(
                data={
                    "error": f"Scene step {step} is stale; latest is {self.state.latest_step}"
                },
                capture_observation=False,
            )
        if observation.camera not in (
            "agentview",
            "wrist",
        ) or observation.resolution not in ("high", "low"):
            return ToolResult(
                data={"error": "Unsupported LIBERO RGB-D frame reference"},
                capture_observation=False,
            )
        if (
            libero_tools.recorded_rgbd_frame(
                self.state, record, observation.camera, observation.resolution
            )
            is None
        ):
            return ToolResult(
                data={"error": "Referenced RGB-D frame is unavailable"},
                capture_observation=False,
            )
        env = self._primitives.env
        if env.terminated or env.truncated:
            return ToolResult(
                data={"error": "Episode ended before transfer"},
                capture_observation=False,
            )
        return None

    def _overhead_ceiling(
        self,
        observation: RGBDFrameRef,
        place: list[float],
        opening_radius_m: float = 0.0,
    ) -> tuple[np.ndarray, float] | None:
        suffix = "_high" if observation.resolution == "high" else ""
        try:
            world = self.state.load(
                f"{observation.camera}_world{suffix}.npz", step=observation.step
            )
        except (FileNotFoundError, KeyError):
            return None
        z_low = place[2] + PANDA_SPEC.finger_length_m
        z_high = z_low + PANDA_SPEC.wrist_clearance_height_m
        radius = max(PANDA_SPEC.palm_half_width_m, opening_radius_m)
        eef_xy = None
        try:
            eef = self._primitives.env.raw_obs()["robot0_eef_pos"]
            if float(eef[2]) > z_low - 0.05:
                eef_xy = eef[:2]
        except Exception:
            pass
        if (
            overhead_obstacle_cells(
                world, place[:2], z_low, z_high, radius, exclude_xy=eef_xy
            )
            < 4
        ):
            return None
        entry_dir = np.array([1.0, 0.0], dtype=float)
        try:
            meta = self.state.load(
                f"{observation.camera}_metadata.json", step=observation.step
            )
            cam_xy = np.asarray(meta["extrinsic_cam2world"], dtype=float)[:2, 3]
            delta = cam_xy - np.asarray(place[:2], dtype=float)
            norm = float(np.linalg.norm(delta))
            if norm > 1e-4:
                entry_dir = delta / norm
        except Exception:
            pass
        # Probe outward along entry_dir to clear the actual overhang depth.
        standoff = round(1.5 * radius, 3)
        start = round(1.5 * radius, 3)
        for dist in np.arange(start, 0.251, 0.02):
            probe_xy = [
                place[0] + float(dist * entry_dir[0]),
                place[1] + float(dist * entry_dir[1]),
            ]
            standoff = float(dist) + 0.02
            if overhead_obstacle_cells(world, probe_xy, z_low, z_high, radius) < 4:
                break
        return entry_dir, standoff

    def _horizontal_entry_place(
        self,
        step: int,
        poses: dict[str, list[float]],
        pick: list[float],
        place: list[float],
        clearance_z: float,
        target_yaw: float | None,
        entry_dir: np.ndarray,
        standoff_m: float = 0.14,
    ) -> ToolResult:
        env = self._primitives.env
        moves: list[dict[str, Any]] = []
        high = max(clearance_z, float(env.raw_obs()["robot0_eef_pos"][2]))
        above_pick = [pick[0], pick[1], high]
        min_ap = 0.0022 if target_yaw is not None else 0.006

        def move_checked(
            phase: str, xyz: list[float], gripper: float, step_clip: float, tol: float
        ) -> ToolResult | None:
            res = self._primitives.move_to(
                xyz=xyz,
                gripper=gripper,
                step_clip=step_clip,
                tol=tol,
                max_steps=100,
                target_yaw=target_yaw if phase == "approach" else None,
            )
            moves.append({"phase": phase, **res.data})
            if env.terminated or env.truncated:
                return ToolResult(
                    data={
                        "poses": poses,
                        "horizontal_entry": True,
                        "phase": phase,
                        "moves": moves,
                        "terminated": env.terminated,
                        "truncated": env.truncated,
                    }
                )
            if res.is_error or res.data["final_dist_m"] > max(tol, 0.015):
                return ToolResult(
                    data={
                        "error": f"Motion did not converge during {phase}",
                        "poses": poses,
                        "horizontal_entry": True,
                        "phase": phase,
                        "moves": moves,
                        "terminated": env.terminated,
                        "truncated": env.truncated,
                    }
                )
            return None

        if not is_top_down(env.raw_obs().get("robot0_eef_quat")):
            pose_res = move_pose_clear(
                self._primitives,
                above_pick,
                float(target_yaw or 0.0),
                gripper=-1.0,
                tol=0.012,
                ori_tol=PANDA_SPEC.ori_tol_rad,
                step_clip=PANDA_SPEC.step_clip_fast_m,
            )
            moves.append({"phase": "approach", **pose_res})
            if env.terminated or env.truncated:
                return ToolResult(
                    data={
                        "poses": poses,
                        "horizontal_entry": True,
                        "phase": "approach",
                        "moves": moves,
                        "terminated": env.terminated,
                        "truncated": env.truncated,
                    }
                )
        elif stop := move_checked("approach", above_pick, -1.0, 0.025, 0.009):
            return stop
        desc_tol = 0.005 if target_yaw is not None else 0.009
        if abs(high - float(pick[2])) > PANDA_SPEC.carry_hop_m:
            mid_pick = [pick[0], pick[1], float(pick[2]) + PANDA_SPEC.carry_lift_m]
            if stop := move_checked(
                "descend", mid_pick, -1.0, PANDA_SPEC.step_clip_fast_m, 0.015
            ):
                return stop
        if stop := move_checked("descend", pick, -1.0, 0.012, desc_tol):
            return stop
        open_ap = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
        self._primitives.set_gripper(
            gripper=1.0, steps=16 if target_yaw is not None else 10
        )
        if env.terminated or env.truncated:
            return ToolResult(
                data={
                    "poses": poses,
                    "horizontal_entry": True,
                    "phase": "grasp",
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        held_ap = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
        if not min_ap <= held_ap <= open_ap - 0.004:
            return ToolResult(
                data={
                    "error": "Grasp aperture does not show a held object",
                    "poses": poses,
                    "horizontal_entry": True,
                    "phase": "grasp",
                    "moves": moves,
                    "terminated": env.terminated,
                    "truncated": env.truncated,
                }
            )
        if stop := move_checked("lift", above_pick, 1.0, 0.012, 0.009):
            return stop

        entry_xy = [
            place[0] + standoff_m * float(entry_dir[0]),
            place[1] + standoff_m * float(entry_dir[1]),
        ]
        delta_xy = np.subtract(entry_xy, above_pick[:2])
        hops = max(
            1, int(np.ceil(float(np.linalg.norm(delta_xy)) / PANDA_SPEC.carry_hop_m))
        )
        for frac in np.linspace(1.0 / hops, 1.0, hops):
            wp = [
                above_pick[0] + float(frac * delta_xy[0]),
                above_pick[1] + float(frac * delta_xy[1]),
                high,
            ]
            if stop := move_checked("transfer", wp, 1.0, 0.018, 0.012):
                return stop
        insert_z = place[2] + PANDA_SPEC.palm_clearance_z_m
        if stop := move_checked(
            "lower", [entry_xy[0], entry_xy[1], insert_z], 1.0, 0.012, 0.010
        ):
            return stop
        if stop := move_checked(
            "insert", [place[0], place[1], insert_z], 1.0, 0.012, 0.015
        ):
            return stop
        self._primitives.release(max_steps=15)
        if not (env.terminated or env.truncated):
            self._primitives.move_to(
                xyz=[entry_xy[0], entry_xy[1], insert_z],
                gripper=-1.0,
                step_clip=0.020,
                tol=0.015,
                max_steps=60,
            )
        return ToolResult(
            data={
                "poses": poses,
                "horizontal_entry": True,
                "phase": "release",
                "moves": moves,
                "terminated": env.terminated,
                "truncated": env.truncated,
            }
        )

    def _execute_transfer(
        self,
        step: int,
        poses: dict[str, list[float]],
        clearance_z: float | None,
        *,
        target_yaw: float | None = None,
        tilt_away_xy: list[float] | None = None,
        observation: RGBDFrameRef | None = None,
        opening_radius_m: float = 0.0,
        narrow_source: bool = False,
    ) -> ToolResult:
        pick = poses["top_grasp"]
        place = (
            poses["support_surface"]
            if "support_surface" in poses
            else poses["container_opening"]
        )
        if np.linalg.norm(np.subtract(place[:2], pick[:2])) < 0.03:
            return ToolResult(
                data={"error": "Source and destination overlap"},
                capture_observation=False,
            )
        if clearance_z is None:
            clearance_z = max(pick[2], place[2]) + 0.08
        self._check_cancelled()
        if "container_opening" in poses and observation is not None:
            ceiling = self._overhead_ceiling(observation, place, opening_radius_m)
            if ceiling is not None:
                entry_dir, standoff_m = ceiling
                return self._horizontal_entry_place(
                    step,
                    poses,
                    pick,
                    place,
                    clearance_z,
                    target_yaw,
                    entry_dir,
                    standoff_m=standoff_m,
                )
        transfer = self._primitives.pick_place(
            step=step,
            pick_xyz=pick,
            place_xyz=place,
            clearance_z=clearance_z,
            **(
                {"target_yaw": target_yaw, "min_aperture_m": 0.0022}
                if target_yaw is not None
                else ({"min_aperture_m": 0.0022} if narrow_source else {})
            ),
            **({"tilt_away_xy": tilt_away_xy} if tilt_away_xy is not None else {}),
        )
        transfer.data["poses"] = poses
        return transfer

    @tool(name="transfer")
    def transfer(
        self,
        observation: RGBDFrameRef,
        destination: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")],
        target: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
        | None = None,
        target_point: Annotated[list[int], Field(min_length=2, max_length=2)]
        | None = None,
        destination_point: Annotated[list[int], Field(min_length=2, max_length=2)]
        | None = None,
        clearance_z: float | None = None,
        relation: Literal["in", "on"] = "in",
    ) -> ToolResult:
        """Locate and move a tabletop object into a receptacle or onto a support.

        Args:
            observation: Current calibrated RGB-D frame reference.
            destination: Describe the intended receiving object in the scene.
            target: Describe the object, including identifying appearance or context.
                Requires Molmo when target_point is omitted.
            target_point: Confirmed [row, col] on the visible top of the target in
                this frame. Required without Molmo and takes precedence over target.
            destination_point: Confirmed [row, col] on the receiving object.
            clearance_z: Optional travel height in metres for the route.
            relation: Use "in" for containment in an open receptacle and "on"
                for resting on a support such as a plate or shelf. Pass it explicitly.
        """
        if error := self._transfer_frame_error(observation):
            return error
        if self._grounder is None:
            if target_point is None:
                return ToolResult(
                    data={
                        "error": "Provide target_point=[row, col] when Molmo is unavailable",
                        "phase": "localize",
                    },
                    capture_observation=False,
                )
            return self._transfer_from_pixels(
                observation,
                target_point,
                destination,
                clearance_z,
                relation,
                destination_point,
                target=target,
            )
        if target is None and target_point is None:
            return ToolResult(
                data={
                    "error": "Provide target or target_point=[row, col]",
                    "phase": "localize",
                },
                capture_observation=False,
            )
        return self._transfer_from_descriptions(
            observation,
            target,
            destination,
            target_point,
            destination_point,
            clearance_z,
            relation,
        )

    def _transfer_from_descriptions(
        self,
        observation: RGBDFrameRef,
        target: str | None,
        destination: str,
        target_point: list[int] | None,
        destination_point: list[int] | None,
        clearance_z: float | None,
        relation: Literal["in", "on"],
    ) -> ToolResult:
        step = observation.step
        suffix = "_high" if observation.resolution == "high" else ""
        image_bytes = self.state.load_bytes(
            f"{observation.camera}{suffix}.png", step=step
        )
        world = self.state.load(f"{observation.camera}_world{suffix}.npz", step=step)
        evidence = {}
        measurements = {}
        source_role = "adaptive_grasp"
        destination_role = (
            "support_surface" if relation == "on" else "container_opening"
        )
        current_state = self.state.get(step).state
        approach_xyz = current_state.get("robot0_eef_pos")
        approach_quat = current_state.get("robot0_eef_quat")
        destination_label = _destination_label(
            destination, current_state.get("object_names", [])
        )
        for name, description, point, role, segment_prompt in (
            ("target", target, target_point, source_role, target),
            (
                "destination",
                destination,
                destination_point,
                destination_role,
                destination_label,
            ),
        ):
            self._check_cancelled()
            started = perf_counter()
            try:
                measure, candidates = self._measure_target(
                    image_bytes,
                    world,
                    description,
                    point,
                    role,
                    approach_xyz,
                    approach_quat=approach_quat,
                    segment_prompt=segment_prompt,
                )
            except (RpcError, TimeoutError) as exc:
                return ToolResult(
                    data={
                        "error": f"{name} localization failed: {exc}",
                        "phase": "localize",
                        "step": step,
                    },
                    capture_observation=False,
                )
            evidence[name] = {
                "measurement": measure,
                "candidates": candidates,
                "elapsed_s": perf_counter() - started,
            }
            if "xyz" in measure:
                measurements[role] = measure
        if len(measurements) == 2:
            result = self._execute_measurements(
                step, measurements, clearance_z, observation=observation
            )
            result.data["evidence"] = evidence
            return result

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        draw = ImageDraw.Draw(image)
        for name, details in evidence.items():
            for candidate in details["candidates"]:
                row, col = candidate["point"]
                label = f"{name} {candidate['source']}"
                draw.ellipse(
                    (col - 5, row - 5, col + 5, row + 5), outline="yellow", width=3
                )
                draw.text(
                    (max(0, col - 60), max(0, row - 22)),
                    label,
                    fill="yellow",
                    stroke_width=2,
                    stroke_fill="black",
                )
        artifact = self.state.save(
            f"transfer_candidates_{uuid4().hex[:12]}.png", np.asarray(image), step=step
        )
        return ToolResult(
            data={
                "status": "needs_confirmation",
                "phase": "localize",
                "step": step,
                "candidate_artifact": artifact,
                "evidence": evidence,
            },
            images=[self.state.load_bytes(artifact, step=step)] if artifact else [],
            capture_observation=False,
        )

    def _measure_target(
        self,
        image: bytes,
        world: np.ndarray,
        description: str | None,
        point: list[int] | None,
        measure: str,
        approach_xyz: list[float] | None,
        *,
        approach_quat: list[float] | None,
        segment_prompt: str | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Measure an agreed instance or return the candidate pixels for confirmation."""
        height, width = world.shape[:2]
        if point is not None and not (0 <= point[0] < height and 0 <= point[1] < width):
            return {"error": "Confirmed pixel is outside the observation"}, []
        result = self._sam3_client.segment(
            image, text_prompt=segment_prompt if point is None else None, point=point
        )
        self._check_cancelled()
        mask = result.mask
        valid_mask = (
            result.found
            and mask is not None
            and mask.shape == (height, width)
            and mask.any()
        )
        candidates = []
        if point is None:
            if valid_mask:
                pixels = np.argwhere(mask)
                center = np.median(pixels, axis=0)
                nearest = np.argmin(np.square(pixels - center).sum(axis=1))
                candidates.append({"source": "SAM3", "point": pixels[nearest].tolist()})
            assert self._grounder is not None and description is not None
            grounded = self._grounder.ground(image, description)
            self._check_cancelled()
            if (
                grounded.found
                and grounded.point_xy is not None
                and grounded.image_size == (width, height)
                and np.isfinite(grounded.point_xy).all()
            ):
                col, row = map(round, grounded.point_xy)
                if 0 <= row < height and 0 <= col < width:
                    candidates.append({"source": "Molmo", "point": [row, col]})
                    point = [row, col]
            if point is not None and not valid_mask:
                pt_result = self._sam3_client.segment(image, point=point)
                self._check_cancelled()
                mask = pt_result.mask
                valid_mask = (
                    pt_result.found
                    and mask is not None
                    and mask.shape == (height, width)
                    and mask.any()
                )
                if valid_mask and mask[point[0], point[1]]:
                    candidates = [
                        {"source": "molmo_point", "point": point},
                        *candidates,
                    ]
                else:
                    return {
                        "error": "Visual grounding and segmentation did not agree"
                    }, candidates
            elif point is None or not valid_mask or not mask[point[0], point[1]]:
                return {
                    "error": "Visual grounding and segmentation did not agree"
                }, candidates
            else:
                candidates = [{"source": "agreed", "point": point}, *candidates]
        else:
            candidates = [{"source": "confirmed", "point": point}]
        if not valid_mask or not mask[point[0], point[1]]:
            return {"error": "No usable mask at the confirmed pixel"}, candidates
        details = libero_tools._mask_to_world(
            mask,
            world,
            measure=measure,
            approach_xyz=approach_xyz,
            approach_quat=approach_quat,
        )
        return details.get(
            "measurement", {"error": details.get("world_error")}
        ), candidates


def bind_transfer(context: SkillContext) -> SkillBinding | None:
    """Bind the transfer tool to the session's active perception services."""
    if context.sam3_client is None:
        return None
    skill = TransferSkill(
        state=context.state,
        primitives=context.primitives,
        sam3_client=context.sam3_client,
        grounder=context.grounder,
        check_cancelled=context.check_cancelled,
    )
    guide = TRANSFER_SKILL if context.grounder is None else SEMANTIC_TRANSFER
    inputs = (
        PIXEL_TRANSFER_INPUT if context.grounder is None else SEMANTIC_TRANSFER_INPUT
    )
    return SkillBinding(
        replace(skill.transfer, description=guide.strip()),
        f"{TRANSFER_CAPABILITY} {inputs}",
    )
