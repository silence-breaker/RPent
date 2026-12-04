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

"""LIBERO observation persistence, depth projection, and RGB-D perception tools."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.rgbd.geometry.manipulation import (
    DEFAULT_GRIPPER,
    measure_mask_world,
)
from components.tools.rgbd.geometry.manipulation import (
    clear_top_grasp_yaw as _clear_top_grasp_yaw,
)
from components.tools.rgbd.geometry.manipulation import (
    estimate_support_height as _grasp_support_height,
)
from components.tools.rgbd.geometry.manipulation import (
    measure_rim_or_support as _measure_rim_or_support,
)
from components.tools.rgbd.geometry.manipulation import (
    measure_transfer_pose as _measure_transfer_pose,
)
from components.tools.rgbd.geometry.manipulation import (
    top_down_palm_blocked as _geom_palm_blocked,
)
from components.tools.rgbd.geometry.manipulation import (
    top_down_palm_overlap as _geom_palm_overlap,
)
from components.tools.rgbd.observation import RGBDFrameRef
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from robots.libero.primitives import LiberoPrimitives

logger = get_logger("libero_perception")


def _metric_depth(depth: Any, camera_meta: dict) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    near = camera_meta.get("depth_near")
    far = camera_meta.get("depth_far")
    if near is not None and far is not None:
        d = near / (1.0 - d * (1.0 - near / far))
    return d


def _world_from_depth(depth_metric: np.ndarray, camera_meta: dict) -> np.ndarray:
    k_matrix = np.array(camera_meta["intrinsic_K"], dtype=np.float64)
    extrinsic = np.array(camera_meta["extrinsic_cam2world"], dtype=np.float64)
    fx, fy = k_matrix[0, 0], k_matrix[1, 1]
    cx, cy = k_matrix[0, 2], k_matrix[1, 2]
    height, width = depth_metric.shape
    rr, cc = np.mgrid[0:height, 0:width]
    z = depth_metric.astype(np.float64)
    camera_points = np.stack(
        [(cc - cx) * z / fx, (rr - cy) * z / fy, z, np.ones_like(z)],
        axis=-1,
    )
    return (camera_points @ extrinsic.T)[..., :3]


def dump_state(
    primitives: LiberoPrimitives,
    env_state: EnvState,
    log: dict | None = None,
) -> StepRecord:
    """Save one Libero observation through its owned state record."""
    raw = primitives.env.raw_obs()
    state = {
        "robot0_eef_pos": [float(x) for x in raw["robot0_eef_pos"]],
        "robot0_eef_quat": [float(x) for x in raw["robot0_eef_quat"]],
        "robot0_gripper_qpos": [float(x) for x in raw["robot0_gripper_qpos"]],
        "object_names": sorted(
            k[:-4]
            for k in raw
            if k.endswith("_pos") and "robot0" not in k and "to_robot" not in k
        ),
    }
    log = log or {}
    with env_state.record_step(
        state=state,
        terminated=primitives.env.terminated,
        truncated=primitives.env.truncated,
        command=log.get("command"),
        result=log.get("result"),
        elapsed_s=log.get("elapsed_s"),
        extras={
            "task_language": primitives.env.get_task_language(),
            "episode_id": primitives.episode_id,
        },
    ) as step_idx:
        _save_observation_artifacts(primitives, env_state, step_idx, raw)
    return env_state.get(step_idx)


def _save_observation_artifacts(
    primitives: LiberoPrimitives,
    env_state: EnvState,
    step_idx: int,
    raw: dict[str, Any],
) -> None:
    env_state.save(
        "agentview_policy.png",
        primitives._last_obs["main_images"],
        step=step_idx,
    )

    # --- camera calibration (static for agentview): fetch metadata as needed ---
    agentview_meta = (
        primitives.env.get_camera_meta(
            camera_name="agentview",
            height=256,
            width=256,
        )
        or {}
    )
    if agentview_meta:
        cam_meta_out = dict(agentview_meta)
        cam_meta_out["projection"] = (
            "Select pixels on the calibrated agentview image. Use back_project "
            "for the same step and pixel grid to read their world coordinates."
        )
        cam_meta_out["note"] = (
            "The agentview_depth.npz observation is aligned with agentview.png. "
            "agentview_policy.png uses the Pi0 orientation and must not supply "
            "pixels for back-projection."
        )
        env_state.save(
            "agentview_metadata.json",
            cam_meta_out,
            step=step_idx,
        )

    # --- per-step RGB in the depth/K frame (vertical-flip of the raw buffer) ---
    # Agentview pixels align with the matching depth and calibration. The policy
    # image uses Pi0 orientation and must not supply back-projection pixels.
    try:
        ci = raw.get("agentview_image")
        if ci is not None:
            ci = np.asarray(ci)
            if ci.dtype != np.uint8:
                ci = ci.astype(np.uint8)
            env_state.save(
                "agentview.png",
                ci[::-1],
                step=step_idx,
            )
    except Exception as e:
        logger.warning("image_cam dump failed: %s", e)

    # --- per-step metric depth (agentview), native orientation, in meters ---
    try:
        d = raw.get("agentview_depth")
        if d is not None:
            # Vertical flip to align with the camera matrices: robosuite's
            # camera_utils projection M = K_exp @ inv(extrinsic) expects the
            # depth map in this frame. VERIFIED 5/5: projecting each GT object
            # world pos via M lands on a pixel whose depth_flip[row,col] matches
            # the object's surface depth (plate Δ6mm, cookies Δ14mm). So
            # Pixels in agentview.png align with agentview_depth.npz and the
            # per-step agentview metadata saved with the record artifacts.
            d = _metric_depth(d, agentview_meta)[::-1]
            env_state.save(
                "agentview_depth.npz",
                d.astype(np.float32),
                step=step_idx,
            )
            world = _world_from_depth(d, agentview_meta).astype(np.float32)
            env_state.save(
                "agentview_world.npz",
                world,
                step=step_idx,
            )
    except Exception as e:
        logger.warning("depth dump failed: %s", e)

    # --- per-step wrist camera (robot0_eye_in_hand), calibration frame ---
    try:
        wimg = raw.get("robot0_eye_in_hand_image")
        if wimg is None:
            logger.warning("wrist image missing from raw_obs")
        else:
            wimg = np.asarray(wimg)
            if wimg.dtype != np.uint8:
                wimg = wimg.astype(np.uint8)
            env_state.save(
                "wrist.png",
                wimg[::-1],
                step=step_idx,
            )
    except Exception as e:
        logger.warning("wrist image dump failed: %s", e)

    try:
        wdpt = raw.get("robot0_eye_in_hand_depth")
        if wdpt is None:
            logger.warning("wrist depth missing from raw_obs")
        else:
            wdpt_arr = np.asarray(wdpt, dtype=np.float32)
            height, width = wdpt_arr.shape[:2]
            wmeta = primitives.env.get_camera_meta(
                camera_name="robot0_eye_in_hand",
                height=int(height),
                width=int(width),
            )
            if wmeta is None:
                logger.warning("wrist camera meta missing; skipping wrist depth/world")
            else:
                wdpt_metric = _metric_depth(wdpt_arr, wmeta)[::-1]
                env_state.save(
                    "wrist_depth.npz",
                    wdpt_metric.astype(np.float32),
                    step=step_idx,
                )
                world_w = _world_from_depth(wdpt_metric, wmeta).astype(np.float32)
                env_state.save(
                    "wrist_world.npz",
                    world_w,
                    step=step_idx,
                )

                wmeta_out = dict(wmeta)
                wmeta_out["note"] = (
                    "MOVING camera: extrinsic_cam2world is for THIS step "
                    "only. The matching wrist world-map observation gives world "
                    "(x,y,z) for that pixel in the same world frame as the "
                    "agentview world-map artifact."
                )
                env_state.save(
                    "wrist_metadata.json",
                    wmeta_out,
                    step=step_idx,
                )
    except Exception as e:
        logger.warning("wrist depth/world dump failed: %s", e)

    try:
        rgb_hi, depth_hi = primitives.env.render_camera(
            camera_name="agentview",
            height=1024,
            width=1024,
            depth=True,
        )
        meta_hi = primitives.env.get_camera_meta("agentview", 1024, 1024)
        if meta_hi is None:
            raise RuntimeError("agentview camera metadata missing")
        env_state.save(
            "agentview_high.png",
            np.asarray(rgb_hi)[::-1],
            step=step_idx,
        )
        world_hi = _world_from_depth(
            _metric_depth(depth_hi, meta_hi)[::-1],
            meta_hi,
        ).astype(np.float16)
        env_state.save(
            "agentview_world_high.npz",
            world_hi,
            step=step_idx,
        )
        try:
            from robots.libero.som import build_tabletop_som

            som_rgb, som_meta = build_tabletop_som(
                np.asarray(rgb_hi)[::-1],
                world_hi,
                eef_pos=raw.get("robot0_eef_pos"),
            )
            env_state.save("agentview_som.png", som_rgb, step=step_idx)
            env_state.save("agentview_som.json", som_meta, step=step_idx)
        except Exception as som_exc:
            logger.warning("agentview SoM overlay generation failed: %s", som_exc)
    except Exception as e:
        logger.warning("agentview high-res dump failed: %s", e)

    try:
        rgb_wrist_hi, depth_wrist_hi = primitives.env.render_camera(
            camera_name="robot0_eye_in_hand",
            height=1024,
            width=1024,
            depth=True,
        )
        meta_wrist_hi = primitives.env.get_camera_meta("robot0_eye_in_hand", 1024, 1024)
        if meta_wrist_hi is None:
            raise RuntimeError("robot0_eye_in_hand camera metadata missing")
        env_state.save(
            "wrist_high.png",
            np.asarray(rgb_wrist_hi)[::-1],
            step=step_idx,
        )
        world_wrist_hi = _world_from_depth(
            _metric_depth(depth_wrist_hi, meta_wrist_hi)[::-1],
            meta_wrist_hi,
        ).astype(np.float16)
        env_state.save(
            "wrist_world_high.npz",
            world_wrist_hi,
            step=step_idx,
        )
    except Exception as e:
        logger.warning("wrist high-res dump failed: %s", e)


# ---------------------------------------------------------------------------
# Tool schema declarations (Anthropic-shaped canonical schema)
# ---------------------------------------------------------------------------


@tool(readonly=True, exclude=("state",))
def view_env_state(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    include_images: bool = True,
    *,
    state: EnvState,
) -> ToolResult:
    """Read one recorded state and its observation artifacts. Step -1 selects the latest entry. Embeds policy, agentview, and wrist images when available. Use the calibration-frame images for pixel back-projection; JSON state alone is not enough. Use agentview for global tabletop layout and object locations; use wrist for close-range details near the gripper, occlusions, and container/cabinet interiors.

    Args:
        step: Step number; 0 = initial, -1 = latest.
        include_images: Attach recorded images. Set False to read state and artifact names only.
    """
    images: list[bytes] = []
    try:
        record = state.get(step)
    except Exception as exc:
        return ToolResult(data={"error": f"state step not available: {exc}"})

    nn = record.step_idx
    extras = record.extras
    out: dict = {
        "step": nn,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "state": record.state,
        "artifacts": sorted(record.artifacts),
    }
    out["task_language"] = extras.get("task_language")
    if "agentview_som.json" in record.artifacts:
        try:
            som_data = state.load("agentview_som.json", step=nn)
            if isinstance(som_data, dict):
                out["som_table_z"] = som_data.get("table_z")
                out["som_regions"] = som_data.get("regions", [])
        except Exception:
            pass
    if extras.get("episode_id"):
        out["observations"] = [
            ref.model_dump()
            for camera in ("agentview", "wrist")
            for resolution in ("high", "low")
            if (ref := recorded_rgbd_frame(state, record, camera, resolution))
            is not None
        ]
    out["log"] = {
        "command": record.command,
        "result": record.result,
        "elapsed_s": record.elapsed_s,
    }
    if not include_images:
        return ToolResult(data=out)
    for names in (
        ("agentview_policy.png",),
        ("agentview_high.png", "agentview.png"),
        ("wrist_high.png", "wrist.png"),
    ):
        name = next((name for name in names if name in record.artifacts), None)
        if name:
            try:
                images.append(state.load_bytes(name, step=nn))
            except FileNotFoundError:
                pass
    return ToolResult(data=out, images=images)


def _select_segment_artifacts(
    state: EnvState,
    record: StepRecord,
    camera: str,
    *,
    resolution: str | None = None,
) -> tuple[str | None, str | None, list[tuple[str | None, str | None]]]:
    if camera not in ("agentview", "wrist"):
        raise ValueError(f"unknown segment camera: {camera}")
    pairs = [
        (f"{camera}_high.png", f"{camera}_world_high.npz"),
        (f"{camera}.png", f"{camera}_world.npz"),
    ]
    if resolution is not None:
        if resolution not in ("high", "low"):
            raise ValueError(f"unknown RGB-D resolution: {resolution}")
        pairs = [pairs[resolution == "low"]]
    for image_name, world_name in pairs:
        if (
            image_name in record.artifacts
            and world_name in record.artifacts
            and state.exists(image_name, step=record.step_idx)
            and state.exists(world_name, step=record.step_idx)
        ):
            return image_name, world_name, pairs
    return None, None, pairs


def recorded_rgbd_frame(
    state: EnvState, record: StepRecord, camera: str, resolution: str
) -> RGBDFrameRef | None:
    """Reference a recorded pixel grid with both RGB and world coordinates."""
    image, _, _ = _select_segment_artifacts(
        state, record, camera, resolution=resolution
    )
    if image is None or (episode := record.extras.get("episode_id")) is None:
        return None
    return RGBDFrameRef(
        episode=episode, step=record.step_idx, camera=camera, resolution=resolution
    )


def top_down_palm_blocked(relative_xy: np.ndarray, yaw: float) -> bool:
    """Check raised scene samples against the Panda palm footprint."""
    return _geom_palm_blocked(relative_xy, yaw, DEFAULT_GRIPPER)


def top_down_palm_overlap(relative_xy: np.ndarray, yaw: float) -> int:
    """Count raised scene samples inside the Panda palm footprint."""
    return _geom_palm_overlap(relative_xy, yaw, DEFAULT_GRIPPER)


def _mask_to_world(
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
) -> dict[str, Any]:
    """Project a segmentation mask to world coordinates via shared RGB-D geometry."""
    return measure_mask_world(
        mask,
        world_map,
        min_valid,
        measure=measure,
        approach_xyz=approach_xyz,
        approach_quat=approach_quat,
        gripper=DEFAULT_GRIPPER,
    )


def _make_segment_overlay(
    image: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray | None:
    if image.ndim != 3 or image.shape[:2] != mask.shape:
        return None
    overlay = image.copy()
    red = np.zeros_like(overlay)
    red[..., 0] = 255
    overlay[mask] = (
        0.55 * overlay[mask].astype(np.float32) + 0.45 * red[mask].astype(np.float32)
    ).astype(np.uint8)
    return overlay


@tool(readonly=True, exclude=("state",))
def view_camera_meta(
    camera: Literal["agentview", "wrist"] = "agentview",
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read per-step camera calibration metadata from recorded artifacts.

    Args:
        camera: Camera metadata to read (default agentview).
        step: Metadata step to use; -1 = latest.
    """
    if camera not in ("agentview", "wrist"):
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use 'agentview' or 'wrist')"}
        )

    try:
        record = state.get(step)
        metadata_name = f"{camera}_metadata.json"
        if metadata_name not in record.artifacts:
            raise FileNotFoundError(metadata_name)
        meta = state.load(metadata_name, step=record.step_idx)
    except Exception as e:
        return ToolResult(data={"error": f"{camera} camera metadata not found: {e}"})

    if camera == "agentview":
        return ToolResult(data={"camera": "agentview", "camera_meta": meta})
    return ToolResult(
        data={"camera": "wrist", "step": record.step_idx, "camera_meta": meta}
    )


@tool(readonly=True, exclude=("state", "arrays"))
def back_project(
    row: int | None = None,
    col: int | None = None,
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    camera: Literal["agentview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "high",
    row_range: list[int] | None = None,
    col_range: list[int] | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
    *,
    state: EnvState,
    arrays: dict[str, np.ndarray] | None = None,
) -> ToolResult:
    """Back-project a pixel (row, col) to a world XYZ point using the selected camera's precomputed world map. Row 0 = top of image, col 0 = left. Returns world_xyz in meters.

    USE THIS to find where an object is in the world — look at the embedded high-resolution image returned by view_env_state to pick a pixel on the target object, then call back_project. The default resolution is high (1024x1024). Pass resolution='low' only for pixels from the embedded/standard 256 image. The pixel coordinates must come from the same camera and resolution requested here. Use camera='agentview' for global tabletop layout and object locations; use camera='wrist' for close-range details near the gripper, occlusions, and container/cabinet interiors. Sample several pixels on the object and median their xy for robustness.

    REGION MODE: pass row_range=[r0,r1] and col_range=[c0,c1] instead of row/col to get the midpoint of world xy over that pixel window, with an optional world-z band (z_min, z_max). Use it for the center of a container cavity or flat region, where a single-pixel or mask-median estimate is biased toward an edge/rim.

    Args:
        row: Pixel row (0=top) in the selected resolution image.
        col: Pixel column (0=left) in the selected resolution image.
        step: Depth/world-map step; 0 = initial, -1 = latest.
        camera: Camera to back-project from (default agentview).
        resolution: Coordinate system for row/col (default high). Use low only when row/col came from the embedded/standard 256 image.
        row_range: Region mode: [r0, r1] pixel row window. Requires col_range.
        col_range: Region mode: [c0, c1] pixel col window. Requires row_range.
        z_min: Region mode: keep only pixels with world z >= z_min.
        z_max: Region mode: keep only pixels with world z <= z_max.
    """
    if camera not in ("agentview", "wrist"):
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use 'agentview' or 'wrist')"}
        )
    if resolution not in ("high", "low"):
        return ToolResult(
            data={"error": f"bad resolution '{resolution}' (use 'high' or 'low')"}
        )

    region_mode = row_range is not None or col_range is not None
    if not region_mode and (row is None or col is None):
        return ToolResult(
            data={
                "error": (
                    "provide either (row, col) for a single pixel, or "
                    "row_range=[r0,r1] and col_range=[c0,c1] for a region center"
                )
            }
        )

    try:
        record = state.get(step)
    except Exception as e:
        return ToolResult(data={"error": f"state step not available: {e}"})
    nn = record.step_idx

    hi_artifact = f"{camera}_world_high.npz"
    low_artifact = f"{camera}_world.npz"
    source_artifact = hi_artifact if resolution == "high" else low_artifact
    if source_artifact not in record.artifacts:
        return ToolResult(
            data={
                "error": (
                    f"{camera} {resolution}-resolution world map not recorded for step {nn}"
                )
            }
        )

    try:
        if arrays is None:
            world_map = state.load(source_artifact, step=nn)
        else:
            if source_artifact not in arrays:
                arrays[source_artifact] = state.load(source_artifact, step=nn)
            world_map = arrays[source_artifact]
    except Exception as e:
        return ToolResult(
            data={
                "error": (
                    f"{camera} {resolution}-resolution artifact not found "
                    f"for step {nn}: {e}"
                )
            }
        )

    height, width = world_map.shape[:2]

    if region_mode:
        if row_range is None or col_range is None:
            return ToolResult(
                data={
                    "error": (
                        "region mode needs BOTH row_range=[r0,r1] and col_range=[c0,c1]"
                    )
                }
            )
        try:
            r0, r1 = int(row_range[0]), int(row_range[1])
            c0, c1 = int(col_range[0]), int(col_range[1])
        except Exception:
            return ToolResult(
                data={"error": "row_range/col_range must each be [min, max] integers"}
            )
        r0, r1 = sorted((max(0, r0), min(height, r1)))
        c0, c1 = sorted((max(0, c0), min(width, c1)))
        if r1 <= r0 or c1 <= c0:
            return ToolResult(
                data={
                    "error": (
                        f"empty region after clamping to image {height}x{width}: "
                        f"rows [{r0},{r1}] cols [{c0},{c1}]"
                    )
                }
            )
        window = (
            world_map[r0:r1, c0:c1].reshape(-1, world_map.shape[2]).astype(np.float64)
        )
        finite = np.isfinite(window).all(axis=1) & (
            np.abs(window[:, :3]).sum(axis=1) > 1e-6
        )
        pts = window[finite]
        n_total = int(pts.shape[0])
        if z_min is not None:
            pts = pts[pts[:, 2] >= float(z_min)]
        if z_max is not None:
            pts = pts[pts[:, 2] <= float(z_max)]
        if pts.shape[0] < 8:
            return ToolResult(
                data={
                    "error": (
                        f"too few valid pixels in region after z-filter "
                        f"({int(pts.shape[0])}); widen the window or the z band"
                    ),
                    "n_valid_before_zfilter": n_total,
                }
            )
        xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]
        summary = {}
        if arrays is not None:
            summary["world_bounds_xyz"] = (
                np.percentile(pts[:, :3], [10, 90], axis=0).round(4).tolist()
            )
        center = [
            round(float((xs.min() + xs.max()) / 2.0), 4),
            round(float((ys.min() + ys.max()) / 2.0), 4),
            round(float(np.median(zs)), 4),
        ]
        return ToolResult(
            data={
                "camera": camera,
                "resolution": resolution,
                "mode": "region",
                "row_range": [r0, r1],
                "col_range": [c0, c1],
                "z_band": [z_min, z_max],
                "center_xyz": center,
                "median_xyz": [
                    round(float(np.median(xs)), 4),
                    round(float(np.median(ys)), 4),
                    round(float(np.median(zs)), 4),
                ],
                "n_valid": int(pts.shape[0]),
                **summary,
                "step": nn,
                "image_size": [height, width],
                "source_artifact": source_artifact,
            }
        )

    if row < 0 or row >= height or col < 0 or col >= width:
        return ToolResult(
            data={
                "error": (
                    f"pixel ({row},{col}) out of bounds; {camera} image is {height}x{width}"
                )
            }
        )

    depth_m = None
    if source_artifact == low_artifact:
        try:
            depth_artifact = f"{camera}_depth.npz"
            if depth_artifact not in record.artifacts:
                raise FileNotFoundError(depth_artifact)
            if arrays is None:
                depth = state.load(depth_artifact, step=nn)
            else:
                if depth_artifact not in arrays:
                    arrays[depth_artifact] = state.load(depth_artifact, step=nn)
                depth = arrays[depth_artifact]
            if depth.ndim == 3:
                depth = depth[..., 0]
        except Exception as e:
            return ToolResult(
                data={"error": f"{camera} depth not found for step {nn}: {e}"}
            )
        depth_m = float(depth[row, col])
        if not np.isfinite(depth_m) or depth_m <= 0 or depth_m > 10:
            return ToolResult(
                data={
                    "error": (
                        f"invalid {camera} depth {depth_m:.3f}m at pixel "
                        f"({row},{col}); pick a different pixel"
                    )
                }
            )
    world_xyz_raw = world_map[row, col]
    if (
        not np.isfinite(world_xyz_raw).all()
        or float(np.abs(world_xyz_raw[:3]).sum()) <= 1e-6
    ):
        return ToolResult(
            data={"error": f"invalid {camera} world xyz at pixel ({row},{col})"}
        )
    world_xyz = [round(float(v), 4) for v in world_xyz_raw[:3]]

    out = {
        "camera": camera,
        "resolution": resolution,
        "pixel": [row, col],
        "world_xyz": world_xyz,
        "step": nn,
        "image_size": [height, width],
        "source_artifact": source_artifact,
    }
    if depth_m is not None:
        out["depth_m"] = round(depth_m, 4)
    return ToolResult(data=out)


@tool(readonly=True, exclude=("state", "arrays"))
def probe_depth(
    observation: RGBDFrameRef,
    points: dict[str, Annotated[list[int], Field(min_length=2, max_length=2)]]
    | None = None,
    windows: dict[str, Annotated[list[int], Field(min_length=4, max_length=4)]]
    | None = None,
    *,
    state: EnvState,
    arrays: dict[str, np.ndarray] | None = None,
) -> ToolResult:
    """Measure several visible surfaces on one recorded frame in a single read.

    Args:
        observation: Exact reference from an overview or view_env_state.
        points: Named pixels, each [row, col].
        windows: Named windows, each [row_start, row_end, col_start, col_end].
            Ends are exclusive. Returns center, median, 10th and 90th percentile
            xyz bounds, and the count of valid pixels for each window.
    """
    points, windows = points or {}, windows or {}
    if not 1 <= len(points) + len(windows) <= 32:
        return ToolResult(
            data={"error": "Provide between 1 and 32 point or window queries"}
        )
    try:
        record = state.get(observation.step)
        current = recorded_rgbd_frame(
            state, record, observation.camera, observation.resolution
        )
    except (LookupError, ValueError):
        current = None
    if current != observation:
        return ToolResult(data={"error": "Referenced RGB-D frame is unavailable"})
    if arrays is None:
        arrays = {}
    common = {
        "step": observation.step,
        "camera": observation.camera,
        "resolution": observation.resolution,
        "state": state,
        "arrays": arrays,
    }
    projected_points = {}
    for name, (row, col) in points.items():
        result = back_project(row=row, col=col, **common)
        projected_points[name] = (
            result.data if result.is_error else result.data["world_xyz"]
        )
    projected_windows = {}
    for name, (r0, r1, c0, c1) in windows.items():
        result = back_project(row_range=[r0, r1], col_range=[c0, c1], **common)
        projected_windows[name] = (
            result.data
            if result.is_error
            else {
                key: result.data[key]
                for key in ("center_xyz", "median_xyz", "world_bounds_xyz", "n_valid")
            }
        )
    return ToolResult(
        data={
            "observation": observation.model_dump(),
            "points": projected_points,
            "windows": projected_windows,
        }
    )


__all__ = [
    "_clear_top_grasp_yaw",
    "_grasp_support_height",
    "_make_segment_overlay",
    "_mask_to_world",
    "_measure_rim_or_support",
    "_measure_transfer_pose",
    "_metric_depth",
    "_select_segment_artifacts",
    "_world_from_depth",
    "back_project",
    "dump_state",
    "probe_depth",
    "recorded_rgbd_frame",
    "top_down_palm_blocked",
    "top_down_palm_overlap",
    "view_camera_meta",
    "view_env_state",
]
