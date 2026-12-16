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

"""EnvState-backed RGB-D capture, micro-sliced 20 Hz motion, and lazy image helpers."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from components.tools.lento.state_format import encode_png_bytes
from rpent.session import StepRecord
from rpent.utils.transforms import invert_transform, transform_points

ROBOPAINT_CAMERAS = ("canvas_cam", "scene_cam", "side_cam", "practice_cam")
ROBOPAINT_MODEL_IMAGE_SIZE = 512
ROBOPAINT_MAX_DATA_BYTES = 512 * 1024 * 1024
ROBOPAINT_TARGET_OBSERVATION_ID = "robopaint:target"
CANVAS_CAM_LABEL = (
    "RoboPaint canvas camera; current overhead view of the drawing sheets."
)
TARGET_IMAGE_LABEL = "RoboPaint target reference image; not a current simulator camera."
CONTROL_HZ = 20
MAX_ROWS = 200
DEFAULT_MAX_STEPS = 20
DEFAULT_MICRO_SLICE_STEPS = 80
DEFAULT_VIDEO_FPS = 10
DEFAULT_VIDEO_CAMERAS = ("canvas_cam", "scene_cam")
DUAL_OBSERVER_CAMERA = "scene_cam"
DUAL_OBSERVER_VIDEO_SIZE = 256
DUAL_OBSERVER_VIDEO_FPS = 4
DUAL_OBSERVER_WINDOW_FRAMES = 6
DEFAULT_SURFACE_Z_M = 0.02
DEFAULT_BRUSH_PLUNGE_M = 0.025
PLUNGE_MARGIN_M = 0.005
WORKSPACE_X_RANGE_M = (-0.80, 0.50)
WORKSPACE_Y_RANGE_M = (-0.65, 0.65)
WORKSPACE_MAX_Z_M = 0.85


@dataclass(frozen=True)
class RoboPaintSafetyBounds:
    """Workspace and safe Z-plunge limits derived from /spec and calibrated RGB-D."""

    surface_z_m: float
    min_z_m: float
    max_z_m: float
    x_range_m: tuple[float, float]
    y_range_m: tuple[float, float]
    max_plunge_below_surface_m: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable bounds dictionary for safety gates."""
        return {
            "surface_z_m": self.surface_z_m,
            "min_z_m": self.min_z_m,
            "max_z_m": self.max_z_m,
            "x_range_m": list(self.x_range_m),
            "y_range_m": list(self.y_range_m),
            "max_plunge_below_surface_m": self.max_plunge_below_surface_m,
        }


def estimate_canvas_surface_z(
    arrays: Mapping[str, Mapping[str, np.ndarray]] | None,
    *,
    start_z_m: float | None = None,
) -> float:
    """Estimate world Z of the drawing sheet from ``canvas_cam`` RGB-D."""
    fb = DEFAULT_SURFACE_Z_M
    if start_z_m is not None and start_z_m <= DEFAULT_SURFACE_Z_M:
        fb = min(DEFAULT_SURFACE_Z_M, float(start_z_m) - 0.02)
    if not arrays or "canvas_cam" not in arrays:
        return fb
    cam = arrays["canvas_cam"]
    d = np.asarray(cam["depth"], float)
    k = np.asarray(cam["intrinsics"], float)
    wfc = np.asarray(cam["world_from_camera"], float)
    if d.ndim != 2 or k.shape != (3, 3) or wfc.shape != (4, 4):
        return fb
    h, w = d.shape
    r0 = h // 4
    r1 = max(r0 + 1, (3 * h) // 4)
    c0 = w // 4
    c1 = max(c0 + 1, (3 * w) // 4)
    sub = d[r0:r1, c0:c1]
    mask = np.isfinite(sub) & (sub > 0.05) & (sub < 2.5)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    if not np.any(mask) or fx <= 0 or fy <= 0:
        return fb
    rr, cc = np.nonzero(mask)
    rows = rr + r0
    cols = cc + c0
    zc = d[rows, cols]
    pts = np.stack(
        [(cols - float(k[0, 2])) * zc / fx, (rows - float(k[1, 2])) * zc / fy, zc],
        axis=1,
    )
    wz = transform_points(wfc, pts)[:, 2]
    fz = wz[np.isfinite(wz)]
    if fz.size == 0:
        return fb
    med = float(np.median(fz))
    if -0.05 <= med <= 0.35 and (start_z_m is None or med < start_z_m + 0.05):
        return med
    return fb


def derive_safety_bounds(
    spec: Mapping[str, Any],
    arrays: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    *,
    start_z_m: float | None = None,
) -> RoboPaintSafetyBounds:
    """Derive conservative workspace and Z-plunge limits from ``/spec`` and RGB-D."""
    brush = dict(((spec.get("static") or {}).get("brush")) or {})
    stop = (
        brush.get("handle_stop_depth_m")
        or brush.get("holder_stop_depth_m")
        or brush.get("tuft_length_m")
        or DEFAULT_BRUSH_PLUNGE_M
    )
    plunge = max(float(stop), 0.005) + PLUNGE_MARGIN_M
    sz = estimate_canvas_surface_z(arrays, start_z_m=start_z_m)
    return RoboPaintSafetyBounds(
        surface_z_m=round(sz, 6),
        min_z_m=round(sz - plunge, 6),
        max_z_m=WORKSPACE_MAX_Z_M,
        x_range_m=WORKSPACE_X_RANGE_M,
        y_range_m=WORKSPACE_Y_RANGE_M,
        max_plunge_below_surface_m=round(plunge, 6),
    )


def validate_motion_safety(
    *, target_xyz: Sequence[float], bounds: RoboPaintSafetyBounds
) -> tuple[bool, str | None]:
    """Fast (<1 ms) workspace and safe Z-plunge check before submitting a stroke."""
    if len(target_xyz) != 3:
        return (
            False,
            f"safety_bounds_violation: expected 3D target_xyz, got {target_xyz!r}",
        )
    coords = [float(v) for v in target_xyz]
    if not all(math.isfinite(v) for v in coords):
        return False, f"safety_bounds_violation: non-finite target_xyz {target_xyz!r}"
    limits = (
        ("x", coords[0], bounds.x_range_m),
        ("y", coords[1], bounds.y_range_m),
        ("z", coords[2], (bounds.min_z_m, bounds.max_z_m)),
    )
    for ax, val, (lo, hi) in limits:
        if not (lo <= val <= hi):
            return (
                False,
                f"safety_bounds_violation: target {ax}={val:.4f} outside [{lo:.4f}, {hi:.4f}]",
            )
    return True, None


def build_ee_pose_trajectory(
    *,
    start_xyz: Sequence[float],
    start_quaternion_xyzw: Sequence[float],
    primitive: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    xyz: Sequence[float] | None = None,
    quaternion_xyzw: Sequence[float] | None = None,
    dxyz: Sequence[float] | None = None,
    rotation_vector_world: Sequence[float] | None = None,
) -> np.ndarray:
    """Build a ``(count, 7)`` float64 ``[x, y, z, qw, qx, qy, qz]`` trajectory at 20 Hz."""
    from scipy.spatial.transform import Rotation, Slerp

    if type(max_steps) is not int or max_steps < 1:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")
    p0 = np.asarray(start_xyz, float)
    r0 = Rotation.from_quat(np.asarray(start_quaternion_xyzw, float))
    if primitive == "move_pose":
        p1 = p0 if xyz is None else np.asarray(xyz, float)
        r1 = r0 if quaternion_xyzw is None else Rotation.from_quat(quaternion_xyzw)
    elif primitive == "move_delta":
        p1 = p0 + (np.zeros(3) if dxyz is None else np.asarray(dxyz, float))
        r1 = r0
        if rotation_vector_world is not None:
            r1 = Rotation.from_rotvec(rotation_vector_world) * r0
    else:
        raise ValueError(f"unsupported RoboPaint motion primitive: {primitive!r}")
    n = min(max_steps, MAX_ROWS)
    frac = np.arange(1, n + 1, dtype=float) / n
    pos = p0[None, :] + frac[:, None] * (p1 - p0)[None, :]
    rots = Slerp([0.0, 1.0], Rotation.from_quat([r0.as_quat(), r1.as_quat()]))(frac)
    return np.concatenate([pos, rots.as_quat()[:, [3, 0, 1, 2]]], axis=1)


def slice_ee_pose_trajectory(
    path: np.ndarray, micro_slice_steps: int = DEFAULT_MICRO_SLICE_STEPS
) -> list[np.ndarray]:
    """Split ``path`` into micro-slices, merging final tails ``< 4`` rows when possible."""
    if type(micro_slice_steps) is not int or micro_slice_steps < 1:
        raise ValueError(f"micro_slice_steps must be >= 1, got {micro_slice_steps!r}")
    slices = [
        path[i : i + micro_slice_steps] for i in range(0, len(path), micro_slice_steps)
    ]
    if len(slices) >= 2 and len(slices[-1]) < 4 and len(path) >= 4:
        slices[-2] = np.concatenate([slices[-2], slices[-1]], axis=0)
        slices.pop()
    return slices


def execute_ee_pose_motion_with_result(
    env: Any,
    *,
    primitive: str,
    path: np.ndarray,
    cameras: Sequence[str],
    micro_slice_steps: int = DEFAULT_MICRO_SLICE_STEPS,
    video_mode: str = "mp4",
    video_fps: int = DEFAULT_VIDEO_FPS,
    video_cameras: Sequence[str] = DEFAULT_VIDEO_CAMERAS,
    on_slice: Callable[[dict[str, Any]], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], Any]:
    """Stream micro-sliced ``ee_pose`` chunks and return ``(primitive, args, info, final_res)``."""
    from scipy.spatial.transform import Rotation

    dt = 1.0 / CONTROL_HZ
    slices = slice_ee_pose_trajectory(path, micro_slice_steps=micro_slice_steps)
    total_executed = 0
    total_control_steps = 0
    remaining = len(path)
    last_res: Any = None
    last_stopped: Any = None
    for idx, sub in enumerate(slices):
        if idx > 0 and check_cancel is not None:
            check_cancel()
        is_last = idx == len(slices) - 1
        req_cams = (
            tuple(cameras)
            if (is_last or video_mode == "none")
            else tuple(video_cameras)
        )
        req_depth = "last" if is_last else "none"
        sim_video = "none" if video_mode == "dual" else video_mode
        req_video = "both" if len(sub) == 1 and sim_video == "mp4" else sim_video
        res = env.submit(
            "ee_pose",
            sub,
            dt=dt,
            interpolate="linear",
            cameras=req_cams,
            video=req_video,
            video_fps=video_fps,
            depth=req_depth,
            note=f"lento {primitive} {idx + 1}/{len(slices)}",
        )
        last_res = res
        meta = getattr(res, "meta", {}) or {}
        ex = int(meta.get("executed_rows", 0))
        total_executed += ex
        total_control_steps += int(meta.get("control_steps_chunk", 0))
        last_stopped = getattr(res, "stopped", None)
        remaining = 0 if last_stopped is not None else max(0, remaining - len(sub))
        if on_slice is not None:
            on_slice(
                {
                    "videos": dict(getattr(res, "video", None) or {}),
                    "last_rgbs": dict(getattr(res, "last", None) or {}),
                    "proprio_now": (meta.get("proprio") or {}).get("now"),
                    "slice_index": idx,
                    "slice_count": len(slices),
                    "slice_rows": len(sub),
                    "executed_rows": ex,
                    "total_executed_rows": total_executed,
                    "remaining_rows": remaining,
                    "fps": video_fps,
                    "stopped": last_stopped,
                }
            )
        if last_stopped is not None:
            break

    end = path[-1, :3]
    idx, cnt = env.spec()["proprio_groups"]["tcp_pose"][:2]
    act = np.asarray(last_res.meta["proprio"]["now"], float)[idx : idx + cnt]
    qt = Rotation.from_quat(path[-1, 3:][[1, 2, 3, 0]])
    qa = Rotation.from_quat(act[[4, 5, 6, 3]])
    args = {
        "action_type": "ee_pose",
        "rows": len(path),
        "dt_s": dt,
        "target_position_world_m": end.tolist(),
    }
    info = {
        "ok": last_stopped is None and total_executed == len(path),
        "executed_rows": total_executed,
        "requested_rows": len(path),
        "stopped": last_stopped,
        "control_steps": total_control_steps,
        "slice_count": len(slices),
        "final_dist_m": float(np.linalg.norm(end - act[:3])),
        "orientation_error_rad": float((qt * qa.inv()).magnitude()),
        "controller": "eai-standard-2.x-ee_pose",
    }
    return primitive, args, info, last_res


def execute_ee_pose_motion(
    env: Any,
    *,
    primitive: str,
    path: np.ndarray,
    cameras: Sequence[str],
    micro_slice_steps: int = DEFAULT_MICRO_SLICE_STEPS,
    video_mode: str = "mp4",
    video_fps: int = DEFAULT_VIDEO_FPS,
    video_cameras: Sequence[str] = DEFAULT_VIDEO_CAMERAS,
    on_slice: Callable[[dict[str, Any]], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Stream micro-sliced ``ee_pose`` chunks to an ``eai-standard`` server."""
    prim, args, info, _ = execute_ee_pose_motion_with_result(
        env,
        primitive=primitive,
        path=path,
        cameras=cameras,
        micro_slice_steps=micro_slice_steps,
        video_mode=video_mode,
        video_fps=video_fps,
        video_cameras=video_cameras,
        on_slice=on_slice,
        check_cancel=check_cancel,
    )
    return prim, args, info


def load_target_image(target_image: Path | str) -> tuple[Path, str, np.ndarray]:
    """Load, hash, and freeze the fixed target reference RGB image."""
    from PIL import Image

    path = Path(target_image).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RoboPaint target image is missing: {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as img:
        arr = np.ascontiguousarray(np.asarray(img.convert("RGB"), np.uint8)).copy()
    arr.setflags(write=False)
    return path, sha, arr


def validate_service_cameras(spec: dict[str, Any]) -> None:
    """Validate that RoboPaint ``/spec`` advertises all four required cameras."""
    if missing := set(ROBOPAINT_CAMERAS) - spec.get("cameras", {}).keys():
        raise ValueError(
            f"RoboPaint /spec is missing public cameras: {sorted(missing)}"
        )


def _resolve_cal(
    cam: str, spec_c: dict[str, Any], obs_c: dict[str, Any], res_ext: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    raw_k = obs_c.get("intrinsic_cv")
    if raw_k is None:
        raw_k = spec_c.get("intrinsic_cv")
    if raw_k is None:
        raise ValueError(f"camera {cam!r} missing intrinsic_cv")
    raw_ext = obs_c.get("extrinsic_cv")
    if raw_ext is None and cam in res_ext:
        seq = np.asarray(res_ext[cam], float)
        if seq.ndim == 3 and len(seq):
            raw_ext = seq[-1]
        elif seq.ndim == 2:
            raw_ext = seq
    if raw_ext is None:
        raw_ext = spec_c.get("extrinsic_cv") or (spec_c.get("mount") or {}).get(
            "extrinsic_cv"
        )
    if raw_ext is None:
        raise ValueError(f"camera {cam!r} missing extrinsic_cv")
    ext = np.eye(4, dtype=float)
    ext[:3, :4] = np.asarray(raw_ext, float)
    if not np.isfinite(ext).all():
        raise ValueError(f"camera {cam!r} extrinsic_cv is non-finite")
    return np.asarray(raw_k, float), invert_transform(ext)


def _prepare_from_obs_like(
    spec: dict[str, Any], obs: Any, *, task_id: str, validate_depth: bool = False
) -> dict[str, Any]:
    meta = obs.meta
    prop = np.asarray(meta["proprio"]["now"], float)
    ts, tc = spec["proprio_groups"]["tcp_pose"][:2]
    js, jc = spec["proprio_groups"]["joint_pos"][:2]
    tcp = prop[ts : ts + tc]
    joints = prop[js : js + jc]
    if not (np.isfinite(tcp).all() and np.isfinite(joints).all()):
        raise ValueError("RoboPaint proprio contains non-finite values")
    steps = int(meta["control_steps"])
    cam_meta = meta.get("cameras", {})
    last_depth = getattr(obs, "last_depth", None) or {}
    res_ext = getattr(obs, "extrinsic_cv", None) or {}
    arrays, raw_rgbs, sizes = {}, {}, {}
    for cam in ROBOPAINT_CAMERAS:
        rgb = np.array(obs.last[cam], np.uint8, order="C", copy=True)
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"expected RGB for {cam}, got shape {rgb.shape}")
        if cam not in last_depth:
            raise ValueError(f"missing metric depth for {cam}")
        depth = np.array(last_depth[cam], np.float32, order="C", copy=True)
        if depth.shape != rgb.shape[:2]:
            raise ValueError(
                f"depth for {cam} has shape {depth.shape}, expected {rgb.shape[:2]}"
            )
        k, wfc = _resolve_cal(
            cam, spec["cameras"][cam], cam_meta.get(cam) or {}, res_ext
        )
        if validate_depth and (not np.isfinite(depth).all() or np.any(depth < 0)):
            raise ValueError("invalid top-down metric depth map")
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("invalid camera intrinsics matrix")
        if not np.isfinite(wfc).all():
            raise ValueError("invalid camera world_from_camera transform")
        arrays[cam] = {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": np.ascontiguousarray(k).copy(),
            "world_from_camera": np.ascontiguousarray(wfc).copy(),
        }
        sizes[cam] = [int(rgb.shape[1]), int(rgb.shape[0])]
        raw_rgbs[cam] = rgb
    state = {
        "episode_id": str(meta.get("episode", task_id or "robopaint")),
        "observation_id": f"robopaint:{meta.get('calls', 0)}:{steps}",
        "robot": {
            "eef_position_world_m": tcp[:3].tolist(),
            "eef_quaternion_xyzw": tcp[[4, 5, 6, 3]].tolist(),
            "joint_positions_rad": joints.tolist(),
            "gripper_available": False,
            "tool": spec["static"]["brush"],
            "control_steps": steps,
        },
        "native_sizes": sizes,
    }
    return {"state": state, "raw_rgbs": raw_rgbs, "arrays": arrays}


def prepare_step_capture(
    env: Any, *, task_id: str, validate_depth: bool = False
) -> dict[str, Any]:
    """Fetch 4-camera RGB-D + proprio from ``env`` and validate before opening a StepRecord."""
    obs = env.get_obs(cameras=ROBOPAINT_CAMERAS, depth=True, video="none")
    return _prepare_from_obs_like(
        env.spec(), obs, task_id=task_id, validate_depth=validate_depth
    )


def prepare_step_from_result(
    env: Any, res: Any, *, task_id: str, validate_depth: bool = False
) -> dict[str, Any] | None:
    """Build step payload directly from a ``submit()`` result when all 4 RGB-D frames are present."""
    if res is None:
        return None
    meta = getattr(res, "meta", None)
    last = getattr(res, "last", None)
    last_depth = getattr(res, "last_depth", None)
    if not (
        isinstance(meta, Mapping)
        and isinstance(last, Mapping)
        and isinstance(last_depth, Mapping)
    ):
        return None
    if (
        "control_steps" not in meta
        or not isinstance(meta.get("proprio"), Mapping)
        or "now" not in meta["proprio"]
    ):
        return None
    if not all(c in last and c in last_depth for c in ROBOPAINT_CAMERAS):
        return None
    return _prepare_from_obs_like(
        env.spec(), res, task_id=task_id, validate_depth=validate_depth
    )


@dataclass(frozen=True)
class PaintFrame:
    """The committed observation and its five planner views, lazily resized and encoded."""

    record: StepRecord
    raw_rgbs: dict[str, np.ndarray]
    target: np.ndarray
    target_png: bytes | None = None

    @cached_property
    def resized(self) -> dict[str, np.ndarray]:
        """Lazily resize native camera frames to ``512x512`` model previews."""
        from PIL import Image

        sz = (ROBOPAINT_MODEL_IMAGE_SIZE, ROBOPAINT_MODEL_IMAGE_SIZE)
        return {
            cam: np.asarray(
                Image.fromarray(rgb).resize(sz, Image.Resampling.LANCZOS), np.uint8
            )
            for cam, rgb in self.raw_rgbs.items()
        }

    @cached_property
    def _pngs(self) -> tuple[bytes, ...]:
        cam_pngs = tuple(encode_png_bytes(img) for img in self.resized.values())
        tgt_png = (
            self.target_png
            if self.target_png is not None
            else encode_png_bytes(self.target)
        )
        return (*cam_pngs, tgt_png)

    def images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Return ordered image metadata dicts and PNG payloads for the four cameras and target."""
        st = self.record.state
        sz = ROBOPAINT_MODEL_IMAGE_SIZE
        metas = [
            {
                "camera": c,
                "observation_id": st["observation_id"],
                "width": sz,
                "height": sz,
                "native_width": st["native_sizes"][c][0],
                "native_height": st["native_sizes"][c][1],
                "label": CANVAS_CAM_LABEL
                if c == "canvas_cam"
                else f"Current camera: {c}",
            }
            for c in self.raw_rgbs
        ]
        metas.append(
            {
                "camera": "target",
                "observation_id": ROBOPAINT_TARGET_OBSERVATION_ID,
                "width": self.target.shape[1],
                "height": self.target.shape[0],
                "label": TARGET_IMAGE_LABEL,
            }
        )
        return metas, list(self._pngs)
