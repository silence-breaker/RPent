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

"""EnvState-backed RGB-D capture, calibration, safety bounds, and lazy image helpers."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from components.tools.lento import encode_png_bytes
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
    r0, r1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    c0, c1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    sub = d[r0:r1, c0:c1]
    mask = np.isfinite(sub) & (sub > 0.05) & (sub < 2.5)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    if not np.any(mask) or fx <= 0 or fy <= 0:
        return fb
    rr, cc = np.nonzero(mask)
    rows, cols = rr + r0, cc + c0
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
                "static": True,
            }
        )
        return metas, list(self._pngs)
