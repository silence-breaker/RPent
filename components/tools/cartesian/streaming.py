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

"""SE(3) trajectory generation, micro-slicing, Dual-Track buffering, and push streaming."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from components.tools.cartesian.runtime import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_MAX_STEPS,
    DEFAULT_MICRO_SLICE_STEPS,
    MAX_TRAJECTORY_ROWS,
    OBSERVER_CLIP_FPS,
    OBSERVER_CLIP_WINDOW,
    OBSERVER_FRAME_SIZE,
)
from components.tools.cartesian.state_format import (
    CartesianStepFrame,
    StepArtifactRefs,
    encode_png_bytes,
)
from rpent.session import ObsFrame, SessionClock, VideoClip
from rpent.utils.logging import get_logger

logger = get_logger("tools.cartesian.streaming")


@dataclass(frozen=True)
class CartesianSafetyBounds:
    """Workspace XYZ bounds and safe surface plunge limits."""

    surface_z_m: float
    min_z_m: float
    max_z_m: float
    x_range_m: tuple[float, float] = (-0.85, 0.85)
    y_range_m: tuple[float, float] = (-0.85, 0.85)
    max_plunge_below_surface_m: float = 0.03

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


def validate_cartesian_motion(
    *, target_xyz: Sequence[float], bounds: CartesianSafetyBounds
) -> tuple[bool, str | None]:
    """Fast (<1 ms) workspace and safe Z-plunge check before executing a trajectory."""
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


def quat_xyzw_to_wxyz(quat_xyzw: Sequence[float]) -> list[float]:
    """Reorder a quaternion from ``[x, y, z, w]`` to ``[w, x, y, z]``."""
    return [
        float(quat_xyzw[3]),
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
    ]


def quat_wxyz_to_xyzw(quat_wxyz: Sequence[float]) -> list[float]:
    """Reorder a quaternion from ``[w, x, y, z]`` to ``[x, y, z, w]``."""
    return [
        float(quat_wxyz[1]),
        float(quat_wxyz[2]),
        float(quat_wxyz[3]),
        float(quat_wxyz[0]),
    ]


def orientation_error_rad(
    target_wxyz: Sequence[float], actual_wxyz: Sequence[float]
) -> float:
    """Compute geodesic angular distance in radians between two ``[w, x, y, z]`` quats."""
    from scipy.spatial.transform import Rotation

    qt = Rotation.from_quat(quat_wxyz_to_xyzw(target_wxyz))
    qa = Rotation.from_quat(quat_wxyz_to_xyzw(actual_wxyz))
    return float((qt * qa.inv()).magnitude())


def build_se3_trajectory(
    *,
    start_xyz: Sequence[float],
    start_quaternion_xyzw: Sequence[float],
    primitive: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_rows: int = MAX_TRAJECTORY_ROWS,
    xyz: Sequence[float] | None = None,
    quaternion_xyzw: Sequence[float] | None = None,
    dxyz: Sequence[float] | None = None,
    rotation_vector_world: Sequence[float] | None = None,
) -> np.ndarray:
    """Build a ``(count, 7)`` float64 ``[x, y, z, qw, qx, qy, qz]`` SE(3) trajectory."""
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
        raise ValueError(f"unsupported Cartesian motion primitive: {primitive!r}")
    n = min(max_steps, int(max_rows))
    frac = np.arange(1, n + 1, dtype=float) / n
    pos = p0[None, :] + frac[:, None] * (p1 - p0)[None, :]
    rots = Slerp([0.0, 1.0], Rotation.from_quat([r0.as_quat(), r1.as_quat()]))(frac)
    return np.concatenate([pos, rots.as_quat()[:, [3, 0, 1, 2]]], axis=1)


def prepare_cartesian_trajectory(
    action: str,
    *,
    robot_state: Mapping[str, Any],
    bounds: CartesianSafetyBounds,
    args: Mapping[str, Any],
    max_rows: int = MAX_TRAJECTORY_ROWS,
) -> tuple[Sequence[float], np.ndarray | None, str | None]:
    """Validate safety bounds and build a Cartesian SE(3) trajectory for ``action``."""
    start_xyz = robot_state["eef_position_world_m"]
    dxyz = args.get("dxyz") or (0.0, 0.0, 0.0)
    intended = (
        args.get("xyz") or start_xyz
        if action == "move_pose"
        else [float(start_xyz[i]) + float(dxyz[i]) for i in range(3)]
    )
    safe, reason = validate_cartesian_motion(target_xyz=intended, bounds=bounds)
    if not safe:
        return (
            intended,
            None,
            reason or "motion target violates Cartesian workspace safety bounds",
        )
    try:
        path = build_se3_trajectory(
            start_xyz=start_xyz,
            start_quaternion_xyzw=robot_state["eef_quaternion_xyzw"],
            primitive=action,
            max_rows=max_rows,
            **args,
        )
    except (ValueError, TypeError) as exc:
        return intended, None, str(exc)
    return intended, path, None


def slice_se3_trajectory(
    path: np.ndarray, micro_slice_steps: int = DEFAULT_MICRO_SLICE_STEPS
) -> list[np.ndarray]:
    """Split ``path`` into micro-slices, merging trailing tails ``< 4`` rows."""
    if type(micro_slice_steps) is not int or micro_slice_steps < 1:
        raise ValueError(f"micro_slice_steps must be >= 1, got {micro_slice_steps!r}")
    slices = [
        path[i : i + micro_slice_steps] for i in range(0, len(path), micro_slice_steps)
    ]
    if len(slices) >= 2 and len(slices[-1]) < 4 and len(path) >= 4:
        slices[-2] = np.concatenate([slices[-2], slices[-1]], axis=0)
        slices.pop()
    return slices


class DualTrackStreamBuffer:
    """Rolling low-res RGB window emitting deferred ``VideoClip``s for the observer."""

    def __init__(
        self,
        *,
        observer_camera: str | None = "scene_cam",
        frame_size: int = OBSERVER_FRAME_SIZE,
        fps: int = OBSERVER_CLIP_FPS,
        maxlen: int = OBSERVER_CLIP_WINDOW,
    ) -> None:
        self.observer_camera = observer_camera
        self.frame_size = int(frame_size)
        self.fps = int(fps)
        self._window: deque[np.ndarray] = deque(maxlen=int(maxlen))

    def push_observer_frame(
        self,
        obs_rgb: Any,
        *,
        start_step: int = 0,
        end_step: int = 0,
        t_start: float = 0.0,
        t_end: float = 0.0,
    ) -> tuple[VideoClip, ...]:
        """Append one observer RGB frame and return the rolling ``VideoClip``."""
        if obs_rgb is None or not self.observer_camera:
            return ()
        from PIL import Image

        sz = self.frame_size
        arr = np.asarray(obs_rgb, np.uint8)
        if arr.shape[0] != sz or arr.shape[1] != sz:
            arr = np.asarray(
                Image.fromarray(arr).resize((sz, sz), Image.Resampling.BILINEAR),
                np.uint8,
            )
        self._window.append(arr)
        win = tuple(self._window)
        return (
            VideoClip(
                camera=self.observer_camera,
                mp4_bytes=b"",
                fps=self.fps,
                num_frames=max(4, len(win)),
                start_step=start_step,
                end_step=end_step,
                t_start=t_start,
                t_end=t_end,
                frames=win,
            ),
        )


def build_slice_images(
    base_frame: CartesianStepFrame,
    robot_slice: dict[str, Any],
    last_rgbs: Mapping[str, Any],
    *,
    cameras: Sequence[str],
) -> tuple[tuple[bytes, ...], tuple[dict[str, Any], ...]]:
    """Build updated planner PNGs and metadata for an intermediate Dual-Track sample."""
    s_rec = replace(
        base_frame.record, state={**base_frame.record.state, "robot": robot_slice}
    )
    if all(c in last_rgbs for c in cameras):
        s_frame = CartesianStepFrame(
            s_rec,
            {c: np.asarray(last_rgbs[c], np.uint8) for c in cameras},
            model_image_size=base_frame.model_image_size,
            observer_camera=base_frame.observer_camera,
            camera_labels=base_frame.camera_labels,
            static_frames=base_frame.static_frames,
        )
        m_list, p_list = s_frame.images()
        return tuple(p_list), tuple(m_list)
    from PIL import Image

    base_metas, base_pngs = base_frame.images()
    sz = base_frame.model_image_size
    metas = [dict(m) for m in base_metas]
    pngs = list(base_pngs)
    for i, cam in enumerate(cameras):
        if cam not in last_rgbs:
            continue
        arr = np.asarray(last_rgbs[cam], np.uint8)
        resized = (
            arr
            if arr.shape[:2] == (sz, sz)
            else np.asarray(
                Image.fromarray(arr).resize((sz, sz), Image.Resampling.LANCZOS),
                np.uint8,
            )
        )
        pngs[i] = encode_png_bytes(resized)
        metas[i]["native_width"] = int(arr.shape[1])
        metas[i]["native_height"] = int(arr.shape[0])
    return tuple(pngs), tuple(metas)


def build_intermediate_obs_frame(
    chunk: Mapping[str, Any],
    *,
    action: str,
    cameras: Sequence[str],
    started: float,
    t_start: float,
    t_now: float,
    cum_rows: int,
    intended_xyz: Sequence[float],
    base_frame: CartesianStepFrame,
    refs_cache: StepArtifactRefs,
    static_obs_entries: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    clip_buf: DualTrackStreamBuffer,
    state_builder: Callable[
        [str, dict[str, Any], list[dict[str, Any]]], dict[str, Any]
    ],
    control_hz: float = DEFAULT_CONTROL_HZ,
) -> tuple[int, dict[str, Any], dict[str, Any], ObsFrame | None]:
    """Assemble one intermediate Dual-Track ``ObsFrame`` from a slice or push sample."""
    ex_rows = int(chunk.get("executed_rows", chunk.get("slice_rows", 0)))
    end_step = int(chunk.get("total_executed_rows", cum_rows + ex_rows))
    stopped = chunk.get("stopped")
    rem = 0 if stopped is not None else int(chunk.get("remaining_rows", 0))
    elapsed_wall = max(1e-4, time.perf_counter() - started)
    cursor = {
        "action": action,
        "slice_index": int(chunk.get("slice_index", 0)),
        "slice_count": int(chunk.get("slice_count", 1)),
        "executed_rows": end_step,
        "remaining_rows": rem,
        "remaining_s": round(rem / max(1e-6, control_hz), 4),
        "wall_remaining_s": round(rem * (elapsed_wall / max(1, end_step)), 4),
        "target_eef": [round(float(v), 6) for v in intended_xyz],
        "stopped": stopped,
    }
    cmeta = {
        "start_step": cum_rows,
        "end_step": end_step,
        "t_start": t_start,
        "t_end": t_now,
    }
    last_rgbs = chunk.get("last_rgbs") or {}
    if (
        (
            rem <= 0
            and not chunk.get("emit_final", False)
            and not chunk.get("continuous", False)
        )
        or stopped is not None
        or not last_rgbs
    ):
        return end_step, cursor, cmeta, None
    obs_cam = clip_buf.observer_camera
    clips = clip_buf.push_observer_frame(
        last_rgbs.get(obs_cam) if obs_cam else None, **cmeta
    )
    rec = base_frame.record
    robot_slice = deepcopy(rec.state["robot"])
    eef_raw = chunk.get("eef_position_world_m")
    quat_raw = chunk.get("eef_quaternion_xyzw")
    jnt_raw = chunk.get("joint_positions_rad")
    eef = tuple(float(v) for v in eef_raw) if eef_raw is not None else None
    jnt = tuple(float(v) for v in jnt_raw) if jnt_raw is not None else None
    if eef is not None:
        robot_slice["eef_position_world_m"] = list(eef)
    if quat_raw is not None:
        robot_slice["eef_quaternion_xyzw"] = [float(v) for v in quat_raw]
    if jnt is not None:
        robot_slice["joint_positions_rad"] = list(jnt)
    refs = refs_cache.refs_for_step(rec, cameras, extra_items=static_obs_entries)
    st = state_builder(rec.state["observation_id"], robot_slice, refs)
    s_imgs, s_metas = build_slice_images(
        base_frame, robot_slice, last_rgbs, cameras=cameras
    )
    obs_frame = ObsFrame(
        t=t_now,
        images=s_imgs,
        image_metas=s_metas,
        state=st,
        eef_pos=eef,
        joint_pos=jnt,
        videos=clips,
        motion_cursor=cursor,
        changed=True,
    )
    return end_step, cursor, cmeta, obs_frame


class ContinuousCameraStreamer:
    """Push-mode asynchronous camera & proprio poller for real-robot continuous controllers."""

    def __init__(
        self,
        *,
        sample_fn: Callable[[], Mapping[str, Any] | None],
        emit_fn: Callable[[Mapping[str, Any]], None],
        fps_hz: float = 4.0,
        clock: SessionClock | None = None,
    ) -> None:
        if not math.isfinite(fps_hz) or fps_hz <= 0:
            raise ValueError("fps_hz must be finite and positive")
        self._sample_fn = sample_fn
        self._emit_fn = emit_fn
        self._interval_s = 1.0 / float(fps_hz)
        self._clock = clock
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples_pushed = 0

    @property
    def samples_pushed(self) -> int:
        """Number of continuous camera snapshots emitted so far."""
        return self._samples_pushed

    def start(self) -> ContinuousCameraStreamer:
        """Launch the background sampling daemon thread."""
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run,
                name="rpent-cartesian-camera-stream",
                daemon=True,
            )
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            t0 = self._clock.now() if self._clock is not None else time.monotonic()
            try:
                sample = self._sample_fn()
                if sample is not None:
                    self._emit_fn(sample)
                    self._samples_pushed += 1
            except Exception as exc:
                logger.debug("ContinuousCameraStreamer poll skipped: %s", exc)
            dt = (
                self._clock.now() if self._clock is not None else time.monotonic()
            ) - t0
            self._stop_ev.wait(timeout=max(0.005, self._interval_s - max(0.0, dt)))

    def stop(self, *, timeout_s: float = 2.0) -> None:
        """Signal the background streamer to stop and join its worker thread."""
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def __enter__(self) -> ContinuousCameraStreamer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()
