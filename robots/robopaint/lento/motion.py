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

"""20 Hz micro-sliced trajectory execution and Dual-Track observer clip buffer."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np

from components.tools.lento import StepArtifactRefs, encode_png_bytes
from robots.robopaint.lento.observation import (
    ROBOPAINT_CAMERAS,
    ROBOPAINT_MODEL_IMAGE_SIZE,
    PaintFrame,
    RoboPaintSafetyBounds,
    validate_motion_safety,
)
from rpent.session import ObservationRing, ObsFrame, SessionClock, StepRecord, VideoClip
from rpent.tools.toolkit import ToolCancelled

CONTROL_HZ = 20
MAX_ROWS = 200
DEFAULT_MAX_STEPS = 20
DEFAULT_MICRO_SLICE_STEPS = 80
DUAL_SLICE_CAMERAS = ("canvas_cam", "scene_cam")
DUAL_OBSERVER_CAMERA = "scene_cam"
DUAL_OBSERVER_VIDEO_SIZE = 256
DUAL_OBSERVER_VIDEO_FPS = 4
DUAL_OBSERVER_WINDOW_FRAMES = 6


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


def prepare_motion_trajectory(
    action: str,
    *,
    robot_state: Mapping[str, Any],
    bounds: RoboPaintSafetyBounds,
    args: Mapping[str, Any],
) -> tuple[Sequence[float], np.ndarray | None, str | None]:
    """Validate safety bounds and build a 20 Hz ``ee_pose`` trajectory for ``action``."""
    start_xyz = robot_state["eef_position_world_m"]
    dxyz = args.get("dxyz") or (0.0, 0.0, 0.0)
    intended = (
        args.get("xyz") or start_xyz
        if action == "move_pose"
        else [float(start_xyz[i]) + float(dxyz[i]) for i in range(3)]
    )
    safe, reason = validate_motion_safety(target_xyz=intended, bounds=bounds)
    if not safe:
        return (
            intended,
            None,
            reason or "motion target violates RoboPaint safety bounds",
        )
    try:
        path = build_ee_pose_trajectory(
            start_xyz=start_xyz,
            start_quaternion_xyzw=robot_state["eef_quaternion_xyzw"],
            primitive=action,
            **args,
        )
    except (ValueError, TypeError) as exc:
        return intended, None, str(exc)
    return intended, path, None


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


class DualTrackClipBuffer:
    """Rolling ``256x256`` ``scene_cam`` window emitting deferred MP4 ``VideoClip``s."""

    def __init__(self, *, maxlen: int = DUAL_OBSERVER_WINDOW_FRAMES) -> None:
        self._window: deque[np.ndarray] = deque(maxlen=maxlen)

    def push_scene_frame(
        self,
        scene_rgb: Any,
        *,
        start_step: int = 0,
        end_step: int = 0,
        t_start: float = 0.0,
        t_end: float = 0.0,
    ) -> tuple[VideoClip, ...]:
        """Append one ``scene_cam`` RGB frame and return the rolling ``VideoClip``."""
        if scene_rgb is None:
            return ()
        from PIL import Image

        sz = DUAL_OBSERVER_VIDEO_SIZE
        arr = np.asarray(scene_rgb, np.uint8)
        if arr.shape[0] != sz or arr.shape[1] != sz:
            arr = np.asarray(
                Image.fromarray(arr).resize((sz, sz), Image.Resampling.BILINEAR),
                np.uint8,
            )
        self._window.append(arr)
        win = tuple(self._window)
        return (
            VideoClip(
                camera=DUAL_OBSERVER_CAMERA,
                mp4_bytes=b"",
                fps=DUAL_OBSERVER_VIDEO_FPS,
                num_frames=max(4, len(win)),
                start_step=start_step,
                end_step=end_step,
                t_start=t_start,
                t_end=t_end,
                frames=win,
            ),
        )


def build_slice_images(
    base_frame: PaintFrame,
    robot_slice: dict[str, Any],
    last_rgbs: Mapping[str, Any],
) -> tuple[tuple[bytes, ...], tuple[dict[str, Any], ...]]:
    """Build the 5 planner PNGs for an intermediate Dual-Track micro-slice."""
    s_rec: StepRecord = replace(
        base_frame.record, state={**base_frame.record.state, "robot": robot_slice}
    )
    if all(c in last_rgbs for c in ROBOPAINT_CAMERAS):
        s_frame = PaintFrame(
            s_rec,
            {c: np.asarray(last_rgbs[c], np.uint8) for c in ROBOPAINT_CAMERAS},
            base_frame.target,
            target_png=base_frame.target_png,
        )
        m_list, p_list = s_frame.images()
        return tuple(p_list), tuple(m_list)
    from PIL import Image

    base_metas, base_pngs = base_frame.images()
    sz = ROBOPAINT_MODEL_IMAGE_SIZE
    metas = [dict(m) for m in base_metas]
    pngs = list(base_pngs)
    for i, cam in enumerate(ROBOPAINT_CAMERAS):
        if cam not in last_rgbs:
            continue
        arr = np.asarray(last_rgbs[cam], np.uint8)
        resized = np.asarray(
            Image.fromarray(arr).resize((sz, sz), Image.Resampling.LANCZOS),
            np.uint8,
        )
        pngs[i] = encode_png_bytes(resized)
        metas[i]["native_width"] = int(arr.shape[1])
        metas[i]["native_height"] = int(arr.shape[0])
    return tuple(pngs), tuple(metas)


def _build_slice_observer_frame(
    chunk: Mapping[str, Any],
    *,
    action: str,
    started: float,
    t_start: float,
    t_now: float,
    cum_rows: int,
    intended_xyz: Sequence[float],
    base_frame: PaintFrame,
    refs_cache: StepArtifactRefs,
    target_extra: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    proprio_groups: Mapping[str, Sequence[int]],
    clip_buf: DualTrackClipBuffer,
    state_builder: Callable[
        [str, dict[str, Any], list[dict[str, Any]]], dict[str, Any]
    ],
) -> tuple[int, dict[str, Any], dict[str, Any], ObsFrame | None]:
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
        "remaining_s": round(rem / CONTROL_HZ, 4),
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
    if rem <= 0 or stopped is not None or not last_rgbs:
        return end_step, cursor, cmeta, None
    clips = clip_buf.push_scene_frame(last_rgbs.get(DUAL_OBSERVER_CAMERA), **cmeta)
    ts, tc = int(proprio_groups["tcp_pose"][0]), int(proprio_groups["tcp_pose"][1])
    js, jc = int(proprio_groups["joint_pos"][0]), int(proprio_groups["joint_pos"][1])
    prop = chunk.get("proprio_now")
    eef: tuple[float, ...] | None = None
    jnt: tuple[float, ...] | None = None
    rec = base_frame.record
    robot_slice = deepcopy(rec.state["robot"])
    if prop is not None and len(prop) >= max(ts + tc, js + jc):
        tcp = prop[ts : ts + tc]
        eef = tuple(float(v) for v in tcp[:3])
        jnt = tuple(float(v) for v in prop[js : js + jc])
        robot_slice["eef_position_world_m"] = list(eef)
        robot_slice["eef_quaternion_xyzw"] = [float(tcp[v]) for v in (4, 5, 6, 3)]
        robot_slice["joint_positions_rad"] = list(jnt)
    refs = refs_cache.refs_for_step(rec, ROBOPAINT_CAMERAS, extra_items=target_extra)
    st = state_builder(rec.state["observation_id"], robot_slice, refs)
    s_imgs, s_metas = build_slice_images(base_frame, robot_slice, last_rgbs)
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


def execute_ee_pose_motion(
    env: Any,
    *,
    primitive: str,
    path: np.ndarray,
    cameras: Sequence[str] = ROBOPAINT_CAMERAS,
    micro_slice_steps: int = DEFAULT_MICRO_SLICE_STEPS,
    slice_cameras: Sequence[str] = DUAL_SLICE_CAMERAS,
    on_slice: Callable[[dict[str, Any]], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], Any]:
    """Stream Dual-Track micro-sliced ``ee_pose`` chunks with ``video='none'``."""
    from scipy.spatial.transform import Rotation

    dt = 1.0 / CONTROL_HZ
    slices = slice_ee_pose_trajectory(path, micro_slice_steps=micro_slice_steps)
    total_executed = total_control_steps = 0
    remaining = len(path)
    last_res: Any = None
    last_stopped: Any = None
    for idx, sub in enumerate(slices):
        if idx > 0 and check_cancel is not None:
            check_cancel()
        is_last = idx == len(slices) - 1
        req_cams = tuple(cameras) if is_last else tuple(slice_cameras)
        req_depth = "last" if is_last else "none"
        res = env.submit(
            "ee_pose",
            sub,
            dt=dt,
            interpolate="linear",
            cameras=req_cams,
            video="none",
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
                    "last_rgbs": dict(getattr(res, "last", None) or {}),
                    "proprio_now": (meta.get("proprio") or {}).get("now"),
                    "slice_index": idx,
                    "slice_count": len(slices),
                    "slice_rows": len(sub),
                    "executed_rows": ex,
                    "total_executed_rows": total_executed,
                    "remaining_rows": remaining,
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


def run_streamed_motion(
    env: Any,
    *,
    action: str,
    path: np.ndarray,
    intended_xyz: Sequence[float],
    started: float,
    point: dict[str, Any] | None,
    micro_slice_steps: int,
    clock: SessionClock,
    obs_ring: ObservationRing,
    base_frame: PaintFrame,
    refs_cache: StepArtifactRefs,
    target_extra: tuple[tuple[str, str, str, str | None, np.ndarray], ...],
    clip_buf: DualTrackClipBuffer,
    state_builder: Callable[
        [str, dict[str, Any], list[dict[str, Any]]], dict[str, Any]
    ],
    check_cancel: Callable[[], None],
    notify_step: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute a Dual-Track micro-sliced motion and assemble its deferred commit payload."""
    payload: dict[str, Any] = {"motion_attempted": True, "_started": started}
    if point is not None:
        payload["grounding"] = point
    groups = env.spec()["proprio_groups"]
    slice_t0, cum_rows = [clock.now()], [0]
    final_clip_meta, last_cursor = [{}], [{}]

    def _on_slice(chunk: dict[str, Any]) -> None:
        t_now, t_start = clock.now(), slice_t0[0]
        slice_t0[0] = t_now
        end_step, cursor, cmeta, obs_frame = _build_slice_observer_frame(
            chunk,
            action=action,
            started=started,
            t_start=t_start,
            t_now=t_now,
            cum_rows=cum_rows[0],
            intended_xyz=intended_xyz,
            base_frame=base_frame,
            refs_cache=refs_cache,
            target_extra=target_extra,
            proprio_groups=groups,
            clip_buf=clip_buf,
            state_builder=state_builder,
        )
        cum_rows[0], last_cursor[0], final_clip_meta[0] = end_step, cursor, cmeta
        if obs_frame is not None:
            obs_ring.push(obs_frame, apply_gate=False)

    try:
        prim, native_args, ex, last_res = execute_ee_pose_motion(
            env,
            primitive=action,
            path=path,
            cameras=ROBOPAINT_CAMERAS,
            micro_slice_steps=micro_slice_steps,
            on_slice=_on_slice,
            check_cancel=check_cancel,
        )
        if notify_step is not None:
            notify_step(
                {
                    "action": action,
                    "target_xyz": [float(v) for v in intended_xyz],
                    "execution": ex,
                    "t": clock.now(),
                }
            )
        payload.update(
            status="completed" if ex.get("ok") else "execution_failed",
            native_tool=prim,
            native_arguments=native_args,
            execution=ex,
            _submit_result=last_res,
            _clip_meta=final_clip_meta[0],
            _motion_cursor=last_cursor[0],
        )
    except ToolCancelled as exc:
        payload.update(
            status="interrupted",
            error=str(exc),
            _clip_meta=final_clip_meta[0],
            _motion_cursor=last_cursor[0],
        )
    except Exception as exc:
        payload.update(
            status="infrastructure_error", error=f"{type(exc).__name__}: {exc}"
        )
    return payload
