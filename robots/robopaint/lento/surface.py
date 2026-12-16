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

"""Four-primitive Toolkit surface for RoboPaint backed by RPent EnvState."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from components.tools.lento import state_format as sf
from robots.robopaint.env_client import RoboPaintEnvClient
from robots.robopaint.lento import observation as obs_mod
from rpent.dashboard.events import DashboardEventSink
from rpent.session import (
    EnvState,
    ObservationRing,
    ObsFrame,
    SessionClock,
    StepRecord,
    VideoClip,
)
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.toolkit import ToolCancelled, ToolLimitExceeded
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("robopaint_lento_toolkit")
ROBOPAINT_CAMERAS = obs_mod.ROBOPAINT_CAMERAS


def _to_tuple(v: Any) -> Any:
    return tuple(v) if isinstance(v, list) else v


Vec3 = Annotated[
    tuple[sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat], BeforeValidator(_to_tuple)
]
Quat4 = Annotated[
    tuple[sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat],
    BeforeValidator(_to_tuple),
]
RoboPaintCamera = Literal["canvas_cam", "scene_cam", "side_cam", "practice_cam"]
MaxSteps = Annotated[int, Field(gt=0, le=obs_mod.MAX_ROWS, strict=True)]


class RoboPaintMolmoTarget(BaseModel):
    """Molmo-grounded visible surface target in a RoboPaint camera image."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    query: Annotated[str, Field(min_length=1)] = Field(
        description="Visual target point description."
    )
    camera: RoboPaintCamera = "canvas_cam"
    offset_xyz: Vec3 = (0.0, 0.0, 0.0)


class LentoRoboPaintToolkit(Toolkit):
    """RoboPaint toolkit exposing 4 primitives + data.* + observe over RPent EnvState."""

    _act_tool_names = frozenset({"move_pose", "move_delta", "ground", "finish"})

    def __init__(
        self,
        *,
        env: RoboPaintEnvClient,
        target_image: Path | str,
        dashboard_events: DashboardEventSink,
        task_instruction: str = "",
        task_id: str = "robopaint",
        pointing_mode: Literal["molmo", "none"] = "molmo",
        molmo_client: Any = None,
        max_data_bytes: int = obs_mod.ROBOPAINT_MAX_DATA_BYTES,
        state_output_dir: Path | str | None = None,
        collect_python: str | None = None,
        observation_ring: ObservationRing | None = None,
        session_clock: SessionClock | None = None,
        owned_inference_context: Any = None,
        micro_slice_steps: int = obs_mod.DEFAULT_MICRO_SLICE_STEPS,
        video_fps: int = obs_mod.DEFAULT_VIDEO_FPS,
        video_mode: Literal["mp4", "dual", "frames", "none"] = "mp4",
    ) -> None:
        if pointing_mode not in {"molmo", "none"}:
            raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")
        if pointing_mode == "molmo" and molmo_client is None:
            raise ValueError("pointing_mode='molmo' requires a molmo_client")
        if type(micro_slice_steps) is not int or micro_slice_steps < 1:
            raise ValueError("micro_slice_steps must be a positive integer")
        if type(video_fps) is not int or video_fps < 1:
            raise ValueError("video_fps must be a positive integer")
        if video_mode not in {"mp4", "dual", "frames", "none"}:
            raise ValueError(f"unsupported video_mode: {video_mode!r}")
        obs_mod.validate_service_cameras(env.spec())
        tpath, tsha, trgb = obs_mod.load_target_image(target_image)
        self._target_path = tpath
        self._target_sha256 = tsha
        self._target_rgb = trgb
        self._target_png = sf.encode_png_bytes(trgb)
        self._target_meta = {
            "camera": "target",
            "observation_id": obs_mod.ROBOPAINT_TARGET_OBSERVATION_ID,
            "width": int(trgb.shape[1]),
            "height": int(trgb.shape[0]),
            "label": obs_mod.TARGET_IMAGE_LABEL,
        }
        self._micro_slice_steps = micro_slice_steps
        self._video_fps = video_fps
        self._video_mode = video_mode
        self._scene_window: deque[np.ndarray] = deque(
            maxlen=obs_mod.DUAL_OBSERVER_WINDOW_FRAMES
        )
        self._env = env
        self._task_id = task_id
        self._pointing_mode = pointing_mode
        self._molmo_client = molmo_client
        self._collect_python = collect_python
        self._owned_ctx = owned_inference_context
        self._clock = session_clock if session_clock is not None else SessionClock()
        self._obs_ring = (
            observation_ring
            if observation_ring is not None
            else ObservationRing(size=8)
        )
        self._ring_cache_valid = False
        self._closed = False
        self._acts_since_observe = False
        self._safety_bounds: obs_mod.RoboPaintSafetyBounds | None = None
        self._state_lock = threading.RLock()
        self._stop_reason: str | None = None
        self._actions_executed = 0
        self._captures = 0
        self._measurements: list[dict[str, Any]] = []
        self._task_instruction = task_instruction.strip() or str(
            env.spec().get("task_text") or "RoboPaint"
        )
        state = EnvState(Path(state_output_dir or get_output_dir()))
        if state.save("target.png", self._target_rgb, step=None) is None:
            raise OSError("failed to save target.png")
        tgt_id = obs_mod.ROBOPAINT_TARGET_OBSERVATION_ID
        self._target_extra = ((tgt_id, "target", "rgb", None, self._target_rgb),)
        self._refs = sf.StepArtifactRefs(max_bytes=max_data_bytes)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=None,
            action_model_available=False,
        )
        pose = self._move_pose_molmo
        ground = self._ground_molmo
        if pointing_mode != "molmo":
            pose = self._move_pose_numeric
            ground = None
        meas = "accumulated grounding measurements." if ground else "Always empty."
        ds_desc = (
            "Read-only current-state dict: observation_id, robot, semantic_map (null), "
            f"measurements ({meas}), observation_refs, environment_terminal, control_steps."
        )
        ds = replace(self.data_state, description=ds_desc)
        actions = [pose, self.move_delta, *([ground] if ground else []), self.finish]
        self._available_primitives = [a.name for a in actions]
        for item in (*actions, ds, self.data_read, self.observe):
            self.add_tool(item)
        init = self._capture({"action": "init"})
        self._last_published_step_idx = init.step_idx
        self._last_observed_step = init.step_idx

    def _register_common_tools(self) -> None:
        return

    @property
    def max_data_bytes(self) -> int:
        """Return the configured byte cap for cached step observation arrays."""
        return self._refs.max_bytes

    @property
    def is_state_unknown(self) -> bool:
        """Return whether the latest motion or recapture left robot state uncertain."""
        return self._stop_reason == "execution_state_unknown"

    @property
    def observation_ring(self) -> ObservationRing:
        """Return the ``ObservationRing`` storing post-stroke RoboPaint frames."""
        return self._obs_ring

    @property
    def session_clock(self) -> SessionClock:
        """Return the monotonic ``SessionClock`` used for observation timestamps."""
        return self._clock

    @property
    def safety_bounds(self) -> obs_mod.RoboPaintSafetyBounds:
        """Return cached workspace and safe Z-plunge limits for ``EmbodiedSafetyGate``."""
        if self._safety_bounds is None:
            self._safety_bounds = obs_mod.derive_safety_bounds(self._env.spec())
        return self._safety_bounds

    def workspace_safety_bounds(self) -> dict[str, Any]:
        """Expose RoboPaint brush/workspace safety bounds for pre-execution gating."""
        return self.safety_bounds.to_dict()

    def _publish_step(self, record: StepRecord) -> None:
        if record.step_idx > self._last_published_step_idx:
            super()._publish_step(record)
            self._last_published_step_idx = record.step_idx

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Block closed calls, delegate to ``Toolkit.execute_tool``, and lock on uncertainty."""
        is_act = name in self._act_tool_names and name in self._tools
        if is_act and self._closed:
            return sf.cancelled_result(RuntimeError("Toolkit is closed."))
        if (
            is_act
            and name == "move_pose"
            and self._pointing_mode == "molmo"
            and "xyz" in input_dict
        ):
            res = self._serialized_arg_error(sf.MOLMO_DIRECT_XYZ_ERROR)
        else:
            try:
                res = super().execute_tool(name, input_dict)
            except BaseException:
                if is_act:
                    self._stop_reason = "execution_state_unknown"
                raise
            bad = (
                is_act
                and not res.execution_uncertain
                and res.data.get("error") == f"bad arguments for {name}"
                and "errors" in res.data
            )
            if bad:
                res = self._serialized_arg_error(
                    f"bad arguments for {name}: {res.data['errors']}"
                )
        if res.execution_uncertain:
            self._stop_reason = "execution_state_unknown"
        return res

    def _serialized_arg_error(self, message: str) -> ToolResult:
        try:
            with self.tool_operation(readonly=True), self._state_lock:
                return self._arg_error(message)
        except ToolLimitExceeded as exc:
            return ToolResult(data={"error": str(exc), "code": "tool_limit"})
        except ToolCancelled as exc:
            return sf.cancelled_result(exc)

    def _build_state_dict(
        self,
        *,
        obs_id: str | None,
        robot: dict[str, Any] | None,
        refs: list[dict[str, Any]],
        task_success: bool = False,
        env_terminal: bool = False,
        rec: StepRecord | None = None,
    ) -> dict[str, Any]:
        st: dict[str, Any] = {
            "schema": sf.STATE_SCHEMA,
            "task": self._task_instruction,
            "available_primitives": list(self._available_primitives),
            "pointing_mode": "molmo" if self._pointing_mode == "molmo" else "astra",
            "observation_id": obs_id,
            "robot": robot,
            "semantic_map": None,
            "measurements": deepcopy(self._measurements),
            "actions_executed": self._actions_executed,
            "task_success": task_success,
            "observation_refs": refs,
            "environment_terminal": env_terminal,
        }
        if rec is not None and robot is not None:
            st["episode_id"] = rec.state["episode_id"]
            st["control_steps"] = robot["control_steps"]
            st["step_idx"] = rec.step_idx
        return st

    def _build_video_clips(
        self,
        videos: Mapping[str, Any] | None,
        *,
        fps: int,
        num_frames: int = 0,
        start_step: int = 0,
        end_step: int = 0,
        t_start: float = 0.0,
        t_end: float = 0.0,
        allowed_cameras: tuple[str, ...] | None = None,
    ) -> tuple[VideoClip, ...]:
        if not videos:
            return ()
        return tuple(
            VideoClip(
                camera=str(cam),
                mp4_bytes=bytes(raw),
                fps=fps,
                num_frames=num_frames,
                start_step=start_step,
                end_step=end_step,
                t_start=t_start,
                t_end=t_end,
            )
            for cam, raw in videos.items()
            if (allowed_cameras is None or str(cam) in allowed_cameras)
            and isinstance(raw, (bytes, bytearray, memoryview))
            and raw
        )

    def _dual_scene_clips(
        self,
        scene_rgb: Any,
        *,
        start_step: int = 0,
        end_step: int = 0,
        t_start: float = 0.0,
        t_end: float = 0.0,
    ) -> tuple[VideoClip, ...]:
        if self._video_mode != "dual" or scene_rgb is None:
            return ()
        from PIL import Image

        sz = obs_mod.DUAL_OBSERVER_VIDEO_SIZE
        arr = np.asarray(scene_rgb, np.uint8)
        if arr.shape[0] != sz or arr.shape[1] != sz:
            arr = np.asarray(
                Image.fromarray(arr).resize((sz, sz), Image.Resampling.BILINEAR),
                np.uint8,
            )
        self._scene_window.append(arr)
        win = tuple(self._scene_window)
        return (
            VideoClip(
                camera=obs_mod.DUAL_OBSERVER_CAMERA,
                mp4_bytes=b"",
                fps=obs_mod.DUAL_OBSERVER_VIDEO_FPS,
                num_frames=max(4, len(win)),
                start_step=start_step,
                end_step=end_step,
                t_start=t_start,
                t_end=t_end,
                frames=win,
            ),
        )

    def _slice_images(
        self,
        rec: StepRecord,
        robot_slice: dict[str, Any],
        last_rgbs: Mapping[str, Any],
    ) -> tuple[tuple[bytes, ...], tuple[dict[str, Any], ...]]:
        s_rec = replace(rec, state={**rec.state, "robot": robot_slice})
        if all(c in last_rgbs for c in ROBOPAINT_CAMERAS):
            s_frame = obs_mod.PaintFrame(
                s_rec,
                {c: np.asarray(last_rgbs[c], np.uint8) for c in ROBOPAINT_CAMERAS},
                self._target_rgb,
                target_png=self._target_png,
            )
            m_list, p_list = s_frame.images()
            return tuple(p_list), tuple(m_list)
        from PIL import Image

        base_metas, base_pngs = self._frame.images()
        sz = obs_mod.ROBOPAINT_MODEL_IMAGE_SIZE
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
            pngs[i] = sf.encode_png_bytes(resized)
            metas[i]["native_width"] = int(arr.shape[1])
            metas[i]["native_height"] = int(arr.shape[0])
        return tuple(pngs), tuple(metas)

    def _commit_prepared(
        self,
        prep: dict[str, Any],
        *,
        command: dict[str, Any],
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
        videos: Mapping[str, Any] | None = None,
        clip_meta: Mapping[str, Any] | None = None,
        motion_cursor: Mapping[str, Any] | None = None,
    ) -> StepRecord:
        arrays = prep["arrays"]
        mp4_items = {
            str(cam): bytes(raw)
            for cam, raw in (videos or {}).items()
            if isinstance(raw, (bytes, bytearray, memoryview)) and raw
        }
        with self._state_lock:
            if result is not None:
                self._refs.check_capacity(
                    sum(a.nbytes for c in arrays.values() for a in c.values())
                )
            with self.state.record_step(
                state=prep["state"],
                command=command,
                result=result or {},
                elapsed_s=round(elapsed_s, 4),
                extras={"task": self._task_instruction},
            ) as step:
                for cam, raw in mp4_items.items():
                    if self.state.save(f"{cam}.mp4", raw) is None:
                        raise OSError(f"failed to save {cam}.mp4")
                if not mp4_items or self._video_mode == "dual":
                    for cam, rgb in prep["raw_rgbs"].items():
                        if self.state.save(f"{cam}.png", rgb) is None:
                            raise OSError(f"failed to save {cam}.png")
            rec = self.state.get(step)
            self._refs.clear(keep_step=step)
            self._refs.put_step(step, arrays)
            refs = self._refs.refs_for_step(
                rec, ROBOPAINT_CAMERAS, extra_items=self._target_extra
            )
            frame = obs_mod.PaintFrame(
                rec,
                prep["raw_rgbs"],
                self._target_rgb,
                target_png=self._target_png,
            )
            self._frame = frame
            robot = deepcopy(rec.state["robot"])
            if self._safety_bounds is None:
                sz = float(robot["eef_position_world_m"][2])
                self._safety_bounds = obs_mod.derive_safety_bounds(
                    self._env.spec(), arrays, start_z_m=sz
                )
            st = self._build_state_dict(
                obs_id=rec.state["observation_id"], robot=robot, refs=refs, rec=rec
            )
            eef = tuple(float(v) for v in robot["eef_position_world_m"])
            jnt = tuple(float(v) for v in robot["joint_positions_rad"])
            cmeta = dict(clip_meta or {})
            if self._video_mode == "dual":
                clips = self._dual_scene_clips(
                    prep["raw_rgbs"].get(obs_mod.DUAL_OBSERVER_CAMERA),
                    start_step=int(cmeta.get("start_step", 0)),
                    end_step=int(cmeta.get("end_step", 0)),
                    t_start=float(cmeta.get("t_start", 0.0)),
                    t_end=float(cmeta.get("t_end", self._clock.now())),
                )
            else:
                clips = self._build_video_clips(
                    mp4_items,
                    fps=int(cmeta.get("fps", self._video_fps)),
                    num_frames=int(cmeta.get("num_frames", 0)),
                    start_step=int(cmeta.get("start_step", 0)),
                    end_step=int(cmeta.get("end_step", 0)),
                    t_start=float(cmeta.get("t_start", 0.0)),
                    t_end=float(cmeta.get("t_end", 0.0)),
                )
            if clips and self._video_mode != "dual":
                imgs: tuple[bytes, ...] = (self._target_png,)
                metas: tuple[dict[str, Any], ...] = (dict(self._target_meta),)
            else:
                meta_list, png_list = frame.images()
                imgs, metas = tuple(png_list), tuple(meta_list)
            obs_frame = ObsFrame(
                t=self._clock.now(),
                images=imgs,
                image_metas=metas,
                state=st,
                eef_pos=eef,
                joint_pos=jnt,
                frame_ref=None,
                videos=clips,
                motion_cursor=dict(motion_cursor or {}),
                changed=True,
            )
            self._obs_ring.push(obs_frame, apply_gate=False)
            self._ring_cache_valid = True
            self._captures += 1
            return rec

    def _capture(self, command: dict[str, Any]) -> StepRecord:
        prep = obs_mod.prepare_step_capture(
            self._env,
            task_id=self._task_id,
            validate_depth=self._pointing_mode == "molmo",
        )
        return self._commit_prepared(prep, command=command)

    def _snapshot_state(
        self,
        *,
        task_status: dict[str, Any] | None = None,
        check_status: bool = True,
        fallback_id: str | None = None,
        allow_missing: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            rec = self._frame.record
            if task_status is None and check_status and not self.is_state_unknown:
                task_status = self._env.task_status()
            try:
                v = self._env.last_verdict
                refs = self._refs.refs_for_step(
                    rec, ROBOPAINT_CAMERAS, extra_items=self._target_extra
                )
                robot = deepcopy(rec.state["robot"])
                oid = rec.state["observation_id"]
            except Exception as exc:
                if not allow_missing:
                    raise
                logger.warning("Failed to prepare the last observation: %s", exc)
                v, robot, refs, oid = None, None, [], fallback_id
            return self._build_state_dict(
                obs_id=oid,
                robot=robot,
                refs=refs,
                task_success=bool(v and v["task_success"]),
                env_terminal=bool(task_status and task_status.get("episode_done")),
            )

    def _fail(
        self,
        reason: str,
        error: str,
        *,
        summary: str | None = None,
        obs_id: str | None = None,
        started: float | None = None,
        state: dict[str, Any] | None = None,
        motion: dict[str, Any] | None = None,
        images: bool = False,
    ) -> ToolResult:
        unknown = reason == "execution_state_unknown"
        if unknown:
            self._stop_reason = reason
        oid = (
            str(self._frame.record.state.get("observation_id") or "")
            if obs_id is None
            else obs_id
        )
        st = state
        if st is None:
            st = self._snapshot_state(
                check_status=False, allow_missing=True, fallback_id=oid
            )
        term = sf.format_terminal_record(
            stop_reason=reason, status="failure", summary=summary or error
        )
        if images:
            return ToolResult(
                data={"state": st, "images": [], **term}, execution_uncertain=unknown
            )
        if motion is not None:
            return ToolResult(
                data={"result": motion, "state": st, **term},
                execution_uncertain=unknown,
            )
        status = "infrastructure_error" if unknown else "execution_failed"
        return sf.format_non_motion_receipt(
            status,
            error,
            obs_id or oid,
            st,
            started=started or time.perf_counter(),
            terminal=term,
            uncertain=unknown,
        )

    def _unknown_error(self, started: float, *, images: bool = False) -> ToolResult:
        return self._fail(
            "execution_state_unknown",
            "previous infrastructure error left physical state unknown; no action executed",
            summary="Previous infrastructure error left physical state unknown.",
            started=started,
            images=images,
        )

    def _arg_error(self, message: str) -> ToolResult:
        started = time.perf_counter()
        if self.is_state_unknown:
            return self._unknown_error(started)
        try:
            oid = self._frame.record.state["observation_id"]
            return sf.format_non_motion_receipt(
                "argument_error", message, oid, self._snapshot_state()
            )
        except ToolCancelled as exc:
            return sf.cancelled_result(
                exc, state_certain=self._recapture_after_cancel()
            )
        except Exception as exc:
            return self._fail(
                "execution_state_unknown",
                f"{type(exc).__name__}: {exc}",
                obs_id=None,
                started=started,
            )

    def _check_terminal(self, started: float) -> ToolResult | None:
        if self.is_state_unknown:
            return self._unknown_error(started)
        fin = self._stop_reason == "finish_requested"
        if fin:
            st: dict[str, Any] = {}
        elif self._stop_reason == "environment_terminal":
            st = {"episode_done": True}
        else:
            st = self._env.task_status()
        if not fin and not st.get("episode_done"):
            return None
        self._stop_reason = "finish_requested" if fin else "environment_terminal"
        err = (
            "episode already finished; no action executed"
            if fin
            else "episode terminal; no action executed"
        )
        msg = (
            "Episode already finished; no further actions accepted."
            if fin
            else "Environment reached terminal state."
        )
        return self._fail(
            self._stop_reason,
            err,
            summary=msg,
            started=started,
            state=self._snapshot_state(task_status=st),
        )

    def _recapture_after_cancel(self) -> bool:
        with self._state_lock:
            if self._closed or self.is_state_unknown:
                return False
            try:
                self._capture({"action": "post_cancel_recapture"})
                return True
            except Exception as exc:
                logger.warning("Failed to recapture after cancellation: %s", exc)
                self._stop_reason = "execution_state_unknown"
                return False

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Commit post-motion observation captures and return refreshed state to the sandbox."""
        if "_motion" not in result:
            return ToolResult(data=result)
        motion = dict(result["_motion"])
        status: dict[str, Any] | None = None
        started = motion.pop("_started")
        last_res = motion.pop("_submit_result", None)
        clip_meta = motion.pop("_clip_meta", None)
        cursor = motion.pop("_motion_cursor", None)
        prev = self._frame.record.state["observation_id"]
        interrupted = motion["status"] == "interrupted"
        if not interrupted:
            self._actions_executed += 1

        def _mark_infra(err: str) -> None:
            if "error" in motion and "execution_error" not in motion:
                motion["execution_error"] = motion["error"]
            motion.update(status="infrastructure_error", error=err)

        try:
            val_depth = self._pointing_mode == "molmo"
            prep = obs_mod.prepare_step_from_result(
                self._env,
                last_res,
                task_id=self._task_id,
                validate_depth=val_depth,
            )
            if prep is None:
                prep = obs_mod.prepare_step_capture(
                    self._env, task_id=self._task_id, validate_depth=val_depth
                )
            motion.update(
                observation_id=prep["state"]["observation_id"],
                elapsed_s=time.perf_counter() - started,
            )
            if not interrupted and motion["status"] != "infrastructure_error":
                try:
                    status = self._env.task_status()
                except ToolCancelled as exc:
                    interrupted = True
                    motion.update(status="interrupted", error=str(exc))
                except Exception as exc:
                    _mark_infra(
                        f"post-motion status query failed: {type(exc).__name__}: {exc}"
                    )
            self._commit_prepared(
                prep,
                command=command,
                result=motion,
                elapsed_s=elapsed_s,
                videos=getattr(last_res, "video", None),
                clip_meta=clip_meta,
                motion_cursor=cursor,
            )
        except Exception as exc:
            motion["observation_id"] = prev
            motion.setdefault("elapsed_s", time.perf_counter() - started)
            _mark_infra(f"post-motion capture failed: {exc}")
            try:
                self._record_receipt(command, motion, capture_failed=True)
            except Exception as write_err:
                logger.error("Failed to record capture error: %s", write_err)

        if interrupted:
            certain = motion["status"] == "interrupted"
            if not certain:
                self._stop_reason = "execution_state_unknown"
            msg = motion.get("execution_error", motion["error"])
            return sf.cancelled_result(ToolCancelled(msg), state_certain=certain)
        if motion.get("status") == "infrastructure_error":
            return self._fail(
                "execution_state_unknown", motion["error"], obs_id=prev, motion=motion
            )
        data = {"result": motion, "state": self._snapshot_state(task_status=status)}
        if status and status.get("episode_done"):
            self._stop_reason = "environment_terminal"
            term = sf.format_terminal_record(
                stop_reason=self._stop_reason,
                status="failure",
                summary="RoboPaint service reached terminal state.",
            )
            data.update(term)
        return ToolResult(data=data)

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Return metadata and PNG bytes from the valid ``ObservationRing`` cache or current frame."""
        with self._state_lock:
            if self._ring_cache_valid:
                snap = self._obs_ring.snapshot(now_t=self._clock.now())
                if (
                    snap is not None
                    and len(snap.frame.images) == len(ROBOPAINT_CAMERAS) + 1
                ):
                    return list(snap.frame.image_metas), list(snap.frame.images)
            return self._frame.images()

    def solved(self) -> bool | None:
        """Return cached grading success when known, or ``None`` for deferred grading."""
        v = None if self.is_state_unknown else self._env.last_verdict
        return None if v is None else bool(v["task_success"])

    def evaluation_metrics(self, *, success: bool | None = None) -> dict[str, Any]:
        """Collect RoboPaint run metrics and deferred-grading inputs for finalization."""
        del success
        env = self._env
        v = env.last_verdict
        rec = self._frame.record
        arts = v.get("artifacts") if v else None
        copied = (
            dict(arts)
            if isinstance(arts, dict)
            else {"native_verdict": None, "episode_video": None}
        )
        out: dict[str, Any] = {
            "protocol": env.protocol,
            "environment_meta": dict(env.environment_meta),
            "has_local_grader": env.has_local_grader,
            "grading_pending": v is None,
            "is_state_unknown": self.is_state_unknown,
            "control_steps": v.get("control_steps")
            if v
            else rec.state["robot"]["control_steps"],
            "actions_executed": self._actions_executed,
            "observation_captures": self._captures,
            "model_camera_size": obs_mod.ROBOPAINT_MODEL_IMAGE_SIZE,
            "camera_sizes": {
                **rec.state["native_sizes"],
                "target": list(self._target_rgb.shape[1::-1]),
            },
            "target_image": str(self._target_path),
            "target_image_sha256": self._target_sha256,
            "native_verdict": v.get("native_verdict") if v else None,
            "copied_artifacts": copied,
            "collect_script": str(env.collect_script) if env.collect_script else None,
            "data_dir": str(env.data_dir) if env.data_dir else None,
            "collect_timeout": env.collect_timeout,
            "grading_episode": env.grading_episode,
            "collect_python": self._collect_python,
        }
        if v and "video_copy_error" in v:
            out["video_copy_error"] = v["video_copy_error"]
        return out

    def _record_receipt(
        self,
        command: dict[str, Any],
        result: dict[str, Any],
        *,
        capture_failed: bool = False,
    ) -> None:
        rec = self._frame.record
        extras: dict[str, Any] = {
            "task": self._task_instruction,
            "observation_step": rec.step_idx,
        }
        if capture_failed:
            extras["capture_failed"] = True
        with self.state.record_step(
            state=rec.state,
            command=command,
            result=result,
            elapsed_s=round(result["elapsed_s"], 4),
            extras=extras,
        ):
            pass

    def _run_action(
        self, action: str, *, target: RoboPaintMolmoTarget | None = None, **args: Any
    ) -> ToolResult:
        with self._state_lock:
            started = time.perf_counter()
            before = self._frame.record
            obs_id = before.state["observation_id"]
            attempted = False
            counted = False
            try:
                if (early := self._check_terminal(started)) is not None:
                    return early
                attempted = True
                self._acts_since_observe = True
                pt = None
                if target is not None:
                    try:
                        pt = sf.ground_on_step(
                            before,
                            self._refs,
                            camera=target.camera,
                            cameras=ROBOPAINT_CAMERAS,
                            molmo_client=self._molmo_client,
                            query=target.query,
                            is_still_current=lambda: (
                                self._frame.record.step_idx == before.step_idx
                            ),
                        )
                    except (ValueError, TypeError) as exc:
                        return self._arg_error(str(exc))
                    if pt.get("found"):
                        self._measurements.append(deepcopy(pt))

                if action == "finish":
                    res: dict[str, Any] = {
                        "status": "completed",
                        "task_success": False,
                        "grading_pending": True,
                        "finish_requested": args["status"],
                        "summary": args["summary"],
                        "motion_attempted": False,
                        "observation_id": obs_id,
                    }
                elif action == "ground":
                    assert pt is not None
                    st = "completed" if pt["found"] else "localization_failed"
                    res = {**pt, "status": st, "motion_attempted": False}
                elif pt is not None and not pt["found"]:
                    res = {
                        "status": "localization_failed",
                        "grounding": pt,
                        "error": pt.get("error") or "target not localized",
                        "motion_attempted": False,
                        "observation_id": obs_id,
                    }
                else:
                    return self._dispatch_motion(
                        action,
                        before=before,
                        target=target,
                        point=pt,
                        started=started,
                        args=args,
                    )

                self._actions_executed += 1
                counted = True
                res["elapsed_s"] = time.perf_counter() - started
                cmd = {"action": action, **args}
                if target is not None:
                    cmd["target"] = target.model_dump(mode="json")
                self._record_receipt(cmd, res)
                data = {"result": res, "state": self._snapshot_state()}
                if action == "finish":
                    self._stop_reason = "finish_requested"
                    data.update(
                        sf.format_terminal_record(stop_reason=self._stop_reason, **args)
                    )
                return ToolResult(data=data)
            except ToolCancelled as exc:
                return sf.cancelled_result(
                    exc, state_certain=self._recapture_after_cancel()
                )
            except Exception as exc:
                if attempted and not counted:
                    self._actions_executed += 1
                return self._fail(
                    "execution_state_unknown",
                    f"{type(exc).__name__}: {exc}",
                    obs_id=obs_id,
                    started=started,
                )

    def _dispatch_motion(
        self,
        action: str,
        *,
        before: StepRecord,
        target: RoboPaintMolmoTarget | None,
        point: dict[str, Any] | None,
        started: float,
        args: dict[str, Any],
    ) -> ToolResult:
        if point is not None:
            assert target is not None
            args["xyz"] = (
                np.asarray(point["world_xyz"], float) + target.offset_xyz
            ).tolist()
        start_xyz = before.state["robot"]["eef_position_world_m"]
        dxyz = args.get("dxyz") or (0.0, 0.0, 0.0)
        if action == "move_pose":
            intended = args.get("xyz") or start_xyz
        else:
            intended = [float(start_xyz[i]) + float(dxyz[i]) for i in range(3)]
        safe, reason = obs_mod.validate_motion_safety(
            target_xyz=intended, bounds=self.safety_bounds
        )
        if not safe:
            return self._arg_error(
                reason or "motion target violates RoboPaint safety bounds"
            )
        try:
            q_now = before.state["robot"]["eef_quaternion_xyzw"]
            path = obs_mod.build_ee_pose_trajectory(
                start_xyz=start_xyz,
                start_quaternion_xyzw=q_now,
                primitive=action,
                **args,
            )
        except (ValueError, TypeError) as exc:
            return self._arg_error(str(exc))
        payload: dict[str, Any] = {"motion_attempted": True, "_started": started}
        if point is not None:
            payload["grounding"] = point
        self._ring_cache_valid = False
        groups = self._env.spec()["proprio_groups"]
        ts, tc = int(groups["tcp_pose"][0]), int(groups["tcp_pose"][1])
        js, jc = int(groups["joint_pos"][0]), int(groups["joint_pos"][1])
        slice_t0 = [self._clock.now()]
        cum_rows = [0]
        final_clip_meta: list[dict[str, Any]] = [{}]
        last_cursor: list[dict[str, Any]] = [{}]

        def _on_slice(chunk: dict[str, Any]) -> None:
            t_now = self._clock.now()
            t_start = slice_t0[0]
            slice_t0[0] = t_now
            s_rows = int(chunk.get("slice_rows", 0))
            ex_rows = int(chunk.get("executed_rows", s_rows))
            start_step = cum_rows[0]
            end_step = int(chunk.get("total_executed_rows", start_step + ex_rows))
            cum_rows[0] = end_step
            stopped = chunk.get("stopped")
            rem = 0 if stopped is not None else int(chunk.get("remaining_rows", 0))
            elapsed_wall = max(1e-4, time.perf_counter() - started)
            wall_rem_s = round(rem * (elapsed_wall / max(1, end_step)), 4)
            cursor = {
                "action": action,
                "slice_index": int(chunk.get("slice_index", 0)),
                "slice_count": int(chunk.get("slice_count", 1)),
                "executed_rows": end_step,
                "remaining_rows": rem,
                "remaining_s": round(rem / obs_mod.CONTROL_HZ, 4),
                "wall_remaining_s": wall_rem_s,
                "target_eef": [round(float(v), 6) for v in intended],
                "stopped": stopped,
            }
            last_cursor[0] = cursor
            fps = int(chunk.get("fps", self._video_fps))
            frame_rows = ex_rows if stopped is not None else s_rows
            nframes = (
                max(1, round(frame_rows * fps / obs_mod.CONTROL_HZ))
                if frame_rows
                else 0
            )
            cmeta = {
                "fps": fps,
                "num_frames": nframes,
                "start_step": start_step,
                "end_step": end_step,
                "t_start": t_start,
                "t_end": t_now,
            }
            final_clip_meta[0] = cmeta
            if rem <= 0 or stopped is not None:
                return
            last_rgbs = chunk.get("last_rgbs") or {}
            if self._video_mode == "dual":
                clips = self._dual_scene_clips(
                    last_rgbs.get(obs_mod.DUAL_OBSERVER_CAMERA),
                    start_step=start_step,
                    end_step=end_step,
                    t_start=t_start,
                    t_end=t_now,
                )
            else:
                clips = self._build_video_clips(chunk.get("videos"), **cmeta)
            has_all_rgbs = all(c in last_rgbs for c in ROBOPAINT_CAMERAS)
            if (
                not clips
                and not has_all_rgbs
                and not (self._video_mode == "dual" and last_rgbs)
            ):
                return
            prop = chunk.get("proprio_now")
            eef: tuple[float, ...] | None = None
            jnt: tuple[float, ...] | None = None
            rec = self._frame.record
            robot_slice = deepcopy(rec.state["robot"])
            if prop is not None and len(prop) >= max(ts + tc, js + jc):
                tcp = prop[ts : ts + tc]
                eef = tuple(float(v) for v in tcp[:3])
                jnt = tuple(float(v) for v in prop[js : js + jc])
                robot_slice["eef_position_world_m"] = list(eef)
                robot_slice["eef_quaternion_xyzw"] = [
                    float(tcp[v]) for v in (4, 5, 6, 3)
                ]
                robot_slice["joint_positions_rad"] = list(jnt)
            refs = self._refs.refs_for_step(
                rec, ROBOPAINT_CAMERAS, extra_items=self._target_extra
            )
            st = self._build_state_dict(
                obs_id=rec.state["observation_id"], robot=robot_slice, refs=refs
            )
            if clips and self._video_mode != "dual":
                s_imgs: tuple[bytes, ...] = (self._target_png,)
                s_metas: tuple[dict[str, Any], ...] = (dict(self._target_meta),)
            else:
                s_imgs, s_metas = self._slice_images(rec, robot_slice, last_rgbs)
            self._obs_ring.push(
                ObsFrame(
                    t=t_now,
                    images=s_imgs,
                    image_metas=s_metas,
                    state=st,
                    eef_pos=eef,
                    joint_pos=jnt,
                    videos=clips,
                    motion_cursor=cursor,
                    changed=True,
                ),
                apply_gate=False,
            )

        try:
            prim, native_args, ex, last_res = (
                obs_mod.execute_ee_pose_motion_with_result(
                    self._env,
                    primitive=action,
                    path=path,
                    cameras=ROBOPAINT_CAMERAS,
                    micro_slice_steps=self._micro_slice_steps,
                    video_mode=self._video_mode,
                    video_fps=self._video_fps,
                    on_slice=_on_slice,
                    check_cancel=self.raise_if_cancelled,
                )
            )
            if self.has_act_step_observer:
                ev = {
                    "action": action,
                    "target_xyz": [float(v) for v in intended],
                    "execution": ex,
                    "t": self._clock.now(),
                }
                self.notify_act_step(ev)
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
        return ToolResult(data={"_motion": payload})

    def _run_move_pose(
        self,
        *,
        xyz: Vec3 | None,
        target: RoboPaintMolmoTarget | None,
        quaternion_xyzw: Quat4 | None,
        max_steps: int,
    ) -> ToolResult:
        if xyz is None and target is None and quaternion_xyzw is None:
            return self._arg_error("provide xyz, target or quaternion_xyzw")
        if quaternion_xyzw is not None and not sf.is_unit_quaternion(quaternion_xyzw):
            return self._arg_error("quaternion_xyzw must be unit length")
        pos = list(xyz) if xyz is not None else None
        return self._run_action(
            "move_pose",
            target=target,
            xyz=pos,
            quaternion_xyzw=quaternion_xyzw,
            max_steps=max_steps,
        )

    @tool(name="move_pose")
    def _move_pose_molmo(
        self,
        target: RoboPaintMolmoTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        max_steps: MaxSteps = obs_mod.DEFAULT_MAX_STEPS,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Stream one Molmo-grounded 20 Hz brush-tip pose target (max 200 steps)."""
        return self._run_move_pose(
            xyz=None,
            target=target,
            quaternion_xyzw=quaternion_xyzw,
            max_steps=max_steps,
        )

    @tool(name="move_pose")
    def _move_pose_numeric(
        self,
        xyz: Vec3 | None = None,
        quaternion_xyzw: Quat4 | None = None,
        max_steps: MaxSteps = obs_mod.DEFAULT_MAX_STEPS,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Stream one numeric 20 Hz brush-tip pose target in world meters (max 200 steps)."""
        return self._run_move_pose(
            xyz=xyz, target=None, quaternion_xyzw=quaternion_xyzw, max_steps=max_steps
        )

    @tool
    def move_delta(
        self,
        dxyz: Vec3 = (0.0, 0.0, 0.0),
        rotation_vector_world: Vec3 | None = None,
        max_steps: MaxSteps = obs_mod.DEFAULT_MAX_STEPS,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Stream a relative world-frame displacement [dx,dy,dz] and/or rotation at 20 Hz."""
        if not any(dxyz) and (
            rotation_vector_world is None or not any(rotation_vector_world)
        ):
            return self._arg_error("provide a nonzero dxyz or rotation_vector_world")
        return self._run_action(
            "move_delta",
            dxyz=dxyz,
            rotation_vector_world=rotation_vector_world,
            max_steps=max_steps,
        )

    @tool(name="ground", readonly=True)
    def _ground_molmo(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: RoboPaintCamera = "canvas_cam",
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Localize one visible surface point matching ``query`` via Molmo."""
        return self._run_action(
            "ground", target=RoboPaintMolmoTarget(query=query, camera=camera)
        )

    @tool(readonly=True)
    def finish(
        self,
        status: Literal["success", "stuck"],
        summary: str,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """End the agent phase so the external service can grade the live sheet."""
        return self._run_action("finish", status=status, summary=summary)

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read-only snapshot of current RoboPaint state."""
        try:
            return ToolResult(data=self._snapshot_state())
        except ToolCancelled as exc:
            return sf.cancelled_result(
                exc, state_certain=self._recapture_after_cancel()
            )

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array without mutating host state."""
        with self._state_lock:
            return ToolResult(data=self._refs.read_wire(ref))

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only read-only snapshot of current cached RoboPaint state and 5 PNGs."""
        with self._state_lock:
            if self.is_state_unknown:
                return self._unknown_error(time.perf_counter(), images=True)
            try:
                frame = self._frame
                step = frame.record.step_idx
                if self._acts_since_observe or step != self._last_observed_step:
                    self._refs.clear(keep_step=step)
                    self._last_observed_step = step
                    self._acts_since_observe = False
                st = self._snapshot_state()
            except ToolCancelled as exc:
                if not self._recapture_after_cancel():
                    return self._fail("execution_state_unknown", str(exc), images=True)
                return sf.cancelled_result(exc, state_certain=True)
        metas, pngs = frame.images()
        return ToolResult(data={"state": st, "images": metas}, images=pngs)

    def close(self) -> None:
        """Close the toolkit and underlying RoboPaint HTTP service client."""
        try:
            super().close()
        finally:
            self._closed = True
            for label, target in (
                ("env client", self._env),
                ("InferenceContext", self._owned_ctx),
            ):
                if target is None:
                    continue
                try:
                    target.close()
                except Exception as exc:
                    logger.warning("failed to close RoboPaint %s: %s", label, exc)
