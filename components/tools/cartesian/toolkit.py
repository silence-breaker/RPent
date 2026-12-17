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

"""Reusable model-agnostic Cartesian SE(3) Dual-Track Toolkit for sims and real robots."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.cartesian.dispatch import (
    build_arg_error_result,
    build_observe_result,
    dispatch_cartesian_action,
    execute_guarded_tool,
    recapture_after_cancel,
    register_cartesian_tools,
    serialized_arg_error,
    validate_move_pose_error,
)
from components.tools.cartesian.execution import (
    commit_prepared_step,
    finalize_motion_result,
    format_cartesian_error,
    run_micro_sliced_motion,
    snapshot_cartesian_state,
    start_continuous_stream_helper,
)
from components.tools.cartesian.runtime import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_MAX_STEPS,
    DEFAULT_MICRO_SLICE_STEPS,
)
from components.tools.cartesian.state_format import (
    CartesianStepFrame,
    ExplanationText,
    FiniteFloat,
    MaxSteps,
    MolmoGroundTarget,
    Quat4,
    StepArtifactRefs,
    Vec3,
    build_cartesian_state_dict,
    cancelled_result,
)
from components.tools.cartesian.streaming import (
    CartesianSafetyBounds,
    ContinuousCameraStreamer,
    DualTrackStreamBuffer,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState, ObservationRing, SessionClock, StepRecord
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("tools.cartesian.toolkit")
_DEFAULT_MAX_DATA_BYTES = 512 * 1024 * 1024


class CartesianRobotToolkit(Toolkit):
    """Shared Cartesian SE(3) Dual-Track toolkit for multi-simulators and real robots."""

    def __init__(
        self,
        *,
        dashboard_events: DashboardEventSink,
        cameras: Sequence[str],
        default_ground_camera: str | None = None,
        observer_camera: str | None = "scene_cam",
        slice_cameras: Sequence[str] | None = None,
        task_instruction: str = "",
        pointing_mode: Literal["molmo", "none"] = "molmo",
        molmo_client: Any = None,
        supports_gripper: bool = False,
        max_data_bytes: int = _DEFAULT_MAX_DATA_BYTES,
        model_image_size: int = 512,
        camera_labels: Mapping[str, str] | None = None,
        state_output_dir: Path | str | None = None,
        observation_ring: ObservationRing | None = None,
        session_clock: SessionClock | None = None,
        owned_inference_context: Any = None,
        micro_slice_steps: int = DEFAULT_MICRO_SLICE_STEPS,
        control_hz: float = DEFAULT_CONTROL_HZ,
        capture_initial: bool = True,
    ) -> None:
        cams = tuple(str(c) for c in cameras if str(c))
        if not cams:
            raise ValueError("cameras must contain at least one camera name")
        if pointing_mode not in {"molmo", "none"}:
            raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")
        if pointing_mode == "molmo" and molmo_client is None:
            raise ValueError("pointing_mode='molmo' requires a molmo_client")
        if type(micro_slice_steps) is not int or micro_slice_steps < 1:
            raise ValueError("micro_slice_steps must be a positive integer")
        self._cameras = cams
        self._default_ground_camera = default_ground_camera or cams[0]
        if self._default_ground_camera not in cams:
            raise ValueError("default_ground_camera must be in cameras")
        self._observer_camera = observer_camera
        self._slice_cameras = tuple(
            slice_cameras
            if slice_cameras is not None
            else (c for c in (cams[0], observer_camera) if c is not None and c in cams)
        ) or (cams[0],)
        self._pointing_mode, self._molmo_client = pointing_mode, molmo_client
        self._supports_gripper = bool(supports_gripper)
        self._model_image_size = int(model_image_size)
        self._camera_labels = dict(camera_labels or {})
        self._micro_slice_steps, self._control_hz = micro_slice_steps, float(control_hz)
        self._owned_ctx = owned_inference_context
        self._clock = session_clock if session_clock is not None else SessionClock()
        self._obs_ring = (
            observation_ring
            if observation_ring is not None
            else ObservationRing(size=8)
        )
        self._clip_buf = DualTrackStreamBuffer(observer_camera=observer_camera)
        self._refs = StepArtifactRefs(max_bytes=max_data_bytes)
        self._state_lock = threading.RLock()
        self._stop_reason: str | None = None
        self._safety_bounds: CartesianSafetyBounds | None = None
        self._actions_executed = self._captures = 0
        self._measurements: list[dict[str, Any]] = []
        self._task_instruction = task_instruction.strip() or "Cartesian Robot"
        self._ring_cache_valid = self._closed = self._acts_since_observe = False
        self._frame: CartesianStepFrame
        self._last_observed_step = -1
        self._act_tool_names = frozenset(
            {
                "move_pose",
                "move_delta",
                *({"actuate_gripper"} if self._supports_gripper else ()),
                *({"ground"} if pointing_mode == "molmo" else ()),
                "finish",
            }
        )
        env_state = EnvState(Path(state_output_dir or get_output_dir()))
        self._prepare_env_state_assets(env_state)
        super().__init__(
            dashboard_events=dashboard_events,
            state=env_state,
            memory=None,
            action_model_available=False,
        )
        self._register_tools()
        if capture_initial:
            self._initialize_session()

    def _register_tools(self) -> None:
        self._available_primitives = register_cartesian_tools(
            cameras=self._cameras,
            default_ground_camera=self._default_ground_camera,
            pointing_mode=self._pointing_mode,
            supports_gripper=self._supports_gripper,
            move_pose_molmo=self._move_pose_molmo,
            move_pose_numeric=self._move_pose_numeric,
            move_delta=self.move_delta,
            actuate_gripper=self.actuate_gripper,
            ground_molmo=self._ground_molmo,
            finish=self.finish,
            data_state=self.data_state,
            data_read=self.data_read,
            observe=self.observe,
            add_tool_fn=self.add_tool,
        )

    def _initialize_session(self) -> None:
        init = self._capture({"action": "init"})
        self._last_observed_step = init.step_idx

    @property
    def observation_ring(self) -> ObservationRing:
        """Return the ``ObservationRing`` receiving synchronous and streaming frames."""
        return self._obs_ring

    @property
    def session_clock(self) -> SessionClock:
        """Return the shared monotonic ``SessionClock`` for this toolkit."""
        return self._clock

    @property
    def safety_bounds(self) -> CartesianSafetyBounds:
        """Return the calibrated workspace and Z-plunge safety bounds."""
        if self._safety_bounds is None:
            raise RuntimeError("CartesianRobotToolkit bounds have not been initialized")
        return self._safety_bounds

    def workspace_safety_bounds(self) -> dict[str, Any]:
        """Return serialized bounds for ``EmbodiedSafetyGate`` validation."""
        return self.safety_bounds.to_dict()

    @property
    def is_state_unknown(self) -> bool:
        """Whether an earlier infrastructure error left robot state unverified."""
        return self._stop_reason == "execution_state_unknown"

    def _capture_driver_step(self, command: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _capture_step_from_submit(self, submit_result: Any) -> dict[str, Any] | None:
        del submit_result
        return None

    def _submit_trajectory_slice(
        self,
        *,
        primitive: str,
        slice_rows: np.ndarray,
        slice_index: int,
        slice_count: int,
        slice_cameras: Sequence[str],
        is_last: bool,
    ) -> Mapping[str, Any]:
        raise NotImplementedError

    def _execute_gripper_command(
        self, action: Literal["open", "close"] | float
    ) -> dict[str, Any]:
        raise NotImplementedError("gripper actuation not supported on this robot")

    def _query_task_status(self) -> dict[str, Any]:
        return {}

    def _query_last_verdict(self) -> Mapping[str, Any] | None:
        return None

    def _prepare_env_state_assets(self, env_state: EnvState) -> None:
        del env_state

    def _static_observation_entries(
        self,
    ) -> tuple[tuple[str, str, str, str | None, np.ndarray], ...]:
        return ()

    def _static_frame_entries(
        self,
    ) -> tuple[tuple[str, np.ndarray, bytes | None, dict[str, Any]], ...]:
        return ()

    def _extra_state_fields(self) -> dict[str, Any]:
        return {}

    def _on_record_finish(self, status: str, summary: str) -> None:
        del status, summary

    def _close_driver(self) -> None:
        return

    def _derive_safety_bounds(self, prep: Mapping[str, Any]) -> CartesianSafetyBounds:
        sz = max(
            0.0,
            round(float(prep["state"]["robot"]["eef_position_world_m"][2]) - 0.10, 6),
        )
        return CartesianSafetyBounds(
            surface_z_m=sz, min_z_m=round(sz - 0.03, 6), max_z_m=1.2
        )

    def execute_tool(self, name: str, input_dict: dict) -> ToolResult:
        """Execute a tool call while guarding Molmo-mode XYZ use and unknown state."""
        return execute_guarded_tool(
            name=name,
            input_dict=input_dict,
            act_tool_names=self._act_tool_names,
            closed=self._closed,
            pointing_mode=self._pointing_mode,
            super_execute_fn=super().execute_tool,
            serialized_arg_error_fn=self._serialized_arg_error,
            set_unknown_fn=lambda: setattr(
                self, "_stop_reason", "execution_state_unknown"
            ),
        )

    def _serialized_arg_error(self, message: str) -> ToolResult:
        return serialized_arg_error(
            message,
            tool_op_fn=self.tool_operation,
            lock=self._state_lock,
            arg_error_fn=self._arg_error,
        )

    def _build_state_from_args(
        self,
        obs_id: str | None,
        robot: dict[str, Any] | None,
        refs: list[dict[str, Any]],
        *,
        task_success: bool = False,
        env_terminal: bool = False,
        rec: StepRecord | None = None,
    ) -> dict[str, Any]:
        return build_cartesian_state_dict(
            task_instruction=self._task_instruction,
            available_primitives=self._available_primitives,
            pointing_mode=self._pointing_mode,
            obs_id=obs_id,
            robot=robot,
            measurements=self._measurements,
            actions_executed=self._actions_executed,
            refs=refs,
            task_success=task_success,
            env_terminal=env_terminal,
            rec=rec,
            extra_fields=self._extra_state_fields(),
        )

    def _commit_prepared(
        self, prep: dict[str, Any], *, command: dict[str, Any], **kw: Any
    ) -> StepRecord:
        with self._state_lock:
            rec, frame, bounds = commit_prepared_step(
                prep,
                env_state=self.state,
                refs_cache=self._refs,
                obs_ring=self._obs_ring,
                clock=self._clock,
                cameras=self._cameras,
                observer_camera=self._observer_camera,
                model_image_size=self._model_image_size,
                camera_labels=self._camera_labels,
                static_obs_entries=self._static_observation_entries(),
                static_frame_entries=self._static_frame_entries(),
                task_instruction=self._task_instruction,
                safety_bounds=self._safety_bounds,
                derive_bounds_fn=self._derive_safety_bounds,
                state_builder=lambda o, r, rf, s: self._build_state_from_args(
                    o, r, rf, rec=s
                ),
                clip_buf=self._clip_buf,
                command=command,
                **kw,
            )
            self._frame, self._safety_bounds = frame, bounds
            self._ring_cache_valid = True
            self._captures += 1
            return rec

    def _capture(self, command: dict[str, Any]) -> StepRecord:
        return self._commit_prepared(
            self._capture_driver_step(command), command=command
        )

    def _snapshot_state(self, **kw: Any) -> dict[str, Any]:
        with self._state_lock:
            return snapshot_cartesian_state(
                frame=self._frame,
                refs_cache=self._refs,
                cameras=self._cameras,
                static_obs_entries=self._static_observation_entries(),
                is_state_unknown=self.is_state_unknown,
                query_status_fn=self._query_task_status,
                query_verdict_fn=self._query_last_verdict,
                state_builder=self._build_state_from_args,
                **kw,
            )

    def _fail(self, reason: str, error: str, **kw: Any) -> ToolResult:
        return format_cartesian_error(
            reason,
            error,
            frame=self._frame,
            snapshot_fn=self._snapshot_state,
            set_unknown_fn=lambda: setattr(
                self, "_stop_reason", "execution_state_unknown"
            ),
            **kw,
        )

    def _unknown_error(self, started: float, *, images: bool = False) -> ToolResult:
        msg = "previous infrastructure error left physical state unknown; no action executed"
        return self._fail(
            "execution_state_unknown", msg, started=started, images=images
        )

    def _arg_error(self, message: str) -> ToolResult:
        return build_arg_error_result(
            message,
            is_state_unknown=self.is_state_unknown,
            frame=self._frame,
            unknown_error_fn=self._unknown_error,
            snapshot_fn=self._snapshot_state,
            recapture_fn=self._recapture_after_cancel,
            fail_fn=self._fail,
        )

    def _recapture_after_cancel(self) -> bool:
        with self._state_lock:
            return recapture_after_cancel(
                closed=self._closed,
                is_state_unknown=self.is_state_unknown,
                capture_fn=self._capture,
                set_unknown_fn=lambda: setattr(
                    self, "_stop_reason", "execution_state_unknown"
                ),
                log_warning_fn=logger.warning,
            )

    def start_continuous_camera_stream(
        self,
        *,
        sample_fn: Callable[[], Mapping[str, Any] | None],
        action: str,
        intended_xyz: Sequence[float],
        started: float,
        base_frame: CartesianStepFrame,
        fps_hz: float = 4.0,
    ) -> tuple[ContinuousCameraStreamer, list[dict[str, Any]], list[dict[str, Any]]]:
        """Start push-mode ``ContinuousCameraStreamer`` publishing frames into ``obs_ring``."""
        return start_continuous_stream_helper(
            sample_fn=sample_fn,
            action=action,
            intended_xyz=intended_xyz,
            started=started,
            base_frame=base_frame,
            cameras=self._cameras,
            control_hz=self._control_hz,
            clock=self._clock,
            obs_ring=self._obs_ring,
            refs_cache=self._refs,
            static_obs_entries=self._static_observation_entries(),
            clip_buf=self._clip_buf,
            state_builder=self._build_state_from_args,
            fps_hz=fps_hz,
        )

    def _execute_cartesian_motion(
        self,
        *,
        action: str,
        path: np.ndarray,
        intended_xyz: Sequence[float],
        started: float,
        point: dict[str, Any] | None,
        base_frame: CartesianStepFrame,
    ) -> dict[str, Any]:
        """Execute ``path`` via micro-sliced pull driver (override for continuous controllers)."""
        return run_micro_sliced_motion(
            action=action,
            path=path,
            intended_xyz=intended_xyz,
            started=started,
            point=point,
            base_frame=base_frame,
            cameras=self._cameras,
            slice_cameras=self._slice_cameras,
            micro_slice_steps=self._micro_slice_steps,
            control_hz=self._control_hz,
            clock=self._clock,
            obs_ring=self._obs_ring,
            refs_cache=self._refs,
            static_obs_entries=self._static_observation_entries(),
            clip_buf=self._clip_buf,
            state_builder=self._build_state_from_args,
            submit_slice_fn=self._submit_trajectory_slice,
            check_cancel_fn=self.raise_if_cancelled,
            notify_step_fn=self.notify_act_step if self.has_act_step_observer else None,
        )

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Commit post-motion observations and return refreshed state."""
        if "_motion" not in result:
            return ToolResult(data=result)
        motion = dict(result["_motion"])
        if motion["status"] != "interrupted":
            self._actions_executed += 1
        return finalize_motion_result(
            env_state=self.state,
            base_frame=self._frame,
            task_instruction=self._task_instruction,
            command=command,
            motion=motion,
            elapsed_s=elapsed_s,
            capture_from_submit_fn=self._capture_step_from_submit,
            capture_driver_fn=self._capture_driver_step,
            query_status_fn=self._query_task_status,
            commit_fn=self._commit_prepared,
            set_stop_reason_fn=lambda r: setattr(self, "_stop_reason", r),
            fail_fn=self._fail,
            snapshot_fn=self._snapshot_state,
        )

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Return cached images from ``ObservationRing`` or the latest committed frame."""
        with self._state_lock:
            if self._ring_cache_valid:
                snap = self._obs_ring.snapshot(now_t=self._clock.now())
                expected = len(self._cameras) + len(self._static_frame_entries())
                if snap is not None and len(snap.frame.images) == expected:
                    return list(snap.frame.image_metas), list(snap.frame.images)
            return self._frame.images()

    def solved(self) -> bool | None:
        """Return cached task success when known."""
        v = None if self.is_state_unknown else self._query_last_verdict()
        return None if v is None else bool(v.get("task_success"))

    def _run_action(
        self, action: str, *, target: Any | None = None, **args: Any
    ) -> ToolResult:
        with self._state_lock:
            return dispatch_cartesian_action(
                action=action,
                target=target,
                args=args,
                is_state_unknown=self.is_state_unknown,
                stop_reason=self._stop_reason,
                before=self._frame.record,
                env_state=self.state,
                refs_cache=self._refs,
                default_ground_camera=self._default_ground_camera,
                cameras=self._cameras,
                molmo_client=self._molmo_client,
                safety_bounds=self.safety_bounds,
                task_instruction=self._task_instruction,
                query_status_fn=self._query_task_status,
                snapshot_fn=self._snapshot_state,
                unknown_error_fn=self._unknown_error,
                arg_error_fn=self._arg_error,
                fail_fn=self._fail,
                set_stop_fn=lambda r: setattr(self, "_stop_reason", r),
                on_record_finish_fn=self._on_record_finish,
                execute_gripper_fn=self._execute_gripper_command,
                execute_motion_fn=self._execute_cartesian_motion,
                current_step_fn=lambda: self._frame.record.step_idx,
                append_measurement_fn=self._measurements.append,
                on_counted_fn=lambda: setattr(
                    self, "_actions_executed", self._actions_executed + 1
                ),
                mark_attempted_fn=lambda: setattr(self, "_acts_since_observe", True),
                clear_ring_cache_fn=lambda: setattr(self, "_ring_cache_valid", False),
                recapture_fn=self._recapture_after_cancel,
                get_frame_fn=lambda: self._frame,
            )

    @tool(name="move_pose")
    def _move_pose_molmo(
        self,
        target: MolmoGroundTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        max_steps: MaxSteps = DEFAULT_MAX_STEPS,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Stream one Molmo-grounded SE(3) pose target."""
        if err := validate_move_pose_error(None, target, quaternion_xyzw):
            return self._arg_error(err)
        return self._run_action(
            "move_pose",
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
        max_steps: MaxSteps = DEFAULT_MAX_STEPS,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Stream one numeric world-frame SE(3) pose target."""
        if err := validate_move_pose_error(xyz, None, quaternion_xyzw):
            return self._arg_error(err)
        return self._run_action(
            "move_pose",
            xyz=xyz,
            target=None,
            quaternion_xyzw=quaternion_xyzw,
            max_steps=max_steps,
        )

    @tool
    def move_delta(
        self,
        dxyz: Vec3 = (0.0, 0.0, 0.0),
        rotation_vector_world: Vec3 | None = None,
        max_steps: MaxSteps = DEFAULT_MAX_STEPS,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Stream a relative world-frame displacement [dx,dy,dz] and/or rotation."""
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

    @tool
    def actuate_gripper(
        self,
        action: Literal["open", "close"] | FiniteFloat,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Open, close, or command target finger width on an attached gripper."""
        return self._run_action("actuate_gripper", gripper_action=action)

    @tool(name="ground", readonly=True)
    def _ground_molmo(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: str = "agentview",
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Localize one visible surface point matching ``query`` via Molmo."""
        return self._run_action(
            "ground", target=MolmoGroundTarget(query=query, camera=camera)
        )

    @tool(readonly=True)
    def finish(
        self,
        status: Literal["success", "stuck"],
        summary: str,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Signal task completion and record a summary for evaluation."""
        return self._run_action("finish", status=status, summary=summary)

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read-only snapshot of current Cartesian robot state."""
        try:
            return ToolResult(data=self._snapshot_state())
        except ToolCancelled as exc:
            return cancelled_result(exc, state_certain=self._recapture_after_cancel())

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array without mutating host state."""
        with self._state_lock:
            return ToolResult(data=self._refs.read_wire(ref))

    def _mark_observed(self, step: int) -> None:
        self._last_observed_step, self._acts_since_observe = step, False

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only read-only snapshot of cached robot state and model-facing PNGs."""
        with self._state_lock:
            return build_observe_result(
                is_state_unknown=self.is_state_unknown,
                frame=self._frame,
                refs_cache=self._refs,
                acts_since_observe=self._acts_since_observe,
                last_observed_step=self._last_observed_step,
                unknown_error_fn=self._unknown_error,
                snapshot_fn=self._snapshot_state,
                recapture_fn=self._recapture_after_cancel,
                fail_fn=self._fail,
                mark_observed_fn=self._mark_observed,
            )

    def close(self) -> None:
        """Close the toolkit, underlying driver, and owned inference resources."""
        try:
            super().close()
        finally:
            self._closed = True
            for label, fn in (
                ("driver", self._close_driver),
                (
                    "InferenceContext",
                    self._owned_ctx.close if self._owned_ctx else None,
                ),
            ):
                if fn is not None:
                    try:
                        fn()
                    except Exception as exc:
                        logger.warning("failed to close %s: %s", label, exc)
