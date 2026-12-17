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

"""RoboPaint Dual-Track toolkit built on shared ``CartesianRobotToolkit``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from components.tools.cartesian import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_MICRO_SLICE_STEPS,
    CartesianRobotToolkit,
    CartesianSafetyBounds,
    encode_png_bytes,
)
from robots.robopaint import observations as obs_mod
from robots.robopaint.env_client import RoboPaintEnvClient
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState, ObservationRing, SessionClock


class RoboPaintToolkit(CartesianRobotToolkit):
    """RoboPaint 4-primitive toolkit over HTTP ``eai-standard`` and Molmo."""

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
        micro_slice_steps: int = DEFAULT_MICRO_SLICE_STEPS,
    ) -> None:
        obs_mod.validate_service_cameras(env.spec())
        tpath, tsha, trgb = obs_mod.load_target_image(target_image)
        self._env = env
        self._task_id = task_id
        self._collect_python = collect_python
        self._target_path, self._target_sha256, self._target_rgb = tpath, tsha, trgb
        self._target_png = encode_png_bytes(trgb)
        self._target_extra = (
            (obs_mod.ROBOPAINT_TARGET_OBSERVATION_ID, "target", "rgb", None, trgb),
        )
        self._target_frames = (
            (
                "target",
                trgb,
                self._target_png,
                {
                    "observation_id": obs_mod.ROBOPAINT_TARGET_OBSERVATION_ID,
                    "label": obs_mod.TARGET_IMAGE_LABEL,
                    "static": True,
                },
            ),
        )
        instr = task_instruction.strip() or str(
            env.spec().get("task_text") or "RoboPaint"
        )
        super().__init__(
            dashboard_events=dashboard_events,
            cameras=obs_mod.ROBOPAINT_CAMERAS,
            default_ground_camera="canvas_cam",
            observer_camera=obs_mod.ROBOPAINT_OBSERVER_CAMERA,
            slice_cameras=obs_mod.ROBOPAINT_SLICE_CAMERAS,
            task_instruction=instr,
            pointing_mode=pointing_mode,
            molmo_client=molmo_client,
            supports_gripper=False,
            max_data_bytes=max_data_bytes,
            model_image_size=obs_mod.ROBOPAINT_MODEL_IMAGE_SIZE,
            camera_labels={"canvas_cam": obs_mod.CANVAS_CAM_LABEL},
            state_output_dir=state_output_dir,
            observation_ring=observation_ring,
            session_clock=session_clock,
            owned_inference_context=owned_inference_context,
            micro_slice_steps=micro_slice_steps,
            control_hz=DEFAULT_CONTROL_HZ,
            capture_initial=False,
        )
        self._initialize_session()

    def _prepare_env_state_assets(self, env_state: EnvState) -> None:
        if env_state.save("target.png", self._target_rgb, step=None) is None:
            raise OSError("failed to save target.png")

    def _static_observation_entries(
        self,
    ) -> tuple[tuple[str, str, str, str | None, np.ndarray], ...]:
        return self._target_extra

    def _static_frame_entries(
        self,
    ) -> tuple[tuple[str, np.ndarray, bytes | None, dict[str, Any]], ...]:
        return self._target_frames

    def _capture_driver_step(self, command: Mapping[str, Any]) -> dict[str, Any]:
        del command
        return obs_mod.prepare_step_capture(
            self._env,
            task_id=self._task_id,
            validate_depth=self._pointing_mode == "molmo",
        )

    def _capture_step_from_submit(self, submit_result: Any) -> dict[str, Any] | None:
        return obs_mod.prepare_step_from_result(
            self._env,
            submit_result,
            task_id=self._task_id,
            validate_depth=self._pointing_mode == "molmo",
        )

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
        dt = 1.0 / DEFAULT_CONTROL_HZ
        res = self._env.submit(
            "ee_pose",
            slice_rows,
            dt=dt,
            interpolate="linear",
            cameras=tuple(slice_cameras),
            video="none",
            depth="last" if is_last else "none",
            note=f"robopaint {primitive} {slice_index + 1}/{slice_count}",
        )
        meta = getattr(res, "meta", {}) or {}
        groups = self._env.spec()["proprio_groups"]
        ts, tc = groups["tcp_pose"][:2]
        js, jc = groups["joint_pos"][:2]
        prop = (meta.get("proprio") or {}).get("now")
        eef: list[float] | None = None
        quat_xyzw: list[float] | None = None
        jnt: list[float] | None = None
        if prop is not None and len(prop) >= max(ts + tc, js + jc):
            tcp = prop[ts : ts + tc]
            eef = [float(v) for v in tcp[:3]]
            quat_xyzw = [float(tcp[i]) for i in (4, 5, 6, 3)]
            jnt = [float(v) for v in prop[js : js + jc]]
        return {
            "executed_rows": int(meta.get("executed_rows", 0)),
            "control_steps_chunk": int(meta.get("control_steps_chunk", 0)),
            "stopped": getattr(res, "stopped", None),
            "last_rgbs": dict(getattr(res, "last", None) or {}),
            "eef_position_world_m": eef,
            "eef_quaternion_xyzw": quat_xyzw,
            "joint_positions_rad": jnt,
            "raw_result": res,
            "execution_extra": {"controller": "eai-standard-2.x-ee_pose"},
        }

    def _query_task_status(self) -> dict[str, Any]:
        return self._env.task_status()

    def _query_last_verdict(self) -> Mapping[str, Any] | None:
        return self._env.last_verdict

    def _derive_safety_bounds(self, prep: Mapping[str, Any]) -> CartesianSafetyBounds:
        sz = float(prep["state"]["robot"]["eef_position_world_m"][2])
        return obs_mod.derive_safety_bounds(
            self._env.spec(), prep["arrays"], start_z_m=sz
        )

    def _close_driver(self) -> None:
        self._env.close()

    def evaluation_metrics(self, *, success: bool | None = None) -> dict[str, Any]:
        """Collect RoboPaint run metrics and deferred-grading inputs for finalization."""
        del success
        v = self._env.last_verdict
        rec = self._frame.record
        arts = v.get("artifacts") if v else None
        copied = (
            dict(arts)
            if isinstance(arts, dict)
            else {"native_verdict": None, "episode_video": None}
        )
        out: dict[str, Any] = {
            "protocol": self._env.protocol,
            "environment_meta": dict(self._env.environment_meta),
            "has_local_grader": self._env.has_local_grader,
            "grading_pending": v is None,
            "is_state_unknown": self.is_state_unknown,
            "control_steps": (
                v.get("control_steps") if v else rec.state["robot"]["control_steps"]
            ),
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
            "collect_script": (
                str(self._env.collect_script) if self._env.collect_script else None
            ),
            "data_dir": str(self._env.data_dir) if self._env.data_dir else None,
            "collect_timeout": self._env.collect_timeout,
            "grading_episode": self._env.grading_episode,
            "collect_python": self._collect_python,
        }
        if v and "video_copy_error" in v:
            out["video_copy_error"] = v["video_copy_error"]
        return out
