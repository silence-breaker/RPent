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

"""LIBERO manipulator morphology specs and robot motion/action primitives."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.models.molmo.client import MolmoClient
from components.models.sam3.client import Sam3Client
from components.tools.rgbd.geometry.manipulation import GripperGeometry
from robots.libero.env_client import LiberoEnvClient
from robots.libero.perception import (
    _make_segment_overlay,
    _metric_depth,
    _select_segment_artifacts,
    _world_from_depth,
)
from rpent.session import EnvState
from rpent.session.env_capture import CapturingEnvClient
from rpent.tools import Tool, ToolResult, tool

if TYPE_CHECKING:
    from components.sim.libero.wam_client import LiberoWAMClient
    from rpent.components.models.client import BaseVLAClient


@dataclass(frozen=True)
class RobotSpec(GripperGeometry):
    """Physical morphology and controller tolerances for the Panda manipulator."""

    carry_hop_m: float = 0.20
    carry_lift_m: float = 0.08
    pos_tol_fine_m: float = 0.008
    pos_tol_coarse_m: float = 0.018
    ori_tol_rad: float = 0.10
    step_clip_fine_m: float = 0.012
    step_clip_fast_m: float = 0.025
    max_linear_reach_m: float = 0.30
    rim_obstacle_tilt_deg: float = 15.0


PANDA_SPEC = RobotSpec()


def is_top_down(quat: Sequence[float] | None, *, max_tilt_rad: float = 0.25) -> bool:
    """Return True if ``quat`` keeps tool Z pointing downward within ``max_tilt_rad``."""
    if quat is None:
        return True
    tool_z = Rotation.from_quat(quat).as_matrix()[:, 2]
    return bool(float(tool_z[2]) < -float(np.cos(max_tilt_rad)))


def top_down_quat(
    yaw: float, current_quat: Sequence[float] | None = None
) -> list[float]:
    """Build a top-down wrist quaternion aligned with ``yaw`` closest to ``current_quat``."""
    candidates = [
        Rotation.from_euler("z", candidate) * Rotation.from_euler("x", np.pi)
        for candidate in (yaw, yaw + np.pi)
    ]
    if current_quat is None:
        return candidates[0].as_quat().tolist()
    current = Rotation.from_quat(current_quat)
    best = min(candidates, key=lambda rot: (rot * current.inv()).magnitude())
    return best.as_quat().tolist()


def carry_hops(
    primitives: LiberoPrimitives,
    cur_eef: Sequence[float],
    target_xy: Sequence[float],
    carry_z: float,
    gripper: float,
    moves: list[dict[str, Any]] | None = None,
    *,
    hop_m: float = PANDA_SPEC.carry_hop_m,
) -> bool:
    """Lift to ``carry_z`` if below and hop toward ``target_xy`` in bounded steps."""
    env = primitives.env
    cur = np.asarray(cur_eef, dtype=float)
    tgt = np.asarray(target_xy, dtype=float)

    def _record(stage: str, res: dict[str, Any]) -> bool:
        if moves is not None:
            moves.append({"stage": stage, **res})
        return bool(env.terminated or env.truncated)

    if cur[2] < carry_z - PANDA_SPEC.pos_tol_coarse_m:
        res = primitives.move_to(
            xyz=[float(cur[0]), float(cur[1]), float(carry_z)],
            gripper=gripper,
            tol=PANDA_SPEC.pos_tol_coarse_m,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=45,
        ).data
        if _record("lift", res):
            return True
    xy_delta = tgt - cur[:2]
    xy_dist = float(np.linalg.norm(xy_delta))
    if xy_dist <= hop_m:
        return False
    hops = int(np.ceil(xy_dist / hop_m))
    for idx in range(1, hops):
        frac = idx / hops
        wp = [
            float(cur[0] + frac * xy_delta[0]),
            float(cur[1] + frac * xy_delta[1]),
            float(carry_z),
        ]
        res = primitives.move_to(
            xyz=wp,
            gripper=gripper,
            tol=0.022,
            step_clip=PANDA_SPEC.step_clip_fast_m,
            max_steps=45,
        ).data
        if _record("carry", res):
            return True
    return False


def move_pose_clear(
    primitives: LiberoPrimitives,
    xyz: Sequence[float],
    yaw: float,
    *,
    gripper: float,
    tol: float = PANDA_SPEC.pos_tol_fine_m,
    ori_tol: float = 0.08,
    step_clip: float = 0.020,
    max_steps: int = 100,
) -> dict[str, Any]:
    """Servo to ``xyz`` with a top-down wrist aligned to ``yaw``."""
    raw = primitives.env.raw_obs()
    quat = top_down_quat(yaw, raw.get("robot0_eef_quat"))
    return primitives.move_pose(
        xyz=[float(v) for v in xyz],
        target_quat=quat,
        gripper=gripper,
        tol=tol,
        ori_tol=ori_tol,
        step_clip=step_clip,
        max_steps=max_steps,
    ).data


def _normalize_xyz(xyz):
    """Coerce an LLM-supplied xyz into a length-3 list[float]."""
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        raise ValueError(
            'xyz must be a JSON array of three numbers, e.g. "xyz":[-0.05,0,0.3]'
        )
    return [float(v) for v in xyz]


class LiberoPrimitives:
    """Wraps a single-env LIBERO-shaped env + action model with primitive-
    level methods.

    ``pi0_pick`` and ``pi0_doubled`` pass a sub-instruction to the policy.
    ``move_to`` and friends are scripted (no VLM
    call) and drive the underlying OSC controller directly.
    """

    def __init__(
        self,
        env: LiberoEnvClient | CapturingEnvClient,
        model: BaseVLAClient | LiberoWAMClient | None,
        sam3_client: Sam3Client,
        check_cancelled: Callable[[], None],
        molmo_client: MolmoClient | None = None,
        policy_kind: str | None = "vla",
    ):
        self.env = env
        self.model = model
        self.policy_kind = policy_kind
        self._sam3_client = sam3_client
        self._segment_index_lock = threading.Lock()
        self._segment_index = 0
        #: Only a Flash Mode replay reads this; other runs never start Molmo.
        self.molmo_client = molmo_client
        self._check_cancelled = check_cancelled
        self._last_obs = None
        self._last_obs_eef_pos = None
        self._last_obs_eef_z = None
        self._last_obs_gripper = None
        # Per-env-step frame buffer for diagnostic video rendering.
        # Toggled via start_recording() / stop_recording().
        self._recording = False
        self._frames = []

    def start_recording(self):
        self._recording = True
        self._frames = []

    def record_frame(self, obs):
        """Append one agentview frame extracted from ``obs`` to the buffer."""
        self._frames.append(np.ascontiguousarray(np.asarray(obs["main_images"])))

    def recorded_frame_count(self) -> int:
        return len(self._frames)

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._recording = False
        self._frames = []
        return frames

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self._frames[int(start) :])

    def set_obs(self, obs):
        self._last_obs = obs
        states_arr = np.asarray(obs["states"])
        self._last_obs_eef_pos = np.asarray(states_arr[:3], dtype=np.float32)
        self._last_obs_eef_z = float(self._last_obs_eef_pos[2])
        # robosuite 2f85: qpos[6] in [~0, ~0.04], qpos[7] in [~-0.04, ~0].
        # Use |qpos[6]| + |qpos[7]| ≈ finger separation proxy.
        # When open ≈ 0.08; when closed ≈ 0.
        gp = np.asarray(states_arr[6:8], dtype=np.float32)
        self._last_obs_gripper = float(abs(gp[0]) + abs(gp[1]))

    def reset(self):
        obs, info = self.env.reset()
        self.episode_id = uuid4().hex
        if self.policy_kind == "wam":
            self.model.reset()
        self.set_obs(obs)
        return self._last_obs, info

    def _step_env(self, action) -> None:
        """Execute one env action between cancellation checkpoints."""
        self._check_cancelled()
        obs, *_ = self.env.step(action)
        self.set_obs(obs)
        if self._recording:
            self.record_frame(obs)

    def execute_action(self, values: list[float]) -> ToolResult:
        """Execute one native action and refresh observations and recording."""
        action = self.env.validate_action(values)
        self._step_env(action)
        return ToolResult(data={"executed_steps": 1})

    def camera_world_map(self, camera: str, size: int) -> tuple[np.ndarray, dict]:
        """Render calibrated depth and back-project it without saving a step."""
        self._check_cancelled()
        _, depth = self.env.render_camera(camera, height=size, width=size, depth=True)
        calibration = self.env.get_camera_meta(camera, size, size)
        if calibration is None:
            raise ValueError(f"Camera {camera} has no calibration")
        return _world_from_depth(
            _metric_depth(depth, calibration)[::-1], calibration
        ), calibration

    def reset_episode(self, reason: str = "") -> dict:
        """Restart an episode and return an explore-tool-compatible result."""
        self.reset()
        return {
            "action": "reset",
            "reason": reason,
            "libero_terminated": self.env.terminated or self.env.truncated,
        }

    def _vlm_chunk(self, instruction: str, *, raw_obs: dict | None = None):
        """Predict and execute one action chunk with a request-local instruction."""
        self._check_cancelled()
        capturing = isinstance(self.env, CapturingEnvClient)
        policy_obs = (self._last_obs if raw_obs is None else raw_obs).copy()
        policy_obs["task_descriptions"] = instruction
        policy_obs.setdefault("extra_view_images", None)
        prediction = self.env.prediction(instruction) if capturing else nullcontext()
        with prediction:
            actions = self.model.predict(policy_obs, options={"mode": "eval"})
            self._check_cancelled()
            all_frames = self._recording
            chunk_obs, *_ = self.env.chunk_step(
                actions, return_all_frames=True if all_frames else None
            )
        if not all_frames:
            self.set_obs(chunk_obs[-1] if self.env.return_all_frames else chunk_obs)
        else:
            self.set_obs(chunk_obs[-1])
            for obs in chunk_obs:
                self.record_frame(obs)
        return self._last_obs

    @tool(requires_action_model=True)
    def wam_act(
        self,
        prompt: Annotated[str, Field(min_length=1)] | None = None,
        *,
        max_chunks: Annotated[int, Field(strict=True, ge=1, le=4)] = 1,
    ) -> ToolResult:
        """Execute bounded WAM action chunks on current observations. Omit prompt for the native task, or supply a subtask for this call. Inspect the resulting state before continuing; predictions do not establish task success. Episode termination prevents the next chunk, not remaining actions within the current chunk.

        Args:
            prompt: Concrete instruction for this call; omit or null for the native task.
            max_chunks: One to four predictions before planner feedback (default 1).
        """
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError("prompt must be a non-empty instruction or null")
        if type(max_chunks) is not int or not 1 <= max_chunks <= 4:
            raise ValueError("max_chunks must be an integer between 1 and 4")
        chunks = 0
        while chunks < max_chunks and not (self.env.terminated or self.env.truncated):
            self._check_cancelled()
            self._vlm_chunk(
                prompt if prompt is not None else self._last_obs["task_descriptions"],
                raw_obs=self.env.raw_obs(),
            )
            chunks += 1
        return ToolResult(
            data={
                "model": self.model.wam.model_meta["backend"],
                "chunks": chunks,
                "success": self.env.terminated,
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool(requires_action_model=True)
    def pi0_pick(
        self,
        prompt: str,
        *,
        max_chunks: int = 24,
        lift_thresh: float = 0.05,
        gripper_closed_thresh: float = 0.06,
        gripper_open_thresh: float = 0.0,
        descent_thresh: float = 0.1,
    ) -> ToolResult:
        """Pi0.5 closed-loop pick. Use it for the grasp; YOU then do every move_to and release. Use modest max_chunks and verify the grasp from EEF lift, gripper closure, and available images.

        Args:
            prompt: Pi0 prompt (e.g. 'pick up the akita black bowl').
            max_chunks: Action-chunk budget (default 24)
            lift_thresh: EEF post-descent ascent threshold for success, m (default 0.05)
            gripper_closed_thresh: Finger-separation closed threshold (default 0.06)
            gripper_open_thresh: Minimum finger separation accepted as a held object (default 0.0)
            descent_thresh: Required descent before lift detection, m (default 0.10)
        """
        instr = prompt
        start_z = self._last_obs_eef_z
        peak_z = start_z
        min_z = start_z
        # Track ascent AFTER min_z has been observed — descent then re-ascent
        # is the actual "lift" signal, distinct from raw |peak - min| which
        # also fires at the BOTTOM of the descent.
        post_min_peak_z = start_z
        min_grip = self._last_obs_gripper
        last_grip = min_grip
        descent_done = False
        success = False
        chunks_used = 0

        for c in range(max_chunks):
            self._vlm_chunk(instr)
            chunks_used = c + 1
            z = self._last_obs_eef_z
            grip = self._last_obs_gripper
            peak_z = max(peak_z, z)
            if z < min_z:
                min_z = z
                post_min_peak_z = z  # reset after a new deeper min
            else:
                post_min_peak_z = max(post_min_peak_z, z)
            if (start_z - min_z) >= descent_thresh:
                descent_done = True
            min_grip = min(min_grip, grip)
            last_grip = grip
            ascended = (post_min_peak_z - min_z) >= lift_thresh
            closed = gripper_open_thresh <= grip < gripper_closed_thresh
            if descent_done and ascended and closed:
                success = True
                break
            if self.env.terminated or self.env.truncated:
                success = self.env.terminated
                break

        return ToolResult(
            data={
                "name": "pick",
                "instruction": instr,
                "success": success,
                "chunks_used": chunks_used,
                "max_chunks": max_chunks,
                "peak_lift_m": post_min_peak_z - min_z,
                "min_gripper_opening": min_grip,
                "final_gripper_opening": last_grip,
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
                "diagnostics": {
                    "start_eef_z": round(start_z, 4),
                    "peak_eef_z": round(peak_z, 4),
                    "min_eef_z": round(min_z, 4),
                    "post_min_peak_z": round(post_min_peak_z, 4),
                    "descent_m": round(start_z - min_z, 4),
                    "post_min_ascent_m": round(post_min_peak_z - min_z, 4),
                    "descent_done": descent_done,
                    "lift_thresh": lift_thresh,
                    "gripper_closed_thresh": gripper_closed_thresh,
                    "gripper_open_thresh": gripper_open_thresh,
                    "descent_thresh": descent_thresh,
                },
            }
        )

    @tool(requires_action_model=True)
    def pi0_doubled(self, prompt: str, *, max_chunks: int = 20) -> ToolResult:
        """Pi0.5 closed-loop contact skill for non-pick interactions (e.g. stove/knob/button/short push). Returned success/task_success only mirrors official termination; for intermediate contact skills, success=false does not necessarily mean the contact interaction failed. Inspect image/state evidence. Do not use it as a general pick/place shortcut.

        Args:
            prompt: Contact-skill prompt, e.g. 'turn on the stove'.
            max_chunks: Action-chunk budget (default 20)
        """
        instr = prompt
        task_success = False
        chunks_used = 0

        for c in range(max_chunks):
            self._vlm_chunk(instr)
            chunks_used = c + 1
            if self.env.terminated or self.env.truncated:
                task_success = self.env.terminated
                break

        return ToolResult(
            data={
                "name": "pi0_doubled",
                "instruction": instr,
                "success": task_success,
                "task_success": task_success,
                "contact_skill_executed": chunks_used > 0,
                "chunks_used": chunks_used,
                "max_chunks": max_chunks,
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
                "diagnostics": {
                    "mode": "contact_skill_success_by_termination",
                    "success_meaning": "`success` mirrors official LIBERO task termination only; for intermediate contact skills, inspect image/state evidence.",
                },
            }
        )

    @tool
    def move_to(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        *,
        max_steps: int = 80,
        gripper: float = -1.0,
        step_clip: float = 0.025,
        tol: float = 0.012,
        action_scale: float = 0.05,
        target_yaw: float | None = None,
        yaw_step_clip: float = 0.1,
        yaw_tol: float = 0.02,
    ) -> ToolResult:
        """Scripted EEF servo to a world-frame XYZ target via the OSC controller. Holds orientation unless target_yaw is supplied; then both position and yaw must converge. Use rotate_pitch or move_pose for pitch changes. gripper: -1 = open, +1 = close. NEVER command a single move_to with |Δxy| > 0.30 — OSC flips IK and the run corrupts; split long traversal into 2-3 mid waypoints at carry z.

        Args:
            xyz: World-frame target [x, y, z] in meters
            gripper: Gripper command: -1 open, +1 close (default -1)
            tol: Position tolerance, m (default 0.012)
            step_clip: Per-step Δxyz cap before action_scale, m (default 0.025)
            max_steps: Step budget (default 80)
            action_scale: OSC action scale (default 0.05)
            target_yaw: Optional world-frame yaw target in radians
            yaw_step_clip: Per-step yaw clip, rad (default 0.10)
            yaw_tol: Positive finite yaw tolerance, rad (default 0.02)
        """
        if not np.isfinite(yaw_tol) or yaw_tol <= 0:
            raise ValueError("yaw_tol must be finite and greater than zero")

        def yaw_error() -> float | ToolResult:
            from scipy.spatial.transform import Rotation as _R

            q = self.env.raw_obs()["robot0_eef_quat"]
            matrix = _R.from_quat(q).as_matrix()
            # The local X axis is unit length. Below a 1e-6 horizontal
            # projection (about 1e-6 rad from vertical), its heading is
            # ill-conditioned; do not feed it to atan2 or claim convergence.
            if np.hypot(matrix[0, 0], matrix[1, 0]) < 1e-6:
                return ToolResult(
                    data={
                        "error": "Cannot control yaw: EEF local X axis is nearly vertical "
                        "(horizontal projection < 1e-6). Reorient the EEF before retrying.",
                        "name": "move_to",
                    }
                )
            # World yaw; Euler zyx reverses its sign for gripper-down poses.
            yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
            return (float(target_yaw) - yaw + np.pi) % (2 * np.pi) - np.pi

        target = np.asarray(_normalize_xyz(xyz), dtype=np.float32)
        traj = []
        pos_history: list[np.ndarray] = []
        yaw_history: list[float] = []
        stalled = False
        stall_steps = 15
        for step in range(max_steps):
            cur = self._last_obs_eef_pos
            diff = target - cur
            dist = float(np.linalg.norm(diff))
            traj.append(
                {
                    "step": step,
                    "eef_pos": [round(float(x), 4) for x in cur],
                    "dist_to_target_m": round(dist, 4),
                }
            )
            err = yaw_error() if target_yaw is not None else 0.0
            if isinstance(err, ToolResult):
                return err
            if dist < tol and abs(err) < yaw_tol:
                break
            pos_history.append(cur.copy())
            if target_yaw is not None:
                yaw_history.append(abs(float(err)))
            if (
                len(pos_history) > stall_steps
                and float(np.linalg.norm(cur - pos_history[-1 - stall_steps])) < 0.0015
                and (
                    target_yaw is None
                    or abs(abs(float(err)) - yaw_history[-1 - stall_steps]) < 0.015
                )
            ):
                stalled = True
                break
            step_dxyz = np.clip(diff, -step_clip, step_clip)
            action = np.zeros(7, dtype=np.float32)
            action[:3] = step_dxyz / action_scale  # -> roughly [-0.5, 0.5]
            action[:3] = np.clip(action[:3], -1.0, 1.0)
            if target_yaw is not None:
                step_dyaw = float(np.clip(err, -yaw_step_clip, yaw_step_clip))
                action[5] = float(np.clip(step_dyaw / 0.10, -1.0, 1.0))
            action[6] = gripper
            self._step_env(action)
            if self.env.terminated or self.env.truncated:
                break
        final = self._last_obs_eef_pos
        result = ToolResult(
            data={
                "name": "move_to",
                "target_xyz": [float(x) for x in target],
                "final_eef_pos": [round(float(x), 4) for x in final],
                "final_dist_m": round(float(np.linalg.norm(target - final)), 4),
                "steps_used": len(traj),
                "max_steps": max_steps,
                "stalled": stalled,
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

        if target_yaw is not None:
            err = yaw_error()
            if isinstance(err, ToolResult):
                return err
            result.data["final_yaw_error_rad"] = round(float(err), 4)
        return result

    @tool
    def rotate_wrist(
        self,
        *,
        target_yaw: float | None = None,
        delta_yaw: float | None = None,
        gripper: float = 1.0,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.1,
        pos_tol: float = 0.03,
    ) -> ToolResult:
        """Rotate the wrist around the world Z-axis. Provide either target_yaw (absolute) or delta_yaw (relative). Holds xyz fixed by servoing back to the entry pose; the result carries converged, position_hold_ok, and max_pos_drift_m.

        Args:
            target_yaw: Absolute world-frame yaw target, rad
            delta_yaw: Relative yaw delta, rad
            gripper: Gripper command held during rotation (default +1)
            max_steps: Step budget (default 40)
            tol: Yaw tolerance, rad (default 0.02)
            step_clip: Per-step yaw clip, rad (default 0.10)
            pos_tol: Position-hold tolerance on max xyz drift, m (default 0.03)
        """
        from scipy.spatial.transform import Rotation as _R

        # LIBERO OSC_POSE scaling: metres/radians per normalized action unit.
        action_scale = 0.05
        rot_scale = 0.5

        def _yaw_of(quat_xyzw):
            # robot0_eef_quat in libero+robosuite is xyzw (scipy convention).
            q = quat_xyzw
            rot = _R.from_quat([q[0], q[1], q[2], q[3]])
            R = rot.as_matrix()
            # World-frame yaw: angle of the eef x-axis projected onto the
            # world xy plane. Robust to gripper-down (R[2,2]≈-1) which is
            # where the euler 'zyx' chart flips sign.
            return float(np.arctan2(R[1, 0], R[0, 0]))

        raw = self.env.raw_obs()
        cur_quat = raw["robot0_eef_quat"]
        start_yaw = _yaw_of(cur_quat)
        if target_yaw is None and delta_yaw is None:
            return ToolResult(
                data={"error": "need target_yaw or delta_yaw", "name": "rotate_wrist"}
            )
        if target_yaw is None:
            target_yaw = start_yaw + float(delta_yaw)
        hold_xyz = np.array(self._last_obs_eef_pos, dtype=np.float32, copy=True)
        max_drift = 0.0

        def _record_drift() -> None:
            nonlocal max_drift
            drift = float(np.linalg.norm(self._last_obs_eef_pos - hold_xyz))
            if drift > max_drift:
                max_drift = drift

        traj = []
        for step in range(max_steps):
            _record_drift()
            raw = self.env.raw_obs()
            cur_yaw = _yaw_of(raw["robot0_eef_quat"])
            err = float(target_yaw - cur_yaw)
            # wrap to [-pi, pi]
            err = (err + np.pi) % (2 * np.pi) - np.pi
            traj.append({"step": step, "yaw": round(cur_yaw, 4), "err": round(err, 4)})
            if abs(err) < tol:
                break
            cur_xyz = self._last_obs_eef_pos
            step_dyaw = float(np.clip(err, -step_clip, step_clip))
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip((hold_xyz - cur_xyz) / action_scale, -1.0, 1.0)
            action[5] = float(np.clip(step_dyaw / rot_scale, -1.0, 1.0))
            action[6] = float(gripper)
            self._step_env(action)
            if self.env.terminated or self.env.truncated:
                break
        final_yaw = _yaw_of(self.env.raw_obs()["robot0_eef_quat"])
        final_err = float((target_yaw - final_yaw + np.pi) % (2 * np.pi) - np.pi)
        _record_drift()
        max_pos_drift_m = round(max_drift, 4)
        return ToolResult(
            data={
                "name": "rotate_wrist",
                "start_yaw": round(start_yaw, 4),
                "target_yaw": round(float(target_yaw), 4),
                "final_yaw": round(final_yaw, 4),
                "final_err": round(final_err, 4),
                "converged": abs(final_err) < tol,
                "max_pos_drift_m": max_pos_drift_m,
                "position_hold_ok": max_pos_drift_m <= pos_tol,
                "steps_used": len(traj),
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def rotate_pitch(
        self,
        *,
        target_pitch: float | None = None,
        delta_pitch: float | None = None,
        gripper: float = 1.0,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.1,
        pos_tol: float = 0.03,
    ) -> ToolResult:
        """Tilt the gripper around the world X-axis. Provide either target_pitch (absolute) or delta_pitch (relative). Holds xyz and yaw fixed by servoing back to the entry pose; the result carries converged, position_hold_ok, and max_pos_drift_m. Use before threading the gripper into a narrow opening whose front face normal is along world ±y (e.g. microwave cavity).

        Args:
            target_pitch: Absolute world-frame pitch target, rad
            delta_pitch: Relative pitch delta, rad
            gripper: Gripper command held during rotation (default +1)
            max_steps: Step budget (default 40)
            tol: Pitch tolerance, rad (default 0.02)
            step_clip: Per-step pitch clip, rad (default 0.10)
            pos_tol: Position-hold tolerance on max xyz drift, m (default 0.03)
        """
        from scipy.spatial.transform import Rotation as _R

        # LIBERO OSC_POSE scaling: metres/radians per normalized action unit.
        action_scale = 0.05
        rot_scale = 0.5

        def _pitch_of(quat_xyzw):
            q = quat_xyzw
            R = _R.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
            return float(np.arctan2(R[1, 2], -R[2, 2]))

        def _yaw_of(quat_xyzw):
            q = quat_xyzw
            R = _R.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
            return float(np.arctan2(R[1, 0], R[0, 0]))

        raw = self.env.raw_obs()
        start_quat = raw["robot0_eef_quat"]
        start_pitch = _pitch_of(start_quat)
        if target_pitch is None and delta_pitch is None:
            return ToolResult(
                data={
                    "error": "need target_pitch or delta_pitch",
                    "name": "rotate_pitch",
                }
            )
        if target_pitch is None:
            target_pitch = start_pitch + float(delta_pitch)
        start_yaw = _yaw_of(start_quat)
        hold_xyz = np.array(self._last_obs_eef_pos, dtype=np.float32, copy=True)
        max_drift = 0.0

        def _record_drift() -> None:
            nonlocal max_drift
            drift = float(np.linalg.norm(self._last_obs_eef_pos - hold_xyz))
            if drift > max_drift:
                max_drift = drift

        traj = []
        for step in range(max_steps):
            _record_drift()
            raw = self.env.raw_obs()
            cur_quat = raw["robot0_eef_quat"]
            cur_pitch = _pitch_of(cur_quat)
            err = float(target_pitch - cur_pitch)
            err = (err + np.pi) % (2 * np.pi) - np.pi
            traj.append(
                {"step": step, "pitch": round(cur_pitch, 4), "err": round(err, 4)}
            )
            if abs(err) < tol:
                break
            cur_xyz = self._last_obs_eef_pos
            cur_yaw = _yaw_of(cur_quat)
            yaw_err = float((start_yaw - cur_yaw + np.pi) % (2 * np.pi) - np.pi)
            step_dpitch = float(np.clip(err, -step_clip, step_clip))
            step_dyaw = float(np.clip(yaw_err, -step_clip, step_clip))
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip((hold_xyz - cur_xyz) / action_scale, -1.0, 1.0)
            action[3] = float(np.clip(step_dpitch / rot_scale, -1.0, 1.0))
            action[5] = float(np.clip(step_dyaw / rot_scale, -1.0, 1.0))
            action[6] = float(gripper)
            self._step_env(action)
            if self.env.terminated or self.env.truncated:
                break
        final_quat = self.env.raw_obs()["robot0_eef_quat"]
        final_pitch = _pitch_of(final_quat)
        final_err = float((target_pitch - final_pitch + np.pi) % (2 * np.pi) - np.pi)
        _record_drift()
        max_pos_drift_m = round(max_drift, 4)
        return ToolResult(
            data={
                "name": "rotate_pitch",
                "start_pitch": round(start_pitch, 4),
                "target_pitch": round(float(target_pitch), 4),
                "final_pitch": round(final_pitch, 4),
                "final_err": round(final_err, 4),
                "converged": abs(final_err) < tol,
                "max_pos_drift_m": max_pos_drift_m,
                "position_hold_ok": max_pos_drift_m <= pos_tol,
                "steps_used": len(traj),
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def move_pose(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        *,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        target_quat: Annotated[list[float], Field(min_length=4, max_length=4)]
        | None = None,
        gripper: float = -1.0,
        step_clip: float = 0.02,
        pitch_step: float = 0.08,
        yaw_step: float = 0.08,
        tol: float = 0.012,
        ori_tol: float = 0.05,
        action_scale: float = 0.05,
        max_steps: int = 150,
    ) -> ToolResult:
        """Servo position AND orientation (pitch + yaw) SIMULTANEOUSLY. Unlike move_to (holds orientation) + rotate_pitch (holds xyz), this co-varies xyz and wrist tilt every env.step. Use to thread cabinet-front / low-shelf poses where a decoupled position servo drives the wrist into an IK singularity and stalls.

        Args:
            xyz: World-frame target [x, y, z] in meters
            target_pitch: Absolute pitch target, rad
            target_yaw: Absolute yaw target, rad
            target_quat: World-frame XYZW quaternion, exclusive with pitch and yaw.
            gripper: Gripper command held during the move (default -1)
            step_clip: Per-step Δxyz cap, m (default 0.02)
            pitch_step: Per-step pitch clip, rad (default 0.08)
            yaw_step: Per-step yaw clip, rad (default 0.08)
            tol: Position tolerance, m (default 0.012)
            ori_tol: Orientation tolerance, rad (default 0.05)
            action_scale: OSC action scale (default 0.05)
            max_steps: Step budget (default 150)
        """
        from scipy.spatial.transform import Rotation as _R

        orientation = None
        if target_quat is not None:
            if target_pitch is not None or target_yaw is not None:
                raise ValueError("Use target_quat or pitch/yaw angles")
            orientation = _R.from_quat(target_quat)

        def _pitch_of(q):
            R = _R.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
            return float(np.arctan2(R[1, 2], -R[2, 2]))

        def _yaw_of(q):
            R = _R.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
            return float(np.arctan2(R[1, 0], R[0, 0]))

        target = np.asarray(_normalize_xyz(xyz), dtype=np.float32)
        traj = []
        pos_history: list[np.ndarray] = []
        rot_history: list[float] = []
        stalled = False
        stall_steps = 15
        for step in range(max_steps):
            cur = self._last_obs_eef_pos
            q = self.env.raw_obs()["robot0_eef_quat"]
            diff = target - cur
            dist = float(np.linalg.norm(diff))
            p_err = (
                0.0
                if target_pitch is None
                else float((target_pitch - _pitch_of(q) + np.pi) % (2 * np.pi) - np.pi)
            )
            y_err = (
                0.0
                if target_yaw is None
                else float((target_yaw - _yaw_of(q) + np.pi) % (2 * np.pi) - np.pi)
            )
            traj.append(
                {
                    "step": step,
                    "eef": [round(float(x), 4) for x in cur],
                    "dist": round(dist, 4),
                    "p_err": round(p_err, 3),
                }
            )
            rotvec = (
                (orientation * _R.from_quat(q).inv()).as_rotvec()
                if orientation is not None
                else None
            )
            rotation_error = float(
                np.linalg.norm(rotvec)
                if rotvec is not None
                else max(abs(p_err), abs(y_err))
            )
            if dist < tol and rotation_error < ori_tol:
                break
            pos_history.append(cur.copy())
            rot_history.append(rotation_error)
            if (
                len(pos_history) > stall_steps
                and float(np.linalg.norm(cur - pos_history[-1 - stall_steps])) < 0.0015
                and abs(rotation_error - rot_history[-1 - stall_steps]) < 0.015
            ):
                stalled = True
                break
            action = np.zeros(7, dtype=np.float32)
            sd = np.clip(diff, -step_clip, step_clip)
            action[:3] = np.clip(sd / action_scale, -1.0, 1.0)
            action[3] = float(
                np.clip(np.clip(p_err, -pitch_step, pitch_step) / 0.10, -1.0, 1.0)
            )
            action[5] = float(
                np.clip(np.clip(y_err, -yaw_step, yaw_step) / 0.10, -1.0, 1.0)
            )
            if orientation is not None:
                action[3:6] = np.clip(
                    np.clip(rotvec, -pitch_step, pitch_step) / 0.25, -1.0, 1.0
                )
            action[6] = float(gripper)
            self._step_env(action)
            if self.env.terminated or self.env.truncated:
                break
        final = self._last_obs_eef_pos
        fq = self.env.raw_obs()["robot0_eef_quat"]
        return ToolResult(
            data={
                "name": "move_pose",
                "final_eef_pos": [round(float(x), 4) for x in final],
                "final_dist_m": round(float(np.linalg.norm(target - final)), 4),
                "final_pitch": round(_pitch_of(fq), 4),
                **(
                    {
                        "final_rotation_error_rad": float(
                            (orientation * _R.from_quat(fq).inv()).magnitude()
                        )
                    }
                    if orientation is not None
                    else {}
                ),
                "steps_used": len(traj),
                "stalled": stalled,
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def release(self, *, max_steps: int = 20) -> ToolResult:
        """Open the gripper for up to max_steps env steps while holding EEF in place. Triggers libero termination if the matching On/In predicate is met.

        Args:
            max_steps: Step budget (default 20)
        """
        assert max_steps > 0, f"max_steps must be > 0, got {max_steps}"
        start_grip = self._last_obs_gripper
        peak_grip = start_grip
        for step in range(max_steps):
            action = np.zeros(7, dtype=np.float32)
            action[6] = -1.0  # open
            self._step_env(action)
            peak_grip = max(peak_grip, self._last_obs_gripper)
            if self.env.terminated or self.env.truncated:
                break
        return ToolResult(
            data={
                "name": "release",
                "steps_used": step + 1,
                "start_gripper_opening": round(start_grip, 4),
                "peak_gripper_opening": round(peak_grip, 4),
                "final_gripper_opening": round(self._last_obs_gripper, 4),
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def set_gripper(self, *, gripper: float = -1.0, steps: int = 5) -> ToolResult:
        """Hold the current EEF pose and drive the gripper command for `steps` env steps. Use to firm up a grip mid-carry.

        Args:
            gripper: Gripper command: -1 open, +1 close (default -1)
            steps: Number of env steps (default 5)
        """
        g = float(gripper)
        n = int(steps)
        for _ in range(n):
            action = np.zeros(7, dtype=np.float32)
            action[6] = g
            self._step_env(action)
            if self.env.terminated or self.env.truncated:
                break
        return ToolResult(
            data={
                "name": "set_gripper",
                "gripper": g,
                "steps": n,
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def pick_place(
        self,
        step: int,
        pick_xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        place_xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        clearance_z: float,
        target_yaw: float | None = None,
        min_aperture_m: Annotated[float, Field(ge=0.002, le=0.02)] = 0.006,
        tilt_away_xy: Annotated[list[float], Field(min_length=2, max_length=2)]
        | None = None,
        horizontal_entry: Annotated[list[float], Field(min_length=2, max_length=2)]
        | None = None,
        entry_standoff_m: Annotated[float, Field(ge=0.04, le=0.35)] = 0.14,
    ) -> ToolResult:
        """Transfer a tabletop object at confirmed world coordinates with a top-down gripper.

        Args:
            step: Current recorded step used to select the grasp and release points.
            pick_xyz: Gripper xyz at grasp, in metres.
            place_xyz: Gripper xyz at release, in metres.
            clearance_z: Traversal height above scene obstacles, in metres.
            target_yaw: Optional top-down grasp yaw, held through placement.
            min_aperture_m: Minimum held-object aperture in metres.
            tilt_away_xy: Optional 2D direction away from rim obstacles for tilted entry.
            horizontal_entry: Optional 2D unit direction from release target toward open entry side.
            entry_standoff_m: Horizontal approach standoff distance for overhead-occluded placement.
        """
        pick = np.asarray(pick_xyz, dtype=float)
        place = np.asarray(place_xyz, dtype=float)
        if not np.isfinite([*pick, *place, clearance_z]).all():
            return ToolResult(
                data={"error": "Pick, place and clearance must be finite"},
                capture_observation=False,
            )
        if horizontal_entry is None and clearance_z < max(pick[2], place[2]) + 0.04:
            return ToolResult(
                data={
                    "error": "Clearance must be at least 4 cm above pick and release"
                },
                capture_observation=False,
            )

        entry_dir = None
        if horizontal_entry is not None:
            raw_entry = np.asarray(horizontal_entry, dtype=float)
            entry_norm = float(np.linalg.norm(raw_entry))
            if not np.isfinite(raw_entry).all() or entry_norm <= 1e-4:
                return ToolResult(
                    data={"error": "horizontal_entry must be a non-zero 2D vector"},
                    capture_observation=False,
                )
            entry_dir = raw_entry / entry_norm

        phase = "approach"
        moves: list[dict] = []

        def outcome(error: str | None = None) -> ToolResult:
            result = {
                "source_step": step,
                "phase": phase,
                "moves": moves,
                "aperture_m": round(float(cur_grip()), 4),
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
            if entry_dir is not None:
                result["horizontal_entry"] = True
            if error is not None:
                result["error"] = error
            if entry_dir is None and not (result["terminated"] or result["truncated"]):
                result["status"] = "needs_continuation"
                result["recovery"] = {
                    "pick_xyz": pick.tolist(),
                    "place_xyz": place.tolist(),
                    "clearance_z": high,
                    "target_yaw": target_yaw,
                    "gripper_command": 1
                    if phase in ("lift", "transfer", "lower", "insert")
                    else -1,
                }
            return ToolResult(data=result)

        def move(
            xyz: np.ndarray,
            gripper: float,
            step_clip: float,
            tol_override: float | None = None,
        ) -> ToolResult | None:
            tol = (
                tol_override
                if tol_override is not None
                else (0.005 if phase == "descend" and target_yaw is not None else 0.009)
            )
            res = self.move_to(
                xyz=xyz.tolist(),
                gripper=gripper,
                step_clip=step_clip,
                tol=tol,
                max_steps=180,
                target_yaw=target_yaw if phase == "approach" else None,
            )
            moves.append({"phase": phase, **res.data})
            if self.env.terminated or self.env.truncated:
                return outcome()
            if not res.is_error and "final_eef_pos" in res.data:
                actual = np.asarray(res.data["final_eef_pos"])
                dxy = float(np.linalg.norm(actual[:2] - xyz[:2]))
                dz = float(actual[2] - xyz[2])
                if phase == "descend" and target_yaw is not None:
                    if dxy <= 0.008 and 0 <= dz <= 0.012:
                        return None
                if phase == "lower" and entry_dir is None:
                    if (
                        dxy <= 0.020
                        and 0.0 <= dz <= 0.050
                        and (res.data.get("stalled") or dz <= 0.020)
                    ):
                        return None
                if phase == "descend":
                    if dxy <= 0.010 and 0.0 <= dz <= 0.015 and res.data.get("stalled"):
                        return None
                if phase == "lift":
                    if dxy <= 0.015 and 0.0 <= -dz <= 0.025 and res.data.get("stalled"):
                        return None
            max_err = max(tol, 0.015) if entry_dir is not None else tol
            if (
                res.is_error
                or res.data["final_dist_m"] > max_err
                or abs(res.data.get("final_yaw_error_rad", 0)) > 0.02
            ):
                return outcome(f"Motion did not converge during {phase}")
            return None

        def cur_eef() -> np.ndarray:
            if self._last_obs_eef_pos is not None:
                return np.asarray(self._last_obs_eef_pos, dtype=float)
            return np.asarray(self.env.raw_obs()["robot0_eef_pos"], dtype=float)

        def cur_grip() -> float:
            if self._last_obs_gripper is not None:
                return float(self._last_obs_gripper)
            return float(np.abs(self.env.raw_obs()["robot0_gripper_qpos"]).sum())

        high = max(clearance_z, float(cur_eef()[2]))
        above_pick = np.array([pick[0], pick[1], high])
        if entry_dir is not None:
            entry_xy = place[:2] + float(entry_standoff_m) * entry_dir
            insert_z = float(place[2]) + PANDA_SPEC.palm_clearance_z_m
            above_place = np.array([entry_xy[0], entry_xy[1], high])
            entry_pose = np.array([entry_xy[0], entry_xy[1], insert_z])
            insert_pose = np.array([place[0], place[1], insert_z])
        else:
            above_place = np.array([place[0], place[1], high])

        cur_quat = (
            self._last_obs.get("robot0_eef_quat")
            if isinstance(self._last_obs, dict)
            else self.env.raw_obs().get("robot0_eef_quat")
        )
        tilted_approach = False
        if entry_dir is None and tilt_away_xy is not None and target_yaw is not None:
            away_xy = np.asarray(tilt_away_xy, dtype=float)
            away_norm = float(np.linalg.norm(away_xy))
            if away_norm > 1e-4:
                away_3d = np.array(
                    [away_xy[0] / away_norm, away_xy[1] / away_norm, 0.0]
                )
                base_q = top_down_quat(float(target_yaw), cur_quat)
                tilt_rot = Rotation.from_rotvec(
                    np.deg2rad(PANDA_SPEC.rim_obstacle_tilt_deg)
                    * np.cross(np.array([0.0, 0.0, 1.0]), away_3d)
                )
                tilt_quat = (tilt_rot * Rotation.from_quat(base_q)).as_quat().tolist()
                pose_res = self.move_pose(
                    xyz=above_pick.tolist(),
                    target_quat=tilt_quat,
                    gripper=-1.0,
                    tol=0.012,
                    ori_tol=PANDA_SPEC.ori_tol_rad,
                    step_clip=PANDA_SPEC.step_clip_fast_m,
                    max_steps=100,
                ).data
                moves.append({"phase": phase, **pose_res})
                if self.env.terminated or self.env.truncated:
                    return outcome()
                if pose_res.get("final_dist_m", 1.0) > 0.025:
                    return outcome("Motion did not converge during approach")
                tilted_approach = True
        if not tilted_approach and not is_top_down(cur_quat):
            if (
                entry_dir is None
                and np.linalg.norm((above_pick - cur_eef())[:2]) > 0.05
            ):
                if stop := move(above_pick, -1.0, 0.025):
                    return stop
            pose_res = move_pose_clear(
                self,
                above_pick.tolist(),
                float(target_yaw or 0.0),
                gripper=-1.0,
                tol=0.012,
                ori_tol=PANDA_SPEC.ori_tol_rad,
                step_clip=PANDA_SPEC.step_clip_fast_m,
            )
            moves.append({"phase": phase, **pose_res})
            if self.env.terminated or self.env.truncated:
                return outcome()
        mid_pick = np.array(
            [pick[0], pick[1], min(high, float(pick[2]) + PANDA_SPEC.carry_lift_m)]
        )
        descend_segments = (
            (
                (
                    "descend",
                    above_pick,
                    mid_pick,
                    -1.0,
                    PANDA_SPEC.step_clip_fast_m,
                    0.015 if entry_dir is not None else None,
                ),
                ("descend", mid_pick, pick, -1.0, 0.012, None),
            )
            if abs(high - float(pick[2])) > PANDA_SPEC.carry_hop_m
            else (("descend", above_pick, pick, -1.0, 0.012, None),)
        )
        lift_clip = (
            PANDA_SPEC.step_clip_fine_m
            if target_yaw is not None
            else PANDA_SPEC.step_clip_fast_m
        )
        if tilted_approach:
            slide_z = min(high, float(pick[2]) + PANDA_SPEC.palm_half_width_m)
            slide_start = np.array([pick[0], pick[1], slide_z])
            slide_end = slide_start + PANDA_SPEC.palm_half_y_m * away_3d
            clear_high = np.array([slide_end[0], slide_end[1], high])
            lift_segments = (
                ("lift", pick, slide_start, 1.0, PANDA_SPEC.step_clip_fine_m, None),
                (
                    "lift",
                    slide_start,
                    slide_end,
                    1.0,
                    PANDA_SPEC.step_clip_fine_m,
                    None,
                ),
                ("lift", slide_end, clear_high, 1.0, PANDA_SPEC.step_clip_fine_m, None),
            )
            transfer_start = clear_high
        elif entry_dir is not None:
            lift_segments = (("lift", pick, above_pick, 1.0, 0.012, 0.009),)
            transfer_start = above_pick
        else:
            lift_segments = (
                (
                    ("lift", pick, mid_pick, 1.0, 0.012, None),
                    ("lift", mid_pick, above_pick, 1.0, lift_clip, None),
                )
                if abs(high - float(pick[2])) > PANDA_SPEC.carry_hop_m
                else (("lift", pick, above_pick, 1.0, 0.012, None),)
            )
            transfer_start = above_pick
        approach_segments = (
            ()
            if (
                tilted_approach or (entry_dir is not None and not is_top_down(cur_quat))
            )
            else (
                (
                    "approach",
                    cur_eef().copy(),
                    above_pick,
                    -1.0,
                    0.025,
                    None,
                ),
            )
        )
        if entry_dir is not None:
            place_segments = (
                ("transfer", transfer_start, above_place, 1.0, 0.018, 0.012),
                ("lower", above_place, entry_pose, 1.0, 0.012, 0.010),
                ("insert", entry_pose, insert_pose, 1.0, 0.012, 0.015),
            )
        else:
            place_segments = (
                ("transfer", transfer_start, above_place, 1.0, 0.018, None),
                ("lower", above_place, place, 1.0, 0.012, None),
            )

        lifted = False
        for phase, start, end, grip, clip, tol_override in (
            *approach_segments,
            *descend_segments,
            *lift_segments,
            *place_segments,
        ):
            if phase == "lift" and not lifted:
                lifted = True
                open_aperture = cur_grip()
                self.set_gripper(
                    gripper=1.0, steps=16 if target_yaw is not None else 10
                )
                if self.env.terminated or self.env.truncated:
                    return outcome()
                if not min_aperture_m <= cur_grip() <= open_aperture - 0.004:
                    return outcome("Grasp aperture does not show a held object")
                if target_yaw is not None and entry_dir is None:
                    probe = cur_eef().copy()
                    probe[2] += 0.03
                    if stop := move(probe, 1.0, 0.008):
                        return stop
                    if cur_grip() < min_aperture_m:
                        return outcome(
                            "Grasp aperture indicates a lost object during the lift check"
                        )
            n = max(
                1,
                int(
                    np.ceil(np.linalg.norm((end - start)[:2]) / PANDA_SPEC.carry_hop_m)
                ),
            )
            if n > 8:
                return outcome(f"Waypoint distance is out of range during {phase}")
            for portion in np.linspace(1 / n, 1, n):
                if stop := move(
                    start + portion * (end - start), grip, clip, tol_override
                ):
                    return stop
                if entry_dir is None and grip > 0 and cur_grip() < min_aperture_m:
                    return outcome("Grasp aperture indicates a lost object")
        phase = "release"
        self.release(max_steps=15 if entry_dir is not None else 25)
        if entry_dir is not None and not (self.env.terminated or self.env.truncated):
            self.move_to(
                xyz=entry_pose.tolist(),
                gripper=-1.0,
                step_clip=0.020,
                tol=0.015,
                max_steps=60,
            )
        return outcome()

    @tool(readonly=True, exclude=("state", "resolution"))
    def segment(
        self,
        prompt: str = "",
        camera: Literal["agentview", "wrist"] = "agentview",
        step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
        point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        min_score: float = 0.2,
        measure: Literal[
            "top_grasp", "container_opening", "adaptive_grasp", "support_surface"
        ]
        | None = None,
        *,
        fallback_point: Annotated[list[int], Field(min_length=2, max_length=2)]
        | None = None,
        state: EnvState,
        resolution: str | None = None,
    ) -> ToolResult:
        """SAM3 visual segmentation over an existing run artifact. It never renders a new camera view. Provide exactly one text prompt or single positive point. A successful top-ranked mask is projected through the matching world map to produce world_xyz.

        Args:
            prompt: Object/text prompt to segment.
            camera: Artifact camera to use (default agentview).
            step: Step to segment; -1 = latest.
            point: Optional single positive point as [row, col]. Mutually exclusive with prompt.
            fallback_point: Positive [row, col] to try on the same image when
                the text prompt does not yield an accepted mask.
            min_score: Minimum accepted mask score (default 0.2).
            measure: Estimate a top grasp, a grasp on a hollow rim, a receptacle
                opening, or the height of a support surface.
        """
        images: list[bytes] = []
        try:
            record = state.get(step)
        except Exception as exc:
            return ToolResult(data={"error": f"state step not available: {exc}"})
        nn = record.step_idx

        camera = camera or "agentview"
        prompt = prompt.strip()
        has_prompt = bool(prompt)
        has_point = point is not None
        if has_prompt == has_point:
            return ToolResult(
                data={"error": "segment needs exactly one of prompt or point"}
            )
        if fallback_point is not None and not has_prompt:
            return ToolResult(data={"error": "fallback_point requires a text prompt"})
        try:
            image_name, world_name, artifact_pairs = _select_segment_artifacts(
                state, record, camera, resolution=resolution
            )
        except ValueError as e:
            return ToolResult(data={"error": str(e)})
        if image_name is None or world_name is None:
            return ToolResult(
                data={
                    "error": "complete segment artifacts not found",
                    "step": nn,
                    "camera": camera,
                    "checked_artifacts": [
                        name
                        for (image, world) in artifact_pairs
                        for name in (image, world)
                        if name
                    ],
                }
            )

        rejected_text = None
        try:
            image = state.load_bytes(image_name, step=nn)
            data = self._sam3_client.segment(
                image,
                text_prompt=prompt if has_prompt else None,
                point=point,
                min_score=min_score,
            )
            if not data.found and fallback_point is not None:
                rejected_text = {"prompt": prompt, "score": data.score}
                point = fallback_point
                data = self._sam3_client.segment(
                    image, text_prompt=None, point=point, min_score=min_score
                )
        except ValueError as e:
            return ToolResult(
                data={
                    "error": str(e),
                    "step": nn,
                    "camera": camera,
                    "image_artifact": image_name,
                }
            )
        except Exception as e:
            return ToolResult(
                data={
                    "error": f"segmentation service call failed: {e}",
                    "step": nn,
                    "camera": camera,
                    "image_artifact": image_name,
                    "fallback": "Use manual visual localization and back_project.",
                }
            )

        # Reserve an index before writing; failed saves leave gaps, never reuse.
        with self._segment_index_lock:
            segment_index = self._segment_index
            self._segment_index += 1
        segment_name = f"segment_{segment_index:02d}.json"
        overlay_name = f"segment_overlay_{segment_index:02d}.png"
        saved_overlay = None
        mask = data.mask
        if data.found and isinstance(mask, np.ndarray):
            try:
                world_map = state.load(world_name, step=nn)
            except Exception as exc:
                world_result = {
                    "world_xyz": None,
                    "world_error": f"world map artifact not available: {exc}",
                    "expected_world_artifact": world_name,
                }
            else:
                from robots.libero import tools as _libero_tools

                world_result = _libero_tools._mask_to_world(
                    mask,
                    world_map,
                    measure=measure,
                    **(
                        {
                            "approach_xyz": record.state.get("robot0_eef_pos"),
                            "approach_quat": record.state.get("robot0_eef_quat"),
                        }
                        if measure == "adaptive_grasp"
                        else {}
                    ),
                )
                world_result["world_artifact"] = world_name
            overlay = _make_segment_overlay(state.load(image_name, step=nn), mask)
            if overlay is not None and state.save(
                overlay_name,
                overlay,
                step=nn,
            ):
                saved_overlay = overlay_name
        else:
            world_result = {
                "world_xyz": None,
                "world_error": data.reason or "segmentation did not find a mask",
            }

        segment_blob = {
            "found": data.found,
            "mode": "text" if point is None else "point",
            "camera": camera,
            "source_step": nn,
            "segment_index": segment_index,
            "image_artifact": image_name,
            "min_score": min_score,
            "score": round(float(data.score), 3) if data.score is not None else None,
            "box": data.box,
            "mask_shape": list(data.mask_shape) if data.mask_shape else None,
        }
        if point is None:
            segment_blob["prompt"] = prompt
            if not data.found:
                segment_blob["hint"] = (
                    "Text segmentation scored below threshold; retry with "
                    "point=[row, col] using som_regions / agentview_som.png."
                )
        else:
            segment_blob["point"] = point
        if rejected_text is not None:
            segment_blob["rejected_text"] = rejected_text
        if not data.found:
            segment_blob["error"] = data.reason or "SAM3 found no mask"
        segment_blob.update(world_result)
        if measure is not None:
            segment_blob["measure"] = measure
        saved_segment = state.save(
            segment_name,
            segment_blob,
            step=nn,
        )

        result = {
            "found": data.found,
            "step": nn,
            "camera": camera,
            "image_artifact": image_name,
            "score": segment_blob["score"],
            "box": segment_blob["box"],
            "world_xyz": segment_blob["world_xyz"],
            "world_error": segment_blob.get("world_error"),
        }
        if measure is not None:
            result["measurement"] = segment_blob.get("measurement")
        if rejected_text is not None:
            result["fallback_point"] = point
            result["rejected_text"] = rejected_text
        if saved_segment is None:
            result["error"] = f"failed to persist segment artifact {segment_name}"
            result["code"] = "segment_artifact_save_failed"
            result["attempted_segment_artifact"] = segment_name
            if "error" in segment_blob:
                result["segmentation_error"] = segment_blob["error"]
            result["fallback"] = "Use manual visual localization and back_project."
        else:
            result["segment_artifact"] = saved_segment
        if saved_segment is not None and "error" in segment_blob:
            result["error"] = segment_blob["error"]
            result["fallback"] = "Use manual visual localization and back_project."
        if saved_overlay is not None:
            result["overlay_artifact"] = saved_overlay
            images.append(state.load_bytes(saved_overlay, step=nn))
        return ToolResult(data=result, images=images)


def _is_primitive_action(name: object) -> bool:
    """Whether ``name`` is a state-advancing LIBERO primitive.

    A primitive is any non-read-only tool on :class:`LiberoPrimitives`;
    read-only tools and non-strings read as ``False``.
    """
    if not isinstance(name, str):
        return False
    method = getattr(LiberoPrimitives, name, None)
    return isinstance(method, Tool) and not method.readonly


def write_recipe_from_states(
    state: EnvState, recipe_tag: str, *, output_dir: Path | str
) -> str:
    """Find a command sequence that gets ``terminated=True``.

    Export non-error LIBERO primitive commands and successful segment calls.
    """
    records = state.records()
    last_reset = max(
        (
            record.step_idx
            for record in records
            if (
                (record.command or {}).get("action") == "reset"
                and not (isinstance(record.result, dict) and record.result.get("error"))
            )
        ),
        default=-1,
    )
    command_events = []
    for record in records:
        if record.step_idx < last_reset:
            continue
        command = record.command
        result = record.result
        if (
            command is not None
            and command.get("action") != "segment"
            and _is_primitive_action(command.get("action"))
            and not (isinstance(result, dict) and result.get("error"))
        ):
            command_events.append(((record.step_idx, -1), command))

        for name in sorted(record.artifacts):
            # Older public calls used geometry_segment_<namespace>_<index>.
            # Internal geometry tags also contain the request index or part name.
            if not name.endswith(".json") or not (
                name.startswith("segment_")
                or re.fullmatch(r"geometry_segment_[^_]+_[0-9]+\.json", name)
            ):
                continue
            segment = state.load(name, step=record.step_idx)
            if name.startswith("geometry_segment_") and "image_shape" not in segment:
                continue
            if segment.get("error") or segment.get("found") is False:
                continue
            index = int(
                segment.get("segment_index", Path(name).stem.rsplit("_", 1)[-1])
            )
            segment_command = {"action": "segment", "camera": segment["camera"]}
            if segment.get("prompt"):
                segment_command["prompt"] = segment["prompt"]
            if segment.get("point") is not None:
                segment_command["point"] = segment["point"]
                if "image_shape" in segment:
                    segment_command["image_shape"] = segment["image_shape"]
            if segment.get("min_score", 0.2) != 0.2:
                segment_command["min_score"] = segment["min_score"]
            command_events.append(((record.step_idx, index), segment_command))

    # Never publish a failed trajectory as a recipe. The environment trace is
    # authoritative; an agent's self-reported finish status is not.
    solved = any(
        record.terminated for record in records if record.step_idx > last_reset
    )
    if not solved:
        return ""
    command_events.sort(key=lambda event: event[0])
    recipe_name = f"{recipe_tag}_recipe.jsonl"
    recipe_path = Path(output_dir) / recipe_name
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(
        "".join(json.dumps(command) + "\n" for _, command in command_events)
    )
    return recipe_name
