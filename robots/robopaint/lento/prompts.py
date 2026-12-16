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

"""RoboPaint system prompts and PromptBundle for stateless Silky RUA execution."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from components.tools.lento.state_format import move_delta_guidance
from rpent.prompt.stateless_code import stateless_system_prompt
from rpent.prompt.utils import PromptNode
from rpent.robots.prompt_bundle import PromptBundle
from rpent.stateless import FULL_FEEDBACK_LAYOUT

_BASE_BODY = (
    move_delta_guidance("canvas_cam for strokes and scene_cam for scene landmarks")
    + "\n\nRobot backend: RoboPaint Franka Panda with a fixed brush/pen tool.\n"
    "Stream brush-tip poses with move_pose/move_delta via eai-standard /submit ee_pose "
    "at 20 Hz (world meters, xyzw rotations; the service receives wxyz). Each motion "
    "linearly interpolates position and SLERPs orientation for max_steps (<= 200, "
    "10 s). There is no gripper, native success signal, or collision checker; "
    "finish ends the agent phase for episode grading. Probe contact on practice_cam "
    "first because the main sheet is irreversible. Lift between strokes and avoid "
    "hatching fills.\n"
    "Public camera views (canvas_cam, scene_cam, side_cam, practice_cam) are resized "
    "to 512x512, whereas target (original PNG) and native data.read() canvas_cam "
    "arrays (depth, intrinsics) are 1024x1024 (center (512, 512)). At step 0 the "
    "robot arm occludes canvas_cam center (511, 511), so NEVER use depth[511, 511]; "
    "compute scale = float(np.percentile(depth, 90)) / intrinsics[0, 0], "
    "unit = 888 * scale / 1024 (~0.000222 m/px), and horizontal unit axes "
    "axes = R[:3, :2].copy(); axes[2] = 0; axes /= np.linalg.norm(axes, axis=0) from "
    "R = world_from_camera. Define a world-XYZ helper to(p, n, e) using "
    "move_delta(dxyz=(np.array(p) - cur).tolist(), max_steps=n), dip ink "
    "to(well + [0, 0, -0.009], ...) and probe practice "
    "to(pr + [0, 0, -0.006], ...) FIRST so the arm clears canvas_cam center, "
    "THEN ground main-sheet center via "
    "center = np.array(robo.ground(query='exact center of the large square main "
    "writing paper', camera='canvas_cam')['result']['world_xyz']), and define "
    "target-pixel mark(x, y, z, n, e) calling "
    "to(center + axes @ ((np.array([x, y]) - 512) * unit) + [0, 0, z], n, e) "
    "ONLY for main-sheet character strokes (NEVER omit center +, NEVER overwrite "
    "axes, and NEVER call mark(0, 0, ...) at the inkwell or practice sheet). "
    "Write at most two characters per turn to inspect canvas_cam alignment across "
    "turns, then call robo.finish(status='success', summary='...') once all four "
    "characters are complete.\n"
    "API contract: every robo.* call returns {'result': {...}, 'state': {...}} "
    "(never a top-level 'success' or 'world_xyz'). Check "
    "r['result']['status'] == 'completed'; robo.ground(...) returns "
    "r['result']['world_xyz'], whereas robo.move_pose(target=...) returns "
    "r['result']['grounding']['world_xyz'], and current brush XYZ cur is "
    "np.array(data.state()['robot']['eef_position_world_m']). "
    "Emit one top-level waypoint motion per statement (e.g. mark(x, y, z, steps, "
    "note)) rather than multi-waypoint loops so statements stream continuously."
)

_MOLMO_GUIDANCE = (
    "Use Molmo (move_pose(target={query, camera, offset_xyz}) or ground(query=..., "
    "camera=...)) for absolute scene targets; never guess scene pixels or back-project "
    "manually. Use offset_xyz for surface clearance and move_delta for relative strokes."
)


def _task_text(variables: Mapping[str, object]) -> str:
    for key in ("task_instruction", "task_language", "task"):
        val = variables.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "RoboPaint"


def _render_body(variables: Mapping[str, object]) -> str:
    mode = str(variables.get("pointing_mode", "molmo"))
    if mode not in {"molmo", "none"}:
        raise ValueError(f"unsupported RoboPaint pointing_mode: {mode!r}")
    return f"{_BASE_BODY}\n\n{_MOLMO_GUIDANCE}" if mode == "molmo" else _BASE_BODY


def _fallback_system(variables: Mapping[str, object] | None = None) -> PromptNode:
    v = variables or {}
    return {"RoboPaint operating guidance": _render_body(v), "Task": _task_text(v)}


@dataclass(frozen=True)
class RoboPaintPromptBundle(PromptBundle):
    """PromptBundle preserving RoboPaint stateless guidance and API contract."""

    def stateless_full_feedback_layout(
        self, variables: Mapping[str, object] | None = None
    ) -> str | None:
        """Return compact stateless feedback layout when running in stateless code mode."""
        v = variables or {}
        if v.get("policy_mode") == "code" and v.get("planner") == "stateless":
            return FULL_FEEDBACK_LAYOUT
        return None

    def render(
        self, variant: str = "system", variables: Mapping[str, object] | None = None
    ) -> str:
        """Render the RoboPaint system or user prompt with stateless API declarations."""
        v = variables or {}
        if variant != "system" or self.stateless_full_feedback_layout(v) is None:
            return super().render(variant, variables=variables)
        body = _render_body(v)
        api_ref = str(v.get("code_policy_api") or "")
        raw_limits = v.get("_stateless_limits")
        limits = (
            raw_limits
            if isinstance(raw_limits, Mapping)
            else (
                json.loads(str(v["execution_limits"]))
                if v.get("execution_limits")
                else None
            )
        )
        core = stateless_system_prompt(api_ref, limits=limits)
        return f"{body}\n\nTask: {_task_text(v)}\n\n{core}"


def build_robopaint_prompt_bundle() -> RoboPaintPromptBundle:
    """Build the ``PromptBundle`` registered by ``robots.robopaint``."""
    return RoboPaintPromptBundle(
        system=_fallback_system,
        user=lambda v=None: _task_text(v or {}),
        code_system=_fallback_system,
    )
