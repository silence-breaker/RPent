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

"""LIBERO operating knowledge for code policies."""

from robots.libero.skills.registry import skill_selection_summary
from rpent.prompt.utils import PromptNode

SKILL_SELECTION = (
    "Match the task instruction to an available skill first and call it in the "
    "first cell directly using the overview observation and pixel coordinates -- every "
    "skill already measures 3D surface heights, normals, and grasp geometry internally "
    "from the RGB-D frame, so when the overview already shows the target/handle/destination, "
    "NEVER call view_env_state(step=0), view_camera_meta, request_image(..., 'wrist_high.png'), "
    "back_project, probe_depth, or segment before calling a skill or between chained skills, "
    "and NEVER write manual probe_depth + move_to scripts when a skill matches:\n"
    f"{skill_selection_summary()}\n"
    "For multi-step tasks (e.g. open/close then place, turn knob then place), "
    "chain skills directly: run skill 1, inspect the returned latest step (requesting "
    "agentview_high.png at most once if you need updated pixel coordinates), and if "
    "there is no error immediately pass visual [row, col] points to skill 2 (e.g. "
    "robo.transfer on the new step observation) with zero back_project, probe_depth, "
    "segment, or wrist_high.png sweeps. "
    "A needs_continuation status with no error means the subgoal succeeded and the "
    "episode continues -- fall back to raw primitives ONLY if a skill returns an error twice. "
    "Keep reasoning brief (a few short lines) and act in cell 1: read pixel [row, col] directly from agentview "
    "(row increases downward / lower z; col increases rightward) and call the matching skill "
    "immediately -- do not spend turns second-guessing pixels with probe_depth grids, because a direct skill call "
    "plus a visual retry is faster and more accurate than depth scanning. "
    "When `agentview_som.png` and `som_regions` are present, pick each numbered region's `[row, col]` "
    "(or read coordinates from the 100px grid) directly as `target_point` / `destination_point` for "
    "`robo.transfer` / `robo.push` / `robo.pull`, and prefer `segment(point=[row, col])` over text-prompt "
    "`segment(prompt=...)` whenever text segmentation scores low."
)

CONTROL = """
Read `task_language` from the observation and `robot0_eef_pos`,
`robot0_eef_quat`, `robot0_gripper_qpos` and `object_names` from its
`state`. The action payload is in `log.result`. Task success is the native
`terminated` flag. Compare motion `final_dist_m` with your requested `tol`.

World z is up, positions are in metres and angles in radians. Robot left
is +y and appears on the right of agentview. Use agentview to select the
target and destination by appearance and relation; only inspect the wrist
camera when falling back to raw primitives after a skill fails. `object_names` supplies no pose.

When falling back to raw primitives (no matching skill), use the current image to select visible surfaces. If segmentation helps,
pass a short name and a visible `fallback_point` to `segment`. After a
failed text search on a frame, use `segment(point=...)` on a clear candidate
or measure it directly. When a crucial surface is hidden, use another view.
When falling back to raw primitives, read table height from the scene. Re-localize after contact. Open with gripper=-1, close and
carry with gripper=1 on every move, including `move_pose`. The sum of the
absolute finger positions is about 0.08 open, 0 closed on air and 0.01–0.05
when holding.

Use waypoints for x/y travel over 0.30 m. Approach and retreat vertically
when the entire gripper and wrist have clearance along the path.
Use `step_clip` of 0.025 empty, 0.015 for cans and 0.012 for tall bottles or
fine approaches. Change the approach or use `move_pose` when `move_to` stalls
near a cabinet or shelf. Recover in place from fresh observations.
"""

VLA_SKILLS = """
Pre-position 15–20 cm above the object for `pi0_pick` (try the home pose if
needed). Start with the object name, then the live instruction or a spatial
qualifier. Use `lift_thresh=0.05` for flat objects and 0.08 for tall slippery
bottles. Verify lift and grip independently, then firm the hold with
`set_gripper(gripper=1, steps=8)` (at most 5 for a laterally weak can).
Script carry and release. For a bowl on a plate, start with
`eef_y = plate_y + 0.045`; carry tall bottles at z=0.30 and release from
above. Use bounded `pi0_doubled` calls for contact-rich motion with scripted
alignment between calls.
"""

NO_AM = """
Use the task and calibrated observation when supplied. Group robot calls in a
cell until progress depends on new visual evidence or a different plan.
After each action, check the error, episode flags and applicable numeric
feedback before continuing. When the
next action is uncertain, report the blocking result and request a current image
only when it helps resolve the decision.
"""

DEPTH_PROBE = (
    "ONLY after a matching skill has failed twice and you are writing raw "
    "move_to/move_pose primitives: batch up to 32 named points or windows in "
    "one `robo.probe_depth` call using the frame reference from the overview "
    "or `robo.view_env_state`, keep measurements in Python, and execute motion "
    "in the same cell. NEVER call `robo.probe_depth` or `robo.back_project` "
    "before or between skill calls."
)


def system_prompt(
    *,
    policy_kind: str | None = "vla",
) -> dict[str, PromptNode]:
    """Return LIBERO conventions and the selected control strategy."""
    return {
        "Choosing skills": SKILL_SELECTION,
        "Observation, perception and motion": CONTROL,
        "Grasp strategy": {
            None: NO_AM,
            "wam": "Use bounded `robo.wam_act` chunks and check native termination.",
            "vla": VLA_SKILLS,
        }[policy_kind],
        "Depth measurements": DEPTH_PROBE,
    }
