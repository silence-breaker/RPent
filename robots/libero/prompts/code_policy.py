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

from rpent.prompt.utils import PromptNode

SKILL_SELECTION = (
    "Use the task instruction and current observation to select an available "
    "skill whose preconditions match the next task step. When the initial "
    "recorded observation identifies the inputs, pass its observation field "
    "directly to the skill in the first cell. It measures its own geometry. "
    "Use the observation and log.result returned by a partial skill call in "
    "the same cell when they determine the next primitive. Use request_image "
    "on the returned step when available and recovery needs visual evidence. "
    "Read view_env_state() when the last result has no current observation. "
    "Use primitives for steps outside the skill's scope."
)

CONTROL = """
Read `task_language` from the observation and `robot0_eef_pos`,
`robot0_eef_quat`, `robot0_gripper_qpos` and `object_names` from its
`state`. The action payload is in `log.result`. Task success is the native
`terminated` flag. Compare motion `final_dist_m` with your requested `tol`.

World z is up, positions are in metres and angles in radians. Robot left
is +y and appears on the right of agentview. Use agentview to select the
target and destination by appearance and relation, then the wrist to refine
the same candidate. `object_names` supplies no pose.

Use the current image to select visible surfaces. If segmentation helps,
pass a short name and a visible `fallback_point` to `segment`. After a
failed text search on a frame, use `segment(point=...)` on a clear candidate
or measure it directly. When a crucial surface is hidden, use another view.
Read table height from the scene. Re-localize after contact. Open with gripper=-1, close and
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

DEPTH_PROBE = """
Batch the named points or windows needed for the next action with
`robo.probe_depth`, up to 32 entries. Use the frame reference from the
overview or `robo.view_env_state` and keep the measurements in Python.
When the measurements give a clear route, start the next action in the same
cell. Request another frame when visibility or contact changes.
"""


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
