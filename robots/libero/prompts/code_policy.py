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

from robots.libero.skills.linear_pull.prompts import LINEAR_PULL
from robots.libero.skills.transfer.prompts import SEMANTIC_TRANSFER, TRANSFER_SKILL
from rpent.prompt.utils import PromptNode

SKILL_SELECTION = (
    "Use the task instruction and current observation to select an available "
    "skill whose preconditions match the next task step. Call it as soon as the "
    "inputs are known. Use motion or perception primitives for unsupported "
    "steps and to continue from a skill's partial result."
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

Use `segment` (SAM3) and inspect `found`, `score` and `world_xyz`. The point
is a visible surface. Use `back_project` on several interior pixels or a
window with `row_range` and `col_range` for a container. Read table height
from the scene. Re-localize after contact. Open with gripper=-1, close and
carry with gripper=1 on every move, including `move_pose`. The sum of the
absolute finger positions is about 0.08 open, 0 closed on air and 0.01–0.05
when holding.

Use waypoints for x/y travel over 0.30 m and approach and retreat vertically.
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
Use the supplied overview's observation reference with robo.probe_depth.
Collect the named points and windows needed for the current decision together
on that frame. Keep the returned geometry in Python for later checks. If the
measurements are usable, continue in the same cell. When they are insufficient,
seek a new calibrated view or evidence about the specific ambiguity.
"""


def system_prompt(
    *,
    policy_kind: str | None = "vla",
    overview_images: bool = True,
    transfer_skill: bool = False,
    semantic_transfer: bool = False,
    depth_probe: bool = False,
    pull_skill: bool = False,
) -> dict[str, PromptNode]:
    """Return LIBERO conventions and the selected control strategy."""
    return {
        "Choosing skills": SKILL_SELECTION if pull_skill or transfer_skill else None,
        "Linear pull skill": LINEAR_PULL if pull_skill else None,
        "Observation, perception and motion": CONTROL,
        "Grasp strategy": {
            None: NO_AM,
            "wam": "Use bounded `robo.wam_act` chunks and check native termination.",
            "vla": VLA_SKILLS,
        }[policy_kind],
        "Tabletop transfer skill": TRANSFER_SKILL if transfer_skill else None,
        "Semantic transfer": SEMANTIC_TRANSFER if semantic_transfer else None,
        "Depth measurements": DEPTH_PROBE if depth_probe and overview_images else None,
    }
