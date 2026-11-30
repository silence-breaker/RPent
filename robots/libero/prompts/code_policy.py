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

SCRIPTED_GRASP = """
Localize the object and destination, choose a grasp height below the object's
top surface, and check the numeric outcome after each motion. Move above
the target with the gripper open, descend, close with `set_gripper` and
lift vertically. Check finger separation. Under --no-am, action calls return
state without images. Use `robo.view_env_state(step=-1)` to check the latest
images when the grasp is uncertain. Move above the destination, descend, release and
check native termination.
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

COMPACT_NO_AM = """
For a pick-and-place task, use cells for localization, grasp and lift, and
transport and release. Combine phases when their prerequisites are confirmed.
In the initial cell, read `robo.view_env_state(step=-1, include_images=False)`,
print `task_language`, and attach only `agentview_high.png` at that step
(or `agentview.png` when the high-resolution view is absent).

Localize both the source and destination against that same step in one cell.
Describe discriminative appearance or position in each SAM3 query. The score
measures mask confidence; confirm the task identity from the selected view.
If two queries select the same region or a mask disagrees with the view, use a
positive point or one back-projection window on the visible object or container.
For `back_project`, row is y down from the top, column is x from the left.
Use the step, camera and resolution of the supplied PNG. A mask's world_xyz is
a visible surface sample and can be biased toward the camera; use confirmed
geometry to choose the grasp and release points.

Put the approach, descent, close and lift in one bounded cell. Check the motion
error and episode flags after each move. If the aperture or pose leaves the
grasp uncertain, attach the wrist at the lift step before attempting transport.
Put the clearance move, transfer, descent and release in one bounded cell.
Stop as soon as native termination is reported and call finish in that cell.
"""

STREAM_NO_AM = """
Use the task and overview supplied in the first message. Request the calibrated
overview when it is absent. Group robot calls in a cell until progress depends on
new visual evidence or a different plan. After each action, check the error,
episode flags and any applicable numeric feedback before continuing. When the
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

TRANSFER_SKILL = """
For a tabletop target that can be pinched from above and an open container,
select a point on the target's visible top face. Pixels are [row, col] at the
overview's dimensions. Call
robo.transfer_from_image(observation=<copy the observation reference>,
point=[row, col], destination=<container>).
It measures the grasp, container opening and travel height, then performs
checked motion. Read the observation reference from the supplied overview or
`robo.view_env_state`. If the tool stops, report the phase from `log.result`
and select a current camera if needed for recovery.
"""

SEMANTIC_TRANSFER = """
For a compatible tabletop transfer, start with
robo.transfer(observation=<current RGB-D reference>, target=<object description>,
destination=<receiving opening description>). Include appearance or spatial
context needed to distinguish similar instances. It checks visual identity and
measures the grasp and release using the referenced frame before moving.
On needs_confirmation, use the returned evidence and candidate_artifact.
In compact feedback, attach that PNG in the same cell with
robo.request_image(step=result["step"], artifact=result["candidate_artifact"])
when candidate_artifact is available.
Continue with the same reference and the confirmed target_point or
destination_point in [row, col] pixels. The agreed point for the other role
can be supplied in the same call. Use the basic tools when the required
motion or placement is outside this skill's capabilities.
"""


def system_prompt(
    *,
    policy_kind: str | None = "vla",
    compact_images: bool = False,
    stream_feedback: bool = False,
    transfer_skill: bool = False,
    semantic_transfer: bool = False,
    depth_probe: bool = False,
) -> dict[str, PromptNode]:
    """Return LIBERO conventions and the selected control strategy."""
    return {
        "Observation, perception and motion": CONTROL,
        "Grasp strategy": {
            None: STREAM_NO_AM
            if stream_feedback
            else COMPACT_NO_AM
            if compact_images
            else SCRIPTED_GRASP,
            "wam": "Use bounded `robo.wam_act` chunks and check native termination.",
            "vla": VLA_SKILLS,
        }[policy_kind],
        "Tabletop transfer skill": TRANSFER_SKILL if transfer_skill else None,
        "Semantic transfer": SEMANTIC_TRANSFER if semantic_transfer else None,
        "Depth measurements": DEPTH_PROBE
        if depth_probe and stream_feedback and compact_images
        else None,
    }
