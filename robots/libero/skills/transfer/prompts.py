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

"""Planner guidance for the LIBERO transfer skill."""

TRANSFER_CAPABILITY = (
    "Move a tabletop object (including tall bottles, cans, bowls, or boxes) into "
    "an open receptacle/drawer or onto a visible support (plate, stove, cabinet top). "
    'Pass relation="on" for objects resting on top of a surface, and relation="in" '
    "for objects going inside an open container or drawer (automatic overhang horizontal entry)."
)

PIXEL_TRANSFER_INPUT = (
    "Pass target_point=[row, col] and destination (plus destination_point=[row, col] "
    "on the target surface or open drawer interior)."
)
SEMANTIC_TRANSFER_INPUT = "Describe target and destination."

TRANSFER_RECOVERY = """
When log.result.status is needs_continuation, read the current pose, aperture,
phase and recovery. If descend stalls or poses.top_grasp landed on an occluding
edge/fixture instead of the target, do NOT run back_project loops — call
robo.segment(prompt=..., step=...) once or pick an unoccluded center pixel on
the target and immediately retry robo.transfer. Otherwise during approach or
descent keep the gripper open, adjust with move_to or move_pose, and close only
at a valid grasp; if held, keep gripper=1 and finish placement.
"""

TRANSFER_SKILL = (
    TRANSFER_CAPABILITY
    + """
Pass target_point=[row, col] on the target's visible surface in the supplied
calibrated image, name the receiving object, and supply destination_point=[row, col]
directly on the intended support surface or inside the open drawer/container. The
skill handles narrow grasps, tall descents, overhang clearance, and placement checks.
"""
    + TRANSFER_RECOVERY
)

SEMANTIC_TRANSFER = (
    TRANSFER_CAPABILITY
    + """
Pass the current RGB-D observation and describe target and destination.
Include appearance or spatial context needed to distinguish similar
instances. The skill checks visual identity and
measures the grasp and release using the referenced frame before moving.
On needs_confirmation, use the returned evidence and candidate_artifact.
In Python, attach any candidate_artifact in the same cell with request_image
using the returned step, when image feedback is available.
Continue with the same reference and the confirmed target_point or
destination_point in [row, col] pixels. The agreed point for the other role
can be supplied in the same call.
"""
    + TRANSFER_RECOVERY
)
