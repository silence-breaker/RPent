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
    "Move a tabletop object into a visible container or onto a visible support. "
    'Pass relation="on" for objects resting on a plate or shelf, and "in" for '
    "objects going inside an open container."
)

PIXEL_TRANSFER_INPUT = "Pass target_point=[row, col] and name the destination."
SEMANTIC_TRANSFER_INPUT = "Describe target and destination."

TRANSFER_RECOVERY = """
When log.result.status is needs_continuation, read the current pose, aperture,
phase and recovery. During approach or descent, keep the gripper open, adjust
the approach with move_to or move_pose, and close only after reaching a valid
grasp. If the object is still held, keep gripper=1 and continue from the current
pose. If it moved or slipped, locate it again from the current frame. After
release, check native termination and inspect the placement if still active.
"""

TRANSFER_SKILL = (
    TRANSFER_CAPABILITY
    + """
Pass target_point=[row, col] on the target's visible surface in the supplied
calibrated image and name the receiving object. Supply destination_point if
the receiving object needs visual disambiguation. The skill segments the
objects, measures their poses and checks the motion.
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
