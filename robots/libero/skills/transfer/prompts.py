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
    "Pass the calibrated observation, destination description, placement relation, "
    "and a target_point or a target description when Molmo is connected."
)

TRANSFER_SKILL = """
Move a tabletop object into a visible container or onto a visible support.
Pass target_point=[row, col] on the target's visible surface, matching the
observation resolution. Pass the receiving object's name as destination.
Use "in" for containment and "on" for support. Supply destination_point if
the receiving object needs visual disambiguation. It measures grasp and
placement geometry, then performs
checked motion. Read the observation reference from the supplied overview or
`view_env_state`. If the tool stops, report the phase from `log.result`
and select a current camera if needed for recovery.
"""

SEMANTIC_TRANSFER = """
Move a tabletop object into a visible container or onto a visible support.
Pass the current RGB-D observation and describe target and destination.
Use "in" for containment and "on" for support. Include appearance or spatial
context needed to distinguish similar instances. It checks visual identity and
measures the grasp and release using the referenced frame before moving.
On needs_confirmation, use the returned evidence and candidate_artifact.
In Python, attach any candidate_artifact in the same cell with request_image
using the returned step, when image feedback is available.
Continue with the same reference and the confirmed target_point or
destination_point in [row, col] pixels. The agreed point for the other role
can be supplied in the same call. Use the basic tools when the required
motion or placement is outside this skill's capabilities.
"""
