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
    "Move a tabletop object that can be pinched from above into a visible open "
    "container. Pass the calibrated observation, point=[row, col] on the object's "
    "top and the container's name as destination."
)

SEMANTIC_TRANSFER_CAPABILITY = (
    "Move a tabletop object that can be pinched from above into a visible open "
    "container. Pass the calibrated observation, target and destination descriptions."
)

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
