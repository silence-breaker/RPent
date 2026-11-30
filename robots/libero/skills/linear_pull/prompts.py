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

"""Planner guidance for the LIBERO linear pull skill."""

LINEAR_PULL_CAPABILITY = (
    "Move a sliding panel outward by its visible horizontal handle. "
    "Pass the calibrated observation and handle_point=[row, col] on the "
    "handle belonging to the panel identified in the task."
)

LINEAR_PULL = (
    LINEAR_PULL_CAPABILITY
    + """
If localization asks for a face_point, retry with a flat patch beside the
handle on the same moving panel. If log.result reports needs_continuation,
inspect the new observation and recovery data. Use the reported stage, target
and gripper state to continue with bounded primitives while the target is valid.
"""
)
