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

LINEAR_PULL_FIRST_ACTION = (
    "If the task calls for pulling a sliding drawer and its handle is visible, "
    "call robo.pull_from_image(observation=<reference in this overview>, "
    "handle_point=[row, col]) in your first cell. Click the target handle's bar "
    "center on this image. The skill measures depth and executes the pull."
)

LINEAR_PULL = (
    LINEAR_PULL_FIRST_ACTION
    + """
For this task, start with the skill before segment, back_project, or motion
primitives. Use the default travel limit. If localization asks for a face_point,
retry with a flat patch beside the handle on the same moving panel. Inspect a
fresh observation after motion before attempting recovery.
"""
)
