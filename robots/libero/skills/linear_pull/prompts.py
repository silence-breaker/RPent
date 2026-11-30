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

LINEAR_PULL = """
For a visible handle on a sliding drawer, use the calibrated agentview image.
In a single cell call
robo.pull_from_image(observation=<current reference>, handle_point=[row, col],
face_point=[row, col]).
Select the center of the exposed bar and a flat patch on that same moving
drawer front, to one side of the bar at about the same world height. Avoid
the fixed cabinet frame, seams, and neighboring drawers. The skill estimates the approach and
pull direction from depth, then checks whether the drawer moves with the
gripper. Use basic tools when the handle or the front face is occluded.
"""
