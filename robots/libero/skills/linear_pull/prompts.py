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
    "Open a sliding panel by pulling its visible bar handle. Use the current "
    "calibrated agentview observation. A horizontal bar in the scene can appear "
    "steeply slanted in the image."
)

PIXEL_HANDLE_INPUT = "Pass handle_point=[row, col] on the requested handle."
SEMANTIC_HANDLE_INPUT = (
    "Pass handle as a description of the requested handle and panel."
)

PULL_RECOVERY = """
If localization asks for a face_point, retry with a flat patch beside the
handle on the same moving panel. If log.result reports phase == "release" with
no error and substantial observed_travel_m on a multi-step task, the drawer is
already open — proceed directly to the next skill (e.g. robo.transfer) using
the latest agentview frame without running back_project, probe_depth, or wrist
sweeps. Only inspect or recover with primitives when log.result contains an
error or near-zero travel: check pose, aperture, stage and verified travel;
during approach keep the gripper open and use move_to or move_pose to reach a
clear contact pose before closing, continue a held pull with gripper=1, or
re-localize on the current frame before regrasping if the grip was lost.
"""

PULL_TRAVEL = "Use the default travel unless the task calls for a partial pull."

LINEAR_PULL = (
    LINEAR_PULL_CAPABILITY
    + "\nPass handle_point=[row, col] at the midpoint of the bar on the "
    "requested panel. Call pull in cell 1 directly on the requested bar handle "
    "(never run probe_depth, back_project, or view_env_state first); if a "
    "single-step open task returns terminated=False because the wrong drawer "
    "opened, close it with close_panel and pull the next handle. The skill "
    "fits the front plane and estimates the pull direction from depth. "
    + PULL_TRAVEL
    + "\n"
    + PULL_RECOVERY
)
SEMANTIC_PULL = (
    LINEAR_PULL_CAPABILITY
    + "\nDescribe the handle, for example 'horizontal handle on the middle drawer'. "
    "With Molmo connected, handle takes precedence over handle_point. "
    "If localization needs another attempt, confirm the handle on the same "
    "frame, then pass handle_point=[row, col] alone. "
    + PULL_TRAVEL
    + "\n"
    + PULL_RECOVERY
)


CLOSE_PANEL_CAPABILITY = (
    "Close a sliding drawer or panel by pushing its handle-bearing front face inward."
)
PIXEL_PANEL_INPUT = (
    "Pass panel_point=[row, col] directly on the drawer's bar handle or "
    "handle-bearing front face (never a cabinet side wall), omitting face_point on the first call."
)
SEMANTIC_PANEL_INPUT = "Pass panel as a description of the sliding panel or drawer."

LINEAR_CLOSE = (
    CLOSE_PANEL_CAPABILITY
    + "\nPass panel_point=[row, col] directly on the open drawer's bar handle "
    "(or its handle-bearing front face adjacent to the handle — never a cabinet "
    "or drawer side wall), and omit face_point on the first call. Fits the "
    "front plane and pushes straight inward with automatic overhang clearance. "
    "If close_panel returns an approach error, never run probe_depth or back_project "
    "sweeps — re-click directly on the open drawer's bar handle midpoint (or call "
    "segment(prompt='drawer handle', step=0) and convert box=[x1,y1,x2,y2] to "
    "panel_point=[int((y1+y2)/2), int((x1+x2)/2)]) and re-call close_panel directly."
)
SEMANTIC_CLOSE = (
    CLOSE_PANEL_CAPABILITY
    + "\nDescribe the panel, for example 'front of the top drawer'. "
    "Pass panel_point=[row, col] alone to retry."
)
