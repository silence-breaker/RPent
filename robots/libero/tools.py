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

"""Compatibility facade re-exporting LIBERO primitives and RGB-D perception tools."""

from __future__ import annotations

from robots.libero.perception import (
    _clear_top_grasp_yaw,
    _grasp_support_height,
    _make_segment_overlay,
    _mask_to_world,
    _measure_rim_or_support,
    _measure_transfer_pose,
    _metric_depth,
    _select_segment_artifacts,
    _world_from_depth,
    back_project,
    dump_state,
    probe_depth,
    recorded_rgbd_frame,
    top_down_palm_blocked,
    top_down_palm_overlap,
    view_camera_meta,
    view_env_state,
)
from robots.libero.primitives import (
    PANDA_SPEC,
    LiberoPrimitives,
    RobotSpec,
    _is_primitive_action,
    _normalize_xyz,
    carry_hops,
    is_top_down,
    move_pose_clear,
    top_down_quat,
    write_recipe_from_states,
)

__all__ = [
    "PANDA_SPEC",
    "LiberoPrimitives",
    "RobotSpec",
    "_clear_top_grasp_yaw",
    "_grasp_support_height",
    "_is_primitive_action",
    "_make_segment_overlay",
    "_mask_to_world",
    "_measure_rim_or_support",
    "_measure_transfer_pose",
    "_metric_depth",
    "_normalize_xyz",
    "_select_segment_artifacts",
    "_world_from_depth",
    "back_project",
    "carry_hops",
    "dump_state",
    "is_top_down",
    "move_pose_clear",
    "probe_depth",
    "recorded_rgbd_frame",
    "top_down_palm_blocked",
    "top_down_palm_overlap",
    "top_down_quat",
    "view_camera_meta",
    "view_env_state",
    "write_recipe_from_states",
]
