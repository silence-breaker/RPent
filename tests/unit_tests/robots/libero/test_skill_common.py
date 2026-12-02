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

"""Offline unit tests for shared LIBERO skill geometry and clearance helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from components.models.sam3.client import Sam3Result
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.common import (
    choose_clear_yaw,
    corridor_palm_overlap,
    segment_body,
)
from rpent.session import EnvState


def test_segment_body_applies_silhouette_inset_to_ignore_background_rim(tmp_path):
    state = EnvState(tmp_path)
    rows, cols = np.indices((160, 160))
    mask = (rows >= 20) & (rows < 120) & (cols >= 20) & (cols < 120)
    # Contaminate the outer 1-pixel rim of the mask with background table depth.
    interior = (rows >= 22) & (rows < 118) & (cols >= 22) & (cols < 118)
    world = np.stack((cols * 0.002, rows * 0.002, np.full((160, 160), 0.90)), axis=-1)
    world[interior, 2] = 0.935
    with state.record_step(state={}, extras={"episode_id": "ep"}):
        state.save("agentview_high.png", np.zeros((160, 160, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)

    sam3 = SimpleNamespace(segment=lambda *a, **kw: Sam3Result(found=True, mask=mask))
    obs = RGBDFrameRef(episode="ep", step=0, camera="agentview", resolution="high")
    segmented = segment_body(sam3, state, obs, world, point=[70, 70])
    assert isinstance(segmented, dict)
    assert segmented["body_xyz"][2] == np.float64(0.935)
    assert segmented["rim_z"] > 0.93
    assert segmented["table_z"] < 0.91


def test_corridor_palm_overlap_catches_obstacle_along_descent_path():
    # Endpoint contact=[0.0, 0.0, 0.80] is clear, but a raised obstacle sits at
    # y=+0.08 along the above->pre descent segment.
    rows, cols = np.mgrid[-80:81, -80:81] * 0.003
    world = np.stack((cols, rows, np.full_like(rows, 0.80)), axis=-1)
    obstacle = (np.abs(cols) < 0.025) & (rows > 0.055) & (rows < 0.110)
    world[obstacle, 2] = 0.96

    waypoints = [[0.0, 0.0, 0.95], [0.0, 0.0, 0.82]]
    current_quat = Rotation.from_euler("xz", [np.pi, 0.0]).as_quat().tolist()

    # With yaw=0 (jaw axis along y), the palm hits the obstacle along the descent.
    blocked = corridor_palm_overlap(world, waypoints, 0.0, z_floor=0.83)
    assert blocked > 0
    best_yaw, min_overlap = choose_clear_yaw(
        world, waypoints, current_quat, z_floor=0.83
    )
    assert min_overlap == 0
    assert min_overlap < blocked
    assert isinstance(best_yaw, float)


def test_corridor_palm_overlap_respects_per_waypoint_floor():
    rows, cols = np.mgrid[-80:81, -80:81] * 0.003
    world = np.stack((cols, rows, np.full_like(rows, 0.90)), axis=-1)
    low_obstacle = (np.abs(cols) < 0.03) & (rows > 0.05) & (rows < 0.11)
    world[low_obstacle, 2] = 0.96

    assert (
        corridor_palm_overlap(world, [[0.0, 0.0, 1.00]], 0.0, z_floor=0.92, z_ceil=1.40)
        == 0
    )
    assert (
        corridor_palm_overlap(world, [[0.0, 0.0, 0.91]], 0.0, z_floor=0.92, z_ceil=1.40)
        > 0
    )
