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
from components.tools.rgbd.geometry.manipulation import (
    choose_clear_yaw,
    corridor_obstacle_cells,
    corridor_palm_overlap,
    fit_vertical_plane,
    overhead_obstacle_cells,
)
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.primitives import PANDA_SPEC, carry_hops, is_top_down
from robots.libero.skills.base import segment_body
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


def test_corridor_obstacle_cells_and_overhead_cells_are_resolution_invariant():
    def make_world(n: int) -> np.ndarray:
        rows, cols = np.mgrid[-n // 2 : n // 2, -n // 2 : n // 2] * (0.48 / n)
        world = np.stack((cols, rows, np.full_like(rows, 0.80)), axis=-1)
        obstacle = (np.abs(cols) < 0.025) & (rows > 0.055) & (rows < 0.110)
        world[obstacle, 2] = 0.96
        return world

    med_res = make_world(256)
    high_res = make_world(512)
    waypoints = [[0.0, 0.0, 0.90]]
    cells_med = corridor_obstacle_cells(med_res, waypoints, 0.0, z_floor=0.83)
    cells_high = corridor_obstacle_cells(high_res, waypoints, 0.0, z_floor=0.83)
    assert cells_med > 0 and cells_high > 0
    assert abs(cells_med - cells_high) <= 4

    assert overhead_obstacle_cells(high_res, [0.0, 0.08], 0.85, 1.05, 0.05) >= 4
    assert overhead_obstacle_cells(high_res, [0.18, 0.08], 0.85, 1.05, 0.05) == 0


def test_carry_hops_lifts_and_splits_long_xy_moves():
    calls = []

    class FakeEnv:
        terminated = False
        truncated = False

    class FakePrimitives:
        env = FakeEnv()

        def move_to(self, **kwargs):
            calls.append(kwargs["xyz"])
            return SimpleNamespace(data={"final_eef_pos": kwargs["xyz"]})

    moves = []
    ended = carry_hops(
        FakePrimitives(),
        [0.0, 0.0, 0.80],
        [0.45, 0.0],
        0.95,
        -1.0,
        moves,
        hop_m=PANDA_SPEC.carry_hop_m,
    )
    assert ended is False
    assert calls[0] == [0.0, 0.0, 0.95]
    assert len(calls) == 3  # 1 lift + 2 intermediate hops for 0.45m (< 0.20m each)
    assert [m["stage"] for m in moves] == ["lift", "carry", "carry"]


def test_fit_vertical_plane_is_top_down_and_overhead_exclude_xy():
    assert is_top_down([1.0, 0.0, 0.0, 0.0]) is True
    assert is_top_down([0.5, 0.5, 0.5, 0.5]) is False

    rows, cols = np.mgrid[-32:32, -32:32]
    world = np.stack(
        (np.full_like(rows, 0.10, dtype=float), cols * 0.005, 1.1 - rows * 0.005),
        axis=-1,
    )
    fit = fit_vertical_plane(world, [[32, 32]], [0.6, 0.0, 1.3])
    assert fit is not None
    surf, normal = fit
    np.testing.assert_allclose(normal, [1.0, 0.0, 0.0], atol=1e-4)

    occ_world = np.array([[[0.0, 0.0, 1.0], [0.02, 0.02, 1.0]]])
    assert overhead_obstacle_cells(occ_world, [0.0, 0.0], 0.9, 1.2, 0.06) >= 2
    assert (
        overhead_obstacle_cells(
            occ_world, [0.0, 0.0], 0.9, 1.2, 0.06, exclude_xy=[0.0, 0.0]
        )
        == 0
    )
