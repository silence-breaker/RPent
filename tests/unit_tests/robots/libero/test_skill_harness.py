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

"""Unit tests for the Harness SKILL.md registry, unified pick_place, and manipulation geometry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from components.tools.rgbd.geometry.manipulation import measure_knob_pedestal
from robots.libero.primitives import LiberoPrimitives
from robots.libero.skills.registry import load_skill_specs, skill_selection_summary


def test_skill_markdown_specs_match_component_manifest():
    specs = load_skill_specs()
    assert set(specs) == {"transfer", "linear_pull", "hinged_door", "push", "turn_knob"}
    registered_tools = {
        tool_name for spec in specs.values() for tool_name in spec.tools
    }
    assert registered_tools == {
        "transfer",
        "pull",
        "close_panel",
        "hinged_door",
        "push",
        "turn_knob",
    }
    for name, spec in specs.items():
        assert spec.name == name
        assert spec.when_to_use
        assert spec.description
        assert Path(spec.path).name == "SKILL.md"

    summary = skill_selection_summary()
    for tool_id in (
        "robo.transfer",
        "robo.pull",
        "robo.close_panel",
        "robo.hinged_door",
        "robo.turn_knob",
        "robo.push",
    ):
        assert tool_id in summary


def test_measure_knob_pedestal_finds_adaptive_grasp_depth_and_ridge_yaw():
    rows, cols = np.mgrid[:64, :64]
    world = np.stack((cols * 0.004, rows * 0.004, np.full((64, 64), 0.90)), axis=-1)
    # Place an elongated 2.4 cm tall knob bar along x at pixel (32, 32)
    bar = (np.abs(rows - 32) <= 2) & (np.abs(cols - 32) <= 6)
    world[bar, 2] = 0.924

    measured = measure_knob_pedestal(world, [32, 32])
    assert not isinstance(measured, str)
    knob_xyz, grasp_z, bar_yaw, knob_height = measured
    assert knob_height == pytest.approx(0.024)
    assert 0.908 <= grasp_z < 0.924
    assert bar_yaw is not None
    assert abs(bar_yaw) < 0.2


def test_pick_place_horizontal_entry_executes_insert_and_retract():
    recorded_moves: list[tuple[str, list[float]]] = []

    class FakeEnv:
        terminated = False
        truncated = False

        def raw_obs(self):
            return {"robot0_eef_quat": [1.0, 0.0, 0.0, 0.0]}

        def step(self, action):
            raise AssertionError("not used directly")

    primitives = LiberoPrimitives(
        env=FakeEnv(),
        model=None,
        sam3_client=None,
        check_cancelled=lambda: None,
    )
    primitives._last_obs = {"robot0_eef_quat": [1.0, 0.0, 0.0, 0.0]}
    primitives._last_obs_eef_pos = np.array([0.0, 0.0, 1.05], dtype=np.float32)
    primitives._last_obs_gripper = 0.08

    def fake_move_to(xyz, **kwargs):
        pos = [round(float(v), 4) for v in xyz]
        recorded_moves.append(("move_to", pos))
        primitives._last_obs_eef_pos = np.asarray(xyz, dtype=np.float32)
        return SimpleNamespace(
            is_error=False,
            data={"final_eef_pos": pos, "final_dist_m": 0.002},
        )

    def fake_set_gripper(*, gripper, steps=5):
        primitives._last_obs_gripper = 0.025 if gripper > 0 else 0.08
        return SimpleNamespace(data={})

    def fake_release(*, max_steps=20):
        primitives._last_obs_gripper = 0.08
        return SimpleNamespace(data={})

    primitives.move_to = fake_move_to
    primitives.set_gripper = fake_set_gripper
    primitives.release = fake_release

    res = primitives.pick_place(
        step=0,
        pick_xyz=[0.0, 0.0, 0.85],
        place_xyz=[0.25, 0.0, 0.88],
        clearance_z=1.02,
        horizontal_entry=[0.0, -1.0],
        entry_standoff_m=0.14,
    )
    assert not res.is_error
    assert res.data["horizontal_entry"] is True
    assert res.data["phase"] == "release"
    phases = [m["phase"] for m in res.data["moves"]]
    assert "insert" in phases
    # Final move retracts back out to entry_xy at insert_z ([0.25, -0.14, 0.91])
    assert recorded_moves[-1][1][1] == -0.14
