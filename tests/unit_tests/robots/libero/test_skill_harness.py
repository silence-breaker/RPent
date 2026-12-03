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


def test_push_plan_stroke_ignores_bordering_rim_but_steers_around_low_obstacle():
    from robots.libero.skills.push.skill import _plan_stroke

    rows, cols = np.mgrid[:256, :256]
    xs = (rows - 128) * 0.004
    ys = (cols - 128) * 0.004
    zs = np.full((256, 256), 0.90, dtype=float)

    # Circular plate centered at (0, 0) with radius 0.06m, rim height 0.918m (border
    # extends 1px outside the SAM mask so edge pixels sit unmasked at r ~= 0.06..0.068).
    dist_center = np.hypot(xs, ys)
    body_geom = dist_center <= 0.064
    zs[body_geom] = 0.916
    zs[(dist_center >= 0.052) & body_geom] = 0.918
    static_exclude = dist_center <= 0.056

    world = np.stack((xs, ys, zs), axis=-1)
    samples = world[static_exclude]
    body = {
        "mask": static_exclude,
        "samples": samples,
        "body_xyz": np.median(samples, axis=0),
        "rim_z": float(np.percentile(samples[:, 2], 90)),
        "table_z": 0.90,
    }
    goal_xyz = np.array([0.0, 0.24, 0.90])

    # Clear path: bordering unmasked rim pixels must NOT trigger escape mode.
    _, _, _, dir_clear, _, _, esc_clear = _plan_stroke(
        world, static_exclude, body, goal_xyz, None
    )
    assert esc_clear is False
    assert dir_clear[1] > 0.95

    # Genuine low obstacle (table_z + 0.018m) straight ahead along +Y: must steer
    # around via a non-escape rear angle (not +90/-90 escape).
    obs_world = world.copy()
    low_obs = (np.abs(xs) <= 0.03) & (ys >= 0.09) & (ys <= 0.14)
    obs_world[low_obs, 2] = 0.918
    _, _, _, dir_steer, _, _, esc_steer = _plan_stroke(
        obs_world, static_exclude, body, goal_xyz, None
    )
    assert esc_steer is False
    assert abs(dir_steer[0]) > 0.2 and dir_steer[1] > 0.7


def test_push_rejects_raised_goal_point_without_moving(tmp_path):
    from components.models.sam3.client import Sam3Result
    from components.tools.rgbd.observation import RGBDFrameRef
    from robots.libero.skills.base import SkillContext
    from robots.libero.skills.push.skill import push
    from rpent.session import EnvState

    state = EnvState(tmp_path)
    rows, cols = np.indices((24, 24))
    body_mask = (cols >= 6) & (cols <= 10) & (rows >= 8) & (rows <= 12)
    raised_goal = (cols >= 16) & (cols <= 20) & (rows >= 8) & (rows <= 12)
    z_map = np.full((24, 24), 0.90, dtype=float)
    z_map[body_mask] = 0.916
    z_map[raised_goal] = 0.920
    world = np.stack((0.2 + cols * 0.01, 0.1 + rows * 0.01, z_map), axis=2)

    with state.record_step(
        state={
            "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
            "robot0_eef_pos": [0.2, 0.2, 1.0],
        },
        extras={"episode_id": "push-raised-goal"},
    ):
        state.save("agentview.png", np.zeros((24, 24, 3), dtype=np.uint8))
        state.save("agentview_world.npz", world)

    class FakeEnv:
        terminated = False
        truncated = False

        def raw_obs(self):
            return {
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_eef_pos": [0.2, 0.2, 1.0],
            }

    called = []
    sam3 = SimpleNamespace(
        segment=lambda *a, **kw: Sam3Result(found=True, mask=body_mask)
    )
    primitives = LiberoPrimitives(
        env=FakeEnv(),
        model=None,
        sam3_client=sam3,
        check_cancelled=lambda: None,
    )
    primitives.set_gripper = lambda **kw: called.append("set_gripper")
    ctx = SkillContext(
        state=state,
        primitives=primitives,
        sam3_client=sam3,
        check_cancelled=lambda: None,
    )
    obs = RGBDFrameRef(
        episode="push-raised-goal", step=0, camera="agentview", resolution="low"
    )
    res = push(obs, body_point=[10, 8], goal_point=[10, 18], context=ctx)
    assert res.data["phase"] == "localize"
    assert "raised object/surface" in res.data["error"]
    assert called == []


def test_hovering_arm_mask_excludes_wrist_column_but_keeps_tabletop_obstacles():
    from robots.libero.skills.push.skill import _hovering_arm_mask

    rows, cols = np.mgrid[:64, :64]
    xs = (rows - 32) * 0.01
    ys = (cols - 32) * 0.01
    zs = np.full((64, 64), 0.90, dtype=float)
    # Hovering forearm/wrist directly above eef=[0.0, 0.0, 1.11] at z=1.12
    wrist = np.hypot(xs, ys) <= 0.06
    zs[wrist] = 1.12
    # Nearby tabletop cabinet outside carry_hop_m (0.25m away) at z=1.08
    cabinet = xs <= -0.25
    zs[cabinet] = 1.08

    world = np.stack((xs, ys, zs), axis=-1)
    mask = _hovering_arm_mask(world, [0.0, 0.0, 1.11])
    assert mask is not None
    assert bool(mask[wrist].all())
    assert not bool(mask[cabinet].any())
    assert not bool(mask[(~wrist) & (~cabinet)].any())


def test_no_utf8_mojibake_in_libero_or_geometry_files():
    bad_markers = ("\ufffd", "\u9225")
    offenders = []
    for root_str in ("robots/libero", "components/tools/rgbd/geometry"):
        root = Path(root_str)
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in (".py", ".md"):
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if any(marker in line for marker in bad_markers):
                    offenders.append(f"{path}:{lineno}: {line.strip()}")
    assert offenders == []


def test_close_panel_fallback_keeps_anchor_on_fitted_front_plane_above_tabletop(
    tmp_path,
):
    from components.tools.rgbd.observation import RGBDFrameRef
    from robots.libero.skills.linear_pull.skill import LinearPullSkill
    from rpent.session import EnvState
    from rpent.tools import ToolResult

    rows, cols = np.mgrid[:128, :128]
    xs = (cols - 64) * 0.004
    ys = np.where(rows < 72, 0.06, 0.06 - (rows - 72) * 0.004)
    zs = np.where(rows < 72, 0.95 + (72 - rows) * 0.004, 0.90)
    world = np.stack((xs, ys, zs), axis=-1)

    state = EnvState(tmp_path)
    with state.record_step(
        state={
            "robot0_eef_pos": [0.0, -0.08, 1.15],
            "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
        },
        extras={"episode_id": "ep-close-fallback"},
    ):
        state.save("agentview.png", np.zeros((128, 128, 3), dtype=np.uint8))
        state.save("agentview_world.npz", world)
        state.save(
            "agentview_metadata.json",
            {
                "extrinsic_cam2world": [
                    [1, 0, 0, 0.0],
                    [0, 1, 0, -0.45],
                    [0, 0, 1, 1.35],
                    [0, 0, 0, 1],
                ]
            },
        )

    captured: list[tuple[str, list[float]]] = []

    class _DummyEnv:
        terminated = False
        truncated = False

        def raw_obs(self):
            return {
                "robot0_eef_pos": np.array([0.0, -0.08, 1.15]),
                "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            }

    class _DummyPrimitives:
        env = _DummyEnv()

        def set_gripper(self, **_kw):
            return None

        def move_pose(self, *, xyz, **_kw):
            captured.append(("move_pose", [float(v) for v in xyz]))
            return ToolResult(data={"final_dist_m": 0.004, "final_eef_pos": list(xyz)})

        def move_to(self, *, xyz, **_kw):
            captured.append(("move_to", [float(v) for v in xyz]))
            return ToolResult(data={"final_dist_m": 0.004, "final_eef_pos": list(xyz)})

        def camera_world_map(self, *_a):
            return world, {}

    skill = LinearPullSkill(
        state=state,
        primitives=_DummyPrimitives(),
        grounder=None,
    )
    obs = RGBDFrameRef(
        episode="ep-close-fallback", step=0, camera="agentview", resolution="low"
    )
    # Click on flat tabletop (row 80, z=0.90) adjacent to the vertical front plane (rows < 72).
    res = skill.close_panel(obs, panel_point=[80, 64])
    assert not res.data.get("error"), res.data
    assert captured
    # First move_to is align (pre_contact); its target Z must sit on the fitted front plane, not 0.90.
    align_xyz = next(pos for kind, pos in captured if kind == "move_to")
    assert align_xyz[2] >= 0.94
