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

"""Offline unit tests for Stage 4 LIBERO turn_knob and hinged_door skills."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from robots.libero import toolkit
from robots.libero.skills.hinged_door.tools import bind_hinged_door
from robots.libero.skills.registry import SkillContext
from robots.libero.skills.turn_knob.tools import bind_turn_knob
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult


def _setup_robot(tmp_path, world: np.ndarray, eef_pos: list[float]):
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "ep-stage4"}):
        state.save("agentview_high.png", np.zeros((64, 64, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)
        state.save(
            "agentview_metadata.json",
            {
                "extrinsic_cam2world": [
                    [1.0, 0.0, 0.0, 0.65],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.35],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            },
        )
    robot = object.__new__(toolkit.LiberoToolkit)
    Toolkit.__init__(
        robot, state=state, memory=None, dashboard_events=NullDashboardEventSink()
    )
    calls = []
    pos = list(eef_pos)
    env = SimpleNamespace(
        terminated=False,
        truncated=False,
        raw_obs=lambda: {
            "robot0_eef_pos": list(pos),
            "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
            "robot0_gripper_qpos": [0.04, -0.04],
        },
    )

    def move_to(*, xyz, **_kwargs):
        pos[:] = xyz
        calls.append(("move_to", list(xyz)))
        return ToolResult(
            data={
                "final_eef_pos": list(xyz),
                "final_dist_m": 0.002,
                "terminated": False,
            }
        )

    def move_pose(*, xyz, target_quat, **_kwargs):
        pos[:] = xyz
        calls.append(("move_pose", list(xyz), list(target_quat)))
        return ToolResult(
            data={
                "final_eef_pos": list(xyz),
                "final_dist_m": 0.002,
                "final_rotation_error_rad": 0.01,
                "terminated": False,
            }
        )

    def rotate_wrist(*, delta_yaw=0.0, **_kwargs):
        calls.append(("rotate_wrist", float(delta_yaw)))
        return ToolResult(
            data={
                "start_yaw": 0.0,
                "final_yaw": float(delta_yaw),
                "final_eef_pos": list(pos),
                "final_yaw_error_rad": 0.01,
                "terminated": False,
            }
        )

    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=env, model=None, sam3_client=None, check_cancelled=robot.raise_if_cancelled
    )
    primitives.move_to = move_to
    primitives.move_pose = move_pose
    primitives.rotate_wrist = rotate_wrist
    primitives.set_gripper = lambda **kw: (
        calls.append(("set_gripper", kw)),
        ToolResult(data={}),
    )[1]
    primitives.release = lambda **kw: (
        calls.append(("release", kw)),
        ToolResult(data={}),
    )[1]
    robot._primitives = primitives
    ctx = SkillContext(
        state=state,
        primitives=primitives,
        sam3_client=None,
        grounder=None,
        check_cancelled=robot.raise_if_cancelled,
    )
    robot.add_tool(bind_turn_knob(ctx).tool)
    robot.add_tool(bind_hinged_door(ctx).tool)
    robot.get_env_state = lambda **kwargs: ToolResult(data=dict(kwargs["result"]))
    obs = {
        "episode": "ep-stage4",
        "step": 0,
        "camera": "agentview",
        "resolution": "high",
    }
    return robot, obs, calls


@pytest.mark.parametrize(
    ("direction", "sign"), [("ccw", 1.0), ("cw", -1.0), ("on", 1.0), ("off", -1.0)]
)
def test_turn_knob_rotates_with_expected_sign_and_rejects_stale_frame(
    tmp_path, direction, sign
):
    rows, cols = np.indices((64, 64))
    world = np.stack((cols * 0.005, rows * 0.005, np.full((64, 64), 0.90)), axis=-1)
    knob = (abs(rows - 32) <= 3) & (abs(cols - 32) <= 3)
    world[knob, 2] = 0.935
    robot, obs, calls = _setup_robot(tmp_path, world, [0.16, 0.16, 1.15])

    stale = robot.execute_tool(
        "turn_knob",
        {"observation": {**obs, "episode": "wrong"}, "knob_point": [32, 32]},
    )
    assert "error" in stale.data

    res = robot.execute_tool(
        "turn_knob",
        {
            "observation": obs,
            "knob_point": [32, 32],
            "direction": direction,
            "angle_deg": 90.0,
        },
    )
    assert res.data["phase"] in {"turn", "release"}
    rot_angles = [c[1] for c in calls if c[0] == "rotate_wrist"]
    assert rot_angles
    assert all(angle * sign > 0 for angle in rot_angles)
    assert sum(rot_angles) == pytest.approx(sign * np.deg2rad(90.0), abs=1e-4)


def test_turn_knob_adapts_grasp_depth_and_reverses_at_mechanical_stop(tmp_path):
    rows, cols = np.indices((64, 64))
    thin_world = np.stack(
        (cols * 0.005, rows * 0.005, np.full((64, 64), 0.90)), axis=-1
    )
    knob = (abs(rows - 32) <= 3) & (abs(cols - 32) <= 3)
    thin_world[knob, 2] = 0.912
    robot_thin, obs, _ = _setup_robot(tmp_path / "thin", thin_world, [0.16, 0.16, 1.15])
    res_thin = robot_thin.execute_tool(
        "turn_knob", {"observation": obs, "knob_point": [32, 32], "angle_deg": 45.0}
    )

    tall_world = thin_world.copy()
    tall_world[knob, 2] = 0.950
    robot_tall, obs_tall, _ = _setup_robot(
        tmp_path / "tall", tall_world, [0.16, 0.16, 1.15]
    )
    res_tall = robot_tall.execute_tool(
        "turn_knob",
        {"observation": obs_tall, "knob_point": [32, 32], "angle_deg": 45.0},
    )
    assert res_thin.data["knob_height_m"] < res_tall.data["knob_height_m"]
    assert res_tall.data["grasp_z"] > res_thin.data["grasp_z"]
    assert res_thin.data["grasp_z"] >= 0.908

    # Mechanical stop on +yaw probe reverses to -yaw and stops cleanly at end stop.
    robot_auto, obs_auto, calls_auto = _setup_robot(
        tmp_path / "auto", tall_world, [0.16, 0.16, 1.15]
    )
    neg_count = 0

    def blocked_pos_rotate(*, delta_yaw=0.0, **_kwargs):
        nonlocal neg_count
        calls_auto.append(("rotate_wrist", float(delta_yaw)))
        if delta_yaw > 0:
            achieved = 0.01  # Blocked against CCW stop.
        else:
            neg_count += 1
            achieved = float(delta_yaw) if neg_count <= 2 else 0.02
        return ToolResult(
            data={
                "start_yaw": 0.0,
                "final_yaw": achieved,
                "final_eef_pos": [0.16, 0.16, 0.94],
                "terminated": False,
            }
        )

    robot_auto._primitives.rotate_wrist = blocked_pos_rotate
    res_auto = robot_auto.execute_tool(
        "turn_knob",
        {"observation": obs_auto, "knob_point": [32, 32], "direction": "auto"},
    )
    rot_angles = [c[1] for c in calls_auto if c[0] == "rotate_wrist"]
    assert rot_angles[0] > 0
    assert all(a < 0 for a in rot_angles[1:])
    assert res_auto.data["achieved_deg"] > 30.0


def test_hinged_door_open_uses_measured_radius_and_vertical_bar_orientation(
    tmp_path,
):
    def make_door_world(y_span: float):
        rows, cols = np.indices((64, 64))
        ys = np.linspace(-0.04, y_span, 64)[None, :]
        world = np.stack(
            (
                np.zeros((64, 64)),
                np.broadcast_to(ys, (64, 64)),
                1.15 - (rows - 16) * 0.005,
            ),
            axis=-1,
        )
        handle = (abs(cols - 10) <= 2) & (abs(rows - 32) <= 6)
        world[handle, 0] = 0.025
        return world

    narrow_world = make_door_world(0.18)
    wide_world = make_door_world(0.36)
    robot_narrow, obs, _ = _setup_robot(
        tmp_path / "narrow", narrow_world, [0.20, 0.0, 1.15]
    )
    robot_wide, obs_wide, _ = _setup_robot(
        tmp_path / "wide", wide_world, [0.20, 0.0, 1.15]
    )

    res = robot_narrow.execute_tool(
        "hinged_door",
        {
            "observation": obs,
            "action": "open",
            "handle_point": [32, 10],
            "door_point": [32, 42],
            "sweep_deg": 80.0,
        },
    )
    res_wide = robot_wide.execute_tool(
        "hinged_door",
        {
            "observation": obs_wide,
            "action": "open",
            "handle_point": [32, 10],
            "door_point": [32, 42],
            "sweep_deg": 80.0,
        },
    )
    assert res.data["action"] == "open"
    assert res_wide.data["radius_m"] > res.data["radius_m"] + 0.10
    arc_moves = [m for m in res.data["moves"] if m["stage"] == "arc"]
    assert len(arc_moves) == 4
    # Handle must swing outward (+x) along the arc.
    assert arc_moves[-1]["final_eef_pos"][0] > arc_moves[0]["final_eef_pos"][0]


def test_hinged_door_close_auto_corrects_hinge_and_exits_on_stall(tmp_path):
    rows, cols = np.indices((64, 64))
    # Open door plane at x = -0.18 spanning y in [0.0, 0.25], z in [0.92, 1.12]
    world = np.stack(
        (np.full((64, 64), -0.18), cols * 0.004, 1.12 - rows * 0.003), axis=-1
    )
    body_patch = (rows >= 10) & (rows <= 30) & (cols >= 48)
    world[body_patch, 0] = 0.05
    world[body_patch, 1] = 0.30
    world[body_patch, 2] = 1.02
    robot, obs, _calls = _setup_robot(tmp_path, world, [-0.15, 0.0, 1.15])

    # Even with wrong hinge_side='right', connected 3D extent picks hinge on +y side.
    res = robot.execute_tool(
        "hinged_door",
        {
            "observation": obs,
            "action": "close",
            "handle_point": [32, 5],
            "door_point": [32, 20],
            "hinge_side": "right",
        },
    )
    assert res.data["action"] == "close"
    arc_moves = [m for m in res.data["moves"] if m["stage"] == "arc_push"]
    assert len(arc_moves) == 5
    assert arc_moves[-1]["final_eef_pos"][0] > arc_moves[0]["final_eef_pos"][0]

    # When mechanical stop stalls motion after initial movement, closed-loop sweep stops early.
    robot_stall, obs_stall, _ = _setup_robot(
        tmp_path / "stall", world, [-0.15, 0.0, 1.15]
    )
    orig_move_to = robot_stall._primitives.move_to
    arc_count = 0

    def stall_after_two(*, xyz, **kwargs):
        nonlocal arc_count
        if abs(xyz[2] - 1.024) < 0.02 and xyz[0] > -0.21:
            arc_count += 1
            if arc_count >= 2:
                cur = robot_stall._primitives.env.raw_obs()["robot0_eef_pos"]
                return ToolResult(
                    data={
                        "final_eef_pos": list(cur),
                        "final_dist_m": 0.05,
                        "terminated": False,
                    }
                )
        return orig_move_to(xyz=xyz, **kwargs)

    robot_stall._primitives.move_to = stall_after_two
    res_stall = robot_stall.execute_tool(
        "hinged_door",
        {"observation": obs_stall, "action": "close", "handle_point": [32, 5]},
    )
    stall_arcs = [m for m in res_stall.data["moves"] if m["stage"] == "arc_push"]
    assert len(stall_arcs) == 2


def test_hinged_door_open_snaps_off_handle_click_to_protruding_handle(tmp_path):
    rows, cols = np.indices((64, 64))
    world = np.stack(
        (np.zeros((64, 64)), (cols - 32) * 0.005, 1.15 - (rows - 16) * 0.005),
        axis=-1,
    )
    handle = (abs(cols - 18) <= 2) & (abs(rows - 32) <= 6)
    world[handle, 0] = 0.025
    robot, obs, _ = _setup_robot(tmp_path, world, [0.20, 0.0, 1.15])

    # Click slightly off the protruding handle onto flat door panel [32, 23]; snaps back to x=0.025.
    res = robot.execute_tool(
        "hinged_door",
        {"observation": obs, "action": "open", "handle_point": [32, 23]},
    )
    assert res.data["action"] == "open"
    assert res.data["handle_xyz"][0] == pytest.approx(0.025, abs=0.005)
