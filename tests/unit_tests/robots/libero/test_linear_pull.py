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

"""Contracts for linear pull geometry from calibrated pixels."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.models.molmo.client import MolmoResult
from components.tools.rgbd.geometry.manipulation import (
    PullGeometry,
    measure_pull_geometry,
)
from components.tools.rgbd.geometry.manipulation import (
    front_band_shifts as _front_band_shifts,
)
from components.tools.rgbd.geometry.manipulation import (
    low_handle_grasp_pose as _low_handle_grasp,
)
from components.tools.rgbd.geometry.manipulation import (
    nearby_handle_front as _nearby_handle,
)
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.linear_pull.skill import LinearPullSkill
from rpent.session import EnvState
from rpent.tools import ToolResult


@pytest.mark.parametrize("yaw", [-75, 0, 34, 165])
@pytest.mark.parametrize("face_point", [[60, 75], None])
def test_linear_pull_follows_front_normal(
    yaw: float, face_point: list[int] | None
) -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    world[55:66, 35:56, 1] = 0.027
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    offset = np.array([0.22, -0.34, 0.01])
    measured = measure_pull_geometry(
        rotation.apply(world.reshape(-1, 3)).reshape(world.shape) + offset,
        [60, 45],
        face_point,
    )
    np.testing.assert_allclose(measured.axis, rotation.apply([0, 1, 0]), atol=1e-6)
    np.testing.assert_allclose(
        measured.handle, rotation.apply([0.09, 0.027, 1.12]) + offset
    )
    assert measured.protrusion == pytest.approx(0.027)


def test_linear_pull_rejects_a_flat_surface_without_a_handle() -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    with pytest.raises(ValueError, match="Handle depth is inconsistent"):
        measure_pull_geometry(world, [60, 45], [60, 75])


def test_nearby_handle_requires_agreeing_samples() -> None:
    row, col = np.mgrid[:256, :256]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    selection = [128, 128]
    assert _nearby_handle(world, selection) is None
    world[123:134, 129:155, 1] = 0.027
    assert _nearby_handle(world, selection) is None

    world[123:134, 100:129, 1] = 0.027
    world[128, 128] = np.nan

    with pytest.raises(ValueError):
        measure_pull_geometry(world, selection)
    nearby = _nearby_handle(world, selection)
    assert nearby is not None
    point, geometry = nearby
    assert max(map(abs, np.asarray(point) - selection)) == 4
    np.testing.assert_allclose(geometry.axis, [0, 1, 0], atol=1e-6)


@pytest.mark.parametrize("yaw", [0, 63, -120])
def test_low_handle_grasp_uses_bar_extent_and_support_clearance(yaw: float) -> None:
    row, col = np.mgrid[:120, :120]
    frame = np.stack(
        ((col - 60) * 0.002, 0.04 + row * 0.002, np.full_like(row, 0.90, dtype=float)),
        axis=-1,
    )
    frame[20:30, 38:82, 1] = 0.0
    frame[20:30, 38:82, 2] = 0.955
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    world = rotation.apply(frame.reshape(-1, 3)).reshape(frame.shape)
    geometry = PullGeometry(
        surface=rotation.apply([0.0, -0.025, 0.955]),
        handle=rotation.apply([0.0, 0.0, 0.955]),
        axis=rotation.apply([0.0, 1.0, 0.0]),
        protrusion=0.025,
    )

    grasp = _low_handle_grasp(world, geometry)
    assert grasp is not None
    contact, wrist = grasp
    x, y, z = rotation.inv().apply(contact)
    assert 0.025 < x < 0.035
    assert y == pytest.approx(0.002)
    assert z == pytest.approx(0.955)
    assert abs(wrist.apply([0, 1, 0]) @ rotation.apply([1, 0, 0])) > 0.99

    world[..., 2][world[..., 2] < 0.93] -= 0.06
    assert _low_handle_grasp(world, geometry) is None


@pytest.mark.parametrize("residual", [0.020, 0.060])
@pytest.mark.parametrize("use_molmo", [False, True])
def test_pull_hands_off_a_stalled_descent(tmp_path, residual, use_molmo) -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    world[55:66, 35:56, 1] = 0.027
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "pull"}):
        state.save("agentview_high.png", np.zeros((100, 100, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)

    class Primitives:
        env = SimpleNamespace(
            terminated=False,
            truncated=False,
            raw_obs=lambda: {
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_eef_pos": [0.09, 0.132, 1.18],
            },
        )

        @staticmethod
        def move_to(*, xyz, **kwargs):
            distance = residual if xyz[2] < 1.2 else 0.0
            return ToolResult(data={"final_dist_m": distance})

        @staticmethod
        def move_pose(**kwargs):
            return ToolResult(
                data={"final_dist_m": 0.0, "final_rotation_error_rad": 0.0}
            )

    args = {
        "observation": RGBDFrameRef(
            episode="pull", step=0, camera="agentview", resolution="high"
        ),
        "face_point": [60, 75],
    }

    grounding_calls = []

    def ground(image, handle):
        assert image == state.load_bytes("agentview_high.png", step=0)
        assert handle == "horizontal handle on the middle drawer"
        grounding_calls.append(handle)
        return MolmoResult(found=True, point_xy=(45, 60), image_size=(100, 100))

    skill = LinearPullSkill(
        state,
        Primitives(),
        grounder=SimpleNamespace(ground=ground) if use_molmo else None,
    )
    if use_molmo:
        result = skill.pull(
            **args, handle="horizontal handle on the middle drawer", handle_point=[0, 0]
        ).data
        assert result["handle_point"] == [60, 45]
        assert len(grounding_calls) == 1
        retry = skill.pull(**args, handle_point=[60, 45])
        assert retry.data["status"] == result["status"]
        assert len(grounding_calls) == 1
    else:
        missing = skill.pull(**args, handle="horizontal handle on the middle drawer")
        assert "handle_point" in missing.data["error"]
        assert not missing.capture_observation
        result = skill.pull(**args, handle_point=[60, 45]).data
    stages = ["orient", "lower"]
    if residual > 0.025:
        stages.extend(["retreat", "reorient", "tilted_orient", "tilted_align"])
    assert [move["stage"] for move in result["moves"]] == stages
    assert result["stage"] == stages[-1]
    assert result["status"] == "needs_continuation"
    expected = [0.09, 0.053, 1.16] if residual > 0.025 else [0.09, 0.132, 1.12]
    assert result["recovery"]["target_xyz"] == pytest.approx(expected)
    assert result["recovery"]["gripper_command"] == -1
    assert result["recovery"]["observed_travel_m"] == 0.0
    assert result["terminated"] is False


def test_pull_tracks_the_front_beside_the_handle(tmp_path) -> None:
    row, col = np.mgrid[-40:41, -40:41]
    original = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    original[35:46, 22:59, 1] = 0.027
    front = PullGeometry(
        surface=np.array([0.0, 0.0, 1.0]),
        handle=np.array([0.0, 0.027, 1.0]),
        axis=np.array([0.0, 1.0, 0.0]),
        protrusion=0.027,
    )
    moved = original.copy()
    moved[..., 1] += 0.026
    moved[35:46, 22:59] = np.nan
    reference = _front_band_shifts(original, front, 0.0)
    live = original
    primitives = SimpleNamespace(camera_world_map=lambda *_: (live, {}))
    skill = LinearPullSkill(EnvState(tmp_path), primitives)

    assert len(reference) == 2
    assert skill._front_displacement(front, 0.028, reference) is None
    live = moved
    assert skill._front_displacement(front, 0.028, reference) == pytest.approx(0.026)


def test_close_panel_pushes_inward_along_measured_normal(tmp_path) -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "close"}):
        state.save("agentview_high.png", np.zeros((100, 100, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)

    recorded_moves = []

    class Primitives:
        env = SimpleNamespace(
            terminated=False,
            truncated=False,
            raw_obs=lambda: {
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_eef_pos": [0.10, 0.25, 1.10],
            },
        )

        @staticmethod
        def set_gripper(**kwargs):
            return ToolResult(data={})

        @staticmethod
        def move_pose(*, xyz, **kwargs):
            recorded_moves.append(("move_pose", xyz))
            return ToolResult(data={"final_dist_m": 0.0, "final_eef_pos": xyz})

        @staticmethod
        def move_to(*, xyz, **kwargs):
            recorded_moves.append(("move_to", xyz))
            return ToolResult(
                data={"final_dist_m": 0.0, "final_eef_pos": xyz, "stalled": False}
            )

        @staticmethod
        def camera_world_map(*_):
            moved = world.copy()
            moved[..., 1] -= 0.08
            return moved, {}

    skill = LinearPullSkill(state, Primitives())
    result = skill.close_panel(
        observation=RGBDFrameRef(
            episode="close", step=0, camera="agentview", resolution="high"
        ),
        panel_point=[50, 50],
        travel_m=0.08,
    ).data
    assert result["phase"] == "close"
    assert result["observed_inward_m"] == pytest.approx(0.08)
    # Must push inward along -axis (toward negative y).
    push_targets = [xyz for kind, xyz in recorded_moves if kind == "move_to"]
    assert push_targets[1][1] < push_targets[0][1]


def test_close_panel_and_pull_closed_loop_exit_on_stall(tmp_path) -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    world[45:56, 35:66, 1] = 0.027
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "cl"}):
        state.save("agentview_high.png", np.zeros((100, 100, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)

    class ClosePrimitives:
        env = SimpleNamespace(
            terminated=False,
            truncated=False,
            raw_obs=lambda: {
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_eef_pos": [0.10, 0.25, 1.10],
            },
        )

        @staticmethod
        def set_gripper(**kwargs):
            return ToolResult(data={})

        @staticmethod
        def move_pose(*, xyz, **kwargs):
            return ToolResult(data={"final_dist_m": 0.0, "final_eef_pos": xyz})

        @staticmethod
        def move_to(*, xyz, **kwargs):
            # Clamp inward motion at y = -0.06 to simulate flush drawer stop.
            clamped = [xyz[0], max(xyz[1], -0.06), xyz[2]]
            return ToolResult(
                data={"final_dist_m": 0.0, "final_eef_pos": clamped, "stalled": False}
            )

        @staticmethod
        def camera_world_map(*_):
            moved = world.copy()
            moved[..., 1] -= 0.06
            return moved, {}

    close_skill = LinearPullSkill(state, ClosePrimitives())
    close_res = close_skill.close_panel(
        observation=RGBDFrameRef(
            episode="cl", step=0, camera="agentview", resolution="high"
        ),
        panel_point=[50, 75],
    ).data
    push_moves = [m for m in close_res["moves"] if m["stage"] == "push"]
    assert 2 <= len(push_moves) <= 3

    # Closed-loop pull stops cleanly without error once displacement plateaus after step 0.
    class PullPrimitives:
        def __init__(self) -> None:
            self.quat = [1.0, 0.0, 0.0, 0.0]
            self.pos = [0.10, 0.02, 1.10]
            self.env = SimpleNamespace(
                terminated=False,
                truncated=False,
                raw_obs=lambda: {
                    "robot0_eef_quat": list(self.quat),
                    "robot0_eef_pos": list(self.pos),
                    "robot0_gripper_qpos": [0.02, -0.02],
                },
            )

        @staticmethod
        def set_gripper(**kwargs):
            return ToolResult(data={})

        @staticmethod
        def release(**kwargs):
            return ToolResult(data={})

        def move_pose(self, *, xyz, target_quat, **kwargs):
            self.pos = list(xyz)
            self.quat = list(target_quat)
            return ToolResult(
                data={
                    "final_dist_m": 0.0,
                    "final_rotation_error_rad": 0.0,
                    "final_eef_pos": xyz,
                }
            )

        def move_to(self, *, xyz, **kwargs):
            self.pos = list(xyz)
            return ToolResult(
                data={"final_dist_m": 0.0, "final_eef_pos": xyz, "stalled": False}
            )

        @staticmethod
        def camera_world_map(*_):
            moved = world.copy()
            moved[..., 1] += 0.045
            moved[45:56, 35:66] = np.nan
            return moved, {}

    pull_skill = LinearPullSkill(state, PullPrimitives())
    pull_res = pull_skill.pull(
        observation=RGBDFrameRef(
            episode="cl", step=0, camera="agentview", resolution="high"
        ),
        handle_point=[50, 50],
        face_point=[50, 75],
    ).data
    assert "error" not in pull_res
    assert pull_res["observed_travel_m"] == pytest.approx(0.045)
    assert pull_res["phase"] == "release"


def test_close_panel_uses_horizontal_wrist_when_overhead_is_blocked(tmp_path) -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 0.90 + row * 0.0015), axis=-1)
    # Overhanging upper drawer/cabinet above the recessed push corridor (y = -0.06..-0.18, z = 1.05).
    world[80:95, 30:70, 1] = -0.10
    world[80:95, 30:70, 2] = 1.05
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "bot"}):
        state.save("agentview_high.png", np.zeros((100, 100, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)

    pose_quats = []

    class BotPrimitives:
        env = SimpleNamespace(
            terminated=False,
            truncated=False,
            raw_obs=lambda: {
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_eef_pos": [0.10, 0.25, 1.10],
            },
        )

        @staticmethod
        def set_gripper(**kwargs):
            return ToolResult(data={})

        @staticmethod
        def move_pose(*, xyz, target_quat, **kwargs):
            pose_quats.append(list(target_quat))
            return ToolResult(data={"final_dist_m": 0.0, "final_eef_pos": xyz})

        @staticmethod
        def move_to(*, xyz, **kwargs):
            return ToolResult(
                data={"final_dist_m": 0.0, "final_eef_pos": xyz, "stalled": False}
            )

        @staticmethod
        def camera_world_map(*_):
            return world.copy(), {}

    skill = LinearPullSkill(state, BotPrimitives())
    res = skill.close_panel(
        observation=RGBDFrameRef(
            episode="bot", step=0, camera="agentview", resolution="high"
        ),
        panel_point=[40, 50],
    ).data
    assert res["phase"] == "close"
    assert pose_quats
    tool_z = Rotation.from_quat(pose_quats[0]).as_matrix()[:, 2]
    # Tilted wrist pitches tool Z toward -y (into panel) while still angled downward.
    assert float(tool_z[1]) < -0.4 and float(tool_z[2]) < -0.5


def test_pull_snaps_shallow_edge_click_to_bar_center(tmp_path) -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.004, np.zeros_like(row), 0.90 + row * 0.004), axis=-1)
    # Shallow root at [50, 50] (+0.012 m), deeper bar center at [50, 52..66] (+0.028 m).
    world[45:56, 40:51, 1] = 0.012
    world[45:56, 51:66, 1] = 0.028
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "snap"}):
        state.save("agentview_high.png", np.zeros((100, 100, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)

    class SnapPrimitives:
        def __init__(self) -> None:
            self.quat = [1.0, 0.0, 0.0, 0.0]
            self.pos = [0.10, 0.05, 1.12]
            self.env = SimpleNamespace(
                terminated=False,
                truncated=False,
                raw_obs=lambda: {
                    "robot0_eef_quat": list(self.quat),
                    "robot0_eef_pos": list(self.pos),
                    "robot0_gripper_qpos": [0.02, -0.02],
                },
            )

        @staticmethod
        def set_gripper(**kwargs):
            return ToolResult(data={})

        @staticmethod
        def release(**kwargs):
            return ToolResult(data={})

        def move_pose(self, *, xyz, target_quat, **kwargs):
            self.pos = list(xyz)
            self.quat = list(target_quat)
            return ToolResult(
                data={
                    "final_dist_m": 0.0,
                    "final_rotation_error_rad": 0.0,
                    "final_eef_pos": xyz,
                }
            )

        def move_to(self, *, xyz, **kwargs):
            self.pos = list(xyz)
            return ToolResult(
                data={"final_dist_m": 0.0, "final_eef_pos": xyz, "stalled": False}
            )

        @staticmethod
        def camera_world_map(*_):
            moved = world.copy()
            moved[..., 1] += 0.045
            moved[45:56, 42:62] = np.nan
            return moved, {}

    skill = LinearPullSkill(state, SnapPrimitives())
    res = skill.pull(
        observation=RGBDFrameRef(
            episode="snap", step=0, camera="agentview", resolution="high"
        ),
        handle_point=[50, 50],
        face_point=[50, 75],
    ).data
    assert res.get("refined_handle_point") is not None
    assert float(res["handle_xyz"][1]) > 0.020
