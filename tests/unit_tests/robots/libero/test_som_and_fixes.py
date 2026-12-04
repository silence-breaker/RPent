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

"""Unit tests for LIBERO skill/motion fixes and RGB-D tabletop SoM overlay."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from components.models.sam3.client import Sam3Result
from components.tools.rgbd.geometry.manipulation import (
    measure_rim_or_support,
    measure_transfer_pose,
)
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.primitives import LiberoPrimitives
from robots.libero.skills.base import SkillContext
from robots.libero.skills.push.skill import _refresh_body
from robots.libero.skills.transfer.skill import TransferSkill
from robots.libero.som import build_tabletop_som
from rpent.session import EnvState
from rpent.tools import ToolResult


def test_measure_transfer_pose_pca_accepts_rotated_narrow_box():
    # Create a 0.14 m x 0.05 m box rotated 45 deg so axis-aligned X/Y span > 0.10 m.
    u = np.linspace(-0.07, 0.07, 30)
    v = np.linspace(-0.024, 0.024, 15)
    uu, vv = np.meshgrid(u, v)
    theta = np.deg2rad(45.0)
    x = np.cos(theta) * uu - np.sin(theta) * vv
    y = np.sin(theta) * uu + np.cos(theta) * vv
    z = np.full_like(x, 0.96)
    pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=-1)

    res = measure_transfer_pose(pts, "top_grasp", support_z=0.90)
    assert "xyz" in res, res
    assert "yaw" in res


def test_measure_rim_or_support_shallow_plate_vs_flat_table():
    xs, ys = np.meshgrid(np.linspace(-0.07, 0.07, 45), np.linspace(-0.07, 0.07, 45))
    r = np.hypot(xs, ys)
    in_disk = r <= 0.07
    # Shallow 14cm plate: support_z=0.90, interior=0.905, outer rim=0.912
    z_plate = np.where(r >= 0.045, 0.912, 0.905)
    plate_pts = np.stack([xs[in_disk], ys[in_disk], z_plate[in_disk]], axis=-1)
    plate_res = measure_rim_or_support(
        plate_pts,
        "adaptive_grasp",
        support_z=0.90,
        approach_xyz=[0.0, -0.30, 1.10],
    )
    assert "xyz" in plate_res, plate_res
    assert 0.902 <= plate_res["xyz"][2] <= 0.912

    # Flat tabletop patch: height difference < 0.004 must still be rejected.
    z_flat = np.full_like(r, 0.902)
    flat_pts = np.stack([xs[in_disk], ys[in_disk], z_flat[in_disk]], axis=-1)
    flat_res = measure_rim_or_support(
        flat_pts,
        "adaptive_grasp",
        support_z=0.90,
        approach_xyz=[0.0, -0.30, 1.10],
    )
    assert "error" in flat_res


def test_pick_place_accepts_lower_seated_contact_and_releases():
    class FakeEnv:
        terminated = False
        truncated = False

        def raw_obs(self):
            return {"robot0_eef_quat": [1.0, 0.0, 0.0, 0.0]}

    primitives = LiberoPrimitives(
        env=FakeEnv(),
        model=None,
        sam3_client=None,
        check_cancelled=lambda: None,
    )
    primitives._last_obs = {"robot0_eef_quat": [1.0, 0.0, 0.0, 0.0]}
    primitives._last_obs_eef_pos = np.array([0.0, 0.0, 1.05], dtype=np.float32)
    primitives._last_obs_gripper = 0.08
    release_called = []

    def fake_move_to(xyz, **kwargs):
        assert kwargs.get("max_steps", 0) >= 150
        # Simulate seated contact 3 cm above lower target_xyz with stalled=True.
        is_lower = xyz[2] < 0.92 and primitives._last_obs_gripper < 0.05
        actual = [xyz[0], xyz[1], xyz[2] + 0.03] if is_lower else list(xyz)
        dist = 0.03 if is_lower else 0.002
        primitives._last_obs_eef_pos = np.asarray(actual, dtype=np.float32)
        return SimpleNamespace(
            is_error=False,
            data={
                "final_eef_pos": actual,
                "final_dist_m": dist,
                "stalled": bool(is_lower),
            },
        )

    def fake_set_gripper(*, gripper, steps=5):
        primitives._last_obs_gripper = 0.025 if gripper > 0 else 0.08
        return SimpleNamespace(data={})

    def fake_release(*, max_steps=20):
        release_called.append(max_steps)
        primitives._last_obs_gripper = 0.08
        return SimpleNamespace(data={})

    primitives.move_to = fake_move_to
    primitives.set_gripper = fake_set_gripper
    primitives.release = fake_release

    res = primitives.pick_place(
        step=0,
        pick_xyz=[0.0, 0.0, 0.95],
        place_xyz=[0.18, 0.0, 0.89],
        clearance_z=1.10,
    )
    assert not res.is_error
    assert res.data["phase"] == "release"
    assert release_called == [25]


def test_transfer_clamps_clearance_z_and_surfaces_detail_error(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(
        state={"robot0_eef_pos": [0.0, 0.0, 1.17], "object_names": ["mug_1"]},
        extras={"episode_id": "ep1"},
    ):
        pass

    captured_clearance = []

    class FakePrimitives:
        def segment(self, **kwargs):
            return ToolResult(
                data={
                    "error": None,
                    "measurement": {"error": "Surface dimensions are outside the expected range"},
                }
            )

        def pick_place(self, **kwargs):
            captured_clearance.append(kwargs["clearance_z"])
            return ToolResult(data={"phase": "release", "terminated": True, "truncated": False})

    skill = TransferSkill(
        state=state,
        primitives=FakePrimitives(),
        sam3_client=object(),
        grounder=None,
        check_cancelled=lambda: None,
    )
    obs = RGBDFrameRef(episode="ep1", step=0, camera="agentview", resolution="high")
    err_res = skill._transfer_from_pixels(
        obs, [10, 10], "plate", None, "on", [20, 20]
    )
    assert "Surface dimensions are outside the expected range" in err_res.data["error"]

    ok_res = skill._execute_transfer(
        0,
        {"top_grasp": [0.0, 0.0, 1.25], "container_opening": [0.1, 0.1, 1.32]},
        None,
    )
    assert not ok_res.is_error
    # home_eef[2]=1.17 -> z_ceiling=1.35 instead of 1.32+0.14=1.46
    assert captured_clearance == [pytest.approx(1.35)]


def test_push_refresh_body_depth_component_fallback(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={"robot0_eef_pos": [0.0, 0.0, 1.20]}, extras={"episode_id": "ep2"}):
        pass

    h, w = 64, 64
    rows, cols = np.mgrid[:h, :w]
    world = np.stack((cols * 0.008 - 0.25, rows * 0.008 - 0.25, np.full((h, w), 0.90)), axis=-1)
    obj = (np.abs(rows - 32) <= 5) & (np.abs(cols - 36) <= 5)
    world[obj, 2] = 0.93

    class FakeEnv:
        def render_camera(self, camera_name, height=64, width=64):
            return np.zeros((height, width, 3), dtype=np.uint8)

        def raw_obs(self):
            return {"robot0_eef_pos": [0.0, 0.0, 1.25]}

    class FakePrimitives:
        env = FakeEnv()

        def camera_world_map(self, camera, size):
            cal = {
                "extrinsic_cam2world": np.eye(4).tolist(),
                "intrinsic_K": [[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]],
            }
            return world, cal

    class FailingSam3:
        def segment(self, *args, **kwargs):
            return Sam3Result(found=False, score=0.01)

    ctx = SkillContext(state=state, primitives=FakePrimitives(), sam3_client=FailingSam3())
    obs = RGBDFrameRef(episode="ep2", step=0, camera="agentview", resolution="high")
    expected_xy = np.median(world[obj, :2], axis=0)
    refreshed = _refresh_body(
        ctx,
        obs,
        64,
        prev_xyz=np.array([expected_xy[0] - 0.03, expected_xy[1], 0.92]),
        predicted_xyz=np.array([expected_xy[0], expected_xy[1], 0.92]),
        fallback_point=[32, 32],
        body_desc="plate",
        init_area=int(obj.sum()),
        init_table_z=0.90,
        init_rim_z=0.93,
    )
    assert refreshed is not None
    _, body = refreshed
    assert np.linalg.norm(body["body_xyz"][:2] - expected_xy) < 0.015


def test_build_tabletop_som_grid_and_regions():
    h, w = 256, 256
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    rgb_orig = rgb.copy()
    rows, cols = np.mgrid[:h, :w]
    world = np.stack((cols * 0.003 - 0.35, rows * 0.003 - 0.35, np.full((h, w), 0.43)), axis=-1).astype(np.float32)

    obj1 = (rows >= 50) & (rows <= 90) & (cols >= 60) & (cols <= 100)
    obj2 = (rows >= 140) & (rows <= 190) & (cols >= 150) & (cols <= 200)
    world[obj1, 2] = 0.50
    world[obj2, 2] = 0.55

    annotated, meta = build_tabletop_som(rgb, world, eef_pos=[0.0, 0.0, 0.70])
    assert np.array_equal(rgb, rgb_orig)
    assert annotated.shape == rgb.shape
    assert not np.array_equal(annotated, rgb)
    assert meta["table_z"] == pytest.approx(0.43, abs=0.01)
    assert len(meta["regions"]) == 2
    assert [r["id"] for r in meta["regions"]] == [1, 2]
    for r in meta["regions"]:
        pr, pc = r["point"]
        assert 0 <= pr < h and 0 <= pc < w
        assert world[pr, pc, 2] >= 0.49


def test_transfer_local_flat_support_fallback_on_open_tabletop(tmp_path):
    state = EnvState(tmp_path)
    h, w = 128, 128
    rows, cols = np.mgrid[:h, :w]
    world = np.stack(
        (cols * 0.005 - 0.30, rows * 0.005 - 0.30, np.full((h, w), 0.425)),
        axis=-1,
    ).astype(np.float32)

    with state.record_step(
        state={"robot0_eef_pos": [0.0, 0.0, 0.68], "object_names": ["chocolate_pudding_1", "plate_1"]},
        extras={"episode_id": "ep3"},
    ):
        state.save("agentview_world_high.npz", world, step=0)

    captured = []

    class FakePrimitives:
        def segment(self, *, measure=None, point=None, prompt=None, **kwargs):
            if measure == "adaptive_grasp":
                return ToolResult(
                    data={
                        "measurement": {
                            "xyz": [-0.10, -0.05, 0.455],
                            "center_xy": [-0.10, -0.05],
                            "support_z": 0.425,
                            "span_xy_m": [0.05, 0.05],
                        }
                    }
                )
            return ToolResult(
                data={
                    "error": None,
                    "measurement": {
                        "error": "Expected a visible rim or support with measurable width"
                    },
                }
            )

        def pick_place(self, **kwargs):
            captured.append(kwargs)
            return ToolResult(
                data={"phase": "release", "terminated": True, "truncated": False}
            )

    skill = TransferSkill(
        state=state,
        primitives=FakePrimitives(),
        sam3_client=object(),
        grounder=None,
        check_cancelled=lambda: None,
    )
    obs = RGBDFrameRef(episode="ep3", step=0, camera="agentview", resolution="high")
    # Click open tabletop pixel (80, 90) -> world_xy = (90*0.005 - 0.30, 80*0.005 - 0.30) = (0.15, 0.10)
    res = skill._transfer_from_pixels(
        obs, [50, 40], "tabletop to the right of the plate", None, "on", [80, 90]
    )
    assert not res.is_error
    assert len(captured) == 1
    place_xyz = captured[0]["place_xyz"]
    assert place_xyz[0] == pytest.approx(0.15, abs=0.005)
    assert place_xyz[1] == pytest.approx(0.10, abs=0.005)
    # 0.425 + (0.455 - 0.425) + 0.012 = 0.467
    assert place_xyz[2] == pytest.approx(0.467, abs=0.005)


def test_transfer_local_flat_support_rejects_steep_wall(tmp_path):
    state = EnvState(tmp_path)
    h, w = 128, 128
    rows, cols = np.mgrid[:h, :w]
    z = np.where(cols >= 90, 0.70, 0.425)
    world = np.stack((cols * 0.005 - 0.30, rows * 0.005 - 0.30, z), axis=-1).astype(
        np.float32
    )

    with state.record_step(
        state={"robot0_eef_pos": [0.0, 0.0, 0.68], "object_names": ["chocolate_pudding_1"]},
        extras={"episode_id": "ep4"},
    ):
        state.save("agentview_world_high.npz", world, step=0)

    class FakePrimitives:
        def segment(self, *, measure=None, **kwargs):
            if measure == "adaptive_grasp":
                return ToolResult(
                    data={
                        "measurement": {
                            "xyz": [-0.10, -0.05, 0.455],
                            "center_xy": [-0.10, -0.05],
                            "support_z": 0.425,
                            "span_xy_m": [0.05, 0.05],
                        }
                    }
                )
            return ToolResult(
                data={
                    "error": None,
                    "measurement": {
                        "error": "Expected a visible rim or support with measurable width"
                    },
                }
            )

    skill = TransferSkill(
        state=state,
        primitives=FakePrimitives(),
        sam3_client=object(),
        grounder=None,
        check_cancelled=lambda: None,
    )
    obs = RGBDFrameRef(episode="ep4", step=0, camera="agentview", resolution="high")
    err_res = skill._transfer_from_pixels(
        obs, [50, 40], "wall edge", None, "on", [80, 90]
    )
    assert "support_surface measurement unavailable" in err_res.data["error"]
