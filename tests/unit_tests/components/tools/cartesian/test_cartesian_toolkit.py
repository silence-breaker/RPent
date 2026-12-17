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

"""Unit tests for ``components.tools.cartesian`` multi-sim and real-robot drivers."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

from components.tools.cartesian.runtime import (
    connect_grounder,
    evaluate_stop_eligibility,
    inference_config_from_args,
    move_delta_guidance,
)
from components.tools.cartesian.state_format import (
    NDARRAY_WIRE_KEY,
    STATE_SCHEMA,
    StepArtifactRefs,
    backproject_pixel_to_world,
    cancelled_result,
    decode_ndarray_wire,
    encode_ndarray_wire,
    format_non_motion_receipt,
    format_terminal_record,
    ground_on_step,
    is_unit_quaternion,
)
from components.tools.cartesian.toolkit import CartesianRobotToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.inference import GrounderClient, InferenceConfig
from rpent.session import StepRecord
from rpent.tools.toolkit import ToolCancelled
from rpent.utils import logging as logging_module


def _start_rpc(
    *, role: str = "grounder", caps: list[str] | None = None
) -> tuple[ThreadingHTTPServer, str]:
    cap_list = ["ground"] if caps is None else caps

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def _send(self, p: dict[str, Any]) -> None:
            raw = json.dumps(p).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._send({"ok": True})

        def do_POST(self) -> None:
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
            )
            if body.get("method") == "grounder.describe":
                res: dict[str, Any] = {"role": role, "capabilities": cap_list}
            else:
                res = {
                    "found": True,
                    "point_xy": [2.0, 1.0],
                    "confidence": 0.9,
                    "extra": {"image_size": [4, 4]},
                }
            self._send({"ok": True, "result": res})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_lazy_imports_wire_backproject_and_receipts() -> None:
    cmd = (
        "import sys, components.tools.cartesian as p, "
        "components.tools.cartesian.runtime as rt, "
        "components.tools.cartesian.state_format as sf; "
        "assert not {'PIL', 'scipy'} & set(sys.modules); "
        "assert p.CartesianRobotToolkit is not None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", cmd], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr

    pkg_cmd = (
        "import sys, components.tools.cartesian as p; "
        "assert not {'PIL', 'numpy', 'scipy'} & set(sys.modules); "
        "assert p.STATE_SCHEMA == 'rpent.cartesian.current_state.v1'"
    )
    proc_lazy = subprocess.run(
        [sys.executable, "-c", pkg_cmd], check=False, capture_output=True, text=True
    )
    assert proc_lazy.returncode == 0, proc_lazy.stderr

    import components.tools.cartesian as pkg

    with pytest.raises(AttributeError):
        _ = pkg.missing_attr  # noqa: B018

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    wire = encode_ndarray_wire(arr)
    assert NDARRAY_WIRE_KEY in wire
    assert np.array_equal(decode_ndarray_wire(wire), arr)
    assert is_unit_quaternion([0, 0, 0, 1])
    assert not is_unit_quaternion([0, 0, 0, 2])
    assert "data.read()" in move_delta_guidance("agentview")

    depth = np.full((4, 4), 2.0, dtype=np.float32)
    depth[0, 0] = 0.0
    intr = np.array([[2.0, 0.0, 1.5], [0.0, 2.0, 1.5], [0.0, 0.0, 1.0]], dtype=float)
    xyz, err = backproject_pixel_to_world(depth, intr, np.eye(4, dtype=float), 1, 1)
    assert err is None
    assert xyz == pytest.approx([0.0, 0.0, 2.0], abs=1e-5)
    assert (
        backproject_pixel_to_world(depth, intr, np.eye(4), 9, 0)[1]
        == "pixel outside source image"
    )
    assert "valid measured depth" in (
        backproject_pixel_to_world(depth, intr, np.eye(4), 0, 0)[1] or ""
    )

    term = format_terminal_record(
        stop_reason="finish_requested", status="success", summary="done"
    )
    rec_res = format_non_motion_receipt(
        "argument_error", "bad", "obs-1", {"observation_id": "obs-1"}, terminal=term
    )
    assert rec_res.data["result"]["status"] == "argument_error"
    assert rec_res.data["_finish"] is True
    assert (
        cancelled_result(RuntimeError("stop"), state_certain=False).execution_uncertain
        is True
    )


def test_step_artifact_refs_and_ground_on_step() -> None:
    refs = StepArtifactRefs(max_bytes=1024)
    rgb = np.zeros((4, 4, 3), np.uint8)
    depth = np.full((4, 4), 1.5, np.float32)
    intr = np.array([[2.0, 0.0, 1.5], [0.0, 2.0, 1.5], [0.0, 0.0, 1.0]], dtype=float)
    cam = {
        "rgb": rgb,
        "depth": depth,
        "intrinsics": intr,
        "world_from_camera": np.eye(4),
    }
    refs.put_step(1, {"agentview": cam})
    rec = StepRecord(step_idx=1, state={"episode_id": "ep1", "observation_id": "obs1"})
    rows = refs.refs_for_step(
        rec, ("agentview",), extra_items=[("target", "target", "rgb", None, rgb)]
    )
    assert any(r["observation_id"] == "target" for r in rows)
    assert decode_ndarray_wire(refs.read_wire(rows[0])).shape == (4, 4, 3)
    with pytest.raises(ValueError, match="unknown or expired"):
        refs.read_wire("missing")
    with pytest.raises(RuntimeError, match="retention limit"):
        refs.check_capacity(2048)

    srv, url = _start_rpc()
    try:
        cl = GrounderClient(url)
        ok = ground_on_step(
            rec,
            refs,
            camera="agentview",
            cameras=("agentview",),
            molmo_client=cl,
            query="mug",
            is_still_current=lambda: True,
        )
        assert (
            ok["found"] is True
            and ok["pixel_xy"] == [2, 1]
            and len(ok["world_xyz"]) == 3
        )
        stale = ground_on_step(
            rec,
            refs,
            camera="agentview",
            cameras=("agentview",),
            molmo_client=cl,
            query="mug",
            is_still_current=lambda: False,
        )
        assert "changed" in stale["error"]
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize(
    ("role", "caps", "match"),
    [
        ("grounder", ["ground"], None),
        ("planner", ["ground"], "reported role"),
        ("grounder", ["verify"], "capabilities"),
    ],
)
def test_runtime_connect_grounder_and_stop_eligibility(
    tmp_path: Path, role: str, caps: list[str], match: str | None
) -> None:
    srv, url = _start_rpc(role=role, caps=caps)
    try:
        if match is None:
            connect_grounder(NullDashboardEventSink(), GrounderClient(url))
        else:
            with pytest.raises(RuntimeError, match=match):
                connect_grounder(NullDashboardEventSink(), GrounderClient(url))
    finally:
        srv.shutdown()
        srv.server_close()

    cfg = InferenceConfig(ruainfer_url="http://127.0.0.1:9999")
    assert inference_config_from_args(SimpleNamespace(inference_config=cfg)) is cfg

    ctx = RunFinalizationContext(
        robot_name="cartesian",
        task_desc={},
        output_dir=tmp_path,
        environment_success=None,
        environment_metrics={},
        elapsed_s=1.0,
        planner="stateless",
        model="m",
        reasoning_effort="low",
        max_turns=1,
        planner_timeout_s=10,
        stats={},
        agent_error=None,
        finish_result=None,
        stop_info={"reason": "early_done", "category": "unknown"},
        stop_reason="early_done",
    )
    assert evaluate_stop_eligibility(ctx)[:2] == (True, "early_done")


class _SimDriverToolkit(CartesianRobotToolkit):
    def __init__(self, out_dir: Path) -> None:
        self.cams = ("agentview", "wrist_cam")
        self.eef = [0.2, 0.0, 0.3]
        self.quat = [0.0, 0.0, 0.0, 1.0]
        self.jnt = [0.0] * 7
        self.gripper = "open"
        self.step_count = 0
        self.slices: list[int] = []
        self.fail_status = False
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            cameras=self.cams,
            default_ground_camera="agentview",
            observer_camera="agentview",
            task_instruction="Pick and place.",
            pointing_mode="molmo",
            molmo_client=SimpleNamespace(
                ground_surface=lambda img, q: SimpleNamespace(
                    found=True, point_xy=(2, 1), image_size=(8, 8)
                )
            ),
            supports_gripper=True,
            model_image_size=8,
            state_output_dir=out_dir,
            micro_slice_steps=4,
            capture_initial=False,
        )
        self._initialize_session()

    def _capture_driver_step(self, command: Mapping[str, Any]) -> dict[str, Any]:
        del command
        rgb = np.full((8, 8, 3), 120, np.uint8)
        dep = np.full((8, 8), 0.5, np.float32)
        intr = np.array([[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]], float)
        wfc = np.eye(4, dtype=float)
        arrays = {
            c: {"rgb": rgb, "depth": dep, "intrinsics": intr, "world_from_camera": wfc}
            for c in self.cams
        }
        return {
            "state": {
                "episode_id": "ep-sim",
                "observation_id": f"sim:{self.step_count}",
                "robot": {
                    "eef_position_world_m": list(self.eef),
                    "eef_quaternion_xyzw": list(self.quat),
                    "joint_positions_rad": list(self.jnt),
                    "gripper_state": self.gripper,
                    "control_steps": self.step_count,
                },
                "native_sizes": dict.fromkeys(self.cams, [8, 8]),
            },
            "raw_rgbs": dict.fromkeys(self.cams, rgb),
            "arrays": arrays,
        }

    def _submit_trajectory_slice(
        self,
        *,
        primitive: str,
        slice_rows: np.ndarray,
        slice_index: int,
        slice_count: int,
        slice_cameras: Sequence[str],
        is_last: bool,
    ) -> Mapping[str, Any]:
        del primitive, slice_index, slice_count, is_last
        self.slices.append(len(slice_rows))
        self.step_count += len(slice_rows)
        self.eef = [float(v) for v in slice_rows[-1, :3]]
        wxyz = slice_rows[-1, 3:]
        self.quat = [float(wxyz[i]) for i in (1, 2, 3, 0)]
        rgb = np.full((8, 8, 3), 150, np.uint8)
        return {
            "executed_rows": len(slice_rows),
            "control_steps_chunk": len(slice_rows),
            "stopped": None,
            "last_rgbs": dict.fromkeys(slice_cameras, rgb),
            "eef_position_world_m": list(self.eef),
            "eef_quaternion_xyzw": list(self.quat),
            "joint_positions_rad": list(self.jnt),
        }

    def _execute_gripper_command(
        self, action: Literal["open", "close"] | float
    ) -> dict[str, Any]:
        self.gripper = str(action)
        return {"status": "completed", "execution": {"ok": True, "gripper": action}}

    def _query_task_status(self) -> dict[str, Any]:
        if self.fail_status:
            raise OSError("sim transport lost")
        return {"episode_done": False}


def test_multi_simulator_cartesian_driver_with_gripper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    tk = _SimDriverToolkit(tmp_path / "sim")
    tools = {t.name for t in tk.list_tools()}
    assert {"move_pose", "move_delta", "actuate_gripper", "ground", "finish"} <= tools

    r_move = tk.execute_tool("move_delta", {"dxyz": [0.02, 0.0, 0.0], "max_steps": 10})
    st_move = tk.get_env_state(
        command={"action": "move_delta"}, result=r_move.data, elapsed_s=0.01
    )
    assert st_move.data["result"]["status"] == "completed"
    assert tk.slices == [4, 6]

    r_grip = tk.execute_tool("actuate_gripper", {"action": "close"})
    st_grip = tk.get_env_state(
        command={"action": "actuate_gripper"}, result=r_grip.data, elapsed_s=0.01
    )
    assert st_grip.data["result"]["status"] == "completed"
    assert st_grip.data["state"]["schema"] == STATE_SCHEMA
    assert st_grip.data["state"]["robot"]["gripper_state"] == "close"

    frames = tk.observation_ring.latest(4)
    assert any(m.get("observer_primary") is True for m in frames[-1].image_metas)

    tk.fail_status = True
    r_fail = tk.execute_tool("move_delta", {"dxyz": [0.01, 0.0, 0.0]})
    assert r_fail.data["stop_reason"] == "execution_state_unknown"
    assert tk.is_state_unknown is True
    tk.close()


class _RealRobotContinuousToolkit(_SimDriverToolkit):
    def __init__(self, out_dir: Path) -> None:
        self.continuous_calls = 0
        self.poll_count = 0
        self.pushed_samples = 0
        super().__init__(out_dir)

    def _execute_cartesian_motion(
        self,
        *,
        action: str,
        path: np.ndarray,
        intended_xyz: Sequence[float],
        started: float,
        point: dict[str, Any] | None,
        base_frame: Any,
    ) -> dict[str, Any]:
        self.continuous_calls += 1

        def _sample() -> Mapping[str, Any]:
            self.poll_count += 1
            return {
                "continuous": True,
                "executed_rows": min(len(path), self.poll_count * 5),
                "remaining_rows": max(1, len(path) - self.poll_count * 5),
                "last_rgbs": {
                    "agentview": np.full((8, 8, 3), 180, np.uint8),
                    "wrist_cam": np.full((8, 8, 3), 180, np.uint8),
                },
                "eef_position_world_m": list(self.eef),
                "eef_quaternion_xyzw": list(self.quat),
                "joint_positions_rad": list(self.jnt),
            }

        streamer, cmeta_box, cur_box = self.start_continuous_camera_stream(
            sample_fn=_sample,
            action=action,
            intended_xyz=intended_xyz,
            started=started,
            base_frame=base_frame,
            fps_hz=40.0,
        )
        try:
            with streamer:
                time.sleep(0.12)
                self.raise_if_cancelled()
                self.step_count += len(path)
                self.eef = [float(v) for v in path[-1, :3]]
        except ToolCancelled as exc:
            self.pushed_samples = streamer.samples_pushed
            return {
                "motion_attempted": True,
                "_started": started,
                "status": "interrupted",
                "error": str(exc),
                "_clip_meta": cmeta_box[0],
                "_motion_cursor": cur_box[0],
            }
        self.pushed_samples = streamer.samples_pushed
        return {
            "motion_attempted": True,
            "_started": started,
            "status": "completed",
            "native_tool": action,
            "native_arguments": {"rows": len(path), "continuous": True},
            "execution": {
                "ok": True,
                "executed_rows": len(path),
                "controller": "impedance",
            },
            "_clip_meta": cmeta_box[0],
            "_motion_cursor": cur_box[0],
        }


def test_real_robot_continuous_streamer_and_cancel_recovery(tmp_path: Path) -> None:
    tk = _RealRobotContinuousToolkit(tmp_path / "real")
    r_cont = tk.execute_tool("move_delta", {"dxyz": [0.03, 0.0, 0.0], "max_steps": 40})
    st_cont = tk.get_env_state(
        command={"action": "move_delta"}, result=r_cont.data, elapsed_s=0.12
    )
    assert st_cont.data["result"]["status"] == "completed"
    assert tk.continuous_calls == 1 and tk.slices == []
    assert tk.pushed_samples >= 2
    ring_frames = tk.observation_ring.latest(6)
    assert len(ring_frames) >= 3
    assert any("target_eef" in f.motion_cursor for f in ring_frames)

    def _cancel_mid_motion() -> None:
        time.sleep(0.03)
        tk.cancel_active_and_wait()

    th = threading.Thread(target=_cancel_mid_motion, daemon=True)
    th.start()
    r_can = tk.execute_tool("move_delta", {"dxyz": [0.02, 0.0, 0.0], "max_steps": 40})
    th.join(timeout=2.0)
    assert r_can.data["code"] == "tool_cancelled"
    assert r_can.execution_uncertain is False
    tk.resume_calls()
    tk.close()
