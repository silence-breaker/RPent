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

"""Unit tests for ``components.tools.lento`` shared runtime and state-format helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.tools.lento.runtime import (
    connect_grounder,
    evaluate_stop_eligibility,
    inference_config_from_args,
)
from components.tools.lento.state_format import (
    NDARRAY_WIRE_KEY,
    StepArtifactRefs,
    backproject_pixel_to_world,
    cancelled_result,
    decode_ndarray_wire,
    encode_ndarray_wire,
    format_non_motion_receipt,
    format_terminal_record,
    ground_on_step,
    is_unit_quaternion,
    move_delta_guidance,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.inference import GrounderClient, InferenceConfig
from rpent.session import StepRecord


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
        "import sys, components.tools.lento as p, components.tools.lento.state_format as sf; "
        "assert 'PIL' not in sys.modules and 'SemanticMap' not in p.__all__; "
        "assert p.StepArtifactRefs is sf.StepArtifactRefs; "
        "import numpy as np; "
        "assert sf.encode_png_bytes(np.zeros((2, 2, 3), np.uint8))[:4] == bytes([137, 80, 78, 71])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", cmd], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr

    import components.tools.lento as pkg

    with pytest.raises(AttributeError):
        _ = pkg.missing_attr  # noqa: B018

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    wire = encode_ndarray_wire(arr)
    assert NDARRAY_WIRE_KEY in wire
    assert np.array_equal(decode_ndarray_wire(wire), arr)
    assert is_unit_quaternion([0, 0, 0, 1])
    assert not is_unit_quaternion([0, 0, 0, 2])
    assert "data.read()" in move_delta_guidance("canvas_cam")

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
    refs.put_step(1, {"canvas_cam": cam})
    rec = StepRecord(step_idx=1, state={"episode_id": "ep1", "observation_id": "obs1"})
    rows = refs.refs_for_step(
        rec, ("canvas_cam",), extra_items=[("target", "target", "rgb", None, rgb)]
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
            camera="canvas_cam",
            cameras=("canvas_cam",),
            molmo_client=cl,
            query="ink",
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
            camera="canvas_cam",
            cameras=("canvas_cam",),
            molmo_client=cl,
            query="ink",
            is_still_current=lambda: False,
        )
        assert "changed" in stale["error"]
    finally:
        srv.shutdown()
        srv.server_close()

    bad = SimpleNamespace(
        ground_surface=lambda *_: SimpleNamespace(
            found=True, point_xy=[1.0, 1.0], image_size=(9, 9)
        )
    )
    res_bad = ground_on_step(
        rec,
        refs,
        camera="canvas_cam",
        cameras=("canvas_cam",),
        molmo_client=bad,
        query="ink",
        is_still_current=lambda: True,
    )
    assert "dimensions" in res_bad["error"]
    with pytest.raises(ValueError, match="unknown camera"):
        ground_on_step(
            rec,
            refs,
            camera="other",
            cameras=("canvas_cam",),
            molmo_client=bad,
            query="ink",
            is_still_current=lambda: True,
        )
    refs.clear()
    with pytest.raises(KeyError):
        refs.get_array(1, "canvas_cam", "rgb")


@pytest.mark.parametrize(
    ("role", "caps", "match"),
    [
        ("grounder", ["ground"], None),
        ("planner", ["ground"], "reported role"),
        ("grounder", ["verify"], "capabilities"),
    ],
)
def test_runtime_connect_grounder(
    role: str, caps: list[str], match: str | None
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


def test_runtime_inference_config_and_stop_eligibility(tmp_path) -> None:
    cfg = InferenceConfig(ruainfer_url="http://127.0.0.1:9999")
    assert inference_config_from_args(SimpleNamespace(inference_config=cfg)) is cfg

    def _ctx(**over: Any) -> RunFinalizationContext:
        base: dict[str, Any] = {
            "robot_name": "robopaint",
            "task_desc": {},
            "output_dir": tmp_path,
            "environment_success": None,
            "environment_metrics": {},
            "elapsed_s": 1.0,
            "planner": "stateless",
            "model": "m",
            "reasoning_effort": "low",
            "max_turns": 1,
            "planner_timeout_s": 10,
            "stats": {},
            "agent_error": None,
            "finish_result": None,
            "stop_info": {"reason": "early_done", "category": "unknown"},
            "stop_reason": "early_done",
        }
        return RunFinalizationContext(**{**base, **over})

    assert evaluate_stop_eligibility(_ctx())[:2] == (True, "early_done")
    assert evaluate_stop_eligibility(
        _ctx(stop_info={"reason": "budget", "category": "budget"}, stop_reason="budget")
    )[:2] == (True, "budget")
    assert (
        evaluate_stop_eligibility(
            _ctx(
                stop_info={"reason": "finish", "category": "finish"},
                stop_reason="finish",
                environment_metrics={"is_state_unknown": True},
            )
        )[0]
        is False
    )
    assert (
        evaluate_stop_eligibility(
            _ctx(
                stop_info={"reason": "finish", "category": "finish"},
                stop_reason="finish",
                finish_result={"stop_reason": "execution_state_unknown"},
            )
        )[0]
        is False
    )
