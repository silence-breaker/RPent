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

"""Unit tests for lossless in-band ObserverInterrupt, control_epoch, and data tools."""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink as _Sink
from rpent.session import EnvState, ObservationRing, SessionClock
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module
from rpent.utils.serialization import NDARRAY_WIRE_KEY, encode_ndarray_wire

_PNG = b"\x89PNG\r\n\x1a\n"


class _InterruptibleToolkit(Toolkit):
    def __init__(self, out: Path) -> None:
        self.ring, self.clock = ObservationRing(size=4), SessionClock()
        self.entered, self.release = threading.Event(), threading.Event()
        super().__init__(dashboard_events=_Sink(), state=EnvState(out), memory=None)

    @property
    def observation_ring(self) -> ObservationRing:
        return self.ring

    @property
    def session_clock(self) -> SessionClock:
        return self.clock

    def workspace_safety_bounds(self) -> dict[str, Any]:
        return {"min_z_m": 0.02, "max_delta_m": 0.2}

    def solved(self) -> bool | None:
        return None

    def get_env_state(self, command: Any = None, **_: Any) -> ToolResult:
        del command
        return ToolResult(data={"ok": True}, images=[_PNG])

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        return [{"camera": "front"}], [_PNG]

    def cancel_active_and_wait(self) -> None:
        self.release.set()
        super().cancel_active_and_wait()

    def _register_common_tools(self) -> None:
        @tool(readonly=False)
        def block_action() -> ToolResult:
            """Block."""
            self.entered.set()
            self.release.wait(timeout=5.0)
            return ToolResult(data={"unblocked": True})

        @tool(readonly=False)
        def step_action(n: int = 2) -> ToolResult:
            """Emit steps."""
            for i in range(1, n + 1):
                self.notify_act_step({"step": i, "in_contact": True})
            return ToolResult(data={"steps": n})

        @tool(readonly=True)
        def observe() -> ToolResult:
            """Observe."""
            return ToolResult(data={"obs": 1}, images=[_PNG])

        @tool(readonly=True)
        def data_state() -> ToolResult:
            """State."""
            return ToolResult(data={"pose": [0.1, 0.2, 0.3]})

        @tool(readonly=True)
        def data_read(kind: str = "valid") -> ToolResult:
            """Read ndarray."""
            if kind == "bad_dtype":
                sp = {"dtype": "object", "shape": [1], "b64": ""}
                return ToolResult(data={NDARRAY_WIRE_KEY: sp})
            if kind == "bad_len":
                b64 = base64.b64encode(b"x").decode()
                return ToolResult(
                    data={
                        NDARRAY_WIRE_KEY: {"dtype": "float32", "shape": [4], "b64": b64}
                    }
                )
            arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            return ToolResult(data=encode_ndarray_wire(arr))

        for fn in (block_action, step_action, observe, data_state, data_read):
            self.add_tool(fn)


def test_lossless_observer_interrupt_escapes_except_and_preserves_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _InterruptibleToolkit(tmp_path / "env")
    pol = CodePolicyTools(
        robot, output_dir=tmp_path / "out", timeout_s=10.0, exclude_tools=("observe",)
    )
    try:
        assert pol.control_epoch == 0 and pol.solved() is None
        assert pol.observation_ring is robot.ring and pol.session_clock is robot.clock
        assert pol.workspace_safety_bounds() == {"min_z_m": 0.02, "max_delta_m": 0.2}
        assert pol.interrupt_cell_for_replan("idle") is False

        def _trigger() -> None:
            assert robot.entered.wait(5.0)
            assert pol.interrupt_cell_for_replan("wrong", cell=999) is False
            assert pol.interrupt_cell_for_replan("wrong", epoch=999) is False
            assert pol.interrupt_cell_for_replan("slip", cell=1, epoch=1) is True

        th = threading.Thread(target=_trigger, daemon=True)
        th.start()
        code = (
            "x = 42\ncaught = False\ntry:\n    robo.block_action()\n"
            "except Exception:\n    caught = True\n    x = -1\n"
        )
        d1 = pol.execute_tool("python", {"code": code}).data
        th.join(timeout=5.0)
        assert d1["interrupted"] is True and d1["observer_interrupted"] is True
        assert d1["namespace_reset"] is False and d1["reason"] == "slip"
        assert d1["control_epoch"] == 2 and pol.control_epoch == 2

        d2 = pol.execute_tool("python", {"code": "print(f'{x},{caught}')\n"}).data
        assert d2["stdout"].strip() == "42,False" and d2["namespace_reset"] is False
        assert d2["control_epoch"] > d1["control_epoch"] and pol.namespace_epoch == 0
    finally:
        pol.close()


def test_cpu_wedged_interrupt_escalates_to_hard_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _InterruptibleToolkit(tmp_path / "env_cpu")
    pol = CodePolicyTools(robot, output_dir=tmp_path / "out_cpu", timeout_s=10.0)
    try:
        pol.execute_tool("python", {"code": "y = 7\n"})

        def _trigger() -> None:
            time.sleep(0.15)
            pol.interrupt_cell_for_replan("cpu wedged", grace_timeout_s=0.15)

        th = threading.Thread(target=_trigger, daemon=True)
        th.start()
        d = pol.execute_tool("python", {"code": "while True:\n    pass\n"}).data
        th.join(timeout=5.0)
        assert d["interrupted"] is True and d["namespace_reset"] is True
        assert pol.namespace_epoch >= 1
        after = pol.execute_tool("python", {"code": "print('y' in globals())\n"})
        assert after.data["stdout"].strip() == "False"
    finally:
        pol.close()


def test_data_tools_hooks_host_tool_and_ndarray_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _InterruptibleToolkit(tmp_path / "env_data")
    pol = CodePolicyTools(
        robot, output_dir=tmp_path / "od", timeout_s=10.0, exclude_tools=("observe",)
    )
    events: list[str] = []
    try:
        assert "observe" not in {t.name for t in pol.robot_tools()}
        assert pol.has_underlying_tool("observe") is True
        assert {t.name for t in pol.data_tools()} == {"data_state", "data_read"}
        obs = pol.execute_host_tool("observe", {})
        assert obs.data["obs"] == 1 and len(obs.images) == 1
        assert "unknown tool" in pol.execute_host_tool("nope", {}).data["error"]

        pol.set_act_step_hooks(
            on_act_started=lambda ctx, _: events.append(f"start:{ctx['tool']}"),
            on_act_step=lambda ctx, p: events.append(f"step:{p['step']}"),
            on_act_finished=lambda ctx: events.append(f"end:{ctx['tool']}"),
        )
        pol.set_act_completed_hook(lambda _, gi: events.append(f"done:{len(gi()[1])}"))

        code = (
            "st = data.state()\narr = data.read(kind='valid')\nrobo.step_action(n=2)\n"
            "print(st['pose'][0], arr.shape, float(arr.sum()))\n"
        )
        res = pol.execute_tool("python", {"code": code})
        assert res.data["stdout"].strip() == "0.1 (2, 2) 10.0"
        assert events == [
            "start:step_action",
            "step:1",
            "step:2",
            "end:step_action",
            "done:1",
        ]

        raw = (tmp_path / "od/code_policy/calls.jsonl").read_text().splitlines()
        calls = [json.loads(ln) for ln in raw]
        spec = next(c for c in calls if c["tool"] == "data_read")["result"][
            NDARRAY_WIRE_KEY
        ]
        assert "b64" not in spec and spec["b64_len"] > 0

        for kind in ("bad_dtype", "bad_len"):
            d = pol.execute_tool("python", {"code": f"data.read(kind={kind!r})\n"}).data
            assert d["exception"] is not None
    finally:
        pol.close()
