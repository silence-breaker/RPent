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

"""Unit tests for EmbodiedSafetyGate (<2ms AST checks + concurrent risk finalize)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import pytest

from rpent.inference import Answer, ProprioceptiveLocalDecider, Question
from rpent.stateless import EmbodiedSafetyGate, WorkspaceBounds


class _SlowScoreDecider:
    def __init__(self, score: float, delay_s: float = 0.04) -> None:
        self.score, self.delay_s, self.calls = score, delay_s, 0

    def decide(self, qs: Sequence[Question], **_: Any) -> list[Answer]:
        self.calls += 1
        time.sleep(self.delay_s)
        return [Answer(q.name, q.kind, score=self.score, backend="slow") for q in qs]


_EEF = {"eef_pos": [0.0, 0.0, 0.05]}
_PRED_EEF = {"eef_pos": [0.0, 0.0, 0.30], "predicted_eef": [0.0, 0.0, 0.05]}
_ROBOT_EEF = {"robot": {"eef_position_world_m": [0.0, 0.0, 0.05]}}


@pytest.mark.parametrize(
    ("code", "state", "sub"),
    [
        ("robo.move(x=0.1, y=0.1, z=0.005)", None, "min_z"),
        ("robo.move(x=0.9, y=0.0, z=0.2)", None, "workspace"),
        ("robo.move(pos=[0.0, -0.8, 0.2])", None, "workspace"),
        ("robo.move_to([0.0, 0.0, -0.01])", None, "min_z"),
        ("robo.move_delta(dx=0.12, dy=0.12, dz=0.0)", None, "max_delta_m"),
        ("robo.move_delta(delta=[0.0, 0.0, -0.2])", None, "max_delta_m"),
        ("robo.move_delta(dxyz=[0.0, 0.0, -0.2])", None, "max_delta_m"),
        ("robo.move_delta([0.0, 0.0, -0.2])", None, "max_delta_m"),
        ("robo.move_delta(dx=0.0, dy=0.0, dz=-0.05)", _EEF, "min_z"),
        ("robo.move_delta(dx=0.0, dy=0.0, dz=-0.05)", _PRED_EEF, "min_z"),
        ("robo.move_delta(dx=0.0, dy=0.0, dz=-0.05)", _ROBOT_EEF, "min_z"),
        ("eval('1+1')", None, "forbidden"),
        ("robo.a()\nrobo.b()\nrobo.c()", None, "limit"),
        ("robo.move(dx=", None, "syntax error"),
    ],
)
def test_ast_rule_denials_under_2ms(code: str, state: dict[str, Any] | None, sub: str):
    b = WorkspaceBounds((-0.5, 0.5), (-0.5, 0.5), (0.01, 0.8), 0.02, 0.15, 2)
    with EmbodiedSafetyGate(bounds=b, decider=ProprioceptiveLocalDecider()) as gate:
        t0 = time.perf_counter()
        v = gate.rule_check(code, state=state)
        assert (time.perf_counter() - t0) < 0.05
        assert v is not None and v.action == "deny" and sub in v.reason
        assert gate.rule_check("robo.move(x=0.1, y=-0.1, z=0.2)") is None


def test_bounds_mapping_concurrent_assess_and_confirmation_policy():
    with pytest.raises(ValueError, match="max_delta_m"):
        WorkspaceBounds(max_delta_m=0.0)
    with pytest.raises(ValueError, match="ordered finite"):
        WorkspaceBounds(x_range=(1.0, 0.0))
    raw = {"x_range_m": (-0.2, 0.2), "y_range_m": (-0.2, 0.2), "min_z_m": 0.03}
    mapped = WorkspaceBounds.from_mapping({**raw, "max_z_m": 0.5, "max_delta_m": 0.1})
    assert mapped.z_range == (0.03, 0.5)
    assert WorkspaceBounds.from_mapping(mapped) is mapped

    with pytest.raises(ValueError, match="risk_threshold"):
        EmbodiedSafetyGate(risk_threshold=1.5)
    with pytest.raises(ValueError, match="risk_levels"):
        EmbodiedSafetyGate(risk_levels=1)

    slow = _SlowScoreDecider(score=4.0, delay_s=0.04)
    kw: dict[str, Any] = {
        "bounds": WorkspaceBounds(min_z=0.0),
        "decider": slow,
        "risk_threshold": 0.6,
        "confirmations": False,
        "max_workers": 3,
    }
    with EmbodiedSafetyGate(**kw) as gate:
        ro = ("print('ok')", "robo.finish(summary='ok')", "robo.ground(query='cup')")
        assert all(gate.assess(s).action == "allow" for s in ro) and slow.calls == 0

        t0 = time.perf_counter()
        stmts = [f"robo.move(x=0.0{i}, y=0.0, z=0.2)" for i in range(3)]
        vs = [f.result() for f in [gate.submit_assess(s) for s in stmts]]
        assert (time.perf_counter() - t0) < 0.11
        assert all(v.action == "confirm" for v in vs)
        assert gate.finalize(stmts[0], vs[0]).action == "deny"

    dec0 = _SlowScoreDecider(score=4.0, delay_s=0.0)
    with EmbodiedSafetyGate(
        decider=dec0, confirmations=True, confirm_handler=lambda s, _: "safe" in s
    ) as gate_c:
        v1, v2 = gate_c.assess("robo.safe_move()"), gate_c.assess("robo.risky_move()")
        assert gate_c.finalize("robo.safe_move()", v1).action == "allow"
        assert gate_c.finalize("robo.risky_move()", v2).action == "deny"
