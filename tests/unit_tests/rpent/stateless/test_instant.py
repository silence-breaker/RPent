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

"""Unit tests for Tier-0 instant command grammar and 15s repeat window."""

from __future__ import annotations

import pytest

from rpent.stateless import LastInstantMotion, parse_instant, plan_instant

_TOOLS = {
    "stop": (),
    "open_gripper": (),
    "close_gripper": (),
    "move_delta": ("dx", "dy", "dz"),
}


@pytest.mark.parametrize(
    ("utterance", "kind", "code"),
    [
        ("Robot, stop immediately!", "stop", "robo.stop()"),
        ("please open the gripper", "open_gripper", "robo.open_gripper()"),
        ("close gripper", "close_gripper", "robo.close_gripper()"),
        ("move left 3cm", "move_delta", "robo.move_delta(dx=0.0, dy=0.03, dz=0.0)"),
        ("shift right 20mm", "move_delta", "robo.move_delta(dx=0.0, dy=-0.02, dz=0.0)"),
        ("lift up 4cm", "move_delta", "robo.move_delta(dx=0.0, dy=0.0, dz=0.04)"),
        ("lower a little", "move_delta", "robo.move_delta(dx=0.0, dy=0.0, dz=-0.025)"),
    ],
)
def test_instant_parse_and_plan_matrix(utterance: str, kind: str, code: str):
    intent = parse_instant(utterance)
    assert intent is not None and intent.kind == kind
    plan = plan_instant(intent, _TOOLS)
    assert plan is not None and plan.code == code


def test_instant_repeat_15s_boundary_alt_signatures_and_rejections():
    last = LastInstantMotion(10.0, "move_delta", (0.0, 0.04, 0.0))
    rep_ok = parse_instant("again", last_motion=last, now=25.0)
    assert rep_ok is not None and rep_ok.delta_xyz == (0.0, 0.04, 0.0)
    rep_half = parse_instant("a little more", last_motion=last, now=20.0)
    assert rep_half is not None and rep_half.delta_xyz == (0.0, 0.02, 0.0)
    assert parse_instant("again", last_motion=last, now=25.001) is None

    alt = {"set_gripper": ("open",), "move_ee_delta": ("delta",)}
    p_o = plan_instant(parse_instant("open gripper"), alt)  # type: ignore[arg-type]
    p_u = plan_instant(parse_instant("move up 2cm"), alt)  # type: ignore[arg-type]
    assert p_o and p_o.code == "robo.set_gripper(open=True)"
    assert p_u and p_u.code == "robo.move_ee_delta(delta=[0.0, 0.0, 0.02])"
    assert plan_instant(parse_instant("stop"), alt) is None  # type: ignore[arg-type]

    p_d = plan_instant(parse_instant("move left 3cm"), {"move_delta": ("dxyz",)})  # type: ignore[arg-type]
    assert p_d and p_d.code == "robo.move_delta(dxyz=[0.0, 0.03, 0.0])"

    assert parse_instant("move left 2m") is None
    assert parse_instant("pick up the red block and stack it on the blue one") is None
    assert parse_instant("   ") is None
