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

"""Tier-0 zero-LLM instant command grammar for reflexes and directional nudges."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

DEFAULT_STEP_M = 0.05
MAX_STEP_M = 0.25
REPEAT_WINDOW_S = 15.0

_WAKE_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi)\s+)?(?:robot|arm|agent)\s*[,:\-]?\s+", re.I
)
_POLITE_RE = re.compile(r"^(?:please|can you|could you|just)\s+", re.I)
_S1 = r"^(?:stop|halt|freeze|abort|cancel|emergency stop|e-?stop)(?:\s+(?:now|please|immediately))?$"
_S2 = r"^(?:open(?:\s+the)?\s+gripper|release(?:\s+it)?|let\s+go)$"
_S3 = r"^(?:close(?:\s+the)?\s+gripper|grasp|grip|pinch)$"
_SIMPLE: tuple[
    tuple[re.Pattern[str], Literal["stop", "open_gripper", "close_gripper"]], ...
] = (
    (re.compile(_S1, re.I), "stop"),
    (re.compile(_S2, re.I), "open_gripper"),
    (re.compile(_S3, re.I), "close_gripper"),
)
_REP = r"^(?P<p>again|one more time|do that again|more|a little more|a bit more|slightly more|keep going)$"
_REPEAT_RE = re.compile(_REP, re.I)
_DIST = r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mm|millimeters?|cm|centimeters?|m|meters?|in|inches?)?"
_MV = (
    r"^(?:(?:move|go|shift|nudge|slide|push|pull|step|lift|raise|lower)\s+)?"
    r"(?:(?:a\s+(?:little|bit)|slightly)\s+)?"
    r"(?P<dir>left|right|up|down|forward|forwards|ahead|back|backward|backwards)"
    rf"(?:\s+(?:by\s+)?{_DIST})?(?:\s+(?:a\s+(?:little|bit)|more|please))?$"
)
_MOVE_RE = re.compile(_MV, re.I)
_LF = rf"^(?P<verb>lift|raise|lower)(?:\s+(?:up|down))?(?:\s+(?:by\s+)?{_DIST})?(?:\s+(?:a\s+(?:little|bit)|slightly|more|please))*$"
_LIFT_RE = re.compile(_LF, re.I)
_LITTLE_RE = re.compile(r"\b(?:a\s+(?:little|bit)|slightly)\b", re.I)

_AX_SPEC = (
    ("forward forwards ahead", (1.0, 0.0, 0.0)),
    ("back backward backwards", (-1.0, 0.0, 0.0)),
    ("left", (0.0, 1.0, 0.0)),
    ("right", (0.0, -1.0, 0.0)),
    ("up", (0.0, 0.0, 1.0)),
    ("down", (0.0, 0.0, -1.0)),
)
_AXES = {k: v for ks, v in _AX_SPEC for k in ks.split()}
_UN_SPEC = (
    ("mm millimeter millimeters", 0.001),
    ("cm centimeter centimeters", 0.01),
    ("m meter meters", 1.0),
    ("in inch inches", 0.0254),
)
_UNITS = {k: v for ks, v in _UN_SPEC for k in ks.split()}


@dataclass(frozen=True)
class LastInstantMotion:
    """Most recent directional motion used to resolve ``again`` / ``a little more``."""

    t: float
    tool_name: str
    delta_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class InstantIntent:
    """Parsed Tier-0 reflex intent."""

    kind: Literal["stop", "open_gripper", "close_gripper", "move_delta"]
    action: str
    delta_xyz: tuple[float, float, float] | None = None
    scale: float = 1.0


@dataclass(frozen=True)
class InstantPlan:
    """Concrete ``robo.*`` call planned from an ``InstantIntent``."""

    intent: InstantIntent
    tool_name: str
    arguments: dict[str, Any]
    code: str
    delta_xyz: tuple[float, float, float] | None = None


def _parse_dist(val: str | None, unit: str | None, little: bool) -> float | None:
    if val is None:
        return DEFAULT_STEP_M * (0.5 if little else 1.0)
    d = float(val) * _UNITS[(unit or "m").lower()]
    return d if math.isfinite(d) and 0 < d <= MAX_STEP_M else None


def parse_instant(
    utterance: str,
    *,
    last_motion: LastInstantMotion | None = None,
    now: float | None = None,
    repeat_window_s: float = REPEAT_WINDOW_S,
) -> InstantIntent | None:
    """Parse an utterance into an ``InstantIntent``, or ``None`` if it needs an LLM."""
    if not utterance or not utterance.strip():
        return None
    s = re.sub(r"[.!?]+$", "", " ".join(utterance.strip().split())).strip()
    s = _POLITE_RE.sub("", _WAKE_RE.sub("", s).strip()).strip()
    if not s:
        return None
    for pat, kind in _SIMPLE:
        if pat.match(s):
            return InstantIntent(kind, kind)
    if (m := _REPEAT_RE.match(s)) is not None:
        if (
            last_motion is None
            or now is None
            or (now - last_motion.t) > repeat_window_s
        ):
            return None
        p = m.group("p").lower()
        sc = 0.5 if any(k in p for k in ("little", "bit", "slightly")) else 1.0
        dx, dy, dz = (round(v * sc, 5) for v in last_motion.delta_xyz)
        if math.sqrt(dx * dx + dy * dy + dz * dz) > MAX_STEP_M:
            return None
        return InstantIntent("move_delta", p, (dx, dy, dz), sc)
    little = bool(_LITTLE_RE.search(s))
    if (m := _MOVE_RE.match(s)) is not None:
        if (d := _parse_dist(m.group("val"), m.group("unit"), little)) is None:
            return None
        dr = m.group("dir").lower()
        ax, ay, az = _AXES[dr]
        return InstantIntent(
            "move_delta", dr, (round(ax * d, 5), round(ay * d, 5), round(az * d, 5))
        )
    if (m := _LIFT_RE.match(s)) is not None:
        if (d := _parse_dist(m.group("val"), m.group("unit"), little)) is None:
            return None
        verb = m.group("verb").lower()
        sign = -1.0 if verb == "lower" else 1.0
        return InstantIntent("move_delta", verb, (0.0, 0.0, round(sign * d, 5)))
    return None


def _pick(avail: Mapping[str, Sequence[str]], cands: Sequence[str]) -> str | None:
    return next((n for n in cands if n in avail), None)


def _fmt(name: str, args: Mapping[str, Any]) -> str:
    return f"robo.{name}(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")"


def plan_instant(
    intent: InstantIntent,
    available_tools: Mapping[str, Sequence[str]],
    *,
    last_motion: LastInstantMotion | None = None,
) -> InstantPlan | None:
    """Bind ``intent`` to an available ``robo.*`` tool, or return ``None`` if unsupported."""
    if intent.kind == "stop":
        name = _pick(available_tools, ("stop", "halt", "stop_motion"))
        return InstantPlan(intent, name, {}, f"robo.{name}()") if name else None
    if intent.kind in ("open_gripper", "close_gripper"):
        is_o = intent.kind == "open_gripper"
        o_c, c_c = (
            ("open_gripper", "release", "open_hand"),
            ("close_gripper", "grasp", "close_hand"),
        )
        if (name := _pick(available_tools, o_c if is_o else c_c)) is not None:
            return InstantPlan(intent, name, {}, f"robo.{name}()")
        if "set_gripper" in available_tools:
            ps = set(available_tools["set_gripper"])
            if "open" in ps:
                args: dict[str, Any] = {"open": is_o}
            elif "width" in ps:
                args = {"width": 0.08 if is_o else 0.0}
            else:
                return None
            return InstantPlan(intent, "set_gripper", args, _fmt("set_gripper", args))
        return None
    if intent.kind == "move_delta" and intent.delta_xyz is not None:
        base = ("move_delta", "move_ee_delta", "translate")
        pref = (last_motion.tool_name, *base) if last_motion else base
        if (name := _pick(available_tools, pref)) is None:
            return None
        ps, (dx, dy, dz) = set(available_tools[name]), intent.delta_xyz
        if {"dx", "dy", "dz"}.issubset(ps):
            args = {"dx": dx, "dy": dy, "dz": dz}
        elif vec_k := next(
            (k for k in ("delta", "delta_xyz", "dxyz") if k in ps), None
        ):
            args = {vec_k: [dx, dy, dz]}
        else:
            return None
        return InstantPlan(intent, name, args, _fmt(name, args), intent.delta_xyz)
    return None
