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

"""Monotonic session clock and Embodied Seven Clocks latency instrumentation."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

_COLS: tuple[tuple[str, str], ...] = (
    ("observation", "obs"),
    ("perception", "perc"),
    ("transport", "net"),
    ("inference", "inf"),
    ("statement", "stmt"),
    ("safety_gate", "gate"),
    ("execution", "exec"),
    ("feedback", "fb"),
    ("total", "total"),
)
CLOCK_NAMES: tuple[str, ...] = tuple(name for name, _ in _COLS)


def _ms(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round((b - a) * 1000.0, 1)


def _first(*vals: float | None) -> float | None:
    return next((v for v in vals if v is not None), None)


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 1)


class SessionClock:
    """Seconds since session start on the monotonic clock."""

    def __init__(self) -> None:
        self.t0_mono: float = time.monotonic()
        self.t0_wall: float = time.time()

    def now(self) -> float:
        """Return elapsed session seconds on the monotonic clock."""
        return time.monotonic() - self.t0_mono

    def from_mono(self, mono: float) -> float:
        """Convert an absolute ``time.monotonic()`` timestamp to session seconds."""
        return mono - self.t0_mono

    def wall(self, t: float) -> float:
        """Convert a session-relative timestamp to wall-clock Unix seconds."""
        return self.t0_wall + t


@dataclass
class ActionTiming:
    """Session-clock marks (seconds) for one emitted action or statement."""

    turn: int
    index: int
    command: str
    frame_t: float | None = None
    perception_start_t: float | None = None
    perception_done_t: float | None = None
    request_t: float | None = None
    headers_t: float | None = None
    statement_start_t: float | None = None
    statement_done_t: float | None = None
    safety_start_t: float | None = None
    safety_done_t: float | None = None
    exec_start_t: float | None = None
    exec_done_t: float | None = None
    feedback_t: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def clocks(self) -> dict[str, float | None]:
        """Compute all Embodied Seven Clocks durations in milliseconds."""
        p0 = _first(self.perception_start_t, self.frame_t)
        i0 = _first(self.headers_t, self.request_t)
        g0 = _first(self.safety_start_t, self.statement_done_t)
        e0 = _first(self.exec_start_t, self.safety_done_t, self.statement_done_t)
        t0 = _first(self.frame_t, self.request_t)
        t1 = _first(self.exec_done_t, self.safety_done_t, self.statement_done_t)
        return {
            "observation": _ms(self.frame_t, self.request_t),
            "perception": _ms(p0, self.perception_done_t),
            "transport": _ms(self.request_t, self.headers_t),
            "inference": _ms(i0, self.statement_start_t),
            "statement": _ms(self.statement_start_t, self.statement_done_t),
            "safety_gate": _ms(g0, self.safety_done_t),
            "execution": _ms(e0, self.exec_done_t),
            "feedback": _ms(self.exec_done_t, self.feedback_t),
            "total": _ms(t0, t1),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record including computed ``clocks_ms``."""
        rec = asdict(self)
        rec["clocks_ms"] = self.clocks()
        return rec


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:6.1f}"


def format_timing_table(timings: Sequence[ActionTiming]) -> str:
    """Format an aligned Embodied Seven Clocks latency table with p50/p95 rows."""
    if not timings:
        return "(no timings recorded)"
    hdr = f"{'turn#idx':<9} {'command':<36} " + " ".join(f"{s:>6}" for _, s in _COLS)
    sep = "-" * len(hdr)
    lines = [hdr, sep]
    by_col: dict[str, list[float]] = {n: [] for n, _ in _COLS}
    for item in timings:
        clk = item.clocks()
        cmd = " ".join(item.command.split())
        cmd = cmd if len(cmd) <= 36 else cmd[:33] + "..."
        vals = " ".join(_fmt(clk[n]) for n, _ in _COLS)
        lines.append(f"{f't{item.turn}#{item.index}':<9} {cmd:<36} {vals}")
        for n, _ in _COLS:
            if (v := clk[n]) is not None:
                by_col[n].append(v)
    lines.append(sep)
    for label, pct in (("median (ms)", 50.0), ("p95 (ms)", 95.0)):
        vals = " ".join(_fmt(_percentile(by_col[n], pct)) for n, _ in _COLS)
        lines.append(f"{label:<46} {vals}")
    return "\n".join(lines)


__all__ = ["CLOCK_NAMES", "ActionTiming", "SessionClock", "format_timing_table"]
