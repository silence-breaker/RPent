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

"""Compact bounded history projection and feedback rendering for stateless turns."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_STDOUT_CHARS = 1200
MAX_RESULT_CHARS = 1200
DEFAULT_HISTORY_WINDOW = 6
FULL_FEEDBACK_LAYOUT = "compact_v1"
SUPPORTED_FULL_FEEDBACK_LAYOUTS: tuple[str, ...] = (FULL_FEEDBACK_LAYOUT,)


@dataclass(frozen=True)
class HistoryEntry:
    """Compact summary of one executed turn in a stateless code session."""

    turn: int
    statements: tuple[str, ...] = ()
    stdout: str = ""
    error: str | None = None
    interrupted: bool = False
    observer_reason: str | None = None
    safety_denials: tuple[str, ...] = ()
    last_tool_result: dict[str, Any] | None = None
    instant: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def _trunc(text: str, limit: int) -> str:
    s = text.strip()
    return s if len(s) <= limit else s[: limit - 3] + "..."


def project_step_feedback(entry: HistoryEntry) -> dict[str, Any]:
    """Convert one ``HistoryEntry`` into a compact JSON-serializable summary."""
    out: dict[str, Any] = {"turn": entry.turn, "statements": list(entry.statements)}
    if entry.instant:
        out["instant"] = True
    if entry.extra.get("provisional"):
        out["provisional"] = True
    if entry.stdout.strip():
        out["stdout"] = _trunc(entry.stdout, MAX_STDOUT_CHARS)
    if entry.error:
        out["error"] = _trunc(entry.error, MAX_RESULT_CHARS)
    if entry.interrupted:
        out["interrupted"] = True
        if entry.observer_reason:
            out["observer_reason"] = entry.observer_reason
    if entry.safety_denials:
        out["safety_denials"] = list(entry.safety_denials)
    if entry.last_tool_result is not None:
        enc = json.dumps(entry.last_tool_result, ensure_ascii=False, default=str)
        if len(enc) <= MAX_RESULT_CHARS:
            out["last_tool_result"] = entry.last_tool_result
        else:
            out["last_tool_result_preview"] = _trunc(enc, MAX_RESULT_CHARS)
    return out


def project_history(
    entries: Sequence[HistoryEntry], *, window: int = DEFAULT_HISTORY_WINDOW
) -> list[dict[str, Any]]:
    """Project the trailing ``window`` turns into compact history payloads."""
    if window <= 0 or not entries:
        return []
    return [project_step_feedback(e) for e in entries[-window:]]


def render_full_feedback(
    entry: HistoryEntry, *, layout: str = FULL_FEEDBACK_LAYOUT
) -> str:
    """Render one ``HistoryEntry`` in ``compact_v1`` layout."""
    if layout not in SUPPORTED_FULL_FEEDBACK_LAYOUTS:
        raise ValueError(f"unsupported feedback layout {layout!r}")
    proj = project_step_feedback(entry)
    parts = [f"turn={entry.turn}"]
    if entry.instant:
        parts.append("tier=instant")
    parts.append(f"stmts={len(entry.statements)}")
    if entry.interrupted:
        parts.append(f"interrupted=({entry.observer_reason or 'interrupted'})")
    if entry.safety_denials:
        parts.append(f"denied={len(entry.safety_denials)}")
    if entry.error:
        parts.append(f"error={proj['error']}")
    hdr = " ".join(parts)
    return f"{hdr}\nstdout:\n{proj['stdout']}" if proj.get("stdout") else hdr


def project_export_row(entry: HistoryEntry) -> dict[str, Any]:
    """Project one ``HistoryEntry`` into a flat export dictionary for reports."""
    row = project_step_feedback(entry)
    row["layout"] = FULL_FEEDBACK_LAYOUT
    row["rendered"] = render_full_feedback(entry)
    return row


def build_turn_context(
    *,
    task: str,
    turn: int,
    history: Sequence[HistoryEntry] = (),
    observation_state: Mapping[str, Any] | None = None,
    steering_note: str | None = None,
    window: int = DEFAULT_HISTORY_WINDOW,
) -> str:
    """Assemble the stateless user prompt for ``turn`` from task, state, and history."""
    sections = [f"Task:\n{task.strip()}"]
    if steering_note and steering_note.strip():
        sections.append(f"Latest user instruction:\n{steering_note.strip()}")
    if observation_state:
        enc = json.dumps(dict(observation_state), ensure_ascii=False, default=str)
        sections.append(f"Current observation state:\n{enc}")
    if proj := project_history(history, window=window):
        enc = json.dumps(proj, ensure_ascii=False, default=str)
        sections.append(
            f"Recent history (last {len(proj)} turn(s) before turn {turn}):\n{enc}"
        )
    sections.append(
        "Emit concise, executable top-level Python statements using `robo.*` "
        "(and `data.*` if registered). Call `robo.finish(...)` only when done."
    )
    return "\n\n".join(sections)
