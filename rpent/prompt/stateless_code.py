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

"""Prompt builders and tool API rendering for stateless streaming code policies."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from rpent.prompt.code_policy import code_policy_api_reference
from rpent.tools.base import Tool
from rpent.utils.templates import substitute

STATELESS_RULES = (
    "You control a physical robot by emitting concise, top-level Python statements.\n"
    "Each statement runs immediately in a persistent Python namespace that survives\n"
    "across turns and lossless observer replans. Use `robo.<tool>(**kwargs)` for robot\n"
    "actions and `data.<helper>(...)` for read-only queries when registered. Emit clean\n"
    "top-level statements without prose so execution starts immediately. Never infer\n"
    "task completion from a motion call; call `robo.finish(...)` only when done."
)


def stateless_code_api_reference(
    robot_tools: Iterable[Tool],
    data_tools: Iterable[Tool] = (),
    *,
    data_prefix: str = "data_",
) -> str:
    """Render both ``robo.*`` and optional ``data.*`` tool declarations."""
    sections: list[str] = []
    if robot_ref := code_policy_api_reference(robot_tools):
        sections.append("## Robot Actions (`robo.*`)\n\n" + robot_ref)
    entries = [
        f"### data.{d.name.removeprefix(data_prefix)}(...)\n{d.description}\n"
        + json.dumps(substitute(d.input_schema), ensure_ascii=False)
        for d in data_tools
    ]
    if entries:
        sections.append(
            "## Read-Only Data Helpers (`data.*`)\n\n" + "\n\n".join(entries)
        )
    return "\n\n".join(sections)


def stateless_system_prompt(
    api_reference: str, *, limits: Mapping[str, Any] | None = None
) -> str:
    """Assemble the system prompt for ``StatelessCodeLoop``."""
    parts = [STATELESS_RULES]
    if api_reference.strip():
        parts.append(api_reference.strip())
    if limits:
        enc = json.dumps(dict(limits), ensure_ascii=False, indent=2)
        parts.append(f"## Execution Limits\n{enc}")
    return "\n\n".join(parts)
