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

"""LIBERO skill registry, SKILL.md metadata summaries, and session bindings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from robots.libero.skills.base import (
    SkillBinding,
    SkillContext,
    SkillSpec,
    load_skill_specs,
)
from rpent.install.manifest import load_component

SkillFactory = Callable[[SkillContext], SkillBinding | None]

_SKILL_ROUTING_ORDER = (
    "transfer",
    "linear_pull",
    "hinged_door",
    "turn_knob",
    "push",
)


def skill_selection_summary(skills_root: Path | None = None) -> str:
    """Build concise planner routing bullets directly from each ``SKILL.md``."""
    specs = load_skill_specs(skills_root)
    lines: list[str] = []
    seen: set[str] = set()
    for name in _SKILL_ROUTING_ORDER:
        if spec := specs.get(name):
            seen.add(name)
            lines.append(f"- {spec.when_to_use}")
    for name, spec in sorted(specs.items()):
        if name not in seen:
            lines.append(f"- {spec.when_to_use}")
    return "\n".join(lines)


def configured_skill_factories(
    extra: Mapping[str, SkillFactory] | None = None,
) -> tuple[SkillFactory, ...]:
    """Resolve the manifest's skill IDs against built-in and caller-supplied factories."""
    from robots.libero.skills.hinged_door.skill import bind_hinged_door
    from robots.libero.skills.linear_pull.skill import bind_close_panel, bind_pull
    from robots.libero.skills.push.skill import bind_push
    from robots.libero.skills.transfer.skill import bind_transfer
    from robots.libero.skills.turn_knob.skill import bind_turn_knob

    factories: dict[str, SkillFactory] = {
        "transfer": bind_transfer,
        "pull": bind_pull,
        "close_panel": bind_close_panel,
        "push": bind_push,
        "turn_knob": bind_turn_knob,
        "hinged_door": bind_hinged_door,
    }
    if extra:
        if duplicates := sorted(factories.keys() & extra.keys()):
            raise ValueError(
                f"Built-in skill IDs cannot be replaced: {', '.join(duplicates)}"
            )
        factories.update(extra)
    path = Path(__file__).resolve().parents[1] / "component.toml"
    ids = load_component(path, "robot").runtime.get("skills", [])
    if not isinstance(ids, list) or not all(
        isinstance(item, str) and item for item in ids
    ):
        raise ValueError(f"{path}: runtime.skills must be a list of skill IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: runtime.skills contains duplicate skill IDs")
    if unknown := sorted(set(ids) - factories.keys()):
        raise ValueError(f"{path}: unknown skill IDs: {', '.join(unknown)}")
    return tuple(factories[skill_id] for skill_id in ids)


__all__ = [
    "SkillBinding",
    "SkillContext",
    "SkillFactory",
    "SkillSpec",
    "configured_skill_factories",
    "load_skill_specs",
    "skill_selection_summary",
]
