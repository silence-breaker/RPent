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

"""LIBERO skill factories and their session dependencies."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rpent.install.manifest import load_component

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from robots.libero.tools import LiberoPrimitives
    from rpent.session import EnvState
    from rpent.tools import Tool


@dataclass(frozen=True)
class SkillContext:
    """Dependencies of a skill bound to one LIBERO session."""

    state: EnvState
    primitives: LiberoPrimitives
    sam3_client: Sam3Client | None
    grounder: VisualGrounder | None
    check_cancelled: Callable[[], None]


@dataclass(frozen=True)
class SkillBinding:
    """Registered tool and its summary for the initial observation."""

    tool: Tool
    summary: str


SkillFactory = Callable[[SkillContext], SkillBinding | None]


def configured_skill_factories(
    extra: Mapping[str, SkillFactory] | None = None,
) -> tuple[SkillFactory, ...]:
    """Resolve the manifest's skill IDs against built-in and caller-supplied factories."""
    from robots.libero.skills.hinged_door.tools import bind_hinged_door
    from robots.libero.skills.linear_pull.tools import bind_close_panel, bind_pull
    from robots.libero.skills.push.tools import bind_push
    from robots.libero.skills.transfer.tools import bind_transfer
    from robots.libero.skills.turn_knob.tools import bind_turn_knob

    factories = {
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
