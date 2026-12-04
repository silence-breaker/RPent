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

"""Harness conventions for LIBERO skills: SKILL.md loader, binding, and shared runtime checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from components.tools.rgbd.geometry.manipulation import extract_mask_body
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.perception import recorded_rgbd_frame
from rpent.tools import Tool, ToolResult
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from robots.libero.primitives import LiberoPrimitives
    from rpent.session import EnvState, StepRecord


@dataclass(frozen=True)
class SkillContext:
    """Services and state passed when binding a skill into a LIBERO toolkit."""

    state: EnvState
    primitives: LiberoPrimitives
    sam3_client: Sam3Client | None = None
    grounder: VisualGrounder | None = None
    check_cancelled: Callable[[], None] = lambda: None


@dataclass(frozen=True)
class SkillBinding:
    """Registered skill tool and its planner-visible overview summary."""

    tool: Tool
    summary: str


@dataclass(frozen=True)
class SkillSpec:
    """Declarative Harness skill specification parsed from a skill's ``SKILL.md``."""

    name: str
    tools: tuple[str, ...]
    description: str
    when_to_use: str
    pixel_input: str
    semantic_input: str
    body: str
    path: Path
    tool_guides: dict[str, dict[str, str]] = field(default_factory=dict)
    required_services: tuple[str, ...] = ()

    def guide_for(
        self, tool_name: str | None = None, *, semantic: bool = False
    ) -> tuple[str, str, str]:
        """Return ``(summary, input_hint, full_description)`` for one bound tool."""
        if tool_name and tool_name in self.tool_guides:
            entry = self.tool_guides[tool_name]
            summary = entry.get("description", self.description)
            input_hint = (
                entry.get("semantic_input", self.semantic_input)
                if semantic
                else entry.get("pixel_input", self.pixel_input)
            )
            full_desc = (
                entry.get("semantic_body", self.body)
                if semantic
                else entry.get("body", self.body)
            )
            return summary.strip(), input_hint.strip(), full_desc.strip()
        input_hint = self.semantic_input if semantic else self.pixel_input
        return self.description.strip(), input_hint.strip(), self.body.strip()


def parse_skill_markdown(path: Path) -> SkillSpec:
    """Parse YAML frontmatter and body sections from one ``SKILL.md`` file."""
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"{path}: SKILL.md must start with '---' YAML frontmatter")
    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"{path}: unterminated YAML frontmatter")
    meta = yaml.safe_load(parts[1]) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: SKILL.md frontmatter must be a mapping")
    for required_key in ("name", "tools", "description", "when_to_use"):
        if required_key not in meta:
            raise ValueError(f"{path}: SKILL.md missing required key {required_key!r}")
    tools = tuple(str(item) for item in meta["tools"])
    required_services = tuple(str(item) for item in meta.get("required_services", ()))
    tool_guides = {
        str(k): {str(sk): str(sv) for sk, sv in v.items()}
        for k, v in (meta.get("tool_guides") or {}).items()
    }
    return SkillSpec(
        name=str(meta["name"]),
        tools=tools,
        description=str(meta["description"]).strip(),
        when_to_use=str(meta["when_to_use"]).strip(),
        pixel_input=str(meta.get("pixel_input", "")).strip(),
        semantic_input=str(meta.get("semantic_input", "")).strip(),
        body=parts[2].strip(),
        path=path,
        tool_guides=tool_guides,
        required_services=required_services,
    )


def load_skill_specs(skills_root: Path | None = None) -> dict[str, SkillSpec]:
    """Load every ``*/SKILL.md`` under ``skills_root`` keyed by directory name."""
    root = skills_root or Path(__file__).resolve().parent
    specs: dict[str, SkillSpec] = {}
    for md_path in sorted(root.glob("*/SKILL.md")):
        spec = parse_skill_markdown(md_path)
        specs[md_path.parent.name] = spec
    return specs


def bind_skill_tool(
    spec: SkillSpec,
    tool_obj: Tool,
    context: SkillContext,
    *,
    tool_name: str | None = None,
) -> SkillBinding:
    """Attach Harness ``SKILL.md`` description and overview summary to a bound tool."""
    summary, input_hint, body = spec.guide_for(
        tool_name or tool_obj.name, semantic=context.grounder is not None
    )
    overview = f"{summary} {input_hint}".strip()
    description = (
        f"{input_hint}\n{body}"
        if input_hint and body
        else (body or tool_obj.description)
    )
    return SkillBinding(
        replace(tool_obj, description=description.strip()),
        overview,
    )


def error_result(
    phase: str, error: str, *, capture: bool = False, **extra: Any
) -> ToolResult:
    """Construct a structured non-raising skill error payload."""
    return ToolResult(
        data={"phase": phase, "error": error, **extra},
        capture_observation=capture,
    )


def validate_active_frame(
    state: EnvState,
    env: Any,
    observation: RGBDFrameRef,
    *,
    cameras: tuple[str, ...] = ("agentview", "wrist"),
) -> tuple[StepRecord, np.ndarray] | str:
    """Validate an active episode frame reference and return its record and world map."""
    record = state.latest_record()
    if (
        record is None
        or env.terminated
        or env.truncated
        or observation.camera not in cameras
        or observation.resolution not in ("high", "low")
        or recorded_rgbd_frame(
            state, record, observation.camera, observation.resolution
        )
        != observation
    ):
        return "Use a current calibrated frame in an active episode"
    suffix = "_high" if observation.resolution == "high" else ""
    world = state.load(f"{observation.camera}_world{suffix}.npz", step=observation.step)
    return record, world


def resolve_pixel_or_ground(
    context: SkillContext,
    observation: RGBDFrameRef,
    world_shape: tuple[int, int],
    *,
    query: str | None,
    point: list[int] | None,
    role: str,
    image_bytes: bytes | None = None,
) -> list[int] | str:
    """Resolve a target ``[row, col]`` either from explicit pixels or Molmo grounding."""
    if context.grounder is not None and query is not None:
        if image_bytes is None:
            suffix = "_high" if observation.resolution == "high" else ""
            image_bytes = context.state.load_bytes(
                f"{observation.camera}{suffix}.png", step=observation.step
            )
        try:
            grounded = context.grounder.ground(image_bytes, query)
        except (RpcError, TimeoutError) as exc:
            return f"{role} localization failed: {exc}"
        context.check_cancelled()
        h, w = world_shape
        if (
            not grounded.found
            or grounded.point_xy is None
            or grounded.image_size != (w, h)
            or not np.isfinite(grounded.point_xy).all()
        ):
            return f"Confirm {role}_point=[row, col] on this frame and retry"
        col, row = map(round, grounded.point_xy)
        return [row, col]
    if point is not None:
        return [int(point[0]), int(point[1])]
    return (
        f"Provide {role}_point=[row, col]"
        if context.grounder is None
        else f"Provide {role} description or {role}_point=[row, col]"
    )


def segment_body(
    sam3_client: Sam3Client,
    state: EnvState,
    observation: RGBDFrameRef,
    world: np.ndarray,
    *,
    point: list[int] | None = None,
    prompt: str | None = None,
    min_score: float = 0.2,
    image_bytes: bytes | None = None,
    check_cancelled: Callable[[], None] = lambda: None,
) -> dict[str, Any] | str:
    """Segment a target body and extract inset depth samples, center, rim, and table height."""
    if image_bytes is None:
        suffix = "_high" if observation.resolution == "high" else ""
        image_bytes = state.load_bytes(
            f"{observation.camera}{suffix}.png", step=observation.step
        )
    try:
        result = sam3_client.segment(
            image_bytes,
            text_prompt=prompt if point is None else None,
            point=point,
            min_score=min_score,
        )
    except (RpcError, TimeoutError) as exc:
        return f"Body segmentation failed: {exc}"
    check_cancelled()
    mask = result.mask
    if (
        not result.found
        or mask is None
        or mask.shape != world.shape[:2]
        or (point is not None and not mask[tuple(point)])
    ):
        return "Mark a visible interior pixel on the moving body"
    body = extract_mask_body(mask, world)
    if body is None:
        return "The selected body has no valid depth samples"
    return body
