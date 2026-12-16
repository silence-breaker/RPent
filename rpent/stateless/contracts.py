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

"""Contracts, limits, streaming chunk types, and program validation for stateless code."""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

DEFAULT_MAX_CELLS = 40
DEFAULT_MAX_DATA_BYTES = 8 * 1024 * 1024
DEFAULT_STATELESS_CODE_TIMEOUT_S = 120.0
DEFAULT_STATELESS_CODE_MAX_CALLS = 100
PYTHON_TOOL_NAME = "python"
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class StatelessLimits:
    """Execution limits advertised to the stateless code planner."""

    timeout_s: float = DEFAULT_STATELESS_CODE_TIMEOUT_S
    max_act_calls: int = DEFAULT_STATELESS_CODE_MAX_CALLS
    max_cells: int = DEFAULT_MAX_CELLS
    max_data_bytes: int = DEFAULT_MAX_DATA_BYTES

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if min(self.max_act_calls, self.max_cells, self.max_data_bytes) <= 0:
            raise ValueError("limits must be positive integers")

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution limits for prompt rendering and artifacts."""
        return asdict(self)


@dataclass(frozen=True)
class TurnImage:
    """One camera image attached to a stateless model turn."""

    camera: str = "front"
    png_bytes: bytes = b""
    frame_ref: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TurnVideo:
    """One camera MP4 video clip attached to a stateless model turn."""

    camera: str = "primary"
    mp4_bytes: bytes = b""
    video_ref: str | None = None
    fps: int = 10
    num_frames: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamChunk:
    """One incremental token delta yielded by ``StatelessBackend.stream_turn``."""

    text: str
    done: bool = False
    headers_t: float | None = None
    received_t: float | None = None
    usage: dict[str, Any] | None = None


@dataclass(frozen=True)
class BackendTurnResult:
    """Complete model output from a non-streaming ``generate_turn`` call."""

    text: str
    headers_t: float | None = None
    done_t: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class StatelessBackend(Protocol):
    """Protocol for stateless code generation backends (batch and streaming)."""

    def generate_turn(
        self,
        *,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage] = (),
        videos: Sequence[TurnVideo] = (),
        max_tokens: int = 2048,
        timeout_s: float | None = None,
    ) -> BackendTurnResult: ...

    def stream_turn(
        self,
        *,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage] = (),
        videos: Sequence[TurnVideo] = (),
        max_tokens: int = 2048,
        timeout_s: float | None = None,
    ) -> Iterator[StreamChunk]: ...


def extract_code_block(text: str) -> str:
    """Extract Python source from fenced markdown blocks or return stripped text."""
    ms = _FENCE_RE.findall(text)
    return (
        "\n".join(m.strip("\n") for m in ms if m.strip()).strip()
        if ms
        else text.strip()
    )


def validate_program(code: str) -> str:
    """Verify ``code`` is non-empty syntactically valid Python and return it stripped."""
    cleaned = extract_code_block(code)
    if not cleaned:
        raise ValueError("empty Python program")
    ast.parse(cleaned, mode="exec")
    return cleaned
