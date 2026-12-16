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

"""Shared code-policy observation, state-format, and runtime helpers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_RT = "components.tools.lento.runtime"
_SF = "components.tools.lento.state_format"
_EXPORTS = {
    "connect_grounder": _RT,
    "evaluate_stop_eligibility": _RT,
    "inference_config_from_args": _RT,
    "STATE_SCHEMA": _SF,
    "StepArtifactRefs": _SF,
    "cancelled_result": _SF,
    "encode_png_bytes": _SF,
    "format_terminal_record": _SF,
    "ground_on_step": _SF,
    "is_unit_quaternion": _SF,
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve public lento helpers lazily."""
    if mod := _EXPORTS.get(name):
        return getattr(import_module(mod), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
