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

"""Lazy exports for RoboPaint Lento surface and prompt bundle."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "LentoRoboPaintToolkit": "robots.robopaint.lento.surface",
    "build_robopaint_prompt_bundle": "robots.robopaint.lento.prompts",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve RoboPaint Lento exports lazily."""
    if mod := _EXPORTS.get(name):
        return getattr(import_module(mod), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
