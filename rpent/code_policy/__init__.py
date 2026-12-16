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

"""Persistent Python execution for code policies."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rpent.code_policy.runtime import CodeSession
    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.code_policy.worker import ObserverInterrupt

_EXPORTS: dict[str, tuple[str, str]] = {
    "CodePolicyTools": ("rpent.code_policy.toolkit", "CodePolicyTools"),
    "CodeSession": ("rpent.code_policy.runtime", "CodeSession"),
    "ObserverInterrupt": ("rpent.code_policy.worker", "ObserverInterrupt"),
}

__all__ = ["CodePolicyTools", "CodeSession", "ObserverInterrupt"]


def __getattr__(name: str) -> Any:
    """Lazily resolve package exports so sandbox helpers stay core-only."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
