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

"""Silky streaming stateless code-policy planner package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "AsyncEnvironmentObserver": "rpent.stateless.async_observer",
    "AsyncObserverConfig": "rpent.stateless.async_observer",
    "ObserverVerdict": "rpent.stateless.async_observer",
    "ApiStatelessBackend": "rpent.stateless.backends",
    "VoiceGateDecision": "rpent.stateless.backends",
    "VoiceIntentGate": "rpent.stateless.backends",
    "iter_sse_data_events": "rpent.stateless.backends",
    "DEFAULT_MAX_CELLS": "rpent.stateless.contracts",
    "DEFAULT_MAX_DATA_BYTES": "rpent.stateless.contracts",
    "DEFAULT_STATELESS_CODE_MAX_CALLS": "rpent.stateless.contracts",
    "DEFAULT_STATELESS_CODE_TIMEOUT_S": "rpent.stateless.contracts",
    "PYTHON_TOOL_NAME": "rpent.stateless.contracts",
    "BackendTurnResult": "rpent.stateless.contracts",
    "StatelessBackend": "rpent.stateless.contracts",
    "StatelessLimits": "rpent.stateless.contracts",
    "StreamChunk": "rpent.stateless.contracts",
    "TurnImage": "rpent.stateless.contracts",
    "TurnVideo": "rpent.stateless.contracts",
    "extract_code_block": "rpent.stateless.contracts",
    "validate_program": "rpent.stateless.contracts",
    "FULL_FEEDBACK_LAYOUT": "rpent.stateless.history",
    "SUPPORTED_FULL_FEEDBACK_LAYOUTS": "rpent.stateless.history",
    "HistoryEntry": "rpent.stateless.history",
    "build_turn_context": "rpent.stateless.history",
    "project_export_row": "rpent.stateless.history",
    "project_history": "rpent.stateless.history",
    "project_step_feedback": "rpent.stateless.history",
    "render_full_feedback": "rpent.stateless.history",
    "REPEAT_WINDOW_S": "rpent.stateless.instant",
    "InstantIntent": "rpent.stateless.instant",
    "InstantPlan": "rpent.stateless.instant",
    "LastInstantMotion": "rpent.stateless.instant",
    "parse_instant": "rpent.stateless.instant",
    "plan_instant": "rpent.stateless.instant",
    "SilkyLoopConfig": "rpent.stateless.loop",
    "StatelessCodeLoop": "rpent.stateless.loop",
    "EmbodiedSafetyGate": "rpent.stateless.safety_gate",
    "SafetyVerdict": "rpent.stateless.safety_gate",
    "WorkspaceBounds": "rpent.stateless.safety_gate",
    "IncrementalStatementParser": "rpent.stateless.stream_parser",
    "ParsedStatement": "rpent.stateless.stream_parser",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily resolve package exports."""
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(import_module(mod), name)
    globals()[name] = val
    return val
