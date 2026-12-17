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

"""Shared constants, prompt guidance, grounder connect, and stop-eligibility helpers."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.evaluation import RunFinalizationContext
from rpent.inference import InferenceConfig
from rpent.planner.stop import resolve_stop_info

DEFAULT_CONTROL_HZ = 20
MAX_TRAJECTORY_ROWS = 200
DEFAULT_MAX_STEPS = 20
DEFAULT_MICRO_SLICE_STEPS = 80
OBSERVER_FRAME_SIZE = 256
OBSERVER_CLIP_FPS = 4
OBSERVER_CLIP_WINDOW = 6

_BOOLS = (
    "execution_certain",
    "result_delivery_complete",
    "cleanup_complete",
    "allow_new_session",
    "process_interrupted",
)


def move_delta_guidance(ref_view: str = "agentview") -> str:
    """Return shared camera-to-world displacement guidance."""
    return (
        f"Use {ref_view} as visual reference for motion direction. move_delta.dxyz "
        "is a world displacement in meters from measured EEF start; use camera "
        "calibration when converting image directions. Read world_from_camera via "
        "data.read() and observation_refs; its first three rotation columns point "
        "image-right, image-down, optical-forward."
    )


def inference_config_from_args(args: argparse.Namespace) -> InferenceConfig:
    """Return an injected ``InferenceConfig`` or derive one from CLI ``args``."""
    cfg = vars(args).get("inference_config")
    if isinstance(cfg, InferenceConfig):
        return cfg
    return InferenceConfig.from_args(args)


def connect_grounder(events: DashboardEventSink, grounder: Any) -> None:
    """Verify the grounder role service is ready and advertises ``ground``."""
    events.emit(RuntimeStatusEvent("molmo", "starting"))
    try:
        grounder.wait_for_ready(timeout_s=30.0)
        info = grounder.describe()
        if not isinstance(info, Mapping) or not info or set(info) == {"raw"}:
            raise RuntimeError(f"molmo: invalid grounder.describe: {info!r}")
        role = info.get("role")
        caps = info.get("capabilities")
        if role is not None and str(role) != "grounder":
            raise RuntimeError(f"molmo: reported role {role!r}, expected 'grounder'")
        if role is None and caps is None:
            raise RuntimeError(f"molmo: missing role and capabilities: {info!r}")
        want = {"ground", "grounder.ground"}
        ok = isinstance(caps, (list, tuple, set, frozenset)) and bool(
            want & {str(c) for c in caps}
        )
        if caps is not None and not ok:
            raise RuntimeError(f"molmo: invalid or incomplete capabilities {caps!r}")
    except Exception as exc:
        events.emit(RuntimeStatusEvent("molmo", "failed", error=exc))
        raise RuntimeError(f"[molmo] wait / role connect failed: {exc}") from exc
    events.emit(RuntimeStatusEvent("molmo", "ready"))


def evaluate_stop_eligibility(
    ctx: RunFinalizationContext,
) -> tuple[bool, str, str, dict[str, object] | None]:
    """Return clean stop evidence, reason, category and the public record."""
    b = ctx.stop_info if ctx.stop_info is not None else ctx.stats.get("stop_info")
    fin = ctx.finish_result or {}
    norm = resolve_stop_info(
        ctx.stop_info,
        reason=ctx.stop_reason,
        stats=ctx.stats,
        error=ctx.agent_error,
        finish_result=fin,
        cancelled_reason=ctx.cancelled_reason,
    )
    reason = str(norm["reason"])
    cat = str(norm["category"])
    is_map = isinstance(b, Mapping)
    rec = None
    if is_map:
        rec = {
            "reason": reason,
            "category": cat,
            **{k: b[k] if isinstance(b.get(k), bool) else None for k in _BOOLS},
        }
    clean = (
        is_map
        and (cat not in {"error", "cancelled", "unknown"} or reason == "early_done")
        and b.get("process_interrupted") is not True
        and all(b.get(k) is not False for k in _BOOLS[:3])
        and not ctx.agent_error
        and not ctx.cancelled_reason
        and ctx.environment_metrics.get("execution_interrupted") is not True
        and ctx.environment_metrics.get("is_state_unknown") is not True
        and fin.get("stop_reason") != "execution_state_unknown"
    )
    return clean, reason, cat, rec
