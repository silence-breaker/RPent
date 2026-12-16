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

"""RoboPaint result writer preserving nullable deferred-grading outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from components.tools.lento.runtime import evaluate_stop_eligibility
from robots.robopaint.env_client import DEFAULT_COLLECT_TIMEOUT_S, collect_local_verdict
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.utils.logging import get_logger

logger = get_logger("robopaint_result")
_GRADEABLE = frozenset(
    {
        "finish",
        "finish_requested",
        "environment_terminal",
        "budget",
        "cell_budget",
        "early_done",
    }
)
_NOTE = (
    "result.json holds the authoritative deferred live verdict; "
    "transcript_*.json records environment_success=null"
)
_OMIT = frozenset(
    {
        "copied_artifacts",
        "collect_script",
        "data_dir",
        "collect_timeout",
        "collect_python",
        "grading_episode",
    }
)
_EMPTY_COPIED = {"native_verdict": None, "episode_video": None}


def finalize_robopaint_result(context: RunFinalizationContext) -> Path:
    """Run deferred local grading on clean whitelisted stops and write ``result.json``."""
    try:
        return _write_result(context)
    except KeyboardInterrupt:
        cancel_metrics = {
            **context.environment_metrics,
            "grading_pending": True,
            "native_verdict": None,
            "copied_artifacts": dict(_EMPTY_COPIED),
        }
        _write_result(
            replace(
                context,
                environment_success=None,
                finish_result=None,
                stop_reason="cancelled",
                cancelled_reason="cancelled",
                stop_info={
                    "reason": "cancelled",
                    "category": "cancelled",
                    "process_interrupted": True,
                },
                environment_metrics=cancel_metrics,
            )
        )
        raise


def _write_result(ctx: RunFinalizationContext) -> Path:
    fin = ctx.finish_result or {}
    acc = fin.get("_finish") is True and fin.get("stop_reason") in {
        "finish_requested",
        "environment_terminal",
    }
    raw = fin.get("status") if acc else None
    status = None
    if raw is not None:
        status = str(raw) if raw in ("success", "failure", "stuck") else "other"
    clean, reason, cat, stop_info = evaluate_stop_eligibility(ctx)
    eligible = (
        clean
        and reason in _GRADEABLE
        and (reason not in {"finish", "finish_requested"} or acc)
    )
    m: dict[str, object] = dict(ctx.environment_metrics)
    arts = m.get("copied_artifacts")
    copied = dict(_EMPTY_COPIED)
    if isinstance(arts, Mapping):
        copied = {k: arts.get(k) for k in _EMPTY_COPIED}
    env_ok = ctx.environment_success
    collect_err = None
    script = m.get("collect_script")
    ddir = m.get("data_dir")
    if (
        env_ok is None
        and eligible
        and m.get("has_local_grader") is True
        and isinstance(script, str)
        and isinstance(ddir, str)
    ):
        py = m.get("collect_python")
        ep = m.get("grading_episode")
        try:
            v = collect_local_verdict(
                collect_script=Path(script),
                data_dir=Path(ddir),
                output_dir=ctx.output_dir,
                timeout=int(m.get("collect_timeout") or DEFAULT_COLLECT_TIMEOUT_S),  # type: ignore[arg-type]
                python_executable=str(py) if py else None,
                expected_episode=ep if isinstance(ep, str) else None,
            )
        except Exception as exc:
            collect_err = f"{type(exc).__name__}: {exc}"
            logger.error("RoboPaint deferred live grading failed: %s", collect_err)
            m.update(grading_pending=True, collect_error=collect_err)
            copied = dict(_EMPTY_COPIED)
        else:
            m.update(grading_pending=False, native_verdict=v.get("native_verdict"))
            for key in ("control_steps", "video_copy_error"):
                if v.get(key) is not None:
                    m[key] = v[key]
            if isinstance(v.get("artifacts"), Mapping):
                copied = {k: v["artifacts"].get(k) for k in _EMPTY_COPIED}
            env_ok = bool(v["task_success"])
    valid = (
        eligible
        and collect_err is None
        and (isinstance(env_ok, bool) or not m.get("has_local_grader", False))
    )
    transcripts = sorted(
        p.name for p in ctx.output_dir.glob("transcript*.json") if p.is_file()
    )
    payload = {
        "schema_version": "1.0",
        "robot": "robopaint",
        "task": dict(ctx.task_desc),
        "success": env_ok,
        "environment_success": env_ok,
        "environment_result_available": env_ok is not None,
        "success_source": "robopaint_live" if env_ok is not None else None,
        "grading_authority": _NOTE,
        "collect_error": collect_err,
        "valid": valid,
        "finish_accepted": acc,
        "finish_status": status,
        "planner_error": cat == "error",
        "termination_reason": reason,
        "termination_category": cat,
        "stop_info": stop_info,
        "elapsed_s": round(ctx.elapsed_s, 3),
        "planner": {
            "backend": ctx.planner,
            "model": ctx.model,
            "reasoning_effort": ctx.reasoning_effort,
            "max_turns": ctx.max_turns,
            "max_cells": ctx.task_desc.get("max_cells"),
            "timeout_s": ctx.planner_timeout_s,
        },
        "metrics": {k: v for k, v in m.items() if k not in _OMIT},
        "evidence": {"transcripts": transcripts, **copied},
    }
    return write_json_atomic(ctx.output_dir / "result.json", payload)
