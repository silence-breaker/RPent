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

"""Shared CLI flags and lifecycle helpers for multi-role RUAInfer inference."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rpent.inference.config import InferenceConfig
    from rpent.inference.discovery import InferenceContext

_NON_SERIALIZABLE = frozenset({"inference_config", "inference_context"})
_ROLES = (
    ("planner", "stateless planner VLM"),
    ("observer", "asynchronous observer VLM"),
    ("decider", "fast Typed Decider VLM"),
    ("duplex", "full-duplex Omni voice/vision model"),
    ("grounder", "2D/surface visual grounder (e.g. Molmo)"),
)


def add_inference_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register RUAInfer discovery and per-role endpoint CLI flags."""
    add = parser.add_argument
    add("--ruainfer-url", default=None, help="RUAInfer gateway URL for role discovery.")
    add(
        "--media-upload-url",
        default=None,
        help="RUAInfer /v1/ruainfer/media URL for background video/image pre-upload.",
    )
    for role, label in _ROLES:
        add(f"--{role}-url", default=None, help=f"Endpoint URL for the {label}.")
        add(f"--{role}-model", default=None, help=f"Model ID for the {label}.")
    add(
        "--evict-on-turn-end",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send best-effort /v1/ruainfer/evict after each stateless turn.",
    )


def resolve_cli_inference(
    args: argparse.Namespace,
) -> tuple[InferenceConfig, InferenceContext | None]:
    """Build and attach shared ``inference_config`` / ``inference_context`` to ``args``."""
    from rpent.inference import InferenceConfig, build_inference_context

    cfg = InferenceConfig.from_args(args)
    ctx = build_inference_context(cfg) if cfg.has_any_endpoint() else None
    args.inference_config, args.inference_context = cfg, ctx
    return cfg, ctx


def sanitize_cli_args(args: Mapping[str, Any]) -> dict[str, Any]:
    """Strip live non-JSON-serializable inference handles from CLI arg snapshots."""
    return {k: v for k, v in args.items() if k not in _NON_SERIALIZABLE}
