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

"""Shared model-agnostic Cartesian SE(3) toolkit, streaming, and runtime helpers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_RT = "components.tools.cartesian.runtime"
_SF = "components.tools.cartesian.state_format"
_ST = "components.tools.cartesian.streaming"
_TK = "components.tools.cartesian.toolkit"

_EXPORTS = {
    "DEFAULT_CONTROL_HZ": _RT,
    "DEFAULT_MAX_STEPS": _RT,
    "DEFAULT_MICRO_SLICE_STEPS": _RT,
    "MAX_TRAJECTORY_ROWS": _RT,
    "OBSERVER_CLIP_FPS": _RT,
    "OBSERVER_CLIP_WINDOW": _RT,
    "OBSERVER_FRAME_SIZE": _RT,
    "connect_grounder": _RT,
    "evaluate_stop_eligibility": _RT,
    "inference_config_from_args": _RT,
    "move_delta_guidance": _RT,
    "CartesianStepFrame": _SF,
    "ExplanationText": _SF,
    "FiniteFloat": _SF,
    "MOLMO_DIRECT_XYZ_ERROR": _SF,
    "MaxSteps": _SF,
    "MolmoGroundTarget": _SF,
    "Quat4": _SF,
    "STATE_SCHEMA": _SF,
    "StepArtifactRefs": _SF,
    "Vec3": _SF,
    "backproject_pixel_to_world": _SF,
    "build_cartesian_state_dict": _SF,
    "cancelled_result": _SF,
    "encode_png_bytes": _SF,
    "format_non_motion_receipt": _SF,
    "format_terminal_record": _SF,
    "ground_on_step": _SF,
    "is_unit_quaternion": _SF,
    "CartesianSafetyBounds": _ST,
    "ContinuousCameraStreamer": _ST,
    "DualTrackStreamBuffer": _ST,
    "build_se3_trajectory": _ST,
    "orientation_error_rad": _ST,
    "prepare_cartesian_trajectory": _ST,
    "slice_se3_trajectory": _ST,
    "validate_cartesian_motion": _ST,
    "CartesianRobotToolkit": _TK,
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve public Cartesian toolkit and helper exports lazily."""
    if mod := _EXPORTS.get(name):
        val = getattr(import_module(mod), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
