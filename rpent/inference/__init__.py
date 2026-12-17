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

"""Multi-role RUAInfer client and Freefall-style Typed Decider APIs."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "ALL_MODEL_ROLES": "rpent.inference.config",
    "OPENAI_HTTP_ROLES": "rpent.inference.config",
    "RPC_ROLES": "rpent.inference.config",
    "Grounder": "rpent.inference.config",
    "GroundResult": "rpent.inference.config",
    "InferenceConfig": "rpent.inference.config",
    "ModelRole": "rpent.inference.config",
    "ObservationUploadResult": "rpent.inference.config",
    "RoleEndpointConfig": "rpent.inference.config",
    "VerifyResult": "rpent.inference.config",
    "parse_model_role": "rpent.inference.config",
    "Answer": "rpent.inference.decider",
    "CompositeDecider": "rpent.inference.decider",
    "DECIDER_SYSTEM_PROMPT": "rpent.inference.decider",
    "Decider": "rpent.inference.decider",
    "OpenAICompatibleDecider": "rpent.inference.decider",
    "ProprioceptiveLocalDecider": "rpent.inference.decider",
    "Question": "rpent.inference.decider",
    "addressed_to_agent": "rpent.inference.decider",
    "build_decider_query_prompt": "rpent.inference.decider",
    "contact_risk": "rpent.inference.decider",
    "intent_complete": "rpent.inference.decider",
    "needs_replan": "rpent.inference.decider",
    "parse_decider_answers": "rpent.inference.decider",
    "step_done": "rpent.inference.decider",
    "target_choice": "rpent.inference.decider",
    "validate_questions": "rpent.inference.decider",
    "OmniStreamDecider": "rpent.inference.omni_stream",
    "OmniStreamError": "rpent.inference.omni_stream",
    "OmniVideoStreamSession": "rpent.inference.omni_stream",
    "EVICT_PATH": "rpent.inference.discovery",
    "HEALTH_PATH": "rpent.inference.discovery",
    "MANIFEST_PATH": "rpent.inference.discovery",
    "MEDIA_UPLOAD_PATH": "rpent.inference.discovery",
    "OBSERVATIONS_PATH": "rpent.inference.discovery",
    "ROLES_PATH": "rpent.inference.discovery",
    "InferenceContext": "rpent.inference.discovery",
    "ManifestDiscoveryError": "rpent.inference.discovery",
    "RUAInferManifest": "rpent.inference.discovery",
    "build_inference_context": "rpent.inference.discovery",
    "fetch_ruainfer_manifest": "rpent.inference.discovery",
    "StagedMedia": "rpent.inference.preupload",
    "VideoPreUploader": "rpent.inference.preupload",
    "encode_clip_mp4": "rpent.inference.preupload",
    "encode_rgb_frames_mp4": "rpent.inference.preupload",
    "is_static_ref_image": "rpent.inference.preupload",
    "resolve_observer_media": "rpent.inference.preupload",
    "snapshot_video_payloads": "rpent.inference.preupload",
    "GrounderClient": "rpent.inference.transport",
    "RoleRpcError": "rpent.inference.transport",
    "RoleRpcTransport": "rpent.inference.transport",
    "auth_headers": "rpent.inference.transport",
    "build_vision_content": "rpent.inference.transport",
    "chat_completions_url": "rpent.inference.transport",
    "http_get_json": "rpent.inference.transport",
    "http_post_json": "rpent.inference.transport",
    "open_url_stream": "rpent.inference.transport",
    "openai_origin_url": "rpent.inference.transport",
    "post_chat_completion": "rpent.inference.transport",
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
