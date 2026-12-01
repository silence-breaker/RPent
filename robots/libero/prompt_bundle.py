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

"""LIBERO prompt bundle assembly."""

from __future__ import annotations

from collections.abc import Mapping

from robots.libero.prompts import code_policy as code_parts
from robots.libero.prompts import evaluate as evaluate_parts
from robots.libero.prompts import explore as explore_parts
from robots.libero.prompts import user as user_parts
from robots.libero.skills.linear_pull.prompts import (
    LINEAR_PULL_CAPABILITY,
    SEMANTIC_PULL_CAPABILITY,
)
from robots.libero.skills.transfer.prompts import (
    SEMANTIC_TRANSFER_CAPABILITY,
    TRANSFER_CAPABILITY,
)
from rpent.prompt.utils import PromptNode


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> PromptNode:
    """Assemble the LIBERO system prompt for the selected run mode."""
    variables = variables or {}

    if (
        variables.get("mode", "eval") == "explore"
        and variables.get("policy_kind") != "wam"
    ):
        prompt = explore_parts.system_prompt(variables)
    else:
        prompt = evaluate_parts.system_prompt(variables)
    if "libero_semantic_skills" in variables:
        transfer, pull = (
            (
                f"`transfer`. {SEMANTIC_TRANSFER_CAPABILITY}",
                f"`pull`. {SEMANTIC_PULL_CAPABILITY}",
            )
            if variables["libero_semantic_skills"]
            else (
                f"`transfer_from_image`. {TRANSFER_CAPABILITY}",
                f"`pull_from_image`. {LINEAR_PULL_CAPABILITY}",
            )
        )
        prompt["Tabletop skills"] = (
            f"{code_parts.SKILL_SELECTION}\n"
            "Get the current frame reference from `view_env_state` (observations).\n"
            f"{transfer}\n{pull}"
        )
    return prompt


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return operating guidance for Python cells."""
    variables = variables or {}
    return code_parts.system_prompt(
        policy_kind=variables.get("policy_kind", "vla"),
        depth_probe=bool(variables.get("libero_depth_probe")),
        semantic_skills=bool(variables.get("libero_semantic_skills")),
        overview_images=bool(
            variables.get("code_policy_images", True)
            and not (variables.get("generic_tools") or variables.get("geometry"))
        ),
    )


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the LIBERO user prompt tree."""
    variables = variables or {}

    if variables.get("policy_mode") == "code":
        return {"CELL": "- suite: {{suite}}\n- task: {{task}}\n- seed: {{seed}}"}

    if variables.get("policy_kind") == "wam":
        return {
            "CELL": user_parts.CELL,
            "MEMORY": user_parts.WAM_MEMORY,
            "BEGIN": user_parts.WAM_BEGIN,
        }
    mode = user_parts.GEOMETRY_MODE if variables.get("geometry") else user_parts.MODE

    return {
        "CELL": user_parts.CELL,
        "MODE": mode,
        "BEGIN": user_parts.BEGIN,
    }


__all__ = ["code_system_prompt", "system_prompt", "user_prompt"]
