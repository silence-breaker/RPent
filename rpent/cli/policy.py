# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Policy setup shared by the CLI and Dashboard."""

from __future__ import annotations

import json
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from rpent.code_policy.sandbox import nono
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.tools import Toolkit


def _is_stateless(args: Namespace) -> bool:
    return vars(args).get("planner") == "stateless"


def validate_policy_options(args: Namespace, robot: RobotSpec) -> None:
    """Check policy capabilities before starting robot services."""
    if args.policy_mode == "code" or _is_stateless(args):
        nono()
    if not args.no_am:
        return
    if args.policy_mode != "code" and not _is_stateless(args):
        raise ValueError("--no-am requires --policy-mode code")
    if not robot.supports_no_am:
        raise ValueError(f"--no-am is not supported for robot {robot.name!r}")


def configure_policy(config: RunConfig, args: Namespace) -> RunConfig:
    """Select the policy prompts and memory configuration."""
    st = _is_stateless(args)
    if args.policy_mode != "code" and not st:
        return config
    pv: dict[str, Any] = {
        **config.prompt_vars,
        "policy_mode": "code",
        "no_am": args.no_am,
    }
    if st:
        pv["planner"] = "stateless"
    for name in ("memory_dir", "memory_inbox"):
        pv.pop(name, None)
    return replace(config, prompt_vars=pv, use_memory=False)


@contextmanager
def planner_policy(
    toolkit: Toolkit,
    args: Namespace,
    output_dir: Path,
    prompt_vars: dict[str, Any],
) -> Iterator[tuple[Toolkit, dict[str, Any]]]:
    """Lend a robot toolkit to a planner, wrapping it in Python mode if selected."""
    st = _is_stateless(args)
    if args.policy_mode != "code" and not st:
        yield toolkit, prompt_vars
        return

    from rpent.code_policy import CodePolicyTools

    policy = CodePolicyTools(
        toolkit,
        output_dir=output_dir,
        timeout_s=args.code_timeout_s,
        max_calls=args.code_max_calls,
        include_images=not args.no_images,
        exclude_tools=("observe",) if st else (),
        data_tool_prefix="data_" if st else None,
        finish_any_tool=st,
    )
    try:
        if st:
            from rpent.prompt.stateless_code import stateless_code_api_reference
            from rpent.stateless.contracts import DEFAULT_MAX_CELLS, StatelessLimits

            pfx = policy.data_tool_prefix or "data_"
            api_ref = stateless_code_api_reference(
                policy.robot_tools(), policy.data_tools(), data_prefix=pfx
            )
            lims = StatelessLimits(
                args.code_timeout_s,
                args.code_max_calls,
                vars(args).get("max_cells") or DEFAULT_MAX_CELLS,
            )
            extra = {
                "code_policy_api": api_ref,
                "execution_limits": json.dumps(lims.to_dict(), ensure_ascii=False),
            }
        else:
            extra = {"code_policy_api": code_policy_api_reference(policy.robot_tools())}
        yield policy, {**prompt_vars, **extra}
    finally:
        policy.close()
