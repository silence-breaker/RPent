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

"""Offline contracts for the LIBERO toolkit."""

from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.models.molmo.client import MolmoResult
from components.models.sam3.client import Sam3Result
from robots.libero import robot_spec, toolkit
from robots.libero.observations import LiberoGeometryObservations
from robots.libero.prompts import evaluate
from robots.libero.skills import registry
from robots.libero.skills.linear_pull.skill import LinearPullSkill
from robots.libero.skills.push.skill import bind_push
from robots.libero.skills.registry import SkillBinding, SkillContext
from robots.libero.skills.transfer.skill import TransferSkill
from rpent.cli.policy import configure_policy, planner_policy
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.prompt.utils import Numbered
from rpent.robots import RunConfig
from rpent.robots.runtime import select_runtime_components
from rpent.session import EnvState, StepRecord
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.common import CommonTools
from rpent.utils import templates

COMMON_TOOLS = {"read_text_file", "write_text_file", "list_dir", "finish"}

EVALUATION_TOOLS = COMMON_TOOLS | {
    "view_env_state",
    "move_to",
    "pi0_pick",
    "pi0_doubled",
    "release",
    "set_gripper",
    "rotate_wrist",
    "rotate_pitch",
    "move_pose",
    "view_camera_meta",
    "segment",
    "back_project",
    "probe_depth",
    "transfer",
    "pull",
    "close_panel",
    "push",
    "turn_knob",
    "hinged_door",
}


def _record(step_idx: int = 0) -> StepRecord:
    return StepRecord(step_idx=step_idx, state={})


def _tool_names(robot_toolkit: Toolkit) -> set[str]:
    return {definition.name for definition in robot_toolkit.list_tools()}


def _readonly_names(robot_toolkit: Toolkit) -> set[str]:
    return {
        definition.name
        for definition in robot_toolkit.list_tools()
        if definition.readonly
    }


def _run_config(memory_dir: Path, *, recipe_tag: str = "cell-s0") -> RunConfig:
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=memory_dir.parent / "run",
        prompt_vars={"memory_dir": str(memory_dir)},
        task_desc={},
    )


@pytest.mark.parametrize("backend", ["cosmos-policy", "fast-wam"])
def test_wam_configuration_and_toolkit_use_local_memory(tmp_path, monkeypatch, backend):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--planner", default="api")
    parser.add_argument("--explore", action="store_true")
    spec = robot_spec.get_robot_spec()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--suite",
            "libero_spatial_task",
            "--task",
            "0",
            "--am-backend",
            backend,
            "--am-endpoint",
            "http://localhost:8116",
        ]
    )
    config = spec.parse_config(args)
    assert args.libero_type == "pro" and args.memory_profile == "local"
    assert Path(config.prompt_vars["memory_dir"]).name == backend
    assert "wam" in {
        item["name"] for item in spec.resolve_dashboard(args)["runtime_components"]
    }
    for name in ("system", "user"):
        prompt = spec.prompts.render(
            name, variables={**config.prompt_vars, "output_dir": str(tmp_path)}
        )
        assert "wam_act" in prompt and "pi0_pick" not in prompt
    monkeypatch.setattr(
        toolkit, "LiberoToolkit", lambda **kwargs: SimpleNamespace(**kwargs)
    )
    instance = robot_spec.get_toolkit(
        runtime_kwargs={},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    assert isinstance(instance.memory, MemoryManager)
    assert instance.memory.root == Path(config.prompt_vars["memory_dir"]).resolve()
    args.memory_dir = str(tmp_path / "custom-memory")
    assert spec.parse_config(args).prompt_vars["memory_dir"] == args.memory_dir
    args.memory_profile = "hf"
    with pytest.raises(ValueError, match="no compatible HF corpus"):
        spec.parse_config(args)


@pytest.mark.parametrize("backend", ["pi05", "cosmos-policy"])
@pytest.mark.parametrize(
    "suite, variant", [("libero_object", "standard"), ("libero_object_task", "pro")]
)
@pytest.mark.parametrize("use_molmo", [False, True])
def test_no_am_runtime_starts_perception_services_from_config(
    tmp_path, monkeypatch, backend, suite, variant, use_molmo
):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--policy-mode", default="code")
    parser.add_argument("--no-am", action="store_true")
    spec = robot_spec.get_robot_spec()
    spec.add_cli_args(parser, False)
    argv = ["--suite", suite, "--task", "0", "--no-am", "--am-backend", backend]
    if use_molmo:
        argv.extend(["--molmo-endpoint", "http://127.0.0.1:8115"])
    args = parser.parse_args(argv)
    config = spec.parse_config(args)
    assert args.libero_type == variant
    assert config.task_desc["policy_kind"] is None
    assert config.task_desc["policy_backend"] is None
    components = {
        component["name"]
        for component in select_runtime_components(
            args, spec.resolve_dashboard(args)["runtime_components"]
        )
    }
    expected = ["env", "sam3", *(["molmo"] if use_molmo else [])]
    assert components == set(expected)

    started = []

    def spawn(daemons, events, component, starter):
        started.append(component)
        return None, object()

    monkeypatch.setattr(robot_spec, "try_spawn_server", spawn)
    monkeypatch.setattr(robot_spec, "try_wait_server", lambda *a, **kw: {})
    spec.init_runtime(args, tmp_path, NullDashboardEventSink(), None)
    assert started == expected


def test_toolkit_factory_configures_memory_access_by_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_toolkit(**kwargs: Any) -> SimpleNamespace:
        captured.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(toolkit, "LiberoToolkit", fake_toolkit)
    memory_dir = tmp_path / "libero-memory"
    config = _run_config(memory_dir)

    evaluation = robot_spec.get_toolkit(
        runtime_kwargs={"env": "evaluation"},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    exploration = robot_spec.get_toolkit(
        runtime_kwargs={"env": "exploration"},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        mode="exploration",
        attempts_per_session=2,
        state_output_dir=tmp_path / "state",
    )

    assert evaluation.memory.root == memory_dir.resolve()
    assert exploration.memory.root == memory_dir.resolve()
    evaluation_write = CommonTools(memory=evaluation.memory).write_text_file
    exploration_write = CommonTools(memory=exploration.memory).write_text_file
    own_draft = memory_dir / "_internal" / "inbox" / config.recipe_tag / "draft.md"
    with pytest.raises(PermissionError, match="writing to memory is denied"):
        evaluation_write(str(own_draft), "draft")
    assert exploration_write(str(own_draft), "draft").data["bytes_written"] == 5
    assert captured[0]["mode"] == "evaluation"
    assert captured[1]["mode"] == "exploration"
    assert captured[1]["attempts_per_session"] == 2


@pytest.mark.parametrize("enabled", [False, True])
def test_generic_localization_is_registered_with_libero_observations(
    tmp_path, monkeypatch, fake_single_arm_primitives, enabled
):
    fake = fake_single_arm_primitives.for_robot(toolkit.libero_tools.LiberoPrimitives)
    monkeypatch.setattr(toolkit.libero_tools, "LiberoPrimitives", fake)
    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )
    mask = np.ones((4, 4), dtype=bool)
    sam = SimpleNamespace(
        segment=lambda *a, **kw: Sam3Result(found=True, mask=mask, score=0.9)
    )
    tk = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object(), "sam3_client": sam},
        generic_tools=True,
        geometry_grounder=object() if enabled else None,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path / "state",
    )
    assert _tool_names(tk) == EVALUATION_TOOLS | ({"geometry"} if enabled else set())
    assert {"back_project", "segment"} <= _readonly_names(tk)
    if enabled:
        assert "geometry" in _readonly_names(tk)
        schema = tk._tools["geometry"].input_schema["properties"]
        assert set(schema) == {
            "query",
            "camera",
            "step",
            "measurement",
            "required_geometry",
        }

    with tk.state.record_step(state={}) as step:
        tk.state.save("agentview_policy.png", np.ones((4, 4, 3), np.uint8), step=step)
        tk.state.save("agentview_high.png", np.zeros((4, 4, 3), np.uint8), step=step)
        tk.state.save("wrist_high.png", np.zeros((600, 800, 3), np.uint8), step=step)
        points = np.ones((4, 4, 3))
        points[3, 1] = [0.25, 0.5, 0.75]
        tk.state.save("agentview_world_high.npz", points, step=step)
        tk.state.save(
            "agentview_metadata.json",
            {
                "height": 4,
                "width": 4,
                "intrinsic_K": np.eye(3).tolist(),
                "extrinsic_cam2world": np.eye(4).tolist(),
            },
            step=step,
        )
    expected_view = toolkit.libero_tools.view_env_state(step, state=tk.state)
    assert tk.execute_tool("view_env_state", {"step": step}) == expected_view
    after_action = tk.get_env_state(
        command={"action": "release"}, result={}, elapsed_s=0.5
    )
    assert after_action == ToolResult(
        data={**expected_view.data, "agent_elapsed_s": 0.5}, images=expected_view.images
    )
    partial_result = {
        "status": "needs_continuation",
        "phase": "approach",
        "stage": "contact",
        "error": "Translation did not converge",
        "aperture_m": 0.079,
        "moves": [{"final_dist_m": 0.029}],
    }
    after_stall = tk.get_env_state(
        command={"action": "pull"}, result=partial_result, elapsed_s=0.5
    )
    assert "Stopped at contact" in after_stall.data["next_action"]
    assert "Translation did not converge" in after_stall.data["next_action"]
    assert "0.079 m" in after_stall.data["next_action"]
    assert "0.029 m" in after_stall.data["next_action"]
    assert "log.result" in after_stall.data["next_action"]

    clean_subgoal = tk.get_env_state(
        command={"action": "pull"},
        result={
            "status": "needs_continuation",
            "phase": "release",
            "stage": "open",
            "observed_travel_m": 0.148,
        },
        elapsed_s=0.5,
    )
    assert "Subgoal completed" in clean_subgoal.data["next_action"]
    assert "0.148" in clean_subgoal.data["next_action"]
    assert "choose a primitive" not in clean_subgoal.data["next_action"]

    hinted_subgoal = tk.get_env_state(
        command={"action": "push"},
        result={
            "status": "needs_continuation",
            "phase": "push",
            "next_hint": "Re-call push.",
        },
        elapsed_s=0.5,
    )
    assert "Re-call push." in hinted_subgoal.data["next_action"]

    selected = tk.execute_tool(
        "back_project",
        {
            "camera": "agentview",
            "step": step,
            "selection": {"image_shape": [2, 2], "points_rc": [[1, 0]]},
        },
    )
    assert selected.data["samples_xyz"] == [[0.25, 0.5, 0.75]]
    segmented = tk.execute_tool(
        "segment", {"camera": "agentview", "step": step, "prompt": "cup"}
    )
    assert (
        segmented.data["found"]
        and segmented.data["evidence_status"] == "identity_unchecked"
    )
    assert tk.state.latest_step == step


def test_pinned_wrist_sample_uses_its_own_calibration(tmp_path):
    state = EnvState(tmp_path)
    for x in (0.0, 0.1):
        pose = np.eye(4)
        pose[0, 3] = x
        with state.record_step(state={}) as step:
            state.save("wrist_high.png", np.zeros((8, 8, 3), dtype=np.uint8), step=step)
            xyz = np.ones((8, 8, 3))
            state.save("wrist_world_high.npz", xyz, step=step)
            state.save(
                "wrist_metadata.json",
                {
                    "width": 4,
                    "height": 4,
                    "intrinsic_K": [[4, 0, 2], [0, 4, 2], [0, 0, 1]],
                    "extrinsic_cam2world": pose.tolist(),
                },
                step=step,
            )
    obs = LiberoGeometryObservations(state)
    historical = obs.get_observation(camera="wrist", step=0)
    latest = obs.get_observation(camera="wrist", step=-1)
    assert historical.camera_to_world[0, 3] == 0.0
    assert latest.camera_to_world[0, 3] == 0.1
    assert historical.world_frame_id == latest.world_frame_id
    np.testing.assert_array_equal(latest.intrinsics, [[8, 0, 4], [0, 8, 4], [0, 0, 1]])
    with pytest.raises(ValueError, match="calibrated RGB-D pair"):
        obs.get_observation(camera="agentview", step=0)


def test_generic_tools_and_geometry_are_opt_in(
    tmp_path, monkeypatch, fake_single_arm_primitives
):
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", default="api")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--output-dir")
    spec = robot_spec.get_robot_spec()
    spec.add_cli_args(parser, False)
    primitives = fake_single_arm_primitives.for_robot(
        toolkit.libero_tools.LiberoPrimitives
    )
    monkeypatch.setattr(toolkit.libero_tools, "LiberoPrimitives", primitives)
    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())
    monkeypatch.setattr(robot_spec, "get_memory_dir", lambda _: tmp_path / "memory")
    monkeypatch.setattr(templates, "get_output_dir", lambda: tmp_path)
    arguments = [
        "--suite",
        "libero_spatial_task",
        "--task",
        "0",
        "--output-dir",
        str(tmp_path / "run"),
    ]
    for flags, generic, geometry in [
        ([], False, False),
        (["--no-rgbd-tools", "--no-geometry"], False, False),
        (["--rgbd-tools"], True, False),
        (["--geometry", "--molmo-endpoint", "http://localhost:8118"], True, True),
    ]:
        args = parser.parse_args(arguments + flags)
        config = spec.parse_config(args)
        assert config.prompt_vars["generic_tools"] is generic
        assert config.prompt_vars["geometry"] is geometry
        prompt = spec.prompts.render(
            "system", variables={**config.prompt_vars, "output_dir": str(tmp_path)}
        )
        assert ("points_rc" in prompt and "box_rc" in prompt) is generic
        assert ('back_project({"row":' in prompt) is not generic
        assert ("mutually exclusive" in prompt) is not generic
        assert ("For geometry, give query" in prompt) is geometry
        assert ("insufficient_evidence" in prompt) is geometry
        assert ("nudge and re-observe" in prompt) is not geometry

        tk = robot_spec.get_toolkit(
            config=config,
            runtime_kwargs={
                "env": object(),
                "sam3_client": object(),
                "geometry_grounder": object() if geometry else None,
            },
            dashboard_events=NullDashboardEventSink(),
            state_output_dir=tmp_path / "state",
        )
        schemas = {tool.name: tool.args_schema for tool in tk.list_tools()}
        examples = re.findall(
            r"\b(back_project|segment|geometry)\((\{.*?\})\)", prompt, re.S
        )
        expected = {"back_project", "segment"} | ({"geometry"} if geometry else set())
        assert {name for name, _ in examples} == expected
        for name, example in examples:
            # The default prompt uses ROW, COL and NN for the selected pixel and step.
            payload = json.loads(re.sub(r"\b(?:ROW|COL|NN)\b", "0", example))
            schemas[name].model_validate(payload, strict=True)
            if generic and name == "segment" and "point" in payload:
                assert "image_shape" in payload


@pytest.mark.parametrize("guide", ["strict_hybrid_guide.md", "pro_hybrid_guide.md"])
def test_shared_guides_leave_localization_call_formats_to_the_prompt(guide):
    text = (Path(robot_spec.__file__).with_name("guides") / guide).read_text()
    assert not re.search(
        r'\b(?:back_project|segment|geometry)\(|"row"\s*:|resolution["`]?[=:]|\brow_range\b',
        text,
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "eval", "memory_profile": "hf"},
        {"mode": "eval", "memory_profile": "local"},
        {"mode": "explore"},
        {"policy_kind": "wam"},
    ],
)
def test_rgbd_menu_preserves_the_planners_task_and_memory_instructions(settings):
    prompts = robot_spec.get_robot_spec().prompts
    baseline = prompts.system(settings)
    original_user = prompts.user(settings)

    def task_sections(prompt):
        # Only localization and the workflow's segment aid name tool arguments.
        return {
            key: (
                tuple(
                    item.replace(evaluate.GENERIC_SEGMENT_AID, evaluate.SEGMENT_AID)
                    for item in value.items
                )
                if isinstance(value, Numbered)
                else value
            )
            for key, value in prompt.items()
            if not key.startswith(("LOCALIZATION", "FIRST-STEP ALGORITHM"))
        }

    rgbd = {**settings, "generic_tools": True}
    assert task_sections(prompts.system(rgbd)) == task_sections(baseline)
    assert prompts.user(rgbd) == original_user

    variables = {**rgbd, "geometry": True}
    actual = prompts.system(variables)
    user = prompts.user(variables)
    for key in original_user.keys() - {"MODE"}:
        assert user[key] == original_user[key]
    if settings.get("policy_kind") == "wam":
        assert "geometry" in actual["WORKFLOW"]
        assert actual["OUTCOME"] == baseline["OUTCOME"]
        return

    assert "`geometry`" in user["MODE"]
    rules = actual["RULES (NON-NEGOTIABLE)"]
    assert "`geometry`, `back_project` or `segment`" in rules
    assert "you get object positions ONLY by camera images, depth, and" not in rules
    workflow = " ".join(" ".join(actual["WORKFLOW"].items).split())
    assert "`back_project` for median xyz" not in workflow
    assert "localization table" in workflow
    assert "wrist-refined target before pi0_pick" not in next(
        value for key, value in actual.items() if key.startswith("PROVEN LEVERS")
    )
    for key in baseline:
        if key.startswith(("ROLE", "MEMORY", "YOUR GOAL", "OUTPUT DISCIPLINE")):
            assert actual[key] == baseline[key]


@pytest.mark.parametrize("enable_semantic", [False, True])
@pytest.mark.parametrize("policy_mode", ["tools", "code"])
@pytest.mark.parametrize("generic", [False, True])
@pytest.mark.parametrize("no_images", [False, True])
def test_libero_skill_entry_points_match_planner_guidance(
    tmp_path,
    monkeypatch,
    fake_single_arm_primitives,
    enable_semantic,
    policy_mode,
    generic,
    no_images,
):
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )
    monkeypatch.setattr(
        toolkit.libero_tools,
        "LiberoPrimitives",
        fake_single_arm_primitives.for_robot(toolkit.libero_tools.LiberoPrimitives),
    )
    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())
    spec = robot_spec.get_robot_spec()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--policy-mode", default=policy_mode)
    parser.add_argument("--no-am", action="store_true")
    parser.set_defaults(code_timeout_s=10, code_max_calls=10, no_images=no_images)
    spec.add_cli_args(parser, False)
    argv = ["--suite", "libero_object", "--task", "0"]
    if policy_mode == "code":
        argv.append("--no-am")
    if generic:
        argv.append("--rgbd-tools")
    if enable_semantic:
        argv.extend(["--molmo-endpoint", "http://127.0.0.1:8115"])
    args = parser.parse_args(argv)
    runtime_kwargs = {"env": object(), "sam3_client": object()}
    if enable_semantic:
        runtime_kwargs.update(robot_spec._molmo_clients(args, object()))
    config = configure_policy(spec.parse_config(args), args)
    robot = robot_spec.get_toolkit(
        config=config,
        runtime_kwargs=runtime_kwargs,
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=tmp_path,
    )
    expected = {"transfer", "pull", "close_panel", "push", "turn_knob", "hinged_door"}
    skill_names = expected | {"transfer_from_image", "pull_from_image"}
    tools = _tool_names(robot)
    assert tools & skill_names == expected
    assert "probe_depth" in _readonly_names(robot)
    prompt_vars = {**config.prompt_vars, "output_dir": tmp_path}
    with planner_policy(robot, args, tmp_path, prompt_vars) as (provider, variables):
        declarations = (
            provider.robot_tools() if policy_mode == "code" else provider.list_tools()
        )
        assert any(
            tool.name == "probe_depth" and tool.readonly for tool in declarations
        )
        assert {
            definition.name for definition in declarations
        } & skill_names == expected
        by_name = {definition.name: definition for definition in declarations}
        assert (
            "describe target and destination" in by_name["transfer"].description
        ) is enable_semantic
        assert ("Describe the handle" in by_name["pull"].description) is enable_semantic
        prompt = spec.prompts.render("system", variables=variables)
    if policy_mode == "code":
        for name in skill_names:
            assert bool(re.search(rf"robo\.{name}\b", prompt)) is (name in expected)
    with robot.state.record_step(state={}, extras={"episode_id": "test"}):
        robot.state.save("agentview.png", np.zeros((4, 6, 3), dtype=np.uint8))
        robot.state.save("agentview_world.npz", np.ones((4, 6, 3)))
    overview = robot.initial_planner_observation(requested=True)
    assert set(overview.data["available_skills"]) == {
        f"robo.{name}" for name in expected
    }
    summaries = overview.data["available_skills"]
    assert ("body_point=[row, col]" in summaries["robo.push"]) is not enable_semantic
    assert (
        "panel_point=[row, col]" in summaries["robo.close_panel"]
    ) is not enable_semantic
    assert ("handle_point=[row, col]" in summaries["robo.pull"]) is not enable_semantic
    assert (
        "target_point=[row, col]" in summaries["robo.transfer"]
    ) is not enable_semantic
    assert (
        "knob_point=[row, col]" in summaries["robo.turn_knob"]
    ) is not enable_semantic
    assert (
        "handle_point=[row, col]" in summaries["robo.hinged_door"]
    ) is not enable_semantic


def test_configured_custom_skill_uses_the_same_registration_and_prompt(
    tmp_path, monkeypatch, fake_single_arm_primitives
):
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    load = registry.load_component

    def load_with_custom_skill(path, kind):
        component = load(path, kind)
        return replace(component, runtime={**component.runtime, "skills": ["inspect"]})

    monkeypatch.setattr(registry, "load_component", load_with_custom_skill)
    monkeypatch.setattr(
        toolkit.libero_tools,
        "LiberoPrimitives",
        fake_single_arm_primitives.for_robot(toolkit.libero_tools.LiberoPrimitives),
    )
    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())

    def bind_inspect(context):
        @tool(readonly=True)
        def custom_inspect() -> ToolResult:
            """Read the current recorded step."""
            return ToolResult(data={"step": context.state.latest_step})

        return SkillBinding(custom_inspect, "Inspect the current step.")

    robot = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object(), "sam3_client": object()},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "state",
        skill_factories={"inspect": bind_inspect},
    )
    assert {"transfer", "pull", "push"}.isdisjoint(_tool_names(robot))
    with robot.state.record_step(state={}, extras={"episode_id": "test"}):
        robot.state.save("agentview.png", np.zeros((4, 6, 3), dtype=np.uint8))
        robot.state.save("agentview_world.npz", np.ones((4, 6, 3)))
    overview = robot.initial_planner_observation(requested=True)
    assert overview.data["available_skills"] == {
        "robo.custom_inspect": "Inspect the current step."
    }
    args = argparse.Namespace(
        policy_mode="code", code_timeout_s=10, code_max_calls=10, no_images=True
    )
    with planner_policy(robot, args, tmp_path, {"policy_mode": "code"}) as (
        provider,
        variables,
    ):
        prompt = robot_spec.get_robot_spec().prompts.render(
            "system", variables=variables
        )
        assert "robo.custom_inspect" in prompt
        assert "Read the current recorded step" in prompt
        assert provider.initial_planner_observation() is None
        result = provider.execute_tool(
            "python", {"code": "print(robo.custom_inspect()['step'])"}
        )
        assert result.data["stdout"] == "0\n"


def test_toolkit_modes_construct_with_fake_primitives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_single_arm_primitives: type[Any],
) -> None:
    fake_single_arm_primitives = fake_single_arm_primitives.for_robot(
        toolkit.libero_tools.LiberoPrimitives
    )
    dumped: list[Any] = []
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": "/offline/output"}
    )
    monkeypatch.setattr(
        toolkit.libero_tools,
        "LiberoPrimitives",
        fake_single_arm_primitives,
    )
    monkeypatch.setattr(
        toolkit.libero_tools,
        "dump_state",
        lambda primitives, state, log: dumped.append(primitives) or _record(),
    )

    evaluation = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object(), "sam3_client": object()},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "evaluation-memory"),
        mode="evaluation",
        state_output_dir=tmp_path / "evaluation",
    )
    exploration = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object(), "sam3_client": object()},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(
            tmp_path / "exploration-memory",
            memory_access="inbox_write",
            inbox_cell_tag="offline-cell",
        ),
        mode="exploration",
        attempts_per_session=3,
        state_output_dir=tmp_path / "exploration",
    )

    assert _tool_names(evaluation) == EVALUATION_TOOLS
    assert _tool_names(exploration) == EVALUATION_TOOLS | {"reset"}
    assert _readonly_names(evaluation) == COMMON_TOOLS | {
        "view_env_state",
        "view_camera_meta",
        "back_project",
        "probe_depth",
        "segment",
    }
    assert _readonly_names(exploration) == _readonly_names(evaluation)
    assert len(dumped) == 2
    assert all(
        instance.reset_calls == 1 for instance in fake_single_arm_primitives.instances
    )
    assert all(
        instance.recording_started for instance in fake_single_arm_primitives.instances
    )
    assert all(
        callable(instance.kwargs["check_cancelled"])
        for instance in fake_single_arm_primitives.instances
    )

    refused = exploration.execute_tool(
        "finish", {"status": "failure", "summary": "first attempt"}
    )
    assert refused.data["error"] == "finish refused"
    assert refused.data.get("_finish", False) is False

    exploration.get_env_state = lambda *, command, result, elapsed_s: ToolResult(
        data=dict(result)
    )
    assert (
        exploration.execute_tool("reset", {"reason": "new approach"}).data["attempt"]
        == 2
    )
    assert (
        exploration.execute_tool("reset", {"reason": "third approach"}).data["attempt"]
        == 3
    )
    allowed = exploration.execute_tool(
        "finish", {"status": "failure", "summary": "budget spent"}
    )
    assert allowed.data.get("_finish", False) is True


def test_initial_rgbd_frame_requires_matching_projection(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "episode-a"}):
        state.save("agentview_high.png", np.zeros((8, 12, 3), dtype=np.uint8))
        state.save("agentview.png", np.zeros((4, 6, 3), dtype=np.uint8))
        state.save("agentview_world.npz", np.ones((4, 6, 3)))
    robot = object.__new__(toolkit.LiberoToolkit)
    robot._state = state
    robot._tools = {}
    robot._skill_summaries = {}
    result = robot.initial_planner_observation(requested=True)
    assert result.data["image_size"] == [4, 6]
    assert result.data["observation"] == {
        "episode": "episode-a",
        "step": 0,
        "camera": "agentview",
        "resolution": "low",
    }
    assert "skill_guidance" not in result.data
    robot._tools["pull"] = LinearPullSkill.pull
    robot._tools["transfer"] = TransferSkill.transfer
    robot._skill_summaries.update(pull="Pull summary", transfer="Transfer summary")
    result = robot.initial_planner_observation(requested=True)
    assert "task instruction" in result.data["skill_guidance"]
    assert set(result.data["available_skills"]) == {
        "robo.pull",
        "robo.transfer",
    }


def test_depth_probe_pins_frame_and_loads_projection_once(tmp_path, monkeypatch):
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "episode-a"}):
        state.save("agentview_high.png", np.zeros((8, 12, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", np.ones((8, 12, 3)))
    loads = []
    load = state.load

    def capture_load(name, *, step):
        loads.append((name, step))
        return load(name, step=step)

    monkeypatch.setattr(state, "load", capture_load)
    robot = Toolkit(state=state, memory=None, dashboard_events=NullDashboardEventSink())
    tool = toolkit.libero_tools.probe_depth
    robot.add_tool(tool.with_handler(partial(tool, state=state)))
    ref = {
        "episode": "episode-a",
        "step": 0,
        "camera": "agentview",
        "resolution": "high",
    }
    args = {
        "observation": ref,
        "points": {"a": [1, 2], "bad": [100, 100]},
        "windows": {"b": [0, 8, 0, 12]},
    }
    result = robot.execute_tool("probe_depth", args)
    assert result.data["points"]["a"] == [1, 1, 1]
    assert "error" in result.data["points"]["bad"]
    assert result.data["windows"]["b"]["n_valid"] == 96
    assert result.data["windows"]["b"]["world_bounds_xyz"] == [[1, 1, 1], [1, 1, 1]]
    assert loads == [("agentview_world_high.npz", 0)]
    assert robot.execute_tool(
        "probe_depth", {**args, "observation": {**ref, "episode": "episode-b"}}
    ).is_error
    assert loads == [("agentview_world_high.npz", 0)]


def test_pinned_segment_does_not_fall_back_to_another_resolution(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={}):
        state.save("agentview_high.png", np.zeros((8, 12, 3), dtype=np.uint8))
        state.save("agentview.png", np.zeros((4, 6, 3), dtype=np.uint8))
        state.save("agentview_world.npz", np.ones((4, 6, 3)))
    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=object(),
        model=None,
        sam3_client=SimpleNamespace(
            segment=lambda *args, **kwargs: pytest.fail("Segmented another pixel grid")
        ),
        check_cancelled=lambda: None,
    )
    result = primitives.segment(state=state, step=0, point=[1, 2], resolution="high")
    assert result.data["error"] == "complete segment artifacts not found"


def test_pick_place_reports_the_open_gripper_and_targets_after_a_stall():
    pose = {"states": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.04, -0.04]}
    env = SimpleNamespace(
        terminated=False,
        truncated=False,
        step=lambda action: (pose, 0.0, False, False, {}),
    )
    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=env, model=None, sam3_client=None, check_cancelled=lambda: None
    )
    primitives.set_obs(pose)
    result = primitives.pick_place(
        step=0, pick_xyz=[0, 0, 0.03], place_xyz=[0.1, 0, 0.1], clearance_z=0.2
    )

    assert result.capture_observation
    assert result.data["status"] == "needs_continuation"
    assert result.data["phase"] == "descend"
    assert result.data["moves"][-1]["final_dist_m"] == pytest.approx(0.17)
    assert result.data["recovery"] == {
        "pick_xyz": [0, 0, 0.03],
        "place_xyz": [0.1, 0, 0.1],
        "clearance_z": pytest.approx(0.2),
        "target_yaw": None,
        "gripper_command": -1,
    }


@pytest.mark.parametrize("semantic", [False, True])
def test_push_executes_closed_loop_strokes_and_rejects_stale_frames(tmp_path, semantic):
    state = EnvState(tmp_path)
    rows, cols = np.indices((24, 24))
    mask = (cols >= 6) & (cols <= 12) & (rows >= 8) & (rows <= 14)
    z_map = np.where(mask, 0.8, 0.78)
    world = np.stack((0.2 + cols * 0.01, 0.1 + rows * 0.01, z_map), axis=2)

    def record_frame(step_mask):
        with state.record_step(
            state={
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_eef_pos": [0.2, 0.2, 1.0],
            },
            extras={"episode_id": "push"},
        ):
            state.save("agentview.png", np.zeros((24, 24, 3), dtype=np.uint8))
            state.save("agentview_world.npz", world)

    record_frame(mask)
    moved_calls = []

    class FakeEnv:
        terminated = False
        truncated = False

        def raw_obs(self):
            return {
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_eef_pos": [0.2, 0.2, 1.0],
            }

        def render_camera(self, *a, **kw):
            return np.zeros((24, 24, 3), dtype=np.uint8)

    env = FakeEnv()
    sam3 = SimpleNamespace(segment=lambda *a, **kw: Sam3Result(found=True, mask=mask))
    grounder = (
        SimpleNamespace(
            ground=lambda img, q: MolmoResult(
                found=True,
                point_xy=(9, 11) if "plate" in q else (20, 11),
                image_size=(24, 24),
            )
        )
        if semantic
        else None
    )
    robot = Toolkit(state=state, memory=None, dashboard_events=NullDashboardEventSink())
    robot.get_env_state = lambda **kwargs: ToolResult(data=dict(kwargs["result"]))
    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=env, model=None, sam3_client=sam3, check_cancelled=robot.raise_if_cancelled
    )
    primitives.set_gripper = lambda **kw: ToolResult(data={})
    primitives.move_pose = lambda **kw: (
        moved_calls.append(("move_pose", kw["xyz"]))
        or ToolResult(data={"final_dist_m": 0.0, "final_eef_pos": kw["xyz"]})
    )

    def fake_move_to(**kw):
        moved_calls.append(("move_to", kw["xyz"]))
        if kw["xyz"][2] < 0.85 and kw["xyz"][0] > 0.29:
            env.terminated = True
        return ToolResult(
            data={
                "final_dist_m": 0.0,
                "final_eef_pos": kw["xyz"],
                "stalled": False,
                "terminated": env.terminated,
                "truncated": False,
            }
        )

    primitives.move_to = fake_move_to

    binding = bind_push(
        SkillContext(state, primitives, sam3, grounder, robot.raise_if_cancelled)
    )
    assert not binding.tool.readonly
    robot.add_tool(binding.tool)

    obs = {"episode": "push", "step": 0, "camera": "agentview", "resolution": "low"}
    assert robot.execute_tool(
        "push",
        {
            "observation": {**obs, "step": 1},
            "body_point": [11, 9],
            "goal_point": [11, 20],
        },
    ).is_error

    args = (
        {"observation": obs, "body": "plate", "goal": "stove"}
        if semantic
        else {"observation": obs, "body_point": [11, 9], "goal_point": [11, 20]}
    )
    result = robot.execute_tool("push", args)
    assert not result.is_error
    assert result.data["status"] == "succeeded"
    assert result.data["terminated"] is True
    assert result.data["body_xyz"] == [0.29, 0.21, 0.8]
    assert moved_calls[-1][0] == "move_to"
    # Pushed in +x direction toward goal.
    assert moved_calls[-1][1][0] > 0.29

    # Reject a body_point that segments only a flat tabletop without height relief.
    flat_state = EnvState(tmp_path / "flat")
    flat_world = np.stack(
        (0.2 + cols * 0.01, 0.1 + rows * 0.01, np.full((24, 24), 0.78)), axis=2
    )
    with flat_state.record_step(
        state={
            "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
            "robot0_eef_pos": [0.2, 0.2, 1.0],
        },
        extras={"episode_id": "flat"},
    ):
        flat_state.save("agentview.png", np.zeros((24, 24, 3), dtype=np.uint8))
        flat_state.save("agentview_world.npz", flat_world)
    flat_robot = Toolkit(
        state=flat_state, memory=None, dashboard_events=NullDashboardEventSink()
    )
    flat_moves = []
    flat_prims = toolkit.libero_tools.LiberoPrimitives(
        env=FakeEnv(),
        model=None,
        sam3_client=sam3,
        check_cancelled=flat_robot.raise_if_cancelled,
    )
    flat_prims.move_to = lambda **kw: flat_moves.append(kw) or ToolResult(data={})
    flat_robot.add_tool(
        bind_push(
            SkillContext(
                flat_state, flat_prims, sam3, None, flat_robot.raise_if_cancelled
            )
        ).tool
    )
    flat_res = flat_robot.execute_tool(
        "push",
        {
            "observation": {
                "episode": "flat",
                "step": 0,
                "camera": "agentview",
                "resolution": "low",
            },
            "body_point": [11, 9],
            "goal_point": [11, 20],
        },
    )
    assert flat_res.data["phase"] == "localize"
    assert "flat support surface" in flat_res.data["error"]
    assert flat_moves == []


def test_push_picks_tangential_escape_when_rear_corridor_is_blocked(tmp_path):
    from robots.libero.skills.push.skill import _plan_stroke

    rows, cols = np.mgrid[-80:81, -80:81] * 0.003
    world = np.stack((cols, rows, np.full_like(rows, 0.80)), axis=-1)
    # Body centered at (0, 0), goal at (+0.15, 0) -> rear is (-x).
    body_mask = (cols**2 + rows**2) <= 0.03**2
    world[body_mask, 2] = 0.82
    # Tall cabinet blocks the entire -x rear side.
    cabinet = cols < -0.04
    world[cabinet, 2] = 1.05

    body_info = {
        "mask": body_mask,
        "samples": world[body_mask],
        "body_xyz": np.array([0.0, 0.0, 0.82]),
        "rim_z": 0.82,
        "table_z": 0.80,
    }
    _, _, _, dir_xy, _, overlap, is_escape = _plan_stroke(
        world, body_mask, body_info, np.array([0.15, 0.0, 0.80]), [1.0, 0.0, 0.0, 0.0]
    )
    assert is_escape is True
    assert overlap == 0
    assert abs(dir_xy[1]) > 0.8


def test_push_prefers_clear_forward_rear_over_blocked_escape():
    from robots.libero.skills.push.skill import _plan_stroke

    rows, cols = np.mgrid[-80:81, -80:81] * 0.003
    world = np.stack((cols, rows, np.full_like(rows, 0.80)), axis=-1)
    body_mask = (cols**2 + rows**2) <= 0.03**2
    world[body_mask, 2] = 0.82
    # Small raised bump grazing the rear (-x) palm lightly (< 40 corridor points),
    # while forward tangential sides (+y / -y) are heavily blocked.
    rear_bump = (cols >= -0.051) & (cols <= -0.048) & (abs(rows) <= 0.003)
    world[rear_bump, 2] = 0.90
    side_walls = (abs(rows) > 0.05) & (abs(cols) < 0.08)
    world[side_walls, 2] = 0.95

    body_info = {
        "mask": body_mask,
        "samples": world[body_mask],
        "body_xyz": np.array([0.0, 0.0, 0.82]),
        "rim_z": 0.82,
        "table_z": 0.80,
    }
    _, _, _, dir_xy, _, overlap, is_escape = _plan_stroke(
        world, body_mask, body_info, np.array([0.15, 0.0, 0.80]), [1.0, 0.0, 0.0, 0.0]
    )
    assert is_escape is False
    assert overlap < 40
    assert dir_xy[0] > 0.8


def test_push_refresh_rejects_elevated_arm_mask(tmp_path):
    from robots.libero.skills.push.skill import _refresh_body
    from robots.libero.skills.registry import SkillContext

    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "push-refresh"}):
        state.save("agentview.png", np.zeros((16, 16, 3), dtype=np.uint8))

    arm_world = np.full((16, 16, 3), np.array([0.1, 0.1, 1.14]), dtype=float)
    arm_mask = np.zeros((16, 16), dtype=bool)
    arm_mask[4:12, 4:12] = True  # area 64 matches init_area

    env = SimpleNamespace(
        render_camera=lambda *a, **kw: np.zeros((16, 16, 3), np.uint8)
    )
    cal = {
        "extrinsic_cam2world": np.eye(4).tolist(),
        "intrinsic_K": [[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]],
    }
    primitives = SimpleNamespace(
        env=env, camera_world_map=lambda *a, **kw: (arm_world, cal)
    )
    sam3 = SimpleNamespace(
        segment=lambda *a, **kw: Sam3Result(found=True, mask=arm_mask, score=0.9)
    )
    ctx = SkillContext(
        state=state,
        primitives=primitives,
        sam3_client=sam3,
        grounder=None,
        check_cancelled=lambda: None,
    )
    obs = {
        "episode": "push-refresh",
        "step": 0,
        "camera": "agentview",
        "resolution": "low",
    }
    from components.tools.rgbd.observation import RGBDFrameRef

    ref = RGBDFrameRef(**obs)
    assert (
        _refresh_body(
            ctx,
            ref,
            16,
            np.array([0.0, 0.0, 0.91]),
            np.array([0.0, 0.1, 0.91]),
            [8, 8],
            None,
            64,
            0.90,
            0.92,
        )
        is None
    )


@pytest.mark.parametrize("text_found", [False, True])
def test_segment_falls_back_to_confirmed_pixel_on_same_frame(tmp_path, text_found):
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "segment"}):
        state.save("agentview.png", np.zeros((8, 8, 3), dtype=np.uint8))
        state.save("agentview_world.npz", np.full((8, 8, 3), 0.2))
    image = state.load_bytes("agentview.png", step=0)
    calls = []

    def segment(data, *, text_prompt, point, min_score):
        assert data == image
        assert min_score == 0.2
        calls.append((text_prompt, point))
        found = text_found or point is not None
        return Sam3Result(
            found=found, score=0.8 if found else 0.05, mask=np.ones((8, 8), bool)
        )

    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=SimpleNamespace(),
        model=None,
        sam3_client=SimpleNamespace(segment=segment),
        check_cancelled=lambda: None,
    )
    result = primitives.segment(
        prompt="reference", fallback_point=[2, 3], step=0, state=state
    ).data
    assert result["found"]
    assert result["world_xyz"] == [0.2, 0.2, 0.2]
    artifact = state.load(result["segment_artifact"], step=0)
    if text_found:
        assert calls == [("reference", None)]
        assert "fallback_point" not in result
        assert artifact["mode"] == "text"
    else:
        assert calls == [("reference", None), (None, [2, 3])]
        assert result["fallback_point"] == [2, 3]
        assert result["rejected_text"] == {"prompt": "reference", "score": 0.05}
        assert artifact["mode"] == "point"
        assert artifact["point"] == [2, 3]
        assert "prompt" not in artifact


@pytest.mark.parametrize(
    ("object_height", "grasp_height"), [(0.018, 0.009), (0.079, 0.054)]
)
def test_top_grasp_respects_the_local_support(tmp_path, object_height, grasp_height):
    state = EnvState(tmp_path)
    rows, cols = np.indices((48, 48))
    mask = (rows >= 10) & (rows < 38) & (cols >= 12) & (cols < 36)
    support_z = 0.17
    world = np.stack((cols * 0.002, rows * 0.002, support_z + mask * object_height), -1)
    with state.record_step(state={}):
        state.save("agentview_high.png", np.zeros((48, 48, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)
    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=object(),
        model=None,
        sam3_client=SimpleNamespace(
            segment=lambda *args, **kwargs: Sam3Result(found=True, mask=mask, score=1.0)
        ),
        check_cancelled=lambda: None,
    )

    result = primitives.segment(
        state=state, step=0, point=[24, 24], resolution="high", measure="top_grasp"
    )
    assert result.data["measurement"]["xyz"] == pytest.approx(
        [0.047, 0.047, support_z + grasp_height]
    )


def test_top_grasp_ignores_the_object_top_outside_a_partial_mask():
    rows, cols = np.mgrid[-60:61, -60:61] * 0.001
    object_top = (abs(rows) <= 0.022) & (abs(cols) <= 0.030)
    mask = (abs(rows) <= 0.019) & (abs(cols) <= 0.027)
    world = np.stack((cols, rows, 0.018 * object_top), axis=-1)

    grasp = toolkit.libero_tools._mask_to_world(mask, world, measure="top_grasp")[
        "measurement"
    ]
    assert grasp["support_z"] == pytest.approx(0.0)
    assert grasp["xyz"][2] == pytest.approx(0.009)


@pytest.mark.parametrize("side", [-1, 1])
def test_adaptive_grasp_turns_away_from_a_raised_neighbor(side):
    rows, cols = np.mgrid[-100:101, -100:101] * 0.0015
    mask = (abs(cols) < 0.04) & (abs(rows) < 0.02)
    neighbor = (cols - side * 0.045) ** 2 + (rows - 0.085) ** 2 < 0.02**2
    height = 0.018 * mask + 0.11 * neighbor
    world = np.stack((cols, rows, height), axis=-1)
    arguments = {"measure": "adaptive_grasp", "approach_quat": [1.0, 0.0, 0.0, 0.0]}

    grasp = toolkit.libero_tools._mask_to_world(mask, world, **arguments)["measurement"]
    assert 0 < side * grasp["yaw"] <= np.pi / 4
    world[neighbor, 2] = 0.0
    clear = toolkit.libero_tools._mask_to_world(mask, world, **arguments)["measurement"]
    assert "yaw" not in clear


def test_transfer_measures_hollow_rim_and_flat_support():
    grid = np.linspace(-0.06, 0.06, 61)
    x, y = np.meshgrid(grid, grid)
    radius = np.hypot(x, y)
    flat = np.full_like(x, 0.9)
    world = np.stack((x, y + 0.2, flat), axis=-1)
    mask = radius < 0.055
    world[mask, 2] = 0.92
    world[mask & (radius >= 0.045), 2] = 0.955
    grasp = toolkit.libero_tools._mask_to_world(
        mask, world, measure="adaptive_grasp", approach_xyz=[0.0, 0.0, 1.1]
    )["measurement"]
    assert grasp["xyz"][1] < 0.17
    assert grasp["xyz"][2] == pytest.approx(0.94)
    assert grasp["center_xy"] == pytest.approx([0.0, 0.2])
    assert grasp["yaw"] == pytest.approx(0.0, abs=0.04)
    world[..., 2] = 0.915
    surface = toolkit.libero_tools._mask_to_world(
        mask, world, measure="support_surface"
    )["measurement"]
    assert surface["xyz"] == pytest.approx([0.0, 0.2, 0.915])
    world[..., 2] += x
    surface = toolkit.libero_tools._mask_to_world(
        mask, world, measure="support_surface"
    )["measurement"]
    assert "error" in surface


def test_transfer_rejections_preserve_the_observation_step(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={}, extras={"episode_id": "episode-a"}):
        state.save("agentview.png", np.zeros((4, 6, 3), dtype=np.uint8))
        state.save("agentview_world.npz", np.ones((4, 6, 3)))
    robot = object.__new__(toolkit.LiberoToolkit)
    Toolkit.__init__(
        robot, state=state, memory=None, dashboard_events=NullDashboardEventSink()
    )
    robot._skill_summaries = {}
    robot._primitives = SimpleNamespace(
        env=SimpleNamespace(terminated=False, truncated=False),
        segment=lambda **_: ToolResult(data={"error": "No reliable mask"}),
    )
    skill = TransferSkill(
        state=state,
        primitives=robot._primitives,
        sam3_client=object(),
        grounder=None,
        check_cancelled=robot.raise_if_cancelled,
    )
    robot.add_tool(skill.transfer)
    robot.get_env_state = lambda **_: pytest.fail("Captured without moving")
    observation = robot.initial_planner_observation(requested=True).data["observation"]
    args = {"observation": observation, "destination": "basket"}
    missing_pixel = robot.execute_tool("transfer", {**args, "target": "the carton"})
    assert "target_point" in missing_pixel.data["error"]
    assert state.latest_step == 0
    args["target_point"] = [1, 2]

    rejected = robot.execute_tool("transfer", args)
    assert rejected.data["phase"] == "localize"
    assert state.latest_step == 0
    args["observation"] = {**observation, "episode": "previous-episode"}
    stale = robot.execute_tool("transfer", args)
    assert "stale" in stale.data["error"]
    assert state.latest_step == 0


@pytest.mark.parametrize("ambiguous", [False, True])
@pytest.mark.parametrize("relation", ["in", "on"])
def test_semantic_transfer_requires_same_frame_identity(tmp_path, ambiguous, relation):
    state = EnvState(tmp_path)
    rows, cols = np.indices((96, 96))
    target = (rows >= 12) & (rows < 28) & (cols >= 12) & (cols < 28)
    receiver = (rows >= 55) & (rows < 85) & (cols >= 55) & (cols < 85)
    world = np.stack(
        (cols * 0.004, rows * 0.004, 0.1 + target * 0.018 + receiver * 0.09), -1
    )
    with state.record_step(
        state={"object_names": ["container_1"]}, extras={"episode_id": "episode-a"}
    ):
        state.save("agentview_high.png", np.zeros((96, 96, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)
    robot = object.__new__(toolkit.LiberoToolkit)
    Toolkit.__init__(
        robot, state=state, memory=None, dashboard_events=NullDashboardEventSink()
    )
    args = {
        "observation": {
            "episode": "episode-a",
            "step": 0,
            "camera": "agentview",
            "resolution": "high",
        },
        "target": "carton next to the cup",
        "destination": "woven container by the wall",
        "relation": relation,
    }
    calls = []

    def segment(image, *, text_prompt, point):
        if point is None:
            assert text_prompt in {args["target"], "container"}
        is_target = text_prompt == args["target"] or point == [20, 20]
        return Sam3Result(found=True, mask=target if is_target else receiver)

    def ground(image, query):
        if query == args["target"]:
            xy = (38, 22) if ambiguous else (20, 20)
        else:
            xy = (70, 70)
        return MolmoResult(found=True, point_xy=xy, image_size=(96, 96))

    def pick_place(**kwargs):
        calls.append(kwargs)
        return ToolResult(data={"terminated": True})

    sam3 = SimpleNamespace(segment=segment)
    robot._primitives = toolkit.libero_tools.LiberoPrimitives(
        env=SimpleNamespace(terminated=False, truncated=False),
        model=None,
        sam3_client=sam3,
        check_cancelled=robot.raise_if_cancelled,
    )
    robot._primitives.pick_place = pick_place
    skill = TransferSkill(
        state=state,
        primitives=robot._primitives,
        sam3_client=sam3,
        grounder=SimpleNamespace(ground=ground),
        check_cancelled=robot.raise_if_cancelled,
    )
    robot.add_tool(skill.transfer)
    robot.get_env_state = lambda **kwargs: ToolResult(data=dict(kwargs["result"]))

    result = robot.execute_tool("transfer", args)
    if ambiguous:
        assert calls == []
        assert state.latest_step == 0
        assert result.data["status"] == "needs_confirmation"
        assert len(result.data["evidence"]["target"]["candidates"]) == 2
        assert result.data["candidate_artifact"] in state.get(0).artifacts
        assert result.images
        confirmation = {"target_point": [20, 20], "destination_point": [70, 70]}
        wrong_episode = {**args["observation"], "episode": "previous-episode"}
        assert robot.execute_tool(
            "transfer", {**args, **confirmation, "observation": wrong_episode}
        ).is_error
        confirmed = {key: value for key, value in args.items() if key != "target"}
        result = robot.execute_tool("transfer", {**confirmed, **confirmation})
    assert len(calls) == 1
    assert calls[0]["pick_xyz"] == pytest.approx([0.078, 0.078, 0.109])
    expected_z = 0.225 if relation == "in" else 0.211
    assert calls[0]["place_xyz"] == pytest.approx([0.278, 0.278, expected_z])


def test_transfer_molmo_point_fallback_when_sam3_text_fails(tmp_path):
    state = EnvState(tmp_path)
    rows, cols = np.indices((96, 96))
    target = (rows >= 12) & (rows < 28) & (cols >= 12) & (cols < 28)
    receiver = (rows >= 55) & (rows < 85) & (cols >= 55) & (cols < 85)
    world = np.stack(
        (cols * 0.004, rows * 0.004, 0.1 + target * 0.018 + receiver * 0.09), -1
    )
    with state.record_step(
        state={"object_names": ["container_1"]}, extras={"episode_id": "ep-fallback"}
    ):
        state.save("agentview_high.png", np.zeros((96, 96, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)
    robot = object.__new__(toolkit.LiberoToolkit)
    Toolkit.__init__(
        robot, state=state, memory=None, dashboard_events=NullDashboardEventSink()
    )

    def segment(_image, *, text_prompt=None, point=None, **_kwargs):
        if text_prompt == "carton next to the cup":
            return Sam3Result(found=False)
        if point == [20, 20]:
            return Sam3Result(found=True, mask=target, score=0.8)
        return Sam3Result(found=True, mask=receiver, score=0.9)

    def ground(_image, prompt):
        xy = (20, 20) if prompt == "carton next to the cup" else (70, 70)
        return MolmoResult(found=True, point_xy=xy, image_size=(96, 96))

    calls = []

    def pick_place(**kwargs):
        calls.append(kwargs)
        return ToolResult(data={"terminated": True})

    sam3 = SimpleNamespace(segment=segment)
    robot._primitives = toolkit.libero_tools.LiberoPrimitives(
        env=SimpleNamespace(terminated=False, truncated=False),
        model=None,
        sam3_client=sam3,
        check_cancelled=robot.raise_if_cancelled,
    )
    robot._primitives.pick_place = pick_place
    skill = TransferSkill(
        state=state,
        primitives=robot._primitives,
        sam3_client=sam3,
        grounder=SimpleNamespace(ground=ground),
        check_cancelled=robot.raise_if_cancelled,
    )
    robot.add_tool(skill.transfer)
    robot.get_env_state = lambda **kwargs: ToolResult(data=dict(kwargs["result"]))

    result = robot.execute_tool(
        "transfer",
        {
            "observation": {
                "episode": "ep-fallback",
                "step": 0,
                "camera": "agentview",
                "resolution": "high",
            },
            "target": "carton next to the cup",
            "destination": "woven container by the wall",
            "relation": "in",
        },
    )
    assert len(calls) == 1
    assert result.data["evidence"]["target"]["candidates"][0]["source"] == "molmo_point"


def test_transfer_horizontal_entry_when_overhead_ceiling_present(tmp_path):
    state = EnvState(tmp_path)
    rows, cols = np.indices((96, 96))
    target = (rows >= 12) & (rows < 28) & (cols >= 12) & (cols < 28)
    receiver = (rows >= 55) & (rows < 85) & (cols >= 55) & (cols < 85)
    world = np.stack(
        (cols * 0.004, rows * 0.004, 0.1 + target * 0.018 + receiver * 0.09), -1
    )
    # Place oblique-view overhead shelf >= 20 points above receiver (0.278, 0.278, 0.225)
    shelf = (rows >= 40) & (rows < 48) & (cols >= 64) & (cols < 72)
    sx, sy = np.meshgrid(np.linspace(0.258, 0.298, 8), np.linspace(0.258, 0.298, 8))
    world[shelf] = np.stack((sx, sy, np.full_like(sx, 0.35)), axis=-1).reshape(-1, 3)
    with state.record_step(
        state={"object_names": ["container_1"]}, extras={"episode_id": "ep-ceil"}
    ):
        state.save("agentview_high.png", np.zeros((96, 96, 3), dtype=np.uint8))
        state.save("agentview_world_high.npz", world)
    robot = object.__new__(toolkit.LiberoToolkit)
    Toolkit.__init__(
        robot, state=state, memory=None, dashboard_events=NullDashboardEventSink()
    )

    eef = np.array([0.078, 0.078, 0.35], dtype=float)
    grip_state = {"val": 0.08}
    moved = []

    def move_to(*, xyz, gripper=-1.0, **_kwargs):
        moved.append((list(xyz), gripper))
        eef[:] = xyz
        return ToolResult(
            data={
                "final_eef_pos": list(xyz),
                "final_dist_m": 0.001,
                "terminated": False,
            }
        )

    def set_gripper(*, gripper=-1.0, **_kwargs):
        grip_state["val"] = 0.03 if gripper > 0 else 0.08
        return ToolResult(data={})

    env = SimpleNamespace(
        terminated=False,
        truncated=False,
        raw_obs=lambda: {
            "robot0_eef_pos": eef.tolist(),
            "robot0_gripper_qpos": [grip_state["val"] / 2, -grip_state["val"] / 2],
        },
    )
    sam3 = SimpleNamespace(
        segment=lambda _img, *, point=None, **_kw: Sam3Result(
            found=True,
            mask=target if point == [20, 20] else receiver,
            score=0.9,
        )
    )
    robot._primitives = toolkit.libero_tools.LiberoPrimitives(
        env=env, model=None, sam3_client=sam3, check_cancelled=robot.raise_if_cancelled
    )
    real_pick_place = robot._primitives.pick_place

    def checked_pick_place(**kw):
        assert kw.get("horizontal_entry") is not None
        return real_pick_place(**kw)

    robot._primitives.pick_place = checked_pick_place
    robot._primitives.move_to = move_to
    robot._primitives.set_gripper = set_gripper
    robot._primitives.release = lambda **_kw: set_gripper(gripper=-1.0)
    skill = TransferSkill(
        state=state,
        primitives=robot._primitives,
        sam3_client=sam3,
        grounder=None,
        check_cancelled=robot.raise_if_cancelled,
    )
    robot.add_tool(skill.transfer)
    robot.get_env_state = lambda **kwargs: ToolResult(data=dict(kwargs["result"]))

    result = robot.execute_tool(
        "transfer",
        {
            "observation": {
                "episode": "ep-ceil",
                "step": 0,
                "camera": "agentview",
                "resolution": "high",
            },
            "target_point": [20, 20],
            "destination_point": [70, 70],
            "destination": "drawer",
            "relation": "in",
        },
    )
    assert result.data.get("horizontal_entry") is True
    phases = [m["phase"] for m in result.data["moves"]]
    assert "lower" in phases and "insert" in phases


def test_parallel_segments_preserve_artifacts_without_capturing_state(
    tmp_path, monkeypatch
):
    state = EnvState(tmp_path / "state")
    with state.record_step(state={}):
        state.save("agentview.png", np.zeros((4, 4, 3), dtype=np.uint8))
        state.save("agentview_world.npz", np.ones((4, 4, 3)))
    calls = 4
    inference_barrier = threading.Barrier(calls, timeout=5)
    projection_barrier = threading.Barrier(calls, timeout=5)
    project = toolkit.libero_tools._mask_to_world

    def project_together(mask, world_map, *, measure=None):
        projection_barrier.wait()
        return project(mask, world_map, measure=measure)

    monkeypatch.setattr(toolkit.libero_tools, "_mask_to_world", project_together)

    def segment(image, **kwargs):
        # Every inference must enter before any returns: segment stays readonly.
        inference_barrier.wait()
        return Sam3Result(found=True, mask=np.ones((4, 4), dtype=bool), score=1.0)

    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=object(),
        model=object(),
        sam3_client=SimpleNamespace(segment=segment),
        check_cancelled=lambda: None,
    )
    robot_toolkit = Toolkit(
        dashboard_events=NullDashboardEventSink(),
        state=state,
        memory=MemoryManager(tmp_path / "memory"),
    )
    definition = primitives.segment
    robot_toolkit.add_tool(definition.with_handler(partial(definition, state=state)))
    captured = []

    def capture(**kwargs):
        captured.append(kwargs)
        return ToolResult(data={})

    robot_toolkit.get_env_state = capture
    prompts = [f"object {index}" for index in range(calls)]
    with ThreadPoolExecutor(max_workers=calls) as pool:
        results = list(
            pool.map(
                lambda prompt: robot_toolkit.execute_tool(
                    "segment", {"prompt": prompt}
                ),
                prompts,
            )
        )

    assert captured == []
    assert len(state.records()) == 1
    assert all(not result.is_error for result in results)
    assert {result.data["segment_artifact"] for result in results} == {
        f"segment_{index:02d}.json" for index in range(calls)
    }
    for prompt, result in zip(prompts, results):
        artifact = state.load(result.data["segment_artifact"], step=0)
        assert artifact["prompt"] == prompt
        assert artifact["source_step"] == 0
        assert result.images == [
            state.load_bytes(result.data["overlay_artifact"], step=0)
        ]

    # A failed JSON write must not release an index for another call to reuse.
    monkeypatch.setattr(toolkit.libero_tools, "_mask_to_world", project)
    primitives._sam3_client.segment = lambda *args, **kwargs: Sam3Result(
        found=True, mask=np.ones((4, 4), dtype=bool), score=1.0
    )
    save = state.save

    def fail_segment_save(name, value, **kwargs):
        if name == f"segment_{calls:02d}.json":
            return None
        return save(name, value, **kwargs)

    monkeypatch.setattr(state, "save", fail_segment_save)
    failed = robot_toolkit.execute_tool("segment", {"prompt": "failed"})
    assert failed.data["code"] == "segment_artifact_save_failed"
    result = robot_toolkit.execute_tool("segment", {"prompt": "next"})
    assert result.data["segment_artifact"] == f"segment_{calls + 1:02d}.json"
    assert state.load(result.data["segment_artifact"], step=0)["prompt"] == "next"


def test_push_forward_obstacles_scales_with_body_width():
    from robots.libero.skills.push.skill import _forward_obstacles

    scene = np.array([[0.12, 0.05, 0.90]], dtype=float)
    narrow = _forward_obstacles(
        scene,
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.30, 0.0]),
        0.03,
        0.03,
        0.20,
        0.82,
        1.20,
    )
    wide = _forward_obstacles(
        scene,
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.30, 0.0]),
        0.03,
        0.08,
        0.20,
        0.82,
        1.20,
    )
    assert narrow == 0
    assert wide == 1


def test_measure_transfer_pose_allows_narrow_bottle_neck():
    from robots.libero.tools import _measure_transfer_pose

    gx, gy = np.meshgrid(np.linspace(-0.006, 0.006, 8), np.linspace(-0.006, 0.006, 8))
    pts = np.stack((gx.ravel(), gy.ravel(), np.full(64, 1.35)), axis=-1)
    measured = _measure_transfer_pose(pts, "top_grasp", support_z=0.90)
    assert "xyz" in measured
    assert measured["span_xy_m"][0] >= 0.008


def test_measure_transfer_pose_avoids_obstructed_rim_sector():
    from robots.libero.tools import _measure_transfer_pose

    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rim = np.stack(
        (0.06 * np.cos(angles), 0.06 * np.sin(angles), np.full_like(angles, 0.95)),
        axis=-1,
    )
    ri, rj = np.meshgrid(np.linspace(-0.01, 0.01, 6), np.linspace(-0.01, 0.01, 6))
    interior = np.stack((ri.ravel(), rj.ravel(), np.full(36, 0.91)), axis=-1)
    pts = np.concatenate((rim, interior), axis=0)

    # Simulate an overhanging open drawer blocking +x / -y side of the rim (z=1.08).
    gx, gy = np.meshgrid(np.linspace(0.03, 0.14, 24), np.linspace(-0.06, 0.06, 24))
    world_map = np.stack((gx, gy, np.full_like(gx, 1.08)), axis=-1)

    measured = _measure_transfer_pose(
        pts,
        "adaptive_grasp",
        support_z=0.90,
        approach_xyz=[0.20, 0.0, 1.15],
        world_map=world_map,
    )
    assert "xyz" in measured
    # Despite approach_xyz on +x, chosen rim contact must stay away from the +x obstacle.
    assert measured["xyz"][0] < 0.01


def test_measure_transfer_pose_emits_tilt_away_only_when_rim_has_overlap():
    from robots.libero.tools import _measure_transfer_pose

    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rim = np.stack(
        (0.06 * np.cos(angles), 0.06 * np.sin(angles), np.full_like(angles, 0.95)),
        axis=-1,
    )
    ri, rj = np.meshgrid(np.linspace(-0.01, 0.01, 6), np.linspace(-0.01, 0.01, 6))
    interior = np.stack((ri.ravel(), rj.ravel(), np.full(36, 0.91)), axis=-1)
    pts = np.concatenate((rim, interior), axis=0)

    # Clear map -> no tilt_away_xy emitted.
    clear_map = np.zeros((10, 10, 3), dtype=float)
    clear_res = _measure_transfer_pose(
        pts,
        "adaptive_grasp",
        support_z=0.90,
        approach_xyz=[0.0, 0.20, 1.15],
        world_map=clear_map,
    )
    assert "tilt_away_xy" not in clear_res

    # Ring of raised obstacles at -y spanning all sectors' open-jaw envelope -> tilt_away_xy emitted (+y).
    gx, gy = np.meshgrid(np.linspace(-0.15, 0.15, 30), np.linspace(-0.04, 0.01, 10))
    obs_map = np.stack((gx, gy, np.full_like(gx, 1.08)), axis=-1)
    obs_res = _measure_transfer_pose(
        pts,
        "adaptive_grasp",
        support_z=0.90,
        approach_xyz=[0.0, 0.20, 1.15],
        world_map=obs_map,
    )
    assert "tilt_away_xy" in obs_res
    assert obs_res["tilt_away_xy"][1] > 0.5
    assert obs_res["xyz"][2] < clear_res["xyz"][2]
    assert obs_res["xyz"][2] > 0.90 + 0.006


def test_prefer_text_over_occluded_point_disambiguates_foreground_occluder():
    from robots.libero.skills.transfer.skill import _prefer_text_over_occluded_point

    text_ok = ToolResult(
        data={
            "score": 0.86,
            "box": [512.0, 531.0, 600.0, 640.0],
            "world_xyz": [-0.092, 0.031, 0.931],
            "measurement": {"xyz": [-0.052, 0.053, 0.936]},
        }
    )
    occluder_pt = ToolResult(
        data={
            "score": 0.88,
            "world_xyz": [0.050, 0.022, 1.096],
            "measurement": {"xyz": [0.044, 0.017, 1.073]},
        }
    )
    # 1. Foreground occlusion: click inside text box, >0.08 m apart in 3D -> prefer text.
    assert _prefer_text_over_occluded_point([575, 550], occluder_pt, text_ok) is True

    # 2. Multi-instance safety: click on another object outside text box -> keep point.
    assert _prefer_text_over_occluded_point([575, 200], occluder_pt, text_ok) is False

    # 3. Same object agreement: <=0.08 m apart in 3D -> keep point.
    same_obj_pt = ToolResult(
        data={
            "score": 0.89,
            "world_xyz": [-0.090, 0.032, 0.932],
            "measurement": {"xyz": [-0.052, 0.052, 0.936]},
        }
    )
    assert _prefer_text_over_occluded_point([600, 550], same_obj_pt, text_ok) is False

    # 4. Failed point mask rescued when text mask is valid and contains target_point.
    failed_pt = ToolResult(data={"error": "No mask"})
    assert _prefer_text_over_occluded_point([575, 550], failed_pt, text_ok) is True
    # 5. Overhang mask leakage: matching world_xyz median, but leaked measurement z > 0.04 m apart.
    leaked_pt = ToolResult(
        data={
            "score": 0.46,
            "world_xyz": [-0.091, 0.030, 0.929],
            "measurement": {"xyz": [0.050, 0.021, 1.072]},
        }
    )
    assert _prefer_text_over_occluded_point([585, 556], leaked_pt, text_ok) is True
    # 6. Verbose descriptive text phrase at min_score (0.219 >= 0.20) still rescues occluded point.
    verbose_text = ToolResult(
        data={
            "score": 0.219,
            "box": [514.0, 530.0, 600.0, 641.0],
            "world_xyz": [-0.092, 0.031, 0.930],
            "measurement": {"xyz": [-0.052, 0.053, 0.927]},
        }
    )
    assert (
        _prefer_text_over_occluded_point([552, 566], occluder_pt, verbose_text) is True
    )


def test_pick_place_slides_out_from_under_overhang_before_lifting():
    from robots.libero.primitives import PANDA_SPEC

    eef = np.array([-0.15, 0.0, 1.24], dtype=float)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    grip = {"val": 0.08}

    def pose():
        return {
            "states": [*eef.tolist(), 0.0, 0.0, 0.0, grip["val"] / 2, -grip["val"] / 2],
            "robot0_eef_pos": eef.tolist(),
            "robot0_eef_quat": quat.tolist(),
            "robot0_gripper_qpos": [grip["val"] / 2, -grip["val"] / 2],
        }

    env = SimpleNamespace(terminated=False, truncated=False, raw_obs=pose)
    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=env, model=None, sam3_client=None, check_cancelled=lambda: None
    )
    primitives.set_obs(pose())

    moved: list[tuple[list[float], float]] = []

    def fake_move_pose(*, xyz, target_quat, gripper=-1.0, **_kw):
        eef[:] = xyz
        quat[:] = target_quat
        primitives.set_obs(pose())
        moved.append((list(xyz), gripper))
        return ToolResult(data={"final_eef_pos": list(xyz), "final_dist_m": 0.001})

    def fake_move_to(xyz, *, gripper=-1.0, **_kw):
        eef[:] = xyz
        primitives.set_obs(pose())
        moved.append((list(xyz), gripper))
        return ToolResult(
            data={
                "final_eef_pos": list(xyz),
                "final_dist_m": 0.001,
                "final_yaw_error_rad": 0.0,
            }
        )

    def fake_set_gripper(*, gripper=-1.0, **_kw):
        grip["val"] = 0.008 if gripper > 0 else 0.08
        primitives.set_obs(pose())
        return ToolResult(data={})

    primitives.move_pose = fake_move_pose
    primitives.move_to = fake_move_to
    primitives.set_gripper = fake_set_gripper
    primitives.release = lambda **_kw: fake_set_gripper(gripper=-1.0)

    res = primitives.pick_place(
        step=0,
        pick_xyz=[-0.05, 0.05, 0.93],
        place_xyz=[0.05, -0.07, 1.16],
        clearance_z=1.24,
        target_yaw=-0.9,
        min_aperture_m=0.0022,
        tilt_away_xy=[0.0, 1.0],
    )
    assert "error" not in res.data, res.data
    lift_targets = [
        m["final_eef_pos"] for m in res.data["moves"] if m.get("phase") == "lift"
    ]
    slide_z = 0.93 + PANDA_SPEC.palm_half_width_m
    assert any(
        abs(p[2] - slide_z) < 0.015 and p[1] > 0.05 + 0.08 for p in lift_targets
    ), lift_targets
    assert lift_targets[-1][2] == pytest.approx(1.24)


def test_measure_transfer_pose_grasps_elongated_handle_perpendicularly():
    from robots.libero.tools import _measure_transfer_pose

    bx, by = np.meshgrid(np.linspace(-0.15, 0.01, 40), np.linspace(-0.31, -0.15, 40))
    inside_body = ((bx + 0.07) ** 2 + (by + 0.23) ** 2) <= 0.08**2
    body = np.stack(
        (bx[inside_body], by[inside_body], np.full(int(inside_body.sum()), 0.915)),
        axis=-1,
    )
    hx, hy = np.meshgrid(np.linspace(-0.069, -0.045, 8), np.linspace(-0.08, 0.01, 20))
    handle = np.stack(
        (hx.ravel(), hy.ravel(), np.full(hx.size, 0.952)),
        axis=-1,
    )
    pts = np.concatenate((body, handle), axis=0)
    res = _measure_transfer_pose(
        pts,
        "adaptive_grasp",
        support_z=0.90,
        approach_xyz=[-0.13, 0.05, 1.04],
    )
    assert "xyz" in res, res
    # Handle runs along Y -> jaws must close across X (yaw close to ±pi/2).
    assert abs(abs(res["yaw"]) - np.pi / 2) < 0.15
    assert abs(res["xyz"][0] - (-0.057)) < 0.008
    assert res["center_xy"][1] < -0.18


def test_hinged_door_fit_snaps_tabletop_edge_click_and_rejects_empty_table():
    from components.tools.rgbd.geometry.manipulation import (
        fit_hinged_door_plane as _fit_door_plane,
    )

    rows, cols = np.indices((256, 256))
    world = np.stack(
        (cols * 0.004, rows * 0.004, np.full_like(rows, 0.90, dtype=float)), axis=-1
    )
    # Vertical door front facing -y starting at col=135 (5 px right of [95, 130]).
    door_mask = (rows >= 80) & (rows <= 115) & (cols >= 135) & (cols <= 185)
    world[door_mask, 1] = 0.25
    world[door_mask, 2] = 0.96 + (115 - rows[door_mask]) * 0.004
    cam_pos = np.array([0.5, 0.0, 1.3], dtype=float)

    fitted = _fit_door_plane(world, [95, 130], [95, 155], cam_pos)
    assert fitted is not None
    handle_xyz, _, _ = fitted
    assert handle_xyz[2] > 1.0

    # Far out on empty tabletop -> rejected cleanly instead of returning tabletop coords.
    assert _fit_door_plane(world, [220, 40], None, cam_pos) is None


def test_push_plan_stroke_force_escape_selects_detour():
    from robots.libero.skills.push.skill import _plan_stroke

    world = np.zeros((32, 32, 3), dtype=float)
    exclude = np.zeros((32, 32), dtype=bool)
    sx, sy = np.meshgrid(np.linspace(-0.02, 0.02, 10), np.linspace(-0.02, 0.02, 10))
    samples = np.stack((sx.ravel(), sy.ravel(), np.full(sx.size, 0.92)), axis=-1)
    body = {
        "samples": samples,
        "body_xyz": np.array([0.0, 0.0, 0.91]),
        "rim_z": 0.92,
        "table_z": 0.90,
    }
    goal_xyz = np.array([0.15, 0.0, 0.90])
    _, _, _, _, _, _, is_escape = _plan_stroke(
        world, exclude, body, goal_xyz, [1.0, 0.0, 0.0, 0.0], force_escape=True
    )
    assert is_escape is True


def test_hinged_door_protrusion_fallback_ignores_tabletop():
    from components.tools.rgbd.geometry.manipulation import (
        fit_hinged_door_plane as _fit_door_plane,
    )

    rows, cols = np.indices((256, 256))
    world = np.stack(
        (cols * 0.004, rows * 0.004, np.full_like(rows, 0.90, dtype=float)), axis=-1
    )
    # Place protruding tabletop cells right in front of the door at z=0.90.
    world[105:130, 110:155, 1] = 0.22
    # Vertical door front at y=0.25 with raised handle protrusion at y=0.21, z=1.04.
    door = (rows >= 70) & (rows <= 115) & (cols >= 120) & (cols <= 170)
    world[door, 1] = 0.25
    world[door, 2] = 0.96 + (115 - rows[door]) * 0.003
    handle = (rows >= 85) & (rows <= 105) & (cols >= 122) & (cols <= 130)
    world[handle, 1] = 0.21
    world[handle, 2] = 1.04
    cam_pos = np.array([0.5, 0.0, 1.3], dtype=float)

    fitted = _fit_door_plane(world, [95, 145], None, cam_pos, require_protrusion=True)
    assert fitted is not None
    handle_xyz, _, _ = fitted
    assert handle_xyz[2] > 1.0


def test_measure_top_grasp_emits_minor_axis_yaw_for_elongated_objects():
    from robots.libero.tools import _measure_transfer_pose

    rng = np.random.default_rng(7)
    # Elongated rectangular top (~0.018 m along X, ~0.050 m along Y)
    xs = rng.uniform(-0.009, 0.009, 300)
    ys = rng.uniform(-0.025, 0.025, 300)
    zs = np.full(300, 0.140)
    elongated = np.column_stack([xs, ys, zs])
    res_long = _measure_transfer_pose(elongated, "top_grasp", support_z=0.0)
    assert "yaw" in res_long
    assert abs(abs(res_long["yaw"]) - np.pi / 2) < 0.15

    # Roughly square top (~0.032 m x 0.034 m) should not force yaw
    sx = rng.uniform(-0.016, 0.016, 300)
    sy = rng.uniform(-0.017, 0.017, 300)
    square = np.column_stack([sx, sy, zs])
    res_sq = _measure_transfer_pose(square, "top_grasp", support_z=0.0)
    assert "yaw" not in res_sq


def test_fit_vertical_plane_rejects_off_plane_surface():
    from components.tools.rgbd.geometry.manipulation import fit_vertical_plane

    h, w = 256, 256
    world = np.zeros((h, w, 3), dtype=np.float32)
    # Vertical plane at x = -0.10 facing +X across rows 80..180, cols 80..180
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    world[..., 0] = -0.10
    world[..., 1] = (cols - 128) * 0.002
    world[..., 2] = 1.0 - (rows - 128) * 0.002
    cam_pos = [0.6, 0.0, 1.5]
    # ref_xyz 0.08 m in front of the plane -> rejected by max_plane_dist=0.05
    assert (
        fit_vertical_plane(
            world, [[128, 128]], cam_pos, ref_xyz=[-0.02, 0.0, 1.0], max_plane_dist=0.05
        )
        is None
    )
    # ref_xyz within 0.03 m -> accepted
    fit = fit_vertical_plane(
        world, [[128, 128]], cam_pos, ref_xyz=[-0.07, 0.0, 1.0], max_plane_dist=0.05
    )
    assert fit is not None


def test_measure_door_geometry_close_prefers_hinge_body_junction():
    from components.tools.rgbd.geometry.manipulation import (
        measure_hinged_door_geometry as _measure_door_geometry,
    )

    # Door stretches along +Y (t in [-0.15, +0.20]) at x=0, facing +X (cam_normal=[1,0,0])
    # Click is near door middle handle_xyz=[0, 0, 1.0], door_xyz is toward free tip y=-0.10.
    # Appliance body behind close_dir=[-1,0,0] ONLY touches the +Y hinge end (y=+0.20, x in [-0.14,-0.04]).
    grid_y = np.linspace(-0.14, 0.20, 35)
    grid_z = np.linspace(0.92, 1.08, 17)
    yy, zz = np.meshgrid(grid_y, grid_z)
    door_pts = np.column_stack([np.zeros_like(yy).ravel(), yy.ravel(), zz.ravel()])
    # Table base below door
    tx, ty = np.meshgrid(np.linspace(-0.25, 0.15, 15), np.linspace(-0.25, 0.30, 15))
    table_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 0.85)])
    # Body wall behind hinge end (+Y at y in [0.16, 0.24], x in [-0.14, -0.04])
    bx, by, bz = np.meshgrid(
        np.linspace(-0.14, -0.04, 6),
        np.linspace(0.16, 0.24, 6),
        np.linspace(0.92, 1.08, 6),
    )
    body_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    all_pts = np.vstack([door_pts, table_pts, body_pts])
    # Pack into fake HxWx3 world array
    n = len(all_pts)
    side = int(np.ceil(np.sqrt(n)))
    world = np.zeros((side, side, 3), dtype=np.float32)
    world.reshape(-1, 3)[:n] = all_pts
    geom = _measure_door_geometry(
        world,
        handle_xyz=np.array([0.0, 0.0, 1.0]),
        cam_normal=np.array([1.0, 0.0, 0.0]),
        door_xyz=np.array([0.0, -0.10, 1.0]),
        action="close",
        hinge_side=None,
    )
    assert geom["hinge_dir"][1] > 0.9
    assert geom["free_ext"] >= 0.12


def test_fit_front_rejects_deep_cavity_wall_protrusion():
    from components.tools.rgbd.geometry.manipulation import (
        fit_vertical_front as _fit_front,
    )

    xs = np.linspace(-0.04, 0.04, 8)
    zs = np.linspace(0.92, 0.98, 8)
    xx, zz = np.meshgrid(xs, zs)
    handle = np.array([0.0, 0.056, 0.953])

    # Cavity/back wall 0.068 m behind handle (> finger_length_m + 0.005) -> rejected.
    deep_wall = np.column_stack([xx.ravel(), np.full(xx.size, 0.124), zz.ravel()])
    with pytest.raises(ValueError, match="Handle depth is inconsistent"):
        _fit_front(deep_wall, handle)

    # True drawer front face 0.022 m behind handle -> accepted.
    front_face = np.column_stack([xx.ravel(), np.full(xx.size, 0.078), zz.ravel()])
    fitted = _fit_front(front_face, handle)
    assert abs(fitted.axis[1]) > 0.99
    assert fitted.protrusion == pytest.approx(0.022, abs=1e-4)


def test_close_panel_preserves_handle_axis_past_camera_center():

    from components.tools.rgbd.geometry.manipulation import PullGeometry
    from robots.libero.skills.linear_pull.skill import LinearPullSkill

    captured = {}

    class _DummyEnv:
        terminated = False
        truncated = False

        def raw_obs(self):
            return {
                "robot0_eef_pos": np.array([0.04, 0.12, 1.25]),
                "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            }

    class _DummyPrimitives:
        env = _DummyEnv()

        def set_gripper(self, **_kw):
            return None

        def move_to(self, *, xyz, **_kw):
            captured.setdefault("moves", []).append(list(xyz))
            return ToolResult(data={"final_dist_m": 0.005, "final_eef_pos": list(xyz)})

        def move_pose(self, *, xyz, **_kw):
            captured["ready"] = list(xyz)
            return ToolResult(data={"final_dist_m": 0.005, "final_eef_pos": list(xyz)})

        def camera_world_map(self, *_a):
            return np.zeros((16, 16, 3), dtype=np.float32), {}

    class _DummyState:
        latest_step = 0

        def load(self, name, *, step=0):
            # Camera is at y=0.0, while drawer handle sits at y=+0.022 (+Y side of cam_pos).
            return {
                "extrinsic_cam2world": [
                    [1, 0, 0, 0.65],
                    [0, 1, 0, 0.0],
                    [0, 0, 1, 1.60],
                    [0, 0, 0, 1],
                ]
            }

    import robots.libero.skills.linear_pull.skill as lp

    skill = LinearPullSkill(
        state=_DummyState(),
        primitives=_DummyPrimitives(),
        grounder=None,
    )
    geom = PullGeometry(
        surface=np.array([0.04, 0.01, 1.09]),
        handle=np.array([0.04, 0.032, 1.09]),
        axis=np.array([0.0, 1.0, 0.0]),
        protrusion=0.022,
    )
    orig_mpg = lp.measure_pull_geometry
    lp.measure_pull_geometry = lambda *_a, **_kw: geom
    try:
        world = np.zeros((16, 16, 3), dtype=np.float32)
        world[..., 0] = 0.04
        world[..., 1] = 0.0
        world[..., 2] = 1.09
        skill._close_from_pixels(world, [8, 8], None, None)
    finally:
        lp.measure_pull_geometry = orig_mpg

    # Ready pose must stay on the exterior (+Y > 0.02) side of surface, not flipped to -Y.
    assert captured["ready"][1] > 0.04


def test_measure_door_geometry_close_ignores_tabletop_mug_in_radius():
    from components.tools.rgbd.geometry.manipulation import (
        measure_hinged_door_geometry as _measure_door_geometry,
    )

    # Door along +Y (y in [0.0, 0.30]) at x=0, z in [0.92, 1.10], clicked at outer tip y=0.01.
    yy, zz = np.meshgrid(np.linspace(0.0, 0.30, 31), np.linspace(0.92, 1.10, 19))
    door_pts = np.column_stack([np.zeros_like(yy).ravel(), yy.ravel(), zz.ravel()])
    tx, ty = np.meshgrid(np.linspace(-0.25, 0.15, 15), np.linspace(-0.10, 0.35, 15))
    table_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 0.90)])
    # Foreground mug on table behind door at y=0.07, z in [0.94, 0.99] -> should NOT shrink radius_m.
    mx, my, mz = np.meshgrid(
        np.linspace(-0.14, -0.07, 6),
        np.linspace(0.05, 0.09, 6),
        np.linspace(0.94, 0.99, 6),
    )
    mug_pts = np.column_stack([mx.ravel(), my.ravel(), mz.ravel()])
    # Appliance body junction at hinge y=0.29, z in [0.95, 1.10].
    bx, by, bz = np.meshgrid(
        np.linspace(-0.18, -0.05, 6),
        np.linspace(0.25, 0.32, 6),
        np.linspace(0.95, 1.10, 6),
    )
    body_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    all_pts = np.vstack([door_pts, table_pts, mug_pts, body_pts])
    side = int(np.ceil(np.sqrt(len(all_pts))))
    world = np.zeros((side, side, 3), dtype=np.float32)
    world.reshape(-1, 3)[: len(all_pts)] = all_pts
    geom = _measure_door_geometry(
        world,
        handle_xyz=np.array([0.0, 0.01, 0.96]),
        cam_normal=np.array([1.0, 0.0, 0.0]),
        door_xyz=np.array([0.0, 0.15, 1.02]),
        action="close",
        hinge_side="right",
    )
    assert geom["radius_m"] >= 0.25
