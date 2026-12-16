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

"""Unit tests for ``robots.robopaint`` runtime, safety, stateless E2E, grading, and lazy contracts."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from robots.robopaint import robot_spec
from robots.robopaint.env_client import (
    RoboPaintEnvClient,
    collect_local_verdict,
    validate_grading_args,
)
from robots.robopaint.lento import observation as obs_mod
from robots.robopaint.lento.prompts import build_robopaint_prompt_bundle
from robots.robopaint.lento.surface import LentoRoboPaintToolkit
from robots.robopaint.result import finalize_robopaint_result
from rpent.cli.policy import configure_policy, planner_policy
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.inference import GrounderClient, InferenceConfig, build_inference_context
from rpent.prompt.stateless_code import STATELESS_RULES
from rpent.robots import get_robot_spec
from rpent.robots.robot_spec import RunConfig
from rpent.session import ObservationRing, SessionClock, VideoClip
from rpent.stateless import (
    FULL_FEEDBACK_LAYOUT,
    ApiStatelessBackend,
    EmbodiedSafetyGate,
    SilkyLoopConfig,
    StatelessCodeLoop,
    WorkspaceBounds,
)
from rpent.tools.toolkit import ToolCancelled, current_tool_operation
from rpent.utils import logging as rpent_logging

_CAMS = obs_mod.ROBOPAINT_CAMERAS
_EXT = [[1.0, 0.0, 0.0, 0.1], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.42]]
_INTR = [[10.0, 0.0, 4.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]]


def _bind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    out = tmp_path / "run_out"
    out.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(rpent_logging, "_output_dir", out)
    p = tmp_path / "kaishu" / "target.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (220, 220, 220)).save(p)
    return p


def _parse_cli(target: Path, **over: Any) -> tuple[Any, argparse.Namespace]:
    spec = get_robot_spec("robopaint")
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", default="stateless")
    parser.add_argument("--ruainfer-url", default=None)
    parser.add_argument("--grounder-url", default=None)
    spec.add_cli_args(parser, False)
    cli = [
        "--code-api",
        "lento",
        "--pointing-mode",
        "molmo",
        "--env-endpoint",
        "http://127.0.0.1:8000",
        "--target-image",
        str(target),
    ]
    args = parser.parse_args(cli)
    args.ruainfer_url = "http://127.0.0.1:18080"
    for k, v in over.items():
        setattr(args, k, v)
    return spec, args


def _ctx(out: Path, **over: Any) -> RunFinalizationContext:
    base: dict[str, Any] = {
        "robot_name": "robopaint",
        "task_desc": {"task": "k", "max_cells": 50},
        "output_dir": out,
        "environment_success": None,
        "environment_metrics": {},
        "elapsed_s": 2.0,
        "planner": "stateless",
        "model": "m",
        "reasoning_effort": "low",
        "max_turns": 1,
        "planner_timeout_s": 10,
        "stats": {},
        "agent_error": None,
        "finish_result": {
            "_finish": True,
            "stop_reason": "finish_requested",
            "status": "success",
        },
        "stop_info": {
            "reason": "finish_requested",
            "category": "finish",
            "execution_certain": True,
            "result_delivery_complete": True,
            "cleanup_complete": True,
        },
        "stop_reason": "finish_requested",
    }
    return RunFinalizationContext(**{**base, **over})


class _FakeRcbClient:
    def __init__(
        self, *, base: str | None = None, protocol: str = "eai-standard/2.4"
    ) -> None:
        self.base = base
        self.protocol = protocol
        self.steps = 0
        self.obs_calls = 0
        self.done = False
        self.closed = False
        self.tcp = [0.22, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0]
        self.joints = [0.0] * 7
        self.obs_hook = None
        self.submit_hook = None
        self.status_hook = None

    def spec(self) -> dict[str, Any]:
        cam = {"intrinsic_cv": _INTR, "extrinsic_cv": _EXT}
        return {
            "protocol": self.protocol,
            "task_text": "Copy kaishu brush glyph.",
            "action_types": {"ee_pose": {}},
            "proprio_groups": {"tcp_pose": [7, 7], "joint_pos": [0, 7]},
            "static": {"brush": {"tuft_length_m": 0.025}},
            "cameras": dict.fromkeys(_CAMS, cam),
        }

    def status(self) -> dict[str, Any]:
        if self.status_hook:
            return self.status_hook()
        return {
            "done": self.done,
            "reason": "done" if self.done else None,
            "control_steps": self.steps,
            "elapsed_s": 0.25,
        }

    def get_obs(self, **_: Any) -> SimpleNamespace:
        self.obs_calls += 1
        if self.obs_hook:
            return self.obs_hook()
        rgb = np.full((8, 8, 3), 240, np.uint8)
        depth = np.full((8, 8), 0.32, np.float32)
        meta = {
            "episode": "ep-test",
            "calls": self.obs_calls,
            "control_steps": self.steps,
            "proprio": {"now": self.joints + self.tcp},
            "cameras": {},
        }
        return SimpleNamespace(
            meta=meta,
            last=dict.fromkeys(_CAMS, rgb),
            last_depth=dict.fromkeys(_CAMS, depth),
        )

    def submit(self, action_type: str, actions: Any, **_: Any) -> SimpleNamespace:
        assert action_type == "ee_pose"
        if self.submit_hook:
            return self.submit_hook(actions)
        rows = np.asarray(actions, float)
        self.steps += len(rows)
        self.tcp = [float(v) for v in rows[-1]]
        meta = {
            "executed_rows": len(rows),
            "control_steps_chunk": len(rows) * 2,
            "proprio": {"now": self.joints + self.tcp},
        }
        return SimpleNamespace(stopped=None, meta=meta)

    def close(self) -> None:
        self.closed = True


class _LoopbackRobot:
    def __init__(self, *, base: str) -> None:
        self.base = base
        self._op = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _req(self, path: str, payload: Any = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode()
        hdrs = {} if payload is None else {"Content-Type": "application/json"}
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=data,
            headers=hdrs,
            method="GET" if data is None else "POST",
        )
        with self._op.open(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode())

    def spec(self) -> dict[str, Any]:
        return self._req("/spec")

    def status(self) -> dict[str, Any]:
        return self._req("/status")

    def get_obs(self, **kw: Any) -> SimpleNamespace:
        d = self._req("/get_obs", kw)
        last = {k: np.asarray(v, np.uint8) for k, v in d["last"].items()}
        depth = {k: np.asarray(v, np.float32) for k, v in d["last_depth"].items()}
        return SimpleNamespace(meta=d["meta"], last=last, last_depth=depth)

    def submit(self, action_type: str, actions: Any, **_: Any) -> SimpleNamespace:
        d = self._req(
            "/submit",
            {
                "action_type": action_type,
                "actions": np.asarray(actions, float).tolist(),
            },
        )
        return SimpleNamespace(stopped=d["stopped"], meta=d["meta"])

    def close(self) -> None:
        return


class _FakeGrounder:
    def __init__(self, *, found: bool = True) -> None:
        self.found = found

    def ground_surface(self, rgb: np.ndarray, query: str) -> SimpleNamespace:
        del query
        return SimpleNamespace(
            found=self.found,
            point_xy=[4.0, 4.0],
            image_size=(rgb.shape[1], rgb.shape[0]),
        )


def _make_tk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str = "molmo",
    client: _FakeRcbClient | None = None,
    grounder: Any = None,
    **kw: Any,
) -> tuple[LentoRoboPaintToolkit, _FakeRcbClient]:
    target = _bind(tmp_path, monkeypatch)
    rcb = client or _FakeRcbClient()
    env = RoboPaintEnvClient(client=rcb, **kw)
    tk = LentoRoboPaintToolkit(
        env=env,
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode=mode,  # type: ignore[arg-type]
        molmo_client=grounder if mode == "molmo" else None,
        state_output_dir=tmp_path / "tk",
    )
    return tk, rcb


def _act(tk: LentoRoboPaintToolkit, name: str, **args: Any) -> dict[str, Any]:
    return tk.execute_tool(name, args).data


def test_robopaint_package_init_and_prompts_are_strictly_lazy() -> None:
    tree = ast.parse(Path("robots/robopaint/__init__.py").read_text(encoding="utf-8"))
    for n in tree.body:
        is_assign = (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in {"__all__", "_SUBMODULES"}
        )
        is_ok = (
            (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
            or isinstance(n, (ast.Import, ast.ImportFrom))
            or is_assign
            or (
                isinstance(n, ast.If)
                and isinstance(n.test, ast.Name)
                and n.test.id == "TYPE_CHECKING"
            )
            or (isinstance(n, ast.FunctionDef) and n.name == "__getattr__")
        )
        assert is_ok

    cmd = "import sys, robots.robopaint as rp, robots.robopaint.lento as rl; assert not {'PIL', 'numpy', 'scipy'} & set(sys.modules); assert callable(rp.get_robot_spec) and hasattr(rl, 'LentoRoboPaintToolkit')"
    proc = subprocess.run(
        [sys.executable, "-c", cmd], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr

    bundle = build_robopaint_prompt_bundle()
    assert (
        bundle.stateless_full_feedback_layout(
            {"policy_mode": "code", "planner": "stateless"}
        )
        == FULL_FEEDBACK_LAYOUT
    )
    assert (
        bundle.stateless_full_feedback_layout(
            {"policy_mode": "api", "planner": "anthropic"}
        )
        is None
    )
    assert (
        "molmo"
        in bundle.render(
            "system", {"pointing_mode": "molmo", "task_instruction": "draw"}
        ).lower()
    )
    sys_msg = bundle.render(
        "system",
        {
            "policy_mode": "code",
            "planner": "stateless",
            "pointing_mode": "none",
            "code_policy_api": "### robo.move_pose",
            "execution_limits": '{"max_cells": 80}',
        },
    )
    assert "robo.move_pose" in sys_msg and '"max_cells": 80' in sys_msg
    assert "1024x1024" in sys_msg
    assert "percentile(depth, 90)" in sys_msg
    assert "888 * scale / 1024" in sys_msg
    assert "r['result']['grounding']['world_xyz']" in sys_msg
    assert "depth[511, 511] / intrinsics[0, 0]" not in sys_msg
    assert sys_msg.count(STATELESS_RULES.strip()) == 1
    with pytest.raises(ValueError, match="pointing_mode"):
        bundle.render("system", {"pointing_mode": "bad"})


def test_loopback_http_and_stateless_e2e_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _bind(tmp_path, monkeypatch)
    fake = _FakeRcbClient()
    code = "refs = data.state()['observation_refs']\narr = data.read(refs[0])\nrobo.move_delta(dxyz=(0.01, 0.0, 0.0), max_steps=2)\nrobo.finish(status='success', summary='ok')\n"

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def _json(self, p: Any) -> None:
            raw = json.dumps(p).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._json(
                fake.spec()
                if self.path == "/spec"
                else (fake.status() if self.path == "/status" else {"ok": True})
            )

        def do_POST(self) -> None:
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
            )
            if self.path == "/get_obs":
                o = fake.get_obs()
                last = {k: v.tolist() for k, v in o.last.items()}
                depth = {k: v.tolist() for k, v in o.last_depth.items()}
                self._json({"meta": o.meta, "last": last, "last_depth": depth})
            elif self.path == "/submit":
                r = fake.submit(body["action_type"], body["actions"])
                self._json({"stopped": r.stopped, "meta": r.meta})
            elif self.path.endswith("/chat/completions"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = (
                    {"choices": [{"delta": {"content": code}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                )
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                res = {"role": "grounder", "capabilities": ["ground"]}
                if body.get("method") != "grounder.describe":
                    res = {
                        "found": True,
                        "point_xy": [4.0, 4.0],
                        "confidence": 0.9,
                        "extra": {"image_size": [8, 8]},
                    }
                self._json({"ok": True, "result": res})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.setattr(
        "robots.robopaint.env_client._load_robot_class", lambda: _LoopbackRobot
    )
    try:
        ring = ObservationRing(size=4)
        clock = SessionClock()
        tk = LentoRoboPaintToolkit(
            env=RoboPaintEnvClient(base_url=url),
            target_image=target,
            dashboard_events=NullDashboardEventSink(),
            pointing_mode="molmo",
            molmo_client=GrounderClient(url),
            state_output_dir=tmp_path / "tk_http",
            observation_ring=ring,
            session_clock=clock,
        )
        assert tk.workspace_safety_bounds()["surface_z_m"] == pytest.approx(
            0.1, abs=1e-3
        )
        assert (
            "direct xyz is disabled"
            in _act(tk, "move_pose", xyz=[0.2, 0.0, 0.1])["result"]["error"]
        )
        assert _act(tk, "ground", query="brush")["result"]["found"] is True
        assert (
            _act(
                tk,
                "move_pose",
                target={"query": "sheet", "offset_xyz": [0.0, 0.0, 0.02]},
            )["result"]["status"]
            == "completed"
        )
        assert ring.snapshot(now_t=clock.now()) is not None
        assert tk.snapshot_observation_images()[0][0]["camera"] == "canvas_cam"
        gate = EmbodiedSafetyGate(
            bounds=WorkspaceBounds.from_mapping(tk.workspace_safety_bounds())
        )
        assert gate.rule_check("robo.move_pose(xyz=[0.2, 0.0, -0.5])").action == "deny"
        gate.close()
        tk.close()

        dd = tmp_path / "dd"
        out_dir = tmp_path / "run"
        dd.mkdir()
        out_dir.mkdir()
        (dd / "episode.jsonl").write_text('{"ev":"start","id":1}\n', encoding="utf-8")
        (dd / "replay.mp4").write_bytes(b"mp4")
        (out_dir / "transcript_k.json").write_text("{}", encoding="utf-8")
        script = tmp_path / "rcb.py"
        script.write_text(
            "import json, pathlib, sys\n"
            "(pathlib.Path(sys.argv[2]) / 'final.json').write_text(json.dumps({'finalized': True, 'graded_by': 'live', 'instance_exact': True, 'success': True, 'video_done': True, 'control_steps': 4, 'elapsed_s': 1.0}))\n",
            encoding="utf-8",
        )
        env_e2e = RoboPaintEnvClient(base_url=url, collect_script=script, data_dir=dd)
        tk_e2e = LentoRoboPaintToolkit(
            env=env_e2e,
            target_image=target,
            dashboard_events=NullDashboardEventSink(),
            pointing_mode="none",
            state_output_dir=out_dir,
        )
        spec = get_robot_spec("robopaint")
        args = argparse.Namespace(
            planner="stateless",
            policy_mode="code",
            no_am=True,
            code_api="lento",
            code_timeout_s=15.0,
            code_max_calls=20,
            no_images=False,
            max_cells=77,
        )
        base_cfg = RunConfig(
            recipe_tag="k",
            output_dir=out_dir,
            prompt_vars={
                "code_api": "lento",
                "pointing_mode": "none",
                "task_instruction": "Draw",
            },
            task_desc={"task": "k", "max_cells": 77},
            use_memory=True,
        )
        cfg = configure_policy(base_cfg, args)
        with planner_policy(tk_e2e, args, out_dir, cfg.prompt_vars) as (policy, pvars):
            sys_prompt = spec.prompts.render("system", variables=pvars)
            assert "robo.move_pose" in sys_prompt and '"max_cells": 77' in sys_prompt
            assert sys_prompt.count(STATELESS_RULES.strip()) == 1
            loop_cfg = SilkyLoopConfig(
                max_turns=2, stream_statements=True, early_done_threshold=None
            )
            loop = StatelessCodeLoop(
                backend=ApiStatelessBackend(base_url=f"{url}/v1", model="m"),
                output_dir=out_dir,
                config=loop_cfg,
            )
            plan = loop.solve(
                system_prompt=sys_prompt,
                user_message=spec.prompts.render("user", variables=pvars),
                toolkit=policy,
                max_turns=2,
            )
        tk_e2e.close()
        res_path = finalize_robopaint_result(
            _ctx(
                out_dir,
                finish_result=plan.finish_result,
                stop_info=plan.stop_info,
                stop_reason=plan.stop_reason,
                environment_metrics=tk_e2e.evaluation_metrics(),
            )
        )
        payload = json.loads(res_path.read_text())
        assert (
            payload["valid"] is True
            and payload["environment_success"] is True
            and payload["evidence"]["episode_video"] == "episode.mp4"
        )
        assert (
            collect_local_verdict(
                collect_script=script,
                data_dir=dd,
                output_dir=out_dir,
                timeout=10,
                expected_episode=env_e2e.grading_episode,
            )["task_success"]
            is True
        )
        (dd / "episode.jsonl").write_text('{"ev":"start","id":2}\n', encoding="utf-8")
        with pytest.raises(RuntimeError, match="episode changed"):
            collect_local_verdict(
                collect_script=script,
                data_dir=dd,
                output_dir=out_dir,
                timeout=10,
                expected_episode=env_e2e.grading_episode,
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_surface_modes_safety_cancellation_and_unknown_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk_num, _ = _make_tk(tmp_path / "num", monkeypatch, mode="none")
    assert (
        _act(tk_num, "move_pose", xyz=[0.22, 0.0, 0.15])["result"]["status"]
        == "completed"
    )
    assert (
        _act(tk_num, "move_pose", xyz=[0.22, 0.0, -0.9])["result"]["status"]
        == "argument_error"
    )
    assert (
        _act(tk_num, "move_delta", dxyz=[0.0, 0.0, 0.0])["result"]["status"]
        == "argument_error"
    )
    assert (
        _act(tk_num, "move_pose", xyz=[0.22, 0.0, 0.15], quaternion_xyzw=[0, 0, 0, 2])[
            "result"
        ]["status"]
        == "argument_error"
    )
    tk_num.close()
    assert _act(tk_num, "move_delta", dxyz=[0.01, 0.0, 0.0])["code"] == "tool_cancelled"

    rcb = _FakeRcbClient()
    tk, rcb = _make_tk(
        tmp_path / "mol",
        monkeypatch,
        mode="molmo",
        client=rcb,
        grounder=_FakeGrounder(found=True),
    )
    events: list[dict[str, Any]] = []
    tk.set_act_step_observer(events.append)
    tk.execute_tool("move_delta", {"dxyz": [0.01, 0.0, 0.0], "max_steps": 3})
    assert len(events) == 1 and _act(tk, "observe")["images"][-1]["camera"] == "target"
    refs = _act(tk, "data_state")["observation_refs"]
    assert "__ndarray__" in _act(tk, "data_read", ref=refs[0])

    rcb.submit_hook = lambda *_: (_ for _ in ()).throw(ToolCancelled("interrupted"))
    assert _act(tk, "move_delta", dxyz=[0.01, 0.0, 0.0])["code"] == "tool_cancelled"
    rcb.submit_hook = None
    rcb.obs_hook = lambda: (_ for _ in ()).throw(RuntimeError("camera dropped"))
    unk = tk.execute_tool("move_delta", {"dxyz": [0.01, 0.0, 0.0]})
    assert unk.execution_uncertain is True and tk.is_state_unknown is True
    assert tk.evaluation_metrics()["is_state_unknown"] is True
    assert tk.execute_tool("observe", {}).execution_uncertain is True
    tk.close()

    tk_c, rcb_c = _make_tk(tmp_path / "recap", monkeypatch, mode="none")
    rcb_c.status_hook = lambda: (_ for _ in ()).throw(ToolCancelled("abort"))
    rcb_c.obs_hook = lambda: (_ for _ in ()).throw(RuntimeError("obs down"))
    assert (
        tk_c.execute_tool("data_state", {}).execution_uncertain is True
        and tk_c.is_state_unknown is True
    )
    tk_c.close()


@pytest.mark.parametrize(
    ("xyz", "ok", "msg"),
    [
        ([0.2, 0.0, 0.12], True, None),
        ([0.2, 0.0], False, "expected 3D"),
        ([float("nan"), 0.0, 0.12], False, "non-finite"),
        ([1.9, 0.0, 0.12], False, "target x="),
        ([0.2, 1.9, 0.12], False, "target y="),
        ([0.2, 0.0, -0.5], False, "target z="),
        ([0.2, 0.0, 1.9], False, "target z="),
    ],
)
def test_observation_safety(xyz: list[float], ok: bool, msg: str | None) -> None:
    got, err = obs_mod.validate_motion_safety(
        target_xyz=xyz, bounds=obs_mod.derive_safety_bounds(_FakeRcbClient().spec())
    )
    assert got is ok and (msg is None or (err is not None and msg in err))


@pytest.mark.parametrize(
    ("spec_over", "match"),
    [
        ({"protocol": "legacy/1.0"}, "unsupported RoboPaint standard protocol"),
        ({"action_types": {}}, "missing ee_pose"),
        ({"cameras": {"canvas_cam": {}}}, "missing public cameras"),
    ],
)
def test_env_client_protocol_errors(spec_over: dict[str, Any], match: str) -> None:
    bad = _FakeRcbClient()
    bad.spec = lambda: {**_FakeRcbClient.spec(bad), **spec_over}  # type: ignore[method-assign]
    with pytest.raises(ValueError, match=match):
        obs_mod.validate_service_cameras(RoboPaintEnvClient(client=bad).spec())


@pytest.mark.parametrize(
    ("bad", "msg"),
    [
        ({"map": True}, "does not support --map"),
        ({"code_api": "other"}, "--code-api lento"),
        ({"planner": "api"}, "--planner stateless"),
        (
            {"ruainfer_url": None, "grounder_url": None},
            "--ruainfer-url or --grounder-url",
        ),
        (
            {"pointing_mode": "none", "grounder_url": "http://127.0.0.1:9"},
            "requires --pointing-mode molmo",
        ),
        ({"task_name": "bad/name"}, "single filename"),
        ({"robopaint_collect_python": "/nonexistent/py"}, "not executable"),
    ],
)
def test_cli_validate_args_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: dict[str, Any], msg: str
) -> None:
    spec, args = _parse_cli(_bind(tmp_path, monkeypatch), **bad)
    with pytest.raises(ValueError, match=msg):
        spec.validate_args(args)


def test_remaining_grading_rollback_and_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _bind(tmp_path, monkeypatch)
    assert obs_mod.estimate_canvas_surface_z(None, start_z_m=0.01) == pytest.approx(
        -0.01
    )
    assert obs_mod.build_ee_pose_trajectory(
        start_xyz=[0.1, 0.0, 0.2],
        start_quaternion_xyzw=[0, 0, 0, 1],
        primitive="move_delta",
        dxyz=[0, 0, 0],
        rotation_vector_world=[0, 0, 0.2],
        max_steps=4,
    ).shape == (4, 7)
    for bad_args, msg in [
        (("s.py", None, 1), "requires both"),
        ((None, None, 0), "must be >= 1"),
        ((tmp_path / "no.py", tmp_path, 5), "collect script missing"),
        ((Path(__file__), tmp_path / "nodir", 5), "data directory missing"),
    ]:
        with pytest.raises(ValueError, match=msg):
            validate_grading_args(*bad_args)
    with pytest.raises(ValueError, match="requires base_url or client"):
        RoboPaintEnvClient()
    with pytest.raises(RuntimeError, match="fallback endpoint"):
        RoboPaintEnvClient(
            base_url="http://127.0.0.1:8000",
            client=_FakeRcbClient(base="http://127.0.0.1:9000"),
        )

    dd = tmp_path / "fin"
    out = tmp_path / "out_g"
    dd.mkdir()
    out.mkdir()
    (dd / "final.json").write_text('{"finalized": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="finalized episode"):
        RoboPaintEnvClient(
            client=_FakeRcbClient(), collect_script=Path(__file__), data_dir=dd
        )
    (dd / "final.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable final.json"):
        RoboPaintEnvClient(
            client=_FakeRcbClient(), collect_script=Path(__file__), data_dir=dd
        )
    (dd / "final.json").unlink()

    bad_script = tmp_path / "fail_collect.py"
    bad_script.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    rcb_err = _FakeRcbClient(protocol="rcb-limited/2.0")
    rcb_err.status_hook = lambda: (_ for _ in ()).throw(RuntimeError("status down"))
    env_g = RoboPaintEnvClient(client=rcb_err, collect_script=bad_script, data_dir=dd)
    with pytest.raises(RuntimeError, match="without a verdict"):
        collect_local_verdict(
            collect_script=bad_script,
            data_dir=dd,
            output_dir=out,
            timeout=5,
            expected_episode=env_g.grading_episode,
        )
    with pytest.raises(ValueError, match="already attempted"):
        RoboPaintEnvClient(
            client=_FakeRcbClient(), collect_script=bad_script, data_dir=dd
        )
    env_g.close()
    assert rcb_err.closed is True

    fail_res = finalize_robopaint_result(
        _ctx(
            out,
            environment_metrics={
                "has_local_grader": True,
                "collect_script": str(bad_script),
                "data_dir": str(dd),
                "grading_episode": env_g.grading_episode,
            },
        )
    )
    fail_json = json.loads(fail_res.read_text())
    assert fail_json["valid"] is False and fail_json["collect_error"] is not None

    tk, rcb_tk = _make_tk(
        tmp_path / "edge",
        monkeypatch,
        mode="molmo",
        grounder=_FakeGrounder(found=False),
    )
    assert (
        _act(tk, "ground", query="missing")["result"]["status"] == "localization_failed"
    )
    assert (
        _act(tk, "move_pose", target={"query": "missing"})["result"]["status"]
        == "localization_failed"
    )
    assert (
        _act(tk, "move_pose", target={"query": "missing"}, unknown_kw=1)["result"][
            "status"
        ]
        == "argument_error"
    )
    assert _act(tk, "finish", status="success", summary="done")["_finish"] is True
    assert (
        _act(tk, "move_delta", dxyz=[0.01, 0.0, 0.0])["stop_reason"]
        == "finish_requested"
    )
    rcb_tk.done = True
    tk2, _ = _make_tk(tmp_path / "done_ep", monkeypatch, mode="none", client=rcb_tk)
    assert (
        _act(tk2, "move_delta", dxyz=[0.01, 0.0, 0.0])["stop_reason"]
        == "environment_terminal"
    )
    tk.close()
    tk2.close()

    closed = {"flag": False}

    class _Tracker:
        def close(self) -> None:
            closed["flag"] = True
            raise OSError("boom")

    spec, args = _parse_cli(target, pointing_mode="none", ruainfer_url=None)
    cfg = spec.parse_config(args)
    bad_cfg = type(cfg)(
        **{
            **cfg.__dict__,
            "task_desc": {
                **cfg.task_desc,
                "target_image": str(tmp_path / "missing.png"),
            },
        }
    )
    with pytest.raises(FileNotFoundError):
        robot_spec.get_toolkit(
            runtime_kwargs={
                "env": _FakeRcbClient(),
                "owned_inference_context": _Tracker(),
            },
            dashboard_events=NullDashboardEventSink(),
            config=bad_cfg,
        )
    assert closed["flag"] is True
    monkeypatch.setattr(
        "robots.robopaint.env_client._load_robot_class", lambda: _FakeRcbClient
    )
    _, kw = spec.init_runtime(args, tmp_path / "o", NullDashboardEventSink(), None)
    assert "env" in kw and spec.prepare_prompt_vars(args, cfg, kw)[
        "task_instruction"
    ].startswith("Copy")
    kw["env"].close()

    _, args_m = _parse_cli(
        target,
        pointing_mode="molmo",
        ruainfer_url=None,
        grounder_url="http://127.0.0.1:1",
    )
    ctx_m = build_inference_context(InferenceConfig.from_args(args_m))
    monkeypatch.setattr(
        "robots.robopaint.robot_spec.connect_grounder",
        lambda *_: (_ for _ in ()).throw(RuntimeError("no molmo")),
    )
    with pytest.raises(RuntimeError, match="no molmo"):
        spec.init_runtime(args_m, tmp_path / "o2", NullDashboardEventSink(), None)
    args_m.inference_context = ctx_m
    with pytest.raises(RuntimeError, match="no molmo"):
        spec.init_runtime(args_m, tmp_path / "o3", NullDashboardEventSink(), None)
    ctx_m.close()

    with pytest.raises(KeyboardInterrupt):
        monkeypatch.setattr(
            "robots.robopaint.result.collect_local_verdict",
            lambda *_, **__: (_ for _ in ()).throw(KeyboardInterrupt),
        )
        finalize_robopaint_result(
            _ctx(
                out,
                environment_metrics={
                    "has_local_grader": True,
                    "collect_script": str(bad_script),
                    "data_dir": str(dd),
                },
            )
        )
    assert (
        json.loads((out / "result.json").read_text())["termination_reason"]
        == "cancelled"
    )


def test_micro_slice_video_streaming_zero_rpc_and_mid_stroke_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path_rows = obs_mod.build_ee_pose_trajectory(
        start_xyz=[0.22, 0.0, 0.15],
        start_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        primitive="move_delta",
        dxyz=(0.02, 0.0, 0.0),
        max_steps=10,
    )
    assert len(path_rows) == 10
    merged = obs_mod.slice_ee_pose_trajectory(path_rows, micro_slice_steps=8)
    assert [len(s) for s in merged] == [10]
    split = obs_mod.slice_ee_pose_trajectory(path_rows, micro_slice_steps=4)
    assert [len(s) for s in split] == [4, 6]
    assert [
        len(s)
        for s in obs_mod.slice_ee_pose_trajectory(path_rows[:3], micro_slice_steps=8)
    ] == [3]
    with pytest.raises(ValueError, match="micro_slice_steps"):
        obs_mod.slice_ee_pose_trajectory(path_rows, micro_slice_steps=0)

    class _VideoFakeRcb(_FakeRcbClient):
        def __init__(self) -> None:
            super().__init__()
            self.submit_calls: list[dict[str, Any]] = []
            self.cancel_hook: Any = None

        def submit(self, action_type: str, actions: Any, **kw: Any) -> SimpleNamespace:
            assert action_type == "ee_pose"
            rows = np.asarray(actions, float)
            self.submit_calls.append(
                {
                    "rows": len(rows),
                    "cameras": tuple(kw.get("cameras") or ()),
                    "video": kw.get("video"),
                    "video_fps": kw.get("video_fps"),
                    "depth": kw.get("depth"),
                }
            )
            if self.cancel_hook is not None:
                self.cancel_hook(len(self.submit_calls))
            self.steps += len(rows)
            self.tcp = [float(v) for v in rows[-1]]
            cams = tuple(kw.get("cameras") or _CAMS)
            rgb = np.full((8, 8, 3), 210, np.uint8)
            depth = np.full((8, 8), 0.30, np.float32)
            meta = {
                "episode": "ep-test",
                "calls": len(self.submit_calls) + self.obs_calls,
                "control_steps": self.steps,
                "executed_rows": len(rows),
                "control_steps_chunk": len(rows) * 2,
                "proprio": {"now": self.joints + self.tcp},
                "cameras": {},
            }
            vids = {
                c: f"mp4-{c}-{len(rows)}".encode()
                for c in cams
                if c in obs_mod.DEFAULT_VIDEO_CAMERAS
            }
            return SimpleNamespace(
                stopped=None,
                meta=meta,
                last=dict.fromkeys(cams, rgb),
                last_depth=dict.fromkeys(cams, depth)
                if kw.get("depth") == "last"
                else {},
                video=vids,
            )

    target = _bind(tmp_path / "run1", monkeypatch)
    vclient = _VideoFakeRcb()
    tk = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=vclient),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        state_output_dir=tmp_path / "tk1",
        micro_slice_steps=4,
        video_fps=10,
    )
    assert vclient.obs_calls == 1
    res = _act(tk, "move_delta", dxyz=(0.01, 0.0, 0.0), max_steps=10)
    assert res["result"]["status"] == "completed"
    # Full 4-cam RGB-D + control_steps in last slice skips post-motion get_obs() RPC.
    assert vclient.obs_calls == 1
    assert len(vclient.submit_calls) == 2
    assert vclient.submit_calls[0]["cameras"] == ("canvas_cam", "scene_cam")
    assert vclient.submit_calls[0]["depth"] == "none"
    assert vclient.submit_calls[0]["video"] == "mp4"
    assert vclient.submit_calls[0]["video_fps"] == 10
    assert vclient.submit_calls[1]["cameras"] == obs_mod.ROBOPAINT_CAMERAS
    assert vclient.submit_calls[1]["depth"] == "last"
    frames = tk.observation_ring.latest(2)
    assert len(frames) == 2
    assert all(isinstance(c, VideoClip) for f in frames for c in f.videos)
    assert all(
        f.images == (tk._target_png,) and f.image_metas[0]["camera"] == "target"
        for f in frames
    )
    assert frames[0].motion_cursor["executed_rows"] == 4
    assert frames[0].motion_cursor["remaining_rows"] == 6
    assert frames[1].motion_cursor["executed_rows"] == 10
    assert frames[1].motion_cursor["remaining_rows"] == 0
    assert frames[1].state["observation_id"] == res["result"]["observation_id"]
    assert frames[1].state["actions_executed"] == 1
    assert "robot" in frames[1].state and len(frames[1].state["observation_refs"]) >= 1
    assert any((tmp_path / "tk1").rglob("canvas_cam.mp4"))
    # PaintFrame defers 512x512 PIL resize and PNG encoding until observe()/snapshot.
    assert "resized" not in tk._frame.__dict__
    snaps, snap_bytes = tk.snapshot_observation_images()
    assert snaps[0]["camera"] == "canvas_cam" and len(snap_bytes) == 5
    assert tk._frame._pngs[-1] is tk._target_png
    assert "resized" in tk._frame.__dict__

    # Single-row slice upgrades video='mp4' to 'both' so decoder stays valid.
    res_one = _act(tk, "move_delta", dxyz=(0.005, 0.0, 0.0), max_steps=1)
    assert res_one["result"]["status"] == "completed"
    assert vclient.submit_calls[-1]["video"] == "both"

    # Mid-stroke ToolCancelled fires before second slice via check_cancel.
    vclient2 = _VideoFakeRcb()
    tk2 = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=vclient2),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        state_output_dir=tmp_path / "tk2",
        micro_slice_steps=4,
    )

    def _cancel_on_first(call_idx: int) -> None:
        if call_idx == 1:
            op = current_tool_operation()
            assert op is not None
            op.cancel_event.set()

    vclient2.cancel_hook = _cancel_on_first
    cancel_res = tk2.execute_tool(
        "move_delta", {"dxyz": (0.01, 0.0, 0.0), "max_steps": 10}
    )
    assert cancel_res.data["code"] == "tool_cancelled"
    assert cancel_res.execution_uncertain is False
    assert len(vclient2.submit_calls) == 1
    assert not tk2.is_state_unknown
    tk.close()
    tk2.close()


def test_video_stopped_slice_and_cli_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _bind(tmp_path, monkeypatch)
    spec, args = _parse_cli(
        target,
        pointing_mode="none",
        micro_slice_steps=6,
        video_fps=12,
        prefer_video_stream=False,
    )
    cfg = spec.parse_config(args)
    assert cfg.task_desc["micro_slice_steps"] == 6
    assert cfg.task_desc["video_fps"] == 12
    assert cfg.task_desc["video_mode"] == "none"
    for kw in ({"micro_slice_steps": 0}, {"video_fps": 0}):
        _, bad_args = _parse_cli(target, pointing_mode="none", **kw)
        with pytest.raises(ValueError):
            spec.validate_args(bad_args)
    for idx, bad_tk_kw in enumerate(
        ({"micro_slice_steps": 0}, {"video_fps": 0}, {"video_mode": "invalid"})
    ):
        with pytest.raises(ValueError):
            LentoRoboPaintToolkit(
                env=RoboPaintEnvClient(client=_FakeRcbClient()),
                target_image=target,
                dashboard_events=NullDashboardEventSink(),
                pointing_mode="none",
                state_output_dir=tmp_path / f"bad_{idx}",
                **bad_tk_kw,
            )

    stopped_cli = _FakeRcbClient()
    stopped_cli.submit_hook = lambda rows: SimpleNamespace(
        stopped="collision",
        meta={
            "executed_rows": 1,
            "control_steps_chunk": 2,
            "proprio": {"now": stopped_cli.joints + stopped_cli.tcp},
        },
        video={"canvas_cam": b"clip"},
    )
    tk = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=stopped_cli),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        state_output_dir=tmp_path / "stop_tk",
        micro_slice_steps=4,
    )
    res = _act(tk, "move_delta", dxyz=(0.01, 0.0, 0.0), max_steps=10)
    assert res["result"]["status"] == "execution_failed"
    assert res["result"]["execution"]["stopped"] == "collision"
    ring_frames = tk.observation_ring.latest(4)
    assert len(ring_frames) == 2
    newest = ring_frames[-1]
    assert newest.motion_cursor["stopped"] == "collision"
    assert newest.motion_cursor["executed_rows"] == 1
    assert newest.motion_cursor["remaining_rows"] == 0
    assert newest.motion_cursor["remaining_s"] == 0.0
    assert "wall_remaining_s" in newest.motion_cursor
    assert len(newest.motion_cursor["target_eef"]) == 3
    assert newest.images == (tk._target_png,)
    assert newest.image_metas[0]["camera"] == "target"
    assert newest.state["observation_id"] == res["result"]["observation_id"]
    tk.close()

    # video_mode="none" streaming image slices push 5-image ObsFrames per intermediate slice.
    img_cli = _FakeRcbClient()
    slice_rgb = np.full((8, 8, 3), 210, np.uint8)

    def _img_submit(rows):
        r_arr = np.asarray(rows, float)
        img_cli.steps += len(r_arr)
        img_cli.tcp = [float(v) for v in r_arr[-1]]
        return SimpleNamespace(
            stopped=None,
            meta={
                "executed_rows": len(r_arr),
                "control_steps_chunk": len(r_arr) * 2,
                "proprio": {"now": img_cli.joints + img_cli.tcp},
            },
            last=dict.fromkeys(_CAMS, slice_rgb),
        )

    img_cli.submit_hook = _img_submit
    tk_img = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=img_cli),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        state_output_dir=tmp_path / "img_slice_tk",
        micro_slice_steps=4,
        video_mode="none",
    )
    res_img = _act(tk_img, "move_delta", dxyz=(0.01, 0.0, 0.0), max_steps=10)
    assert res_img["result"]["status"] == "completed"
    frames_img = tk_img.observation_ring.latest(5)
    assert len(frames_img) == 3
    mid_f = frames_img[1]
    assert len(mid_f.images) == 5 and mid_f.videos == ()
    assert (
        "target_eef" in mid_f.motion_cursor
        and "wall_remaining_s" in mid_f.motion_cursor
    )
    tk_img.close()

    # Dual-track CLI auto detection and runtime slice payload (5 PNGs + 2 MP4 clips).
    _, dual_args = _parse_cli(
        target,
        pointing_mode="none",
        micro_slice_steps=15,
        prefer_video_stream=False,
        observer_url="http://127.0.0.1:26794/v1",
        observer=True,
    )
    assert spec.parse_config(dual_args).task_desc["video_mode"] == "dual"
    _, off_args = _parse_cli(
        target,
        pointing_mode="none",
        micro_slice_steps=15,
        prefer_video_stream=False,
        observer_url="http://127.0.0.1:26794/v1",
        observer=False,
    )
    assert spec.parse_config(off_args).task_desc["video_mode"] == "none"
    _, exp_dual_args = _parse_cli(
        target, pointing_mode="none", prefer_video_stream=False, video_mode="dual"
    )
    assert spec.parse_config(exp_dual_args).task_desc["video_mode"] == "dual"
    _, def_dual_args = _parse_cli(
        target,
        pointing_mode="none",
        prefer_video_stream=False,
        observer_url="http://127.0.0.1:26794/v1",
        observer=True,
    )
    def_dual_cfg = spec.parse_config(def_dual_args)
    assert def_dual_cfg.task_desc["micro_slice_steps"] == 80
    assert def_dual_cfg.task_desc["video_mode"] == "dual"

    dual_cli = _FakeRcbClient()
    dual_calls: list[dict[str, Any]] = []

    def _dual_submit(action_type, actions, **kw):
        assert action_type == "ee_pose"
        assert kw["video"] == "none"
        r_arr = np.asarray(actions, float)
        dual_calls.append(dict(kw, rows=len(r_arr)))
        dual_cli.steps += len(r_arr)
        dual_cli.tcp = [float(v) for v in r_arr[-1]]
        cams = tuple(kw["cameras"])
        is_final = len(cams) == len(_CAMS)
        d = np.full((8, 8), 0.32, np.float32)
        return SimpleNamespace(
            stopped=None,
            meta={
                "executed_rows": len(r_arr),
                "control_steps_chunk": len(r_arr) * 2,
                "proprio": {"now": dual_cli.joints + dual_cli.tcp},
            },
            video={},
            last=dict.fromkeys(cams, slice_rgb),
            last_depth=dict.fromkeys(cams, d) if is_final else {},
        )

    dual_cli.submit = _dual_submit
    tk_dual = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=dual_cli),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        state_output_dir=tmp_path / "dual_tk",
        micro_slice_steps=4,
        video_mode="dual",
    )
    res_dual = _act(tk_dual, "move_delta", dxyz=(0.01, 0.0, 0.0), max_steps=10)
    assert res_dual["result"]["status"] == "completed"
    assert tuple(dual_calls[0]["cameras"]) == obs_mod.DEFAULT_VIDEO_CAMERAS
    assert all(c["video"] == "none" for c in dual_calls)
    assert tuple(dual_calls[-1]["cameras"]) == _CAMS
    frames_dual = tk_dual.observation_ring.latest(5)
    assert len(frames_dual) == 3
    for idx_d, f_d in enumerate(frames_dual):
        assert len(f_d.images) == 5
        assert [m["camera"] for m in f_d.image_metas] == [*_CAMS, "target"]
        assert len(f_d.videos) == 1
        clip_d = f_d.videos[0]
        assert clip_d.camera == obs_mod.DUAL_OBSERVER_CAMERA
        assert clip_d.mp4_bytes == b""
        assert len(clip_d.frames) == idx_d + 1
        assert clip_d.frames[-1].shape == (
            obs_mod.DUAL_OBSERVER_VIDEO_SIZE,
            obs_mod.DUAL_OBSERVER_VIDEO_SIZE,
            3,
        )
    assert any((tmp_path / "dual_tk").rglob("canvas_cam.png"))
    tk_dual.close()
