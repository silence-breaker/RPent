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

"""Unit tests for ``robots.robopaint`` Dual-Track C runtime, safety, grading, and lazy contracts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from components.tools.lento import MOLMO_DIRECT_XYZ_ERROR, STATE_SCHEMA
from robots.robopaint import get_robot_spec, robot_spec
from robots.robopaint.env_client import (
    RoboPaintEnvClient,
    collect_local_verdict,
    validate_grading_args,
)
from robots.robopaint.lento import motion as motion_mod
from robots.robopaint.lento import observation as obs_mod
from robots.robopaint.lento.prompts import build_robopaint_prompt_bundle
from robots.robopaint.lento.surface import LentoRoboPaintToolkit
from robots.robopaint.result import finalize_robopaint_result
from rpent.cli.policy import configure_policy, planner_policy
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.inference import GrounderClient, InferenceConfig, build_inference_context
from rpent.prompt.stateless_code import STATELESS_RULES
from rpent.robots import RunConfig
from rpent.robots import get_robot_spec as reg_spec
from rpent.session import ObservationRing, SessionClock
from rpent.stateless import (
    ApiStatelessBackend,
    EmbodiedSafetyGate,
    SilkyLoopConfig,
    StatelessCodeLoop,
    WorkspaceBounds,
)
from rpent.utils import logging as logging_module

_CAMS = obs_mod.ROBOPAINT_CAMERAS
_INTR = [[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]]
_EXT = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.22]]


def _parse_cli(
    target: Path, *extra: str, **over: Any
) -> tuple[Any, argparse.Namespace]:
    spec = reg_spec("robopaint")
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", default="stateless")
    parser.add_argument("--ruainfer-url", default="http://127.0.0.1:18080")
    parser.add_argument("--grounder-url", default=None)
    parser.add_argument("--observer-url", default=None)
    parser.add_argument("--decider-url", default=None)
    parser.add_argument("--max-cells", type=int, default=None)
    parser.add_argument(
        "--observer", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--observer-replan-threshold", type=float, default=0.7)
    spec.add_cli_args(parser, False)
    cli = [
        *extra,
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
        self.base, self.protocol = base, protocol
        self.steps = self.obs_calls = 0
        self.done = self.closed = False
        self.tcp = [0.22, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0]
        self.joints = [0.0] * 7
        self.obs_hook = self.submit_hook = self.status_hook = None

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
        return SimpleNamespace(
            stopped=None,
            meta={
                "executed_rows": len(rows),
                "control_steps_chunk": len(rows) * 2,
                "proprio": {"now": self.joints + self.tcp},
            },
        )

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
        with self._op.open(req, timeout=5) as r:
            return json.loads(r.read())

    spec = lambda self: self._req("/spec")  # noqa: E731
    status = lambda self: self._req("/status")  # noqa: E731

    def get_obs(self, **_: Any) -> SimpleNamespace:
        d = self._req("/get_obs", {})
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

    def ground_surface(self, image: Any, query: str) -> SimpleNamespace:
        h, w = np.asarray(image).shape[:2]
        return SimpleNamespace(
            found=self.found,
            point_xy=(w // 2, h // 2) if self.found else None,
            image_size=(w, h),
            query=query,
        )


def _bind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    p = tmp_path / "target.png"
    Image.fromarray(np.full((12, 16, 3), 180, np.uint8)).save(p)
    return p


def _make_tk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str = "molmo",
    client: _FakeRcbClient | None = None,
    grounder: Any = None,
) -> tuple[LentoRoboPaintToolkit, _FakeRcbClient]:
    target = _bind(tmp_path, monkeypatch)
    rcb = client or _FakeRcbClient()
    tk = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=rcb),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode=mode,  # type: ignore[arg-type]
        molmo_client=(grounder or _FakeGrounder()) if mode == "molmo" else None,
        state_output_dir=tmp_path / "tk",
    )
    return tk, rcb


def _act(tk: LentoRoboPaintToolkit, name: str, **kw: Any) -> dict[str, Any]:
    res = tk.execute_tool(name, kw)
    return (
        res.data
        if "_motion" not in res.data
        else tk.get_env_state(
            command={"action": name, **kw}, result=res.data, elapsed_s=0.01
        ).data
    )


def test_robopaint_package_init_and_prompts_are_strictly_lazy() -> None:
    assert reg_spec("robopaint").name == "robopaint"
    assert get_robot_spec().name == "robopaint"
    cmd = "import sys, robots.robopaint as rp, robots.robopaint.lento as rl; assert not {'PIL', 'numpy', 'scipy'} & set(sys.modules); assert callable(rp.get_robot_spec) and hasattr(rl, 'LentoRoboPaintToolkit')"
    assert subprocess.run([sys.executable, "-c", cmd], check=False).returncode == 0

    bundle = build_robopaint_prompt_bundle()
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
    assert (
        "1024x1024" in sys_msg
        and "percentile(depth, 90)" in sys_msg
        and "888 * scale / 1024" in sys_msg
    )
    assert "r['result']['grounding']['world_xyz']" in sys_msg
    assert "depth[511, 511] / intrinsics[0, 0]" not in sys_msg
    assert sys_msg.count(STATELESS_RULES.strip()) == 1
    with pytest.raises(ValueError, match="pointing_mode"):
        bundle.render("system", {"pointing_mode": "bad"})


def test_loopback_http_and_stateless_e2e_dual_track_loop(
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
                self._json(
                    {
                        "meta": o.meta,
                        "last": {k: v.tolist() for k, v in o.last.items()},
                        "last_depth": {k: v.tolist() for k, v in o.last_depth.items()},
                    }
                )
            elif self.path == "/submit":
                r = fake.submit(body["action_type"], body["actions"])
                self._json({"stopped": r.stopped, "meta": r.meta})
            elif self.path.endswith("/chat/completions"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in (
                    {"choices": [{"delta": {"content": code}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ):
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                res = (
                    {"role": "grounder", "capabilities": ["ground"]}
                    if body.get("method") == "grounder.describe"
                    else {
                        "found": True,
                        "point_xy": [4.0, 4.0],
                        "confidence": 0.9,
                        "extra": {"image_size": [8, 8]},
                    }
                )
                self._json({"ok": True, "result": res})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.setattr(
        "robots.robopaint.env_client._load_robot_class", lambda: _LoopbackRobot
    )
    try:
        ring, clock = ObservationRing(size=4), SessionClock()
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
            MOLMO_DIRECT_XYZ_ERROR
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
        snap = ring.snapshot(now_t=clock.now())
        assert snap is not None and snap.frame.image_metas[-1].get("static") is True
        assert (
            len(snap.frame.videos) == 1
            and snap.frame.videos[0].camera == motion_mod.DUAL_OBSERVER_CAMERA
        )
        assert tk.snapshot_observation_images()[0][0]["camera"] == "canvas_cam"
        gate = EmbodiedSafetyGate(
            bounds=WorkspaceBounds.from_mapping(tk.workspace_safety_bounds())
        )
        assert gate.rule_check("robo.move_pose(xyz=[0.2, 0.0, -0.5])").action == "deny"
        gate.close()
        tk.close()

        dd, out_dir = tmp_path / "dd", tmp_path / "run"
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
        spec = get_robot_spec()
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
            loop = StatelessCodeLoop(
                backend=ApiStatelessBackend(base_url=f"{url}/v1", model="m"),
                output_dir=out_dir,
                config=SilkyLoopConfig(max_turns=2, early_done_threshold=None),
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
        with pytest.raises(RuntimeError, match="reused"):
            collect_local_verdict(
                collect_script=script, data_dir=dd, output_dir=out_dir, timeout=10
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_surface_safety_cancellation_unknown_lock_and_env_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk, rcb = _make_tk(tmp_path, monkeypatch, mode="none")
    obs = tk.execute_tool("observe", {})
    assert len(obs.images) == 5 and obs.data["state"]["schema"] == STATE_SCHEMA
    assert (
        obs.data["state"]["observation_refs"][-1]["observation_id"]
        == obs_mod.ROBOPAINT_TARGET_OBSERVATION_ID
    )
    assert (
        "safety_bounds_violation"
        in _act(tk, "move_pose", xyz=[0.2, 0.0, -0.5])["result"]["error"]
    )
    assert (
        "nonzero dxyz"
        in _act(tk, "move_delta", dxyz=[0.0, 0.0, 0.0])["result"]["error"]
    )
    assert (
        "unit length"
        in _act(tk, "move_pose", quaternion_xyzw=[1.0, 1.0, 0.0, 0.0])["result"][
            "error"
        ]
    )
    assert "ground" not in {t.name for t in tk.list_tools()}
    assert (
        "bad arguments for move_pose"
        in _act(tk, "move_pose", max_steps=0)["result"]["error"]
    )

    tk.cancel_active_and_wait()
    assert (
        tk.execute_tool("move_delta", {"dxyz": [0.01, 0.0, 0.0]}).data["code"]
        == "tool_cancelled"
    )
    assert tk.execute_tool("data_state", {}).data["code"] == "tool_cancelled"
    tk.resume_calls()

    rcb.status_hook = lambda: (_ for _ in ()).throw(OSError("net down"))
    assert (
        _act(tk, "move_delta", dxyz=[0.01, 0.0, 0.0])["stop_reason"]
        == "execution_state_unknown"
    )
    assert tk.is_state_unknown is True and tk.solved() is None
    assert (
        tk.execute_tool("observe", {}).data["stop_reason"] == "execution_state_unknown"
    )
    tk.close()
    assert rcb.closed is True

    tk_small, _ = _make_tk(tmp_path / "cap", monkeypatch, mode="none")
    tk_small.close()
    with pytest.raises(RuntimeError, match="retention limit"):
        LentoRoboPaintToolkit(
            env=RoboPaintEnvClient(client=_FakeRcbClient()),
            target_image=tmp_path / "cap" / "target.png",
            dashboard_events=NullDashboardEventSink(),
            pointing_mode="none",
            max_data_bytes=120,
            state_output_dir=tmp_path / "cap_fail",
        )

    assert (
        obs_mod.validate_motion_safety(
            target_xyz=[0.1, float("nan"), 0.1],
            bounds=obs_mod.derive_safety_bounds({"static": {"brush": {}}}),
        )[0]
        is False
    )
    bad_spec = _FakeRcbClient(protocol="bad/1.0")
    monkeypatch.setattr(
        "robots.robopaint.env_client._load_robot_class", lambda: lambda **_: bad_spec
    )
    with pytest.raises(ValueError, match="unsupported RoboPaint standard protocol"):
        RoboPaintEnvClient(base_url="http://127.0.0.1:9")


def test_cli_validation_grading_rollback_and_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _bind(tmp_path, monkeypatch)
    for kw, match in (
        ({"map": True}, "does not support --map"),
        ({"planner": "api"}, "only supports --planner"),
        ({"target_image": tmp_path / "missing.png"}, "target image missing"),
        (
            {"pointing_mode": "none", "grounder_url": "http://127.0.0.1:1"},
            "--grounder-url requires",
        ),
        ({"task_name": "a/b"}, "single filename"),
        ({"robopaint_collect_python": "no_such_py"}, "not executable"),
        ({"micro_slice_steps": 0}, "--micro-slice-steps"),
    ):
        s, a = _parse_cli(target, **kw)
        with pytest.raises(ValueError, match=match):
            s.validate_args(a)

    script = tmp_path / "ok.py"
    script.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="local grading requires both"):
        validate_grading_args(script, None, 10)
    dd, out = tmp_path / "g_dd", tmp_path / "g_out"
    dd.mkdir()
    out.mkdir()
    bad_script = tmp_path / "bad.py"
    bad_script.write_text("import sys; sys.exit(2)", encoding="utf-8")
    rcb_err = _FakeRcbClient()
    env_g = RoboPaintEnvClient(client=rcb_err, collect_script=bad_script, data_dir=dd)
    with pytest.raises(RuntimeError, match="exited 2 without a verdict"):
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
        "bad arguments for ground"
        in _act(tk, "ground", query="x", camera="bad")["result"]["error"]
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
    ctx_m.close()


def test_dual_track_micro_slice_streaming_and_mid_stroke_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _bind(tmp_path, monkeypatch)
    path_rows = motion_mod.build_ee_pose_trajectory(
        start_xyz=[0.22, 0.0, 0.15],
        start_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        primitive="move_delta",
        dxyz=(0.02, 0.0, 0.0),
        max_steps=10,
    )
    assert len(path_rows) == 10
    assert [
        len(s)
        for s in motion_mod.slice_ee_pose_trajectory(path_rows, micro_slice_steps=8)
    ] == [10]
    assert [
        len(s)
        for s in motion_mod.slice_ee_pose_trajectory(path_rows, micro_slice_steps=4)
    ] == [4, 6]
    assert [
        len(s)
        for s in motion_mod.slice_ee_pose_trajectory(path_rows[:3], micro_slice_steps=8)
    ] == [3]
    with pytest.raises(ValueError, match="micro_slice_steps"):
        motion_mod.slice_ee_pose_trajectory(path_rows, micro_slice_steps=0)

    class _DualRcb(_FakeRcbClient):
        def __init__(self) -> None:
            super().__init__()
            self.submit_calls: list[dict[str, Any]] = []
            self.cancel_hook: Any = None

        def submit(self, action_type: str, actions: Any, **kw: Any) -> SimpleNamespace:
            assert action_type == "ee_pose"
            assert kw["video"] == "none"
            rows = np.asarray(actions, float)
            self.submit_calls.append(
                {
                    "rows": len(rows),
                    "cameras": tuple(kw["cameras"]),
                    "video": kw["video"],
                    "depth": kw["depth"],
                }
            )
            if self.cancel_hook is not None:
                self.cancel_hook(len(self.submit_calls))
            self.steps += len(rows)
            self.tcp = [float(v) for v in rows[-1]]
            cams = tuple(kw["cameras"])
            is_final = len(cams) == len(_CAMS)
            rgb = np.full((8, 8, 3), 210, np.uint8)
            dep = np.full((8, 8), 0.32, np.float32)
            return SimpleNamespace(
                stopped=None,
                meta={
                    "episode": "ep-test",
                    "calls": len(self.submit_calls),
                    "executed_rows": len(rows),
                    "control_steps": self.steps * 2,
                    "control_steps_chunk": len(rows) * 2,
                    "proprio": {"now": self.joints + self.tcp},
                },
                last=dict.fromkeys(cams, rgb),
                last_depth=dict.fromkeys(cams, dep) if is_final else {},
            )

    client = _DualRcb()
    tk = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=client),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        state_output_dir=tmp_path / "dual_tk",
        micro_slice_steps=4,
    )
    obs0 = client.obs_calls
    res = _act(tk, "move_delta", dxyz=(0.01, 0.0, 0.0), max_steps=10)
    assert res["result"]["status"] == "completed"
    # Final slice returned 4 RGB-D frames so zero extra /get_obs RPCs were needed.
    assert client.obs_calls == obs0
    assert [c["rows"] for c in client.submit_calls] == [4, 6]
    assert (
        client.submit_calls[0]["cameras"] == motion_mod.DUAL_SLICE_CAMERAS
        and client.submit_calls[0]["depth"] == "none"
    )
    assert (
        client.submit_calls[-1]["cameras"] == _CAMS
        and client.submit_calls[-1]["depth"] == "last"
    )
    frames = tk.observation_ring.latest(5)
    assert len(frames) == 3  # init + intermediate slice + committed final step
    for idx, fr in enumerate(frames):
        assert len(fr.images) == 5 and [m["camera"] for m in fr.image_metas] == [
            *_CAMS,
            "target",
        ]
        assert fr.image_metas[-1]["static"] is True
        assert (
            len(fr.videos) == 1
            and fr.videos[0].camera == motion_mod.DUAL_OBSERVER_CAMERA
        )
        assert fr.videos[0].mp4_bytes == b"" and len(fr.videos[0].frames) == idx + 1
        assert fr.videos[0].frames[-1].shape == (
            motion_mod.DUAL_OBSERVER_VIDEO_SIZE,
            motion_mod.DUAL_OBSERVER_VIDEO_SIZE,
            3,
        )
    assert (
        "target_eef" in frames[1].motion_cursor
        and "wall_remaining_s" in frames[1].motion_cursor
    )
    assert any((tmp_path / "dual_tk").rglob("canvas_cam.png"))

    # Default micro_slice_steps == 80 cleanly splits 200-step trajectories.
    spec, args = _parse_cli(target, pointing_mode="none")
    cfg = spec.parse_config(args)
    assert cfg.task_desc["micro_slice_steps"] == 80

    # Mid-stroke cancel stops cleanly between slice 1 and slice 2 without extra submits.
    c_client = _DualRcb()
    tk_c = LentoRoboPaintToolkit(
        env=RoboPaintEnvClient(client=c_client),
        target_image=target,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        state_output_dir=tmp_path / "cancel_tk",
        micro_slice_steps=4,
    )

    def _cancel_after_slice1(n: int) -> None:
        if n == 1:
            threading.Thread(target=tk_c.cancel_active_and_wait, daemon=True).start()
            for _ in range(100):
                tk_c.raise_if_cancelled()
                time.sleep(0.005)

    c_client.cancel_hook = _cancel_after_slice1
    res_c = tk_c.execute_tool("move_delta", {"dxyz": (0.01, 0.0, 0.0), "max_steps": 10})
    assert (
        res_c.data["code"] == "tool_cancelled"
        and res_c.data["interrupted"] is True
        and len(c_client.submit_calls) == 1
    )
    tk_c.resume_calls()
    tk.close()
    tk_c.close()
