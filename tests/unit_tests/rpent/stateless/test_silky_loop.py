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

"""End-to-end offline tests for Silky StatelessCodeLoop, SSE backend, and CLI."""

from __future__ import annotations

import json
import queue
import threading
import time
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from rpent.cli.inference import (
    add_inference_cli_args,
    resolve_cli_inference,
    sanitize_cli_args,
)
from rpent.cli.policy import planner_policy
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink as _Sink
from rpent.inference import Answer, ProprioceptiveLocalDecider, Question
from rpent.planner.base import PlannerCancellation, build_planner
from rpent.planner.check import LlmCheckRequest, check_llm
from rpent.prompt.stateless_code import (
    stateless_code_api_reference,
    stateless_system_prompt,
)
from rpent.session import EnvState, ObservationRing, ObsFrame, SessionClock
from rpent.stateless import (
    FULL_FEEDBACK_LAYOUT,
    ApiStatelessBackend,
    AsyncObserverConfig,
    HistoryEntry,
    SilkyLoopConfig,
    StatelessCodeLoop,
    StatelessLimits,
    VoiceIntentGate,
    WorkspaceBounds,
    extract_code_block,
    iter_sse_data_events,
    render_full_feedback,
    validate_program,
)
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

_PNG = b"\x89PNG\r\n\x1a\n"


class _MockRobot(Toolkit):
    def __init__(
        self,
        out: Path,
        *,
        solved: bool | None = False,
        ring: ObservationRing | None = None,
        clock: SessionClock | None = None,
        bounds: dict[str, Any] | None = None,
    ) -> None:
        self._solved, self._ring = solved, ring
        self._clock, self._bounds = clock, bounds
        self.moves: list[tuple[float, float, float]] = []
        self.observe_calls = 0
        self.entered, self.release = threading.Event(), threading.Event()
        super().__init__(dashboard_events=_Sink(), state=EnvState(out), memory=None)

    @property
    def observation_ring(self) -> ObservationRing | None:
        return self._ring

    @property
    def session_clock(self) -> SessionClock | None:
        return self._clock

    def workspace_safety_bounds(self) -> dict[str, Any] | None:
        return self._bounds

    def solved(self) -> bool | None:
        return self._solved

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        return [{"camera": "front"}], [_PNG]

    def cancel_active_and_wait(self) -> None:
        self.release.set()
        super().cancel_active_and_wait()

    def _push(self, st: dict[str, Any]) -> None:
        if self._ring is not None and self._clock is not None:
            self._ring.push(ObsFrame(self._clock.now(), (_PNG,), state=st))

    def _register_common_tools(self) -> None:
        @tool(readonly=False)
        def move_delta(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> ToolResult:
            """Move."""
            self.moves.append((dx, dy, dz))
            self._push({"moves": len(self.moves)})
            return ToolResult(data={"ok": True, "moved": [dx, dy, dz]})

        @tool(readonly=False)
        def block_contact(emit_slip: bool = True) -> ToolResult:
            """Block."""
            self.entered.set()
            if emit_slip:
                p = {"step": 1, "in_contact": True, "slip_detected": True}
                self.notify_act_step(p)
            self.release.wait(timeout=5.0)
            return ToolResult(data={"released": True})

        @tool(readonly=True)
        def observe() -> ToolResult:
            """Observe."""
            self.observe_calls += 1
            self._push({"obs": self.observe_calls})
            d = {"obs": self.observe_calls, "images": [{"camera": "front"}]}
            return ToolResult(data=d, images=[_PNG])

        @tool(readonly=True)
        def data_info() -> ToolResult:
            """Info."""
            return ToolResult(data={"info": "ok"})

        @tool(readonly=True)
        def finish(summary: str = "done") -> ToolResult:
            """Finish."""
            return ToolResult(data={"_finish": True, "summary": summary})

        for fn in (move_delta, block_contact, observe, data_info, finish):
            self.add_tool(fn)


class _LoopbackSseServer:
    def __init__(self, responses: list[str], *, chunk_bytes: int = 8) -> None:
        self.responses, self.chunk_bytes, self.turn_idx = responses, chunk_bytes, 0
        self.requests: list[tuple[str, str, Any]] = []
        self.stream_mode = self.batch_mode = "ok"
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def _send(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                srv.requests.append(("GET", self.path, None))
                if self.path == "/v1/ruainfer/manifest":
                    r = {
                        "planner": {"url": "/v1", "model_id": "Lento-1.0"},
                        "grounder": {"url": "/grounder", "protocol": "role_rpc"},
                    }
                    cp = {"observations_path": "/v1/ruainfer/observations"}
                    self._send(200, {"roles": r, "extra": {"control_plane": cp}})
                elif self.path in ("/v1/models", "/health"):
                    self._send(200, {"data": [{"id": "Lento-1.0"}], "ok": True})
                else:
                    self._send(404, {"error": "404"})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode()) if n else {}
                srv.requests.append(("POST", self.path, body))
                if self.path == "/v1/ruainfer/observations":
                    fs = body.get("frames", [])
                    refs = {f["camera"]: f"ref-{f['camera']}" for f in fs}
                    return self._send(
                        200, {"observation_id": "obs-1", "frame_refs": refs}
                    )
                if self.path == "/v1/ruainfer/evict":
                    return self._send(200, {"ok": True})
                text = srv.responses[min(srv.turn_idx, len(srv.responses) - 1)]
                srv.turn_idx += 1
                if not body.get("stream"):
                    b = srv.batch_mode
                    if b == "http_500":
                        return self._send(500, {"error": "boom"})
                    c = [] if b == "empty_choices" else [{"message": {"content": text}}]
                    return self._send(
                        200, {"choices": c, "usage": {"total_tokens": 20}}
                    )
                if srv.stream_mode == "http_500":
                    return self._send(500, {"error": "stream fail"})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                raw = text.encode()
                for pos in range(0, len(raw), srv.chunk_bytes):
                    p = raw[pos : pos + srv.chunk_bytes].decode("utf-8", "ignore")
                    ev = json.dumps({"choices": [{"delta": {"content": p}}]})
                    self.wfile.write(f"data: {ev}\n\n".encode())
                    self.wfile.flush()
                if srv.stream_mode != "eof_no_done":
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}/v1"
        self._th = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def reset(self, responses: list[str]) -> None:
        self.turn_idx, self.responses = 0, responses

    def __enter__(self) -> _LoopbackSseServer:
        self._th.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=2.0)


class _ScriptedDecider:
    def __init__(self, *, done_p: float = 0.0, delay: float = 0.0, rep_p: float = 0.0):
        self.done_p, self.delay, self.rep_p = done_p, delay, rep_p

    def decide(self, qs: Sequence[Question], **_: Any) -> list[Answer]:
        if self.delay > 0 and any(q.name == "step_done" for q in qs):
            time.sleep(self.delay)
        pm = {"step_done": self.done_p, "needs_replan": self.rep_p}
        out: list[Answer] = []
        for q in qs:
            if q.name == "contact_risk":
                out.append(Answer(q.name, q.kind, score=0.0, backend="m"))
            else:
                out.append(
                    Answer(q.name, q.kind, probability=pm.get(q.name, 1.0), backend="m")
                )
        return out


def _args() -> Namespace:
    d = {"planner": "stateless", "policy_mode": "code", "no_am": False, "max_cells": 4}
    return Namespace(code_timeout_s=1.0, code_max_calls=10, no_images=False, **d)


def _mk(
    be: Any, out: Path, n: int = 3, st: bool = True, ed: float | None = None, **kw: Any
) -> Any:
    cfg = SilkyLoopConfig(max_turns=n, stream_statements=st, early_done_threshold=ed)
    return StatelessCodeLoop(backend=be, output_dir=out, config=cfg, **kw)


def _run(
    lp: Any, pol: Toolkit, msg: str = "Go.", n: int = 1, sp: str = "Control.", **kw: Any
) -> Any:
    return lp.solve(system_prompt=sp, user_message=msg, toolkit=pol, max_turns=n, **kw)


def test_sse_split_utf8_streaming_loop_persistent_namespace_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    zh = "\u4f60\u597d\u4e16\u754c"
    sse = ("data: " + json.dumps({"msg": zh}, ensure_ascii=False) + "\n\n").encode()
    ev0 = list(iter_sse_data_events([sse[:11], sse[11:13], sse[13:]]))[0]
    assert json.loads(ev0)["msg"] == zh

    assert extract_code_block("```python\nx = 1\n```") == "x = 1"
    assert validate_program("x = 2") == "x = 2"
    with pytest.raises(ValueError, match="empty"):
        validate_program("   ")
    ent = HistoryEntry(turn=1, statements=("x=1",), stdout="ok")
    assert "turn=1" in render_full_feedback(ent, layout=FULL_FEEDBACK_LAYOUT)
    with pytest.raises(ValueError, match="unsupported"):
        render_full_feedback(HistoryEntry(turn=1), layout="json")
    lim = StatelessLimits(timeout_s=5.0, max_act_calls=3, max_cells=2).to_dict()
    assert lim["max_cells"] == 2

    ring, clock = ObservationRing(size=4), SessionClock()
    ring.push(ObsFrame(clock.now(), (_PNG,), state={"step": 0}))
    robot = _MockRobot(tmp_path / "env", solved=True, ring=ring, clock=clock)
    t1 = "import time; time.sleep(0.08); counter = 10\nrobo.move_delta(dx=0.02)\n"
    t2 = "print(f'persisted={counter}')\nrobo.finish(summary='done')\n"
    with _LoopbackSseServer([t1, t2]) as srv:
        pol = CodePolicyTools(robot, output_dir=tmp_path / "pol", timeout_s=10.0)
        try:
            be = ApiStatelessBackend(
                base_url=srv.url, model="Lento-1.0", enable_thinking=False
            )
            dec = _ScriptedDecider(done_p=0.1)
            lp = _mk(be, tmp_path / "run", obs_ring=ring, clock=clock, decider=dec)
            res = _run(lp, pol, "Nudge.", n=3, sp="")
            assert (
                res.stop_reason == "finish" and res.stats["environment_success"] is True
            )
            assert robot.moves == [(0.02, 0.0, 0.0)]
            assert any("persisted=10" in m.get("stdout", "") for m in res.messages)
            raw_t = (tmp_path / "run/stateless/timings.jsonl").read_text().splitlines()
            tlines = [json.loads(ln) for ln in raw_t]
            assert (
                len(tlines) >= 2
                and (tlines[1]["clocks_ms"]["safety_gate"] or 0.0) < 40.0
            )
            rep = json.loads((tmp_path / "run/stateless/report.json").read_text())
            assert (
                rep["stop_reason"] == "finish" and "median (ms)" in rep["timing_table"]
            )
        finally:
            pol.close()


def test_speculative_early_done_instant_voice_gate_batch_and_safety_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    ring, clock = ObservationRing(size=4), SessionClock()
    ring.push(ObsFrame(clock.now(), (_PNG,), state={"step": 0}))
    robot = _MockRobot(tmp_path / "e_ed", solved=False, ring=ring, clock=clock)
    resps = ["robo.move_delta(dx=0.01)\n", "robo.move_delta(dx=0.09)\n"]
    with _LoopbackSseServer(resps) as srv:
        pol = CodePolicyTools(robot, output_dir=tmp_path / "p_ed", timeout_s=10.0)
        try:
            be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
            dec = _ScriptedDecider(done_p=0.95, delay=0.05)
            kw = {"obs_ring": ring, "clock": clock, "decider": dec}
            lp = _mk(be, tmp_path / "r_ed", 3, True, 0.8, **kw)
            res = _run(lp, pol, "Nudge.", n=3)
            assert res.stop_reason == "early_done" and res.stats["early_done_triggered"]
            assert robot.moves == [(0.01, 0.0, 0.0)]
            assert res.stats["environment_success"] is False
        finally:
            pol.close()

    rob_i = _MockRobot(tmp_path / "e_i")
    with _LoopbackSseServer(["robo.move_delta(dx=0.03)\n"]) as srv:
        pol = CodePolicyTools(rob_i, output_dir=tmp_path / "p_i", timeout_s=10.0)
        try:
            loc = ProprioceptiveLocalDecider()
            vg = VoiceIntentGate(
                decider=loc, addressed_threshold=0.5, complete_threshold=0.7
            )
            assert vg.evaluate("um and").trigger is False
            q: queue.Queue[str | None] = queue.Queue()
            q.put("move left 3cm")
            be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
            lp_i = _mk(be, tmp_path / "ri", 2, False, decider=loc, voice_gate=vg)
            res = _run(lp_i, pol, "um and", n=2, input_queue=q)
            assert res.stats["instant_hits"] == 1
            assert rob_i.moves == [(0.0, 0.03, 0.0)] and not srv.requests

            dr, wb = _ScriptedDecider(rep_p=0.95), WorkspaceBounds(max_delta_m=0.05)
            lp_b = _mk(be, tmp_path / "rb", 1, False, decider=dr, workspace_bounds=wb)
            srv.reset(["robo.move_delta(dx=0.2)\n"])
            assert _run(lp_b, pol).stats["safety_denials"] == 1

            oc = AsyncObserverConfig(replan_threshold=0.7)
            lp_ms = _mk(be, tmp_path / "rms", 1, decider=dr, observer_config=oc)
            srv.reset(["x = 1\n"])
            assert _run(lp_ms, pol, "Drift.").stats["observer_interrupts"] == 1
        finally:
            pol.close()


def test_live_mid_act_replan_reentrancy_cancel_deferred_none_cli_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    ring, clock = ObservationRing(size=4), SessionClock()
    bds = {"min_z_m": 0.05, "max_delta_m": 0.15}
    robot = _MockRobot(tmp_path / "el", solved=None, ring=ring, clock=clock, bounds=bds)
    args = _args()
    t1 = (
        "x = 42\ncaught = False\ntry:\n    robo.block_contact(emit_slip=True)\n"
        "except Exception:\n    caught = True\n    x = 999\n"
    )
    t2 = "print(f'survived={x},{caught}')\nrobo.finish(summary='recovered')\n"

    with _LoopbackSseServer([t1, t2]) as srv:
        be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
        with planner_policy(robot, args, tmp_path / "pl", {}) as (pol, _):
            assert isinstance(pol, CodePolicyTools) and pol.solved() is None
            assert "observe" not in {t.name for t in pol.robot_tools()}
            assert pol.observation_ring is ring and pol.session_clock is clock
            api_ref = stateless_code_api_reference(pol.robot_tools(), pol.data_tools())
            assert "robo.move_delta" in api_ref and "data.info" in api_ref
            assert "robo." in stateless_system_prompt(api_ref)

            loc = ProprioceptiveLocalDecider()
            oc = AsyncObserverConfig(min_step_interval=1, replan_threshold=0.7)
            lp = _mk(be, tmp_path / "rl", decider=loc, observer_config=oc)
            res = _run(lp, pol, "Grasp.", n=3)
            assert robot.observe_calls == 1 and res.stats["observer_interrupts"] == 1
            assert (
                res.stop_reason == "finish" and res.stats["environment_success"] is None
            )
            assert any("survived=42,False" in m.get("stdout", "") for m in res.messages)

            srv.reset(["x = 1\nrobo.finish(summary='ok')\n"])
            dr = _ScriptedDecider(rep_p=0.98)
            oc99 = AsyncObserverConfig(min_step_interval=99, replan_threshold=0.7)
            lp_dr = _mk(be, tmp_path / "rdr", 1, decider=dr, observer_config=oc99)
            rob_dr = _MockRobot(tmp_path / "edr", ring=ring, clock=clock)
            with planner_policy(rob_dr, args, tmp_path / "pdr", {}) as (pol_dr, _):
                dr_r = _run(lp_dr, pol_dr, "Ok.")
                assert dr_r.stop_reason == "finish"
                assert dr_r.stats["observer_interrupts"] == 0

            b_re = {"min_z_m": 0.05, "max_delta_m": 0.1}
            rob_re = _MockRobot(tmp_path / "ere", bounds=b_re)
            with planner_policy(rob_re, args, tmp_path / "pre", {}) as (pol_re, _):
                srv.reset(["import time\ntime.sleep(2.5)\n"])
                to_res = _run(lp, pol_re, "Wait.")
                assert to_res.stats["observer_interrupts"] == 0
                assert any(m.get("error") for m in to_res.messages)

                srv.reset(["robo.block_contact(emit_slip=False)\n"])
                cancel = PlannerCancellation()
                tc = threading.Thread(
                    target=lambda: rob_re.entered.wait(5.0) and cancel.cancel(),
                    daemon=True,
                )
                tc.start()
                c_res = _run(lp, pol_re, "Hold.", cancellation=cancel)
                tc.join(timeout=5.0)
                assert c_res.stop_reason == "cancelled"

        ap = ArgumentParser()
        add_inference_cli_args(ap)
        base = srv.url.removesuffix("/v1")
        argv = (
            f"--ruainfer-url {base} --grounder-model Molmo2-8B --no-evict-on-turn-end"
        )
        parsed = ap.parse_args(argv.split())
        inf_cfg, inf_ctx = resolve_cli_inference(parsed)
        assert inf_cfg.evict_on_turn_end is False and inf_ctx is not None
        assert inf_ctx.grounder is not None
        assert "inference_context" not in sanitize_cli_args(vars(parsed))

        bkw: dict[str, Any] = {
            "recipe_tag": "r",
            "robot_name": "m",
            "dashboard_events": _Sink(),
        }
        srv.reset(["robo.finish(summary='evict-ok')\n"])
        r1 = _MockRobot(tmp_path / "ev1")
        with planner_policy(r1, args, tmp_path / "pev1", {}) as (p1, _):
            kw1 = {"output_dir": tmp_path / "b1", "ruainfer_url": base, **bkw}
            with build_planner("stateless", **kw1) as b1:
                assert _run(b1, p1).stop_reason == "finish"
        assert any(p == "/v1/ruainfer/observations" for _, p, _ in srv.requests)
        ev_n = sum(1 for _, p, _ in srv.requests if p == "/v1/ruainfer/evict")
        assert ev_n >= 1

        srv.reset(["robo.finish(summary='no-evict')\n"])
        r2 = _MockRobot(tmp_path / "ev2")
        try:
            with planner_policy(r2, args, tmp_path / "pev2", {}) as (p2, _):
                kw2 = {
                    "output_dir": tmp_path / "b2",
                    "inference_context": inf_ctx,
                    **bkw,
                }
                with build_planner("stateless", **kw2) as b2:
                    assert _run(b2, p2).stop_reason == "finish"
        finally:
            inf_ctx.close()
        assert sum(1 for _, p, _ in srv.requests if p == "/v1/ruainfer/evict") == ev_n

        srv.stream_mode = "eof_no_done"
        assert any(c.done for c in be.stream_turn(system_prompt="s", user_text="u"))
        srv.stream_mode = "http_500"
        with pytest.raises(RuntimeError, match="HTTP 500"):
            list(be.stream_turn(system_prompt="s", user_text="u"))
        for bmode in ("http_500", "empty_choices"):
            srv.batch_mode = bmode
            with pytest.raises(RuntimeError):
                be.generate_turn(system_prompt="s", user_text="u")

        r_ok = LlmCheckRequest(planner="stateless", base_url=srv.url, model="Lento-1.0")
        r_bad = LlmCheckRequest(planner="stateless", base_url=None, model=None)
        assert check_llm(r_ok).ok is True and check_llm(r_bad).ok is False
