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
from rpent.cli.main import _build_argparser
from rpent.cli.policy import planner_policy
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink as _Sink
from rpent.inference import (
    Answer,
    InferenceConfig,
    ProprioceptiveLocalDecider,
    Question,
    build_inference_context,
)
from rpent.planner.base import PlannerCancellation, build_planner
from rpent.planner.check import LlmCheckRequest, check_llm
from rpent.prompt.stateless_code import (
    stateless_code_api_reference,
    stateless_system_prompt,
)
from rpent.session import EnvState, ObservationRing, ObsFrame, SessionClock, VideoClip
from rpent.stateless import (
    FULL_FEEDBACK_LAYOUT,
    ApiStatelessBackend,
    AsyncEnvironmentObserver,
    AsyncObserverConfig,
    BackendTurnResult,
    HistoryEntry,
    SilkyLoopConfig,
    StatelessCodeLoop,
    StatelessLimits,
    StreamChunk,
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

        @tool(readonly=False)
        def slow_move(
            dx: float = 0.1, drift_dx: float = 0.0, sleep_s: float = 0.14
        ) -> ToolResult:
            """Slow micro-sliced move pushing video clip & motion_cursor."""
            if self._ring is not None and self._clock is not None:
                clip = VideoClip(
                    "canvas_cam", f"mp4-{dx}-{drift_dx}".encode(), fps=10, num_frames=8
                )
                mc = {"remaining_s": 0.4, "predicted_eef": [dx, 0.0, 0.1]}
                self._ring.push(
                    ObsFrame(
                        self._clock.now(),
                        (_PNG, b"\x89PNG-live"),
                        (
                            {"camera": "target", "static": True},
                            {"camera": "canvas_cam"},
                        ),
                        state={"eef_pos": [dx * 0.5, 0.0, 0.1]},
                        eef_pos=(dx * 0.5, 0.0, 0.1),
                        videos=(clip,),
                        motion_cursor=mc,
                    )
                )
            time.sleep(sleep_s)
            end_eef = (dx + drift_dx, 0.0, 0.1)
            self.moves.append(end_eef)
            if self._ring is not None and self._clock is not None:
                self._ring.push(
                    ObsFrame(
                        self._clock.now(),
                        (_PNG,),
                        ({"camera": "target", "static": True},),
                        state={"eef_pos": list(end_eef)},
                        eef_pos=end_eef,
                        videos=(
                            VideoClip(
                                "canvas_cam",
                                f"mp4-end-{end_eef}".encode(),
                                fps=10,
                                num_frames=4,
                            ),
                        ),
                        motion_cursor={"remaining_s": 0.0},
                    )
                )
            return ToolResult(data={"ok": True, "eef": list(end_eef)})

        for fn in (move_delta, slow_move, block_contact, observe, data_info, finish):
            self.add_tool(fn)


class _LoopbackSseServer:
    def __init__(
        self, responses: list[str], *, chunk_bytes: int = 8, enable_media: bool = False
    ) -> None:
        self.responses, self.chunk_bytes, self.turn_idx = responses, chunk_bytes, 0
        self.enable_media = enable_media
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
                if self.path == "/v1/ruainfer/media":
                    if not srv.enable_media:
                        return self._send(404, {"error": "no media"})
                    mid = body.get("media_id", "m")
                    return self._send(
                        200, {"url": f"file:///dev/shm/ruainfer/media/{mid}"}
                    )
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


class _LegacyNoVideosBackend:
    """Fake backend omitting the optional ``videos`` parameter."""

    def stream_turn(
        self,
        *,
        system_prompt: str,
        user_text: str,
        images: Any = (),
        max_tokens: int = 2048,
        timeout_s: float | None = None,
    ):
        del system_prompt, user_text, images, max_tokens, timeout_s
        yield StreamChunk("robo.finish(summary='legacy-ok')\n", False)
        yield StreamChunk("", True)

    def generate_turn(
        self,
        *,
        system_prompt: str,
        user_text: str,
        images: Any = (),
        max_tokens: int = 2048,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        del system_prompt, user_text, images, max_tokens, timeout_s
        return BackendTurnResult("robo.finish(summary='legacy-batch')\n")


def test_video_preupload_tail_preplan_hit_rollbacks_async_observer_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    dec = _ScriptedDecider(done_p=0.0)

    # 1. Tail Pre-Plan HIT + VideoPreUploader dedup + perception clocks + video_url payload.
    ring1, clock1 = ObservationRing(size=6), SessionClock()
    ring1.push(
        ObsFrame(
            clock1.now(),
            (_PNG, b"\x89PNG-init-cam"),
            ({"camera": "target", "static": True}, {"camera": "canvas_cam"}),
            state={"eef_pos": [0.0, 0.0, 0.1]},
            eef_pos=(0.0, 0.0, 0.1),
            videos=(VideoClip("canvas_cam", b"mp4-init", fps=10, num_frames=8),),
        )
    )
    rob1 = _MockRobot(tmp_path / "e_hit", solved=True, ring=ring1, clock=clock1)
    t1_hit = "robo.slow_move(dx=0.10, drift_dx=0.005, sleep_s=0.18)\n"
    t2_hit = "robo.finish(summary='preplanned-hit')\n"
    with _LoopbackSseServer([t1_hit, t2_hit], enable_media=True) as srv:
        base = srv.url.removesuffix("/v1")
        inf_cfg = InferenceConfig(ruainfer_url=base, media_upload_url=base)
        with build_inference_context(inf_cfg) as inf_ctx:
            pol1 = CodePolicyTools(rob1, output_dir=tmp_path / "p_hit", timeout_s=10.0)
            try:
                be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
                cfg = SilkyLoopConfig(
                    max_turns=3,
                    early_done_threshold=None,
                    tail_preplan=True,
                    tail_preplan_lead_s=5.5,
                    tail_drift_tolerance_m=0.035,
                    prefer_video_stream=True,
                    preupload_media=True,
                )
                lp = StatelessCodeLoop(
                    backend=be,
                    output_dir=tmp_path / "r_hit",
                    config=cfg,
                    obs_ring=ring1,
                    clock=clock1,
                    decider=dec,
                    inference_ctx=inf_ctx,
                )
                res = _run(lp, pol1, "Paint stroke.", n=3)
                assert res.stop_reason == "finish"
                assert res.stats["tail_preplan_hits"] == 1
                assert res.stats["tail_preplan_discards"] == 0
                chats = [
                    b for _, p, b in srv.requests if p.endswith("/chat/completions")
                ]
                assert len(chats) == 2
                t2_blocks = chats[1]["messages"][1]["content"]
                assert any(
                    blk["type"] == "video_url"
                    and blk["video_url"]["url"].startswith("file:///dev/shm/")
                    for blk in t2_blocks
                )
                img_blks = [blk for blk in t2_blocks if blk["type"] == "image_url"]
                assert (
                    len(img_blks) == 1
                )  # only static target image, not non-static cam
                assert '"provisional": true' in t2_blocks[0]["text"]
                assert "predicted_eef" in t2_blocks[0]["text"]
                target_ups = [
                    b
                    for _, p, b in srv.requests
                    if p == "/v1/ruainfer/media" and b.get("camera") == "target"
                ]
                assert len(target_ups) == 1  # SHA-256 deduplicated static target
                tlines = [
                    json.loads(ln)
                    for ln in (tmp_path / "r_hit/stateless/timings.jsonl")
                    .read_text()
                    .splitlines()
                ]
                pp_rec = next(r for r in tlines if r["extra"].get("tail_preplanned"))
                assert (
                    pp_rec["perception_start_t"]
                    <= pp_rec["perception_done_t"]
                    <= pp_rec["request_t"]
                )
            finally:
                pol1.close()

    # 2. EEF-drift ROLLBACK (drift 0.09m > 0.035m).
    ring2, clock2 = ObservationRing(size=6), SessionClock()
    rob2 = _MockRobot(tmp_path / "e_drift", ring=ring2, clock=clock2)
    t1_drift = "robo.slow_move(dx=0.10, drift_dx=0.09, sleep_s=0.18)\n"
    with _LoopbackSseServer(
        [t1_drift, "robo.finish(summary='stale')\n", "robo.finish(summary='fresh')\n"]
    ) as srv:
        pol2 = CodePolicyTools(rob2, output_dir=tmp_path / "p_drift", timeout_s=10.0)
        try:
            be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
            cfg = SilkyLoopConfig(
                max_turns=3,
                early_done_threshold=None,
                tail_preplan=True,
                tail_drift_tolerance_m=0.035,
            )
            lp2 = StatelessCodeLoop(
                backend=be,
                output_dir=tmp_path / "r_drift",
                config=cfg,
                obs_ring=ring2,
                clock=clock2,
                decider=dec,
            )
            res2 = _run(lp2, pol2, "Drift test.", n=3)
            assert res2.stop_reason == "finish"
            assert res2.stats["tail_preplan_discards"] >= 1
            assert res2.stats["tail_preplan_hits"] == 0
            assert (
                res2.finish_result is not None
                and res2.finish_result["summary"] == "fresh"
            )
        finally:
            pol2.close()

    # 3. Turn-error ROLLBACK and Turn-finish ROLLBACK.
    for label, t1_code, exp_stop in (
        (
            "err",
            "robo.slow_move(dx=0.02, sleep_s=0.16)\nraise RuntimeError('boom')\n",
            "finish",
        ),
        (
            "fin",
            "robo.slow_move(dx=0.02, sleep_s=0.16)\nrobo.finish(summary='done-t1')\n",
            "finish",
        ),
    ):
        r_rb, c_rb = ObservationRing(size=6), SessionClock()
        rob_rb = _MockRobot(tmp_path / f"e_{label}", ring=r_rb, clock=c_rb)
        with _LoopbackSseServer([t1_code, "robo.finish(summary='after-rb')\n"]) as srv:
            pol_rb = CodePolicyTools(
                rob_rb, output_dir=tmp_path / f"p_{label}", timeout_s=10.0
            )
            try:
                be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
                cfg = SilkyLoopConfig(
                    max_turns=3, early_done_threshold=None, tail_preplan=True
                )
                lp_rb = StatelessCodeLoop(
                    backend=be,
                    output_dir=tmp_path / f"r_{label}",
                    config=cfg,
                    obs_ring=r_rb,
                    clock=c_rb,
                    decider=dec,
                )
                res_rb = _run(lp_rb, pol_rb, "Rollback test.", n=3)
                assert res_rb.stop_reason == exp_stop
                assert res_rb.stats["tail_preplan_discards"] >= 1
            finally:
                pol_rb.close()

    # 4. Non-blocking AsyncEnvironmentObserver._on_done (never calls get_imgs synchronously
    #    or when obs_ring already has media; invokes lazily on bg thread only when ring is empty).
    ring_obs = ObservationRing(size=4)
    ring_obs.push(
        ObsFrame(
            1.0, videos=(VideoClip("canvas_cam", b"mp4-obs", fps=10, num_frames=4),)
        )
    )
    rob_obs = _MockRobot(tmp_path / "e_obs", ring=ring_obs)
    pol_obs = CodePolicyTools(rob_obs, output_dir=tmp_path / "p_obs", timeout_s=10.0)
    try:
        calls_tids: list[int] = []

        def _lazy_imgs() -> tuple[list[dict[str, Any]], list[bytes]]:
            calls_tids.append(threading.get_ident())
            return [{"camera": "front"}], [_PNG]

        seen_imgs: list[tuple[bytes, ...]] = []
        ring_obs.push(
            ObsFrame(
                1.1,
                (_PNG,),
                ({"camera": "target", "static": True},),
                videos=(VideoClip("canvas_cam", b"mp4-obs-2", fps=10, num_frames=4),),
            )
        )

        class _CaptureDecider:
            def decide(self, questions, **kw):
                seen_imgs.append(tuple(kw.get("images", ())))
                return ProprioceptiveLocalDecider().decide(questions, **kw)

        obs_with = AsyncEnvironmentObserver(
            policy=pol_obs, decider=_CaptureDecider(), obs_ring=ring_obs
        )
        obs_with._on_done({"tool": "move_delta", "result": {}}, _lazy_imgs)
        obs_with.close()
        assert calls_tids == []  # skipped get_imgs because obs_ring has video media
        assert seen_imgs == [()]  # static target PNG stripped when live videos present

        main_tid = threading.get_ident()
        obs_empty = AsyncEnvironmentObserver(
            policy=pol_obs,
            decider=ProprioceptiveLocalDecider(),
            obs_ring=ObservationRing(size=2),
        )
        obs_empty._on_done({"tool": "move_delta", "result": {}}, _lazy_imgs)
        obs_empty.close()
        assert len(calls_tids) == 1 and calls_tids[0] != main_tid
    finally:
        pol_obs.close()

    # 5. Legacy backend without `videos` parameter + CLI flag wiring.
    rob_leg = _MockRobot(tmp_path / "e_leg")
    pol_leg = CodePolicyTools(rob_leg, output_dir=tmp_path / "p_leg", timeout_s=10.0)
    try:
        lp_leg = _mk(_LegacyNoVideosBackend(), tmp_path / "r_leg", n=2, st=True)
        assert _run(lp_leg, pol_leg, "Legacy.").stop_reason == "finish"
    finally:
        pol_leg.close()

    ap = _build_argparser()
    ns = ap.parse_args(
        [
            "--planner",
            "stateless",
            "--media-upload-url",
            "http://127.0.0.1:9001",
            "--no-tail-preplan",
            "--tail-preplan-lead-s",
            "3.25",
            "--no-prefer-video-stream",
            "--no-observer",
            "--observer-replan-threshold",
            "0.85",
            "--observer-non-contact-threshold",
            "0.995",
        ]
    )
    assert ns.media_upload_url == "http://127.0.0.1:9001"
    assert ns.tail_preplan is False and ns.tail_preplan_lead_s == 3.25
    assert ns.prefer_video_stream is False
    assert ns.observer is False
    assert ns.observer_replan_threshold == 0.85
    assert ns.observer_non_contact_threshold == 0.995
    b_kw: dict[str, Any] = {
        "output_dir": tmp_path / "cli_b",
        "recipe_tag": "r",
        "robot_name": "m",
        "dashboard_events": _Sink(),
        "base_url": "http://127.0.0.1:1/v1",
        "model": "Lento-1.0",
        "prefer_video_stream": ns.prefer_video_stream,
        "tail_preplan": ns.tail_preplan,
        "tail_preplan_lead_s": ns.tail_preplan_lead_s,
        "enable_observer": ns.observer,
        "observer_replan_threshold": ns.observer_replan_threshold,
        "observer_non_contact_threshold": ns.observer_non_contact_threshold,
    }
    with build_planner("stateless", **b_kw) as built:
        assert isinstance(built, StatelessCodeLoop)
        assert built._cfg.prefer_video_stream is False
        assert built._cfg.tail_preplan is False
        assert built._cfg.tail_preplan_lead_s == 3.25
        assert built._cfg.enable_observer is False
        assert built._obs_cfg is not None
        assert built._obs_cfg.enabled is False
        assert built._obs_cfg.replan_threshold == 0.85
        assert built._obs_cfg.non_contact_replan_threshold == 0.995
    with pytest.raises(ValueError, match="observer_replan_threshold"):
        build_planner("stateless", **{**b_kw, "observer_replan_threshold": 1.2})

    # 6. Mid-stream preplan error after stmt 0 is NOT swallowed, empty preplan falls back,
    #    cancelled SSE generator closes deterministically, and non-preupload batch video works.
    with pytest.raises(ValueError, match="tail_preplan_lead_s"):
        SilkyLoopConfig(tail_preplan_lead_s=-1.0)
    with pytest.raises(ValueError, match="tail_drift_tolerance_m"):
        SilkyLoopConfig(tail_drift_tolerance_m=-0.1)

    closed_streams: list[bool] = []

    class _TrickyPreplanBackend:
        def __init__(self, mode: str) -> None:
            self.mode, self.calls = mode, 0

        def stream_turn(self, **_: Any):
            self.calls += 1
            idx = self.calls
            if idx == 1:
                yield StreamChunk(
                    "robo.slow_move(dx=0.10, drift_dx=0.0, sleep_s=0.16)\n", False
                )
                yield StreamChunk("", True)
                return
            if self.mode == "mid_crash" and idx == 2:
                try:
                    yield StreamChunk("x = 1\n", False)
                    time.sleep(0.22)
                    raise RuntimeError("mid-stream SSE drop")
                finally:
                    closed_streams.append(True)
            if self.mode == "empty_pp" and idx == 2:
                yield StreamChunk("   \n", False)
                yield StreamChunk("", True)
                return
            yield StreamChunk("robo.finish(summary='recovered')\n", False)
            yield StreamChunk("", True)

        def generate_turn(self, **_: Any) -> BackendTurnResult:
            self.calls += 1
            if self.calls == 1:
                return BackendTurnResult(
                    "robo.slow_move(dx=0.05, drift_dx=0.0, sleep_s=0.14)\n"
                )
            return BackendTurnResult("robo.finish(summary='batch-ok')\n")

    for mode, exp_err in (("mid_crash", True), ("empty_pp", False)):
        rm, cm = ObservationRing(size=6), SessionClock()
        rob_m = _MockRobot(tmp_path / f"em_{mode}", ring=rm, clock=cm)
        pol_m = CodePolicyTools(
            rob_m, output_dir=tmp_path / f"pm_{mode}", timeout_s=10.0
        )
        try:
            cfg_m = SilkyLoopConfig(
                max_turns=3, early_done_threshold=None, tail_preplan=True
            )
            lp_m = StatelessCodeLoop(
                backend=_TrickyPreplanBackend(mode),
                output_dir=tmp_path / f"rm_{mode}",
                config=cfg_m,
                obs_ring=rm,
                clock=cm,
                decider=dec,
            )
            res_m = _run(lp_m, pol_m, "Check preplan edge.", n=3)
            assert res_m.stop_reason == "finish"
            if exp_err:
                assert any(
                    "mid-stream SSE drop" in (m.get("error") or "")
                    for m in res_m.messages
                )
                assert closed_streams == [True]
            else:
                assert res_m.stats["tail_preplan_discards"] >= 1
        finally:
            pol_m.close()

    # Non-preupload batch mode with video_stream enabled.
    rb_ring, rb_clk = ObservationRing(size=4), SessionClock()
    rb_ring.push(
        ObsFrame(
            rb_clk.now(),
            (_PNG, b"\x89PNG-cam"),
            ({"camera": "target", "static": True}, {"camera": "canvas_cam"}),
            state={"robot": {"eef_position_world_m": [0.0, 0.0, 0.1]}},
            videos=(VideoClip("canvas_cam", b"raw-mp4", fps=10, num_frames=4),),
        )
    )
    rob_nb = _MockRobot(tmp_path / "e_nb", ring=rb_ring, clock=rb_clk)
    pol_nb = CodePolicyTools(rob_nb, output_dir=tmp_path / "p_nb", timeout_s=10.0)
    try:
        cfg_nb = SilkyLoopConfig(
            max_turns=3,
            stream_statements=False,
            early_done_threshold=None,
            preupload_media=False,
            prefer_video_stream=True,
            tail_preplan=True,
        )
        lp_nb = StatelessCodeLoop(
            backend=_TrickyPreplanBackend("batch"),
            output_dir=tmp_path / "r_nb",
            config=cfg_nb,
            obs_ring=rb_ring,
            clock=rb_clk,
            decider=dec,
        )
        res_nb = _run(lp_nb, pol_nb, "Batch video.", n=3)
        assert res_nb.stop_reason == "finish"
        assert res_nb.stats["tail_preplan_hits"] == 1
    finally:
        pol_nb.close()

    # Cursor target_eef + wall_remaining_s anchors pre-plan without false drift rollback.
    ring_t, clk_t = ObservationRing(size=6), SessionClock()
    rob_t = _MockRobot(tmp_path / "e_tgt", solved=True, ring=ring_t, clock=clk_t)
    pol_t = CodePolicyTools(rob_t, output_dir=tmp_path / "p_tgt", timeout_s=10.0)
    t1_tgt = "robo.slow_move(dx=0.10, drift_dx=0.0, sleep_s=0.18)\n"
    with _LoopbackSseServer(
        [t1_tgt, "robo.finish(summary='target-anchored')\n"]
    ) as srv_t:
        try:
            be_t = ApiStatelessBackend(base_url=srv_t.url, model="Lento-1.0")
            cfg_t = SilkyLoopConfig(
                max_turns=3,
                early_done_threshold=None,
                tail_preplan=True,
                tail_preplan_lead_s=2.0,
                tail_drift_tolerance_m=0.01,
            )
            lp_t = StatelessCodeLoop(
                backend=be_t,
                output_dir=tmp_path / "r_tgt",
                config=cfg_t,
                obs_ring=ring_t,
                clock=clk_t,
                decider=dec,
            )
            ring_t.push(
                ObsFrame(
                    clk_t.now(),
                    (_PNG,),
                    ({"camera": "target", "static": True},),
                    state={"robot": {"eef_position_world_m": [0.0, 0.0, 0.1]}},
                    eef_pos=(0.0, 0.0, 0.1),
                    motion_cursor={
                        "wall_remaining_s": 0.2,
                        "remaining_s": 0.2,
                        "target_eef": [0.10, 0.0, 0.1],
                    },
                )
            )
            res_t = _run(lp_t, pol_t, "Target anchor.", n=3)
            assert res_t.stop_reason == "finish"
            assert res_t.stats["tail_preplan_hits"] == 1
            assert res_t.stats["tail_preplan_discards"] == 0
        finally:
            pol_t.close()

    # 7. Dual-track media routing (PNG-only planner + MP4-only decider/observer),
    #    non_contact_replan_threshold suppression, and mid-stream skip once queued.
    dt_ring, dt_clk = ObservationRing(size=4), SessionClock()
    dt_rob = _MockRobot(tmp_path / "e_dt", solved=True, ring=dt_ring, clock=dt_clk)
    dt_pol = CodePolicyTools(dt_rob, output_dir=tmp_path / "p_dt", timeout_s=10.0)
    dec_calls: list[tuple[str, int, int]] = []
    be_calls: list[tuple[int, int]] = []

    class _DualTrackDecider:
        def decide(self, questions, **kw):
            q = questions[0]
            imgs_n = len(kw.get("images") or ())
            vids_n = len(kw.get("videos") or ()) + len(kw.get("video_refs") or ())
            dec_calls.append((q.name, imgs_n, vids_n))
            if q.name == "needs_replan":
                return [Answer(q.name, q.kind, probability=0.95, confidence=0.95)]
            if q.name == "contact_risk":
                return [Answer(q.name, q.kind, score=0.0, confidence=0.95)]
            return [Answer(q.name, q.kind, probability=0.0, confidence=0.95)]

    class _DualTrackBackend:
        def stream_turn(self, *, images=(), videos=(), **_kw):
            be_calls.append((len(images), len(videos)))
            for s in (
                "robo.slow_move(dx=0.02, sleep_s=0.12)\n",
                "robo.finish(summary='dual-ok')\n",
            ):
                yield StreamChunk(text=s, headers_t=time.monotonic())

        def generate_turn(self, **_kw):
            raise AssertionError("batch unused")

    try:
        dt_ring.push(
            ObsFrame(
                dt_clk.now(),
                (_PNG, b"cam1", b"cam2", b"cam3", b"cam4"),
                (
                    {"camera": "target", "static": True},
                    {"camera": "scene_cam"},
                    {"camera": "canvas_cam"},
                    {"camera": "practice_cam"},
                    {"camera": "side_cam"},
                ),
                state={"robot": {"eef_position_world_m": [0.0, 0.0, 0.1]}},
                videos=(
                    VideoClip("scene_cam", b"mp4-scene", fps=10, num_frames=4),
                    VideoClip("canvas_cam", b"mp4-canvas", fps=10, num_frames=4),
                ),
            )
        )
        cfg_dt = SilkyLoopConfig(
            max_turns=3,
            stream_statements=True,
            early_done_threshold=None,
            preupload_media=True,
            prefer_video_stream=False,
            tail_preplan=False,
        )
        obs_dt = AsyncObserverConfig(
            min_step_interval=1,
            cooldown_s=0.0,
            replan_threshold=0.7,
            non_contact_replan_threshold=0.995,
        )
        lp_dt = StatelessCodeLoop(
            backend=_DualTrackBackend(),
            output_dir=tmp_path / "r_dt",
            config=cfg_dt,
            obs_ring=dt_ring,
            clock=dt_clk,
            decider=_DualTrackDecider(),
            observer_config=obs_dt,
        )
        res_dt = _run(lp_dt, dt_pol, "Dual track.", n=3)
        assert res_dt.stop_reason == "finish"
        assert res_dt.stats["observer_interrupts"] == 0
        assert be_calls == [(5, 0)]
        assert ("contact_risk", 0, 2) in dec_calls and (
            "needs_replan",
            0,
            1,
        ) in dec_calls

        # Same 0.95 probability still interrupts immediately during contact window.
        con_obs = AsyncEnvironmentObserver(
            policy=dt_pol,
            decider=_DualTrackDecider(),
            obs_ring=dt_ring,
            config=obs_dt,
        )
        v_con = con_obs._decide(
            "robo.grasp()",
            {},
            (),
            dt_ring.newest(),
            True,
            1,
            0,
            "observer needs_replan",
        )
        assert v_con.needs_replan is True
        v_nc = con_obs._decide(
            "robo.move_delta()",
            {},
            (),
            dt_ring.newest(),
            False,
            1,
            0,
            "observer needs_replan",
        )
        assert v_nc.needs_replan is False
        con_obs.close()
    finally:
        dt_pol.close()

    # 8. Deferred frame-backed VideoClip encodes asynchronously to H.264 MP4 off-sim.
    import numpy as np

    from rpent.inference.preupload import (
        VideoPreUploader,
        encode_clip_mp4,
        snapshot_video_payloads,
    )

    f_a = np.full((64, 64, 3), 30, np.uint8)
    f_b = np.full((64, 64, 3), 210, np.uint8)
    def_clip = VideoClip(camera="scene_cam", fps=4, num_frames=4, frames=(f_a, f_b))
    encoded = encode_clip_mp4(def_clip)
    assert b"ftyp" in encoded[:32]
    assert encode_clip_mp4(def_clip) is encoded

    up_urls: list[str] = []

    class _FakeMediaInf:
        supports_media_upload = True

        def put_media(self, media_id, raw, **_kw):
            assert b"ftyp" in raw[:32]
            u = f"file:///dev/shm/{media_id}.mp4"
            up_urls.append(u)
            return u

    up_ring = ObservationRing(size=4)
    up_bg = VideoPreUploader(inference_ctx=_FakeMediaInf(), max_workers=2)
    up_bg.attach(up_ring)
    def_frame = ObsFrame(
        1.0,
        (_PNG, b"cam1", b"cam2", b"cam3", b"cam4"),
        (
            {"camera": "target", "static": True},
            {"camera": "scene_cam"},
            {"camera": "canvas_cam"},
            {"camera": "practice_cam"},
            {"camera": "side_cam"},
        ),
        videos=(def_clip,),
    )
    up_ring.push(def_frame)
    s_imgs, s_vids, _, _ = up_bg.resolve_frame_media(def_frame, prefer_video=False)
    assert len(s_imgs) == 5 and s_vids == []
    assert any(up_bg.resolve_frame_media(def_frame, prefer_video=True)[1])
    raw_v, ref_v = snapshot_video_payloads(def_frame)
    assert raw_v == () and ref_v and up_urls
    up_bg.close()


def test_batch_mode_aligns_safety_call_cap_with_cell_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch mode (stream_statements=False) executes multi-call turns up to cell max_calls."""
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    from rpent.stateless.safety_gate import WorkspaceBounds

    class _SeqBatchBackend:
        def __init__(self, texts: list[str]) -> None:
            self._texts = list(texts)
            self._idx = 0

        def stream_turn(self, **_kw: Any):
            yield StreamChunk("", True)

        def generate_turn(self, **_kw: Any) -> BackendTurnResult:
            out = self._texts[min(self._idx, len(self._texts) - 1)]
            self._idx += 1
            return BackendTurnResult(out)

    ten_moves = "\n".join("robo.move_delta(dx=0.01, dy=0.0, dz=0.0)" for _ in range(10))
    batch_code = (
        f"```python\n{ten_moves}\nrobo.finish(status='success', summary='ok')\n```"
    )

    rob = _MockRobot(
        tmp_path / "env_batch",
        bounds={"x_range_m": (-0.5, 0.5), "y_range_m": (-0.5, 0.5), "min_z_m": 0.0},
    )
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol_batch", max_calls=20)
    try:
        lp = StatelessCodeLoop(
            backend=_SeqBatchBackend([batch_code]),
            output_dir=tmp_path / "out_batch",
            config=SilkyLoopConfig(
                max_turns=2, stream_statements=False, early_done_threshold=None
            ),
        )
        rep = _run(lp, pol, n=1)
        assert rep.stats["safety_denials"] == 0
        assert len(rob.moves) == 10
    finally:
        pol.close()

    # Explicit workspace_bounds override still enforces its own max_calls_per_statement.
    rob2 = _MockRobot(tmp_path / "env_strict")
    pol2 = CodePolicyTools(rob2, output_dir=tmp_path / "pol_strict", max_calls=20)
    try:
        lp2 = StatelessCodeLoop(
            backend=_SeqBatchBackend(
                [
                    batch_code,
                    "```python\nrobo.finish(status='success', summary='done')\n```",
                ]
            ),
            output_dir=tmp_path / "out_strict",
            config=SilkyLoopConfig(
                max_turns=3, stream_statements=False, early_done_threshold=None
            ),
            workspace_bounds=WorkspaceBounds(max_calls_per_statement=2),
        )
        rep2 = _run(lp2, pol2, n=1)
        assert rep2.stats["safety_denials"] >= 1
        assert len(rob2.moves) == 0
    finally:
        pol2.close()
