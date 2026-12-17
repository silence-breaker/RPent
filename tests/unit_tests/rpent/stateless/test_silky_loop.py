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

"""End-to-end offline tests for Dual-Track C StatelessCodeLoop, SSE backend, preplan, and CLI."""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from argparse import Namespace
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rpent.cli import main as cli_main
from rpent.cli.inference import (
    add_inference_cli_args,
    resolve_cli_inference,
    sanitize_cli_args,
)
from rpent.cli.policy import planner_policy
from rpent.code_policy import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink as _Sink
from rpent.inference import (
    Answer,
    InferenceConfig,
    ProprioceptiveLocalDecider,
    Question,
    VideoPreUploader,
    build_inference_context,
    encode_clip_mp4,
    snapshot_video_payloads,
)
from rpent.planner.base import PlannerCancellation, build_planner
from rpent.planner.check import LlmCheckRequest, check_llm
from rpent.prompt.stateless_code import stateless_code_api_reference
from rpent.robots import RunConfig
from rpent.session import (
    ActionTiming,
    EnvState,
    ObservationRing,
    ObsFrame,
    SessionClock,
    VideoClip,
)
from rpent.stateless import (
    FULL_FEEDBACK_LAYOUT,
    ApiStatelessBackend,
    AsyncEnvironmentObserver,
    AsyncObserverConfig,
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
from rpent.stateless.preplan import estimate_unstarted_wall_s
from rpent.stateless.stream_parser import ParsedStatement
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

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        del command, elapsed_s
        return ToolResult(data=result)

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
                self.notify_act_step(
                    {"step": 1, "in_contact": True, "slip_detected": True}
                )
            self.release.wait(timeout=5.0)
            return ToolResult(data={"released": True})

        @tool(readonly=True)
        def observe() -> ToolResult:
            """Observe."""
            self.observe_calls += 1
            self._push({"obs": self.observe_calls})
            return ToolResult(
                data={"obs": self.observe_calls, "images": [{"camera": "front"}]},
                images=[_PNG],
            )

        @tool(readonly=True)
        def data_info() -> ToolResult:
            """Info."""
            return ToolResult(data={"info": "ok"})

        @tool(readonly=True)
        def finish(status: str = "success", summary: str = "done") -> ToolResult:
            """Finish."""
            return ToolResult(
                data={"_finish": True, "status": status, "summary": summary}
            )

        @tool(readonly=False)
        def slow_move(
            dx: float = 0.1, drift_dx: float = 0.0, sleep_s: float = 0.14
        ) -> ToolResult:
            """Slow micro-sliced move pushing Dual-Track PNG + scene_cam clip & motion_cursor."""
            if self._ring is not None and self._clock is not None:
                clip = VideoClip(
                    "scene_cam", f"mp4-{dx}-{drift_dx}".encode(), fps=4, num_frames=4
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
                        (_PNG, b"\x89PNG-end"),
                        (
                            {"camera": "target", "static": True},
                            {"camera": "canvas_cam"},
                        ),
                        state={"eef_pos": list(end_eef)},
                        eef_pos=end_eef,
                        videos=(
                            VideoClip(
                                "scene_cam",
                                f"mp4-end-{end_eef}".encode(),
                                fps=4,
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
        self.stream_mode = "ok"
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def _send(self, code: int, pl: Any) -> None:
                raw = pl if isinstance(pl, bytes) else json.dumps(pl).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                srv.requests.append(("GET", self.path, None))
                if self.path == "/v1/ruainfer/manifest":
                    r = {
                        "planner": {
                            "url": f"{srv.url}",
                            "protocol": "openai_http",
                            "model_id": "Lento-1.0",
                        }
                    }
                    cp = {"observations_path": "/v1/ruainfer/observations"}
                    if srv.enable_media:
                        cp["media_upload_path"] = "/v1/ruainfer/media"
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
                    return self._send(
                        200,
                        {
                            "observation_id": "obs-1",
                            "frame_refs": {
                                f["camera"]: f"ref-{f['camera']}" for f in fs
                            },
                        },
                    )
                if self.path == "/v1/ruainfer/evict":
                    return self._send(200, {"ok": True})
                if self.path == "/v1/ruainfer/media":
                    if not srv.enable_media:
                        return self._send(404, {"error": "no media"})
                    return self._send(
                        200,
                        {
                            "url": f"file:///dev/shm/ruainfer/media/{body.get('media_id', 'm')}"
                        },
                    )
                text = srv.responses[min(srv.turn_idx, len(srv.responses) - 1)]
                srv.turn_idx += 1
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
        self.origin = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self.url = f"{self.origin}/v1"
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
        return [
            Answer(q.name, q.kind, score=0.0, backend="m")
            if q.name == "contact_risk"
            else Answer(q.name, q.kind, probability=pm.get(q.name, 1.0), backend="m")
            for q in qs
        ]


def _args() -> Namespace:
    return Namespace(
        planner="stateless",
        policy_mode="code",
        no_am=False,
        max_cells=4,
        code_timeout_s=1.0,
        code_max_calls=10,
        no_images=False,
    )


def _mk(
    be: Any,
    out: Path,
    n: int = 3,
    ed: float | None = None,
    *,
    enable_observer: bool = True,
    **kw: Any,
) -> StatelessCodeLoop:
    cfg = SilkyLoopConfig(
        max_turns=n, early_done_threshold=ed, enable_observer=enable_observer
    )
    return StatelessCodeLoop(backend=be, output_dir=out, config=cfg, **kw)


def _run(
    lp: StatelessCodeLoop, pol: Any, msg: str = "Go.", n: int = 4, **kw: Any
) -> Any:
    return lp.solve(system_prompt="", user_message=msg, toolkit=pol, max_turns=n, **kw)


def test_sse_split_utf8_streaming_loop_persistent_namespace_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    split = 'data: {"c":"微"}\n\ndata: x\r\n\r\n'.encode()
    assert list(iter_sse_data_events([split[:11], split[11:13], split[13:]])) == [
        '{"c":"微"}',
        "x",
    ]
    assert extract_code_block("```python\nx = 1\n```") == "x = 1"
    assert validate_program("x = 2") == "x = 2"
    with pytest.raises(ValueError, match="empty"):
        validate_program("   ")
    assert (
        StatelessLimits(timeout_s=5.0, max_act_calls=3, max_cells=2).to_dict()[
            "max_cells"
        ]
        == 2
    )
    assert "turn=1" in render_full_feedback(
        HistoryEntry(1, ("a=1",)), layout=FULL_FEEDBACK_LAYOUT
    )

    t1 = "step_v = 7\nrobo.move_delta(dx=0.05)\n"
    t2 = "assert data.info()['info'] == 'ok'\nprint(f'kept={step_v}')\nrobo.finish(summary='done')\n"
    with _LoopbackSseServer([t1, t2], chunk_bytes=1) as srv:
        ring, clock = ObservationRing(size=4), SessionClock()
        robot = _MockRobot(tmp_path / "env", solved=True, ring=ring, clock=clock)
        pol = CodePolicyTools(robot, output_dir=tmp_path / "pol", timeout_s=10.0)
        with build_inference_context(InferenceConfig(ruainfer_url=srv.origin)) as ctx:
            try:
                be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
                res = _run(
                    _mk(
                        be,
                        tmp_path / "run",
                        4,
                        obs_ring=ring,
                        inference_ctx=ctx,
                        clock=clock,
                    ),
                    pol,
                    "Move 5cm.",
                )
            finally:
                pol.close()
        assert res.stop_reason == "finish" and res.stats["turns_used"] == 2
        assert (
            res.stats["environment_success"] is True
            and res.finish_result["summary"] == "done"
        )
        assert robot.moves == [(0.05, 0.0, 0.0)]
        assert "kept=7" in res.messages[1].get("stdout", "")
        paths = [p for _, p, _ in srv.requests]
        assert "/v1/ruainfer/observations" in paths and "/v1/ruainfer/evict" in paths
        rep = json.loads((tmp_path / "run" / "stateless" / "report.json").read_text())
        assert rep["stop_reason"] == "finish" and "median (ms)" in rep["timing_table"]
        assert (tmp_path / "run" / "stateless" / "timings.jsonl").read_text().count(
            "\n"
        ) >= 4


def test_speculative_early_done_instant_voice_gate_and_safety_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    ring, clock = ObservationRing(size=4), SessionClock()
    ring.push(ObsFrame(clock.now(), (_PNG,), state={"step": 0}))
    robot = _MockRobot(tmp_path / "e_ed", solved=False, ring=ring, clock=clock)
    with _LoopbackSseServer(
        ["robo.move_delta(dx=0.01)\n", "robo.move_delta(dx=0.09)\n"]
    ) as srv:
        pol = CodePolicyTools(robot, output_dir=tmp_path / "p_ed", timeout_s=10.0)
        try:
            be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
            dec = _ScriptedDecider(done_p=0.95, delay=0.05)
            res = _run(
                _mk(
                    be,
                    tmp_path / "r_ed",
                    3,
                    0.8,
                    obs_ring=ring,
                    clock=clock,
                    decider=dec,
                ),
                pol,
                "Nudge.",
                n=3,
            )
            assert res.stop_reason == "early_done" and res.stats["early_done_triggered"]
            assert (
                robot.moves == [(0.01, 0.0, 0.0)]
                and res.stats["environment_success"] is False
            )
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
            res = _run(
                _mk(be, tmp_path / "ri", 2, decider=loc, voice_gate=vg),
                pol,
                "um and",
                n=2,
                input_queue=q,
            )
            assert (
                res.stats["instant_hits"] == 1
                and rob_i.moves == [(0.0, 0.03, 0.0)]
                and not srv.requests
            )

            dr = _ScriptedDecider(rep_p=0.95)
            lp_b = _mk(
                be,
                tmp_path / "rb",
                1,
                enable_observer=False,
                decider=dr,
                workspace_bounds=WorkspaceBounds(max_delta_m=0.05),
            )
            srv.reset(["robo.move_delta(dx=0.2)\n"])
            assert _run(lp_b, pol).stats["safety_denials"] == 1

            lp_ms = _mk(
                be,
                tmp_path / "rms",
                1,
                decider=dr,
                observer_config=AsyncObserverConfig(replan_threshold=0.7),
            )
            srv.reset(["x = 1\n"])
            assert _run(lp_ms, pol, "Drift.").stats["observer_interrupts"] == 1
        finally:
            pol.close()


def test_live_mid_act_lossless_replan_cancel_and_stream_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    ring, clock = ObservationRing(size=4), SessionClock()
    robot = _MockRobot(
        tmp_path / "el",
        solved=None,
        ring=ring,
        clock=clock,
        bounds={"min_z_m": 0.05, "max_delta_m": 0.15},
    )
    t1 = "x = 42\ncaught = False\ntry:\n    robo.block_contact(emit_slip=True)\nexcept Exception:\n    caught = True\n    x = 999\n"
    t2 = "print(f'survived={x},{caught}')\nrobo.finish(summary='recovered')\n"

    with _LoopbackSseServer([t1, t2]) as srv:
        be = ApiStatelessBackend(base_url=srv.url, model="Lento-1.0")
        with planner_policy(robot, _args(), tmp_path / "pl", {}) as (pol, _):
            assert isinstance(pol, CodePolicyTools) and pol.solved() is None
            assert "observe" not in {t.name for t in pol.robot_tools()}
            assert "robo.move_delta" in stateless_code_api_reference(
                pol.robot_tools(), pol.data_tools()
            )
            oc = AsyncObserverConfig(min_step_interval=1, replan_threshold=0.7)
            res = _run(
                _mk(
                    be,
                    tmp_path / "rl",
                    decider=ProprioceptiveLocalDecider(),
                    observer_config=oc,
                ),
                pol,
                "Grasp.",
                n=3,
            )
            assert robot.observe_calls == 1 and res.stats["observer_interrupts"] == 1
            assert (
                res.stop_reason == "finish" and res.stats["environment_success"] is None
            )
            assert any("survived=42,False" in m.get("stdout", "") for m in res.messages)
            assert pol.interrupt_cell_for_replan("stale", epoch=0) is False

        robot_c = _MockRobot(tmp_path / "ec")
        with planner_policy(robot_c, _args(), tmp_path / "pc", {}) as (pol_c, _):
            cancel = PlannerCancellation()

            def _wait_and_cancel() -> None:
                assert robot_c.entered.wait(timeout=3.0)
                cancel.cancel()

            threading.Thread(target=_wait_and_cancel, daemon=True).start()
            srv.reset(["robo.block_contact(emit_slip=False)\n"])
            assert (
                _run(
                    _mk(be, tmp_path / "rc", 1, enable_observer=False),
                    pol_c,
                    "Block.",
                    cancellation=cancel,
                ).stop_reason
                == "cancelled"
            )

        srv.stream_mode = "http_500"
        with pytest.raises(RuntimeError, match="HTTP 500"):
            list(be.stream_turn(system_prompt="s", user_text="u"))
        srv.stream_mode, srv.responses = "eof_no_done", ["x = 1"]
        assert (
            "".join(c.text for c in be.stream_turn(system_prompt="s", user_text="u"))
            == "x = 1"
        )


def test_dual_track_media_routing_observer_and_preupload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _DualTrackDecider:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def decide(self, qs: Sequence[Question], **kw: Any) -> list[Answer]:
            self.calls.append(
                {
                    "qs": [q.name for q in qs],
                    "videos": len(kw.get("videos", ())),
                    "video_refs": list(kw.get("video_refs", ())),
                    "images": len(kw.get("images", ())),
                    "frame_refs": list(kw.get("frame_refs", ())),
                }
            )
            return [
                Answer(q.name, q.kind, score=0.0, backend="decider:vlm")
                if q.name == "contact_risk"
                else Answer(q.name, q.kind, probability=0.80, backend="decider:vlm")
                for q in qs
            ]

    ring, clock = ObservationRing(size=8), SessionClock()
    rgb_a = np.full((32, 32, 3), 30, np.uint8)
    rgb_b = np.full((32, 32, 3), 210, np.uint8)
    ring.push(
        ObsFrame(
            clock.now(),
            (_PNG, b"\x89PNG-live-cam0"),
            ({"camera": "target", "static": True}, {"camera": "canvas_cam"}),
            state={"eef_pos": [0.0, 0.0, 0.1]},
            eef_pos=(0.0, 0.0, 0.1),
            videos=(
                VideoClip("scene_cam", fps=4, num_frames=4, frames=(rgb_a, rgb_b)),
            ),
        )
    )
    rob = _MockRobot(tmp_path / "env_dt", solved=True, ring=ring, clock=clock)
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol_dt", timeout_s=10.0)
    with _LoopbackSseServer(
        ["robo.slow_move(dx=0.10)\n", "robo.finish(status='success', summary='ok')\n"],
        enable_media=True,
    ) as srv:
        try:
            with build_inference_context(
                InferenceConfig(ruainfer_url=srv.origin)
            ) as ctx:
                be, dec = (
                    ApiStatelessBackend(base_url=srv.url, model="Lento-1.0"),
                    _DualTrackDecider(),
                )
                lp = StatelessCodeLoop(
                    backend=be,
                    output_dir=tmp_path / "r_dt",
                    config=SilkyLoopConfig(
                        max_turns=3, early_done_threshold=None, tail_preplan_lead_s=0.0
                    ),
                    obs_ring=ring,
                    clock=clock,
                    decider=dec,
                    inference_ctx=ctx,
                )
                res = _run(lp, pol, "Dual track.", n=3)
            assert res.stop_reason == "finish"
            chat_reqs = [b for _, p, b in srv.requests if p == "/v1/chat/completions"]
            assert len(chat_reqs) >= 2
            for req in chat_reqs:
                blocks = req["messages"][1]["content"]
                # Planner receives staged PNG image_url blocks and NEVER video_url.
                assert not [b for b in blocks if b["type"] == "video_url"]
                assert len([b for b in blocks if b["type"] == "image_url"]) >= 2
            # Static target image uploaded exactly once across turns via SHA-256 dedup.
            media_posts = [b for _, p, b in srv.requests if p == "/v1/ruainfer/media"]
            assert sum(1 for b in media_posts if b.get("camera") == "target") == 1
            assert any(
                b.get("camera") == "scene_cam" and b.get("media_type") == "video/mp4"
                for b in media_posts
            )
            # Safety gate & observer received staged scene_cam video_url and zero static target PNGs.
            assert dec.calls and all(
                (c["videos"] or c["video_refs"])
                and not c["images"]
                and not c["frame_refs"]
                for c in dec.calls
            )
        finally:
            pol.close()

    # Observer non-contact threshold routing and background thread discipline.
    dt_ring = ObservationRing(size=4)
    dt_ring.push(
        ObsFrame(
            1.0,
            (_PNG,),
            ({"camera": "target", "static": True},),
            videos=(VideoClip("scene_cam", b"mp4-obs", fps=4, num_frames=4),),
        )
    )
    dt_pol = CodePolicyTools(
        _MockRobot(tmp_path / "e_dt"), output_dir=tmp_path / "p_dt"
    )
    calls_tids: list[int] = []

    def _lazy_imgs() -> tuple[list[dict[str, Any]], list[bytes]]:
        calls_tids.append(threading.get_ident())
        return [{"camera": "front"}], [_PNG]

    try:
        dec_dt = _DualTrackDecider()
        obs_cfg = AsyncObserverConfig(
            enabled=True,
            min_step_interval=1,
            contact_window_s=0.05,
            cooldown_s=0.0,
            replan_threshold=0.7,
            non_contact_replan_threshold=0.95,
        )
        obs = AsyncEnvironmentObserver(
            policy=dt_pol, decider=dec_dt, obs_ring=dt_ring, config=obs_cfg
        )
        obs.on_act_completed({"tool": "move_delta", "result": {}}, _lazy_imgs)
        obs.close()
        assert (
            calls_tids == []
        )  # Skips lazy capture because ObservationRing has live video.
        assert (
            obs.verdicts[-1].needs_replan is False
        )  # 0.80 < 0.95 non-contact threshold.

        obs_c = AsyncEnvironmentObserver(
            policy=dt_pol, decider=dec_dt, obs_ring=dt_ring, config=obs_cfg
        )
        assert (
            obs_c.check_mid_stream("robo.grasp()", state={"in_contact": True})
            is not None
        )
        obs_c.on_act_completed(
            {"tool": "grasp", "result": {"contact": True}}, _lazy_imgs
        )
        obs_c.close()
        assert (
            obs_c.verdicts[-1].needs_replan is True
        )  # 0.80 >= 0.70 contact threshold.

        # Empty ObservationRing triggers background get_imgs() off the main thread.
        obs_e = AsyncEnvironmentObserver(
            policy=dt_pol,
            decider=ProprioceptiveLocalDecider(),
            obs_ring=ObservationRing(size=2),
            config=obs_cfg,
        )
        obs_e.on_act_completed({"tool": "move_delta", "result": {}}, _lazy_imgs)
        obs_e.close()
        assert len(calls_tids) == 1 and calls_tids[0] != threading.get_ident()
    finally:
        dt_pol.close()

    # Deferred VideoClip H.264 PyAV encoding & background pre-upload integration.
    clip_d = VideoClip("scene_cam", fps=4, num_frames=4, frames=(rgb_a, rgb_b))
    enc = encode_clip_mp4(clip_d)
    assert b"ftyp" in enc[:32] and encode_clip_mp4(clip_d) is enc

    class _MemInf:
        supports_media_upload = True

        def put_media(self, media_id: str, raw: bytes, **_: Any) -> str:
            assert b"ftyp" in raw[:32]
            return f"file:///dev/shm/{media_id}.mp4"

    up_ring = ObservationRing(size=4)
    with VideoPreUploader(inference_ctx=_MemInf(), max_workers=2) as up_bg:
        up_bg.attach(up_ring)
        df = ObsFrame(
            1.0,
            (_PNG, b"cam1"),
            ({"camera": "target", "static": True}, {"camera": "canvas_cam"}),
            videos=(clip_d,),
        )
        up_ring.push(df)
        assert len(up_bg.resolve_planner_images(df, wait_timeout_s=2.0)[0]) == 2
        assert any(
            v.remote_uploaded for v in up_bg.resolve_videos(df, wait_timeout_s=2.0)
        )
        assert snapshot_video_payloads(df)[0] == ()


def test_tail_preplan_hit_drift_rollback_override_ast_eta_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    # AST-based unstarted ETA classification without hardcoded RoboPaint strings.
    done_t = ActionTiming(1, 0, "robo.move_pose()", exec_start_t=1.0, exec_done_t=3.5)
    queued = [
        Namespace(
            done=threading.Event(),
            timing=ActionTiming(1, 1, "robo.ground(query='x')"),
            stmt=ParsedStatement(1, "p = robo.ground(query='x')"),
        ),
        Namespace(
            done=threading.Event(),
            timing=ActionTiming(1, 2, "robo.pick()"),
            stmt=ParsedStatement(2, "robo.pick()"),
        ),
        Namespace(
            done=threading.Event(),
            timing=ActionTiming(1, 3, "x = 1"),
            stmt=ParsedStatement(3, "x = 1"),
        ),
    ]
    cnt, wall_s = estimate_unstarted_wall_s(queued, [done_t])
    assert cnt == 3 and wall_s == pytest.approx(1.2 + 2.5 + 0.02)

    # 1. Cross-turn tail pre-plan hit: 0 ms inter-turn gap and provisional continuity.
    ring, clock = ObservationRing(size=8), SessionClock()
    ring.push(
        ObsFrame(
            clock.now(),
            (_PNG, b"\x89PNG-live"),
            ({"camera": "target", "static": True}, {"camera": "canvas_cam"}),
            state={"eef_pos": [0.0, 0.0, 0.1]},
            eef_pos=(0.0, 0.0, 0.1),
        )
    )
    rob = _MockRobot(tmp_path / "env_hit", solved=True, ring=ring, clock=clock)
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol_hit", timeout_s=10.0)
    with _LoopbackSseServer(
        [
            "robo.slow_move(dx=0.10, drift_dx=0.0, sleep_s=0.16)\n",
            "robo.finish(status='success', summary='preplan-ok')\n",
        ],
        enable_media=True,
    ) as srv:
        try:
            with build_inference_context(
                InferenceConfig(ruainfer_url=srv.origin)
            ) as ctx:
                lp = StatelessCodeLoop(
                    backend=ApiStatelessBackend(base_url=srv.url, model="Lento-1.0"),
                    output_dir=tmp_path / "r_hit",
                    config=SilkyLoopConfig(
                        max_turns=3, early_done_threshold=None, tail_preplan_lead_s=5.5
                    ),
                    obs_ring=ring,
                    clock=clock,
                    inference_ctx=ctx,
                )
                res = _run(lp, pol, "Paint smoothly.", n=3)
            assert res.stop_reason == "finish" and res.stats["tail_preplan_hits"] == 1
            rep = json.loads(
                (tmp_path / "r_hit" / "stateless" / "report.json").read_text()
            )
            assert rep["history"][1]["statements"] == [
                "robo.finish(status='success', summary='preplan-ok')"
            ]
            preplanned_rows = [
                json.loads(line)
                for line in (tmp_path / "r_hit" / "stateless" / "timings.jsonl")
                .read_text()
                .splitlines()
                if json.loads(line).get("extra", {}).get("tail_preplanned")
            ]
            assert (
                len(preplanned_rows) == 1
                and 0.0 <= preplanned_rows[0]["clocks_ms"]["perception"] < 100.0
            )
        finally:
            pol.close()

    # 2. Hard-coded tricky EEF-drift rollback (0.062 m > 0.035 m) discards stale pre-plan.
    ring_d, clk_d = ObservationRing(size=8), SessionClock()
    ring_d.push(
        ObsFrame(
            clk_d.now(),
            (_PNG,),
            state={"eef_pos": [0.0, 0.0, 0.1]},
            eef_pos=(0.0, 0.0, 0.1),
        )
    )
    rob_d = _MockRobot(tmp_path / "e_drift", ring=ring_d, clock=clk_d)
    pol_d = CodePolicyTools(rob_d, output_dir=tmp_path / "p_drift", timeout_s=10.0)
    with _LoopbackSseServer(
        [
            "robo.slow_move(dx=0.10, drift_dx=0.062, sleep_s=0.14)\n",
            "robo.finish(status='success', summary='stale')\n",
            "robo.finish(status='success', summary='replanned')\n",
        ]
    ) as srv:
        try:
            lp_d = StatelessCodeLoop(
                backend=ApiStatelessBackend(base_url=srv.url, model="Lento-1.0"),
                output_dir=tmp_path / "r_drift",
                config=SilkyLoopConfig(
                    max_turns=3,
                    early_done_threshold=None,
                    tail_preplan_lead_s=5.5,
                    tail_drift_tolerance_m=0.035,
                ),
                obs_ring=ring_d,
                clock=clk_d,
            )
            res_d = _run(lp_d, pol_d, "Drift check.", n=3)
            assert (
                res_d.stats["tail_preplan_discards"] >= 1
                and res_d.stats["tail_preplan_hits"] == 0
            )
            assert res_d.finish_result["summary"] == "replanned"
        finally:
            pol_d.close()

    # 3. User utterance override discards pending pre-plan cleanly.
    ring_u, clk_u = ObservationRing(size=8), SessionClock()
    ring_u.push(
        ObsFrame(
            clk_u.now(),
            (_PNG,),
            state={"eef_pos": [0.0, 0.0, 0.1]},
            eef_pos=(0.0, 0.0, 0.1),
        )
    )
    rob_u = _MockRobot(tmp_path / "e_utt", ring=ring_u, clock=clk_u)
    pol_u = CodePolicyTools(rob_u, output_dir=tmp_path / "p_utt", timeout_s=10.0)
    with _LoopbackSseServer(
        [
            "robo.slow_move(dx=0.10, drift_dx=0.0, sleep_s=0.14)\n",
            "robo.finish(status='success', summary='stale-utt')\n",
            "robo.finish(status='success', summary='steered-utt')\n",
        ]
    ) as srv:
        try:
            lp_u = StatelessCodeLoop(
                backend=ApiStatelessBackend(base_url=srv.url, model="Lento-1.0"),
                output_dir=tmp_path / "r_utt",
                config=SilkyLoopConfig(
                    max_turns=3,
                    enable_instant=False,
                    early_done_threshold=None,
                    tail_preplan_lead_s=5.5,
                ),
                obs_ring=ring_u,
                clock=clk_u,
            )
            q_u: queue.Queue[str | None] = queue.Queue()
            q_u.put("stop and finish now")
            res_u = _run(lp_u, pol_u, "Go.", n=3, input_queue=q_u)
            assert (
                res_u.stats["tail_preplan_discards"] == 1
                and res_u.finish_result["summary"] == "steered-utt"
            )
        finally:
            pol_u.close()

    # 4. Mid-stream preplan exception propagates; empty preplan falls back; tail_preplan_lead_s=0 disables.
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
            if self.calls == 1:
                yield StreamChunk(
                    "robo.slow_move(dx=0.10, drift_dx=0.0, sleep_s=0.16)\n", False
                )
                yield StreamChunk("", True)
                return
            if self.mode == "mid_crash" and self.calls == 2:
                try:
                    yield StreamChunk("x = 1\n", False)
                    time.sleep(0.22)
                    raise RuntimeError("mid-preplan-boom")
                finally:
                    closed_streams.append(True)
            if self.mode == "empty" and self.calls == 2:
                yield StreamChunk("", True)
                return
            yield StreamChunk(
                "robo.finish(status='success', summary='fallback-ok')\n", False
            )
            yield StreamChunk("", True)

    for mode, check in (
        (
            "mid_crash",
            lambda r: (
                r.stop_reason == "finish"
                and any(
                    "mid-preplan-boom" in (m.get("error") or "") for m in r.messages
                )
            ),
        ),
        (
            "empty",
            lambda r: (
                r.stop_reason == "finish" and r.stats["tail_preplan_discards"] == 1
            ),
        ),
    ):
        r_m, c_m = ObservationRing(size=8), SessionClock()
        r_m.push(
            ObsFrame(
                c_m.now(),
                (_PNG,),
                state={"eef_pos": [0.0, 0.0, 0.1]},
                eef_pos=(0.0, 0.0, 0.1),
            )
        )
        p_m = CodePolicyTools(
            _MockRobot(tmp_path / f"e_{mode}", ring=r_m, clock=c_m),
            output_dir=tmp_path / f"p_{mode}",
            timeout_s=10.0,
        )
        try:
            res_m = _run(
                StatelessCodeLoop(
                    backend=_TrickyPreplanBackend(mode),
                    output_dir=tmp_path / f"o_{mode}",
                    config=SilkyLoopConfig(
                        max_turns=3, early_done_threshold=None, tail_preplan_lead_s=5.5
                    ),
                    obs_ring=r_m,
                    clock=c_m,
                ),
                p_m,
                "Go.",
                n=3,
            )
            assert check(res_m)
        finally:
            p_m.close()
    assert closed_streams

    # 5. CLI routing via rpent.cli.main.main (public entrypoint) & build_planner('stateless', ...).
    class _Captured(Exception):
        pass

    captured_kw: dict[str, Any] = {}

    def _fake_build(ptype: str, **kw: Any) -> Any:
        captured_kw["type"] = ptype
        captured_kw.update(kw)
        raise _Captured()

    monkeypatch.setattr(cli_main, "build_planner", _fake_build)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "dummy",
            "--planner",
            "stateless",
            "--base-url",
            "http://127.0.0.1:1/v1",
            "--model",
            "Lento-1.0",
            "--media-upload-url",
            "http://127.0.0.1:9001",
            "--tail-preplan-lead-s",
            "3.25",
            "--no-observer",
            "--observer-replan-threshold",
            "0.85",
            "--observer-non-contact-threshold",
            "0.995",
        ],
    )
    fake_spec = SimpleNamespace(
        name="dummy",
        is_real_robot=False,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
        run_flash=None,
        add_cli_args=lambda *_, **__: None,
        parse_config=lambda a: RunConfig(
            recipe_tag="r",
            output_dir=tmp_path / "cli_run",
            prompt_vars={},
            task_desc={},
            use_memory=False,
        ),
        init_runtime=lambda *_: ([], {}),
        prepare_prompt_vars=None,
        resolve_dashboard=None,
        validate_args=None,
        finalize_run=None,
        supports_no_am=True,
        prompts=SimpleNamespace(render=lambda *_, **__: "p"),
    )
    monkeypatch.setattr(cli_main, "enumerate_robots", lambda: ("dummy",))
    monkeypatch.setattr(cli_main, "get_robot_spec", lambda _: fake_spec)
    monkeypatch.setattr(cli_main, "init_output_dir", lambda p, **_: p)
    monkeypatch.setattr("rpent.cli.policy.nono", lambda: "/usr/bin/nono")
    with pytest.raises(_Captured):
        cli_main.main()
    assert (
        captured_kw["type"] == "stateless"
        and captured_kw["tail_preplan_lead_s"] == 3.25
    )
    assert (
        captured_kw["enable_observer"] is False
        and captured_kw["observer_replan_threshold"] == 0.85
    )
    assert captured_kw["observer_non_contact_threshold"] == 0.995
    built = build_planner(
        "stateless",
        output_dir=tmp_path / "cli_b",
        recipe_tag="r",
        robot_name="m",
        dashboard_events=_Sink(),
        base_url="http://127.0.0.1:1/v1",
        model="Lento-1.0",
        tail_preplan_lead_s=0.0,
        enable_observer=False,
        observer_replan_threshold=0.85,
        observer_non_contact_threshold=0.995,
    )
    with built:
        assert isinstance(built, StatelessCodeLoop)
        assert (
            built._cfg.tail_preplan_lead_s == 0.0
            and built._cfg.enable_observer is False
        )
        assert (
            built._obs_cfg is not None
            and built._obs_cfg.non_contact_replan_threshold == 0.995
        )
    with pytest.raises(ValueError, match="observer_replan_threshold"):
        build_planner(
            "stateless",
            output_dir=tmp_path / "cli_bad",
            recipe_tag="r",
            robot_name="m",
            dashboard_events=_Sink(),
            base_url="http://127.0.0.1:1/v1",
            model="Lento-1.0",
            observer_replan_threshold=1.2,
        )

    from argparse import ArgumentParser

    ap = ArgumentParser()
    add_inference_cli_args(ap)
    assert hasattr(ap.parse_args([]), "ruainfer_url")
    assert sanitize_cli_args({"a": 1, "inference_context": object()}) == {"a": 1}
    assert (
        resolve_cli_inference(Namespace(ruainfer_url=None, base_url=None, model=None))[
            1
        ]
        is None
    )
    assert (
        check_llm(LlmCheckRequest(planner="stateless", model="Lento-1.0")).status
        == "missing_config"
    )
    with _LoopbackSseServer(["ok"]) as srv_chk:
        assert (
            check_llm(
                LlmCheckRequest(
                    planner="stateless", base_url=srv_chk.url, model="Lento-1.0"
                )
            ).ok
            is True
        )
