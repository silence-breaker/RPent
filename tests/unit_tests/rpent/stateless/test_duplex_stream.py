# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the full-duplex streaming backend on dev/rpent-lento's StatelessCodeLoop."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from rpent.cli.stateless import (
    add_stateless_cli_args,
    apply_stateless_cli_defaults,
    validate_stateless_args,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.prompt.stateless_code import (
    QWEN_PYTHON_FORMAT,
    adapt_stateless_system_prompt,
)
from rpent.session import EnvState
from rpent.stateless import (
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    StatelessCodeLoop,
    StreamingApiStatelessBackend,
    TurnImage,
)
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

_PNG = b"\x89PNG\r\n\x1a\n"
_SYS = "Use the registered `python(code=...)` tool to submit."


class _FakeDuplexRobot(Toolkit):
    def __init__(self, root: Path, *, move_sleep_s: float = 0.05) -> None:
        self.calls: list[str] = []
        self.pose_done_times: list[float] = []
        self._move_sleep_s = move_sleep_s
        self.move_started = threading.Event()
        self.fail_called = threading.Event()
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.add_tools((self.observe, self.move_pose, self.fail_action))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return observation with one camera frame."""
        return ToolResult(
            data={
                "state": {
                    "observation_id": "obs_1",
                    "robot": {"eef_pos": [0.0, 0.0, 0.3]},
                },
                "images": [
                    {
                        "camera": "agentview",
                        "observation_id": "obs_1",
                        "width": 64,
                        "height": 64,
                    }
                ],
            },
            images=[_PNG],
        )

    @tool(readonly=False)
    def move_pose(self, xyz: list[float]) -> ToolResult:
        """Move robot pose and signal overlap event."""
        self.calls.append(f"move_pose:{xyz}")
        self.move_started.set()
        time.sleep(self._move_sleep_s)
        self.pose_done_times.append(time.monotonic())
        return ToolResult(
            data={
                "result": {"status": "completed", "final_eef_pos": xyz},
                "state": {
                    "observation_id": f"obs_{len(self.calls)}",
                    "robot": {"eef_pos": xyz},
                },
            }
        )

    @tool(readonly=False)
    def fail_action(self) -> ToolResult:
        """Raise an error for mid-stream abort verification."""
        self.calls.append("fail_action")
        self.fail_called.set()
        raise RuntimeError("boom")

    @tool(readonly=True)
    def finish(self, status: str = "success", summary: str = "") -> ToolResult:
        """Finish episode."""
        self.calls.append(f"finish:{status}")
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish",
            }
        )

    def get_env_state(
        self, *, command: Any, result: Any, elapsed_s: float
    ) -> ToolResult:
        del command, elapsed_s
        return ToolResult(data=result)


def _sse_tool_chunk(
    args_fragment: str, *, call_id: str | None = None, name: str | None = None
) -> bytes:
    fn: dict[str, Any] = {"arguments": args_fragment}
    if name is not None:
        fn["name"] = name
    tc: dict[str, Any] = {"index": 0, "function": fn}
    if call_id is not None:
        tc["id"] = call_id
    return f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [tc]}}]})}\n\n".encode(
        "utf-8"
    )


def _sse_code_chunk(code: str, call_id: str) -> bytes:
    return _sse_tool_chunk(json.dumps({"code": code}), call_id=call_id, name="python")


@contextmanager
def _sse_server(
    on_post: Callable[[BaseHTTPRequestHandler, int, dict[str, Any]], None],
) -> Iterator[str]:
    lock = threading.Lock()
    counter = {"n": 0}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(raw.decode("utf-8")) if raw else {}
            with lock:
                idx = counter["n"]
                counter["n"] += 1
            on_post(self, idx, body)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}/v1"
    finally:
        srv.shutdown()
        srv.server_close()


def _send_sse_headers(
    handler: BaseHTTPRequestHandler, *, chunked: bool = False
) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    if chunked:
        handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()


def _run_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    base_url: str,
    *,
    name: str,
    move_sleep_s: float = 0.05,
    duplex_pipeline: str = "off",
    turn_retry_backoff_s: float = 0.0,
) -> tuple[_FakeDuplexRobot, Any, Path]:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    rob = _FakeDuplexRobot(tmp_path / f"env_{name}", move_sleep_s=move_sleep_s)
    pol = CodePolicyTools(rob, output_dir=tmp_path / f"pol_{name}", max_calls=32)
    out = tmp_path / f"out_{name}"
    try:
        be = StreamingApiStatelessBackend(
            base_url=base_url, model_name="RLinf/Lento-1.0-Qwen"
        )
        loop = StatelessCodeLoop(
            backend=be,
            output_dir=out,
            max_cells=5,
            duplex_pipeline=duplex_pipeline,
            turn_retry_backoff_s=turn_retry_backoff_s,
        )
        res = loop.solve(
            system_prompt=_SYS,
            user_message=name,
            toolkit=pol,
            max_turns=5,
        )
        return rob, res, out / "stateless"
    finally:
        pol.close()


def test_streaming_backend_wire_parity_with_api() -> None:
    be = StreamingApiStatelessBackend(
        base_url="http://127.0.0.1:8000/v1",
        model_name="RLinf/Lento-1.0-Qwen3.5",
    )
    sys_prompt = adapt_stateless_system_prompt(
        f"{_SYS}\nEXECUTION LIMITS: {{}}",
        transport=be.transport_name,
        model=be.model_name,
    )
    assert QWEN_PYTHON_FORMAT.strip() in sys_prompt
    img = TurnImage(label="Current camera: agentview", png_bytes=_PNG)
    body = be._build_body(sys_prompt, '{"turn":1}', [img])
    assert body["model"] == "RLinf/Lento-1.0-Qwen3.5"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["tool_choice"] == "auto"
    assert body["parallel_tool_calls"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "temperature" not in body
    assert body["tools"][0]["function"]["name"] == PYTHON_TOOL_NAME
    assert body["tools"][0]["function"]["parameters"] == PYTHON_TOOL_SCHEMA
    assert "maxLength" not in PYTHON_TOOL_SCHEMA["properties"]["code"]
    assert body["messages"][0] == {"role": "system", "content": sys_prompt}
    uc = body["messages"][1]["content"]
    assert isinstance(uc, list) and len(uc) == 3
    assert uc[0] == {"type": "text", "text": '{"turn":1}'}
    assert uc[1] == {"type": "text", "text": "Current camera: agentview"}
    assert uc[2]["type"] == "image_url"


def test_duplex_stateless_loop_overlaps_execution_and_preserves_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overlap_confirmed = {"ok": False}
    rob_ref: list[_FakeDuplexRobot] = []

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del idx, body
        _send_sse_headers(h)
        h.wfile.write(
            _sse_tool_chunk(
                '{"code": "x = 0.1\\nrobo.move_pose(xyz=[x, 0.2, 0.9])\\n',
                call_id="call_1",
                name="python",
            )
        )
        h.wfile.flush()
        overlap_confirmed["ok"] = rob_ref[0].move_started.wait(timeout=3.0)
        time.sleep(0.08)
        h.wfile.write(
            _sse_tool_chunk(
                'robo.finish(status=\\"success\\", summary=\\"duplex\\")\\n"}'
            )
        )
        usage = {
            "choices": [],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 80},
            },
        }
        h.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode("utf-8"))
        h.wfile.flush()

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    rob = _FakeDuplexRobot(tmp_path / "env")
    rob_ref.append(rob)
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol", max_calls=32)
    try:
        with _sse_server(_handle) as url:
            be = StreamingApiStatelessBackend(
                base_url=url, model_name="RLinf/Lento-1.0-Qwen"
            )
            loop = StatelessCodeLoop(
                backend=be, output_dir=tmp_path / "out", max_cells=4
            )
            assert loop.duplex_pipeline == "off"
            res = loop.solve(
                system_prompt=_SYS,
                user_message="Move and finish",
                toolkit=pol,
                max_turns=4,
            )
        assert overlap_confirmed["ok"] is True
        assert res.stop_reason == "finish"
        assert (
            res.finish_result is not None and res.finish_result["status"] == "success"
        )
        assert rob.calls == ["move_pose:[0.1, 0.2, 0.9]", "finish:success"]
        rep = json.loads(
            (tmp_path / "out" / "stateless" / "duplex_report.json").read_text("utf-8")
        )
        assert rep["statements_executed"] == 2
        assert rep["coalesced_statements"] == 1
        assert rep["overlap"]["total_overlap_saved_ms"] > 0
        t1 = json.loads(
            (tmp_path / "out" / "stateless" / "turn_0001.json").read_text("utf-8")
        )
        assert t1["execution"]["cell_id"] == "cell_000001"
        assert t1["execution"]["primitive_call_count"] == 2
        assert "x = 0.1" in t1["code"] and "robo.finish" in t1["code"]
        assert res.stats["total_input_tokens"] == 120
        assert res.stats["total_cached_input_tokens"] == 80
    finally:
        pol.close()


def test_duplex_mid_stream_abort_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rob_ref: list[_FakeDuplexRobot] = []

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del body
        _send_sse_headers(h)
        try:
            if idx == 0:
                h.wfile.write(
                    _sse_tool_chunk(
                        '{"code": "robo.fail_action(); raise RuntimeError(\\"boom\\")\\n',
                        call_id="c0",
                        name="python",
                    )
                )
                h.wfile.flush()
                rob_ref[0].fail_called.wait(timeout=3.0)
                time.sleep(0.15)
                h.wfile.write(
                    _sse_tool_chunk('robo.move_pose(xyz=[0.9, 0.9, 0.9])\\n"}')
                )
            else:
                h.wfile.write(
                    _sse_code_chunk(
                        'robo.finish(status="success", summary="recovered")\n', "c1"
                    )
                )
            h.wfile.write(b"data: [DONE]\n\n")
            h.wfile.flush()
        except OSError:
            return

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    rob = _FakeDuplexRobot(tmp_path / "env_abort")
    rob_ref.append(rob)
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol_abort", max_calls=32)
    try:
        with _sse_server(_handle) as url:
            be = StreamingApiStatelessBackend(
                base_url=url, model_name="RLinf/Lento-1.0-Qwen"
            )
            res = StatelessCodeLoop(
                backend=be, output_dir=tmp_path / "out_abort", max_cells=4
            ).solve(
                system_prompt=_SYS,
                user_message="Recover from failure",
                toolkit=pol,
                max_turns=4,
            )
        assert res.stop_reason == "finish"
        assert rob.calls == ["fail_action", "finish:success"]
        t1 = json.loads(
            (tmp_path / "out_abort" / "stateless" / "turn_0001.json").read_text("utf-8")
        )
        assert t1["execution"]["exception"] is not None
        assert t1["duplex"]["stream_aborted"] is True
    finally:
        pol.close()


def test_blank_line_inside_a_loop_runs_the_whole_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = (
        "for z in [0.1, 0.2]:\n"
        "    robo.move_pose(xyz=[0.0, 0.0, z])\n"
        "\n"
        "    robo.move_pose(xyz=[0.5, 0.0, z])\n"
        'robo.finish(status="success", summary="stacked")'
    )

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del idx, body
        _send_sse_headers(h)
        h.wfile.write(_sse_code_chunk(code, "c0") + b"data: [DONE]\n\n")
        h.wfile.flush()

    with _sse_server(_handle) as url:
        rob, res, st = _run_loop(tmp_path, monkeypatch, url, name="blank_line")
    assert res.stop_reason == "finish"
    assert rob.calls == [
        "move_pose:[0.0, 0.0, 0.1]",
        "move_pose:[0.5, 0.0, 0.1]",
        "move_pose:[0.0, 0.0, 0.2]",
        "move_pose:[0.5, 0.0, 0.2]",
        "finish:success",
    ]
    assert json.loads((st / "turn_0001.json").read_text("utf-8"))["code"] == code


@pytest.mark.parametrize("duplex_pipeline", ["off", "adaptive"])
@pytest.mark.parametrize(
    ("broken", "error_type"),
    [
        ("robo.move_pose(xyz=[0.4, 0.5, 0.6)", "SyntaxError"),
        ("    robo.move_pose(xyz=[0.4, 0.5, 0.6])", "IndentationError"),
    ],
)
def test_code_that_does_not_parse_is_reported_to_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broken: str,
    error_type: str,
    duplex_pipeline: str,
) -> None:
    code = f"robo.move_pose(xyz=[0.1, 0.2, 0.3])\nheight = 0.6\n{broken}"

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del idx
        told = error_type in json.dumps(body["messages"])
        reply = 'robo.finish(status="success")' if told else code
        _send_sse_headers(h)
        try:
            h.wfile.write(_sse_code_chunk(reply, "c0") + b"data: [DONE]\n\n")
            h.wfile.flush()
        except OSError:
            return

    with _sse_server(_handle) as url:
        rob, res, st = _run_loop(
            tmp_path,
            monkeypatch,
            url,
            name="broken",
            duplex_pipeline=duplex_pipeline,
        )
    assert res.stop_reason == "finish"
    assert rob.calls == ["move_pose:[0.1, 0.2, 0.3]", "finish:success"]
    t1 = json.loads((st / "turn_0001.json").read_text("utf-8"))
    assert t1["code"] == code
    assert t1["execution"]["exception"]["type"] == error_type


def test_program_without_a_streamed_statement_runs_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = 'summary = "<think>"\nrobo.finish(status="success", summary=summary)'

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del idx, body
        _send_sse_headers(h)
        h.wfile.write(_sse_code_chunk(code, "c0") + b"data: [DONE]\n\n")
        h.wfile.flush()

    with _sse_server(_handle) as url:
        rob, res, st = _run_loop(tmp_path, monkeypatch, url, name="whole")
    assert res.stop_reason == "finish"
    assert rob.calls == ["finish:success"]
    t1 = json.loads((st / "turn_0001.json").read_text("utf-8"))
    assert t1["execution"]["exception"] is None


def test_reply_cut_by_the_token_limit_stops_as_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del idx, body
        _send_sse_headers(h)
        h.wfile.write(
            _sse_tool_chunk(
                '{"code": "robo.move_pose(xyz=[0.1, ', call_id="c0", name="python"
            )
        )
        end = {"choices": [{"delta": {}, "finish_reason": "length"}]}
        h.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode("utf-8"))
        h.wfile.flush()

    with _sse_server(_handle) as url:
        rob, res, _ = _run_loop(tmp_path, monkeypatch, url, name="truncated")
    assert res.stop_reason == "response_truncated"
    assert rob.calls == []


def test_cli_stateless_backend_stream_validation() -> None:
    parser = argparse.ArgumentParser()
    add_stateless_cli_args(parser)
    apply_stateless_cli_defaults(
        parser, argparse.Namespace(planner="stateless"), ["--planner", "stateless"]
    )
    parsed = parser.parse_args([])
    assert parsed.duplex_pipeline == "off"
    args = argparse.Namespace(
        planner="stateless",
        stateless_backend="stream",
        policy_mode="code",
        explore=False,
        base_url="http://127.0.0.1:8000/v1",
        model="RLinf/Lento-1.0",
        stateless_tool_choice="auto",
        model_settings=None,
        async_observer=False,
    )
    validate_stateless_args(
        args,
        argv=[
            "--planner",
            "stateless",
            "--stateless-backend",
            "stream",
            "--duplex-pipeline",
            "adaptive",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "RLinf/Lento-1.0",
        ],
    )
    with pytest.raises(ValueError, match="requires --stateless-backend stream"):
        validate_stateless_args(
            argparse.Namespace(**{**vars(args), "stateless_backend": "api"}),
            argv=[
                "--planner",
                "stateless",
                "--stateless-backend",
                "api",
                "--duplex-pipeline",
                "adaptive",
            ],
        )


def test_duplex_consecutive_turns_no_keepalive_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn_headers: list[str | None] = []

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del body
        conn_headers.append(h.headers.get("Connection"))
        _send_sse_headers(h, chunked=True)
        code = (
            "robo.move_pose(xyz=[0.1, 0.2, 0.9])\n"
            if idx == 0
            else 'robo.finish(status="success", summary="consec")\n'
        )
        for part in (_sse_code_chunk(code, f"call_t{idx + 1}"), b"data: [DONE]\n\n"):
            h.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
            h.wfile.flush()
        h.wfile.write(b"0\r\n\r\n")
        h.wfile.flush()

    with _sse_server(_handle) as url:
        rob, res, st = _run_loop(tmp_path, monkeypatch, url, name="consec")
    assert res.stop_reason == "finish"
    assert rob.calls == ["move_pose:[0.1, 0.2, 0.9]", "finish:success"]
    assert conn_headers == ["close", "close"]
    t2 = json.loads((st / "turn_0002.json").read_text("utf-8"))
    assert t2["transient_retries"] == 0
    assert len(t2["turn_attempts"]) == 1


def test_inter_turn_pipeline_overlaps_multi_act_robopaint_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    req_times: list[float] = []
    scripts = [
        "for i in range(2):\n    robo.move_pose(xyz=[0.1 * i, 0.2, 0.9])\n",
        "for i in range(2):\n    robo.move_pose(xyz=[0.2 + 0.1 * i, 0.2, 0.9])\n",
        'robo.finish(status="success", summary="pipelined")\n',
    ]

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del body
        req_times.append(time.monotonic())
        _send_sse_headers(h)
        try:
            time.sleep(0.05 if idx == 0 else 0.08)
            h.wfile.write(_sse_code_chunk(scripts[min(idx, 2)], f"pipe_t{idx + 1}"))
            h.wfile.write(b"data: [DONE]\n\n")
            h.wfile.flush()
        except OSError:
            return

    with _sse_server(_handle) as url:
        rob, res, st = _run_loop(
            tmp_path,
            monkeypatch,
            url,
            name="pipe",
            move_sleep_s=0.12,
            duplex_pipeline="adaptive",
        )
    assert res.stop_reason == "finish"
    assert len(req_times) == 3
    assert req_times[1] < rob.pose_done_times[1]
    assert req_times[2] < rob.pose_done_times[3]
    rep = json.loads((st / "duplex_report.json").read_text("utf-8"))
    pipe = rep["inter_turn_pipeline"]
    assert pipe["launched"] >= 2
    assert pipe["committed"] >= 2
    assert pipe["total_inter_turn_overlap_ms"] > 0
    assert rep["total_overlap_ms"] >= pipe["total_inter_turn_overlap_ms"]
    t2 = json.loads((st / "turn_0002.json").read_text("utf-8"))
    assert t2["duplex"]["inter_turn_speculated"] is True
    assert t2["duplex"]["inter_turn_overlap_ms"] > 0


def test_inter_turn_pipeline_discards_on_act_error_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_started = threading.Event()

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del body
        _send_sse_headers(h)
        try:
            if idx == 0:
                code = "robo.move_pose(xyz=[0.1, 0.2, 0.3])\n\nrobo.fail_action()\n"
            elif idx == 1:
                spec_started.set()
                time.sleep(0.05)
                code = "robo.move_pose(xyz=[0.9, 0.9, 0.9])\n"
            else:
                code = 'robo.finish(status="success", summary="recovered")\n'
            h.wfile.write(_sse_code_chunk(code, f"err_t{idx + 1}"))
            h.wfile.write(b"data: [DONE]\n\n")
            h.wfile.flush()
        except OSError:
            return

    with _sse_server(_handle) as url:
        rob, res, st = _run_loop(
            tmp_path,
            monkeypatch,
            url,
            name="pipe_err",
            move_sleep_s=0.15,
            duplex_pipeline="adaptive",
        )
    assert res.stop_reason == "finish"
    assert "move_pose:[0.9, 0.9, 0.9]" not in rob.calls
    assert "fail_action" in rob.calls and "finish:success" in rob.calls
    pipe = json.loads((st / "duplex_report.json").read_text("utf-8"))[
        "inter_turn_pipeline"
    ]
    assert spec_started.is_set()
    assert pipe["discarded"] >= 1 and pipe["committed"] == 0


def test_inter_turn_pipeline_discards_on_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    req_count = {"n": 0}

    def _handle(h: BaseHTTPRequestHandler, idx: int, body: dict[str, Any]) -> None:
        del idx, body
        req_count["n"] += 1
        _send_sse_headers(h)
        code = 'robo.move_pose(xyz=[0.1, 0.2, 0.3])\n\nrobo.finish(status="success", summary="done")\n'
        h.wfile.write(_sse_code_chunk(code, "fin_t1"))
        h.wfile.write(b"data: [DONE]\n\n")
        h.wfile.flush()

    with _sse_server(_handle) as url:
        _, res, st = _run_loop(
            tmp_path, monkeypatch, url, name="pipe_fin", duplex_pipeline="adaptive"
        )
    assert res.stop_reason == "finish"
    assert req_count["n"] == 1
    assert (
        json.loads((st / "duplex_report.json").read_text("utf-8"))[
            "inter_turn_pipeline"
        ]["launched"]
        == 0
    )


def test_robopaint_stream_prompt_mentions_incremental_execution() -> None:
    from robots.robopaint.lento.prompts import build_robopaint_prompt_bundle

    bundle = build_robopaint_prompt_bundle()
    base = {"policy_mode": "code", "planner": "stateless", "transport": "api"}
    stream_text = bundle.render(
        "system", variables={**base, "stateless_backend": "stream"}
    )
    assert "The host executes it only after the model turn ends." not in stream_text
    assert "execute incrementally" in stream_text and "python(code=...)" in stream_text
    api_text = bundle.render("system", variables={**base, "stateless_backend": "api"})
    assert "The host executes it only after the model turn ends." in api_text
