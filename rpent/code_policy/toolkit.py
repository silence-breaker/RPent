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

"""Planner tools for a Python session borrowing an existing robot toolkit."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from rpent.code_policy.runtime import CodeSession
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture, current_tool_call
from rpent.tools.base import Tool, ToolResult, finish_payload, tool
from rpent.tools.toolkit import ToolCancelled, Toolkit, ToolLimitExceeded
from rpent.utils.logging import get_logger
from rpent.utils.serialization import summarize_wire_for_log

if TYPE_CHECKING:
    from rpent.session import ObservationRing, SessionClock

logger = get_logger("code_policy.toolkit")

MEMORY_TOOLS = frozenset({"read_text_file", "write_text_file", "list_dir"})
OPERATOR_TOOLS = frozenset({"request_scene_reset", "request_operator_verdict"})
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 16 * 1024 * 1024

_ActHook = Callable[
    [dict[str, Any], Callable[[], tuple[list[dict[str, Any]], list[bytes]]]],
    None,
]


class CodePolicyTools(Toolkit):
    """Expose a robot toolkit to planners through one ``python`` tool.

    The underlying robot toolkit remains owned by the caller so finish,
    verdict, memory, and shutdown stay unchanged; this adapter only borrows
    its tool declarations and execution scheduler.
    """

    _capture_observations = False

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        output_dir: Path,
        timeout_s: float = 120.0,
        max_calls: int = 100,
        include_images: bool = True,
        exclude_tools: Iterable[str] = (),
        data_tool_prefix: str | None = "data_",
        finish_any_tool: bool = False,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("code timeout must be finite and positive")
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError("code call budget must be a positive integer")
        self._toolkit = toolkit
        excluded = MEMORY_TOOLS | frozenset(exclude_tools)
        self._declarations = {
            item.name: item
            for item in toolkit.list_tools()
            if item.name not in excluded
        }
        if "python" in self._declarations:
            raise ValueError("Robot tools conflict with the code-policy API")
        self._data_prefix = data_tool_prefix
        pfx = data_tool_prefix
        self._data_declarations: dict[str, Tool] = (
            {
                n: d
                for n, d in self._declarations.items()
                if n not in OPERATOR_TOOLS and n.startswith(pfx) and len(n) > len(pfx)
            }
            if pfx
            else {}
        )
        self._finish_any_tool = bool(finish_any_tool)
        self._include_images = include_images
        self._timeout_s = timeout_s
        self._max_calls = max_calls
        self._output_dir = Path(output_dir) / "code_policy"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._stop: Literal["internal", "external"] | None = None
        self._cancel_error: Exception | None = None
        self._calls = 0
        self._act_call_limit_reached = False
        self._cell_execution_uncertain = False
        self._images: list[bytes] = []
        self._last_result: dict[str, Any] | None = None
        self._finish_result: dict[str, Any] | None = None
        self._on_act_completed: _ActHook | None = None
        self._on_act_started: _ActHook | None = None
        self._on_act_step: (
            Callable[[dict[str, Any], Mapping[str, Any]], None] | None
        ) = None
        self._on_act_finished: Callable[[dict[str, Any]], None] | None = None
        self._active_act_lock = threading.Lock()
        self._active_act_context: dict[str, Any] | None = None
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=toolkit.state,
            memory=None,
        )
        dparams = (
            {
                n.removeprefix(pfx): list(d.args_schema.model_fields)
                for n, d in self._data_declarations.items()
            }
            if pfx
            else {}
        )
        self._session = CodeSession(
            tools=[item.name for item in self.robot_tools()],
            dispatch=self._dispatch,
            workspace=self._output_dir,
            on_interrupt=self._stop_robot,
            data_tools=dparams,
            data_prefix=pfx or "data_",
            finish_any_tool=self._finish_any_tool,
        )

    def _register_common_tools(self) -> None:
        self.add_tool(self.python)
        for declaration in self._declarations.values():
            if declaration.name in OPERATOR_TOOLS:
                self.add_tool(replace(declaration, readonly=False))

    def robot_tools(self) -> tuple[Tool, ...]:
        """Return the original declarations available through the ``robo`` proxy."""
        return tuple(
            item
            for item in self._declarations.values()
            if item.name not in OPERATOR_TOOLS
            and item.name not in self._data_declarations
        )

    def data_tools(self) -> tuple[Tool, ...]:
        """Return declarations exposed through the ``data`` proxy."""
        return tuple(self._data_declarations.values())

    @property
    def data_tool_prefix(self) -> str | None:
        """Return the prefix stripped when binding ``data.<name>`` helpers."""
        return self._data_prefix

    @property
    def max_calls(self) -> int:
        """Maximum robot/data calls permitted within a single executed code cell."""
        return self._max_calls

    def has_underlying_tool(self, name: str) -> bool:
        """Return whether the borrowed toolkit registers ``name``."""
        return any(item.name == name for item in self._toolkit.list_tools())

    def execute_host_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> ToolResult:
        """Invoke a host-only tool through this toolkit's scheduler without budget charge."""
        decl = next((t for t in self._toolkit.list_tools() if t.name == name), None)
        ro = decl.readonly if decl is not None else True
        try:
            with self.tool_operation(readonly=ro, count_tool_call=False):
                self.raise_if_cancelled()
                if decl is None:
                    return ToolResult(data={"error": f"unknown tool: {name}"})
                result = self._toolkit.execute_tool(name, dict(arguments or {}))
        except ToolCancelled as exc:
            err = {"error": str(exc), "code": "tool_cancelled", "interrupted": True}
            return ToolResult(data=err)
        return result if self._include_images else replace(result, images=[])

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the terminal ``_finish`` payload if the session has finished."""
        return dict(self._finish_result) if self._finish_result is not None else None

    @property
    def control_epoch(self) -> int:
        """Return the monotonically increasing control generation counter."""
        return self._session.control_epoch

    @property
    def namespace_epoch(self) -> int:
        """Return how many times the worker namespace has been reset."""
        return self._session.namespace_epoch

    @property
    def current_cell(self) -> int:
        """Return the current cell index in the Python worker."""
        return self._session.cell

    def set_act_completed_hook(self, callback: _ActHook | None) -> None:
        """Register an optional post-ACT callback for asynchronous observation."""
        self._on_act_completed = callback

    def set_act_step_hooks(
        self,
        *,
        on_act_started: _ActHook | None = None,
        on_act_step: Callable[[dict[str, Any], Mapping[str, Any]], None] | None = None,
        on_act_finished: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Register optional mid-ACT lifecycle and per-step observation callbacks."""
        self._on_act_started = on_act_started
        self._on_act_step = on_act_step
        self._on_act_finished = on_act_finished
        self._toolkit.set_act_step_observer(
            self._forward_act_step if on_act_step is not None else None
        )

    def _forward_act_step(self, step_payload: Mapping[str, Any]) -> None:
        hook = self._on_act_step
        if hook is None:
            return
        with self._active_act_lock:
            ctx = self._active_act_context
        if ctx is not None:
            hook(ctx, step_payload)

    def interrupt_cell_for_replan(
        self,
        reason: str,
        *,
        cell: int | None = None,
        epoch: int | None = None,
        grace_timeout_s: float = 1.0,
    ) -> bool:
        """Interrupt the active Python cell losslessly so the planner can replan."""
        return self._session.interrupt_cell_for_replan(
            reason, cell=cell, epoch=epoch, grace_timeout_s=grace_timeout_s
        )

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Sample live RGB observation PNGs from the underlying robot toolkit."""
        return self._toolkit.capture_live_observation_images()

    def solved(self) -> bool | None:
        """Delegate native environment task-completion verdict to the borrowed toolkit."""
        return self._toolkit.solved()

    @property
    def observation_ring(self) -> ObservationRing | None:
        """Return the borrowed toolkit's ``ObservationRing``, if configured."""
        return self._toolkit.observation_ring

    @property
    def session_clock(self) -> SessionClock | None:
        """Return the borrowed toolkit's ``SessionClock``, if configured."""
        return self._toolkit.session_clock

    def workspace_safety_bounds(self) -> Mapping[str, Any] | None:
        """Return workspace safety bounds declared by the borrowed toolkit."""
        return self._toolkit.workspace_safety_bounds()

    def _append_call_log(self, entry: Mapping[str, Any]) -> None:
        line = json.dumps(
            summarize_wire_for_log(dict(entry)), ensure_ascii=False, default=str
        )
        with (self._output_dir / "calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    @tool
    def python(self, code: str) -> ToolResult:
        """Execute Python with the robot API `robo` in a persistent session.

        Args:
            code: Python source. Prefer bounded loops with explicit feedback checks.
        """
        self._calls = 0
        self._act_call_limit_reached = False
        self._cell_execution_uncertain = False
        self._images = []
        self._last_result = None
        self._finish_result = None
        result = self._session.execute(code, timeout_s=self._timeout_s)
        verdict = None if result["interrupted"] else self._finish_result
        self._finish_result = verdict
        execution_uncertain = (
            self._cell_execution_uncertain or self._cancel_error is not None
        )
        result.update(
            primitive_call_count=self._calls,
            act_call_limit_reached=self._act_call_limit_reached,
            last_tool_result=self._last_result,
            finished=verdict is not None,
        )
        (self._output_dir / f"cell_{result['cell']:06d}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        if verdict is not None:
            self._scheduler.cancel(close=True)
            return ToolResult(
                data=verdict,
                images=self._images,
                execution_uncertain=execution_uncertain,
            )
        return ToolResult(
            data=result,
            images=self._images,
            execution_uncertain=execution_uncertain,
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Use Toolkit dispatch, then recover an interrupted Python session."""
        if name in OPERATOR_TOOLS and name in self._tools:
            return self._execute_operator_tool(name, input_dict)
        result = super().execute_tool(name, input_dict)
        if (
            name == "python"
            and result.data.get("cell") is not None
            and (result.data.get("namespace_reset") or result.data.get("interrupted"))
        ):
            self._resume(external=False)
        return result

    def _execute_operator_tool(
        self, name: str, input_dict: dict[str, Any]
    ) -> ToolResult:
        try:
            self._tools[name].args_schema.model_validate(input_dict, strict=True)
        except ValidationError:
            return self._toolkit.execute_tool(name, input_dict)
        try:
            with self.tool_operation(readonly=False):
                self.raise_if_cancelled()
                result = self._toolkit.execute_tool(name, input_dict)
        except ToolLimitExceeded as exc:
            return ToolResult(data={"error": str(exc), "code": "tool_limit"})
        except ToolCancelled as exc:
            return ToolResult(
                data={
                    "error": str(exc),
                    "code": "tool_cancelled",
                    "interrupted": True,
                }
            )
        return result if self._include_images else replace(result, images=[])

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        with self._scheduler.condition:
            if self._scheduler.paused or self._scheduler.closed:
                raise RuntimeError("Code-policy execution was cancelled")
        if name in self._data_declarations:
            return self._dispatch_data(name, arguments)
        if not self._declarations[name].readonly:
            self._images = []
        if self._calls >= self._max_calls:
            self._act_call_limit_reached = True
            raise RuntimeError("Primitive call budget exhausted for this cell")
        self._calls += 1
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._session.cell,
            "call": self._calls,
            "tool": name,
            "arguments": arguments,
        }
        decl = self._declarations[name]
        uoe = (
            (not decl.readonly)
            if decl.uncertain_on_error is None
            else decl.uncertain_on_error
        )
        act_ctx = {
            "cell": self._session.cell,
            "call": self._calls,
            "tool": name,
            "arguments": dict(arguments),
        }
        started_cb = False
        try:
            if any((self._on_act_started, self._on_act_step, self._on_act_finished)):
                with self._active_act_lock:
                    self._active_act_context = act_ctx
                if self._on_act_started is not None:
                    self._on_act_started(
                        dict(act_ctx), self._toolkit.snapshot_observation_images
                    )
                    started_cb = True
            try:
                result = self._execute_robot_call(name, arguments)
            finally:
                with self._active_act_lock:
                    self._active_act_context = None
                if started_cb and self._on_act_finished is not None:
                    self._on_act_finished(dict(act_ctx))
            if result.execution_uncertain:
                self._cell_execution_uncertain = True
            self._last_result = result.to_dict()
            if self._finish_any_tool:
                ok_f = not result.is_error and result.data.get("error") is None
                verdict = (
                    dict(result.data)
                    if ok_f and result.data.get("_finish") is True
                    else None
                )
            else:
                verdict = finish_payload(name, result.data, is_error=result.is_error)
            if verdict is not None:
                self._finish_result = verdict
            entry["result"] = self._last_result
            if self._include_images and result.images:
                images: list[bytes] = []
                size = 0
                for image in result.images[:MAX_IMAGES]:
                    if size + len(image) > MAX_IMAGE_BYTES:
                        break
                    images.append(image)
                    size += len(image)
                self._images = images
            if result.data.get("interrupted") and not self._session.soft_interrupted:
                with self._scheduler.condition:
                    if not self._scheduler.paused:
                        self._stop = "external"
                self._session.cancel()
            elif (
                self._finish_result is None
                and not self._session.soft_interrupted
                and self._on_act_completed is not None
            ):
                entry["elapsed_s"] = time.perf_counter() - started
                c_imgs = list(result.images[:MAX_IMAGES]) if result.images else []
                raw_m = result.data.get("images")
                c_metas = list(raw_m) if isinstance(raw_m, list) else []

                def _provide_images() -> tuple[list[dict[str, Any]], list[bytes]]:
                    if not c_imgs:
                        return self._toolkit.snapshot_observation_images()
                    ms = [
                        dict(c_metas[i])
                        if i < len(c_metas) and isinstance(c_metas[i], dict)
                        else {}
                        for i in range(len(c_imgs))
                    ]
                    return ms, c_imgs

                try:
                    self._on_act_completed(dict(entry), _provide_images)
                except Exception:
                    logger.warning("Async ACT completed hook failed", exc_info=True)
            return None if self._finish_result is not None else self._last_result
        except Exception as exc:
            if uoe:
                self._cell_execution_uncertain = True
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            self._append_call_log(entry)

    def _dispatch_data(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a ``data.<x>`` helper without consuming per-cell ACT budget."""
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._session.cell,
            "kind": "data",
            "tool": name,
            "arguments": arguments,
        }
        try:
            result = self._execute_robot_call(name, arguments)
            if result.execution_uncertain:
                self._cell_execution_uncertain = True
            entry["result"] = payload = result.to_dict()
            return payload
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            self._append_call_log(entry)

    def _execute_robot_call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        parent = current_tool_call.get()
        if parent is None:
            return self._toolkit.execute_tool(name, arguments)

        state = parent.state
        child = ToolCallCapture(
            state,
            state.register_tool_call(
                planner_id=None,
                name=name,
                origin="program",
                arguments=Payload(
                    "rpent.tool_args", arguments, completeness="complete"
                ),
                source_ids={"rpent.parent_tool_call_id": parent.tool_call_id},
            ),
        )
        with child.bind():
            try:
                result = self._toolkit.execute_tool(name, arguments)
            except BaseException as exc:
                if not child.finished:
                    child.finish("failed", f"{type(exc).__name__}: {exc}")
                raise
            if not child.finished:
                child.finish("not_executed", str(result.data.get("error", "")))
            state.update_tool_call(
                child.tool_call_id,
                feedback=Payload(
                    "rpent.tool_result", result.to_dict(), completeness="complete"
                ),
            )
            return result

    def _stop_robot(self) -> None:
        """Pause admission and drain the robot once per worker interruption."""
        with self._scheduler.condition:
            self._stop = self._stop or "internal"
            self._scheduler.cancel()
        try:
            self._toolkit.cancel_active_and_wait()
        except Exception as exc:
            self._cancel_error = exc

    def cancel_active_and_wait(self) -> None:
        """Stop Python and drain its callbacks and underlying physical operations."""
        with self._scheduler.condition:
            self._stop = "external"
        self._session.cancel()
        super().cancel_active_and_wait()
        if self._cancel_error is not None:
            raise RuntimeError("Code-policy robot cancellation failed") from (
                self._cancel_error
            )

    def resume_calls(self) -> None:
        """Resume a drained session; a hard-interrupted worker gets a fresh namespace."""
        self._resume(external=True)

    def _resume(self, *, external: bool) -> None:
        self.wait_for_calls()
        with self._scheduler.condition:
            if (
                self._stop is None
                or self._scheduler.closed
                or (self._stop == "external" and not external)
            ):
                return
            if self._cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from self._cancel_error
            self._session.resume()
            if self._cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from self._cancel_error
            self._toolkit.resume_calls()
            super().resume_calls()
            self._stop = None

    def close(self) -> None:
        """Release code resources, leaving robot finalization to the run owner."""
        self.set_act_step_hooks()
        self._scheduler.cancel(close=True)
        try:
            self.cancel_active_and_wait()
        finally:
            self._session.close()
        self._toolkit.resume_calls()
