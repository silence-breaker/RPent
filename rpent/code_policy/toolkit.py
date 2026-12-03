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
import struct
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field, ValidationError

from rpent.code_policy.runtime import CodeSession
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture, current_tool_call
from rpent.tools.base import Tool, ToolResult, finish_payload, tool
from rpent.tools.toolkit import Toolkit

if TYPE_CHECKING:
    from rpent.planner.grasp_review import GraspReviewer

MEMORY_TOOLS = frozenset({"read_text_file", "write_text_file", "list_dir"})
# Operator requests wait for a person, which can outlast a cell's time limit.
OPERATOR_TOOLS = frozenset({"request_scene_reset", "request_operator_verdict"})
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_REQUESTED_IMAGES = 2
MAX_REQUESTED_IMAGE_BYTES = 2 * 1024 * 1024
MAX_COMPACT_OUTPUT_CHARS = 4096


class CodePolicyTools(Toolkit):
    """Expose code execution without taking ownership of the robot toolkit.

    Python cells and operator requests are serialized at this boundary. Robot
    calls acquire only the underlying toolkit's scheduler, so each primitive
    retains its own validation, observation capture and cancellation semantics.
    A worker timeout or crash resumes automatically once the robot drains; an
    external stop waits for ``resume_calls``.
    """

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        output_dir: Path,
        timeout_s: float = 120.0,
        max_calls: int = 100,
        include_images: bool = True,
        compact_feedback: bool = False,
        stream_feedback: bool = False,
        isolate_planner: bool = False,
        grasp_reviewer: GraspReviewer | None = None,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("code timeout must be finite and positive")
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError("code call budget must be a positive integer")
        self._toolkit = toolkit
        self._declarations = {
            item.name: item
            for item in toolkit.list_tools()
            if item.name not in MEMORY_TOOLS
        }
        self._include_images = include_images
        self._compact_feedback = compact_feedback or stream_feedback
        self._stream_feedback = stream_feedback
        self._isolate_planner = stream_feedback or isolate_planner
        self._grasp_reviewer = grasp_reviewer
        self._grasp_review_used = False
        self._cell_tools: dict[str, Tool] = {}
        if self._compact_feedback and include_images:
            self._cell_tools["request_image"] = self._request_image
        if grasp_reviewer is not None and include_images:
            self._cell_tools["check_grasp"] = self._check_grasp
        if ({"python"} | self._cell_tools.keys()) & self._declarations.keys():
            raise ValueError("Robot tools conflict with the code-policy API")
        self._timeout_s = timeout_s
        self._max_calls = max_calls
        self._output_dir = Path(output_dir) / "code_policy"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._stop: Literal["internal", "external"] | None = None
        self._cancel_error: Exception | None = None
        self._calls = 0
        self._images: list[bytes] = []
        self._requested_images: dict[tuple[int, str], dict[str, Any]] = {}
        self._last_result: dict[str, Any] | None = None
        self._last_tool: str | None = None
        self._finish_result: dict[str, Any] | None = None
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=toolkit.state,
            memory=None,
        )
        self._session = CodeSession(
            tools=[item.name for item in self.robot_tools()],
            dispatch=self._dispatch,
            workspace=self._output_dir,
            on_interrupt=self._stop_robot,
        )

    def _register_common_tools(self) -> None:
        self.add_tool(self.python)
        for declaration in self._declarations.values():
            if declaration.name in OPERATOR_TOOLS:
                self.add_tool(
                    replace(
                        declaration.with_handler(
                            partial(self._request_operator, declaration.name)
                        ),
                        readonly=False,
                    )
                )

    def robot_tools(self) -> tuple[Tool, ...]:
        """Return the declarations available through the Python proxy."""
        declarations = tuple(
            item
            for item in self._declarations.values()
            if item.name not in OPERATOR_TOOLS
        )
        return (*declarations, *self._cell_tools.values())

    @property
    def allow_planner_host_tools(self) -> bool:
        """Limit isolated planner sessions to the RPent toolbox."""
        return not self._isolate_planner and self._toolkit.allow_planner_host_tools

    def initial_planner_observation(
        self, *, requested: bool = False
    ) -> ToolResult | None:
        """Expose the recorded bootstrap observation in stream mode."""
        if not self._stream_feedback or not self._include_images:
            return None
        return self._toolkit.initial_planner_observation(requested=True)

    @tool(name="request_image", readonly=True)
    def _request_image(self, step: int, artifact: str) -> ToolResult:
        """Attach one recorded PNG to this cell's feedback, at native resolution.

        Args:
            step: Observation step. Use the step returned by a robot tool.
            artifact: Exact PNG name from that observation's artifact list.
        """
        try:
            record = self.state.get(step)
            key = record.step_idx, artifact
            if key in self._requested_images:
                return ToolResult(data=self._requested_images[key])
            if len(self._requested_images) >= MAX_REQUESTED_IMAGES:
                return ToolResult(data={"error": "Cell can attach at most two images"})
            if not artifact.endswith(".png") or artifact not in record.artifacts:
                raise FileNotFoundError(artifact)
            path = self.state.artifact_path(artifact, step=record.step_idx)
            remaining = MAX_REQUESTED_IMAGE_BYTES - sum(map(len, self._images))
            with path.open("rb") as file:
                image = file.read(remaining + 1)
            if len(image) > remaining:
                return ToolResult(data={"error": "Cell image budget exceeded (2 MiB)"})
            if len(image) < 24 or image[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR":
                return ToolResult(data={"error": f"Invalid PNG artifact {artifact!r}"})
        except (LookupError, ValueError, OSError) as exc:
            return ToolResult(
                data={"error": f"Image unavailable at step {step}: {exc}"}
            )
        width, height = struct.unpack_from(">II", image, 16)
        metadata = {
            "step": record.step_idx,
            "artifact": artifact,
            "width": width,
            "height": height,
        }
        self._requested_images[key] = metadata
        self._images.append(image)
        return ToolResult(data=metadata)

    @tool(name="check_grasp", readonly=True)
    def _check_grasp(
        self,
        target: Annotated[str, Field(min_length=1, max_length=160)],
        before_step: Annotated[int, Field(ge=0)],
        after_step: Annotated[int, Field(ge=0)],
        artifact: str,
    ) -> ToolResult:
        """Ask a read-only visual reviewer whether the selected target was lifted.

        Args:
            target: Short description of the object already selected for grasping.
            before_step: Observation step immediately before closing the gripper.
            after_step: Current observation step, after the lift.
            artifact: Exact PNG name for the same camera at both steps.
        """

        def uncertain(reason: str) -> ToolResult:
            return ToolResult(data={"verdict": "uncertain", "reason": reason})

        if self._grasp_review_used:
            return uncertain("review_budget_exhausted")
        latest = self.state.latest_record()
        if latest is None or latest.step_idx != after_step or before_step >= after_step:
            return uncertain("stale_or_unordered_evidence")
        try:
            before = self.state.get(before_step)
            episode = latest.extras.get("episode_id")
            if not episode or before.extras.get("episode_id") != episode:
                return uncertain("different_or_unknown_episode")
            if not artifact.endswith(".png") or any(
                artifact not in record.artifacts for record in (before, latest)
            ):
                return uncertain("missing_evidence")
            remaining = MAX_REQUESTED_IMAGE_BYTES
            images = []
            for step in (before_step, after_step):
                with self.state.artifact_path(artifact, step=step).open("rb") as file:
                    image = file.read(remaining + 1)
                if len(image) > remaining:
                    return uncertain("evidence_budget_exceeded")
                if len(image) < 24 or image[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR":
                    return uncertain("invalid_evidence")
                images.append(image)
                remaining -= len(image)
        except (LookupError, OSError, ValueError):
            return uncertain("missing_evidence")
        assert self._grasp_reviewer is not None
        self._grasp_review_used = True
        started = time.perf_counter()
        result = self._grasp_reviewer.check(target, (images[0], images[1]))
        elapsed = time.perf_counter() - started
        if self.state.latest_record() is not latest:
            result = {"verdict": "uncertain", "reason": "stale_evidence"}
        return ToolResult(data={**result, "subplanner_elapsed_s": elapsed})

    @tool
    def python(self, code: str) -> ToolResult:
        """Execute Python with the robot API `robo` in a persistent session.

        Args:
            code: Python source. Prefer bounded loops with explicit feedback checks.
        """
        self._calls = 0
        self._grasp_review_used = False
        self._images = []
        self._requested_images = {}
        self._last_result = None
        self._last_tool = None
        starting_record = self.state.latest_record()
        result = self._session.execute(code, timeout_s=self._timeout_s)
        if (
            self._stream_feedback
            and self._finish_result is None
            and not result["interrupted"]
            and self._calls < self._max_calls
            and (record := self.state.latest_record()) is not None
            and record is not starting_record
            and (summary := self._toolkit.native_completion(record)) is not None
        ):
            self._dispatch(
                "finish",
                {
                    "status": "success",
                    "summary": summary,
                },
            )
        result.update(
            primitive_call_count=self._calls,
            last_tool_result=self._last_result,
            finished=self._finish_result is not None,
        )
        result_path = self._output_dir / f"cell_{result['cell']:06d}.json"
        result_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        if self._finish_result is not None:
            # Planners end on the finish payload; later cells are rejected.
            self._scheduler.cancel(close=True)
            return ToolResult(
                data=self._finish_result,
                images=[] if self._compact_feedback else self._images,
            )
        if self._compact_feedback:
            for channel in ("stdout", "stderr"):
                if len(result[channel]) > MAX_COMPACT_OUTPUT_CHARS:
                    result[channel] = (
                        result[channel][:MAX_COMPACT_OUTPUT_CHARS]
                        + "\n[truncated; full output in the cell log]"
                    )
            record = self.state.latest_record()
            if record is not None:
                result.update(
                    step=record.step_idx,
                    terminated=record.terminated,
                    truncated=record.truncated,
                )
            if self._last_result is not None:
                result["last_tool_result"] = {
                    "tool": self._last_tool,
                    **{
                        key: self._last_result[key]
                        for key in (
                            "error",
                            "code",
                            "success",
                            "interrupted",
                            "next_action",
                            "found",
                            "world_error",
                            "step",
                        )
                        if key in self._last_result
                    },
                }
            if self._requested_images:
                result["images"] = list(self._requested_images.values())
        return ToolResult(data=result, images=self._images)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Use Toolkit dispatch, then recover an interrupted Python session."""
        result = super().execute_tool(name, input_dict)
        if name == "python" and result.data.get("namespace_reset"):
            # Resume only after Toolkit has released the active cell.
            self._resume(external=False)
        return result

    def _request_operator(self, name: str, **arguments: Any) -> ToolResult:
        result = self._toolkit.execute_tool(name, arguments)
        return result if self._include_images else ToolResult(data=result.data)

    def _capture_state(
        self,
        name: str,
        input_dict: dict[str, Any],
        native: ToolResult,
        elapsed_s: float,
    ) -> ToolResult:
        # Each primitive already captures and publishes its own observation.
        return native

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._scheduler.condition:
            if self._scheduler.paused or self._scheduler.closed:
                raise RuntimeError("Code-policy execution was cancelled")
        if self._finish_result is not None:
            raise RuntimeError("The task has finished; no further robot calls")
        if (
            not self._compact_feedback
            and name not in self._cell_tools
            and not self._declarations[name].readonly
        ):
            self._images = []
        if self._calls >= self._max_calls:
            raise RuntimeError("Primitive call budget exhausted for this cell")
        self._calls += 1
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._session.cell,
            "call": self._calls,
            "tool": name,
            "arguments": arguments,
        }
        try:
            if cell_tool := self._cell_tools.get(name):
                try:
                    params = cell_tool.args_schema.model_validate(
                        arguments, strict=True
                    )
                except ValidationError:
                    entry["result"] = {"error": f"bad arguments for {name}"}
                else:
                    entry["result"] = cell_tool(**params.model_dump()).data
                return entry["result"]
            result = self._execute_robot_call(name, arguments)
            self._last_result = result.to_dict()
            self._last_tool = name
            if verdict := finish_payload(name, result.data, is_error=result.is_error):
                self._finish_result = verdict
            entry["result"] = self._last_result
            if self._include_images and not self._compact_feedback and result.images:
                images = []
                size = 0
                for image in result.images[:MAX_IMAGES]:
                    if size + len(image) > MAX_IMAGE_BYTES:
                        break
                    images.append(image)
                    size += len(image)
                self._images = images
            if result.data.get("interrupted"):
                with self._scheduler.condition:
                    # A robot-side stop is external unless this toolkit paused.
                    if not self._scheduler.paused:
                        self._stop = "external"
                self._session.cancel()
            return self._last_result
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            with (self._output_dir / "calls.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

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
                child.finish(
                    "cancelled"
                    if result.data.get("code") == "tool_cancelled"
                    else "failed",
                    str(result.data.get("error", "")),
                )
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
        """Resume a drained session; an interrupted worker gets a fresh namespace."""
        self._resume(external=True)

    def _resume(self, *, external: bool) -> None:
        with self._scheduler.condition:
            calls = [*self._scheduler.pending, *self._scheduler.active]
        self._scheduler.wait(calls)
        with self._scheduler.condition:
            if (
                self._stop is None
                or self._scheduler.closed
                or (self._stop == "external" and not external)
            ):
                return
            if self._cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from self._cancel_error
            self._toolkit.resume_calls()
            self._session.resume()
            super().resume_calls()
            self._stop = None

    def close(self) -> None:
        """Release code resources, leaving robot finalization to the run owner."""
        self._scheduler.cancel(close=True)
        try:
            self.cancel_active_and_wait()
        finally:
            self._session.close()
        # The original toolkit remains available to operator verdict/recipe hooks.
        self._toolkit.resume_calls()
