# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""A tool-free Claude process for bounded visual grasp checks."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Any

import anyio

from rpent.planner.utils.sdk import json_object
from rpent.utils.logging import get_logger

logger = get_logger("grasp_review")

SYSTEM_PROMPT = (
    "Compare two frames of one grasp. Decide whether the described target moved "
    "with the gripper and is held after lifting. If it stayed behind or the gripper "
    "is visibly empty, answer not_held. Select uncertain for occlusion, ambiguous "
    "identity or insufficient evidence. Reply with exactly one JSON object with "
    'key "verdict" and value "held", "not_held" or "uncertain".'
)


@dataclass(frozen=True)
class _Request:
    target: str
    images: tuple[bytes, bytes]
    result: Future[dict[str, Any]]


async def _evidence(request: _Request) -> AsyncIterator[dict[str, Any]]:
    content = [{"type": "text", "text": json.dumps({"target": request.target})}]
    for label, image in zip(("Before grasp", "After lift"), request.images):
        content.extend(
            [
                {"type": "text", "text": label},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(image).decode("ascii"),
                    },
                },
            ]
        )
    yield {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": None,
    }


class GraspReviewer:
    """Own one warm SDK client in a dedicated task, with a fresh history per check."""

    def __init__(self, model: str, *, timeout_s: float = 8.0) -> None:
        self._model = model
        self._timeout_s = timeout_s
        self._disabled = Event()
        self._requests: SimpleQueue[_Request | None] = SimpleQueue()
        self._thread = Thread(target=self._run, name="rpent-grasp-review", daemon=True)
        self._thread.start()

    def check(self, target: str, images: tuple[bytes, bytes]) -> dict[str, Any]:
        """Return one verdict, including a reason when the request cannot be judged."""
        if self._disabled.is_set():
            return {"verdict": "uncertain", "reason": "reviewer_unavailable"}
        future: Future[dict[str, Any]] = Future()
        self._requests.put(_Request(target, images, future))
        try:
            return future.result(timeout=self._timeout_s)
        except FutureTimeout:
            self._disabled.set()
            future.cancel()
            return {"verdict": "uncertain", "reason": "timeout"}

    def close(self) -> None:
        """Stop the worker and release the isolated Claude client."""
        self._requests.put(None)
        self._thread.join()

    def _run(self) -> None:
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        try:
            await self._serve_client()
        except Exception as exc:
            self._disabled.set()
            logger.warning("Visual grasp reviewer disabled: %s", type(exc).__name__)
            # Outstanding and future requests get a bounded fallback until close.
            while (request := await asyncio.to_thread(self._requests.get)) is not None:
                if request.result.set_running_or_notify_cancel():
                    request.result.set_result(
                        {"verdict": "uncertain", "reason": "reviewer_unavailable"}
                    )

    async def _serve_client(self) -> None:
        from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage

        async def turn(client, prompt):
            await client.query(prompt)
            async for message in client.receive_response():
                if isinstance(message, ResultMessage) and not message.is_error:
                    return message
            raise RuntimeError("Claude grasp review did not return a successful result")

        with TemporaryDirectory(prefix="rpent-grasp-review-") as cwd:
            options = ClaudeAgentOptions(
                cwd=cwd,
                model=self._model,
                system_prompt=SYSTEM_PROMPT,
                tools=[],
                mcp_servers={},
                strict_mcp_config=True,
                setting_sources=[],
                max_turns=1,
                thinking={"type": "disabled"},
                extra_args={"no-session-persistence": None},
                env={"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
            )
            # The SDK enters and exits its AnyIO task group in this task.
            async with ClaudeSDKClient(options=options) as client:
                session_id = None
                while (
                    request := await asyncio.to_thread(self._requests.get)
                ) is not None:
                    if not request.result.set_running_or_notify_cancel():
                        continue
                    try:
                        with anyio.fail_after(self._timeout_s):
                            fresh_id = None
                            if session_id is not None:
                                cleared = await turn(client, "/clear")
                                fresh_id = cleared.session_id
                                if (
                                    not fresh_id
                                    or fresh_id == session_id
                                    or cleared.duration_api_ms
                                ):
                                    raise RuntimeError(
                                        "Claude did not clear the review history"
                                    )
                            result = await turn(client, _evidence(request))
                            if not result.session_id or (
                                fresh_id is not None and result.session_id != fresh_id
                            ):
                                raise RuntimeError(
                                    "Claude used the wrong review session"
                                )
                    except Exception as exc:
                        self._disabled.set()
                        reason = (
                            "timeout"
                            if isinstance(exc, TimeoutError)
                            else "review_failed"
                        )
                        request.result.set_result(
                            {"verdict": "uncertain", "reason": reason}
                        )
                        raise
                    session_id = result.session_id
                    data = json_object(result.result)
                    if (
                        data is not None
                        and set(data) == {"verdict"}
                        and data["verdict"] in ("held", "not_held", "uncertain")
                    ):
                        request.result.set_result(data)
                    else:
                        request.result.set_result(
                            {"verdict": "uncertain", "reason": "invalid_response"}
                        )
