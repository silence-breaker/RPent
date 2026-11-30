# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

from contextlib import closing

import claude_agent_sdk

from rpent.planner.grasp_review import GraspReviewer


def test_grasp_review_reuses_client_and_clears_history(monkeypatch):
    requests = []
    connections = []

    class Client:
        def __init__(self, options):
            assert options.tools == []
            assert options.mcp_servers == {} and options.strict_mcp_config
            assert options.setting_sources == []
            assert "no-session-persistence" in options.extra_args
            self.session_id = "first"

        async def __aenter__(self):
            connections.append(self)
            return self

        async def __aexit__(self, *args):
            pass

        async def query(self, prompt):
            self.clearing = prompt == "/clear"
            if self.clearing:
                requests.append(prompt)
                if len(requests) == 2:
                    self.session_id = "second"
            else:
                [message] = [message async for message in prompt]
                content = message["message"]["content"]
                requests.append(content[0]["text"])
                assert [item["type"] for item in content].count("image") == 2

        async def receive_response(self):
            yield claude_agent_sdk.ResultMessage(
                subtype="success",
                duration_ms=1,
                duration_api_ms=0 if self.clearing else 1,
                is_error=False,
                num_turns=0 if self.clearing else 1,
                session_id=self.session_id,
                result=None if self.clearing else '{"verdict":"held"}',
            )

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", Client)
    with closing(GraspReviewer("test-model")) as reviewer:
        assert reviewer.check("first target", (b"a", b"b")) == {"verdict": "held"}
        assert reviewer.check("second target", (b"a", b"b")) == {"verdict": "held"}
        assert reviewer.check("third target", (b"a", b"b")) == {
            "verdict": "uncertain",
            "reason": "review_failed",
        }
    assert len(connections) == 1
    assert requests == [
        '{"target": "first target"}',
        "/clear",
        '{"target": "second target"}',
        "/clear",
    ]
