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

"""Statement framing tests for the incremental parser."""

import ast
import json

import pytest

from rpent.utils.streaming import IncrementalStatementParser

BLOCKS_WITH_BLANK_LINES = {
    "for": """\
for z in [0.1, 0.2]:
    robo.move_pose(xyz=[0, 0, z])

    robo.set_gripper(open=False)
robo.finish()
""",
    "while": """\
n = 0
while n < 3:
    robo.move_delta(dz=-0.01)

    n += 1
robo.finish()
""",
    "nested": """\
for x in [0.1, 0.2]:
    for z in [0.3, 0.1]:
        robo.move_pose(xyz=[x, 0, z])

    robo.observe()

robo.finish()
""",
    "if_else": """\
if ready:
    robo.move_delta(dz=-0.1)

    robo.set_gripper(open=False)


else:
    robo.observe()

    robo.move_delta(dz=0.1)
robo.finish()
""",
    "try": """\
try:
    robo.move_delta(dz=-0.1)

    robo.set_gripper(open=False)

except RuntimeError as exc:
    print(exc)

    robo.observe()
robo.finish()
""",
    "with": """\
with open("plan.txt") as plan:
    text = plan.read()

    robo.move_delta(dz=float(text))
robo.finish()
""",
    "def": """\
def lift(dz):
    before = robo.observe()

    # Rise only after the gripper view is recorded.
    robo.move_delta(dz=dz)
    return before


lift(0.1)
robo.finish()
""",
}


@pytest.mark.parametrize("chunk", [1, 7, 1000])
@pytest.mark.parametrize(
    "source",
    BLOCKS_WITH_BLANK_LINES.values(),
    ids=BLOCKS_WITH_BLANK_LINES.keys(),
)
def test_blank_lines_do_not_split_a_block(source: str, chunk: int) -> None:
    parser = IncrementalStatementParser()
    statements = []
    for start in range(0, len(source), chunk):
        statements += parser.feed(source[start : start + chunk])
    statements += parser.flush()

    assert [ast.unparse(ast.parse(item.source)) for item in statements] == [
        ast.unparse(node) for node in ast.parse(source).body
    ]
    assert parser.unparsed_tail == ""


def test_block_is_emitted_when_the_next_top_level_line_completes() -> None:
    loop = "for z in [0.1, 0.2]:\n    robo.move_delta(dz=z)\n\n    robo.observe()"
    parser = IncrementalStatementParser()

    assert parser.feed(f"{loop}\n\n", now=1.0) == []
    assert parser.feed("robo.", now=2.0) == []
    emitted = parser.feed("finish()\n", now=3.0)

    assert [(item.source, item.start_t, item.done_t) for item in emitted] == [
        (loop, 1.0, 3.0),
        ("robo.finish()", 2.0, 3.0),
    ]


def test_wrapped_program_keeps_its_unparsable_end_in_the_tail() -> None:
    code = "robo.observe()\nrobo.move_delta(dz=0.1"
    parser = IncrementalStatementParser()
    call = json.dumps({"name": "python", "arguments": {"code": code}})
    statements = parser.feed(f"<tool_call>\n{call}\n</tool_call>") + parser.flush()

    assert [item.source for item in statements] == ["robo.observe()"]
    assert parser.unparsed_tail.rstrip() == "robo.move_delta(dz=0.1"
