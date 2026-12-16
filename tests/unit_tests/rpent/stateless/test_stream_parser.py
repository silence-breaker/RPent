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

"""Unit tests for IncrementalStatementParser streaming AST emission."""

from __future__ import annotations

import pytest

from rpent.stateless import IncrementalStatementParser


def test_stream_parser_immediate_multiline_and_triple_quotes():
    p = IncrementalStatementParser()
    assert p.feed("", now=0.0) == [] and p.feed("# comment\n", now=0.05) == []
    assert p.feed("x = 1", now=0.1) == []
    s0 = p.feed("\n", now=0.2)
    assert len(s0) == 1 and s0[0].source == "x = 1"
    assert s0[0].start_t == 0.1 and s0[0].done_t == 0.2

    assert p.feed("robo.move(\n    dx=0.02,\n", now=0.3) == []
    s1 = p.feed("    dy=0.01,\n)\n", now=0.4)
    assert len(s1) == 1 and "dx=0.02" in s1[0].source and "dy=0.01" in s1[0].source

    assert p.feed('msg = """line 1\n', now=0.5) == []
    s2 = p.feed('line 2"""\n', now=0.6)
    assert len(s2) == 1 and "line 2" in s2[0].source


def test_stream_parser_compound_lookahead_fenced_blocks_and_strict_flush():
    p = IncrementalStatementParser()
    assert p.feed("```python\n", now=1.0) == []
    assert p.feed("if ok:\n    robo.a()\n\n", now=1.1) == []
    assert p.feed("elif other:\n    robo.b()\n", now=1.2) == []
    assert p.feed("else:\n    robo.c()\n", now=1.3) == []
    em = p.feed("robo.after()\n", now=1.4)
    assert len(em) == 2 and "elif other:" in em[0].source
    assert em[1].source == "robo.after()"

    assert p.feed("for i in range(2):\n    robo.x()\n\n", now=1.45) == []
    assert len(p.feed("\n", now=1.48)) == 1
    try_src = (
        "try:\n    robo.x()\nexcept ValueError:\n    robo.y()\nfinally:\n    robo.z()\n"
    )
    assert p.feed(try_src, now=1.5) == []
    closed = p.feed("```\nignored trailing prose\n", now=1.6)
    assert len(closed) == 1 and "finally:" in closed[0].source
    assert p.flush(now=1.7) == []

    p2 = IncrementalStatementParser()
    assert p2.feed("if True:\n    robo.go()\n", now=2.0) == []
    flushed = p2.flush(now=2.1)
    assert len(flushed) == 1 and "robo.go()" in flushed[0].source

    p3 = IncrementalStatementParser()
    p3.feed("robo.move(dx=\n", now=3.0)
    assert p3.flush(strict=False) == [] and "robo.move" in p3.unparsed_tail
    with pytest.raises(SyntaxError):
        p3.flush(strict=True)
