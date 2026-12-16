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

"""Incremental newline-bounded Python statement parser for streaming LLM output."""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass

_CONT = frozenset({"elif", "else", "except", "finally"})
_COMPOUND = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Match,
)


@dataclass(frozen=True)
class ParsedStatement:
    """One complete top-level Python statement emitted from a token stream."""

    index: int
    source: str
    start_t: float | None = None
    done_t: float | None = None


def _is_cont(line: str) -> bool:
    if len(line) != len(line.lstrip()):
        return False
    i = 0
    while i < len(line) and (line[i].isalnum() or line[i] == "_"):
        i += 1
    return line[:i] in _CONT


def _open_multiline(source: str) -> bool:
    depth = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.OP:
                if tok.string in "([{":
                    depth += 1
                elif tok.string in ")]}":
                    depth = max(0, depth - 1)
    except (tokenize.TokenError, IndentationError):
        return True
    return depth > 0


def _needs_lookahead(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.If):
        return not stmt.orelse or (
            len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)
        )
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        return not stmt.orelse
    return isinstance(stmt, ast.Try) and not stmt.finalbody


class IncrementalStatementParser:
    """Emit complete top-level Python statements from streaming LLM text deltas."""

    def __init__(self) -> None:
        self._buf = ""
        self._lines: list[str] = []
        self._start_t: float | None = None
        self._held: list[str] | None = None
        self._held_t: float | None = None
        self._in_fence = self._seen_fence = False
        self._idx = 0

    @property
    def unparsed_tail(self) -> str:
        """Return any buffered text not yet emitted as a statement."""
        parts = (
            list(self._held or []) + self._lines + ([self._buf] if self._buf else [])
        )
        return "".join(parts)

    def _emit(self, src: str, st: float | None, dt: float | None) -> ParsedStatement:
        s = ParsedStatement(self._idx, src.strip(), st, dt)
        self._idx += 1
        return s

    def _pop_held(self, dt: float | None) -> ParsedStatement:
        assert self._held is not None
        ls, st, self._held, self._held_t = self._held, self._held_t, None, None
        return self._emit("".join(ls), st, dt)

    def _pop_stmt(self, dt: float | None) -> ParsedStatement:
        ls, st, self._lines, self._start_t = self._lines, self._start_t, [], None
        return self._emit("".join(ls), st, dt)

    def _parse(self, lines: list[str]) -> ast.Module | None:
        src = "".join(lines)
        if not src.strip() or _open_multiline(src):
            return None
        try:
            tree = ast.parse(src, mode="exec")
        except SyntaxError:
            return None
        return tree if tree.body else None

    def _process(self, line: str, now: float | None) -> list[ParsedStatement]:
        s = line.strip()
        if s.startswith("```"):
            out: list[ParsedStatement] = []
            if not self._in_fence:
                self._in_fence = self._seen_fence = True
                return out
            self._in_fence = False
            if self._held is not None:
                out.append(self._pop_held(now))
            if self._lines and self._parse(self._lines) is not None:
                out.append(self._pop_stmt(now))
            return out
        if self._seen_fence and not self._in_fence:
            return []
        if not s or s.startswith("#"):
            if self._lines:
                self._lines.append(line)
                return self._eval(now, saw_blank=not s)
            self._start_t = None
            return [self._pop_held(now)] if self._held is not None and not s else []

        out = []
        if self._held is not None:
            if _is_cont(line):
                self._lines, self._start_t = self._held + [line], self._held_t
                self._held = self._held_t = None
                return self._eval(now, saw_blank=False)
            out.append(self._pop_held(now))
        if self._lines and len(line) == len(line.lstrip()) and not _is_cont(line):
            if self._parse(self._lines) is not None:
                out.append(self._pop_stmt(now))
        if not self._lines and self._start_t is None:
            self._start_t = now
        self._lines.append(line)
        out.extend(self._eval(now, saw_blank=False))
        return out

    def _eval(self, now: float | None, *, saw_blank: bool) -> list[ParsedStatement]:
        tree = self._parse(self._lines)
        if tree is None:
            return []
        last = tree.body[-1]
        if isinstance(last, _COMPOUND) and not saw_blank:
            return []
        if _needs_lookahead(last):
            self._held, self._held_t = list(self._lines), self._start_t
            self._lines, self._start_t = [], None
            return []
        return [self._pop_stmt(now)]

    def feed(self, delta: str, *, now: float | None = None) -> list[ParsedStatement]:
        """Feed an incremental text delta and return newly completed statements."""
        if not delta:
            return []
        out: list[ParsedStatement] = []
        for ch in delta:
            self._buf += ch
            if ch != "\n" and self._start_t is None and not ch.isspace():
                self._start_t = now
            if ch == "\n":
                line, self._buf = self._buf, ""
                out.extend(self._process(line, now))
        return out

    def flush(
        self, *, now: float | None = None, strict: bool = False
    ) -> list[ParsedStatement]:
        """Flush trailing buffered lines at end-of-stream."""
        out: list[ParsedStatement] = []
        if self._buf:
            tail, self._buf = self._buf + "\n", ""
            out.extend(self._process(tail, now))
        if self._held is not None:
            out.append(self._pop_held(now))
        if self._lines:
            src = "".join(self._lines)
            if not src.strip():
                self._lines, self._start_t = [], None
            elif self._parse(self._lines) is not None:
                out.append(self._pop_stmt(now))
            elif strict:
                ast.parse(src, mode="exec")
        return out
