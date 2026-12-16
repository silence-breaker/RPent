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

"""Two-phase embodied safety gate combining <2ms AST checks with Typed Decider risk."""

from __future__ import annotations

import ast
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Literal

from rpent.inference.decider import Decider, contact_risk

_FORBIDDEN = frozenset({"eval", "exec", "__import__", "compile", "open"})
_READONLY = frozenset(
    "observe snapshot status state read get_state get_pose list_objects "
    "describe ground view_env_state finish".split()
)
_Z_KEYS = frozenset({"z", "target_z", "plunge_z", "brush_z", "z_m"})
_POS_KEYS = frozenset({"pos", "position", "target_pos", "xyz", "start", "end"})
_PATH_KEYS = frozenset({"points", "waypoints", "path", "stroke"})


@dataclass(frozen=True)
class WorkspaceBounds:
    """Physical workspace, Z-plunge floor, and per-call delta limits."""

    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    z_range: tuple[float, float] | None = None
    min_z: float | None = None
    max_delta_m: float = 0.50
    max_calls_per_statement: int = 8

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_delta_m) or self.max_delta_m <= 0:
            raise ValueError("max_delta_m must be finite and positive")
        if self.max_calls_per_statement <= 0:
            raise ValueError("max_calls_per_statement must be positive")
        for axis in ("x_range", "y_range", "z_range"):
            r = vars(self)[axis]
            if r is not None:
                if len(r) != 2 or not all(math.isfinite(v) for v in r) or r[0] > r[1]:
                    raise ValueError(f"{axis} must be ordered finite (low, high)")
        if self.min_z is not None and not math.isfinite(self.min_z):
            raise ValueError("min_z must be finite")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | WorkspaceBounds) -> WorkspaceBounds:
        """Build ``WorkspaceBounds`` from a robot-provided bounds mapping."""
        if isinstance(raw, cls):
            return raw

        def _pair(axis: str) -> tuple[float, float] | None:
            for sfx in ("_range", "_range_m", "_bounds", "_limits"):
                v = raw.get(f"{axis}{sfx}")
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    return (float(v[0]), float(v[1]))
            return None

        mz = raw.get("min_z") if raw.get("min_z") is not None else raw.get("min_z_m")
        xz = raw.get("max_z") if raw.get("max_z") is not None else raw.get("max_z_m")
        min_z = float(mz) if mz is not None else None
        zr = _pair("z")
        if zr is None and min_z is not None and xz is not None:
            zr = (min_z, float(xz))
        md = float(raw["max_delta_m"]) if raw.get("max_delta_m") is not None else 0.50
        mc = int(raw.get("max_calls_per_statement", 8))
        return cls(_pair("x"), _pair("y"), zr, min_z, md, mc)


@dataclass(frozen=True)
class SafetyVerdict:
    """Decision returned by ``EmbodiedSafetyGate.assess`` / ``finalize``."""

    action: Literal["allow", "confirm", "deny"]
    reason: str = ""
    risk: float = 0.0
    decision_ms: float = 0.0
    backend: str = "ast:rule"


def _num(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if not isinstance(node.value, bool) and math.isfinite(node.value):
            return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if (v := _num(node.operand)) is not None:
            return -v if isinstance(node.op, ast.USub) else v
    return None


def _vec3(node: ast.AST) -> tuple[float, float, float] | None:
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == 3:
        vs = [_num(e) for e in node.elts]
        if vs[0] is not None and vs[1] is not None and vs[2] is not None:
            return (vs[0], vs[1], vs[2])
    return None


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else ""


def _is_robo(call: ast.Call) -> bool:
    f = call.func
    return (
        isinstance(f, ast.Attribute)
        and isinstance(f.value, ast.Name)
        and f.value.id == "robo"
    )


def _deny(reason: str, t0: float, be: str = "ast:bounds") -> SafetyVerdict:
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return SafetyVerdict("deny", reason, 1.0, ms, be)


def _extract_state_eef(
    state: Mapping[str, Any] | None,
) -> tuple[float, float, float] | None:
    if not isinstance(state, Mapping):
        return None
    rob = state.get("robot")
    cands = (
        state.get("predicted_eef"),
        state.get("eef_pos"),
        state.get("ee_pos"),
        rob.get("eef_position_world_m") if isinstance(rob, Mapping) else None,
    )
    for cand in cands:
        if isinstance(cand, (list, tuple)) and len(cand) >= 3:
            if all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in cand[:3]
            ):
                return (float(cand[0]), float(cand[1]), float(cand[2]))
    return None


class EmbodiedSafetyGate:
    """Two-phase safety gate: concurrent ``assess()`` + ordered ``finalize()``."""

    def __init__(
        self,
        *,
        bounds: WorkspaceBounds | None = None,
        decider: Decider | None = None,
        risk_threshold: float = 0.7,
        risk_levels: int = 5,
        confirmations: bool = False,
        confirm_handler: Callable[[str, SafetyVerdict], bool] | None = None,
        max_workers: int = 4,
    ) -> None:
        if not math.isfinite(risk_threshold) or not 0.0 <= risk_threshold <= 1.0:
            raise ValueError("risk_threshold must be in [0, 1]")
        if type(risk_levels) is not int or not 2 <= risk_levels <= 10:
            raise ValueError("risk_levels must be an int in 2..10")
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("max_workers must be a positive integer")
        self.bounds, self.decider = bounds, decider
        self.risk_threshold, self.risk_levels = risk_threshold, risk_levels
        self.confirmations, self.confirm_handler = confirmations, confirm_handler
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="rpent-safety"
        )

    def rule_check(
        self, statement: str, *, state: Mapping[str, Any] | None = None
    ) -> SafetyVerdict | None:
        """Run deterministic <2 ms AST syntax, forbidden-call, and bounds checks."""
        t0 = time.perf_counter()
        try:
            tree = ast.parse(statement, mode="exec")
        except SyntaxError as exc:
            return _deny(f"syntax error: {exc.msg}", t0, "ast:rule")
        calls = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name in _FORBIDDEN:
                return _deny(f"forbidden builtin call {name!r}", t0, "ast:rule")
            if _is_robo(node):
                calls += 1
            if self.bounds is not None and (err := self._check_call(node, state)):
                return _deny(err, t0)
        if self.bounds is not None and calls > self.bounds.max_calls_per_statement:
            lim = self.bounds.max_calls_per_statement
            return _deny(f"{calls} robo calls exceeds limit {lim}", t0)
        return None

    def _check_call(
        self, call: ast.Call, state: Mapping[str, Any] | None
    ) -> str | None:
        assert self.bounds is not None
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        x = _num(kw["x"]) if "x" in kw else None
        y = _num(kw["y"]) if "y" in kw else None
        z = next(
            (v for k in _Z_KEYS if k in kw and (v := _num(kw[k])) is not None), None
        )
        pts: list[tuple[str, tuple[float | None, float | None, float | None]]] = [
            ("", (x, y, z))
        ]
        for pk in _POS_KEYS:
            if pk in kw and (pt := _vec3(kw[pk])):
                pts.append(("", pt))
        is_delta = "delta" in _call_name(call).lower()
        deltas = {dk: _num(kw[dk]) for dk in ("dx", "dy", "dz") if dk in kw}
        dvec = next(
            (_vec3(kw[k]) for k in ("delta", "delta_xyz", "dxyz") if k in kw), None
        )
        for arg in call.args:
            if (pt := _vec3(arg)) is None:
                continue
            if is_delta and dvec is None:
                dvec = pt
            elif not is_delta:
                pts.append(("", pt))
        for k, node in kw.items():
            if k in _PATH_KEYS and isinstance(node, (ast.List, ast.Tuple)):
                pts.extend(("waypoint ", pt) for e in node.elts if (pt := _vec3(e)))
        for pfx, pt in pts:
            if err := self._check_xyz(pt):
                return f"{pfx}{err}"
        if dvec is not None:
            deltas = {"dx": dvec[0], "dy": dvec[1], "dz": dvec[2]}
        dxyz = [v for v in deltas.values() if v is not None]
        if dxyz:
            norm = math.sqrt(sum(v * v for v in dxyz))
            if norm > self.bounds.max_delta_m + 1e-9:
                md = self.bounds.max_delta_m
                return f"delta norm {norm:.4f}m > max_delta_m={md:.4f}m"
            if (eef := _extract_state_eef(state)) is not None:
                dx = deltas.get("dx") or 0.0
                dy = deltas.get("dy") or 0.0
                dz = deltas.get("dz") or 0.0
                proj = (eef[0] + dx, eef[1] + dy, eef[2] + dz)
                if err := self._check_xyz(proj):
                    return f"projected delta {err}"
        return None

    def _check_xyz(
        self, xyz: tuple[float | None, float | None, float | None]
    ) -> str | None:
        b, (x, y, z) = self.bounds, xyz
        assert b is not None
        if z is not None and b.min_z is not None and z < b.min_z:
            return f"z={z:.4f}m below min_z={b.min_z:.4f}m"
        for axis, val, rng in (
            ("x", x, b.x_range),
            ("y", y, b.y_range),
            ("z", z, b.z_range),
        ):
            if val is not None and rng is not None and not rng[0] <= val <= rng[1]:
                return (
                    f"{axis}={val:.4f}m outside workspace [{rng[0]:.4f}, {rng[1]:.4f}]"
                )
        return None

    def needs_risk_check(self, statement: str) -> bool:
        """Return ``True`` when ``statement`` invokes a non-readonly robot call."""
        try:
            tree = ast.parse(statement, mode="exec")
        except SyntaxError:
            return True
        return any(
            isinstance(n, ast.Call) and _is_robo(n) and _call_name(n) not in _READONLY
            for n in ast.walk(tree)
        )

    def assess(
        self,
        statement: str,
        *,
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> SafetyVerdict:
        """Phase 1 (thread-safe): deterministic AST rules plus optional ``Decider``."""
        t0 = time.perf_counter()
        if (rule := self.rule_check(statement, state=state)) is not None:
            return rule
        if self.decider is None or not self.needs_risk_check(statement):
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return SafetyVerdict("allow", "", 0.0, ms, "ast:rule")
        ans = self.decider.decide(
            [contact_risk(levels=self.risk_levels)],
            text=statement,
            images=images,
            frame_refs=frame_refs,
            videos=videos,
            video_refs=video_refs,
            state=state,
        )[0]
        risk = max(0.0, min(1.0, (ans.score or 0.0) / float(self.risk_levels - 1)))
        ms, be = round((time.perf_counter() - t0) * 1000.0, 3), ans.backend or "decider"
        if risk >= self.risk_threshold:
            msg = f"contact_risk={risk:.2f} >= {self.risk_threshold:.2f}"
            return SafetyVerdict("confirm", msg, round(risk, 4), ms, be)
        return SafetyVerdict("allow", "", round(risk, 4), ms, be)

    def submit_assess(
        self,
        statement: str,
        *,
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> Future[SafetyVerdict]:
        """Submit ``assess()`` to the background worker pool."""
        return self._pool.submit(
            self.assess,
            statement,
            images=images,
            frame_refs=frame_refs,
            videos=videos,
            video_refs=video_refs,
            state=state,
        )

    def finalize(self, statement: str, verdict: SafetyVerdict) -> SafetyVerdict:
        """Phase 2 (ordered): resolve ``confirm`` verdicts on the execution thread."""
        if verdict.action != "confirm":
            return verdict
        if not self.confirmations or self.confirm_handler is None:
            why = (
                "no confirm handler" if self.confirmations else "confirmations disabled"
            )
            return replace(verdict, action="deny", reason=f"{verdict.reason} ({why})")
        try:
            ok = bool(self.confirm_handler(statement, verdict))
        except Exception as exc:
            return replace(
                verdict, action="deny", reason=f"confirm handler failed: {exc}"
            )
        act: Literal["allow", "deny"] = "allow" if ok else "deny"
        sfx = "confirmed" if ok else "operator rejected"
        return replace(verdict, action=act, reason=f"{verdict.reason} ({sfx})")

    def close(self) -> None:
        """Shut down the assessment thread pool."""
        self._pool.shutdown(wait=True)

    def __enter__(self) -> EmbodiedSafetyGate:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
