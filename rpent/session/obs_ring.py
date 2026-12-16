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

"""Change-gated rolling observation ring buffer for zero-wait perception."""

from __future__ import annotations

import io
import math
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_THUMB_SIZE: tuple[int, int] = (96, 60)


def _thumbnail(image_bytes: bytes, thumb_size: tuple[int, int]) -> bytes | None:
    if not image_bytes:
        return None
    from PIL import Image

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return img.convert("L").resize(thumb_size).tobytes()
    except (OSError, ValueError):
        return None


def _mean_abs_diff(a: bytes, b: bytes) -> float:
    n = min(len(a), len(b))
    return sum(abs(x - y) for x, y in zip(a[:n], b[:n], strict=True)) / n if n else 0.0


def _max_delta(prev: Sequence[float] | None, cur: Sequence[float] | None) -> float:
    if prev is None or cur is None:
        return 0.0
    if len(prev) != len(cur):
        return math.inf
    return max((abs(a - b) for a, b in zip(prev, cur, strict=True)), default=0.0)


@dataclass
class ObsFrame:
    """One timestamped multimodal observation stored in ``ObservationRing``."""

    t: float
    images: tuple[bytes, ...] = ()
    image_metas: tuple[dict[str, Any], ...] = ()
    state: dict[str, Any] = field(default_factory=dict)
    eef_pos: tuple[float, ...] | None = None
    joint_pos: tuple[float, ...] | None = None
    frame_ref: str | None = None
    seq: int = 0
    changed: bool = True
    visual_diff: float = 0.0
    pos_delta_m: float = 0.0


@dataclass(frozen=True)
class ObsSnapshot:
    """Immutable view returned by ``ObservationRing.snapshot()``."""

    frame: ObsFrame
    ring_seq: int
    captured_age_s: float
    recent_changed: bool


class EmbodiedChangeGate:
    """Drop redundant frames unless visual diff, pose delta, or heartbeat fires."""

    def __init__(
        self,
        *,
        visual_threshold: float = 1.5,
        pos_threshold_m: float = 0.003,
        heartbeat_s: float = 2.0,
        thumb_size: tuple[int, int] = DEFAULT_THUMB_SIZE,
    ) -> None:
        self.visual_threshold, self.pos_threshold_m = visual_threshold, pos_threshold_m
        self.heartbeat_s, self.thumb_size = heartbeat_s, thumb_size
        for k in ("visual_threshold", "pos_threshold_m", "heartbeat_s"):
            v = vars(self)[k]
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{k} must be finite and non-negative")
        if len(thumb_size) != 2 or thumb_size[0] <= 0 or thumb_size[1] <= 0:
            raise ValueError("thumb_size must be a positive (width, height) pair")
        self._last_thumb: bytes | None = None
        self._last_eef: tuple[float, ...] | None = None
        self._last_joint: tuple[float, ...] | None = None
        self._last_kept_t: float | None = None

    def _check_prepared(
        self,
        *,
        t: float,
        cur_thumb: bytes | None,
        eef_pos: Sequence[float] | None = None,
        joint_pos: Sequence[float] | None = None,
    ) -> tuple[bool, bool, float, float]:
        eef = tuple(float(v) for v in eef_pos) if eef_pos is not None else None
        jnt = tuple(float(v) for v in joint_pos) if joint_pos is not None else None
        if self._last_kept_t is None:
            self._last_thumb, self._last_eef = cur_thumb, eef
            self._last_joint, self._last_kept_t = jnt, t
            return True, True, 0.0, 0.0
        vdiff = (
            _mean_abs_diff(self._last_thumb, cur_thumb)
            if cur_thumb is not None and self._last_thumb is not None
            else 0.0
        )
        pdelta = max(_max_delta(self._last_eef, eef), _max_delta(self._last_joint, jnt))
        changed = vdiff >= self.visual_threshold or pdelta >= self.pos_threshold_m
        if changed or (t - self._last_kept_t) >= self.heartbeat_s:
            self._last_thumb, self._last_eef = cur_thumb, eef
            self._last_joint, self._last_kept_t = jnt, t
            return True, changed, vdiff, pdelta
        return False, False, vdiff, pdelta

    def check(
        self,
        *,
        t: float,
        image_bytes: bytes | None = None,
        eef_pos: Sequence[float] | None = None,
        joint_pos: Sequence[float] | None = None,
    ) -> tuple[bool, bool, float, float]:
        """Evaluate whether a frame should be kept."""
        th = _thumbnail(image_bytes, self.thumb_size) if image_bytes else None
        return self._check_prepared(
            t=t, cur_thumb=th, eef_pos=eef_pos, joint_pos=joint_pos
        )


class ObservationRing:
    """Thread-safe bounded rolling buffer of change-gated observations."""

    def __init__(
        self, size: int = 8, *, gate: EmbodiedChangeGate | None = None
    ) -> None:
        if type(size) is not int or size <= 0:
            raise ValueError("ObservationRing size must be a positive integer")
        self._frames: deque[ObsFrame] = deque(maxlen=size)
        self._cond, self._gate, self._seq = threading.Condition(), gate, 0
        self._last_changed_t: float | None = None
        self._last_changed_mono: float | None = None

    @property
    def seq(self) -> int:
        """Return monotonically increasing sequence number of kept frames."""
        with self._cond:
            return self._seq

    @property
    def last_changed_t(self) -> float | None:
        """Return session timestamp of the most recent changed frame."""
        with self._cond:
            return self._last_changed_t

    def __len__(self) -> int:
        with self._cond:
            return len(self._frames)

    def push(
        self, frame: ObsFrame, *, seq: int | None = None, apply_gate: bool | None = None
    ) -> ObsFrame | None:
        """Insert a frame, decoding thumbnails outside the lock."""
        gate = self._gate if (apply_gate is None or apply_gate) else None
        th = (
            _thumbnail(frame.images[0], gate.thumb_size)
            if (gate and frame.images)
            else None
        )
        with self._cond:
            if gate is not None:
                keep, chg, vd, pd = gate._check_prepared(
                    t=frame.t,
                    cur_thumb=th,
                    eef_pos=frame.eef_pos,
                    joint_pos=frame.joint_pos,
                )
                frame.changed, frame.visual_diff, frame.pos_delta_m = chg, vd, pd
                if not keep:
                    return None
            self._seq = self._seq + 1 if seq is None else seq
            frame.seq = self._seq
            self._frames.append(frame)
            if frame.changed:
                self._last_changed_t = frame.t
                self._last_changed_mono = time.monotonic()
            self._cond.notify_all()
            return frame

    def newest(self) -> ObsFrame | None:
        """Return the most recently stored frame, or ``None`` when empty."""
        with self._cond:
            return self._frames[-1] if self._frames else None

    def snapshot(self, *, now_t: float | None = None) -> ObsSnapshot | None:
        """Return an immutable ``ObsSnapshot`` of the newest frame."""
        with self._cond:
            if not self._frames:
                return None
            f = self._frames[-1]
            age = max(0.0, now_t - f.t) if now_t is not None else 0.0
            return ObsSnapshot(f, self._seq, age, f.changed)

    def latest(self, n: int = 1) -> list[ObsFrame]:
        """Return up to the ``n`` newest frames in chronological order."""
        if n <= 0:
            return []
        with self._cond:
            return list(self._frames)[-n:]

    def changed_after(self, t: float) -> ObsFrame | None:
        """Return the earliest kept changed frame with ``frame.t > t``."""
        with self._cond:
            return next((f for f in self._frames if f.changed and f.t > t), None)

    def wait_settled_after(
        self, t: float, settle_window_s: float = 0.15, timeout_s: float = 1.5
    ) -> ObsFrame | None:
        """Wait for a post-``t`` change that stays quiet for ``settle_window_s``."""
        for k, v in (("settle_window_s", settle_window_s), ("timeout_s", timeout_s)):
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{k} must be finite and non-negative")
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                now = time.monotonic()
                rem = deadline - now
                has_c = self._last_changed_t is not None and self._last_changed_t > t
                if has_c and self._last_changed_mono is not None:
                    quiet = now - self._last_changed_mono
                    if quiet >= settle_window_s:
                        return self._frames[-1] if self._frames else None
                    wait_s = min(settle_window_s - quiet, rem)
                else:
                    wait_s = rem
                if rem <= 0:
                    return None
                self._cond.wait(timeout=wait_s)


__all__ = ["EmbodiedChangeGate", "ObsFrame", "ObsSnapshot", "ObservationRing"]
