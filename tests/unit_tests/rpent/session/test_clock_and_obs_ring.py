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

"""Unit tests for SessionClock, ActionTiming, ObservationRing, and ndarray wire utils."""

from __future__ import annotations

import base64
import io
import threading
import time

import numpy as np
import pytest
from PIL import Image

from rpent.session import (
    CLOCK_NAMES,
    ActionTiming,
    EmbodiedChangeGate,
    ObservationRing,
    ObsFrame,
    ObsSnapshot,
    SessionClock,
    VideoClip,
    format_timing_table,
)
from rpent.utils.serialization import (
    NDARRAY_WIRE_KEY,
    decode_ndarray_wire,
    encode_ndarray_wire,
    summarize_wire_for_log,
)


def _png(val: int, size: tuple[int, int] = (32, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(val, val, val)).save(buf, format="PNG")
    return buf.getvalue()


def test_session_clock_and_seven_clocks_table():
    clock = SessionClock()
    t1 = clock.now()
    time.sleep(0.005)
    assert clock.now() > t1 >= 0.0
    assert abs(clock.from_mono(clock.t0_mono + 1.25) - 1.25) < 1e-6
    assert abs(clock.wall(2.0) - (clock.t0_wall + 2.0)) < 1e-6
    assert format_timing_table([]) == "(no timings recorded)"

    cmd = "robo.move_delta(dx=0.05, dy=0.0, dz=0.0) # long comment for truncation check"
    ts = (1.0, 1.01, 1.06, 1.02, 1.08, 1.12, 1.145, 1.145, 1.15, 1.155, 1.355, 1.38)
    a = ActionTiming(1, 0, cmd, *ts)
    clocks = a.clocks()
    assert tuple(clocks.keys()) == CLOCK_NAMES
    vals = (20.0, 50.0, 60.0, 40.0, 25.0, 5.0, 200.0, 25.0, 355.0)
    assert clocks == dict(zip(CLOCK_NAMES, vals, strict=True))
    assert a.to_dict()["clocks_ms"] == clocks

    b = ActionTiming(2, 0, "robo.stop()", request_t=2.0, statement_start_t=2.1)
    table = format_timing_table([a, b])
    assert "median (ms)" in table and "p95 (ms)" in table and "..." in table


def test_change_gate_visual_pos_heartbeat_video_only_and_validation():
    bad_cases = (
        ({"visual_threshold": -0.1}, "visual_threshold"),
        ({"pos_threshold_m": float("nan")}, "pos_threshold_m"),
        ({"heartbeat_s": -1.0}, "heartbeat_s"),
        ({"thumb_size": (0, 10)}, "thumb_size"),
    )
    for kw, msg in bad_cases:
        with pytest.raises(ValueError, match=msg):
            EmbodiedChangeGate(**kw)

    g = EmbodiedChangeGate(visual_threshold=1.5, pos_threshold_m=0.003, heartbeat_s=2.0)
    img0, img1 = _png(10), _png(80)
    p0, p1 = (0.0, 0.0, 0.1), (0.004, 0.0, 0.1)
    assert g.check(t=0.0, image_bytes=img0, eef_pos=p0)[:2] == (True, True)
    assert g.check(t=0.5, image_bytes=img0, eef_pos=p0)[:2] == (False, False)
    keep, chg, _, pd = g.check(t=0.8, image_bytes=img0, eef_pos=p1)
    assert keep and chg and pd >= 0.003
    assert g.check(t=3.0, image_bytes=img0, eef_pos=p1)[:2] == (True, False)
    keep, chg, vd, _ = g.check(t=3.2, image_bytes=img1, eef_pos=p1)
    assert keep and chg and vd > 10.0
    assert g.check(t=3.3, image_bytes=b"bad", joint_pos=(0.0, 0.0))[:2] == (
        False,
        False,
    )

    # Video-only micro-slice frames (empty image_bytes) use pos_delta_m + heartbeat_s
    # without wiping out the last visual thumbnail baseline.
    p2 = (0.010, 0.0, 0.1)
    assert g.check(t=3.4, image_bytes=b"", eef_pos=p2)[:2] == (True, True)
    assert g.check(t=3.5, image_bytes=b"", eef_pos=p2)[:2] == (False, False)
    assert g.check(t=5.5, image_bytes=b"", eef_pos=p2)[:2] == (True, False)
    keep, chg, vd, _ = g.check(t=5.6, image_bytes=img0, eef_pos=p2)
    assert keep and chg and vd > 10.0


def test_observation_ring_concurrency_settling_video_and_listeners():
    with pytest.raises(ValueError, match="positive integer"):
        ObservationRing(size=0)

    gate = EmbodiedChangeGate(visual_threshold=2.0, heartbeat_s=5.0)
    ring = ObservationRing(size=3, gate=gate)
    assert ring.newest() is None and ring.snapshot() is None and ring.latest(0) == []

    seen: list[tuple[int, int | None]] = []

    def _bad_cb(_frame: ObsFrame) -> None:
        raise RuntimeError("listener boom")

    def _good_cb(frame: ObsFrame) -> None:
        # Calling ring.newest() inside a listener proves lock is not held.
        nw = ring.newest()
        seen.append((frame.seq, nw.seq if nw is not None else None))

    unreg_bad = ring.add_listener(_bad_cb)
    unreg_good = ring.add_listener(_good_cb)
    ring.add_listener(_good_cb)  # duplicate registration is idempotent

    for i, shade in enumerate((0, 40, 80, 120)):
        stored = ring.push(ObsFrame(t=float(i), images=(_png(shade),)))
        assert stored is not None and stored.seq == i + 1
    assert len(ring) == 3 and ring.seq == 4
    assert seen == [(1, 1), (2, 2), (3, 3), (4, 4)]
    assert [f.seq for f in ring.latest(2)] == [3, 4]
    snap = ring.snapshot(now_t=3.5)
    assert isinstance(snap, ObsSnapshot) and snap.ring_seq == 4
    assert snap.captured_age_s == pytest.approx(0.5)
    assert ring.changed_after(1.5).seq == 3 and ring.changed_after(9.0) is None
    assert ring.push(ObsFrame(t=3.5, images=(_png(120),))) is None
    assert len(seen) == 4  # dropped frame does not fire listeners

    clip = VideoClip(
        camera="canvas_cam",
        mp4_bytes=b"\x00\x00\x00\x18ftypmp42",
        fps=10,
        num_frames=8,
        start_step=0,
        end_step=8,
        t_start=3.6,
        t_end=4.4,
    )
    vframe = ring.push(
        ObsFrame(
            t=4.4,
            eef_pos=(0.05, 0.0, 0.1),
            videos=(clip,),
            motion_cursor={"remaining_s": 1.2, "slice_index": 0, "slice_count": 2},
        )
    )
    assert vframe is not None and vframe.videos == (clip,)
    assert vframe.motion_cursor["remaining_s"] == 1.2
    assert seen[-1] == (5, 5)

    unreg_bad()
    unreg_good()
    ring.remove_listener(_good_cb)  # idempotent removal

    def _producer() -> None:
        time.sleep(0.02)
        ring.push(ObsFrame(t=5.0, images=(_png(200),)))

    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    settled = ring.wait_settled_after(4.5, settle_window_s=0.04, timeout_s=0.5)
    t.join(timeout=1.0)
    assert settled is not None and settled.t == 5.0
    assert len(seen) == 5  # unregistered listener no longer called
    assert ring.wait_settled_after(10.0, settle_window_s=0.02, timeout_s=0.05) is None
    with pytest.raises(ValueError, match="settle_window_s"):
        ring.wait_settled_after(0.0, settle_window_s=-1.0)
    with pytest.raises(ValueError, match="timeout_s"):
        ring.wait_settled_after(0.0, timeout_s=-1.0)


def test_ndarray_wire_serialization_and_log_summary():
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    wire = encode_ndarray_wire(arr)
    assert NDARRAY_WIRE_KEY in wire
    decoded = decode_ndarray_wire(wire)
    np.testing.assert_array_equal(decoded, arr)
    decoded[0, 0] = -99.0
    assert arr[0, 0] == 0.0

    summary = summarize_wire_for_log({"a": wire, "b": [wire], "c": (wire,)})
    spec = summary["a"][NDARRAY_WIRE_KEY]
    assert "b64" not in spec and spec["b64_len"] > 0

    b_ab = base64.b64encode(b"ab").decode()
    k = NDARRAY_WIRE_KEY
    bad = (
        ({}, "Invalid __ndarray__"),
        ({k: {"dtype": "object", "shape": [1], "b64": ""}}, "Disallowed ndarray"),
        ({k: {"dtype": "uint8", "shape": [2], "b64": "!!!"}}, "Invalid base64"),
        ({k: {"dtype": "uint8", "shape": [4], "b64": b_ab}}, "byte length mismatch"),
    )
    for payload, msg in bad:
        with pytest.raises(ValueError, match=msg):
            decode_ndarray_wire(payload)
    with pytest.raises(ValueError, match="exceeds limit"):
        decode_ndarray_wire(wire, max_bytes=4)
