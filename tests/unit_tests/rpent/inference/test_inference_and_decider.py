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

"""Offline unit tests for RUAInfer discovery, RPC transport, Dual-Track pre-upload, and Decider."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from rpent.inference import (
    CompositeDecider,
    GrounderClient,
    InferenceConfig,
    ManifestDiscoveryError,
    ModelRole,
    OpenAICompatibleDecider,
    ProprioceptiveLocalDecider,
    RoleEndpointConfig,
    RoleRpcError,
    RoleRpcTransport,
    StagedMedia,
    VideoPreUploader,
    addressed_to_agent,
    build_inference_context,
    build_vision_content,
    contact_risk,
    encode_clip_mp4,
    fetch_ruainfer_manifest,
    intent_complete,
    is_static_ref_image,
    needs_replan,
    parse_model_role,
    resolve_observer_media,
    snapshot_video_payloads,
    step_done,
    target_choice,
    validate_questions,
)
from rpent.inference.transport import http_get_json
from rpent.session import ObservationRing, ObsFrame, SessionClock, VideoClip
from rpent.utils.rpc import RpcError

_PR = {"url": "/v1", "protocol": "openai_http", "model_id": "RLinf/Lento-1.0"}
_DR = {"url": "/decider/v1", "protocol": "openai_http", "model_id": "Qwen3-VL-4B"}
_GR = {"url": "/grounder", "protocol": "role_rpc"}
_ROLES: dict[str, Any] = {
    "planner": {**_PR, "api_key": "tok"},
    "decider": _DR,
    "duplex": "/duplex/v1",
    "grounder": _GR,
    "observer.lento": _PR,
}
_CP = {"control_plane": {"observations_path": "/v1/ruainfer/observations"}}
_MANIFEST: dict[str, Any] = {
    "protocol_version": "1.0",
    "stack": "lento",
    "hardware": "h20",
    "roles": _ROLES,
    "named_roles": {"grounder:molmo": _GR},
    "extra": _CP,
}


class _LoopbackGateway:
    def __init__(self) -> None:
        self.disc_mode, self.obs_status, self.evict_status = "manifest", 200, 200
        self.media_status, self.media_delay = 200, 0.0
        self.rpc_mode, self.decider_mode, self.decider_delay = "ok", "ok", 0.0
        self.requests: list[tuple[str, str, Any]] = []
        gw = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def _send(self, code: int, pl: Any) -> None:
                raw = pl if isinstance(pl, bytes) else json.dumps(pl).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                gw.requests.append(("GET", self.path, None))
                dm = gw.disc_mode
                if self.path == "/v1/ruainfer/manifest":
                    tbl = {
                        "manifest": (200, _MANIFEST),
                        "http_500": (500, {"error": "down"}),
                        "bad_role": (200, {"roles": {"planner": {"url": ""}}}),
                    }
                    self._send(*tbl.get(dm, (404, {"error": "404"})))
                elif self.path == "/v1/ruainfer/roles":
                    ok = dm == "roles"
                    self._send(
                        200 if ok else 404, _MANIFEST if ok else {"error": "404"}
                    )
                elif self.path == "/health":
                    tbl_h = {
                        "health": (200, _MANIFEST),
                        "all_404": (404, {"error": "404"}),
                    }
                    self._send(*tbl_h.get(dm, (200, {"ok": True})))
                elif self.path == "/grounder/health":
                    st = 503 if gw.rpc_mode == "health_503" else 200
                    self._send(st, {"ok": st == 200})
                else:
                    self._send(404, {"error": "unknown"})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode()) if n else {}
                gw.requests.append(("POST", self.path, body))
                if self.path == "/v1/ruainfer/observations":
                    if gw.obs_status != 200:
                        return self._send(gw.obs_status, {"error": "obs"})
                    fs = body.get("frames", [])
                    refs = {f["camera"]: f"ref-{i + 1:02d}" for i, f in enumerate(fs)}
                    return self._send(
                        200, {"observation_id": "obs-1", "frame_refs": refs}
                    )
                if self.path == "/v1/ruainfer/evict":
                    return self._send(gw.evict_status, {"ok": gw.evict_status == 200})
                if self.path == "/v1/ruainfer/media":
                    if gw.media_delay > 0:
                        time.sleep(gw.media_delay)
                    if gw.media_status != 200:
                        return self._send(gw.media_status, {"error": "media"})
                    mid = body.get("media_id", "m")
                    return self._send(
                        200, {"url": f"file:///dev/shm/ruainfer/media/{mid}"}
                    )
                if self.path.endswith("/rpc"):
                    return self._rpc(body)
                if self.path.endswith("/chat/completions"):
                    return self._decider(body)

            def _rpc(self, body: dict[str, Any]) -> None:
                if gw.rpc_mode == "http_500":
                    return self._send(500, {"error": "rpc boom"})
                if gw.rpc_mode == "app_error":
                    return self._send(
                        200, {"ok": False, "error": {"code": "BAD", "message": "x"}}
                    )
                m = body.get("method")
                if m == "grounder.ground" and (
                    img := body.get("kwargs", {}).get("image")
                ):
                    ok_b = isinstance(img, dict) and img.get("__bytes__")
                    ok_a = isinstance(img, dict) and img.get("__ndarray__")
                    assert ok_b or (ok_a and img.get("encoding") == "base64")
                g_res = {
                    "found": True,
                    "point_xy": [64.0, 32.0],
                    "confidence": 0.95,
                    "raw_text": "<point>",
                    "extra": {"image_size": [128, 64]},
                }
                v_res = {"match": True, "reason": "red cup", "confidence": 0.9}
                d_res = {"role": "grounder", "modes": ["manipulation", "surface"]}
                res = {
                    "grounder.describe": d_res,
                    "grounder.ground": g_res,
                    "grounder.verify": v_res,
                }[m]
                self._send(200, {"ok": True, "result": res})

            def _decider(self, body: dict[str, Any]) -> None:
                if gw.decider_delay > 0:
                    time.sleep(gw.decider_delay)
                if gw.decider_mode == "http_500":
                    return self._send(500, {"error": "vlm down"})
                if gw.decider_mode in ("malformed", "missing_q", "not_obj"):
                    txt = {
                        "malformed": "bad",
                        "missing_q": '{"answers": []}',
                        "not_obj": "[1, 2]",
                    }[gw.decider_mode]
                    return self._send(200, {"choices": [{"message": {"content": txt}}]})
                u = json.loads(body["messages"][1]["content"][0]["text"])
                ans = []
                for q in u["questions"]:
                    if gw.decider_mode == "coerced":
                        if q["kind"] == "yes_no":
                            val = "no" if q["name"] == "needs_replan" else "0.25"
                            ans.append({"name": q["name"], "answer": val})
                        elif q["kind"] == "score":
                            ans.append({"name": q["name"], "score": "2"})
                        else:
                            ans.append({"name": q["name"], "choice": q["options"][0]})
                    elif q["kind"] == "yes_no":
                        ans.append({"name": q["name"], "probability": 0.91})
                    elif q["kind"] == "score":
                        ans.append({"name": q["name"], "score": 3})
                    else:
                        opts = q["options"]
                        ps = {o: (0.8 if i == 0 else 0.2) for i, o in enumerate(opts)}
                        ans.append(
                            {"name": q["name"], "choice": opts[0], "probabilities": ps}
                        )
                reply = json.dumps({"answers": ans})
                if gw.decider_mode == "coerced":
                    reply = f"```json\n{reply}\n```"
                self._send(200, {"choices": [{"message": {"content": reply}}]})

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._th = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackGateway:
        self._th.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=2.0)


def test_discovery_sub_roles_overrides_and_errors() -> None:
    assert parse_model_role(" DUPLEX ") is ModelRole.DUPLEX
    with pytest.raises(ValueError, match="unknown model role"):
        parse_model_role("invalid_role")
    with pytest.raises(ManifestDiscoveryError, match="non-empty"):
        fetch_ruainfer_manifest("   ")

    args = Namespace(
        ruainfer_url="http://127.0.0.1:9",
        base_url="http://127.0.0.1:8",
        planner_model="M",
    )
    cfg = InferenceConfig.from_args(
        args, env={"MOLMO_URL": "http://127.0.0.1:7", "OPENAI_API_KEY": "k"}
    )
    assert (
        cfg.planner
        and cfg.planner.url == "http://127.0.0.1:8"
        and cfg.planner.api_key == "k"
    )
    assert cfg.grounder and cfg.grounder.url == "http://127.0.0.1:7"
    obs_fb = InferenceConfig.from_args(
        None,
        env={
            "OPENAI_BASE_URL": "http://127.0.0.1:8",
            "RPENT_OBSERVER_MODEL": "Qwen3-4B",
        },
    )
    assert obs_fb.observer and obs_fb.observer.url == "http://127.0.0.1:8"

    with _LoopbackGateway() as gw:
        gw.disc_mode = "roles"
        m = fetch_ruainfer_manifest(gw.url)
        assert "grounder:molmo" in m.named_roles and "observer.lento" in m.named_roles
        gw.disc_mode = "health"
        assert (
            fetch_ruainfer_manifest(gw.url).roles[ModelRole.PLANNER].url
            == f"{gw.url}/v1"
        )
        for bad, match in (
            ("http_500", "HTTP 500"),
            ("bad_role", "missing"),
            ("all_404", "no discovery"),
        ):
            gw.disc_mode = bad
            with pytest.raises(ManifestDiscoveryError, match=match):
                fetch_ruainfer_manifest(gw.url)

        gw.disc_mode = "manifest"
        ctx = build_inference_context(
            InferenceConfig(
                ruainfer_url=gw.url,
                planner=RoleEndpointConfig(ModelRole.PLANNER, model_id="Ov"),
            )
        )
        assert (
            ctx.planner
            and ctx.planner.model_id == "Ov"
            and ctx.duplex
            and ctx.supports_observation_store
        )
        assert "grounder:molmo" in ctx.named_endpoints
        ctx.close()


def test_observation_store_grounder_wire_proxy_and_evict_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert issubclass(RoleRpcError, RpcError)
    seen: list[tuple[str, str]] = []

    class _FakeResp:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    class _DirectOpener:
        def open(self, req: urllib.request.Request, timeout: float = 0.0) -> _FakeResp:
            del timeout
            seen.append(("direct", req.full_url))
            return _FakeResp(b'{"via":"direct"}')

    def _remote_open(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResp:
        del timeout
        seen.append(("proxy", req.full_url))
        return _FakeResp(b'{"via":"proxy"}')

    monkeypatch.setattr("rpent.inference.transport._DIRECT_OPENER", _DirectOpener())
    monkeypatch.setattr(urllib.request, "urlopen", _remote_open)
    assert http_get_json("http://127.0.0.1:8080/health") == (200, {"via": "direct"})
    assert http_get_json("https://api.example.com/v1/models") == (200, {"via": "proxy"})
    assert seen == [
        ("direct", "http://127.0.0.1:8080/health"),
        ("proxy", "https://api.example.com/v1/models"),
    ]

    monkeypatch.undo()
    with _LoopbackGateway() as gw:
        with build_inference_context(InferenceConfig(ruainfer_url=gw.url)) as ctx:
            up = ctx.put_observation(
                "s1", frames={"front": b"png0"}, state={"ok": True}
            )
            assert up is not None and up.frame_refs["front"] == "ref-01"
            assert ctx.evict_planner(session_id="s1", turn=1) is True
            gw.evict_status = 404
            assert ctx.evict_planner(session_id="s1", turn=2) is False
            gw.evict_status = 200
            assert ctx.evict_planner(session_id="s1", turn=3) is False

            gw.obs_status = 404
            assert ctx.put_observation("s1", frames=[b"x"]) is None
            assert ctx.supports_observation_store is False

            g = ctx.grounder
            assert g is not None and g.wait_for_ready(timeout_s=2.0)["ok"] is True
            assert g.describe()["role"] == "grounder"
            hdr = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
            png = hdr + (32).to_bytes(4, "big") + (16).to_bytes(4, "big")
            gb = g.ground(png, "cup")
            assert gb.found and gb.point_xy == (64.0, 32.0) and gb.score == 0.95
            arr = np.zeros((16, 24, 3), dtype=np.uint8)
            assert g.ground(arr, "cup", point_mode="surface").image_size == (128, 64)
            assert g.ground(frame_ref="ref-01", query="cup").image_size == (128, 64)
            v = g.verify(frame_ref="ref-01", query="cup", point_xy=[64, 32])
            assert v.verified is True and v.confidence == 0.9

            for bad_mode in ("http_500", "app_error"):
                gw.rpc_mode = bad_mode
                with pytest.raises(RoleRpcError):
                    g.describe()
            gw.rpc_mode = "health_503"
            with pytest.raises(TimeoutError):
                g.wait_for_ready(timeout_s=0.05, poll_interval_s=0.01)

        with pytest.raises(RuntimeError, match="closed"):
            _ = ctx.grounder

        with GrounderClient(f"{gw.url}/grounder") as direct_g:
            gw.rpc_mode = "ok"
            assert direct_g.describe()["role"] == "grounder"
            with pytest.raises(ValueError, match="non-empty query"):
                direct_g.ground(frame_ref="r", query="")
            with pytest.raises(ValueError, match="image"):
                direct_g.verify()
            with pytest.raises(ValueError, match="point_xy"):
                direct_g.verify(frame_ref="r", point_xy=[1.0])

    with pytest.raises(ValueError, match="base_url"):
        RoleRpcTransport("")
    with pytest.raises(ValueError, match="default_point_mode"):
        GrounderClient("http://127.0.0.1:1", default_point_mode="bad")  # type: ignore[arg-type]


def test_tier0_proprioceptive_and_composite_decider_fallback() -> None:
    for qs_bad, match in (
        ([step_done(), step_done()], "Duplicate"),
        ([target_choice(["only_one"])], ">=2 unique"),
        ([contact_risk(levels=1)], "2..10"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_questions(qs_bad)

    local = ProprioceptiveLocalDecider()
    t0 = time.perf_counter()
    qs = [
        step_done("grasp"),
        needs_replan(),
        contact_risk(levels=5),
        addressed_to_agent(),
        intent_complete(),
        target_choice(["red mug", "blue bowl"]),
    ]
    st: dict[str, Any] = {
        "task_success": True,
        "expect_grasp": True,
        "finger_gap_m": 0.0005,
        "min_z": 0.05,
        "target_z": 0.01,
    }
    a_d, a_r, a_k, a_a, a_c, a_ch = local.decide(
        qs, text="Robot, pick up the red mug please.", state=st
    )
    assert (time.perf_counter() - t0) < 0.05
    assert a_d.probability >= 0.95 and a_r.probability >= 0.95
    assert a_k.score == 4.0 and a_a.probability >= 0.85
    assert a_c.probability >= 0.8 and a_ch.choice == "red mug"
    assert local.decide([intent_complete()], text="move to the")[0].probability < 0.3

    done_ok = {
        "result": {
            "status": "completed",
            "execution": {"ok": True, "stopped": None, "final_dist_m": 0.005},
        }
    }
    ans_ok = local.decide([needs_replan()], text="move_delta(dx=0.01)", state=done_ok)[
        0
    ]
    assert ans_ok.probability <= 0.05 and ans_ok.confidence >= 0.9
    ans_bad = local.decide(
        [needs_replan()],
        state={"result": {"status": "execution_failed", "execution": {"ok": False}}},
    )[0]
    assert ans_bad.probability >= 0.9 and ans_bad.confidence >= 0.9

    with _LoopbackGateway() as gw:
        dec_url = f"{gw.url}/decider/v1"
        rem = OpenAICompatibleDecider(
            base_url=dec_url, model="Qwen3-VL-4B", timeout_s=1.0
        )
        comp = CompositeDecider(local=local, remote=rem, short_circuit_confidence=0.85)
        ans_fast = comp.decide([step_done()], state={"task_success": True})
        assert ans_fast[0].backend == "local:proprioceptive"
        assert not any(p.endswith("/chat/completions") for _, p, _ in gw.requests)

        mix_qs = [step_done(), contact_risk(levels=5), target_choice(["cup", "plate"])]
        kw = {"text": "check", "frame_refs": ("ref-01",), "images": (b"\x89PNG",)}
        a0, a1, a2 = comp.decide(mix_qs, state={"task_success": True}, **kw)
        assert (
            a0.backend == "local:proprioceptive" and a1.backend == "openai:Qwen3-VL-4B"
        )
        assert a1.score == 3.0 and a2.choice == "cup"

        # Fenced JSON reply and coerced string answers ("no", "0.25", "2") resolve cleanly via public decide().
        gw.decider_mode = "coerced"
        c_rep, c_done, c_risk, c_tgt = rem.decide(
            [
                needs_replan(),
                step_done(),
                contact_risk(levels=5),
                target_choice(["a", "b"]),
            ],
            text="test coercion",
        )
        assert (
            c_rep.probability == 0.0
            and c_done.probability == 0.25
            and c_risk.score == 2.0
            and c_tgt.choice == "a"
        )

        for bad_mode in ("malformed", "missing_q", "not_obj", "http_500"):
            gw.decider_mode = bad_mode
            assert (
                comp.decide([needs_replan()], text="ambiguous")[0].backend
                == "local:proprioceptive"
            )
        gw.decider_mode, gw.decider_delay = "ok", 0.3
        slow = CompositeDecider(
            local=local,
            remote=OpenAICompatibleDecider(base_url=dec_url, timeout_s=0.05),
        )
        assert (
            slow.decide([needs_replan()], text="slow")[0].backend
            == "local:proprioceptive"
        )


def test_dual_track_preupload_dedup_deferred_mp4_and_fallbacks() -> None:
    blocks = build_vision_content(
        "watch",
        images=(b"\x89PNG",),
        frame_refs=(
            "bare-1",
            "file:///dev/shm/a.png",
            "https://ex/b.png",
            "data:image/png;base64,AA==",
        ),
        videos=(b"ftypmp42",),
        video_refs=("file:///dev/shm/clip.mp4", "vid-ref-2"),
    )
    urls = [
        (b["type"], b.get("image_url", b.get("video_url", {})).get("url"))
        for b in blocks[1:]
    ]
    assert urls == [
        ("image_url", "ruainfer://frame/bare-1"),
        ("image_url", "file:///dev/shm/a.png"),
        ("image_url", "https://ex/b.png"),
        ("image_url", "data:image/png;base64,AA=="),
        ("image_url", "data:image/png;base64,iVBORw=="),
        ("video_url", "file:///dev/shm/clip.mp4"),
        ("video_url", "ruainfer://media/vid-ref-2"),
        ("video_url", "data:video/mp4;base64,ZnR5cG1wNDI="),
    ]
    assert is_static_ref_image("target", {}) is True
    assert is_static_ref_image("canvas_cam", {"role": "reference"}) is True
    assert is_static_ref_image("canvas_cam", {}) is False

    assert (
        InferenceConfig.from_args(
            None, env={"RUAINFER_MEDIA_UPLOAD_URL": "http://127.0.0.1:9/m"}
        ).media_upload_url
        == "http://127.0.0.1:9/m"
    )
    assert (
        InferenceConfig.from_args(
            {"media_upload_url": "http://127.0.0.1:8"}
        ).media_upload_url
        == "http://127.0.0.1:8"
    )

    with _LoopbackGateway() as gw:
        cfg = InferenceConfig(ruainfer_url=gw.url, media_upload_url=gw.url)
        with build_inference_context(cfg) as ctx:
            ring, clock = ObservationRing(size=4), SessionClock()
            with VideoPreUploader(inference_ctx=ctx, clock=clock) as up:
                up.attach(ring)
                target_png = b"\x89PNG-static-target"
                metas = ({"camera": "target", "static": True}, {"camera": "canvas_cam"})
                rgb_a = np.full((32, 32, 3), 25, np.uint8)
                rgb_b = np.full((32, 32, 3), 200, np.uint8)
                def_clip1 = VideoClip(
                    "scene_cam", fps=4, num_frames=4, frames=(rgb_a, rgb_b)
                )
                def_clip2 = VideoClip(
                    "scene_cam", fps=4, num_frames=4, frames=(rgb_b, rgb_a)
                )
                f1 = ring.push(
                    ObsFrame(
                        t=clock.now(),
                        images=(target_png, b"\x89PNG-live-1"),
                        image_metas=metas,
                        videos=(def_clip1,),
                    )
                )
                f2 = ring.push(
                    ObsFrame(
                        t=clock.now() + 1.0,
                        images=(target_png, b"\x89PNG-live-2"),
                        image_metas=metas,
                        videos=(def_clip2,),
                    )
                )
                assert f1 is not None and f2 is not None

                # Planner receives all PNGs; cached static target does NOT inflate dynamic p0..p1.
                imgs1, p0, p1 = up.resolve_planner_images(f1, wait_timeout_s=2.0)
                imgs2, p2_0, p2_1 = up.resolve_planner_images(f2, wait_timeout_s=2.0)
                dyn2 = next(m for m in imgs2 if m.camera == "canvas_cam")
                assert {i.camera for i in imgs1} == {"target", "canvas_cam"}
                assert all(
                    isinstance(m, StagedMedia) and m.remote_uploaded for m in imgs1
                )
                assert imgs1[0].sha256 == imgs2[0].sha256
                assert p0 is not None and p1 is not None and p0 <= p1
                assert p2_0 == dyn2.start_t and p2_1 == dyn2.done_t

                # Background observer receives deferred PyAV-encoded H.264 MP4 video_url.
                vids1 = up.resolve_videos(f1, wait_timeout_s=2.0)
                assert len(vids1) == 1 and vids1[0].remote_uploaded is True
                assert vids1[0].url.startswith("file:///dev/shm/ruainfer/media/")
                assert f1.video_refs["scene_cam"] == vids1[0].url
                assert b"ftyp" in encode_clip_mp4(def_clip1)[:32]
                assert resolve_observer_media(f1) == ((), (), (), (vids1[0].url,))

                # Static target uploaded exactly once across frames via SHA-256 deduplication.
                target_posts = [
                    b
                    for _, p, b in gw.requests
                    if p == "/v1/ruainfer/media" and b.get("camera") == "target"
                ]
                assert len(target_posts) == 1

                # Robot without VideoClips resolves live non-static PNGs for observer/decider.
                f_png = ring.push(
                    ObsFrame(
                        t=clock.now() + 2.0,
                        images=(target_png, b"\x89PNG-live-3"),
                        image_metas=metas,
                    )
                )
                assert f_png is not None
                assert resolve_observer_media(f_png) == (
                    (b"\x89PNG-live-3",),
                    (),
                    (),
                    (),
                )

                # Decider forwards video_url blocks to VLM.
                rem = OpenAICompatibleDecider(
                    base_url=f"{gw.url}/decider/v1", model="Qwen3-VL-4B"
                )
                ans = CompositeDecider(remote=rem).decide(
                    [needs_replan()],
                    text="check video",
                    videos=(b"inline-mp4",),
                    video_refs=(vids1[0].url,),
                )
                assert ans[0].backend == "openai:Qwen3-VL-4B"
                last_chat = next(
                    b
                    for _, p, b in reversed(gw.requests)
                    if p.endswith("/chat/completions")
                )
                vblocks = [
                    blk
                    for blk in last_chat["messages"][1]["content"]
                    if blk["type"] == "video_url"
                ]
                assert (
                    len(vblocks) == 2 and vblocks[0]["video_url"]["url"] == vids1[0].url
                )

                # Timeout & 404 fallback produce data:video/mp4;base64,... with remote_uploaded=False.
                gw.media_delay = 0.25
                f_slow = ObsFrame(
                    t=clock.now(),
                    videos=(VideoClip("scene_cam", b"mp4-slow", fps=4, num_frames=4),),
                )
                ring.push(f_slow)
                vids_to = up.resolve_videos(f_slow, wait_timeout_s=0.01)
                assert len(vids_to) == 1 and vids_to[0].remote_uploaded is False
                assert vids_to[0].url.startswith("data:video/mp4;base64,")

                gw.media_delay, gw.media_status = 0.0, 404
                assert ctx.put_media("m404", b"abc") is None
                assert ctx.supports_media_upload is False
                f_404 = ObsFrame(
                    t=clock.now(),
                    videos=(VideoClip("scene_cam", b"mp4-404", fps=4, num_frames=4),),
                )
                ring.push(f_404)
                vids_404 = up.resolve_videos(f_404, wait_timeout_s=1.0)
                assert len(vids_404) == 1 and vids_404[0].remote_uploaded is False
                assert vids_404[0].url.startswith("data:video/mp4;base64,")

    # snapshot_video_payloads remains race-free under concurrent video_refs mutation.
    assert snapshot_video_payloads(None) == ((), ())
    f_snap = ObsFrame(
        t=1.0,
        videos=(
            VideoClip("cam_a", b"raw-a", video_ref="file:///a.mp4"),
            VideoClip("cam_b", b"raw-b"),
        ),
        video_refs={"cam_extra": "file:///extra.mp4"},
    )
    assert snapshot_video_payloads(f_snap) == (
        (b"raw-b",),
        ("file:///a.mp4", "file:///extra.mp4"),
    )

    stop = threading.Event()
    errs: list[Exception] = []

    def _mutator() -> None:
        i = 0
        while not stop.is_set():
            f_snap.video_refs["cam_b"] = f"file:///b-{i}.mp4"
            f_snap.video_refs[f"dyn_{i % 4}"] = f"file:///d-{i}.mp4"
            f_snap.video_refs.pop("cam_b", None)
            i += 1

    th = threading.Thread(target=_mutator, daemon=True)
    th.start()
    try:
        for _ in range(400):
            r_raw, r_ref = snapshot_video_payloads(f_snap)
            assert (
                b"raw-b" in r_raw or any("file:///b-" in u for u in r_ref)
            ) and "file:///a.mp4" in r_ref
    except Exception as exc:
        errs.append(exc)
    finally:
        stop.set()
        th.join(timeout=2.0)
    assert errs == []
