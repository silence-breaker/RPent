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

"""Background Dual-Track media pre-uploader and SHA-256 deduplicator."""

from __future__ import annotations

import base64
import hashlib
import io
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.inference.discovery import InferenceContext
    from rpent.session.clock import SessionClock
    from rpent.session.obs_ring import ObservationRing, ObsFrame, VideoClip

logger = get_logger("inference.preupload")
_MAX_TRACKED_FRAMES = 32
_MAX_CLIP_CACHE = 32
_MAX_DYNAMIC_SHA_CACHE = 32
_CLIP_CACHE_LOCK = threading.Lock()
_CLIP_MP4_CACHE: OrderedDict[tuple[int, float, float, int], bytes] = OrderedDict()


@dataclass(frozen=True)
class StagedMedia:
    """One background-uploaded or pre-encoded media item ready for VLM dispatch."""

    camera: str
    media_type: str
    url: str
    sha256: str
    byte_size: int
    start_t: float
    done_t: float
    remote_uploaded: bool


def is_static_ref_image(camera: str, meta: Mapping[str, Any]) -> bool:
    """Return whether ``camera`` / ``meta`` describes a static reference view."""
    if meta.get("static") is True:
        return True
    role = str(meta.get("role", "")).lower()
    if role in ("target", "reference", "static"):
        return True
    low = camera.lower()
    return "target" in low or "ref" in low


def _cam_meta(frame: ObsFrame, idx: int) -> tuple[str, dict[str, Any]]:
    if idx < len(frame.image_metas) and isinstance(frame.image_metas[idx], Mapping):
        meta = dict(frame.image_metas[idx])
        return str(meta.get("camera", f"cam_{idx}")), meta
    return f"cam_{idx}", {}


def _data_url(media_type: str, raw: bytes) -> str:
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{media_type};base64,{b64}"


def encode_rgb_frames_mp4(frames: Sequence[Any], *, fps: int = 4) -> bytes:
    """Encode RGB uint8 frames in memory into an H.264 MP4 byte string."""
    arrs: list[np.ndarray] = []
    for f in frames:
        arr = np.asarray(f, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB frame, got shape {arr.shape}")
        h, w = arr.shape[0] & ~1, arr.shape[1] & ~1
        if h < 2 or w < 2:
            raise ValueError(f"frame dimensions must be >= 2, got {arr.shape[:2]}")
        arrs.append(np.ascontiguousarray(arr[:h, :w]))
    if not arrs:
        return b""
    while len(arrs) < 4:
        arrs.insert(0, arrs[0])

    import av

    h, w = arrs[0].shape[:2]
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        st = out.add_stream("libx264", rate=max(1, int(fps)))
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        st.options = {"preset": "ultrafast", "crf": "28", "tune": "zerolatency"}
        for arr in arrs:
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in st.encode(vf):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return buf.getvalue()


def encode_clip_mp4(clip: VideoClip) -> bytes:
    """Return ``clip.mp4_bytes`` or encode its deferred ``frames`` with memoization."""
    if clip.mp4_bytes:
        return clip.mp4_bytes
    if not clip.frames:
        return b""
    key = (id(clip), float(clip.t_start), float(clip.t_end), len(clip.frames))
    with _CLIP_CACHE_LOCK:
        if (cached := _CLIP_MP4_CACHE.get(key)) is not None:
            _CLIP_MP4_CACHE.move_to_end(key)
            return cached
    raw = encode_rgb_frames_mp4(clip.frames, fps=clip.fps)
    if raw:
        with _CLIP_CACHE_LOCK:
            _CLIP_MP4_CACHE[key] = raw
            _CLIP_MP4_CACHE.move_to_end(key)
            while len(_CLIP_MP4_CACHE) > _MAX_CLIP_CACHE:
                _CLIP_MP4_CACHE.popitem(last=False)
    return raw


def snapshot_video_payloads(
    obs: ObsFrame | None,
) -> tuple[tuple[bytes, ...], tuple[str, ...]]:
    """Atomically snapshot raw MP4 bytes and video URLs from ``obs``."""
    if obs is None:
        return (), ()
    vmap = obs.video_refs.copy()
    raws: list[bytes] = []
    refs: list[str] = []
    seen: set[str] = set()
    for clip in obs.videos:
        seen.add(clip.camera)
        if ref := (vmap.get(clip.camera) or clip.video_ref):
            refs.append(ref)
        elif raw := encode_clip_mp4(clip):
            raws.append(raw)
    for cam, ref in vmap.items():
        if cam not in seen and ref:
            refs.append(ref)
    return tuple(raws), tuple(refs)


def resolve_observer_media(
    obs: ObsFrame | None,
    *,
    fallback_images: Sequence[bytes] = (),
    turn_images: Sequence[Any] = (),
    include_videos: bool = True,
) -> tuple[tuple[bytes, ...], tuple[str, ...], tuple[bytes, ...], tuple[str, ...]]:
    """Select video-first media payloads for the background observer or safety gate."""
    if include_videos:
        vids, vrefs = snapshot_video_payloads(obs)
        if vids or vrefs:
            return (), (), vids, vrefs
    if fallback_images:
        return tuple(fallback_images), (), (), ()
    if turn_images:
        t_raws = tuple(i.png_bytes for i in turn_images if i.png_bytes)
        t_refs = tuple(i.frame_ref for i in turn_images if i.frame_ref)
        if t_raws or t_refs:
            return t_raws, t_refs, (), ()
    if obs is None:
        return (), (), (), ()
    live = tuple(
        img
        for i, img in enumerate(obs.images)
        if not is_static_ref_image(*_cam_meta(obs, i))
    )
    refs = (obs.frame_ref,) if obs.frame_ref else ()
    return (live or obs.images), refs, (), ()


class VideoPreUploader:
    """Listen to ``ObservationRing`` pushes and stage Dual-Track media in background."""

    def __init__(
        self,
        *,
        inference_ctx: InferenceContext | None = None,
        clock: SessionClock | None = None,
        max_workers: int = 4,
        upload_timeout_s: float = 5.0,
        encode_observer_clips: bool = True,
    ) -> None:
        self._inf = inference_ctx
        self._clock = clock
        self._timeout_s = float(upload_timeout_s)
        self._encode_observer_clips = bool(encode_observer_clips)
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="rpent-preupload",
        )
        self._lock = threading.Lock()
        self._by_sha: OrderedDict[str, StagedMedia] = OrderedDict()
        self._static_by_sha: dict[str, StagedMedia] = {}
        self._inflight: dict[str, Future[StagedMedia]] = {}
        self._frame_tasks: OrderedDict[
            int,
            tuple[
                ObsFrame,
                list[
                    tuple[str, str, Future[StagedMedia] | StagedMedia, dict[str, Any]]
                ],
            ],
        ] = OrderedDict()
        self._unregs: list[Callable[[], None]] = []
        self._closed = False

    def _now(self) -> float:
        return self._clock.now() if self._clock is not None else time.monotonic()

    def attach(self, ring: ObservationRing) -> Callable[[], None]:
        """Attach this pre-uploader to ``ring`` and return an unregister handle."""
        unreg = ring.add_listener(self.on_frame)
        with self._lock:
            self._unregs.append(unreg)
        return unreg

    def _lookup_cached_locked(self, digest: str, is_static: bool) -> StagedMedia | None:
        if not digest:
            return None
        if is_static:
            return self._static_by_sha.get(digest)
        cached = self._by_sha.get(digest)
        if cached is not None:
            self._by_sha.move_to_end(digest)
        return cached

    def _store_cached_locked(
        self, digest: str, is_static: bool, staged: StagedMedia
    ) -> None:
        if not digest:
            return
        if is_static:
            self._static_by_sha[digest] = staged
            return
        self._by_sha[digest] = staged
        self._by_sha.move_to_end(digest)
        while len(self._by_sha) > _MAX_DYNAMIC_SHA_CACHE:
            self._by_sha.popitem(last=False)

    def _stage_bytes(
        self,
        *,
        camera: str,
        media_type: str,
        raw: bytes,
        digest: str,
        media_id: str,
        frame: ObsFrame | None,
        is_video: bool,
        meta: Mapping[str, Any] | None,
        t0: float,
    ) -> StagedMedia:
        is_static = not is_video and is_static_ref_image(camera, meta or {})
        eff_meta = (
            {**dict(meta or {}), "static": True}
            if is_static
            else (dict(meta) if meta else None)
        )
        if digest:
            with self._lock:
                if cached := self._lookup_cached_locked(digest, is_static):
                    if is_video and frame is not None:
                        frame.video_refs[camera] = cached.url
                    return replace(cached, camera=camera)
        url: str | None = None
        if raw and self._inf is not None and self._inf.supports_media_upload:
            url = self._inf.put_media(
                media_id,
                raw,
                media_type=media_type,
                camera=camera,
                meta=eff_meta,
                timeout_s=self._timeout_s,
            )
        remote = url is not None
        final_url = url if url is not None else _data_url(media_type, raw)
        res = StagedMedia(
            camera,
            media_type,
            final_url,
            digest,
            len(raw),
            t0,
            self._now(),
            remote,
        )
        if digest:
            with self._lock:
                self._store_cached_locked(digest, is_static, res)
        if is_video and frame is not None:
            frame.video_refs[camera] = final_url
        return res

    def _submit_media(
        self,
        *,
        camera: str,
        media_type: str,
        media_id: str,
        frame: ObsFrame | None,
        is_video: bool,
        meta: Mapping[str, Any] | None = None,
        raw: bytes | None = None,
        clip: VideoClip | None = None,
    ) -> Future[StagedMedia] | StagedMedia:
        digest = hashlib.sha256(raw).hexdigest() if raw else ""
        is_static = not is_video and is_static_ref_image(camera, meta or {})
        eff_meta = (
            {**dict(meta or {}), "static": True}
            if is_static
            else (dict(meta) if meta else None)
        )
        with self._lock:
            if digest and (cached := self._lookup_cached_locked(digest, is_static)):
                if is_video and frame is not None:
                    frame.video_refs[camera] = cached.url
                return replace(cached, camera=camera)
            if digest and (existing := self._inflight.get(digest)):
                return existing
            closed = self._closed
        if closed:
            data = raw if raw is not None else (encode_clip_mp4(clip) if clip else b"")
            dig = digest or (hashlib.sha256(data).hexdigest() if data else "")
            now = self._now()
            return StagedMedia(
                camera,
                media_type,
                _data_url(media_type, data),
                dig,
                len(data),
                now,
                now,
                False,
            )

        def _worker() -> StagedMedia:
            t0 = self._now()
            try:
                data = (
                    raw if raw is not None else (encode_clip_mp4(clip) if clip else b"")
                )
                dig = digest or (hashlib.sha256(data).hexdigest() if data else "")
                return self._stage_bytes(
                    camera=camera,
                    media_type=media_type,
                    raw=data,
                    digest=dig,
                    media_id=media_id,
                    frame=frame,
                    is_video=is_video,
                    meta=eff_meta,
                    t0=t0,
                )
            finally:
                if digest:
                    with self._lock:
                        self._inflight.pop(digest, None)

        fut = self._pool.submit(_worker)
        if digest:
            with self._lock:
                self._inflight[digest] = fut
        return fut

    def on_frame(self, frame: ObsFrame) -> None:
        """Schedule background PyAV encoding and pre-upload for clips and images."""
        tasks: list[
            tuple[str, str, Future[StagedMedia] | StagedMedia, dict[str, Any]]
        ] = []
        if self._encode_observer_clips:
            for clip in frame.videos:
                meta = {"fps": clip.fps, "num_frames": clip.num_frames}
                if clip.video_ref:
                    frame.video_refs[clip.camera] = clip.video_ref
                    now = self._now()
                    dig = (
                        hashlib.sha256(clip.mp4_bytes).hexdigest()
                        if clip.mp4_bytes
                        else ""
                    )
                    sm = StagedMedia(
                        clip.camera,
                        "video/mp4",
                        clip.video_ref,
                        dig,
                        len(clip.mp4_bytes),
                        now,
                        now,
                        True,
                    )
                    tasks.append(("video", clip.camera, sm, meta))
                    continue
                if not clip.mp4_bytes and not clip.frames:
                    continue
                item = self._submit_media(
                    camera=clip.camera,
                    media_type="video/mp4",
                    media_id=f"vid-s{frame.seq}-{clip.camera}",
                    frame=frame,
                    is_video=True,
                    meta=meta,
                    raw=clip.mp4_bytes or None,
                    clip=None if clip.mp4_bytes else clip,
                )
                tasks.append(("video", clip.camera, item, meta))
        for i, png in enumerate(frame.images):
            if not png:
                continue
            cam, meta = _cam_meta(frame, i)
            item = self._submit_media(
                camera=cam,
                media_type="image/png",
                media_id=f"img-s{frame.seq}-{cam}",
                frame=frame,
                is_video=False,
                meta=meta,
                raw=png,
            )
            tasks.append(("image", cam, item, meta))
        with self._lock:
            self._frame_tasks[id(frame)] = (frame, tasks)
            self._frame_tasks.move_to_end(id(frame))
            while len(self._frame_tasks) > _MAX_TRACKED_FRAMES:
                self._frame_tasks.popitem(last=False)

    def _ensure_tasks(
        self, frame: ObsFrame
    ) -> list[tuple[str, str, Future[StagedMedia] | StagedMedia, dict[str, Any]]]:
        with self._lock:
            entry = self._frame_tasks.get(id(frame))
            if entry is not None and entry[0] is frame:
                self._frame_tasks.move_to_end(id(frame))
                return list(entry[1])
        if frame.videos or frame.images:
            self.on_frame(frame)
            with self._lock:
                entry = self._frame_tasks.get(id(frame))
                if entry is not None and entry[0] is frame:
                    return list(entry[1])
        return []

    def _await_task(
        self,
        *,
        kind: str,
        cam: str,
        item: Future[StagedMedia] | StagedMedia,
        deadline: float,
        fallback_raw: Callable[[], bytes],
    ) -> StagedMedia | None:
        if isinstance(item, StagedMedia):
            sm = item
        else:
            rem = max(0.0, deadline - time.monotonic())
            try:
                sm = item.result(timeout=rem)
            except (FutureTimeout, Exception) as exc:
                logger.debug("Pre-upload fallback for %s (%s): %s", cam, kind, exc)
                raw = fallback_raw()
                if not raw:
                    return None
                mtype = "video/mp4" if kind == "video" else "image/png"
                now = self._now()
                sm = StagedMedia(
                    cam,
                    mtype,
                    _data_url(mtype, raw),
                    hashlib.sha256(raw).hexdigest(),
                    len(raw),
                    now,
                    now,
                    False,
                )
        return replace(sm, camera=cam) if sm.camera != cam else sm

    def resolve_planner_images(
        self, frame: ObsFrame, *, wait_timeout_s: float = 0.15
    ) -> tuple[list[StagedMedia], float | None, float | None]:
        """Resolve all staged planner images for ``frame`` and report perception span."""
        tasks = self._ensure_tasks(frame)
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        raw_imgs = {_cam_meta(frame, i)[0]: png for i, png in enumerate(frame.images)}
        staged: list[StagedMedia] = []
        dynamic: list[StagedMedia] = []
        for kind, cam, item, meta in tasks:
            if kind != "image":
                continue
            sm = self._await_task(
                kind="image",
                cam=cam,
                item=item,
                deadline=deadline,
                fallback_raw=lambda c=cam: raw_imgs.get(c, b""),
            )
            if sm is None:
                continue
            staged.append(sm)
            if not is_static_ref_image(cam, meta):
                dynamic.append(sm)
        span = dynamic or staged
        return (
            staged,
            min((m.start_t for m in span), default=None),
            max((m.done_t for m in span), default=None),
        )

    def resolve_videos(
        self, frame: ObsFrame, *, wait_timeout_s: float = 0.15
    ) -> list[StagedMedia]:
        """Await background video encode/upload tasks for ``frame``."""
        tasks = self._ensure_tasks(frame)
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        clips = {c.camera: c for c in frame.videos}
        staged: list[StagedMedia] = []
        for kind, cam, item, _ in tasks:
            if kind != "video":
                continue
            sm = self._await_task(
                kind="video",
                cam=cam,
                item=item,
                deadline=deadline,
                fallback_raw=lambda c=cam: (
                    encode_clip_mp4(clips[c]) if c in clips else b""
                ),
            )
            if sm is not None:
                frame.video_refs[cam] = sm.url
                staged.append(sm)
        return staged

    def close(self) -> None:
        """Detach ring listeners and shut down the background upload pool."""
        with self._lock:
            self._closed = True
            unregs = list(self._unregs)
            self._unregs.clear()
        for fn in unregs:
            fn()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> VideoPreUploader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "StagedMedia",
    "VideoPreUploader",
    "encode_clip_mp4",
    "encode_rgb_frames_mp4",
    "is_static_ref_image",
    "resolve_observer_media",
    "snapshot_video_payloads",
]
