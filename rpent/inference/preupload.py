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

"""Background media pre-uploader and SHA-256 deduplicator for ObsFrame streams."""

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


def _is_static_ref_image(camera: str, meta: Mapping[str, Any]) -> bool:
    if meta.get("static") is True:
        return True
    role = str(meta.get("role", "")).lower()
    if role in ("target", "reference", "static"):
        return True
    low = camera.lower()
    return "target" in low or "ref" in low


def _cam_name(frame: ObsFrame, idx: int) -> tuple[str, dict[str, Any]]:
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
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        st.options = {"preset": "ultrafast", "crf": "28", "tune": "zerolatency"}
        for arr in arrs:
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in st.encode(vf):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return buf.getvalue()


def encode_clip_mp4(clip: VideoClip) -> bytes:
    """Return ``clip.mp4_bytes`` or encode its deferred ``frames`` with bounded memoization."""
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


class VideoPreUploader:
    """Listen to ``ObservationRing`` pushes and stage videos/images in background."""

    def __init__(
        self,
        *,
        inference_ctx: InferenceContext | None = None,
        clock: SessionClock | None = None,
        max_workers: int = 4,
        upload_timeout_s: float = 5.0,
    ) -> None:
        self._inf = inference_ctx
        self._clock = clock
        self._timeout_s = float(upload_timeout_s)
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="rpent-preupload",
        )
        self._lock = threading.Lock()
        self._by_sha: dict[str, StagedMedia] = {}
        self._inflight: dict[str, Future[StagedMedia]] = {}
        self._frame_tasks: dict[
            int,
            list[tuple[str, str, Future[StagedMedia] | StagedMedia, dict[str, Any]]],
        ] = {}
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

    def _submit_one(
        self,
        *,
        camera: str,
        media_type: str,
        raw: bytes,
        media_id: str,
        frame: ObsFrame | None,
        is_video: bool,
        meta: Mapping[str, Any] | None = None,
    ) -> Future[StagedMedia] | StagedMedia:
        digest = hashlib.sha256(raw).hexdigest()
        with self._lock:
            if cached := self._by_sha.get(digest):
                staged = StagedMedia(
                    camera=camera,
                    media_type=media_type,
                    url=cached.url,
                    sha256=digest,
                    byte_size=cached.byte_size,
                    start_t=cached.start_t,
                    done_t=cached.done_t,
                    remote_uploaded=cached.remote_uploaded,
                )
                if is_video and frame is not None:
                    frame.video_refs[camera] = staged.url
                return staged
            if existing := self._inflight.get(digest):
                return existing
            if self._closed:
                now = self._now()
                return StagedMedia(
                    camera,
                    media_type,
                    _data_url(media_type, raw),
                    digest,
                    len(raw),
                    now,
                    now,
                    False,
                )

            def _worker() -> StagedMedia:
                t0 = self._now()
                url: str | None = None
                if self._inf is not None and self._inf.supports_media_upload:
                    url = self._inf.put_media(
                        media_id,
                        raw,
                        media_type=media_type,
                        camera=camera,
                        meta=meta,
                        timeout_s=self._timeout_s,
                    )
                remote = url is not None
                final_url = url if url is not None else _data_url(media_type, raw)
                t1 = self._now()
                res = StagedMedia(
                    camera, media_type, final_url, digest, len(raw), t0, t1, remote
                )
                with self._lock:
                    self._by_sha[digest] = res
                    self._inflight.pop(digest, None)
                if is_video and frame is not None:
                    frame.video_refs[camera] = final_url
                return res

            fut = self._pool.submit(_worker)
            self._inflight[digest] = fut
            return fut

    def _submit_deferred_clip(
        self,
        *,
        clip: VideoClip,
        media_id: str,
        frame: ObsFrame,
        meta: Mapping[str, Any],
    ) -> Future[StagedMedia] | StagedMedia:
        with self._lock:
            closed = self._closed
        if closed:
            now = self._now()
            raw = encode_clip_mp4(clip)
            digest = hashlib.sha256(raw).hexdigest() if raw else ""
            return StagedMedia(
                clip.camera,
                "video/mp4",
                _data_url("video/mp4", raw),
                digest,
                len(raw),
                now,
                now,
                False,
            )

        def _worker() -> StagedMedia:
            t0 = self._now()
            raw = encode_clip_mp4(clip)
            digest = hashlib.sha256(raw).hexdigest()
            with self._lock:
                if cached := self._by_sha.get(digest):
                    frame.video_refs[clip.camera] = cached.url
                    return replace(cached, camera=clip.camera)
            url: str | None = None
            if raw and self._inf is not None and self._inf.supports_media_upload:
                url = self._inf.put_media(
                    media_id,
                    raw,
                    media_type="video/mp4",
                    camera=clip.camera,
                    meta=meta,
                    timeout_s=self._timeout_s,
                )
            remote = url is not None
            final_url = url if url is not None else _data_url("video/mp4", raw)
            t1 = self._now()
            res = StagedMedia(
                clip.camera, "video/mp4", final_url, digest, len(raw), t0, t1, remote
            )
            with self._lock:
                self._by_sha[digest] = res
            frame.video_refs[clip.camera] = final_url
            return res

        return self._pool.submit(_worker)

    def on_frame(self, frame: ObsFrame) -> None:
        """Schedule background encoding and pre-upload for clips and images on ``frame``."""
        tasks: list[
            tuple[str, str, Future[StagedMedia] | StagedMedia, dict[str, Any]]
        ] = []
        for clip in frame.videos:
            if clip.video_ref:
                frame.video_refs[clip.camera] = clip.video_ref
                now = self._now()
                digest = (
                    hashlib.sha256(clip.mp4_bytes).hexdigest() if clip.mp4_bytes else ""
                )
                sm = StagedMedia(
                    clip.camera,
                    "video/mp4",
                    clip.video_ref,
                    digest,
                    len(clip.mp4_bytes),
                    now,
                    now,
                    True,
                )
                tasks.append(
                    (
                        "video",
                        clip.camera,
                        sm,
                        {"fps": clip.fps, "num_frames": clip.num_frames},
                    )
                )
                continue
            meta = {"fps": clip.fps, "num_frames": clip.num_frames}
            mid = f"vid-s{frame.seq}-{clip.camera}"
            if clip.mp4_bytes:
                item = self._submit_one(
                    camera=clip.camera,
                    media_type="video/mp4",
                    raw=clip.mp4_bytes,
                    media_id=mid,
                    frame=frame,
                    is_video=True,
                    meta=meta,
                )
            elif clip.frames:
                item = self._submit_deferred_clip(
                    clip=clip, media_id=mid, frame=frame, meta=meta
                )
            else:
                continue
            tasks.append(("video", clip.camera, item, meta))
        for i, png in enumerate(frame.images):
            if not png:
                continue
            cam, meta = _cam_name(frame, i)
            mid = f"img-s{frame.seq}-{cam}"
            item = self._submit_one(
                camera=cam,
                media_type="image/png",
                raw=png,
                media_id=mid,
                frame=frame,
                is_video=False,
                meta=meta,
            )
            tasks.append(("image", cam, item, meta))
        with self._lock:
            self._frame_tasks[id(frame)] = tasks
            while len(self._frame_tasks) > _MAX_TRACKED_FRAMES:
                self._frame_tasks.pop(next(iter(self._frame_tasks)))

    def resolve_frame_media(
        self,
        frame: ObsFrame,
        *,
        prefer_video: bool = True,
        wait_timeout_s: float = 0.15,
    ) -> tuple[list[StagedMedia], list[StagedMedia], float | None, float | None]:
        """Resolve staged images and videos for ``frame`` within ``wait_timeout_s``."""
        with self._lock:
            tasks = list(self._frame_tasks.get(id(frame), ()))
        if not tasks and (frame.videos or frame.images):
            self.on_frame(frame)
            with self._lock:
                tasks = list(self._frame_tasks.get(id(frame), ()))
        has_videos, has_images = bool(frame.videos), bool(frame.images)
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        staged_imgs: list[StagedMedia] = []
        dyn_imgs: list[StagedMedia] = []
        staged_vids: list[StagedMedia] = []
        clips_by_cam = {c.camera: c for c in frame.videos}
        raw_imgs = {_cam_name(frame, i)[0]: png for i, png in enumerate(frame.images)}

        for kind, cam, item, meta in tasks:
            if kind == "image" and prefer_video and has_videos:
                if not _is_static_ref_image(cam, meta):
                    continue
            if kind == "video" and not prefer_video and has_images:
                continue
            if isinstance(item, StagedMedia):
                sm = item
            else:
                rem = max(0.0, deadline - time.monotonic())
                try:
                    sm = item.result(timeout=rem)
                except (FutureTimeout, Exception) as exc:
                    logger.debug("Pre-upload fallback for %s (%s): %s", cam, kind, exc)
                    raw = (
                        encode_clip_mp4(clips_by_cam[cam])
                        if kind == "video" and cam in clips_by_cam
                        else raw_imgs.get(cam, b"")
                    )
                    if not raw:
                        continue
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
            if sm.camera != cam:
                sm = replace(sm, camera=cam)
            if kind == "video":
                frame.video_refs[cam] = sm.url
                staged_vids.append(sm)
            else:
                staged_imgs.append(sm)
                if not _is_static_ref_image(cam, meta):
                    dyn_imgs.append(sm)

        if prefer_video and staged_vids:
            span_m = staged_vids
        elif not prefer_video and (dyn_imgs or staged_imgs):
            span_m = dyn_imgs or staged_imgs
        else:
            span_m = (staged_vids + dyn_imgs) or staged_imgs
        p0 = min((m.start_t for m in span_m), default=None)
        p1 = max((m.done_t for m in span_m), default=None)
        return staged_imgs, staged_vids, p0, p1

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


__all__ = ["StagedMedia", "VideoPreUploader", "snapshot_video_payloads"]
