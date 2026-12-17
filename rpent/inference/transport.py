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

"""HTTP helpers, OpenAI vision formatting, Role RPC transport, and GrounderClient."""

from __future__ import annotations

import base64
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from rpent.inference.config import GroundResult, RoleEndpointConfig, VerifyResult
from rpent.utils.rpc import RpcError

DEFAULT_HTTP_TIMEOUT_S = 10.0
DEFAULT_RPC_TIMEOUT_S = 60.0
_DIRECT_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_POINT_MODES = frozenset({"manipulation", "native", "surface"})
_Mode = Literal["manipulation", "native", "surface"]
_DIRECT_REF_PREFIXES = ("http://", "https://", "file://", "data:", "ruainfer://")


class RoleRpcError(RpcError):
    """Raised when a RUAInfer role RPC endpoint returns an error envelope."""

    def __init__(
        self,
        msg: str,
        *,
        method: str = "rpc",
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(method, msg)
        self.status_code, self.code = status_code, code


def _is_direct_url(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname
    return host is not None and host.lower() in _DIRECT_HOSTS


def auth_headers(api_key: str | None) -> dict[str, str]:
    """Build Bearer headers, omitting empty or ``EMPTY`` sentinels."""
    if api_key and api_key != "EMPTY":
        return {"Authorization": f"Bearer {api_key}"}
    return {}


def openai_origin_url(url: str) -> str:
    """Strip trailing ``/v1`` or ``/chat/completions`` from an OpenAI URL."""
    base = url.rstrip("/")
    for sfx in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if base.endswith(sfx):
            return base[: -len(sfx)]
    return base


def chat_completions_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL to ``/chat/completions``."""
    b = base_url.rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    return f"{b}/chat/completions" if b.endswith("/v1") else f"{b}/v1/chat/completions"


def open_url_stream(req: urllib.request.Request, *, timeout_s: float) -> Any:
    """Open a streaming HTTP response, bypassing proxies only for loopback hosts."""
    if _is_direct_url(req.full_url):
        return _DIRECT_OPENER.open(req, timeout=timeout_s)
    return urllib.request.urlopen(req, timeout=timeout_s)


def build_vision_content(
    text: str,
    *,
    images: Sequence[bytes] = (),
    frame_refs: Sequence[str] = (),
    videos: Sequence[bytes] = (),
    video_refs: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Build OpenAI multimodal content blocks for text, images, and MP4 videos."""
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for r in frame_refs:
        if r:
            u = r if r.startswith(_DIRECT_REF_PREFIXES) else f"ruainfer://frame/{r}"
            blocks.append({"type": "image_url", "image_url": {"url": u}})
    for raw in images:
        if raw:
            b64 = base64.b64encode(raw).decode("ascii")
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
    for vr in video_refs:
        if vr:
            u = vr if vr.startswith(_DIRECT_REF_PREFIXES) else f"ruainfer://media/{vr}"
            blocks.append({"type": "video_url", "video_url": {"url": u}})
    for vraw in videos:
        if vraw:
            b64 = base64.b64encode(vraw).decode("ascii")
            blocks.append(
                {
                    "type": "video_url",
                    "video_url": {"url": f"data:video/mp4;base64,{b64}"},
                }
            )
    return blocks


def _req(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    headers: Mapping[str, str] | None,
    timeout_s: float,
) -> tuple[int, Any]:
    hdrs = {"Accept": "application/json", **(dict(headers) if headers else {})}
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with open_url_stream(req, timeout_s=timeout_s) as resp:
            st, raw = int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        st, raw = int(exc.code), exc.read()
    if not raw:
        return st, {}
    try:
        return st, json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return st, {"raw_text": raw.decode("utf-8", errors="replace")}


def http_get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[int, Any]:
    """Perform an HTTP GET returning ``(status, json)``."""
    return _req("GET", url, None, headers, timeout_s)


def http_post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[int, Any]:
    """Perform an HTTP POST returning ``(status, json)``."""
    return _req("POST", url, payload, headers, timeout_s)


def post_chat_completion(
    url: str,
    body: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
    label: str = "chat",
) -> tuple[str, dict[str, Any]]:
    """POST ``/chat/completions`` and return ``(message_content, usage)``."""
    st, resp = _req("POST", url, body, headers, timeout_s)
    if st != 200 or not isinstance(resp, Mapping):
        raise RuntimeError(f"{label} HTTP {st} from {url}: {resp}")
    cs = resp.get("choices")
    if not isinstance(cs, list) or not cs or not isinstance(cs[0], Mapping):
        raise RuntimeError(f"{label} returned empty choices: {resp}")
    msg = cs[0].get("message")
    content = msg.get("content") if isinstance(msg, Mapping) else None
    if not isinstance(content, str):
        raise RuntimeError(f"{label} returned non-string content: {content!r}")
    u = resp.get("usage")
    return content, (dict(u) if isinstance(u, Mapping) else {})


def _encode_rpc(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (bytes, bytearray, memoryview)):
        b64 = base64.b64encode(bytes(val)).decode("ascii")
        return {"__bytes__": True, "data": b64}
    if type(val).__module__.split(".", 1)[0] == "numpy":
        import numpy as np

        if isinstance(val, np.ndarray):
            a = np.ascontiguousarray(val)
            b64 = base64.b64encode(a.tobytes(order="C")).decode("ascii")
            return {
                "__ndarray__": True,
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "encoding": "base64",
                "data": b64,
            }
        if isinstance(val, np.generic):
            return val.item()
    if isinstance(val, Mapping):
        return {str(k): _encode_rpc(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_encode_rpc(v) for v in val]
    raise TypeError(f"unsupported RPC value type: {type(val).__name__}")


def _decode_rpc(val: Any) -> Any:
    if isinstance(val, Mapping):
        if val.get("__bytes__") is True and isinstance(val.get("data"), str):
            return base64.b64decode(val["data"].encode("ascii"))
        if val.get("__ndarray__") is True and isinstance(val.get("shape"), list):
            import numpy as np

            dt = np.dtype(val["dtype"])
            shp = tuple(int(d) for d in val["shape"])
            if val.get("encoding") == "base64" and isinstance(val.get("data"), str):
                raw = base64.b64decode(val["data"])
                return np.frombuffer(raw, dtype=dt).reshape(shp).copy()
            return np.asarray(val.get("data"), dtype=dt).reshape(shp)
        return {k: _decode_rpc(v) for k, v in val.items()}
    return [_decode_rpc(v) for v in val] if isinstance(val, list) else val


class RoleRpcTransport:
    """JSON-over-HTTP RPC client for RUAInfer role servers (``/rpc``, ``/health``)."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        api_key: str | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("base_url must be non-empty and timeout_s finite positive")
        self.base_url = cleaned
        self.rpc_url = cleaned if cleaned.endswith("/rpc") else f"{cleaned}/rpc"
        self.health_url = f"{cleaned.removesuffix('/rpc')}/health"
        self.timeout_s, self._headers = float(timeout_s), auth_headers(api_key)

    def health(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Query ``GET /health`` on the role endpoint."""
        st, body = _req("GET", self.health_url, None, self._headers, timeout_s)
        if st != 200:
            raise RoleRpcError(
                f"health {self.health_url} HTTP {st}", method="health", status_code=st
            )
        return dict(body) if isinstance(body, Mapping) else {"raw": body}

    def wait_for_ready(
        self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25
    ) -> dict[str, Any]:
        """Poll ``/health`` until HTTP 200 or ``timeout_s`` elapses."""
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                t = min(5.0, max(0.2, deadline - time.monotonic()))
                return self.health(timeout_s=t)
            except (OSError, RoleRpcError) as exc:
                if (rem := deadline - time.monotonic()) <= 0:
                    raise TimeoutError(f"{self.health_url} not ready: {exc}") from exc
                time.sleep(min(poll_interval_s, rem))

    def call(
        self,
        method: str,
        *,
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Invoke a RUAInfer ``POST /rpc`` method and decode its result."""
        env = {"method": method, "kwargs": _encode_rpc(dict(kwargs)) if kwargs else {}}
        t = self.timeout_s if timeout_s is None else float(timeout_s)
        st, body = _req("POST", self.rpc_url, env, self._headers, t)
        if st >= 400:
            detail = body.get("error", body) if isinstance(body, Mapping) else body
            raise RoleRpcError(f"HTTP {st}: {detail}", method=method, status_code=st)
        if not isinstance(body, Mapping):
            raise RoleRpcError("returned non-object payload", method=method)
        if body.get("ok") is False:
            err = body.get("error")
            m = isinstance(err, Mapping)
            code = str(err["code"]) if m and err.get("code") is not None else None
            msg = (err.get("message") or err) if m else err
            raise RoleRpcError(f"{msg}", method=method, code=code)
        dec = _decode_rpc(body)
        return dec["result"] if "result" in dec else dec


def _prep_media(
    kw: dict[str, Any], image: Any, frame_ref: str | None, op: str
) -> tuple[int, int] | None:
    if frame_ref is not None:
        kw["frame_ref"] = frame_ref
    if image is None:
        if frame_ref is None:
            raise ValueError(f"{op} requires either 'image' or 'frame_ref'")
        return None
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if not raw:
            raise ValueError("image bytes must be non-empty")
        kw["image"] = raw
        if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
            w = int.from_bytes(raw[16:20], "big")
            h = int.from_bytes(raw[20:24], "big")
            return (w, h) if w > 0 and h > 0 else None
        return None
    if type(image).__module__.split(".", 1)[0] == "numpy":
        import numpy as np

        if isinstance(image, np.ndarray):
            arr = np.ascontiguousarray(image)
            kw["image"] = arr
            return (int(arr.shape[1]), int(arr.shape[0])) if arr.ndim >= 2 else None
    raise TypeError(f"image must be bytes-like or ndarray, got {type(image).__name__}")


def _pair2(raw: Any, cast: Any) -> tuple[Any, Any] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (cast(raw[0]), cast(raw[1]))
    return None


class GrounderClient:
    """Client for the ``grounder`` role (``describe``, ``ground``, ``verify``)."""

    def __init__(
        self,
        target: RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = 180.0,
        default_point_mode: _Mode = "manipulation",
    ) -> None:
        if default_point_mode not in _POINT_MODES:
            raise ValueError("default_point_mode must be manipulation/native/surface")
        if isinstance(target, RoleRpcTransport):
            self._transport, eff = target, timeout_s
        elif isinstance(target, RoleEndpointConfig):
            if not target.url:
                raise ValueError(f"endpoint for {target.role.value!r} has no url")
            eff = target.timeout_s or timeout_s
            self._transport = RoleRpcTransport(
                target.url, timeout_s=eff, api_key=target.api_key
            )
        elif isinstance(target, str):
            eff, self._transport = (
                timeout_s,
                RoleRpcTransport(target, timeout_s=timeout_s),
            )
        else:
            raise TypeError(f"unexpected transport type: {type(target).__name__}")
        self._timeout_s, self._default_mode = float(eff), default_point_mode

    def wait_for_ready(
        self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25
    ) -> dict[str, Any]:
        """Poll endpoint health until ready."""
        return self._transport.wait_for_ready(
            timeout_s=timeout_s, poll_interval_s=poll_interval_s
        )

    def _call(self, method: str, kw: dict[str, Any] | None, t: float | None) -> Any:
        res = self._transport.call(
            method, kwargs=kw, timeout_s=self._timeout_s if t is None else t
        )
        return dict(res) if isinstance(res, Mapping) else {"raw": res}

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Call ``grounder.describe`` and return capability metadata."""
        return self._call("grounder.describe", None, timeout_s)

    def ground(
        self,
        image: Any = None,
        query: str = "",
        *,
        point_mode: _Mode | None = None,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> GroundResult:
        """Locate ``query`` in ``image`` or ``frame_ref`` as ``(x, y)``."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ground requires a non-empty query")
        mode = point_mode or self._default_mode
        if mode not in _POINT_MODES:
            raise ValueError("point_mode must be manipulation, native, or surface")
        kw: dict[str, Any] = {"query": query.strip(), "mode": mode}
        inferred = _prep_media(kw, image, frame_ref, "ground")
        d = self._call("grounder.ground", kw, timeout_s)
        xy = _pair2(d.get("point_xy"), float)
        ex = d.get("extra") if isinstance(d.get("extra"), Mapping) else {}
        sz = _pair2(d.get("image_size") or ex.get("image_size"), int) or inferred
        sc = d.get("score") if d.get("score") is not None else d.get("confidence")
        ans = d.get("answer") if d.get("answer") is not None else d.get("raw_text")
        fnd = bool(d.get("found", xy is not None))
        astr = str(ans) if ans is not None else None
        fsc = float(sc) if sc is not None else None
        return GroundResult(fnd, xy, sz, astr, fsc, d)

    def verify(
        self,
        image: Any = None,
        query: str | None = None,
        *,
        point_xy: Sequence[float | int] | None = None,
        isolated: bool = False,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> VerifyResult:
        """Verify candidate identity in ``image`` or ``frame_ref`` against ``query``."""
        q = query.strip() if isinstance(query, str) and query.strip() else None
        kw: dict[str, Any] = {"query": q, "isolated": bool(isolated)}
        _prep_media(kw, image, frame_ref, "verify")
        if point_xy is not None:
            if len(point_xy) != 2:
                raise ValueError(f"point_xy must be [x, y], got {point_xy!r}")
            kw["point_xy"] = [float(point_xy[0]), float(point_xy[1])]
        d = self._call("grounder.verify", kw, timeout_s)
        rv = d.get("verified") if d.get("verified") is not None else d.get("match")
        ver = bool(rv) if rv is not None else None
        ra = d.get("answer") if d.get("answer") is not None else d.get("reason")
        fb = "" if ver is None else ("yes" if ver else "no")
        ans = str(ra) if ra is not None else fb
        conf = float(d["confidence"]) if d.get("confidence") is not None else None
        return VerifyResult(ans, ver, conf, d)

    def __enter__(self) -> GrounderClient:
        return self

    def __exit__(self, *_: object) -> None:
        return None
