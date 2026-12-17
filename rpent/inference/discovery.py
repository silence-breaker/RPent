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

"""RUAInfer gateway discovery, observation store upload, and InferenceContext."""

from __future__ import annotations

import base64
import threading
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rpent.inference.config import (
    ALL_MODEL_ROLES,
    OPENAI_HTTP_ROLES,
    InferenceConfig,
    ModelRole,
    ObservationUploadResult,
    RoleEndpointConfig,
    RoleProtocol,
    parse_model_role,
)
from rpent.inference.decider import (
    DECIDER_SYSTEM_PROMPT,
    CompositeDecider,
    Decider,
    OpenAICompatibleDecider,
    ProprioceptiveLocalDecider,
)
from rpent.inference.omni_stream import OmniStreamDecider, OmniVideoStreamSession
from rpent.inference.transport import (
    GrounderClient,
    RoleRpcTransport,
    auth_headers,
    http_get_json,
    http_post_json,
    openai_origin_url,
)
from rpent.utils.logging import get_logger

logger = get_logger("inference.discovery")

MANIFEST_PATH = "/v1/ruainfer/manifest"
ROLES_PATH = "/v1/ruainfer/roles"
HEALTH_PATH = "/health"
OBSERVATIONS_PATH = "/v1/ruainfer/observations"
MEDIA_UPLOAD_PATH = "/v1/ruainfer/media"
EVICT_PATH = "/v1/ruainfer/evict"
_KNOWN = frozenset(
    "url base_url endpoint ws_url protocol model_id model api_key timeout_s capabilities".split()
)


class ManifestDiscoveryError(RuntimeError):
    """Raised when RUAInfer gateway discovery fails or returns an invalid payload."""


@dataclass(frozen=True)
class RUAInferManifest:
    """Parsed RUAInfer discovery manifest."""

    protocol_version: str = "1.0"
    stack: str = ""
    hardware: str = ""
    roles: dict[ModelRole, RoleEndpointConfig] = field(default_factory=dict)
    named_roles: dict[str, RoleEndpointConfig] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _resolve_url(raw_url: str, base_url: str) -> str:
    s = raw_url.strip()
    if s.startswith(("http://", "https://", "ws://", "wss://")):
        return s
    return urllib.parse.urljoin(base_url.rstrip("/") + "/", s.lstrip("/"))


def _resolve_ws_url(raw_ws: str, base_url: str) -> str:
    s = raw_ws.strip()
    if s.startswith(("ws://", "wss://")):
        return s
    joined = _resolve_url(s, base_url)
    if joined.startswith("https://"):
        return "wss://" + joined[len("https://") :]
    if joined.startswith("http://"):
        return "ws://" + joined[len("http://") :]
    return joined


def _split_sub(key: str) -> tuple[str, bool]:
    sep = min((i for i in (key.find(":"), key.find(".")) if i >= 0), default=-1)
    return (key[:sep], True) if sep >= 0 else (key, False)


def _parse_role(role: ModelRole, entry: Any, base_url: str) -> RoleEndpointConfig:
    dproto: RoleProtocol = "openai_http" if role in OPENAI_HTTP_ROLES else "role_rpc"
    if isinstance(entry, str):
        u = _resolve_url(entry, base_url)
        p: RoleProtocol = "omni_stream" if u.startswith(("ws://", "wss://")) else dproto
        return RoleEndpointConfig(role, u, p)
    if not isinstance(entry, Mapping):
        raise ManifestDiscoveryError(f"invalid role entry for {role.value!r}")
    raw_url = (
        entry.get("url")
        or entry.get("base_url")
        or entry.get("endpoint")
        or entry.get("ws_url")
    )
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ManifestDiscoveryError(f"role {role.value!r} is missing a valid 'url'")
    rp = str(entry.get("protocol") or entry.get("api") or dproto).strip().lower()
    if rp in ("omni_stream", "omni", "ws") or raw_url.strip().startswith(
        ("ws://", "wss://")
    ):
        proto: RoleProtocol = "omni_stream"
    elif rp in ("openai", "openai_http", "http"):
        proto = "openai_http"
    else:
        proto = "role_rpc"
    caps = entry.get("capabilities")
    seq = isinstance(caps, Sequence) and not isinstance(caps, (str, bytes))
    mid = entry.get("model_id") or entry.get("model")
    ts = float(entry["timeout_s"]) if entry.get("timeout_s") is not None else None
    key = str(entry["api_key"]) if entry.get("api_key") else None
    ex = {str(k): v for k, v in entry.items() if k not in _KNOWN}
    raw_ws = entry.get("ws_url")
    if isinstance(raw_ws, str) and raw_ws.strip():
        ex["ws_url"] = _resolve_ws_url(raw_ws, base_url)
    ctup = tuple(str(c) for c in caps) if seq else ()
    url = _resolve_url(raw_url, base_url)
    mstr = str(mid).strip() if mid else None
    return RoleEndpointConfig(role, url, proto, mstr, key, ts, ctup, ex)


def fetch_ruainfer_manifest(
    ruainfer_url: str,
    *,
    timeout_s: float = 5.0,
    headers: Mapping[str, str] | None = None,
) -> RUAInferManifest:
    """Discover roles from a RUAInfer gateway (``/manifest``, ``/roles``, ``/health``)."""
    base = ruainfer_url.strip().rstrip("/")
    if not base:
        raise ManifestDiscoveryError("ruainfer_url must be non-empty")
    paths = (MANIFEST_PATH, ROLES_PATH, HEALTH_PATH)
    cands = [base] if base.endswith(paths) else [f"{base}{p}" for p in paths]
    origin, payload, last_err = openai_origin_url(base), None, ""
    for url in cands:
        try:
            st, body = http_get_json(url, headers=headers, timeout_s=timeout_s)
        except OSError as exc:
            raise ManifestDiscoveryError(f"failed to fetch {url}: {exc}") from exc
        if st == 404:
            last_err = f"HTTP 404 at {url}"
            continue
        if st != 200 or not isinstance(body, Mapping):
            raise ManifestDiscoveryError(f"discovery {url} returned HTTP {st}")
        payload = body
        break
    if payload is None:
        raise ManifestDiscoveryError(f"no discovery endpoint at {base} ({last_err})")
    raw_roles = payload.get("roles")
    if not isinstance(raw_roles, Mapping):
        raise ManifestDiscoveryError("discovery payload missing 'roles' mapping")

    roles: dict[ModelRole, RoleEndpointConfig] = {}
    named: dict[str, RoleEndpointConfig] = {}
    for key, raw_entry in raw_roles.items():
        ks = str(key).strip()
        pfx, is_n = _split_sub(ks)
        ep = _parse_role(parse_model_role(pfx), raw_entry, origin)
        if is_n:
            named[ks] = ep
        else:
            roles[ep.role] = ep
    if isinstance(raw_named := payload.get("named_roles"), Mapping):
        for key, raw_entry in raw_named.items():
            ks = str(key).strip()
            r = parse_model_role(_split_sub(ks)[0])
            named[ks] = _parse_role(r, raw_entry, origin)
    ver = str(payload.get("protocol_version") or "1.0")
    stk, hw = str(payload.get("stack") or ""), str(payload.get("hardware") or "")
    ex = dict(payload.get("extra") or {})
    return RUAInferManifest(ver, stk, hw, roles, named, ex, dict(payload))


class InferenceContext:
    """Resolved endpoints, observation store client, and lazy grounder client."""

    def __init__(
        self,
        *,
        config: InferenceConfig,
        manifest: RUAInferManifest | None,
        endpoints: Mapping[ModelRole, RoleEndpointConfig],
        named_endpoints: Mapping[str, RoleEndpointConfig] | None = None,
    ) -> None:
        self.config, self.manifest = config, manifest
        self.endpoints = dict(endpoints)
        self.named_endpoints = dict(named_endpoints or {})
        self._lock, self._grounder_client = threading.Lock(), None
        ru = config.ruainfer_url
        self._ruainfer_url = ru.rstrip("/") if ru else None
        mu = config.media_upload_url
        self._media_upload_url = mu.rstrip("/") if mu else None
        cp = manifest.extra.get("control_plane") if manifest else None
        self._cp: dict[str, str] = {}
        if isinstance(cp, Mapping):
            self._cp = {str(k): v for k, v in cp.items() if isinstance(v, str)}
        self._supported: dict[str, bool] = {}
        self._closed = False

    @property
    def supports_observation_store(self) -> bool:
        """Whether RUAInfer observation upload is advertised or available."""
        if self._ruainfer_url is None:
            return False
        with self._lock:
            if "obs" in self._supported:
                return self._supported["obs"]
        if self.manifest is None or "observations_path" in self._cp:
            return True
        caps = self.manifest.extra.get("capabilities")
        seq = isinstance(caps, Sequence) and not isinstance(caps, (str, bytes))
        return seq and bool({"observation_store", "observations"} & set(caps))

    def endpoint(self, role: ModelRole | str) -> RoleEndpointConfig | None:
        """Return resolved endpoint configuration for ``role``, if any."""
        return self.endpoints.get(parse_model_role(role))

    @property
    def planner(self) -> RoleEndpointConfig | None:
        """Return resolved planner endpoint config."""
        return self.endpoints.get(ModelRole.PLANNER)

    @property
    def observer(self) -> RoleEndpointConfig | None:
        """Return resolved observer endpoint config."""
        return self.endpoints.get(ModelRole.OBSERVER)

    @property
    def decider_endpoint(self) -> RoleEndpointConfig | None:
        """Return resolved decider endpoint config."""
        return self.endpoints.get(ModelRole.DECIDER)

    @property
    def duplex(self) -> RoleEndpointConfig | None:
        """Return resolved full-duplex endpoint config."""
        return self.endpoints.get(ModelRole.DUPLEX)

    @property
    def grounder(self) -> GrounderClient | None:
        """Return cached ``GrounderClient`` for the ``grounder`` role, if configured."""
        ep = self.endpoints.get(ModelRole.GROUNDER)
        if ep is None or not ep.url:
            return None
        with self._lock:
            if self._closed:
                raise RuntimeError("InferenceContext is closed")
            if self._grounder_client is None:
                t = ep.timeout_s or 60.0
                tr = RoleRpcTransport(ep.url, timeout_s=t, api_key=ep.api_key)
                self._grounder_client = GrounderClient(
                    tr, timeout_s=ep.timeout_s or 180.0
                )
            return self._grounder_client

    def build_omni_stream_session(
        self,
        *,
        role: ModelRole | None = None,
        system_prompt: str | None = DECIDER_SYSTEM_PROMPT,
        query_timeout_s: float = 10.0,
    ) -> OmniVideoStreamSession | None:
        """Build a live ``OmniVideoStreamSession`` if any streaming role exposes a ``ws_url``."""
        order = (
            (role,)
            if role is not None
            else (ModelRole.DECIDER, ModelRole.OBSERVER, ModelRole.DUPLEX)
        )
        for cand in order:
            ep = self.endpoint(cand)
            if ep is None or not (ws_url := ep.ws_stream_url):
                continue
            hdrs = auth_headers(ep.api_key) if ep.api_key else None
            return OmniVideoStreamSession(
                ws_url,
                model=ep.model_id,
                system_prompt=system_prompt,
                query_timeout_s=ep.timeout_s or query_timeout_s,
                headers=hdrs,
            )
        return None

    def build_decider(
        self,
        *,
        omni_session: OmniVideoStreamSession | None = None,
        timeout_s: float = 2.0,
        short_circuit_confidence: float = 0.85,
        enable_thinking: bool = False,
    ) -> Decider:
        """Build a ``CompositeDecider`` backed by ``omni_stream`` or HTTP ``decider``/``observer``."""
        ep, rem = self.decider_endpoint or self.observer, None
        if omni_session is not None:
            t = (
                ep.timeout_s
                if (ep is not None and ep.timeout_s is not None)
                else max(timeout_s, 10.0)
            )
            rem = OmniStreamDecider(omni_session, borrow_session=True, timeout_s=t)
        elif (
            ep is not None
            and ep.protocol == "omni_stream"
            and (ws_url := ep.ws_stream_url)
        ):
            t = ep.timeout_s if ep.timeout_s is not None else max(timeout_s, 10.0)
            hdrs = auth_headers(ep.api_key) if ep.api_key else None
            sess = OmniVideoStreamSession(
                ws_url,
                model=ep.model_id,
                system_prompt=DECIDER_SYSTEM_PROMPT,
                query_timeout_s=t,
                headers=hdrs,
            )
            rem = OmniStreamDecider(sess, borrow_session=False, timeout_s=t)
        elif ep is not None and ep.url:
            t = ep.timeout_s if ep.timeout_s is not None else timeout_s
            kw = {
                "api_key": ep.api_key,
                "timeout_s": t,
                "enable_thinking": enable_thinking,
            }
            rem = OpenAICompatibleDecider(
                base_url=ep.url, model=ep.model_id or "default", **kw
            )
        loc, sc = ProprioceptiveLocalDecider(), short_circuit_confidence
        return CompositeDecider(local=loc, remote=rem, short_circuit_confidence=sc)

    def _post_cp(
        self,
        url: str,
        pl: Mapping[str, Any],
        feat: str,
        hdrs: Mapping[str, str] | None,
        ts: float,
    ) -> tuple[bool, Any]:
        try:
            st, body = http_post_json(url, pl, headers=hdrs, timeout_s=ts)
        except (OSError, ValueError) as exc:
            logger.debug("%s skipped (%s): %s", feat, url, exc)
            return False, None
        if st in {404, 405, 501}:
            with self._lock:
                self._supported[feat] = False
            return False, None
        if 200 <= st < 300:
            with self._lock:
                self._supported[feat] = True
            return True, body
        return False, None

    def put_observation(
        self,
        session_id: str,
        *,
        frames: Sequence[Any] | Mapping[str, Any],
        observation_id: str | None = None,
        seq: int | None = None,
        state: Mapping[str, Any] | None = None,
        timestamp_s: float | None = None,
        timeout_s: float = 5.0,
    ) -> ObservationUploadResult | None:
        """Upload observation frames to ``/v1/ruainfer/observations``."""
        if not self.supports_observation_store or self._ruainfer_url is None:
            return None
        if isinstance(frames, Mapping):
            its = list(frames.items())
        else:
            its = [(f"cam_{i}", f) for i, f in enumerate(frames)]
        enc: list[dict[str, Any]] = []
        for name, item in its:
            if isinstance(item, (bytes, bytearray, memoryview)):
                b64 = base64.b64encode(bytes(item)).decode("ascii")
                enc.append(
                    {"camera": str(name), "encoding": "png_base64", "data_b64": b64}
                )
            elif isinstance(item, Mapping):
                enc.append({"camera": str(name), **dict(item)})
            else:
                raise TypeError(f"unsupported frame entry type: {type(item).__name__}")
        pl: dict[str, Any] = {"session_id": session_id, "frames": enc}
        if observation_id is not None:
            pl["observation_id"] = observation_id
        if seq is not None:
            pl["seq"] = int(seq)
        if state is not None:
            pl["state"] = dict(state)
        if timestamp_s is not None:
            pl["timestamp_s"] = float(timestamp_s)
        path = self._cp.get("observations_path", OBSERVATIONS_PATH)
        url = _resolve_url(path, openai_origin_url(self._ruainfer_url))
        ok, body = self._post_cp(url, pl, "obs", None, timeout_s)
        if not ok or not isinstance(body, Mapping):
            return None
        rr = body.get("frame_refs")
        refs = (
            {str(k): str(v) for k, v in rr.items()} if isinstance(rr, Mapping) else {}
        )
        if not refs and isinstance(body.get("frame_ref"), str):
            refs["default"] = str(body["frame_ref"])
        oid = str(body.get("observation_id") or observation_id or "")
        return ObservationUploadResult(oid, refs, dict(body))

    @property
    def supports_media_upload(self) -> bool:
        """Whether RUAInfer media pre-upload (``/v1/ruainfer/media``) is available."""
        if self._media_upload_url is None and self._ruainfer_url is None:
            return False
        with self._lock:
            return self._supported.get("media", True)

    def put_media(
        self,
        media_id: str,
        raw_bytes: bytes,
        *,
        media_type: str = "video/mp4",
        camera: str = "primary",
        meta: Mapping[str, Any] | None = None,
        timeout_s: float = 5.0,
    ) -> str | None:
        """Upload raw media bytes to ``/v1/ruainfer/media`` and return its URL."""
        if not raw_bytes or not self.supports_media_upload:
            return None
        if self._media_upload_url is not None:
            p = urllib.parse.urlparse(self._media_upload_url).path.rstrip("/")
            url = (
                self._media_upload_url
                if p and p != "/v1"
                else f"{openai_origin_url(self._media_upload_url)}{MEDIA_UPLOAD_PATH}"
            )
        else:
            assert self._ruainfer_url is not None
            path = (
                self._cp.get("media_upload_path")
                or self._cp.get("media_path")
                or MEDIA_UPLOAD_PATH
            )
            url = _resolve_url(path, openai_origin_url(self._ruainfer_url))
        b64 = base64.b64encode(bytes(raw_bytes)).decode("ascii")
        pl: dict[str, Any] = {
            "media_id": media_id,
            "camera": camera,
            "media_type": media_type,
            "data_b64": b64,
        }
        if meta:
            pl["meta"] = dict(meta)
        hdrs = auth_headers(self.planner.api_key) if self.planner else None
        ok, body = self._post_cp(url, pl, "media", hdrs, timeout_s)
        if not ok or not isinstance(body, Mapping):
            return None
        for key in ("url", "media_url", "video_url", "ref"):
            val = body.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    def evict_planner(
        self,
        *,
        mode: str = "soft",
        session_id: str | None = None,
        episode_id: str | None = None,
        turn: int | None = None,
        timeout_s: float = 2.0,
    ) -> bool:
        """Issue best-effort KV-cache eviction on ``/v1/ruainfer/evict``."""
        ep = self.planner
        if ep is None or not ep.url:
            return False
        with self._lock:
            if self._supported.get("evict") is False:
                return False
        pl: dict[str, Any] = {"mode": str(mode)}
        for k, v in (
            ("session_id", session_id),
            ("episode_id", episode_id),
            ("turn", turn),
        ):
            if v is not None:
                pl[k] = int(v) if k == "turn" else v
        url = f"{openai_origin_url(ep.url)}{EVICT_PATH}"
        return self._post_cp(url, pl, "evict", auth_headers(ep.api_key), timeout_s)[0]

    def close(self) -> None:
        """Mark context closed and release cached clients."""
        with self._lock:
            self._closed, self._grounder_client = True, None

    def __enter__(self) -> InferenceContext:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_inference_context(config: InferenceConfig) -> InferenceContext:
    """Resolve ``config`` (optional RUAInfer discovery + per-role overrides)."""
    ru = config.ruainfer_url
    m = (
        fetch_ruainfer_manifest(ru, timeout_s=config.discovery_timeout_s)
        if ru
        else None
    )
    eps: dict[ModelRole, RoleEndpointConfig] = {}
    for role in ALL_MODEL_ROLES:
        m_ep, o_ep = (m.roles.get(role) if m else None), config.role_config(role)
        if m_ep is not None:
            eps[role] = m_ep.merged_with(o_ep)
        elif o_ep is not None:
            eps[role] = o_ep
    return InferenceContext(
        config=config,
        manifest=m,
        endpoints=eps,
        named_endpoints=m.named_roles if m else {},
    )
