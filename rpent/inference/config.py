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

"""Model role definitions, typed RPC results, and multi-role inference config."""

from __future__ import annotations

import math
import os
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

RoleProtocol = Literal["openai_http", "omni_stream", "role_rpc"]


class ModelRole(str, Enum):
    """Supported model roles served via RUAInfer or direct HTTP endpoints."""

    PLANNER = "planner"
    OBSERVER = "observer"
    DECIDER = "decider"
    DUPLEX = "duplex"
    GROUNDER = "grounder"


ALL_MODEL_ROLES: tuple[ModelRole, ...] = tuple(ModelRole)
OPENAI_HTTP_ROLES = frozenset(
    {ModelRole.PLANNER, ModelRole.OBSERVER, ModelRole.DECIDER, ModelRole.DUPLEX}
)
RPC_ROLES = frozenset({ModelRole.GROUNDER})


def parse_model_role(value: str | ModelRole) -> ModelRole:
    """Normalize a string or ``ModelRole`` into a canonical ``ModelRole``."""
    if isinstance(value, ModelRole):
        return value
    if not isinstance(value, str):
        raise ValueError(f"role must be str or ModelRole, got {type(value).__name__}")
    try:
        return ModelRole(value.strip().lower().replace("-", "_"))
    except ValueError as exc:
        raise ValueError(f"unknown model role {value!r}") from exc


@dataclass(frozen=True)
class ObservationUploadResult:
    """Server-side observation handles returned by ``/v1/ruainfer/observations``."""

    observation_id: str
    frame_refs: dict[str, str] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GroundResult:
    """Result returned by ``grounder.ground``."""

    found: bool
    point_xy: tuple[float, float] | None = None
    image_size: tuple[int, int] | None = None
    answer: str | None = None
    score: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifyResult:
    """Result returned by ``grounder.verify``."""

    answer: str
    verified: bool | None = None
    confidence: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Grounder(Protocol):
    """Protocol for 2D/surface visual grounding and verification clients."""

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]: ...
    def ground(self, image: Any = None, query: str = "", **kw: Any) -> GroundResult: ...
    def verify(
        self, image: Any = None, query: str | None = None, **kw: Any
    ) -> VerifyResult: ...


@dataclass(frozen=True)
class RoleEndpointConfig:
    """Connection settings for one inference role."""

    role: ModelRole
    url: str | None = None
    protocol: RoleProtocol = "openai_http"
    model_id: str | None = None
    api_key: str | None = None
    timeout_s: float | None = None
    capabilities: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.protocol not in ("openai_http", "omni_stream", "role_rpc"):
            raise ValueError(f"invalid protocol {self.protocol!r}")
        if self.timeout_s is not None and (
            not math.isfinite(self.timeout_s) or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")

    @property
    def ws_stream_url(self) -> str | None:
        """Return WebSocket ``/v1/video/chat/stream`` URL for ``omni_stream`` roles."""
        ws = self.extra.get("ws_url")
        if isinstance(ws, str) and ws.strip():
            return ws.strip()
        if not self.url:
            return None
        raw = self.url.strip()
        if raw.startswith(("ws://", "wss://")):
            return raw
        if self.protocol != "omni_stream" and "video_stream" not in self.capabilities:
            return None
        parsed = urllib.parse.urlsplit(raw)
        if not parsed.netloc:
            return None
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return urllib.parse.urlunsplit(
            (scheme, parsed.netloc, "/v1/video/chat/stream", "", "")
        )

    def merged_with(self, ov: RoleEndpointConfig | None) -> RoleEndpointConfig:
        """Overlay explicit fields from ``ov`` onto this endpoint."""
        if ov is None:
            return self
        has_u = ov.url is not None
        u = ov.url if has_u else self.url
        ex = {**self.extra, **ov.extra}
        has_ws = isinstance(ov.extra.get("ws_url"), str) and bool(
            str(ov.extra["ws_url"]).strip()
        )
        p = ov.protocol if (has_u or has_ws) else self.protocol
        ts = ov.timeout_s if ov.timeout_s is not None else self.timeout_s
        m = ov.model_id or self.model_id
        k = ov.api_key or self.api_key
        c = ov.capabilities or self.capabilities
        return RoleEndpointConfig(self.role, u, p, m, k, ts, c, ex)


def _clean(val: Any) -> str | None:
    return (str(val).strip() or None) if val is not None else None


def _get(args: Any, key: str) -> Any:
    if args is None:
        return None
    return args.get(key) if isinstance(args, Mapping) else vars(args).get(key)


_ALIASES: dict[ModelRole, tuple[tuple[str, ...], ...]] = {
    ModelRole.PLANNER: (
        ("base_url",),
        ("OPENAI_BASE_URL",),
        ("model",),
        ("OPENAI_MODEL",),
    ),
    ModelRole.GROUNDER: (("molmo_url",), ("MOLMO_URL",), (), ()),
}


@dataclass(frozen=True)
class InferenceConfig:
    """Resolved RUAInfer discovery URL and explicit per-role overrides."""

    ruainfer_url: str | None = None
    planner: RoleEndpointConfig | None = None
    observer: RoleEndpointConfig | None = None
    decider: RoleEndpointConfig | None = None
    duplex: RoleEndpointConfig | None = None
    grounder: RoleEndpointConfig | None = None
    media_upload_url: str | None = None
    evict_on_turn_end: bool = True
    discovery_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.discovery_timeout_s) or self.discovery_timeout_s <= 0:
            raise ValueError("discovery_timeout_s must be finite and positive")

    def role_config(self, role: ModelRole | str) -> RoleEndpointConfig | None:
        """Return the explicit override configured for ``role``, if any."""
        return vars(self)[parse_model_role(role).value]

    def has_any_endpoint(self) -> bool:
        """Return ``True`` when discovery or at least one role override is set."""
        return bool(self.ruainfer_url) or any(
            self.role_config(r) is not None for r in ALL_MODEL_ROLES
        )

    @classmethod
    def from_args(
        cls, args: Any = None, *, env: Mapping[str, str] | None = None
    ) -> InferenceConfig:
        """Build ``InferenceConfig`` from CLI args/mapping and environment variables."""
        environ = os.environ if env is None else env

        def _pick(ak: Sequence[str], ek: Sequence[str]) -> str | None:
            for k in ak:
                if (v := _clean(_get(args, k))) is not None:
                    return v
            for k in ek:
                if (v := _clean(environ.get(k))) is not None:
                    return v
            return None

        ruainfer_url = _pick(("ruainfer_url",), ("RUAINFER_URL",))
        media_upload_url = _pick(("media_upload_url",), ("RUAINFER_MEDIA_UPLOAD_URL",))
        default_key = _pick(("api_key",), ("OPENAI_API_KEY",))
        eps: dict[str, RoleEndpointConfig | None] = {}
        for role in ALL_MODEL_ROLES:
            n, up = role.value, role.value.upper()
            proto: RoleProtocol = (
                "openai_http" if role in OPENAI_HTTP_ROLES else "role_rpc"
            )
            ua, ue, ma, me = _ALIASES.get(role, ((), (), (), ()))
            url = _pick((f"{n}_url", *ua), (f"RPENT_{up}_URL", *ue))
            ws_url = _pick((f"{n}_ws_url",), (f"RPENT_{up}_WS_URL",))
            mid = _pick((f"{n}_model", *ma), (f"RPENT_{up}_MODEL", *me))
            key = _pick((f"{n}_api_key",), (f"RPENT_{up}_API_KEY",))
            ex: dict[str, Any] = {}
            if ws_url is None and url and url.startswith(("ws://", "wss://")):
                ws_url = url
            if ws_url:
                proto = "omni_stream"
                ex["ws_url"] = ws_url
                if url is None:
                    url = ws_url
            if key is None and proto in ("openai_http", "omni_stream"):
                key = default_key
            ep = (
                RoleEndpointConfig(role, url, proto, mid, key, extra=ex)
                if (url or mid or ws_url)
                else None
            )
            eps[n] = ep
        obs, pln = eps["observer"], eps["planner"]
        if obs and obs.url is None and pln and pln.url and not ruainfer_url:
            k = obs.api_key or pln.api_key
            eps["observer"] = replace(obs, url=pln.url, api_key=k)
        evict = _get(args, "evict_on_turn_end")
        ev = True if evict is None else bool(evict)
        return cls(
            ruainfer_url=ruainfer_url,
            media_upload_url=media_upload_url,
            evict_on_turn_end=ev,
            **eps,
        )
