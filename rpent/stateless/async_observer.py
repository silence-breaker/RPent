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

"""Contact-window-aware asynchronous environment observer for lossless replanning."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from rpent.code_policy import CodePolicyTools
from rpent.inference import Decider, needs_replan, resolve_observer_media
from rpent.session import ObservationRing, ObsFrame
from rpent.utils.logging import get_logger

logger = get_logger("stateless.async_observer")
_CONTACT_WORDS = ("grasp", "pick", "close", "gripper", "place", "insert", "contact")
_CONTACT_FLAGS = ("in_contact", "contact", "grasping", "expect_grasp", "slip_detected")


@dataclass(frozen=True)
class AsyncObserverConfig:
    """Scheduling and sensitivity parameters for ``AsyncEnvironmentObserver``."""

    enabled: bool = True
    min_step_interval: int = 5
    contact_window_s: float = 1.5
    cooldown_s: float = 0.25
    replan_threshold: float = 0.7
    non_contact_replan_threshold: float | None = None
    grace_timeout_s: float = 1.0

    def __post_init__(self) -> None:
        if type(self.min_step_interval) is not int or self.min_step_interval <= 0:
            raise ValueError("min_step_interval must be a positive integer")
        for k in ("contact_window_s", "cooldown_s"):
            if not math.isfinite(vars(self)[k]) or vars(self)[k] < 0:
                raise ValueError(f"{k} must be finite and non-negative")
        rt = self.replan_threshold
        if not math.isfinite(rt) or not (0.0 <= rt <= 1.0):
            raise ValueError("replan_threshold must be in [0, 1]")
        nct = self.non_contact_replan_threshold
        if nct is not None and (not math.isfinite(nct) or not (0.0 <= nct <= 1.0)):
            raise ValueError("non_contact_replan_threshold must be in [0, 1]")


@dataclass(frozen=True)
class ObserverVerdict:
    """Recorded observer evaluation outcome."""

    needs_replan: bool
    probability: float
    reason: str
    contact_window: bool
    control_epoch: int
    cell: int
    backend: str = ""


class AsyncEnvironmentObserver:
    """Monitor mid-ACT steps and mid-stream frames to trigger lossless replanning."""

    def __init__(
        self,
        *,
        policy: CodePolicyTools,
        decider: Decider,
        obs_ring: ObservationRing | None = None,
        config: AsyncObserverConfig | None = None,
        on_verdict: Callable[[ObserverVerdict], None] | None = None,
    ) -> None:
        self._policy, self._decider, self._obs_ring = policy, decider, obs_ring
        self._cfg, self._on_verdict = config or AsyncObserverConfig(), on_verdict
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rpent-obs")
        self._steps, self._last_eval, self._last_contact = 0, 0.0, -1e9
        self._inflight = self._closed = False
        self._plan, self._verdicts = "", []

    @property
    def verdicts(self) -> list[ObserverVerdict]:
        """Return a snapshot list of recorded observer verdicts."""
        with self._lock:
            return list(self._verdicts)

    def set_active_plan(self, plan_text: str) -> None:
        """Record active cell or streamed plan text for ``needs_replan`` context."""
        with self._lock:
            self._plan = plan_text

    def attach(self) -> None:
        """Register mid-ACT step and post-ACT hooks on ``CodePolicyTools``."""
        if not self._cfg.enabled:
            return
        self._policy.set_act_step_hooks(
            on_act_started=self._on_act_started,
            on_act_step=self._on_act_step,
            on_act_finished=self._on_act_finished,
        )

    def detach(self) -> None:
        """Unregister hooks from ``CodePolicyTools``."""
        self._policy.set_act_step_hooks()

    def _in_contact(self, tool: str, st: Mapping[str, Any]) -> bool:
        t = tool.lower()
        if any(w in t for w in _CONTACT_WORDS):
            return True
        if any(bool(st.get(k)) for k in _CONTACT_FLAGS):
            return True
        return isinstance(r := st.get("result"), Mapping) and bool(r.get("contact"))

    def _on_act_started(
        self, act_ctx: dict[str, Any], get_imgs: Callable[[], Any]
    ) -> None:
        del get_imgs
        tool = str(act_ctx.get("tool", ""))
        args = act_ctx.get("arguments")
        if self._in_contact(tool, args if isinstance(args, Mapping) else {}):
            with self._lock:
                self._last_contact = time.monotonic()

    def _on_act_step(self, act_ctx: dict[str, Any], payload: Mapping[str, Any]) -> None:
        self._maybe_eval(act_ctx, payload, None)

    def _on_act_finished(self, act_ctx: dict[str, Any]) -> None:
        del act_ctx

    def on_act_completed(
        self, entry: Mapping[str, Any], get_imgs: Callable[[], Any]
    ) -> None:
        """Evaluate completed ACT entry asynchronously (legacy post-ACT hook path)."""
        res = entry.get("result")
        st = dict(res) if isinstance(res, Mapping) else {}
        self._maybe_eval(entry, st, get_imgs)

    def _maybe_eval(
        self,
        ctx: Mapping[str, Any],
        payload: Mapping[str, Any],
        get_imgs: Callable[[], Any] | None,
    ) -> None:
        if not self._cfg.enabled:
            return
        cfg, tool, now = self._cfg, str(ctx.get("tool", "")), time.monotonic()
        state = dict(payload)
        is_c = self._in_contact(tool, state)
        with self._lock:
            if self._closed or self._inflight:
                return
            self._steps += 1
            if is_c:
                self._last_contact = now
            contact = is_c or (now - self._last_contact) <= cfg.contact_window_s
            if not contact and (
                (self._steps % cfg.min_step_interval) != 0
                or (now - self._last_eval) < cfg.cooldown_s
            ):
                return
            self._inflight, self._last_eval = True, now
            plan = self._plan or f"robo.{tool}"
        cell, epoch = self._policy.current_cell, self._policy.control_epoch
        self._pool.submit(self._eval_bg, plan, state, get_imgs, contact, cell, epoch)

    def _decide(
        self,
        plan: str,
        st: Mapping[str, Any],
        imgs: Sequence[bytes],
        obs: ObsFrame | None,
        contact: bool,
        cell: int,
        epoch: int,
        prefix: str,
    ) -> ObserverVerdict:
        use_clips = not getattr(self._decider, "streams_live_video", False)
        u_imgs, refs, u_vids, vrefs = resolve_observer_media(
            obs, fallback_images=imgs, include_videos=use_clips
        )
        ans = self._decider.decide(
            [needs_replan()],
            text=plan,
            images=u_imgs,
            frame_refs=refs,
            videos=u_vids,
            video_refs=vrefs,
            state=st,
        )[0]
        p = ans.probability or 0.0
        eff_thr = (
            self._cfg.replan_threshold
            if (contact or self._cfg.non_contact_replan_threshold is None)
            else self._cfg.non_contact_replan_threshold
        )
        trig = p >= eff_thr
        sfx = f" (contact={contact})" if prefix.startswith("observer") else ""
        rsn = f"{prefix} p={p:.2f}{sfx}" if trig else ""
        v = ObserverVerdict(trig, p, rsn, contact, epoch, cell, ans.backend)
        with self._lock:
            self._verdicts.append(v)
        if self._on_verdict is not None:
            self._on_verdict(v)
        return v

    def _eval_bg(
        self,
        plan: str,
        st: dict[str, Any],
        get_imgs: Callable[[], Any] | None,
        contact: bool,
        cell: int,
        epoch: int,
    ) -> None:
        try:
            obs = self._obs_ring.newest() if self._obs_ring is not None else None
            has_media = bool(
                obs and (obs.images or obs.videos or obs.video_refs or obs.frame_ref)
            )
            imgs = (
                tuple(get_imgs()[1]) if (not has_media and get_imgs is not None) else ()
            )
            v = self._decide(
                plan, st, imgs, obs, contact, cell, epoch, "observer needs_replan"
            )
            if v.needs_replan and not self._closed:
                self._policy.interrupt_cell_for_replan(
                    v.reason,
                    cell=cell,
                    epoch=epoch,
                    grace_timeout_s=self._cfg.grace_timeout_s,
                )
        except Exception:
            logger.warning("AsyncEnvironmentObserver evaluation failed", exc_info=True)
        finally:
            with self._lock:
                self._inflight = False

    def check_mid_stream(
        self,
        plan_text: str,
        *,
        frame: ObsFrame | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> ObserverVerdict | None:
        """Synchronously check whether scene drift invalidated a streaming plan."""
        if not self._cfg.enabled:
            return None
        ring_obs = self._obs_ring.newest() if self._obs_ring is not None else None
        obs = frame if frame is not None else ring_obs
        merged = {
            **(obs.state if obs and obs.state else {}),
            **(dict(state) if state else {}),
        }
        with self._lock:
            contact = (
                time.monotonic() - self._last_contact
            ) <= self._cfg.contact_window_s
        c, e = self._policy.current_cell, self._policy.control_epoch
        return self._decide(
            plan_text, merged, (), obs, contact, c, e, "mid-stream needs_replan"
        )

    def close(self) -> None:
        """Detach hooks and shut down the observer worker pool."""
        with self._lock:
            self._closed = True
        self.detach()
        self._pool.shutdown(wait=True)
