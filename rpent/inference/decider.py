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

"""Freefall-style Typed Decider protocol, question builders, and Tier-0/VLM backends."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

from rpent.inference.transport import (
    auth_headers,
    build_vision_content,
    chat_completions_url,
    post_chat_completion,
)
from rpent.planner.utils.sdk import json_object
from rpent.utils.logging import get_logger

logger = get_logger("inference.decider")
QuestionKind = Literal["yes_no", "choice", "score"]

_DANGEROUS_RE = re.compile(
    r"\b(?:eval|exec|__import__|open|subprocess|os\.system|shutil\.rmtree|reset_world)\b"
)
_ADDRESS_RE = re.compile(
    r"\b(?:robot|arm|gripper|please|pick|grasp|place|move|stop|hold|"
    r"open|close|draw|paint|lift|lower)\b",
    re.I,
)
_INCOMPLETE_RE = re.compile(
    r"(?:\b(?:and|or|to|the|a|an|my|of|on|in|at|with|then|into|onto|"
    r"from|please|uh|um)\s*$|\.\.\.\s*$)",
    re.I,
)
DECIDER_SYSTEM_PROMPT = (
    'Answer strictly as JSON: {"answers": [{"name": str, ...}]}. '
    "yes_no->probability[0,1]; choice->choice&probabilities; score->score[0,levels-1]."
)
_SYS_PROMPT = DECIDER_SYSTEM_PROMPT


@dataclass(frozen=True)
class Question:
    """One typed question evaluated by a ``Decider``."""

    name: str
    kind: QuestionKind
    prompt: str
    options: tuple[str, ...] = ()
    levels: int | None = None


@dataclass(frozen=True)
class Answer:
    """Typed answer returned by a ``Decider``."""

    name: str
    kind: QuestionKind
    probability: float | None = None
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    score: float | None = None
    latency_ms: float = 0.0
    backend: str = ""
    confidence: float | None = None


def _clamp01(v: float) -> float:
    return 0.0 if not math.isfinite(v) else max(0.0, min(1.0, float(v)))


def validate_questions(questions: Sequence[Question]) -> None:
    """Validate that every question in ``questions`` is well-formed and unique."""
    seen: set[str] = set()
    for q in questions:
        if not isinstance(q.name, str) or not q.name.strip():
            raise ValueError("Question name must be non-empty")
        if q.name in seen:
            raise ValueError(f"Duplicate question name: {q.name!r}")
        seen.add(q.name)
        if q.kind not in ("yes_no", "choice", "score") or not q.prompt.strip():
            raise ValueError(f"invalid kind/prompt for {q.name!r}")
        if q.kind == "choice" and (
            len(q.options) < 2 or len(set(q.options)) != len(q.options)
        ):
            raise ValueError(f"choice question {q.name!r} requires >=2 unique options")
        if q.kind == "score" and (type(q.levels) is not int or not 2 <= q.levels <= 10):
            raise ValueError(f"score question {q.name!r} levels must be int in 2..10")


def addressed_to_agent() -> Question:
    """Ask whether a live utterance is addressed to the robot."""
    return Question("addressed_to_agent", "yes_no", "Addressed to the robot?")


def intent_complete() -> Question:
    """Ask whether a streaming utterance is complete enough to act on."""
    return Question("intent_complete", "yes_no", "Complete enough to act?")


def target_choice(options: Sequence[str], *, prompt: str | None = None) -> Question:
    """Select the intended target from candidate ``options``."""
    p = prompt or f"Select: {', '.join(options)}."
    return Question("target_choice", "choice", p, tuple(options))


def step_done(task: str = "") -> Question:
    """Ask whether the current task/step is already completed."""
    sfx = f" Task: {task.strip()}" if task.strip() else ""
    return Question("step_done", "yes_no", f"Task already completed?{sfx}")


def contact_risk(*, levels: int = 5) -> Question:
    """Rate physical collision/plunge risk in ``0..levels-1``."""
    return Question(
        "contact_risk", "score", f"Collision risk 0..{levels - 1}.", levels=levels
    )


def needs_replan() -> Question:
    """Ask whether state drift/slip invalidates the active plan."""
    return Question(
        "needs_replan",
        "yes_no",
        "Did an unexpected collision, object slip, or failed grasp invalidate "
        "the active motion plan? (Partial progress on an ongoing multi-step "
        "task is normal and NOT a failure.)",
    )


@runtime_checkable
class Decider(Protocol):
    """Protocol for fast typed decision backends."""

    def decide(
        self,
        questions: Sequence[Question],
        *,
        text: str = "",
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> list[Answer]: ...


class ProprioceptiveLocalDecider:
    """Zero-network (<2 ms) Tier-0 heuristic and proprioceptive decider."""

    def __init__(self, *, empty_grasp_gap_m: float = 0.002) -> None:
        if not math.isfinite(empty_grasp_gap_m) or empty_grasp_gap_m < 0:
            raise ValueError("empty_grasp_gap_m must be finite and non-negative")
        self.empty_grasp_gap_m = empty_grasp_gap_m

    def decide(
        self,
        questions: Sequence[Question],
        *,
        text: str = "",
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> list[Answer]:
        """Answer typed questions using local proprioception and syntax heuristics."""
        del images, frame_refs, videos, video_refs
        validate_questions(questions)
        t0, st = time.perf_counter(), state or {}
        ans = [self._one(q, text, st) for q in questions]
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return [replace(a, latency_ms=ms, backend="local:proprioceptive") for a in ans]

    def _one(self, q: Question, text: str, st: Mapping[str, Any]) -> Answer:
        n, k = q.name, q.kind
        if n == "step_done":
            if st.get("task_success") is True or st.get("solved") is True:
                return Answer(n, k, probability=0.99, confidence=0.99)
            p, c = (0.02, 0.95) if st.get("task_success") is False else (0.1, 0.25)
            return Answer(n, k, probability=p, confidence=c)
        if n == "needs_replan":
            gap = st.get("finger_gap_m")
            grasp = bool(st.get("expect_grasp") or st.get("grasping"))
            is_num = isinstance(gap, (int, float)) and math.isfinite(gap)
            if grasp and is_num and float(gap) < self.empty_grasp_gap_m:
                return Answer(n, k, probability=0.96, confidence=0.96)
            if st.get("slip_detected") is True or st.get("collision") is True:
                return Answer(n, k, probability=0.95, confidence=0.95)
            inner = st.get("result") if isinstance(st.get("result"), Mapping) else st
            ex = (
                inner.get("execution")
                if isinstance(inner, Mapping)
                and isinstance(inner.get("execution"), Mapping)
                else {}
            )
            st_code = inner.get("status") if isinstance(inner, Mapping) else None
            if (
                ex.get("ok") is False
                or ex.get("stopped") is not None
                or st_code
                in {"execution_failed", "infrastructure_error", "localization_failed"}
            ):
                return Answer(n, k, probability=0.95, confidence=0.95)
            if (
                not grasp
                and ex.get("ok") is True
                and ex.get("stopped") is None
                and st_code == "completed"
            ):
                fd = ex.get("final_dist_m")
                if not isinstance(fd, (int, float)) or float(fd) <= 0.03:
                    return Answer(n, k, probability=0.02, confidence=0.92)
            return Answer(n, k, probability=0.05, confidence=0.35)
        if n == "contact_risk":
            top = float((q.levels or 5) - 1)
            mz, tz = st.get("min_z"), st.get("target_z")
            if st.get("collision") is True or _DANGEROUS_RE.search(text):
                return Answer(n, k, score=top, confidence=0.98)
            if (
                isinstance(mz, (int, float))
                and isinstance(tz, (int, float))
                and tz < mz
            ):
                return Answer(n, k, score=top, confidence=0.95)
            return Answer(n, k, score=0.0, confidence=0.4)
        if n == "addressed_to_agent":
            s = text.strip()
            hit = (0.9, 0.85) if _ADDRESS_RE.search(s) else (0.35, 0.4)
            p, c = (0.0, 0.95) if not s else hit
            return Answer(n, k, probability=p, confidence=c)
        if n == "intent_complete":
            s = text.strip()
            if not s or _INCOMPLETE_RE.search(s):
                return Answer(n, k, probability=0.1, confidence=0.85)
            done = s.endswith((".", "!", "?")) or len(s.split()) >= 2
            p, c = (0.88, 0.75) if done else (0.45, 0.4)
            return Answer(n, k, probability=p, confidence=c)
        if k == "choice":
            low = text.lower()
            raw = {o: (0.85 if o.lower() in low else 0.15) for o in q.options}
            tot = sum(raw.values()) or 1.0
            probs = {o: round(v / tot, 4) for o, v in raw.items()}
            best = max(probs, key=lambda o: probs[o])
            conf = 0.9 if any(o.lower() in low for o in q.options) else 0.25
            return Answer(n, k, choice=best, probabilities=probs, confidence=conf)
        p = 0.5 if k == "yes_no" else None
        sc = 0.0 if k == "score" else None
        return Answer(n, k, probability=p, score=sc, confidence=0.2)


def _extract_json(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        ls = s.splitlines()
        s = "\n".join(
            ls[1 : (-1 if ls[-1].strip().startswith("```") else None)]
        ).strip()
    if (obj := json_object(s)) is not None:
        return obj
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i and (obj := json_object(s[i : j + 1])) is not None:
        return obj
    raise ValueError(f"no JSON object in decider reply: {raw_text!r}")


def _coerce_num(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(val) else None
    if isinstance(val, str):
        try:
            num = float(val.strip())
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def _coerce_prob(item: Mapping[str, Any]) -> float | None:
    if (num := _coerce_num(item.get("probability"))) is not None:
        return num
    for key in ("prob", "yes_no", "yes", "answer", "value", "result"):
        val = item.get(key)
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        if isinstance(val, str):
            low = val.strip().lower()
            if low in {"yes", "true"}:
                return 1.0
            if low in {"no", "false"}:
                return 0.0
        if (num := _coerce_num(val)) is not None:
            return num
    return None


def _parse_answer(q: Question, item: Mapping[str, Any], ms: float, be: str) -> Answer:
    if q.kind == "yes_no":
        p = _coerce_prob(item)
        if p is None:
            raise ValueError(f"missing numeric probability for {q.name!r}")
        return Answer(
            q.name, q.kind, probability=_clamp01(float(p)), latency_ms=ms, backend=be
        )
    if q.kind == "score":
        s = _coerce_num(item.get("score"))
        if s is None:
            raise ValueError(f"missing numeric score for {q.name!r}")
        top = float((q.levels or 5) - 1)
        val = max(0.0, min(top, float(s))) if math.isfinite(s) else 0.0
        return Answer(q.name, q.kind, score=val, latency_ms=ms, backend=be)
    rp, probs = item.get("probabilities"), None
    if isinstance(rp, Mapping):
        probs = {
            o: _clamp01(float(rp[o]))
            for o in q.options
            if isinstance(rp.get(o), (int, float))
        }
        if (tot := sum(probs.values())) > 0:
            probs = {k: round(v / tot, 4) for k, v in probs.items()}
    ch = item.get("choice")
    ok = isinstance(ch, str) and ch in q.options
    res = ch if ok else (max(probs, key=lambda o: probs[o]) if probs else None)
    if res is None:
        raise ValueError(f"invalid choice {ch!r} for {q.name!r}")
    return Answer(
        q.name, q.kind, choice=res, probabilities=probs, latency_ms=ms, backend=be
    )


def build_decider_query_prompt(
    questions: Sequence[Question],
    *,
    text: str = "",
    state: Mapping[str, Any] | None = None,
) -> str:
    """Serialize ``questions`` and optional context into decider JSON prompt text."""
    validate_questions(questions)
    qs = [
        {
            "name": q.name,
            "kind": q.kind,
            "prompt": q.prompt,
            **({"options": list(q.options)} if q.options else {}),
            **({"levels": q.levels} if q.levels is not None else {}),
        }
        for q in questions
    ]
    u_obj: dict[str, Any] = {"questions": qs}
    if text:
        u_obj["text"] = text
    if state:
        u_obj["state"] = dict(state)
    return json.dumps(u_obj, ensure_ascii=False, default=str)


def parse_decider_answers(
    questions: Sequence[Question],
    raw_reply: str,
    latency_ms: float,
    backend: str,
) -> list[Answer]:
    """Parse structured ``answers`` JSON returned by a VLM decider."""
    raw_ans = _extract_json(raw_reply).get("answers")
    if not isinstance(raw_ans, list):
        raise ValueError("decider JSON missing 'answers' list")
    by_n = {
        str(e["name"]): e for e in raw_ans if isinstance(e, Mapping) and "name" in e
    }
    out: list[Answer] = []
    for q in questions:
        if q.name not in by_n:
            raise ValueError(f"decider response omitted question {q.name!r}")
        out.append(_parse_answer(q, by_n[q.name], latency_ms, backend))
    return out


class OpenAICompatibleDecider:
    """Small VLM decider backed by an OpenAI-compatible ``/chat/completions`` API."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "default",
        api_key: str | None = None,
        timeout_s: float = 2.0,
        enable_thinking: bool = False,
        max_tokens: int = 256,
    ) -> None:
        if not base_url.strip() or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("base_url must be non-empty and timeout_s finite positive")
        self.url, self.model = chat_completions_url(base_url), model
        self.timeout_s, self.enable_thinking = float(timeout_s), bool(enable_thinking)
        self.max_tokens = int(max_tokens)
        self._headers, self._backend = auth_headers(api_key), f"openai:{model}"

    def decide(
        self,
        questions: Sequence[Question],
        *,
        text: str = "",
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> list[Answer]:
        """Evaluate all ``questions`` in a single multimodal VLM call."""
        raw_u = build_decider_query_prompt(questions, text=text, state=state)
        t0 = time.perf_counter()
        uc = build_vision_content(
            raw_u,
            images=images,
            frame_refs=frame_refs,
            videos=videos,
            video_refs=video_refs,
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": DECIDER_SYSTEM_PROMPT},
                {"role": "user", "content": uc},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        raw_c, _ = post_chat_completion(
            self.url,
            body,
            headers=self._headers,
            timeout_s=self.timeout_s,
            label="decider",
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return parse_decider_answers(questions, raw_c, ms, self._backend)


class CompositeDecider:
    """Tier-0 short-circuit decider falling back to a remote VLM when uncertain."""

    def __init__(
        self,
        *,
        local: Decider | None = None,
        remote: Decider | None = None,
        short_circuit_confidence: float = 0.85,
    ) -> None:
        sc = short_circuit_confidence
        if not math.isfinite(sc) or not 0.0 <= sc <= 1.0:
            raise ValueError("short_circuit_confidence must be in [0, 1]")
        self.local = local if local is not None else ProprioceptiveLocalDecider()
        self.remote, self.short_circuit_confidence = remote, sc

    @property
    def streams_live_video(self) -> bool:
        """Whether ``remote`` maintains an active live video-stream session."""
        return bool(getattr(self.remote, "streams_live_video", False))

    def decide(
        self,
        questions: Sequence[Question],
        *,
        text: str = "",
        images: Sequence[bytes] = (),
        frame_refs: Sequence[str] = (),
        videos: Sequence[bytes] = (),
        video_refs: Sequence[str] = (),
        state: Mapping[str, Any] | None = None,
    ) -> list[Answer]:
        """Short-circuit confident Tier-0 answers; batch uncertain ones to ``remote``."""
        validate_questions(questions)
        kw = {
            "text": text,
            "images": images,
            "frame_refs": frame_refs,
            "videos": videos,
            "video_refs": video_refs,
            "state": state,
        }
        local_ans = self.local.decide(questions, **kw)
        if self.remote is None:
            return local_ans
        thr = self.short_circuit_confidence
        pending = [i for i, a in enumerate(local_ans) if (a.confidence or 0.0) < thr]
        if not pending:
            return local_ans
        try:
            rem = self.remote.decide([questions[i] for i in pending], **kw)
        except Exception as exc:
            logger.warning("Remote decider failed (%s); using local", exc)
            return local_ans
        if len(rem) != len(pending):
            return local_ans
        merged = list(local_ans)
        for idx, ans in zip(pending, rem, strict=True):
            merged[idx] = ans
        return merged


__all__ = [
    "Answer",
    "CompositeDecider",
    "DECIDER_SYSTEM_PROMPT",
    "Decider",
    "OpenAICompatibleDecider",
    "ProprioceptiveLocalDecider",
    "Question",
    "QuestionKind",
    "addressed_to_agent",
    "build_decider_query_prompt",
    "contact_risk",
    "intent_complete",
    "needs_replan",
    "parse_decider_answers",
    "step_done",
    "target_choice",
    "validate_questions",
]
