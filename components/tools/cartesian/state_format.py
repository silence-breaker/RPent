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

"""Shared ndarray IPC, observation refs, frame resizing, grounding, and receipt helpers."""

from __future__ import annotations

import io
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, create_model

from components.tools.cartesian.runtime import DEFAULT_MAX_STEPS, MAX_TRAJECTORY_ROWS
from rpent.session import StepRecord
from rpent.tools import ToolResult
from rpent.utils.serialization import NDARRAY_WIRE_KEY as NDARRAY_WIRE_KEY
from rpent.utils.serialization import decode_ndarray_wire as decode_ndarray_wire
from rpent.utils.serialization import encode_ndarray_wire
from rpent.utils.transforms import transform_points

STATE_SCHEMA = "rpent.cartesian.current_state.v1"
MOLMO_DIRECT_XYZ_ERROR = (
    "Molmo mode requires target.query plus optional offset_xyz; direct xyz is disabled"
)
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
ExplanationText = Annotated[str, Field(min_length=1, max_length=800)]
MaxSteps = Annotated[int, Field(ge=1, le=MAX_TRAJECTORY_ROWS)]


def _to_tuple(v: Any) -> Any:
    return tuple(v) if isinstance(v, list) else v


Vec3 = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat], BeforeValidator(_to_tuple)
]
Quat4 = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat],
    BeforeValidator(_to_tuple),
]


class MolmoGroundTarget(BaseModel):
    """Target specification grounded from an RGB camera via Molmo."""

    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, Field(min_length=1)] = Field(
        description="Visual target point description."
    )
    camera: str | None = None
    offset_xyz: Vec3 = (0.0, 0.0, 0.0)


_FIELDS = (
    ("rgb", None),
    ("depth", "meter"),
    ("intrinsics", "pixel"),
    ("world_from_camera", None),
)


def encode_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an HxWx3 uint8 RGB array to PNG bytes with fast compression."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def is_unit_quaternion(values: Sequence[float], *, tol: float = 0.01) -> bool:
    """Return whether a 4-component quaternion has norm within ``tol`` of 1."""
    return abs(float(np.linalg.norm(np.asarray(values, float))) - 1.0) <= tol


def backproject_pixel_to_world(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    world_from_camera: np.ndarray,
    col: int,
    row: int,
) -> tuple[list[float] | None, str | None]:
    """Back-project one ``(col, row)`` depth pixel to world XYZ meters."""
    h, w = depth_m.shape[:2]
    if not (0 <= col < w and 0 <= row < h):
        return None, "pixel outside source image"
    z = float(depth_m[row, col])
    if not np.isfinite(z) or z <= 0.0:
        return None, "selected pixel has no valid measured depth"
    k = np.asarray(intrinsics, float)
    x = (col + 0.5 - k[0, 2]) * z / k[0, 0]
    y = (row + 0.5 - k[1, 2]) * z / k[1, 1]
    pt = np.array([x, y, z], float)
    xyz = transform_points(np.asarray(world_from_camera, float), pt).astype(np.float32)
    if not np.isfinite(xyz).all():
        return None, "selected pixel has no valid measured depth"
    return [float(v) for v in xyz], None


class StepArtifactRefs:
    """Hold only the latest native frame plus the arrays advertised in this cell."""

    def __init__(self, *, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self.size = 0
        self._step_idx: int | None = None
        self._arrays: dict[str, dict[str, np.ndarray]] | None = None
        self._rows: dict[tuple[str, str | int], list[dict[str, Any]]] = {}
        self._tokens: dict[str, np.ndarray] = {}

    def put_step(self, step_idx: int, arrays: dict[str, dict[str, np.ndarray]]) -> None:
        """Cache the latest step's camera arrays for reference issuance."""
        if self._step_idx is None or step_idx >= self._step_idx:
            self._step_idx = step_idx
            self._arrays = arrays

    def get_array(self, step_idx: int, camera: str, kind: str) -> np.ndarray:
        """Return the cached NumPy array for ``(step_idx, camera, kind)``."""
        if self._arrays is None or self._step_idx != step_idx:
            raise KeyError(step_idx)
        return self._arrays[camera][kind]

    def clear(self, *, keep_step: int | None = None) -> None:
        """Clear advertised tokens and optionally evict cached step arrays."""
        if keep_step is None or self._step_idx != keep_step:
            self._step_idx = None
            self._arrays = None
        self._rows.clear()
        self._tokens.clear()
        self.size = 0

    def check_capacity(self, needed: int) -> None:
        """Raise ``RuntimeError`` if retaining ``needed`` bytes exceeds ``max_bytes``."""
        if self.size + needed > self.max_bytes:
            raise RuntimeError("observation retention limit reached")

    def refs_for_step(
        self,
        rec: StepRecord,
        cameras: Sequence[str],
        *,
        extra_items: Sequence[tuple[str, str, str, str | None, np.ndarray]] = (),
    ) -> list[dict[str, Any]]:
        """Reserve camera and fixed-reference bytes together before issuing tokens."""
        st, s = rec.state, rec.step_idx
        ep, obs = st["episode_id"], st["observation_id"]
        groups: dict[int | str, list[tuple[str, str, str | None, np.ndarray]]] = {s: []}
        if (ep, s) not in self._rows:
            if self._arrays is None or self._step_idx != s:
                raise KeyError(s)
            arrs = self._arrays
            groups[s] = [
                (c, k, u, arrs[c][k])
                for c in cameras
                if c in arrs
                for k, u in _FIELDS
                if k in arrs[c]
            ]
        for oid, cam, kind, units, arr in extra_items:
            ents = groups.setdefault(oid, [])
            if (ep, oid) not in self._rows:
                ents.append((cam, kind, units, arr))
        needed = sum(a.nbytes for items in groups.values() for *_, a in items)
        self.check_capacity(needed)
        for key, items in groups.items():
            rows = self._rows.setdefault((ep, key), [])
            oid = obs if isinstance(key, int) else key
            for cam, kind, units, a in items:
                tok = uuid.uuid4().hex
                self._tokens[tok] = a.copy(order="C")
                rows.append(
                    {
                        "ref": tok,
                        "episode_id": ep,
                        "observation_id": oid,
                        "camera": cam,
                        "kind": kind,
                        "shape": list(a.shape),
                        "dtype": str(a.dtype),
                        "units": units,
                    }
                )
        self.size += needed
        return deepcopy([r for key in groups for r in self._rows[ep, key]])

    def read_wire(self, ref: str | dict[str, Any]) -> dict[str, Any]:
        """Resolve an advertised token to an independent ndarray payload."""
        tok = ref.get("ref") if isinstance(ref, dict) else ref
        if not isinstance(tok, str) or tok not in self._tokens:
            raise ValueError("unknown or expired observation ref")
        return encode_ndarray_wire(self._tokens[tok])


@dataclass(frozen=True)
class CartesianStepFrame:
    """Committed observation and its model-facing resized PNG views + static refs."""

    record: StepRecord
    raw_rgbs: dict[str, np.ndarray]
    model_image_size: int = 512
    observer_camera: str | None = None
    camera_labels: Mapping[str, str] | None = None
    static_frames: tuple[tuple[str, np.ndarray, bytes | None, dict[str, Any]], ...] = ()

    @cached_property
    def resized(self) -> dict[str, np.ndarray]:
        """Lazily resize native camera frames to ``model_image_size`` previews."""
        from PIL import Image

        sz = (self.model_image_size, self.model_image_size)
        return {
            cam: (
                rgb
                if rgb.shape[:2] == sz
                else np.asarray(
                    Image.fromarray(rgb).resize(sz, Image.Resampling.LANCZOS), np.uint8
                )
            )
            for cam, rgb in self.raw_rgbs.items()
        }

    @cached_property
    def _pngs(self) -> tuple[bytes, ...]:
        cam_pngs = tuple(encode_png_bytes(img) for img in self.resized.values())
        st_pngs = tuple(
            cached if cached is not None else encode_png_bytes(arr)
            for _, arr, cached, _ in self.static_frames
        )
        return (*cam_pngs, *st_pngs)

    def images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Return ordered camera metadata dicts (and static refs) paired with PNG bytes."""
        st = self.record.state
        sz = self.model_image_size
        labels = self.camera_labels or {}
        nsizes = st.get("native_sizes") or {}
        metas: list[dict[str, Any]] = []
        for c, raw in self.raw_rgbs.items():
            nw, nh = (
                nsizes[c] if c in nsizes else (int(raw.shape[1]), int(raw.shape[0]))
            )
            meta: dict[str, Any] = {
                "camera": c,
                "observation_id": st["observation_id"],
                "width": sz,
                "height": sz,
                "native_width": int(nw),
                "native_height": int(nh),
                "label": labels.get(c, f"Current camera: {c}"),
            }
            if self.observer_camera and c == self.observer_camera:
                meta["observer_primary"] = True
            metas.append(meta)
        for cam, arr, _, extra_meta in self.static_frames:
            metas.append(
                {
                    "camera": cam,
                    "width": int(arr.shape[1]),
                    "height": int(arr.shape[0]),
                    "static": True,
                    **extra_meta,
                }
            )
        return metas, list(self._pngs)


def ground_on_step(
    rec: StepRecord,
    refs: StepArtifactRefs,
    *,
    camera: str,
    cameras: Sequence[str],
    molmo_client: Any,
    query: str,
    is_still_current: Callable[[], bool],
) -> dict[str, Any]:
    """Localize a visible surface point via Molmo on ``rec``."""
    if camera not in cameras:
        raise ValueError(f"unknown camera {camera!r}; available: {list(cameras)}")
    st, step = rec.state, rec.step_idx
    rgb = refs.get_array(step, camera, "rgb")
    t0 = time.perf_counter()
    from rpent.inference import GrounderClient

    if isinstance(molmo_client, GrounderClient):
        ans = molmo_client.ground(rgb, query, point_mode="surface")
    else:
        ans = molmo_client.ground_surface(rgb, query)
    res: dict[str, Any] = {
        "query": query,
        "camera": camera,
        "observation_id": st["observation_id"],
        "episode_id": st["episode_id"],
        "frame": "world",
        "units": "meter",
        "scope": "visible surface measurement, not a gripper pose",
        "molmo_s": time.perf_counter() - t0,
        "found": bool(ans.found),
    }
    if not is_still_current():
        return {
            **res,
            "found": False,
            "error": "observation changed during localization",
        }
    if not ans.found:
        return res
    pt = np.asarray(ans.point_xy, float)
    h, w = rgb.shape[:2]
    if (
        pt.shape != (2,)
        or not np.isfinite(pt).all()
        or tuple(ans.image_size or ()) != (w, h)
    ):
        return {
            **res,
            "found": False,
            "error": "invalid Molmo pixel or image dimensions",
        }
    col, row = (int(v) for v in np.rint(pt).astype(int))
    xyz, err = backproject_pixel_to_world(
        refs.get_array(step, camera, "depth"),
        refs.get_array(step, camera, "intrinsics"),
        refs.get_array(step, camera, "world_from_camera"),
        col,
        row,
    )
    if err is not None:
        return {**res, "found": False, "error": err}
    return {**res, "found": True, "pixel_xy": [col, row], "world_xyz": xyz}


def build_cartesian_state_dict(
    *,
    task_instruction: str,
    available_primitives: Sequence[str],
    pointing_mode: str,
    obs_id: str | None,
    robot: dict[str, Any] | None,
    measurements: list[dict[str, Any]],
    actions_executed: int,
    refs: list[dict[str, Any]],
    task_success: bool = False,
    env_terminal: bool = False,
    rec: StepRecord | None = None,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the standard ``rpent.cartesian.current_state.v1`` state dictionary."""
    st: dict[str, Any] = {
        "schema": STATE_SCHEMA,
        "task": task_instruction,
        "available_primitives": list(available_primitives),
        "pointing_mode": "molmo" if pointing_mode == "molmo" else "astra",
        "observation_id": obs_id,
        "robot": robot,
        "semantic_map": None,
        "measurements": deepcopy(measurements),
        "actions_executed": actions_executed,
        "task_success": task_success,
        "observation_refs": refs,
        "environment_terminal": env_terminal,
    }
    if rec is not None and robot is not None:
        st["episode_id"] = rec.state["episode_id"]
        if "control_steps" in robot:
            st["control_steps"] = robot["control_steps"]
        st["step_idx"] = rec.step_idx
    if extra_fields:
        st.update(deepcopy(dict(extra_fields)))
    return st


def format_terminal_record(
    *, stop_reason: str, status: str, summary: str
) -> dict[str, Any]:
    """Build the top-level finish fields."""
    return {
        "_finish": True,
        "status": status,
        "summary": summary,
        "stop_reason": stop_reason,
    }


def format_non_motion_receipt(
    status: str,
    error: str,
    obs_id: str | None,
    state: dict[str, Any],
    *,
    started: float | None = None,
    terminal: dict[str, Any] | None = None,
    uncertain: bool = False,
) -> ToolResult:
    """Build a structured non-motion error or terminal-rejection receipt."""
    act = {
        "status": status,
        "error": error,
        "motion_attempted": False,
        "observation_id": obs_id,
        "elapsed_s": 0.0 if started is None else time.perf_counter() - started,
    }
    return ToolResult(
        data={"result": act, "state": state, **(terminal or {})},
        execution_uncertain=uncertain,
    )


def cancelled_result(exc: Exception, *, state_certain: bool = True) -> ToolResult:
    """Build the standard ``tool_cancelled`` receipt without touching ``_scheduler``."""
    return ToolResult(
        data={"error": str(exc), "code": "tool_cancelled", "interrupted": True},
        execution_uncertain=not state_certain,
    )


def build_camera_schemas(
    cameras: tuple[str, ...], default_camera: str
) -> tuple[type[BaseModel], type[BaseModel]]:
    """Build Pydantic argument schemas constraining ``camera`` to ``cameras``."""
    cam_lit = Literal.__getitem__(cameras)
    target_m = create_model(
        "CartesianMolmoTarget",
        __config__=ConfigDict(extra="forbid"),
        query=(
            Annotated[str, Field(min_length=1)],
            Field(description="Visual target point description."),
        ),
        camera=(cam_lit, default_camera),
        offset_xyz=(Vec3, (0.0, 0.0, 0.0)),
    )
    move_m = create_model(
        "MovePoseMolmoArgs",
        __config__=ConfigDict(extra="forbid"),
        target=(target_m | None, None),
        quaternion_xyzw=(Quat4 | None, None),
        max_steps=(MaxSteps, DEFAULT_MAX_STEPS),
        explanation=(ExplanationText | None, None),
    )
    ground_m = create_model(
        "GroundMolmoArgs",
        __config__=ConfigDict(extra="forbid"),
        query=(Annotated[str, Field(min_length=1)], ...),
        camera=(cam_lit, default_camera),
        explanation=(ExplanationText | None, None),
    )
    return move_m, ground_m
