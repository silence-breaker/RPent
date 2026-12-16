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

"""Helpers for converting values into pickle- and JSON-safe wire formats."""

from __future__ import annotations

import base64
import binascii
import dataclasses
import math
from collections.abc import Mapping
from typing import Any

NDARRAY_WIRE_KEY = "__ndarray__"
_ALLOWED_NDARRAY_KINDS = frozenset({"b", "i", "u", "f"})


def to_numpy_tree(value: Any) -> Any:
    """Recursively convert tensors and nested values into pickle-safe data."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    if dataclasses.is_dataclass(value):
        return to_numpy_tree(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {key: to_numpy_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_numpy_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_numpy_tree(item) for item in value)
    return value


def encode_ndarray_wire(array: Any) -> dict[str, Any]:
    """Encode a NumPy array into the ``{"__ndarray__": ...}`` wire envelope."""
    import numpy as np

    arr = np.ascontiguousarray(array)
    b64 = base64.b64encode(arr.tobytes(order="C")).decode("ascii")
    spec = {"dtype": str(arr.dtype), "shape": list(arr.shape), "b64": b64}
    return {NDARRAY_WIRE_KEY: spec}


def decode_ndarray_wire(
    payload: Mapping[str, Any], *, max_bytes: int | None = None
) -> Any:
    """Decode an ndarray wire envelope back to an independent NumPy array."""
    spec = payload.get(NDARRAY_WIRE_KEY) if isinstance(payload, Mapping) else None
    ok = (
        isinstance(spec, Mapping)
        and isinstance(spec.get("dtype"), str)
        and isinstance(spec.get("shape"), list)
        and isinstance(spec.get("b64"), str)
    )
    if not ok:
        raise ValueError("Invalid __ndarray__ wire marker")
    assert isinstance(spec, Mapping)
    import numpy as np

    try:
        dt = np.dtype(spec["dtype"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported ndarray dtype: {spec['dtype']!r}") from exc
    bad_dt = (
        dt.kind not in _ALLOWED_NDARRAY_KINDS
        or dt.hasobject
        or dt.fields
        or dt.itemsize <= 0
    )
    if bad_dt:
        raise ValueError(f"Disallowed ndarray dtype: {spec['dtype']!r}")
    shp_raw = spec["shape"]
    if not all(type(d) is int and d >= 0 for d in shp_raw):
        raise ValueError(f"Invalid ndarray shape: {shp_raw!r}")
    shp = tuple(shp_raw)
    exp = math.prod(shp) * dt.itemsize
    if max_bytes is not None and exp > max_bytes:
        raise ValueError(f"ndarray byte size {exp} exceeds limit {max_bytes}")
    try:
        raw = base64.b64decode(spec["b64"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 payload in __ndarray__ marker") from exc
    if len(raw) != exp:
        raise ValueError(
            f"ndarray byte length mismatch: expected {exp}, got {len(raw)}"
        )
    return np.frombuffer(raw, dtype=dt).reshape(shp).copy()


def summarize_wire_for_log(value: Any) -> Any:
    """Replace bulky inline ndarray base64 blobs with metadata before logging."""
    if isinstance(value, dict):
        if len(value) == 1 and NDARRAY_WIRE_KEY in value:
            sp = value[NDARRAY_WIRE_KEY]
            if isinstance(sp, dict) and isinstance(sp.get("b64"), str):
                info = {
                    "dtype": sp.get("dtype"),
                    "shape": sp.get("shape"),
                    "b64_len": len(sp["b64"]),
                }
                return {NDARRAY_WIRE_KEY: info}
        return {k: summarize_wire_for_log(v) for k, v in value.items()}
    if isinstance(value, list):
        return [summarize_wire_for_log(v) for v in value]
    if isinstance(value, tuple):
        return tuple(summarize_wire_for_log(v) for v in value)
    return value
