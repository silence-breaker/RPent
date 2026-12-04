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

"""RGB-D tabletop foreground Set-of-Mark (SoM) segmentation and grid overlay."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, label

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 89, 94),
    (25, 130, 196),
    (138, 201, 38),
    (255, 202, 58),
    (106, 76, 147),
    (0, 187, 249),
    (241, 91, 181),
    (0, 245, 212),
    (255, 146, 76),
    (82, 183, 136),
)


def hovering_arm_mask(
    world: np.ndarray, eef_pos: Any, *, radius_m: float = 0.20
) -> np.ndarray | None:
    """Return boolean mask of the hovering wrist/forearm column above ``eef_pos``."""
    if eef_pos is None:
        return None
    init_eef = np.asarray(eef_pos, dtype=float)
    if init_eef.shape[0] < 3 or not np.isfinite(init_eef[:3]).all():
        return None
    return (
        np.isfinite(world).all(axis=2)
        & (world[..., 2] >= float(init_eef[2]) - 0.07)
        & (
            np.hypot(
                world[..., 0] - float(init_eef[0]),
                world[..., 1] - float(init_eef[1]),
            )
            <= float(radius_m)
        )
    )


def _estimate_table_z(
    world: np.ndarray, finite: np.ndarray, eef_pos: Sequence[float] | None
) -> float | None:
    """Estimate dominant horizontal tabletop Z from central calibrated world points."""
    table_region = (
        finite & (np.abs(world[..., 0]) <= 0.55) & (np.abs(world[..., 1]) <= 0.65)
    )
    z_cand = np.empty(0, dtype=np.float32)
    if eef_pos is not None and len(eef_pos) >= 3 and np.isfinite(eef_pos[:3]).all():
        below_eef = table_region & (world[..., 2] < float(eef_pos[2]) - 0.08)
        z_cand = world[below_eef, 2]
    if z_cand.size < 200:
        z_cand = world[table_region, 2]
    if z_cand.size < 32:
        z_cand = world[finite, 2]
    if z_cand.size == 0:
        return None
    z_min = float(np.percentile(z_cand, 2))
    z_max = float(np.percentile(z_cand, 98))
    if z_max - z_min < 0.01:
        return float(np.median(z_cand))
    bins = np.arange(z_min - 0.005, z_max + 0.015, 0.01)
    if bins.size < 2:
        return float(np.median(z_cand))
    hist, edges = np.histogram(z_cand, bins=bins)
    mode_idx = int(np.argmax(hist))
    mode_center = 0.5 * float(edges[mode_idx] + edges[mode_idx + 1])
    band = z_cand[np.abs(z_cand - mode_center) <= 0.008]
    if band.size >= max(16, int(0.05 * z_cand.size)):
        return float(np.median(band))
    return float(np.percentile(z_cand, 20))


def _break_depth_edges(fg: np.ndarray, world: np.ndarray) -> np.ndarray:
    """Clear foreground mask pixels along sharp depth jumps so touching objects split."""
    out = fg.copy()
    if fg.shape[0] > 1:
        valid_v = fg[1:] & fg[:-1]
        dz_v = np.abs(world[1:, :, 2] - world[:-1, :, 2]) > 0.015
        d3_v = np.linalg.norm(world[1:] - world[:-1], axis=2) > 0.025
        bv = valid_v & (dz_v | d3_v)
        out[1:][bv] = False
        out[:-1][bv] = False
    if fg.shape[1] > 1:
        valid_h = fg[:, 1:] & fg[:, :-1]
        dz_h = np.abs(world[:, 1:, 2] - world[:, :-1, 2]) > 0.015
        d3_h = np.linalg.norm(world[:, 1:] - world[:, :-1], axis=2) > 0.025
        bh = valid_h & (dz_h | d3_h)
        out[:, 1:][bh] = False
        out[:, :-1][bh] = False
    return out


def _draw_grid(draw: ImageDraw.ImageDraw, width: int, height: int, font: Any) -> None:
    """Draw semi-transparent 100px coordinate grid and axis ticks onto an RGBA canvas."""
    step = 100 if min(width, height) >= 400 else max(32, min(width, height) // 4)
    line_rgba = (255, 255, 255, 105)
    bg_rgba = (15, 15, 15, 185)
    txt_rgba = (255, 255, 255, 235)
    for col in range(step, width, step):
        draw.line([(col, 0), (col, height)], fill=line_rgba, width=1)
        label_txt = str(col)
        draw.rectangle([col + 2, 2, col + 32, 16], fill=bg_rgba)
        draw.text((col + 4, 3), label_txt, fill=txt_rgba, font=font)
    for row in range(step, height, step):
        draw.line([(0, row), (width, row)], fill=line_rgba, width=1)
        label_txt = str(row)
        draw.rectangle([2, row + 2, 32, row + 16], fill=bg_rgba)
        draw.text((4, row + 3), label_txt, fill=txt_rgba, font=font)


def build_tabletop_som(
    rgb_hi: np.ndarray,
    world_hi: np.ndarray,
    eef_pos: Sequence[float] | None = None,
    *,
    max_regions: int = 20,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a tabletop foreground Set-of-Mark + coordinate grid overlay from RGB-D.

    Returns ``(annotated_rgb, som_metadata)`` without mutating ``rgb_hi``.
    """
    rgb = np.asarray(rgb_hi, dtype=np.uint8).copy()
    height, width = rgb.shape[:2]
    world = np.asarray(world_hi, dtype=np.float32)
    if world.shape[:2] != (height, width) or world.shape[2] < 3:
        return rgb, {"table_z": None, "image_size": [height, width], "regions": []}

    finite = np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
    table_z = _estimate_table_z(world, finite, eef_pos)
    if table_z is None:
        return rgb, {"table_z": None, "image_size": [height, width], "regions": []}

    fg = (
        finite
        & (np.abs(world[..., 0]) <= 0.55)
        & (np.abs(world[..., 1]) <= 0.65)
        & (world[..., 2] >= table_z + 0.006)
        & (world[..., 2] <= table_z + 0.45)
    )
    arm_mask = hovering_arm_mask(world, eef_pos)
    if arm_mask is not None:
        fg = fg & ~arm_mask

    fg_split = _break_depth_edges(fg, world)
    labeled, n_comp = label(fg_split)

    scale = (height * width) / float(1024 * 1024)
    min_area = max(12, int(round(250 * scale)))
    max_area = max(min_area + 1, int(round(180_000 * scale)))

    raw_regions: list[dict[str, Any]] = []
    for cid in range(1, n_comp + 1):
        comp_mask = labeled == cid
        area = int(comp_mask.sum())
        if not (min_area <= area <= max_area):
            continue
        pixels = np.argwhere(comp_mask)
        pts = world[comp_mask].astype(np.float64)
        med_rc = np.median(pixels, axis=0)
        nearest_idx = int(np.argmin(np.square(pixels - med_rc).sum(axis=1)))
        pt_rc = [int(pixels[nearest_idx, 0]), int(pixels[nearest_idx, 1])]
        r0, c0 = pixels.min(axis=0)
        r1, c1 = pixels.max(axis=0)
        w_med = np.median(pts, axis=0)
        xy_lo, xy_hi = np.percentile(pts[:, :2], [5, 95], axis=0)
        raw_regions.append(
            {
                "point": pt_rc,
                "bbox": [int(r0), int(c0), int(r1), int(c1)],
                "world_xyz": [round(float(v), 4) for v in w_med],
                "span_xy_m": [round(float(v), 4) for v in (xy_hi - xy_lo)],
                "height_m": round(float(np.percentile(pts[:, 2], 95) - table_z), 4),
                "area_px": area,
                "_mask": comp_mask,
            }
        )

    raw_regions.sort(key=lambda r: r["area_px"], reverse=True)
    kept = raw_regions[:max_regions]
    kept.sort(key=lambda r: (r["point"][0], r["point"][1]))

    canvas = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()
    _draw_grid(draw, width, height, font)

    regions_out: list[dict[str, Any]] = []
    out_arr = np.array(canvas)
    for idx, region in enumerate(kept, start=1):
        color = _PALETTE[(idx - 1) % len(_PALETTE)]
        comp_mask = region.pop("_mask")
        contour = binary_dilation(comp_mask, iterations=2) & ~comp_mask
        if contour.any():
            out_arr[contour, :3] = color
            out_arr[contour, 3] = 255
        region["id"] = idx
        regions_out.append(region)

    canvas = Image.fromarray(out_arr, mode="RGBA")
    canvas = Image.alpha_composite(canvas, overlay)
    draw_top = ImageDraw.Draw(canvas)
    for region in regions_out:
        idx = region["id"]
        row, col = region["point"]
        color = _PALETTE[(idx - 1) % len(_PALETTE)]
        draw_top.line([(col - 5, row), (col + 5, row)], fill=(255, 255, 255, 255), width=2)
        draw_top.line([(col, row - 5), (col, row + 5)], fill=(255, 255, 255, 255), width=2)
        r0, c0, _, _ = region["bbox"]
        badge = f"[{idx}]"
        bx = max(2, min(width - 28, c0 if col - c0 > 14 else col + 4))
        by = max(2, min(height - 18, r0 if row - r0 > 14 else row - 16))
        draw_top.rectangle([bx, by, bx + 26, by + 15], fill=(15, 15, 15, 210), outline=(*color, 255), width=1)
        draw_top.text((bx + 3, by + 2), badge, fill=(255, 255, 255, 255), font=font)

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8), {
        "table_z": round(float(table_z), 4),
        "image_size": [height, width],
        "regions": regions_out,
    }
