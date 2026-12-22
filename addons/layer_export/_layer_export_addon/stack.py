"""Compact ROI layer stack builder for Photoshop / Krita export."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

_INTERP_CV2 = {
    "lanczos4": cv2.INTER_LANCZOS4,
    "bicubic": cv2.INTER_CUBIC,
    "bilinear": cv2.INTER_LINEAR,
}


@dataclass(frozen=True)
class LayerItem:
    """Single raster layer stored as a tight ROI in canvas coordinates.

    For ``color_mode='rgb'`` data is uint8 ``(H, W, 3)`` BGR or ``(H, W, 4)``
    BGRA (matching OpenCV/chaiNNer-C). For ``color_mode='gray'`` data is uint8
    ``(H, W)`` or ``(H, W, 2)`` (Gray, Alpha).
    """

    name: str
    offset_x: int
    offset_y: int
    data: np.ndarray
    has_alpha: bool

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])


@dataclass(frozen=True)
class LayerStack:
    """Immutable bottom-to-top layer stack ready for PSD / PSB / KRA export."""

    width: int
    height: int
    color_mode: str  # "rgb" or "gray"
    layers: tuple[LayerItem, ...]  # index 0 is bottom (base)
    dpi: float | None = 2400.0
    guides_v: tuple[float, ...] = ()
    guides_h: tuple[float, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)


def _to_u8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    clipped = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
    return (clipped * 255.0 + 0.5).astype(np.uint8)


def _to_base_u8(image: np.ndarray, color_mode: str) -> np.ndarray:
    """Convert chaiNNer-C image (BGR/BGRA/Gray float32 or uint8) to base u8."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = _to_u8(arr)
        if color_mode == "gray":
            return gray
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    c = arr.shape[2]
    if c == 1:
        gray = _to_u8(arr[:, :, 0])
        if color_mode == "gray":
            return gray
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if c not in (3, 4):
        raise ValueError(f"Expected 1, 3 or 4 channels, got {c}")
    bgr = _to_u8(arr[:, :, :3])
    if color_mode == "gray":
        # Symmetric luminance (channel-order safe).
        f = bgr.astype(np.float32)
        g = 0.25 * f[:, :, 0] + 0.50 * f[:, :, 1] + 0.25 * f[:, :, 2]
        return np.clip(g + 0.5, 0.0, 255.0).astype(np.uint8)
    return bgr


def _estimate_paper_p75(base_u8: np.ndarray) -> np.ndarray:
    """Estimate warm paper tone (75th percentile) from a coarse stride sample."""
    step_y = max(1, base_u8.shape[0] // 256)
    step_x = max(1, base_u8.shape[1] // 256)
    sample = base_u8[::step_y, ::step_x]
    if sample.ndim == 2:
        val = float(np.percentile(sample, 75))
        return np.array(round(val), dtype=np.uint8)
    return np.round(np.percentile(sample.reshape(-1, 3), 75, axis=0)).astype(np.uint8)


def _quad_to_arr(raw: object, name: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape == (8,):
        arr = arr.reshape(4, 2)
    if arr.shape != (4, 2) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain 4 finite (x, y) points")
    return arr


def _order_perimeter(quad_tl_tr_bl_br: np.ndarray) -> np.ndarray:
    return quad_tl_tr_bl_br[[0, 1, 3, 2], :]


def _expanded_quad_mask(
    width: int,
    height: int,
    origin_x: int,
    origin_y: int,
    quad_tl_tr_bl_br: np.ndarray,
    pad: float,
) -> np.ndarray:
    """Return uint8 0/255 mask inside quad expanded outward by ``pad`` px."""
    verts = _order_perimeter(quad_tl_tr_bl_br)
    area2 = 0.0
    for i in range(4):
        j = (i + 1) & 3
        area2 += verts[i, 0] * verts[j, 1] - verts[j, 0] * verts[i, 1]
    sign = 1.0 if area2 >= 0.0 else -1.0
    xs = (np.arange(width, dtype=np.float64) + float(origin_x))[None, :]
    ys = (np.arange(height, dtype=np.float64) + float(origin_y))[:, None]
    inside = np.ones((height, width), dtype=bool)
    for i in range(4):
        j = (i + 1) & 3
        ex = verts[j, 0] - verts[i, 0]
        ey = verts[j, 1] - verts[i, 1]
        length = math.hypot(ex, ey)
        if length < 1e-9:
            return np.zeros((height, width), dtype=np.uint8)
        cross = ex * (ys - verts[i, 1]) - ey * (xs - verts[i, 0])
        inward = sign * cross / length
        inside &= inward >= -float(pad)
    return inside.astype(np.uint8) * 255


def _dedup_guides(
    values: Sequence[float], limit: int, tol: float = 1.0
) -> tuple[float, ...]:
    kept: list[float] = []
    for raw in sorted(values):
        v = float(raw)
        if not (0.0 < v < float(limit)):
            continue
        if not kept or abs(v - kept[-1]) > tol:
            kept.append(v)
    return tuple(kept)


def _extract_panel_specs(
    meta: Mapping[str, Any] | None,
    width: int,
    height: int,
    pad_override: float | None,
    erase_default: bool,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], float, bool]:
    """Extract (name, src_quad, dst_quad) entries from Panel Meta JSON v2."""
    if not meta:
        return [], 10.0, erase_default
    panels_section = meta.get("panels")
    if isinstance(panels_section, Mapping) and isinstance(
        panels_section.get("panels"), Sequence
    ):
        pad = (
            float(panels_section.get("pad_px", 10.0))
            if pad_override is None
            else float(pad_override)
        )
        erase = bool(panels_section.get("erase_old_edges", erase_default))
        items: list[tuple[str, np.ndarray, np.ndarray]] = []
        for idx, p in enumerate(panels_section["panels"], start=1):
            if not isinstance(p, Mapping):
                continue
            pid = int(p.get("id", idx))
            src_q = _quad_to_arr(p["src_quad"], f"panel[{pid}].src_quad")
            dst_q = _quad_to_arr(p["dst_quad"], f"panel[{pid}].dst_quad")
            items.append((f"panel_{pid}", src_q, dst_q))
        return items, max(0.0, pad), erase

    decision = meta.get("decision")
    if isinstance(decision, Mapping) and decision.get("mode") == "homography":
        sq = decision.get("src_quad")
        dq = decision.get("dst_quad")
        if sq is not None and dq is not None:
            pad = 10.0 if pad_override is None else float(pad_override)
            src_q = _quad_to_arr(sq, "decision.src_quad")
            dst_q = _quad_to_arr(dq, "decision.dst_quad")
            return [("rectified_page", src_q, dst_q)], max(0.0, pad), erase_default
    _ = width, height
    return (
        [],
        (10.0 if pad_override is None else max(0.0, float(pad_override))),
        erase_default,
    )


def build_panel_layers(
    image: np.ndarray,
    panel_meta: str | Mapping[str, Any] | None = None,
    *,
    color_mode: str = "rgb",
    erase_old_edges: bool = False,
    interpolation: str = "lanczos4",
    pad_px: float | None = None,
    include_guides: bool = True,
    dpi: float | None = 2400.0,
) -> LayerStack:
    """Build an 8-bit base layer plus cropped rectified panel ROI layers."""
    mode = color_mode.lower()
    if mode not in ("rgb", "gray"):
        raise ValueError(f"color_mode must be 'rgb' or 'gray', got {color_mode!r}")
    interp_key = interpolation.lower()
    if interp_key not in _INTERP_CV2:
        raise ValueError(
            f"Unknown interpolation {interpolation!r}; expected {list(_INTERP_CV2)}"
        )
    cv_interp = _INTERP_CV2[interp_key]

    meta_obj: Mapping[str, Any] | None = None
    if isinstance(panel_meta, Mapping):
        meta_obj = panel_meta
    elif isinstance(panel_meta, str) and panel_meta.strip():
        parsed = json.loads(panel_meta.lstrip("\ufeff"))
        if not isinstance(parsed, Mapping):
            raise ValueError("Panel Meta JSON root must be an object")
        meta_obj = parsed

    src_u8 = _to_base_u8(image, mode)
    h, w = src_u8.shape[:2]
    eff_pad_override = None if pad_px is None or float(pad_px) < 0.0 else float(pad_px)
    specs, resolved_pad, meta_erase = _extract_panel_specs(
        meta_obj, w, h, eff_pad_override, erase_old_edges
    )
    do_erase = bool(erase_old_edges) and (meta_erase or True)

    base_layer_data = src_u8.copy() if (specs and do_erase) else src_u8
    paper_tone = _estimate_paper_p75(src_u8) if (specs and do_erase) else None

    if specs and do_erase and paper_tone is not None:
        for _, src_q, _ in specs:
            x0 = max(0, int(math.floor(float(np.min(src_q[:, 0])) - resolved_pad)))
            x1 = min(w, int(math.ceil(float(np.max(src_q[:, 0])) + resolved_pad)) + 1)
            y0 = max(0, int(math.floor(float(np.min(src_q[:, 1])) - resolved_pad)))
            y1 = min(h, int(math.ceil(float(np.max(src_q[:, 1])) + resolved_pad)) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            mask = _expanded_quad_mask(x1 - x0, y1 - y0, x0, y0, src_q, resolved_pad)
            roi = base_layer_data[y0:y1, x0:x1]
            roi[mask > 0] = paper_tone

    layers: list[LayerItem] = [
        LayerItem(
            name="base", offset_x=0, offset_y=0, data=base_layer_data, has_alpha=False
        )
    ]
    raw_gv: list[float] = []
    raw_gh: list[float] = []
    notes: list[str] = []

    for name, src_q, dst_q in specs:
        x0 = max(0, int(math.floor(float(np.min(dst_q[:, 0])) - resolved_pad)))
        x1 = min(w, int(math.ceil(float(np.max(dst_q[:, 0])) + resolved_pad)) + 1)
        y0 = max(0, int(math.floor(float(np.min(dst_q[:, 1])) - resolved_pad)))
        y1 = min(h, int(math.ceil(float(np.max(dst_q[:, 1])) + resolved_pad)) + 1)
        rw, rh = x1 - x0, y1 - y0
        if rw <= 0 or rh <= 0:
            notes.append(f"skipped {name}: empty ROI")
            continue
        # Solve homography in ROI-local coordinates so only the panel region is warped.
        dst_local = (dst_q - np.array([float(x0), float(y0)])).astype(np.float32)
        src_f32 = src_q.astype(np.float32)
        try:
            mat = cv2.getPerspectiveTransform(src_f32, dst_local)
        except cv2.error:
            notes.append(f"skipped {name}: degenerate quad")
            continue
        border_val = (
            (int(paper_tone),)
            if (paper_tone is not None and mode == "gray")
            else (
                tuple(int(v) for v in paper_tone)
                if paper_tone is not None
                else (255, 255, 255)
            )
        )
        if mode == "gray" and not isinstance(border_val, tuple):
            border_val = (int(border_val),)
        elif mode == "gray" and len(border_val) > 1:
            border_val = (int(border_val[0]),)
        warped = cv2.warpPerspective(
            src_u8,
            mat,
            (rw, rh),
            flags=cv_interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )
        alpha = _expanded_quad_mask(rw, rh, x0, y0, dst_q, resolved_pad)
        if mode == "gray":
            packed = np.dstack((warped, alpha))
        else:
            packed = np.dstack((warped, alpha))
        layers.append(
            LayerItem(name=name, offset_x=x0, offset_y=y0, data=packed, has_alpha=True)
        )
        if include_guides:
            raw_gv.extend(
                (
                    float(dst_q[0, 0]),
                    float(dst_q[1, 0]),
                    float(dst_q[2, 0]),
                    float(dst_q[3, 0]),
                )
            )
            raw_gh.extend(
                (
                    float(dst_q[0, 1]),
                    float(dst_q[1, 1]),
                    float(dst_q[2, 1]),
                    float(dst_q[3, 1]),
                )
            )

    eff_dpi = float(dpi) if dpi is not None and float(dpi) > 0.0 else None
    guides_v = _dedup_guides(raw_gv, w) if include_guides else ()
    guides_h = _dedup_guides(raw_gh, h) if include_guides else ()
    return LayerStack(
        width=w,
        height=h,
        color_mode=mode,
        layers=tuple(layers),
        dpi=eff_dpi,
        guides_v=guides_v,
        guides_h=guides_h,
        notes=tuple(notes),
    )


def summarize_stack(stack: LayerStack) -> str:
    """Short human-readable summary of a LayerStack."""
    total_px = sum(layer.width * layer.height for layer in stack.layers)
    base_px = max(1, stack.width * stack.height)
    ratio = float(total_px) / float(base_px)
    parts = [
        f"{stack.width}x{stack.height} {stack.color_mode.upper()} 8-bit",
        f"layers={len(stack.layers)}",
        f"roi_ratio={ratio:.2f}x",
        f"guides={len(stack.guides_v)}V/{len(stack.guides_h)}H",
    ]
    if stack.dpi is not None:
        parts.append(f"dpi={stack.dpi:g}")
    if stack.notes:
        parts.append(f"notes={'; '.join(stack.notes)}")
    return " | ".join(parts)
