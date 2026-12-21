"""Pure C++20 Smart Spritesheet addon for chaiNNer-C."""

from __future__ import annotations

from .abi import (
    FIT_CROP,
    FIT_PAD,
    FIT_RESIZE_DOWN,
    FIT_RESIZE_UP,
    ORDER_COL_MAJOR,
    ORDER_ROW_MAJOR,
    SmartPlan,
    StreamingTileMerger,
    compute_merge_size,
    compute_plan,
    extract_tile,
    has_native,
    merge_tiles,
    prepare_canvas,
)

__all__ = [
    "FIT_CROP",
    "FIT_PAD",
    "FIT_RESIZE_DOWN",
    "FIT_RESIZE_UP",
    "ORDER_COL_MAJOR",
    "ORDER_ROW_MAJOR",
    "SmartPlan",
    "StreamingTileMerger",
    "compute_merge_size",
    "compute_plan",
    "extract_tile",
    "has_native",
    "merge_tiles",
    "prepare_canvas",
]
