from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_PARENT = REPO_ROOT / "addons" / "smart_spritesheet"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

from _smart_spritesheet_addon import (  # noqa: E402
    FIT_CROP,
    FIT_PAD,
    FIT_RESIZE_DOWN,
    FIT_RESIZE_UP,
    ORDER_COL_MAJOR,
    ORDER_ROW_MAJOR,
    SmartPlan,
    compute_merge_size,
    compute_plan,
    extract_tile,
    has_native,
    merge_tiles,
    prepare_canvas,
)


def test_native_dll_loaded() -> None:
    assert has_native() is True


@pytest.mark.parametrize(
    ("w", "h", "rows", "cols", "mode", "overlap"),
    [
        (1001, 777, 2, 2, FIT_PAD, 0),
        (1001, 777, 3, 3, FIT_PAD, 16),
        (1200, 1824, 3, 3, FIT_PAD, 24),
        (1217, 1729, 3, 3, FIT_PAD, 32),
        (1001, 777, 2, 2, FIT_RESIZE_UP, 0),
        (1001, 777, 3, 3, FIT_RESIZE_DOWN, 12),
        (1001, 777, 3, 3, FIT_CROP, 8),
    ],
)
def test_plan_dimensions_are_exact_multiples(
    w: int, h: int, rows: int, cols: int, mode: int, overlap: int
) -> None:
    plan = compute_plan(w, h, rows, cols, fit_mode=mode, overlap=overlap)
    assert plan.fit_w % cols == 0
    assert plan.fit_h % rows == 0
    assert plan.tile_w == plan.core_w + 2 * overlap
    assert plan.tile_h == plan.core_h + 2 * overlap
    assert plan.tile_count == rows * cols
    # JSON round-trip preserves exact plan metadata.
    assert SmartPlan.from_json(plan.to_json()) == plan


@pytest.mark.parametrize("order", [ORDER_ROW_MAJOR, ORDER_COL_MAJOR])
@pytest.mark.parametrize("overlap", [0, 16])
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_pad_roundtrip_is_bit_exact(order: int, overlap: int, channels: int) -> None:
    rng = np.random.default_rng(42)
    h, w = 137, 193
    img = (
        rng.random((h, w), dtype=np.float32)
        if channels == 1
        else rng.random((h, w, channels), dtype=np.float32)
    )
    plan = compute_plan(w, h, 3, 3, fit_mode=FIT_PAD, overlap=overlap, order=order)
    canvas, was_2d = prepare_canvas(img, plan)
    tiles = [
        extract_tile(canvas, plan, i, was_2d=was_2d) for i in range(plan.tile_count)
    ]
    for t in tiles:
        expected = (
            (plan.tile_h, plan.tile_w)
            if channels == 1
            else (plan.tile_h, plan.tile_w, channels)
        )
        assert t.shape == expected
    merged = merge_tiles(
        tiles, plan, feather_blend=(overlap > 0), restore_original=True
    )
    assert merged.shape == img.shape
    np.testing.assert_allclose(merged, img, rtol=0, atol=1e-5)


@pytest.mark.parametrize("fit_mode", [FIT_RESIZE_UP, FIT_RESIZE_DOWN])
def test_resize_modes_restore_original_size_after_2x_upscale(fit_mode: int) -> None:
    rng = np.random.default_rng(7)
    h, w = 191, 253
    img = rng.random((h, w, 3), dtype=np.float32)
    plan = compute_plan(w, h, 3, 3, fit_mode=fit_mode, overlap=8, order=ORDER_ROW_MAJOR)
    canvas, was_2d = prepare_canvas(img, plan)
    tiles = [
        extract_tile(canvas, plan, i, was_2d=was_2d) for i in range(plan.tile_count)
    ]
    # Simulate a 2x SR model output on every tile.
    up_tiles = [np.repeat(np.repeat(t, 2, axis=0), 2, axis=1) for t in tiles]
    exp_w, exp_h = compute_merge_size(
        plan, up_tiles[0].shape[1], up_tiles[0].shape[0], True
    )
    assert (exp_w, exp_h) == (w * 2, h * 2)
    merged = merge_tiles(up_tiles, plan, feather_blend=True, restore_original=True)
    assert merged.shape == (h * 2, w * 2, 3)


def test_crop_mode_trims_remainder() -> None:
    h, w = 100, 101
    img = np.ones((h, w, 3), dtype=np.float32)
    plan = compute_plan(w, h, 3, 3, fit_mode=FIT_CROP, overlap=0)
    assert (plan.fit_w, plan.fit_h) == (99, 99)
    canvas, was_2d = prepare_canvas(img, plan)
    tiles = [
        extract_tile(canvas, plan, i, was_2d=was_2d) for i in range(plan.tile_count)
    ]
    merged = merge_tiles(tiles, plan, feather_blend=False, restore_original=True)
    assert merged.shape == (99, 99, 3)


@pytest.mark.parametrize("fit_mode", [FIT_PAD, FIT_RESIZE_UP, FIT_RESIZE_DOWN])
@pytest.mark.parametrize("overlap", [0, 16])
@pytest.mark.parametrize("order", [ORDER_ROW_MAJOR, ORDER_COL_MAJOR])
def test_streaming_merger_matches_batch_merge(
    fit_mode: int, overlap: int, order: int
) -> None:
    from _smart_spritesheet_addon import StreamingTileMerger

    rng = np.random.default_rng(123)
    h, w = 191, 253
    img = rng.random((h, w, 3), dtype=np.float32)
    plan = compute_plan(w, h, 3, 3, fit_mode=fit_mode, overlap=overlap, order=order)
    canvas, was_2d = prepare_canvas(img, plan)
    tiles = [
        extract_tile(canvas, plan, i, was_2d=was_2d) for i in range(plan.tile_count)
    ]

    batch = merge_tiles(tiles, plan, feather_blend=(overlap > 0), restore_original=True)
    merger = StreamingTileMerger(
        plan, feather_blend=(overlap > 0), restore_original=True
    )
    for t in tiles:
        merger.push(t)
    streamed = merger.finalize()

    assert streamed.shape == batch.shape
    np.testing.assert_allclose(streamed, batch, rtol=0, atol=1e-5)
    if fit_mode == FIT_PAD:
        np.testing.assert_allclose(streamed, img, rtol=0, atol=1e-5)


def test_scratch_cache_save_recover_and_cleanup(tmp_path: Path) -> None:
    from _smart_spritesheet_addon.abi import (
        cleanup_job_cache_dir,
        create_job_cache_dir,
        save_cached_tile,
    )
    from _smart_spritesheet_addon.recover_merge import recover_job

    rng = np.random.default_rng(99)
    h, w = 137, 193
    img = rng.random((h, w, 3), dtype=np.float32)
    plan = compute_plan(w, h, 3, 3, fit_mode=FIT_PAD, overlap=16, order=ORDER_ROW_MAJOR)
    canvas, was_2d = prepare_canvas(img, plan)
    tiles = [
        extract_tile(canvas, plan, i, was_2d=was_2d) for i in range(plan.tile_count)
    ]

    job_dir = create_job_cache_dir(str(tmp_path))
    for i, t in enumerate(tiles):
        save_cached_tile(job_dir, plan, i, t)

    assert (job_dir / "plan.json").is_file()
    assert (job_dir / "recover.bat").is_file()
    assert (tmp_path / "recover_latest.bat").is_file()
    assert len(list(job_dir.glob("tile_*.npy"))) == 9

    recovered = recover_job(job_dir, feather_blend=True, restore_original=True)
    assert recovered.shape == img.shape
    np.testing.assert_allclose(recovered, img, rtol=0, atol=1e-5)

    cleanup_job_cache_dir(job_dir)
    assert not job_dir.exists()


def test_cyrillic_temp_folder_and_empty_optional_default(tmp_path: Path) -> None:
    from _smart_spritesheet_addon.abi import (
        cleanup_job_cache_dir,
        create_job_cache_dir,
        save_cached_tile,
    )
    from _smart_spritesheet_addon.recover_merge import main as recover_main

    cyr_dir = tmp_path / "Перевод манги" / "Неразобранное" / "167" / "TEMP"
    job_dir = create_job_cache_dir(str(cyr_dir))
    assert (job_dir / "recover.bat").is_file()
    bat_text = (job_dir / "recover.bat").read_text(encoding="utf-8")
    assert "chcp 65001" in bat_text
    assert "%~dp0." in bat_text

    # Empty / None must also succeed without raising.
    # Pure red in chaiNNer-C's OpenCV BGR order: (B=0, G=0, R=1).
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[:, :, 2] = 1.0
    plan = compute_plan(64, 64, 2, 2, fit_mode=FIT_PAD, overlap=0)
    canvas, was_2d = prepare_canvas(img, plan)
    for i in range(plan.tile_count):
        save_cached_tile(job_dir, plan, i, extract_tile(canvas, plan, i, was_2d=was_2d))

    # Test CLI recovery with --root pointing to a Cyrillic path.
    rc = recover_main(["--root", str(cyr_dir)])
    assert rc == 0
    out_png = job_dir / "recovered.png"
    assert out_png.is_file()
    # Verify BGR order was preserved (red stays red, not swapped to blue).
    import cv2

    buf = np.frombuffer(out_png.read_bytes(), dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert decoded is not None
    assert tuple(int(v) for v in decoded[0, 0]) == (0, 0, 255)
    cleanup_job_cache_dir(job_dir)
