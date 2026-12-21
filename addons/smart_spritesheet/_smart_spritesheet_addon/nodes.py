"""Smart Spritesheet Split / Merge nodes backed by pure C++20 smart_spritesheet.dll."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
from api import Collector, Generator, IteratorInputInfo, IteratorOutputInfo
from nodes.groups import if_enum_group
from nodes.properties.inputs import (
    BoolInput,
    EnumInput,
    ImageInput,
    NumberInput,
    OrderEnum,
    RowOrderDropdown,
    TextInput,
)
from nodes.properties.outputs import ImageOutput, NumberOutput, TextOutput
from nodes.utils.utils import get_h_w_c
from packages.chaiNNer_standard.image import batch_processing_group

from .abi import (
    FIT_CROP,
    FIT_PAD,
    FIT_RESIZE_DOWN,
    FIT_RESIZE_UP,
    ORDER_COL_MAJOR,
    ORDER_ROW_MAJOR,
    SmartPlan,
    StreamingTileMerger,
    cleanup_job_cache_dir,
    compute_plan,
    create_job_cache_dir,
    extract_tile,
    prepare_canvas,
    save_cached_tile,
)


class GridPreset(Enum):
    GRID_2X2 = "2x2"
    GRID_3X3 = "3x3"
    CUSTOM = "custom"


class FitModeEnum(Enum):
    PAD = FIT_PAD
    RESIZE_UP = FIT_RESIZE_UP
    RESIZE_DOWN = FIT_RESIZE_DOWN
    CROP = FIT_CROP


def _resolve_grid(preset: GridPreset, rows: int, columns: int) -> tuple[int, int]:
    if preset == GridPreset.GRID_2X2:
        return 2, 2
    if preset == GridPreset.GRID_3X3:
        return 3, 3
    return int(rows), int(columns)


@batch_processing_group.register(
    schema_id="chainner:addons:smart_spritesheet_split",
    name="Smart Spritesheet Split",
    description=[
        (
            "Automatically pads, resizes, or crops any image so it splits evenly "
            "into 2×2 (4), 3×3 (9), or custom tiles — no manual size math needed."
        ),
        (
            "Powered by a pure C++20 library (smart_spritesheet.dll). Connect Grid "
            "Meta to Smart Spritesheet Merge to blend overlap seams and restore exact "
            "original dimensions after upscaling."
        ),
    ],
    icon="BsFillGrid3X3GapFill",
    inputs=[
        ImageInput("Image"),
        EnumInput(
            GridPreset,
            label="Grid",
            default=GridPreset.GRID_3X3,
            option_labels={
                GridPreset.GRID_2X2: "2×2 (4 tiles)",
                GridPreset.GRID_3X3: "3×3 (9 tiles)",
                GridPreset.CUSTOM: "Custom (Rows × Cols)",
            },
        ),
        if_enum_group(1, GridPreset.CUSTOM)(
            NumberInput("Rows", min=1, default=2),
            NumberInput("Columns", min=1, default=2),
        ),
        EnumInput(
            FitModeEnum,
            label="Fit Mode",
            default=FitModeEnum.PAD,
            option_labels={
                FitModeEnum.PAD: "Pad / Extend (no distortion)",
                FitModeEnum.RESIZE_UP: "Resize Up (ceil)",
                FitModeEnum.RESIZE_DOWN: "Resize Down (floor)",
                FitModeEnum.CROP: "Crop (trim remainder)",
            },
        ).with_docs(
            "How to make the image divisible by the grid dimensions automatically. "
            "'Pad / Extend' uses edge replication so there is zero distortion "
            "and no black borders."
        ),
        NumberInput("Overlap (px)", min=0, max=512, default=0).with_docs(
            "Optional overlap border added on each side of every tile so diffusion "
            "/ SR models produce seamless edges. Every output tile keeps identical "
            "dimensions (core + 2×overlap) for batch nodes."
        ),
        RowOrderDropdown().with_docs(
            "Order in which tiles are yielded (Row Major or Column Major).",
            hint=True,
        ),
    ],
    outputs=[
        ImageOutput(
            image_type="""
            let rows = match Input1 {
                GridPreset::Grid2X2 => 2,
                GridPreset::Grid3X3 => 3,
                _ => Input2,
            };
            let cols = match Input1 {
                GridPreset::Grid2X2 => 2,
                GridPreset::Grid3X3 => 3,
                _ => Input3,
            };
            let fit_w = match Input4 {
                FitModeEnum::Pad | FitModeEnum::ResizeUp =>
                    ceil(Input0.width / cols) * cols,
                _ =>
                    max(floor(Input0.width / cols), 1) * cols,
            };
            let fit_h = match Input4 {
                FitModeEnum::Pad | FitModeEnum::ResizeUp =>
                    ceil(Input0.height / rows) * rows,
                _ =>
                    max(floor(Input0.height / rows), 1) * rows,
            };
            Image {
                width: max(floor(fit_w / cols) + Input5 * 2, 1),
                height: max(floor(fit_h / rows) + Input5 * 2, 1),
                channels: Input0.channels,
            }"""
        ),
        NumberOutput(
            "Index",
            output_type="""
            let rows = match Input1 {
                GridPreset::Grid2X2 => 2,
                GridPreset::Grid3X3 => 3,
                _ => Input2,
            };
            let cols = match Input1 {
                GridPreset::Grid2X2 => 2,
                GridPreset::Grid3X3 => 3,
                _ => Input3,
            };
            min(uint, rows * cols - 1)""",
        ),
        TextOutput("Grid Meta").with_docs(
            "Connect to Smart Spritesheet Merge to auto-detect scale, blend "
            "overlap seams, and restore original size."
        ),
    ],
    iterator_outputs=IteratorOutputInfo(
        outputs=[0, 1],
        length_type="""
        let rows = match Input1 {
            GridPreset::Grid2X2 => 2,
            GridPreset::Grid3X3 => 3,
            _ => Input2,
        };
        let cols = match Input1 {
            GridPreset::Grid2X2 => 2,
            GridPreset::Grid3X3 => 3,
            _ => Input3,
        };
        rows * cols""",
    ),
    kind="generator",
)
def smart_spritesheet_split_node(
    image: np.ndarray,
    grid: GridPreset,
    rows: int,
    columns: int,
    fit_mode: FitModeEnum,
    overlap: int,
    order: OrderEnum,
) -> tuple[Generator[tuple[np.ndarray, int]], str]:
    h, w, _ = get_h_w_c(image)
    r, c = _resolve_grid(grid, rows, columns)
    ord_code = ORDER_ROW_MAJOR if order == OrderEnum.ROW_MAJOR else ORDER_COL_MAJOR
    plan = compute_plan(w, h, r, c, int(fit_mode.value), int(overlap), ord_code)
    canvas, was_2d = prepare_canvas(image, plan)
    meta = plan.to_json()

    def get_tile(index: int) -> tuple[np.ndarray, int]:
        return extract_tile(canvas, plan, index, was_2d=was_2d), index

    generator = Generator.from_range(plan.tile_count, get_tile)
    generator.source_paths = ()
    return generator, meta


@batch_processing_group.register(
    schema_id="chainner:addons:smart_spritesheet_merge",
    name="Smart Spritesheet Merge",
    description=[
        (
            "Stitches tiles produced by Smart Spritesheet Split back into a single "
            "image using pure C++20 (smart_spritesheet.dll)."
        ),
        (
            "Auto-detects any upscale factor (1×/2×/4×), smoothly cosine-feathers "
            "overlap seams, and restores exact original dimensions."
        ),
    ],
    icon="BsGrid3X3",
    inputs=[
        ImageInput("Image Sequence"),
        TextInput("Grid Meta", multiline=False).with_docs(
            "Metadata string output from Smart Spritesheet Split."
        ),
        BoolInput("Feather Blend Overlap", default=True).with_docs(
            "Smoothly blends overlapping borders with a raised-cosine feather "
            "window to hide tile seams."
        ),
        BoolInput("Restore Original Size", default=True).with_docs(
            "Unpads or resizes the stitched output back to exact "
            "(orig_w × scale, orig_h × scale)."
        ),
        BoolInput("Save Temp Tiles (Crash Safety)", default=True).with_docs(
            "Saves every finished tile (.npy + plan.json) to a scratch folder "
            "before merging so long GPU runs are never lost if Merge fails or "
            "runs out of RAM. Deleted automatically on success unless "
            "'Keep Temp Tiles' is enabled."
        ),
        BoolInput("Keep Temp Tiles", default=False).with_docs(
            "Keep the saved tile folder even after a successful merge."
        ),
        TextInput(
            "Temp Folder (optional)",
            multiline=False,
            placeholder="Auto (backend-storage/temp/smart_spritesheet)",
            default="",
            allow_empty_string=True,
        )
        .make_optional()
        .with_docs(
            "Leave empty to store temporary tiles inside chaiNNer-C's "
            "backend-storage/temp/smart_spritesheet."
        ),
    ],
    iterator_inputs=IteratorInputInfo(inputs=0),
    outputs=[ImageOutput("Image")],
    kind="collector",
)
def smart_spritesheet_merge_node(
    _: None,
    grid_meta: str,
    feather_blend: bool,
    restore_original: bool,
    save_temp_tiles: bool,
    keep_temp_tiles: bool,
    temp_folder: str | None = "",
) -> Collector[np.ndarray, np.ndarray]:
    plan = SmartPlan.from_json(grid_meta)
    merger = StreamingTileMerger(
        plan,
        feather_blend=bool(feather_blend),
        restore_original=bool(restore_original),
    )
    job_dir: Path | None = (
        create_job_cache_dir(temp_folder) if save_temp_tiles else None
    )
    idx = 0
    merge_error: Exception | None = None
    recover_script = Path(__file__).resolve().with_name("recover_merge.py")

    def on_iterate(tile: np.ndarray) -> None:
        nonlocal idx, merge_error
        if job_dir is not None:
            save_cached_tile(job_dir, plan, idx, tile)
        if merge_error is None:
            try:
                merger.push(tile)
            except Exception as exc:
                if job_dir is None:
                    raise
                # Keep accepting and saving remaining tiles so zero GPU work is lost.
                merge_error = exc
        idx += 1

    def on_complete() -> np.ndarray:
        if merge_error is not None:
            raise RuntimeError(
                f"Smart Spritesheet Merge failed ({merge_error}), "
                f"but all {idx} tile(s) were safely saved to: {job_dir}\n"
                f'Double-click "{job_dir / "recover.bat"}" or run:\n'
                f'python "{recover_script}" "{job_dir}"'
            ) from merge_error
        try:
            result = merger.finalize()
        except Exception as exc:
            if job_dir is not None:
                raise RuntimeError(
                    f"Smart Spritesheet Merge failed ({exc}), "
                    f"tiles preserved at: {job_dir}\n"
                    f'Double-click "{job_dir / "recover.bat"}" or run:\n'
                    f'python "{recover_script}" "{job_dir}"'
                ) from exc
            raise
        if job_dir is not None and not keep_temp_tiles:
            cleanup_job_cache_dir(job_dir)
        return result

    return Collector(on_iterate=on_iterate, on_complete=on_complete)
