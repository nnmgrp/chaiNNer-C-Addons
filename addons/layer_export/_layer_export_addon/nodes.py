"""Build Panel Layers and Save PSD / PSB / KRA nodes for chaiNNer-C."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
from api import BaseInput, BaseOutput
from nodes.properties.inputs import (
    BoolInput,
    DirectoryInput,
    EnumInput,
    ImageInput,
    NumberInput,
    TextInput,
)
from nodes.properties.outputs import NumberOutput, TextOutput
from packages.chaiNNer_standard.image import batch_processing_group

from .stack import LayerStack, build_panel_layers, summarize_stack
from .writers import write_kra, write_psd_or_psb


class LayerStackInput(BaseInput[LayerStack]):
    """Wire input carrying a compact ROI :class:`LayerStack`."""

    def __init__(self, label: str = "Layer Stack") -> None:
        super().__init__(
            "LayerStack",
            label,
            kind="generic",
            has_handle=True,
            associated_type=LayerStack,
        )
        self.type_definitions = "struct LayerStack;"

    def enforce(self, value: object) -> LayerStack:
        assert isinstance(value, LayerStack), (
            f"The input {self.label} takes a LayerStack, not a {type(value).__name__}."
        )
        return value


class LayerStackOutput(BaseOutput[LayerStack]):
    """Wire output carrying a compact ROI :class:`LayerStack`."""

    def __init__(self, label: str = "Layer Stack") -> None:
        super().__init__(
            "LayerStack",
            label,
            kind="generic",
            has_handle=True,
            associated_type=LayerStack,
        )


class ColorMode(Enum):
    RGB = "rgb"
    GRAY = "gray"


class InterpMode(Enum):
    LANCZOS4 = "lanczos4"
    BICUBIC = "bicubic"
    BILINEAR = "bilinear"


class ExportFormat(Enum):
    PSB = "psb"
    PSD = "psd"
    KRA = "kra"


class PsdCompression(Enum):
    ZIP = "zip"
    RLE = "rle"
    RAW = "raw"


@batch_processing_group.register(
    schema_id="chainner:addons:build_panel_layers",
    name="Build Panel Layers",
    description=[
        (
            "Converts the input scan to a lightweight 8-bit base layer and "
            "adds cropped 90°-rectified panel ROI layers from Panel Meta "
            "(JSON v2 with panels or homography quads)."
        ),
        (
            "Empty Panel Meta still wraps the scan into a single 8-bit base "
            "layer so any image can be saved to PSB / PSD / KRA."
        ),
    ],
    icon="BsLayers",
    inputs=[
        ImageInput("Image"),
        TextInput(
            "Panel Meta",
            multiline=True,
            default="",
            allow_empty_string=True,
        ).make_optional(),
        EnumInput(
            ColorMode,
            label="Color Mode",
            default=ColorMode.RGB,
            option_labels={
                ColorMode.RGB: "RGB (8-bit)",
                ColorMode.GRAY: "Grayscale (8-bit, ~3x smaller)",
            },
        ),
        BoolInput("Erase Old Panel Edges on Base", default=False).with_docs(
            "Fill each panel's skewed footprint on the base layer with paper "
            "tone so old edges do not peek under the rectified layer."
        ),
        EnumInput(
            InterpMode,
            label="Interpolation",
            default=InterpMode.LANCZOS4,
            option_labels={
                InterpMode.LANCZOS4: "Lanczos-4",
                InterpMode.BICUBIC: "Bicubic",
                InterpMode.BILINEAR: "Bilinear",
            },
        ),
        NumberInput(
            "Pad Override (px, -1 = meta)",
            precision=0,
            min=-1,
            max=200,
            default=-1,
            step=1,
        ),
        BoolInput("Include Guides", default=True).with_docs(
            "Collect horizontal and vertical guide coordinates along each "
            "rectified panel's edges."
        ),
        NumberInput(
            "DPI",
            precision=0,
            min=0,
            max=9600,
            default=2400,
            step=50,
        ),
    ],
    outputs=[
        LayerStackOutput("Layer Stack"),
        NumberOutput("Layer Count"),
        TextOutput("Summary"),
    ],
)
def build_panel_layers_node(
    image: np.ndarray,
    panel_meta: str | None,
    color_mode: ColorMode,
    erase_old_edges: bool,
    interpolation: InterpMode,
    pad_override: int,
    include_guides: bool,
    dpi: int,
) -> tuple[LayerStack, int, str]:
    stack = build_panel_layers(
        image,
        panel_meta,
        color_mode=color_mode.value,
        erase_old_edges=bool(erase_old_edges),
        interpolation=interpolation.value,
        pad_px=None if int(pad_override) < 0 else float(pad_override),
        include_guides=bool(include_guides),
        dpi=float(dpi) if int(dpi) > 0 else None,
    )
    return stack, len(stack.layers), summarize_stack(stack)


@batch_processing_group.register(
    schema_id="chainner:addons:save_psd_kra",
    name="Save PSD / PSB / KRA",
    description=[
        (
            "Zero-pip layered raster writer for Adobe PSB (Large Document, "
            "no 2 GB limit), classic PSD (< 2 GB / 30 000 px), and Krita KRA."
        ),
        (
            "Uses lossless ZIP / RLE compression (AVIF/WebP are not supported "
            "by the PSD/PSB/KRA layered specifications)."
        ),
    ],
    icon="BsSave",
    side_effects=True,
    inputs=[
        LayerStackInput("Layer Stack"),
        DirectoryInput("Directory"),
        TextInput("File Name", default="page_layers", allow_empty_string=False),
        EnumInput(
            ExportFormat,
            label="Format",
            default=ExportFormat.PSB,
            option_labels={
                ExportFormat.PSB: "PSB (Large Photoshop, recommended)",
                ExportFormat.PSD: "PSD (Classic Photoshop < 2 GB)",
                ExportFormat.KRA: "KRA (Krita ZIP archive)",
            },
        ),
        EnumInput(
            PsdCompression,
            label="PSD/PSB Layer Compression",
            default=PsdCompression.ZIP,
            option_labels={
                PsdCompression.ZIP: "ZIP (Lossless Deflate)",
                PsdCompression.RLE: "RLE (PackBits)",
                PsdCompression.RAW: "RAW (Uncompressed)",
            },
        ),
        BoolInput("Write Guides", default=True),
        BoolInput("Skip Existing", default=False),
    ],
    outputs=[
        TextOutput("Saved Path"),
        NumberOutput("File Size (MB)"),
    ],
)
def save_psd_kra_node(
    stack: LayerStack,
    directory: Path,
    file_name: str,
    fmt: ExportFormat,
    compression: PsdCompression,
    write_guides: bool,
    skip_existing: bool,
) -> tuple[str, float]:
    clean_name = Path(str(file_name).strip()).name
    if not clean_name:
        raise ValueError("File Name must not be empty")
    ext = f".{fmt.value}"
    if clean_name.lower().endswith((".psd", ".psb", ".kra")):
        clean_name = clean_name.rsplit(".", 1)[0]
    out_path = Path(directory) / f"{clean_name}{ext}"
    if skip_existing and out_path.is_file():
        size_mb = float(out_path.stat().st_size) / (1024.0 * 1024.0)
        return str(out_path), round(size_mb, 3)

    if fmt == ExportFormat.KRA:
        saved = write_kra(stack, out_path, add_guides=bool(write_guides))
    else:
        saved = write_psd_or_psb(
            stack,
            out_path,
            fmt=fmt.value,
            compression=compression.value,
            add_guides=bool(write_guides),
        )
    size_mb = float(saved.stat().st_size) / (1024.0 * 1024.0)
    return str(saved), round(size_mb, 3)
