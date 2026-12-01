"""Node 3: run SD.cpp or the PyTorch Kandinsky fallback on an image."""

from __future__ import annotations

import numpy as np
from api import NodeContext
from nodes.condition import Condition
from nodes.groups import if_group, seed_group
from nodes.properties.inputs import (
    BoolInput,
    EnumInput,
    ImageInput,
    NumberInput,
    SeedInput,
    SliderInput,
    TextInput,
)
from nodes.properties.outputs import ImageOutput
from nodes.utils.seed import Seed

from .. import nodes_group
from ..abi.loader import has_sdcpp_v2, probe_error
from ..core.router import choose_backend
from ..core.runner_pytorch import run_pytorch
from ..core.runner_sdcpp import run_sdcpp
from ..core.types import (
    BackendMode,
    DiffusionModelSpec,
    GenerationParams,
    ImageInputMode,
    SdSampler,
)
from .inputs import DiffusionModelInput

HAS_SDCPP_V2 = has_sdcpp_v2()


def make_backend_input() -> EnumInput:
    """Build the Backend dropdown with the current DLL availability.

    chaiNNer has no greyed-out dropdown items, so a missing v2 DLL hides the
    explicit SD.cpp option instead of offering a choice that must fail later.
    """

    return EnumInput(
        BackendMode,
        "Backend",
        default=BackendMode.AUTO,
        option_labels={
            BackendMode.AUTO: "Auto",
            BackendMode.SDCPP: "SD.cpp (C API v2)",
            BackendMode.PYTORCH: "PyTorch",
        },
        hidden=() if HAS_SDCPP_V2 else (BackendMode.SDCPP,),
    )


@nodes_group.register(
    schema_id="chainner:sdcpp:process_image",
    name="Process Image (SD.cpp / PyTorch)",
    description=[
        "Generates or refines an image with stable-diffusion.cpp C API v2 "
        "(img2img / ref_images / tiled SR) or the PyTorch Kandinsky ImageSR "
        "fallback.",
        "Auto routes Diffusers/Kandinsky bundles to PyTorch and GGUF/checkpoint "
        "models (single file or directory) to SD.cpp. For Qwen-Image / "
        "Qwen-Image-2.1, Auto Image Input Mode feeds the source image through "
        "ref_images (sd_opt_set_tensors).",
        "Output size is Input0 size multiplied by Scale. The PyTorch runner "
        "supports only 1x, 2x and 4x. Tile Size 0 processes the whole image "
        "(dimensions are aligned internally and resized back).",
        "LoRAs are applied by SD.cpp during generation. The PyTorch runner rejects "
        "LoRA explicitly because Kandinsky ImageSR does not support adapters.",
    ],
    icon="BsMagic",
    node_context=True,
    inputs=[
        ImageInput(channels=3),
        DiffusionModelInput("Model"),
        make_backend_input(),
        SliderInput(
            "Scale",
            min=1,
            max=4,
            default=1,
            precision=0,
            unit="x",
        ),
        BoolInput("Use Model Card Defaults", default=True),
        if_group(Condition.bool(4, False))(
            NumberInput("Creativity (PyTorch SR)", min=0, max=8, default=4),
            NumberInput("Steps", min=1, max=100, default=20),
            SliderInput(
                "CFG Scale",
                min=1.0,
                max=20.0,
                default=4.0,
                precision=1,
                step=0.5,
            ),
            SliderInput(
                "Denoise Strength",
                min=0.0,
                max=1.0,
                default=0.35,
                precision=2,
                step=0.05,
            ),
            EnumInput(SdSampler, "Sampler", default=SdSampler.EULER),
        ),
        TextInput("Prompt", multiline=True, default="", allow_empty_string=True),
        TextInput(
            "Negative Prompt",
            multiline=True,
            default="",
            allow_empty_string=True,
        ),
        EnumInput(
            ImageInputMode,
            "Image Input Mode (SD.cpp)",
            default=ImageInputMode.AUTO,
            option_labels={
                ImageInputMode.AUTO: "Auto (Ref for Qwen-Image, Init for others)",
                ImageInputMode.INIT_IMAGE: "Init Image (img2img)",
                ImageInputMode.REF_IMAGE: "Ref Image (Qwen-Image / Edit / SR)",
            },
        ),
        seed_group(SeedInput()),
        NumberInput(
            "Tile Size (0 = full)",
            min=0,
            max=2048,
            default=0,
            step=64,
        ),
    ],
    outputs=[
        ImageOutput(
            image_type="""
                Image {
                    width: Input0.width * Input3,
                    height: Input0.height * Input3
                }
            """,
            channels=3,
        )
    ],
)
def process_image_node(
    context: NodeContext,
    img: np.ndarray,
    model: DiffusionModelSpec,
    backend: BackendMode,
    scale: int,
    use_card_defaults: bool,
    creativity: int,
    steps: int,
    cfg_scale: float,
    denoise_strength: float,
    sampler: SdSampler,
    prompt: str,
    negative_prompt: str,
    input_mode: ImageInputMode,
    seed: Seed,
    tile_size: int,
) -> np.ndarray:
    # Probe at run time too: the DLL may have been installed after import, and a
    # stale module-level flag must not route to an engine that is unavailable.
    available = has_sdcpp_v2()
    resolved = choose_backend(
        model,
        backend,
        has_sdcpp=available,
        probe=probe_error(),
    )

    eff_steps = int(steps)
    eff_cfg = float(cfg_scale)
    eff_strength = float(denoise_strength)
    eff_creativity = int(creativity)
    eff_sampler = SdSampler(sampler)
    if use_card_defaults:
        if model.card_steps is not None:
            eff_steps = int(model.card_steps)
        if model.card_cfg is not None:
            eff_cfg = float(model.card_cfg)
        if model.card_denoise_strength is not None:
            eff_strength = float(model.card_denoise_strength)
        if model.card_creativity is not None:
            eff_creativity = int(model.card_creativity)
        if model.card_sampler:
            try:
                eff_sampler = SdSampler(model.card_sampler)
            except ValueError:
                pass

    seed_value = seed.value
    params = GenerationParams(
        scale=int(scale),
        creativity=eff_creativity,
        prompt=prompt,
        negative_prompt=negative_prompt,
        steps=eff_steps,
        cfg_scale=eff_cfg,
        denoise_strength=eff_strength,
        sampler=eff_sampler,
        seed=int(seed_value),
        tile_size=int(tile_size),
        input_mode=ImageInputMode(input_mode),
    )

    context.suspend()
    if resolved == BackendMode.PYTORCH:
        return run_pytorch(context, model, img, params)
    return run_sdcpp(context, model, img, params)
