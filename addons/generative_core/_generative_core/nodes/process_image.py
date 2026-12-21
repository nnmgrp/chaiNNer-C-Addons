"""Node 3: run SD.cpp, DiffSynth-Studio or the PyTorch Kandinsky fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from api import NodeContext
from nodes.groups import if_enum_group, seed_group
from nodes.properties.inputs import (
    BoolInput,
    EnumInput,
    FileInput,
    ImageInput,
    NumberInput,
    SeedInput,
    SliderInput,
    TextInput,
)
from nodes.properties.outputs import ImageOutput
from nodes.utils.seed import Seed
from sanic.log import logger

from .. import nodes_group
from ..core import availability
from ..core.router import choose_backend
from ..core.types import (
    BackendMode,
    DetailScalePreset,
    DiffSynthPrecision,
    DiffusionModelSpec,
    GenerationParams,
    GenerationPreset,
    ImageInputMode,
    PromptPreset,
    SdSampler,
)
from .inputs import DiffusionModelInput

# Capability probes. ``has_sdcpp_v2`` / ``has_diffsynth`` are module-level so the
# unit tests can monkeypatch them; ``HAS_*`` are the cached values used to build
# the Backend dropdown at schema-load time.
has_sdcpp_v2 = availability.detect_sdcpp
probe_error = availability.sdcpp_probe_error
has_diffsynth = availability.detect_diffsynth

HAS_SDCPP_V2 = availability.detect_sdcpp()
HAS_DIFFSYNTH = availability.detect_diffsynth()
HAS_PYTORCH = availability.detect_pytorch()

# The engine runners live in the optional engine addons. They are imported lazily
# (and cached on the module) so importing ``generative_core`` never fails when an
# engine is absent, while still exposing patchable module globals for the tests.
run_sdcpp = None
_resolve_image_input_mode = None
run_pytorch = None
run_diffsynth = None
_runners_loaded = False


def _load_runners() -> None:
    """Import the engine runners once, tolerating any missing engine addon."""

    global run_sdcpp, _resolve_image_input_mode, run_pytorch, run_diffsynth
    global _runners_loaded
    if _runners_loaded:
        return
    _runners_loaded = True

    if run_sdcpp is None or _resolve_image_input_mode is None:
        try:
            from _sdcpp_addon.core.runner_sdcpp import (
                _resolve_image_input_mode as _rim,
            )
            from _sdcpp_addon.core.runner_sdcpp import run_sdcpp as _rs
        except Exception:
            try:
                from _chainner_addons.sdcpp.core.runner_sdcpp import (
                    _resolve_image_input_mode as _rim,
                )
                from _chainner_addons.sdcpp.core.runner_sdcpp import run_sdcpp as _rs
            except Exception:
                _rim = None
                _rs = None
        if run_sdcpp is None:
            run_sdcpp = _rs
        if _resolve_image_input_mode is None:
            _resolve_image_input_mode = _rim

    if run_pytorch is None:
        try:
            from _sdcpp_addon.core.runner_pytorch import run_pytorch as _rp
        except Exception:
            try:
                from _chainner_addons.sdcpp.core.runner_pytorch import (
                    run_pytorch as _rp,
                )
            except Exception:
                _rp = None
        run_pytorch = _rp

    if run_diffsynth is None:
        try:
            from _diffsynth_addon.core.runner_diffsynth import run_diffsynth as _rd
        except Exception:
            try:
                from _chainner_addons.diffsynth.core.runner_diffsynth import (
                    run_diffsynth as _rd,
                )
            except Exception:
                _rd = None
        run_diffsynth = _rd


PROMPT_PRESET_VALUES: dict[PromptPreset, tuple[str, str]] = {
    PromptPreset.QWEN_SR_OFFICIAL: (
        "Restore the degraded x4 low-resolution image into a clean, natural and "
        "detailed high-resolution image. Remove degradation artifacts while "
        "recovering plausible fine details. Strictly preserve the original "
        "layout, geometry, colors, object identity and visible text. Do not "
        "add, delete, replace or relocate content.",
        "blurry, low quality, compression artifacts, jpeg artifacts, noise, "
        "over-smoothed, distorted text",
    ),
    PromptPreset.GENERAL_SR: (
        "High-resolution sharp image, crisp fine details, natural textures, "
        "clean edges, faithful to the original image, remove blur and "
        "compression artifacts.",
        "blurry, soft focus, jpeg artifacts, noise, distortion, altered face, "
        "extra objects",
    ),
    PromptPreset.EMPTY: ("", ""),
}


def make_backend_input() -> EnumInput:
    """Build the Backend dropdown with the current engine availability.

    chaiNNer has no greyed-out dropdown items, so a missing engine hides its
    explicit option instead of offering a choice that must fail later.
    """

    hidden: tuple[BackendMode, ...] = ()
    if not HAS_SDCPP_V2:
        hidden = hidden + (BackendMode.SDCPP,)
    if not HAS_DIFFSYNTH:
        hidden = hidden + (BackendMode.DIFFSYNTH,)
    if not HAS_PYTORCH:
        hidden = hidden + (BackendMode.PYTORCH,)

    return EnumInput(
        BackendMode,
        "Backend",
        default=BackendMode.AUTO,
        option_labels={
            BackendMode.AUTO: "Auto",
            BackendMode.SDCPP: "SD.cpp (C API v2)",
            BackendMode.DIFFSYNTH: "DiffSynth-Studio (safetensors)",
            BackendMode.PYTORCH: "PyTorch",
        },
        hidden=hidden,
    )


def resolve_generation_settings(
    model: DiffusionModelSpec,
    *,
    preset: GenerationPreset,
    prompt_preset: PromptPreset,
    creativity: int,
    steps: int,
    cfg_scale: float,
    denoise_strength: float,
    sampler: SdSampler,
    prompt: str,
    negative_prompt: str,
) -> tuple[int, int, float, float, SdSampler, str, str]:
    """Compute effective (creativity, steps, cfg, strength, sampler, prompt, neg)."""

    eff_creativity = int(creativity)
    eff_steps = int(steps)
    eff_cfg = float(cfg_scale)
    eff_strength = float(denoise_strength)
    eff_sampler = SdSampler(sampler)

    if preset == GenerationPreset.MODEL_CARD:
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
    elif preset == GenerationPreset.QWEN_SR:
        eff_steps = 20
        eff_cfg = 2.0
        eff_strength = 0.35
        eff_sampler = SdSampler.EULER
    elif preset == GenerationPreset.FAST_LORA:
        eff_steps = 8
        eff_cfg = 1.0
        eff_strength = 0.35
        eff_sampler = SdSampler.EULER
    elif preset == GenerationPreset.TURBO_4:
        eff_steps = 4
        eff_cfg = 1.0
        eff_strength = 0.35
        eff_sampler = SdSampler.EULER

    if prompt_preset == PromptPreset.CUSTOM:
        eff_prompt = prompt
        eff_negative = negative_prompt
    else:
        eff_prompt, eff_negative = PROMPT_PRESET_VALUES[prompt_preset]

    return (
        eff_creativity,
        eff_steps,
        eff_cfg,
        eff_strength,
        eff_sampler,
        eff_prompt,
        eff_negative,
    )


@nodes_group.register(
    schema_id="chainner:sdcpp:process_image",
    name="Process Image (SD.cpp / DiffSynth / PyTorch)",
    description=[
        "Generates or refines an image with stable-diffusion.cpp C API v2 "
        "(img2img / ref_images / tiled SR), the vendored DiffSynth-Studio "
        "runner (local safetensors Qwen-Image) or the PyTorch Kandinsky "
        "ImageSR fallback.",
        "Use Preset to keep the node compact: Model Card (Auto), Qwen SR "
        "(20 steps, CFG 2.0), Fast LoRA / Restore (8 steps, CFG 1.0), Turbo "
        "(4 steps, CFG 1.0), or switch to Custom to expand manual Steps / CFG "
        "/ Denoise / Sampler / Creativity controls.",
        "Use Prompt Preset for built-in SR prompts (including the official "
        "Qwen-Image-2.1-SR restoration prompt) or Custom for your own prompt.",
        "Output size is Input0 size multiplied by Scale. The PyTorch runner "
        "supports only 1x, 2x and 4x. Tile Size 0 processes the whole image "
        "(dimensions are aligned internally and resized back).",
        "The DiffSynth controls (Precision / KV Cache / VRAM Limit) appear only "
        "when Backend is DiffSynth and never shift the SD.cpp input indices.",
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
        EnumInput(
            GenerationPreset,
            "Preset",
            default=GenerationPreset.MODEL_CARD,
            option_labels={
                GenerationPreset.MODEL_CARD: "Model Card (Auto)",
                GenerationPreset.QWEN_SR: "Qwen SR (20 steps, CFG 2.0)",
                GenerationPreset.FAST_LORA: "Fast LoRA / Restore (8 steps, CFG 1.0)",
                GenerationPreset.TURBO_4: "Turbo / DMD2 / Klein (4 steps, CFG 1.0)",
                GenerationPreset.CUSTOM: "Custom (Manual Controls)",
            },
        ),
        if_enum_group(4, GenerationPreset.CUSTOM)(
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
        EnumInput(
            PromptPreset,
            "Prompt Preset",
            default=PromptPreset.CUSTOM,
            option_labels={
                PromptPreset.CUSTOM: "Custom (Enter Prompt)",
                PromptPreset.QWEN_SR_OFFICIAL: "Qwen-Image-2.1-SR (Official Restore)",
                PromptPreset.GENERAL_SR: "General SR (Crisp Details)",
                PromptPreset.EMPTY: "Empty (Prompt-Free / Kandinsky)",
            },
        ),
        if_enum_group(10, PromptPreset.CUSTOM)(
            TextInput("Prompt", multiline=True, default="", allow_empty_string=True),
            TextInput(
                "Negative Prompt",
                multiline=True,
                default="",
                allow_empty_string=True,
            ),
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
        EnumInput(
            DetailScalePreset,
            "DetailScale-SR (Qwen 2.1)",
            default=DetailScalePreset.OFF,
            option_labels={
                DetailScalePreset.OFF: "Off (Disabled)",
                DetailScalePreset.SHARP: "Sharp / Max (0.9 / 0.1)",
                DetailScalePreset.BALANCED: "Balanced (0.5 / 0.5)",
                DetailScalePreset.SOFT: "Soft / Smooth (0.1 / 0.9)",
                DetailScalePreset.CUSTOM: "Custom (.safetensors file)",
            },
        ),
        if_enum_group(16, DetailScalePreset.CUSTOM)(
            FileInput(
                "DetailScale Positive (.safetensors)",
                file_kind="pt",
                filetypes=[".safetensors"],
            ).make_optional(),
            FileInput(
                "DetailScale Negative (CFG > 1, optional)",
                file_kind="pt",
                filetypes=[".safetensors"],
            ).make_optional(),
        ),
        # --- DiffSynth-only controls (appended at the END, indices 19..21) ---
        if_enum_group(2, BackendMode.DIFFSYNTH)(
            EnumInput(
                DiffSynthPrecision,
                "Precision (DiffSynth)",
                default=DiffSynthPrecision.BF16,
                option_labels={
                    DiffSynthPrecision.BF16: "BF16 (Compute BF16)",
                    DiffSynthPrecision.FP8_STORAGE: "FP8 Storage (BF16 Compute)",
                },
            ),
            BoolInput("KV Cache (DiffSynth)", default=True),
            NumberInput(
                "VRAM Limit GB (DiffSynth, 0 = Auto)",
                min=0,
                max=64,
                default=0,
                step=1,
            ),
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
    preset: GenerationPreset,
    creativity: int,
    steps: int,
    cfg_scale: float,
    denoise_strength: float,
    sampler: SdSampler,
    prompt_preset: PromptPreset,
    prompt: str,
    negative_prompt: str,
    input_mode: ImageInputMode,
    seed: Seed,
    tile_size: int,
    detail_scale_preset: DetailScalePreset = DetailScalePreset.OFF,
    detail_scale_file: Path | None = None,
    negative_detail_scale_file: Path | None = None,
    diffsynth_precision: DiffSynthPrecision = DiffSynthPrecision.BF16,
    diffsynth_use_kv_cache: bool = True,
    diffsynth_vram_limit: float = 0.0,
) -> np.ndarray:
    # Probe at run time too: an engine may have been installed after import, and
    # a stale module-level flag must not route to an engine that is unavailable.
    _load_runners()
    available = has_sdcpp_v2()
    resolved = choose_backend(
        model,
        backend,
        has_sdcpp=available,
        probe=probe_error(),
        has_diffsynth=has_diffsynth(),
    )

    (
        eff_creativity,
        eff_steps,
        eff_cfg,
        eff_strength,
        eff_sampler,
        eff_prompt,
        eff_negative,
    ) = resolve_generation_settings(
        model,
        preset=GenerationPreset(preset),
        prompt_preset=PromptPreset(prompt_preset),
        creativity=creativity,
        steps=steps,
        cfg_scale=cfg_scale,
        denoise_strength=denoise_strength,
        sampler=SdSampler(sampler),
        prompt=prompt,
        negative_prompt=negative_prompt,
    )

    seed_value = seed.value
    params = GenerationParams(
        scale=int(scale),
        creativity=eff_creativity,
        prompt=eff_prompt,
        negative_prompt=eff_negative,
        steps=eff_steps,
        cfg_scale=eff_cfg,
        denoise_strength=eff_strength,
        sampler=eff_sampler,
        seed=int(seed_value),
        tile_size=int(tile_size),
        input_mode=ImageInputMode(input_mode),
        detail_scale_preset=DetailScalePreset(detail_scale_preset),
        detail_scale_path=detail_scale_file,
        negative_detail_scale_path=negative_detail_scale_file,
        diffsynth_precision=DiffSynthPrecision(diffsynth_precision),
        diffsynth_use_kv_cache=bool(diffsynth_use_kv_cache),
        diffsynth_vram_limit=float(diffsynth_vram_limit),
    )

    if resolved == BackendMode.SDCPP:
        if run_sdcpp is None or _resolve_image_input_mode is None:
            raise ValueError(
                "SD.cpp-раннер недоступен: установите аддон `sdcpp` и DLL C API v2."
            )
        eff_input_mode = _resolve_image_input_mode(model, params).value
    elif resolved == BackendMode.DIFFSYNTH:
        eff_input_mode = "diffsynth_local"
    else:
        eff_input_mode = "pytorch_bundle"
    active_loras = [
        f"{lora.path.name}@{lora.strength:.2f}" for lora in model.loras if lora.active
    ]
    h, w = img.shape[:2]
    logger.info(
        "Generative run [%s]: model=%s card=%s arch=%s preset=%s prompt_preset=%s "
        "input=%dx%d scale=%dx tile=%d steps=%d cfg=%.2f strength=%.2f sampler=%s "
        "creativity=%d mode=%s detail_scale=%s precision=%s kv_cache=%s "
        "prompt_chars=%d neg_chars=%d loras=%s",
        resolved.value,
        model.model_path.name,
        model.card_id or "none",
        model.architecture or "unknown",
        GenerationPreset(preset).value,
        PromptPreset(prompt_preset).value,
        w,
        h,
        params.scale,
        params.tile_size,
        params.steps,
        params.cfg_scale,
        params.denoise_strength,
        params.sampler.value,
        params.creativity,
        eff_input_mode,
        params.detail_scale_preset.value,
        params.diffsynth_precision.value,
        params.diffsynth_use_kv_cache,
        len(params.prompt),
        len(params.negative_prompt),
        active_loras,
    )

    context.suspend()
    if resolved == BackendMode.PYTORCH:
        if run_pytorch is None:
            raise ValueError(
                "PyTorch-раннер (Kandinsky) недоступен: установите аддон `sdcpp`."
            )
        return run_pytorch(context, model, img, params)
    if resolved == BackendMode.DIFFSYNTH:
        if run_diffsynth is None:
            raise ValueError(
                "DiffSynth-раннер недоступен: установите аддон `diffsynth`."
            )
        return run_diffsynth(context, model, img, params)
    if run_sdcpp is None:
        raise ValueError(
            "SD.cpp-раннер недоступен: установите аддон `sdcpp` и DLL C API v2."
        )
    return run_sdcpp(context, model, img, params)
