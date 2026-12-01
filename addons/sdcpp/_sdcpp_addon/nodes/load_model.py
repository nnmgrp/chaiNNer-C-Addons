"""Node 1: smart folder/file loader powered by spandrel_diff model cards."""

from __future__ import annotations

from pathlib import Path

from nodes.condition import Condition
from nodes.groups import if_enum_group, if_group, required
from nodes.properties.inputs import (
    BoolInput,
    DirectoryInput,
    EnumInput,
    FileInput,
)
from nodes.properties.outputs import DirectoryOutput, TextOutput
from sanic.log import logger

from .. import nodes_group
from ..core.spandrel_bridge import resolve_diffusion_model
from ..core.types import DiffusionModelSpec, ModelSourceKind
from .inputs import DiffusionModelOutput


def _optional_file(path: Path | None, label: str) -> Path | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{label} не найден: {path}")
    return path


def _optional_dir(path: Path | None, label: str) -> Path | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"{label} не найден: {path}")
    return path


@nodes_group.register(
    schema_id="chainner:sdcpp:load_model",
    name="Load Generative Model (SD.cpp / PyTorch)",
    description=[
        "Automatically detects diffusion/SR models from a folder (default) or "
        "single weight file using spandrel_diff (LazySD-Models cards + GGUF "
        "metadata probe).",
        "Point Model Directory to a bundle or split-GGUF folder (selecting a "
        "subfolder like transformer/ automatically lifts to the model root). "
        "VAE, CLIP-L, T5/LLM and MMProj are discovered automatically — enable "
        "Manual Component Overrides only when you want to override them or "
        "point to a Shared Models directory.",
        "LoRA files inside the folder are skipped during base-model detection; "
        "connect them through Apply LoRA (SD.cpp) for stacking.",
        "Weights are not loaded here. Outputs: Model, Directory, Name, Architecture.",
    ],
    icon="BsBoxArrowInDown",
    inputs=[
        EnumInput(
            ModelSourceKind,
            "Source Type",
            default=ModelSourceKind.MODEL_DIR,
            option_labels={
                ModelSourceKind.MODEL_DIR: "Model Directory (Auto / GGUF / Bundle)",
                ModelSourceKind.FILE: "Single File",
            },
        ),
        if_enum_group(0, ModelSourceKind.MODEL_DIR)(
            required()(
                DirectoryInput("Model Directory", must_exist=True).make_optional()
            )
        ),
        if_enum_group(0, ModelSourceKind.FILE)(
            required()(
                FileInput(
                    "Model File",
                    file_kind="pt",
                    filetypes=[".gguf", ".safetensors", ".ckpt"],
                    has_handle=True,
                    primary_input=True,
                ).make_optional()
            )
        ),
        BoolInput("Manual Component Overrides", default=False),
        if_group(Condition.bool(3, True))(
            DirectoryInput(
                "Shared Models / Encoders Dir (optional)", must_exist=True
            ).make_optional(),
            FileInput(
                "VAE (optional override)",
                file_kind="pt",
                filetypes=[".gguf", ".safetensors"],
            ).make_optional(),
            FileInput(
                "CLIP-L / Text Encoder 1 (optional override)",
                file_kind="pt",
                filetypes=[".gguf", ".safetensors"],
            ).make_optional(),
            FileInput(
                "T5 / LLM Text Encoder 2 (optional override)",
                file_kind="pt",
                filetypes=[".gguf", ".safetensors"],
            ).make_optional(),
            FileInput(
                "MMProj / Vision Encoder (optional override)",
                file_kind="pt",
                filetypes=[".gguf", ".safetensors"],
            ).make_optional(),
        ),
        BoolInput("Flash Attention", default=True),
        BoolInput("VAE Tiling", default=True),
        BoolInput("Offload Params to CPU", default=False),
        BoolInput("Keep CLIP/TE on CPU", default=True),
    ],
    outputs=[
        DiffusionModelOutput("Model"),
        DirectoryOutput("Directory"),
        TextOutput("Name"),
        TextOutput("Architecture"),
    ],
)
def load_model_node(
    source_kind: ModelSourceKind,
    model_dir: Path | None,
    model_file: Path | None,
    manual_overrides: bool,
    shared_dir: Path | None,
    vae_path: Path | None,
    clip_l_path: Path | None,
    t5_path: Path | None,
    mmproj_path: Path | None,
    flash_attention: bool,
    vae_tiling: bool,
    offload_params_to_cpu: bool,
    keep_clip_on_cpu: bool,
) -> tuple[DiffusionModelSpec, Path, str, str]:
    if manual_overrides:
        shared = _optional_dir(shared_dir, "Shared Models Dir")
        vae = _optional_file(vae_path, "VAE")
        clip_l = _optional_file(clip_l_path, "CLIP-L / Text Encoder 1")
        t5 = _optional_file(t5_path, "T5 / LLM Text Encoder 2")
        mmproj = _optional_file(mmproj_path, "MMProj / Vision Encoder")
    else:
        shared = None
        vae = None
        clip_l = None
        t5 = None
        mmproj = None

    if source_kind == ModelSourceKind.MODEL_DIR:
        if model_dir is None:
            raise ValueError("Не указан Model Directory.")
        target = Path(model_dir)
        if not target.is_dir():
            raise ValueError(f"Каталог модели не найден: {target}")
    else:
        if model_file is None:
            raise ValueError("Не указан Model File.")
        target = Path(model_file)
        if not target.is_file():
            raise ValueError(f"Файл модели не найден: {target}")

    info = resolve_diffusion_model(
        target,
        shared_dir=shared,
        vae_override=vae,
        clip_l_override=clip_l,
        t5_override=t5,
        mmproj_override=mmproj,
    )
    if info.kind == "unknown":
        raise ValueError(
            f"Не удалось определить модель по пути {target}: "
            f"{info.note or 'поддерживаемые файлы не найдены'}"
        )

    if info.kind == "bundle":
        if manual_overrides and any(
            item is not None for item in (vae, clip_l, t5, mmproj)
        ):
            logger.warning(
                "Внешние VAE/TE/MMProj игнорируются для Diffusers/Kandinsky: "
                "компоненты берутся из каталога бандла."
            )
        spec = DiffusionModelSpec(
            source_kind=ModelSourceKind.MODEL_DIR,
            model_path=info.root_dir,
            architecture=info.architecture,
            bundle_dir=info.bundle_dir or info.root_dir,
            model_dir=info.root_dir,
            model_name=info.name,
            flash_attention=flash_attention,
            vae_tiling=vae_tiling,
            offload_params_to_cpu=offload_params_to_cpu,
            keep_clip_on_cpu=keep_clip_on_cpu,
            card_id=info.card_id,
            card_steps=info.card_steps,
            card_cfg=info.card_cfg,
            card_sampler=info.card_sampler,
            card_denoise_strength=info.card_denoise_strength,
            card_creativity=info.card_creativity,
            card_input_mode=info.card_input_mode,
            missing_components=info.missing_components,
        )
        return (
            spec,
            spec.display_dir,
            spec.display_name,
            spec.architecture or "unknown",
        )

    logger.info(
        "Resolved model %s -> primary=%s arch=%s card=%s "
        "vae=%s clip_l=%s te2=%s mmproj=%s",
        info.name,
        info.primary_path.name,
        info.architecture or "unknown",
        info.card_id or "none",
        info.vae_path.name if info.vae_path else None,
        info.clip_l_path.name if info.clip_l_path else None,
        info.t5_path.name if info.t5_path else None,
        info.mmproj_path.name if info.mmproj_path else None,
    )
    spec = DiffusionModelSpec(
        source_kind=source_kind,
        model_path=info.primary_path,
        architecture=info.architecture,
        model_dir=info.root_dir,
        model_name=info.name,
        vae_path=info.vae_path,
        clip_l_path=info.clip_l_path,
        t5_path=info.t5_path,
        mmproj_path=info.mmproj_path,
        flash_attention=flash_attention,
        vae_tiling=vae_tiling,
        offload_params_to_cpu=offload_params_to_cpu,
        keep_clip_on_cpu=keep_clip_on_cpu,
        card_id=info.card_id,
        card_steps=info.card_steps,
        card_cfg=info.card_cfg,
        card_sampler=info.card_sampler,
        card_denoise_strength=info.card_denoise_strength,
        card_creativity=info.card_creativity,
        card_input_mode=info.card_input_mode,
        missing_components=info.missing_components,
    )
    return (
        spec,
        spec.display_dir,
        spec.display_name,
        spec.architecture or "unknown",
    )
