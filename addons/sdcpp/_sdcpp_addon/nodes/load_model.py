"""Node 1: validate a model folder or file and build an immutable descriptor."""

from __future__ import annotations

from pathlib import Path

from nodes.groups import if_enum_group, required
from nodes.properties.inputs import (
    BoolInput,
    DirectoryInput,
    EnumInput,
    FileInput,
)
from nodes.properties.outputs import DirectoryOutput, TextOutput
from sanic.log import logger

from .. import nodes_group
from ..core.gguf_probe import ProbeKind, probe_model_path
from ..core.types import DiffusionModelSpec, ModelSourceKind
from .inputs import DiffusionModelOutput


def _optional_file(path: Path | None, label: str) -> Path | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{label} не найден: {path}")
    return path


@nodes_group.register(
    schema_id="chainner:sdcpp:load_model",
    name="Load Generative Model (SD.cpp / PyTorch)",
    description=[
        "Validates a model directory (default) or single weight file, reads "
        "general.architecture from GGUF metadata and builds an immutable lazy "
        "model descriptor.",
        "Model Directory works for both Diffusers/Kandinsky bundles (with "
        "model_index.json) and standalone/split GGUF folders (Qwen-Image-2.1, "
        "FLUX, SeedVR2, MOSS): VAE, CLIP-L, T5/LLM and MMProj vision encoders "
        "inside the folder are discovered automatically, while optional inputs "
        "override them.",
        "LoRA files inside the folder are skipped during base-model detection; "
        "connect them through Apply LoRA (SD.cpp) for stacking.",
        "Weights are not loaded here. Outputs include Model, Directory, Name "
        "and detected Architecture.",
    ],
    icon="BsBoxArrowInDown",
    inputs=[
        EnumInput(
            ModelSourceKind,
            "Source Type",
            default=ModelSourceKind.MODEL_DIR,
            option_labels={
                ModelSourceKind.MODEL_DIR: "Model Directory (GGUF / Bundle)",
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
    vae_path: Path | None,
    clip_l_path: Path | None,
    t5_path: Path | None,
    mmproj_path: Path | None,
    flash_attention: bool,
    vae_tiling: bool,
    offload_params_to_cpu: bool,
    keep_clip_on_cpu: bool,
) -> tuple[DiffusionModelSpec, Path, str, str]:
    vae = _optional_file(vae_path, "VAE")
    clip_l = _optional_file(clip_l_path, "CLIP-L / Text Encoder 1")
    t5 = _optional_file(t5_path, "T5 / LLM Text Encoder 2")
    mmproj = _optional_file(mmproj_path, "MMProj / Vision Encoder")

    if source_kind == ModelSourceKind.MODEL_DIR:
        if model_dir is None:
            raise ValueError("Не указан Model Directory.")
        directory = Path(model_dir)
        if not directory.is_dir():
            raise ValueError(f"Каталог модели не найден: {directory}")
        probe = probe_model_path(directory)
        if probe.kind == ProbeKind.UNKNOWN:
            raise ValueError(
                f"Не удалось определить модель в каталоге {directory}: "
                f"{probe.note or 'поддерживаемые файлы не найдены'}"
            )

        if probe.kind == ProbeKind.BUNDLE:
            if any(item is not None for item in (vae, clip_l, t5, mmproj)):
                logger.warning(
                    "Внешние VAE/TE/MMProj игнорируются для Diffusers/Kandinsky: "
                    "компоненты берутся из каталога бандла."
                )
            spec = DiffusionModelSpec(
                source_kind=ModelSourceKind.MODEL_DIR,
                model_path=directory,
                architecture=probe.architecture,
                bundle_dir=directory,
                model_dir=directory,
                model_name=directory.name,
                flash_attention=flash_attention,
                vae_tiling=vae_tiling,
                offload_params_to_cpu=offload_params_to_cpu,
                keep_clip_on_cpu=keep_clip_on_cpu,
            )
            return (
                spec,
                spec.display_dir,
                spec.display_name,
                spec.architecture or "unknown",
            )

        resolved_vae = vae if vae is not None else probe.vae_path
        resolved_clip_l = clip_l if clip_l is not None else probe.clip_l_path
        resolved_t5 = t5 if t5 is not None else probe.t5_path
        resolved_mmproj = mmproj if mmproj is not None else probe.mmproj_path

        logger.info(
            "Model directory %s -> model=%s arch=%s vae=%s clip_l=%s te2=%s mmproj=%s",
            directory.name,
            probe.path.name,
            probe.architecture or "unknown",
            resolved_vae.name if resolved_vae else None,
            resolved_clip_l.name if resolved_clip_l else None,
            resolved_t5.name if resolved_t5 else None,
            resolved_mmproj.name if resolved_mmproj else None,
        )
        spec = DiffusionModelSpec(
            source_kind=ModelSourceKind.MODEL_DIR,
            model_path=probe.path,
            architecture=probe.architecture,
            model_dir=directory,
            model_name=directory.name,
            vae_path=resolved_vae,
            clip_l_path=resolved_clip_l,
            t5_path=resolved_t5,
            mmproj_path=resolved_mmproj,
            flash_attention=flash_attention,
            vae_tiling=vae_tiling,
            offload_params_to_cpu=offload_params_to_cpu,
            keep_clip_on_cpu=keep_clip_on_cpu,
        )
        return (
            spec,
            spec.display_dir,
            spec.display_name,
            spec.architecture or "unknown",
        )

    if model_file is None:
        raise ValueError("Не указан Model File.")
    path = Path(model_file)
    if not path.is_file():
        raise ValueError(f"Файл модели не найден: {path}")
    probe = probe_model_path(path)
    if probe.kind == ProbeKind.UNKNOWN:
        raise ValueError(
            f"Не удалось определить формат модели {path}: "
            f"{probe.note or 'неизвестный формат'}"
        )
    architecture = probe.architecture
    if probe.kind == ProbeKind.CHECKPOINT:
        logger.info(
            "Checkpoint %s: general.architecture отсутствует, по умолчанию SD.cpp.",
            path.name,
        )
    elif architecture is None:
        logger.warning(
            "GGUF %s не содержит general.architecture; маршрутизация Auto "
            "не сможет подтвердить поддержку.",
            path.name,
        )
    if any(item is not None for item in (vae, clip_l, t5, mmproj)):
        logger.info("Split-модель: используются внешние компоненты VAE/TE/MMProj.")
    spec = DiffusionModelSpec(
        source_kind=ModelSourceKind.FILE,
        model_path=path,
        architecture=architecture,
        model_dir=path.parent,
        model_name=path.stem,
        vae_path=vae,
        clip_l_path=clip_l,
        t5_path=t5,
        mmproj_path=mmproj,
        flash_attention=flash_attention,
        vae_tiling=vae_tiling,
        offload_params_to_cpu=offload_params_to_cpu,
        keep_clip_on_cpu=keep_clip_on_cpu,
    )
    return (
        spec,
        spec.display_dir,
        spec.display_name,
        spec.architecture or "unknown",
    )
