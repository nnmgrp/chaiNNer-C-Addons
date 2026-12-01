"""PyTorch fallback runner for Kandinsky ImageSR Diffusers bundles."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import torch
from api import NodeContext
from sanic.log import logger

from .cache import (
    empty_cuda_cache,
    lease_pytorch_pipeline,
    pytorch_settings,
    release_sd_contexts,
)
from .types import DiffusionModelSpec, GenerationParams

INSTALL_HINT = (
    'python.exe -m pip install "kandinsky-image-sr[gguf] @ '
    "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/main/python/"
    'kandinsky_image_sr-1.1.1-py3-none-any.whl"'
)

LORA_UNSUPPORTED = (
    "Выбранный PyTorch-раннер для этой модели не поддерживает LoRA-адаптеры; "
    "снимите Apply LoRA или используйте модель/движок с поддержкой LoRA."
)

SUPPORTED_SCALES = (1, 2, 4)


def _require_packages() -> None:
    missing = [
        package
        for package in ("kandinsky_image_sr", "diffusers", "gguf")
        if find_spec(package) is None
    ]
    if missing:
        raise ValueError(
            f"Kandinsky ImageSR требует отсутствующие пакеты: {', '.join(missing)}. "
            f"Установите их командой: {INSTALL_HINT}"
        )


def _find_gguf(bundle: Path) -> Path:
    found = sorted(
        {
            candidate.resolve()
            for folder in (bundle, bundle / "transformer")
            if folder.is_dir()
            for candidate in folder.glob("*.gguf")
            if candidate.is_file()
        }
    )
    if len(found) != 1:
        names = [path.name for path in found]
        raise ValueError(
            f"Ожидался ровно один .gguf в {bundle}, найдено {len(found)}: {names}"
        )
    return found[0]


def _check_bundle(bundle: Path) -> Path:
    missing = [
        str(path)
        for path in (
            bundle / "model_index.json",
            bundle / "transformer" / "config.json",
            bundle / "vae" / "config.json",
        )
        if not path.is_file()
    ]
    vae_dir = bundle / "vae"
    vae_weights = (
        [
            path
            for pattern in ("*.safetensors", "*.bin")
            for path in vae_dir.glob(pattern)
            if path.is_file()
        ]
        if vae_dir.is_dir()
        else []
    )
    if not vae_weights:
        missing.append(str(vae_dir / "*.safetensors | *.bin"))
    if missing:
        raise ValueError(
            f"Неполный Kandinsky ImageSR бандл в {bundle}; отсутствует: "
            f"{', '.join(missing)}"
        )
    return _find_gguf(bundle)


def run_pytorch(
    context: NodeContext,
    model: DiffusionModelSpec,
    img: np.ndarray,
    params: GenerationParams,
) -> np.ndarray:
    """Upscale/enhance an image through the native Kandinsky pipeline."""

    if model.loras:
        raise ValueError(LORA_UNSUPPORTED)
    if not model.is_bundle:
        raise ValueError(
            "PyTorch-раннер работает только с Diffusers/Kandinsky-бандлом; "
            "выберите Auto или SD.cpp"
        )

    bundle = model.resolved_bundle or model.model_path.resolve()
    scale = int(params.scale)
    if scale not in SUPPORTED_SCALES:
        raise ValueError(
            "Kandinsky ImageSR поддерживает только масштабы 1x, 2x и 4x; "
            f"получено {scale}x."
        )

    _require_packages()

    settings, reuse = pytorch_settings(context)
    device = settings.device

    if params.prompt.strip() or params.negative_prompt.strip():
        logger.warning(
            "Kandinsky ImageSR prompt-free: Prompt/Negative Prompt игнорируются."
        )

    if device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(
                    "Kandinsky ImageSR требует GPU с аппаратной поддержкой BF16 "
                    "(Ampere или новее)."
                )
    elif device.type == "cpu":
        logger.warning(
            "Kandinsky ImageSR на CPU де-квантизует блоки в bfloat16; "
            "ожидайте минуты на изображение."
        )
    else:
        logger.warning(
            "Kandinsky ImageSR на %s работает без CUDA BF16 и может быть медленным.",
            device.type,
        )

    weights = _check_bundle(bundle)
    key = (str(bundle), str(weights), str(device))

    # SD.cpp and PyTorch share one GPU: drop a cached sd_ctx_t first.
    release_sd_contexts(context.node_id)
    context.add_cleanup(
        empty_cuda_cache,
        after="node" if settings.force_cache_wipe else "chain",
    )

    def load() -> Any:
        from kandinsky_image_sr.quantization import load_quantized_pipeline

        logger.info("Loading Kandinsky ImageSR: %s", weights)
        return load_quantized_pipeline(str(bundle), str(weights), str(device))

    with lease_pytorch_pipeline(context, key, load, reuse=reuse) as pipeline:
        rgb = np.ascontiguousarray(
            np.clip(np.asarray(img, dtype=np.float32)[:, :, ::-1], 0.0, 1.0),
            dtype=np.float32,
        )
        result = pipeline(
            rgb,
            upscale_factor=scale,
            creativity=int(params.creativity),
            output_type="np",
        )
        output = np.asarray(result.images[0], dtype=np.float32)
        if output.ndim == 4:
            output = output[0]
        return np.ascontiguousarray(
            np.clip(output[:, :, ::-1], 0.0, 1.0), dtype=np.float32
        )


__all__ = ["LORA_UNSUPPORTED", "SUPPORTED_SCALES", "run_pytorch"]
