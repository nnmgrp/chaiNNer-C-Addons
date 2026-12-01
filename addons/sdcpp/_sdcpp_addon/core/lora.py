"""LoRA stack validation and ``sd_lora_t[]`` construction."""

from __future__ import annotations

import math
from pathlib import Path

from ..abi.c_api_v2 import SdLoraT
from .types import DiffusionModelSpec, LoraSpec


def validate_lora(path: str | Path) -> Path:
    lora_path = Path(path)
    if not lora_path.is_file():
        raise ValueError(f"LoRA-файл не найден: {lora_path}")
    if lora_path.suffix.lower() != ".safetensors":
        raise ValueError(f"LoRA должна быть .safetensors, получено: {lora_path.name}")
    return lora_path


def validate_lora_stack(loras: tuple[LoraSpec, ...]) -> tuple[LoraSpec, ...]:
    """Validate and return only adapters that must reach ``sd_opt_set_loras``.

    Order is preserved. Zero-strength adapters are dropped instead of being
    passed as no-ops.
    """

    active: list[LoraSpec] = []
    for lora in loras:
        if not math.isfinite(lora.strength):
            raise ValueError(f"Недопустимая сила LoRA для {lora.path}: {lora.strength}")
        validate_lora(lora.path)
        if lora.active:
            active.append(lora)
    return tuple(active)


def build_sd_loras(
    loras: tuple[LoraSpec, ...],
) -> tuple[list[SdLoraT], list[bytes]]:
    """Build ``sd_lora_t`` records plus the UTF-8 buffers they reference."""

    records: list[SdLoraT] = []
    buffers: list[bytes] = []
    for lora in loras:
        encoded = str(lora.path.resolve()).encode("utf-8")
        buffers.append(encoded)
        records.append(
            SdLoraT(
                bool(lora.high_noise),
                float(lora.strength),
                encoded,
            )
        )
    return records, buffers


def add_lora(
    model: DiffusionModelSpec,
    path: str | Path,
    strength: float,
    high_noise: bool = False,
) -> DiffusionModelSpec:
    """Return a new spec with one adapter appended; ``model`` is not mutated."""

    lora_path = validate_lora(path)
    if not math.isfinite(strength):
        raise ValueError(f"Недопустимая сила LoRA: {strength}")
    if strength == 0.0:
        return model
    return model.with_lora(
        LoraSpec(path=lora_path, strength=float(strength), high_noise=bool(high_noise))
    )
