"""LoRA stack validation shared by every generative backend.

This module is intentionally free of any ``_sdcpp_addon.abi`` import so it can be
used by the DiffSynth runner and unit tests without the native SD.cpp library.
The SD.cpp-specific ``build_sd_loras`` lives in ``_sdcpp_addon.core.lora`` and
re-exports the helpers defined here.
"""

from __future__ import annotations

import math
from pathlib import Path

from .types import DiffusionModelSpec, LoraSpec


def validate_lora(path: str | Path) -> Path:
    lora_path = Path(path)
    if not lora_path.is_file():
        raise ValueError(f"LoRA-файл не найден: {lora_path}")
    # SD.cpp accepts both GGUF and safetensors adapters; the DiffSynth engine
    # only understands safetensors and rejects the others at run time.
    if lora_path.suffix.lower() not in (".safetensors", ".gguf"):
        raise ValueError(
            f"LoRA должна быть .safetensors или .gguf, получено: {lora_path.name}"
        )
    return lora_path


def validate_lora_stack(loras: tuple[LoraSpec, ...]) -> tuple[LoraSpec, ...]:
    """Validate and return only adapters that must reach the active engine.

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


__all__ = ["add_lora", "validate_lora", "validate_lora_stack"]
