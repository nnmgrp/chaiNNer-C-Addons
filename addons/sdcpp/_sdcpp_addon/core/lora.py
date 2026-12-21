"""LoRA helpers for the SD.cpp backend.

The generic validation/stacking helpers now live in
:mod:`_generative_core.core.lora` (free of any native ABI import) and are
re-exported here. ``build_sd_loras`` stays SD.cpp-specific because it builds the
native ``sd_lora_t[]`` records.
"""

from __future__ import annotations

try:  # dev / unit-test layout
    from _generative_core.core.lora import (
        add_lora,
        validate_lora,
        validate_lora_stack,
    )
except ImportError:  # installed layout
    from _chainner_addons.generative_core.core.lora import (
        add_lora,
        validate_lora,
        validate_lora_stack,
    )

from ..abi.c_api_v2 import SdLoraT
from .types import LoraSpec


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


__all__ = [
    "add_lora",
    "build_sd_loras",
    "validate_lora",
    "validate_lora_stack",
]
