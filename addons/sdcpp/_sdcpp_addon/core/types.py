"""Backwards-compatible re-export of :mod:`_generative_core.core.types`.

The canonical value types now live in the shared ``generative_core`` package so
the SD.cpp, DiffSynth and PyTorch engines share one definition. This module keeps
``from _sdcpp_addon.core.types import ...`` working for existing unit tests and
any external code.
"""

from __future__ import annotations

try:  # dev / unit-test layout (addons/* on PYTHONPATH)
    from _generative_core.core.types import (
        BackendMode,
        DetailScalePreset,
        DiffSynthPrecision,
        DiffusionModelSpec,
        GenerationParams,
        GenerationPreset,
        ImageInputMode,
        LoraSpec,
        ModelSourceKind,
        PromptPreset,
        SdSampler,
    )
except ImportError:  # installed layout (_chainner_addons/*)
    from _chainner_addons.generative_core.core.types import (
        BackendMode,
        DetailScalePreset,
        DiffSynthPrecision,
        DiffusionModelSpec,
        GenerationParams,
        GenerationPreset,
        ImageInputMode,
        LoraSpec,
        ModelSourceKind,
        PromptPreset,
        SdSampler,
    )

__all__ = [
    "BackendMode",
    "DetailScalePreset",
    "DiffSynthPrecision",
    "DiffusionModelSpec",
    "GenerationParams",
    "GenerationPreset",
    "ImageInputMode",
    "LoraSpec",
    "ModelSourceKind",
    "PromptPreset",
    "SdSampler",
]
