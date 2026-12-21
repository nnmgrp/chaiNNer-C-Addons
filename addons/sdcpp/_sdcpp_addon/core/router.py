"""Backwards-compatible re-export of :mod:`_generative_core.core.router`."""

from __future__ import annotations

try:  # dev / unit-test layout
    from _generative_core.core.router import (
        DIFFSYNTH_SUPPORTED_ARCHES,
        PYTORCH_ONLY_ARCHES,
        PYTORCH_SUPPORTED_ARCHES,
        SDCPP_SUPPORTED_ARCHES,
        choose_backend,
        is_diffsynth_architecture,
        is_pytorch_architecture,
        is_sdcpp_architecture,
        normalize_architecture,
    )
except ImportError:  # installed layout
    from _chainner_addons.generative_core.core.router import (
        DIFFSYNTH_SUPPORTED_ARCHES,
        PYTORCH_ONLY_ARCHES,
        PYTORCH_SUPPORTED_ARCHES,
        SDCPP_SUPPORTED_ARCHES,
        choose_backend,
        is_diffsynth_architecture,
        is_pytorch_architecture,
        is_sdcpp_architecture,
        normalize_architecture,
    )

__all__ = [
    "DIFFSYNTH_SUPPORTED_ARCHES",
    "PYTORCH_ONLY_ARCHES",
    "PYTORCH_SUPPORTED_ARCHES",
    "SDCPP_SUPPORTED_ARCHES",
    "choose_backend",
    "is_diffsynth_architecture",
    "is_pytorch_architecture",
    "is_sdcpp_architecture",
    "normalize_architecture",
]
