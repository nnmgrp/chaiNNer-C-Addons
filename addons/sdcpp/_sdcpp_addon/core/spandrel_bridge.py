"""Backwards-compatible re-export of :mod:`_generative_core.core.spandrel_bridge`."""

from __future__ import annotations

try:  # dev / unit-test layout
    from _generative_core.core.spandrel_bridge import (
        ResolvedModelInfo,
        resolve_diffusion_model,
    )
except ImportError:  # installed layout
    from _chainner_addons.generative_core.core.spandrel_bridge import (
        ResolvedModelInfo,
        resolve_diffusion_model,
    )

__all__ = ["ResolvedModelInfo", "resolve_diffusion_model"]
