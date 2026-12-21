"""Backwards-compatible re-export of :mod:`_generative_core.core.cache`."""

from __future__ import annotations

try:  # dev / unit-test layout
    from _generative_core.core.cache import (
        CachedSdContext,
        empty_cuda_cache,
        lease_diffsynth_pipeline,
        lease_pytorch_pipeline,
        lease_sd_context,
        pytorch_settings,
        release_all_caches,
        release_diffsynth_pipeline,
        release_pytorch_pipeline,
        release_sd_contexts,
        sd_context_key,
    )
except ImportError:  # installed layout
    from _chainner_addons.generative_core.core.cache import (
        CachedSdContext,
        empty_cuda_cache,
        lease_diffsynth_pipeline,
        lease_pytorch_pipeline,
        lease_sd_context,
        pytorch_settings,
        release_all_caches,
        release_diffsynth_pipeline,
        release_pytorch_pipeline,
        release_sd_contexts,
        sd_context_key,
    )

__all__ = [
    "CachedSdContext",
    "empty_cuda_cache",
    "lease_diffsynth_pipeline",
    "lease_pytorch_pipeline",
    "lease_sd_context",
    "pytorch_settings",
    "release_all_caches",
    "release_diffsynth_pipeline",
    "release_pytorch_pipeline",
    "release_sd_contexts",
    "sd_context_key",
]
