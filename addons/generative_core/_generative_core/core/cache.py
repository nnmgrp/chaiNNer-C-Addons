"""Shared caches for SD.cpp contexts, PyTorch and DiffSynth pipelines.

All heavyweight objects live in chaiNNer's ``SharedCache`` so that
``/clear-cache/individual`` and chain cleanup work normally. No module-level
``dict`` cache is used. The SD.cpp ``CApiV2`` type is imported lazily (under
``TYPE_CHECKING``) so this module imports cleanly even when the native SD.cpp
addon is not installed.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from api import NodeContext, NodeId
from nodes.impl.pytorch.resource_cache import allow_model_reuse
from nodes.impl.pytorch.utils import safe_cuda_cache_empty
from nodes.impl.tensorrt.cache import SharedCache
from packages.chaiNNer_pytorch.settings import PyTorchSettings, get_settings

from .types import DiffusionModelSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from _sdcpp_addon.abi.c_api_v2 import CApiV2


@dataclass
class CachedSdContext:
    """A live ``sd_ctx_t`` plus the Python callbacks it must keep alive."""

    api: "CApiV2"
    handle: int
    callbacks: list[object] = field(default_factory=list)

    def close(self) -> None:
        try:
            self.api.ctx_free(self.handle)
        finally:
            self.callbacks.clear()
            self.handle = 0


def _close_sd_context(context: CachedSdContext) -> None:
    context.close()


_SD_CONTEXTS: SharedCache[CachedSdContext] = SharedCache(_close_sd_context)


def sd_context_key(
    model: DiffusionModelSpec, backend_device_key: str = "default"
) -> tuple[str, str, str, str, str, tuple[bool, bool, bool, bool], str]:
    """Stable cache key for ``sd_ctx_t``.

    LoRAs are deliberately not part of the key: in C API v2 they are supplied
    through ``sd_img_gen_opt_t`` on every generation, not baked into the context.
    """

    return (
        str(model.resolved_path),
        str(model.vae_path),
        str(model.clip_l_path),
        str(model.t5_path),
        str(model.mmproj_path),
        model.flags_key(),
        backend_device_key,
    )


def _close_direct(context: CachedSdContext) -> None:
    context.close()


@contextmanager
def lease_sd_context(
    context: NodeContext,
    key: Hashable,
    create: Callable[[], CachedSdContext],
    *,
    reuse: bool,
) -> Iterator[CachedSdContext]:
    if not reuse:
        _SD_CONTEXTS.release_node(context.node_id)
        value = create()
        try:
            yield value
        finally:
            _close_direct(value)
        return

    with _SD_CONTEXTS.use(key, context.node_id, create) as value:
        yield value


def release_sd_contexts(node_id: NodeId) -> None:
    _SD_CONTEXTS.release_node(node_id)


def _close_pipeline(pipeline: Any) -> None:
    """Drop heavy model references and flush the CUDA allocator cache."""

    for attr in ("dit", "text_encoder", "controlnet", "transformer", "vae"):
        try:
            delattr(pipeline, attr)
        except AttributeError:
            pass
    components = getattr(pipeline, "components", None)
    if isinstance(components, dict):
        components.clear()
    gc.collect()
    safe_cuda_cache_empty()


# We keep our own pipeline cache instead of importing chaiNNer's Kandinsky cache:
# its module changed between chaiNNer-C builds (lease_models/release_models in
# v0.3.14), and importing it breaks the whole package on those versions.
_PYTORCH_PIPELINES: SharedCache[Any] = SharedCache(_close_pipeline)

# DiffSynth pipelines are cached separately so the engine can stay resident while
# a chain runs, and be released cleanly when either engine is uninstalled.
_DIFFSYNTH_PIPELINES: SharedCache[Any] = SharedCache(_close_pipeline)


def release_pytorch_pipeline(node_id: NodeId) -> None:
    _PYTORCH_PIPELINES.release_node(node_id)


def release_diffsynth_pipeline(node_id: NodeId) -> None:
    _DIFFSYNTH_PIPELINES.release_node(node_id)


@contextmanager
def lease_pytorch_pipeline(
    context: NodeContext,
    key: Hashable,
    create: Callable[[], Any],
    *,
    reuse: bool,
) -> Iterator[Any]:
    """Share the pipeline through ``SharedCache`` or close it after the run."""

    if not reuse:
        _PYTORCH_PIPELINES.release_node(context.node_id)
        pipeline = create()
        try:
            yield pipeline
        finally:
            _close_pipeline(pipeline)
        return

    with _PYTORCH_PIPELINES.use(key, context.node_id, create) as pipeline:
        yield pipeline


@contextmanager
def lease_diffsynth_pipeline(
    context: NodeContext,
    key: Hashable,
    create: Callable[[], Any],
    *,
    reuse: bool,
) -> Iterator[Any]:
    """Share a DiffSynth pipeline through ``SharedCache`` or close it after a run."""

    if not reuse:
        _DIFFSYNTH_PIPELINES.release_node(context.node_id)
        pipeline = create()
        try:
            yield pipeline
        finally:
            _close_pipeline(pipeline)
        return

    with _DIFFSYNTH_PIPELINES.use(key, context.node_id, create) as pipeline:
        yield pipeline


def release_all_caches(node_id: NodeId) -> None:
    _SD_CONTEXTS.release_node(node_id)
    release_pytorch_pipeline(node_id)
    release_diffsynth_pipeline(node_id)


def pytorch_settings(context: NodeContext) -> tuple[PyTorchSettings, bool]:
    """Return PyTorch settings and whether model reuse is allowed."""

    settings = get_settings(context)
    reuse = allow_model_reuse(
        settings.device.type, settings.budget_limit, settings.force_cache_wipe
    )
    return settings, reuse


def empty_cuda_cache() -> None:
    """Free PyTorch's CUDA allocator cache before ggml-CUDA allocates."""

    safe_cuda_cache_empty()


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
