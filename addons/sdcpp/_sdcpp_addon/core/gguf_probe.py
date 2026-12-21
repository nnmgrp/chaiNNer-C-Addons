"""Backwards-compatible re-export of :mod:`_generative_core.core.gguf_probe`."""

from __future__ import annotations

try:  # dev / unit-test layout
    from _generative_core.core.gguf_probe import (
        GGUF_MAGIC,
        SUPPORTED_VERSIONS,
        GgufError,
        GgufInfo,
        ProbeKind,
        ProbeResult,
        probe_model_path,
        read_gguf_header,
    )
except ImportError:  # installed layout
    from _chainner_addons.generative_core.core.gguf_probe import (
        GGUF_MAGIC,
        SUPPORTED_VERSIONS,
        GgufError,
        GgufInfo,
        ProbeKind,
        ProbeResult,
        probe_model_path,
        read_gguf_header,
    )

__all__ = [
    "GGUF_MAGIC",
    "SUPPORTED_VERSIONS",
    "GgufError",
    "GgufInfo",
    "ProbeKind",
    "ProbeResult",
    "probe_model_path",
    "read_gguf_header",
]
