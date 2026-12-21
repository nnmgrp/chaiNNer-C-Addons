"""Backwards-compatible alias of :mod:`_generative_core.nodes.apply_lora`."""

from __future__ import annotations

import sys

try:  # dev / unit-test layout
    from _generative_core.nodes import apply_lora as _impl
except ImportError:  # installed layout
    from _chainner_addons.generative_core.nodes import apply_lora as _impl

sys.modules[__name__] = _impl
