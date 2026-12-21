"""Backwards-compatible alias of :mod:`_generative_core.nodes.load_model`."""

from __future__ import annotations

import sys

try:  # dev / unit-test layout
    from _generative_core.nodes import load_model as _impl
except ImportError:  # installed layout
    from _chainner_addons.generative_core.nodes import load_model as _impl

sys.modules[__name__] = _impl
