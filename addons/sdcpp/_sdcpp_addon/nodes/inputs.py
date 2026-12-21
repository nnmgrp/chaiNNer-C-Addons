"""Backwards-compatible alias of :mod:`_generative_core.nodes.inputs`.

The module object is replaced in :data:`sys.modules` so that
``_sdcpp_addon.nodes.inputs.DiffusionModelInput`` *is* the very same class used
by the canonical node implementations (and by ``isinstance`` checks / tests).
"""

from __future__ import annotations

import sys

try:  # dev / unit-test layout
    from _generative_core.nodes import inputs as _impl
except ImportError:  # installed layout
    from _chainner_addons.generative_core.nodes import inputs as _impl

sys.modules[__name__] = _impl
