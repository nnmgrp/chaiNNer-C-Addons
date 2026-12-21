"""Backwards-compatible alias of :mod:`_generative_core.nodes.process_image`.

Replacing the module object in :data:`sys.modules` keeps ``run_sdcpp`` /
``has_sdcpp_v2`` monkeypatchable through ``_sdcpp_addon.nodes.process_image`` in
the existing unit tests, because the canonical function reads those names from
the shared module's globals.
"""

from __future__ import annotations

import sys

try:  # dev / unit-test layout
    from _generative_core.nodes import process_image as _impl
except ImportError:  # installed layout
    from _chainner_addons.generative_core.nodes import process_image as _impl

sys.modules[__name__] = _impl
