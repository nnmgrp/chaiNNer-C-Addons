"""Backwards-compatible entry point for the SD.cpp / PyTorch engine addon.

The canonical package/category registration and node implementations now live in
the shared :mod:`_generative_core` package (so the DiffSynth engine addon can reuse
them). This module simply re-exports that registration and loads the thin
``nodes`` shims, keeping ``import _sdcpp_addon`` working for existing code/tests.
"""

from __future__ import annotations

try:  # dev / unit-test layout
    from _generative_core import DESCRIPTION, category, nodes_group, package
except ImportError:  # installed layout
    from _chainner_addons.generative_core import (
        DESCRIPTION,
        category,
        nodes_group,
        package,
    )

# External packages are not enumerated by the server's package walker, so the
# node modules must register themselves when this package is imported directly.
from . import nodes  # noqa: E402,F401

__all__ = ["DESCRIPTION", "category", "nodes_group", "package", "nodes"]
