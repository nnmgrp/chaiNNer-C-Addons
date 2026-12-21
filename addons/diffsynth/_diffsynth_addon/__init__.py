"""DiffSynth-Studio engine addon (zero-pip, vendored into ``_vendor``).

This addon registers no nodes of its own — the shared ``generative_core`` package
owns the ``chainner:sdcpp:*`` nodes and routes to this engine when the vendored
``diffsynth`` package is present. Importing this package is side-effect free with
respect to ``sys.path``; :func:`vendor_loader.activate` appends ``_vendor`` only
when a DiffSynth run actually starts.
"""

from __future__ import annotations

from . import vendor_loader

__all__ = ["vendor_loader"]
