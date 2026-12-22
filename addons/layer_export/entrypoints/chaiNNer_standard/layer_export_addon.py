"""Drop-in entrypoint for Rift73/chaiNNer-C (v0.3.14+).

Installed into ``packages/chaiNNer_standard/layer_export_addon.py`` by
``install.ps1``. Registers Build Panel Layers and Save PSD / PSB / KRA.
"""

from __future__ import annotations

import _chainner_addons.layer_export.nodes  # noqa: F401
