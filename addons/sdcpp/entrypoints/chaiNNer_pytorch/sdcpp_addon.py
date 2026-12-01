"""Drop-in entrypoint for Rift73/chaiNNer-C (v0.3.14+).

Installed into ``packages/chaiNNer_pytorch/sdcpp_addon.py`` by ``install.ps1``.
chaiNNer's ``api.registry.node_modules()`` imports this file automatically during
package startup without modifying any upstream Rift73 files.
"""

from __future__ import annotations

import _chainner_addons.sdcpp  # noqa: F401
import _chainner_addons.sdcpp.nodes.apply_lora  # noqa: F401
import _chainner_addons.sdcpp.nodes.load_model  # noqa: F401
import _chainner_addons.sdcpp.nodes.process_image  # noqa: F401
