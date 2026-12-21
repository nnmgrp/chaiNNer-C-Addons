"""Drop-in entrypoint for Rift73/chaiNNer-C (v0.3.14+).

Installed into ``packages/chaiNNer_pytorch/sdcpp_addon.py`` by ``install.ps1``.
chaiNNer's ``api.registry.node_modules()`` imports this file automatically during
package startup without modifying any upstream Rift73 files.

It loads the shared ``generative_core`` package (which registers the
``chainner:sdcpp:*`` nodes) and never fails when the optional SD.cpp or DiffSynth
engine addons are missing — those engines are imported lazily by the nodes and
simply hide their backend option when absent.
"""

from __future__ import annotations

import _chainner_addons.generative_core  # noqa: F401
import _chainner_addons.generative_core.nodes.apply_lora  # noqa: F401
import _chainner_addons.generative_core.nodes.load_model  # noqa: F401
import _chainner_addons.generative_core.nodes.process_image  # noqa: F401

# Optional engine addons: importing them is best-effort. The nodes already
# registered above route to whichever engine is available at run time.
try:  # pragma: no cover - optional engine
    import _chainner_addons.sdcpp  # noqa: F401
except Exception:  # noqa: BLE001
    pass

try:  # pragma: no cover - optional engine
    import _chainner_addons.diffsynth  # noqa: F401
except Exception:  # noqa: BLE001
    pass
