"""Locate and activate the vendored DiffSynth-Studio package (zero-pip).

The installer unpacks DiffSynth-Studio (and its pinned wheels) directly into
``<AddonDestDir>/_vendor`` — the embedded Python ``site-packages`` is never
touched. At run time we append that folder to the *end* of :data:`sys.path` so
the host's own packages always win over anything vendored here.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
_DIFFSYNTH_PKG = _VENDOR_DIR / "diffsynth"


def vendor_dir() -> Path:
    """The ``_vendor`` directory that holds DiffSynth + pinned wheels."""

    return _VENDOR_DIR


def _package_available() -> bool:
    if not (_DIFFSYNTH_PKG / "__init__.py").is_file():
        return False
    try:
        return importlib.util.find_spec("diffsynth") is not None
    except (ImportError, ValueError):
        return False


def activate() -> bool:
    """Append ``_vendor`` to the end of ``sys.path`` (never ``insert(0, ...)``)."""

    vendor_str = str(_VENDOR_DIR)
    if _VENDOR_DIR.is_dir() and vendor_str not in sys.path:
        sys.path.append(vendor_str)
    return _package_available()


def has_diffsynth() -> bool:
    """Whether the vendored ``diffsynth`` package is present and importable.

    Returns ``False`` cleanly (never raising) when ``_vendor/diffsynth`` or the
    package itself is missing, so chaiNNer-C startup is never broken by an
    uninstalled DiffSynth engine.
    """

    if not (_DIFFSYNTH_PKG / "__init__.py").is_file():
        return False
    return activate()


__all__ = ["activate", "has_diffsynth", "vendor_dir"]
