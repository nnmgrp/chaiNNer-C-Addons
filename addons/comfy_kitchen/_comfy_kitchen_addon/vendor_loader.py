"""Locate and activate the vendored comfy-kitchen package (zero-pip).

The installer unpacks the pinned ``comfy_kitchen`` wheel directly into
``<AddonDestDir>/_vendor`` — the embedded Python ``site-packages`` is never
touched. At run time we append that folder to the *end* of :data:`sys.path` so
the host's own packages always take precedence.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
_PKG_DIR = _VENDOR_DIR / "comfy_kitchen"


def vendor_dir() -> Path:
    """The ``_vendor`` directory holding the unpacked ``comfy-kitchen`` wheel."""

    return _VENDOR_DIR


def _package_available() -> bool:
    if not (_PKG_DIR / "__init__.py").is_file():
        return False
    try:
        return importlib.util.find_spec("comfy_kitchen") is not None
    except (ImportError, ValueError):
        return False


def activate() -> bool:
    """Append ``_vendor`` to the end of ``sys.path`` (never ``insert(0, ...)``)."""

    vendor_str = str(_VENDOR_DIR)
    if _VENDOR_DIR.is_dir() and vendor_str not in sys.path:
        sys.path.append(vendor_str)
    return _package_available()


def has_comfy_kitchen() -> bool:
    """Whether the vendored ``comfy_kitchen`` package is present and importable."""

    if not (_PKG_DIR / "__init__.py").is_file():
        return False
    return activate()


__all__ = ["activate", "has_comfy_kitchen", "vendor_dir"]
