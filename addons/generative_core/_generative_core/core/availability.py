"""Runtime capability probes for the optional backends.

These helpers are deliberately self-contained (no import of the ``sdcpp`` or
``diffsynth`` addon packages) so that ``generative_core`` can be imported first
without creating a circular import. Each probe degrades to ``False`` cleanly when
an engine is absent, which lets the UI hide the corresponding backend option and
lets the router raise a clear, actionable error only when a run is attempted.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterable
from pathlib import Path

SDCPP_DLL_NAME = "stable-diffusion.dll"
SDCPP_ENV_VAR = "CHAINNER_SDCPP_DIR"


def _candidate_roots() -> list[Path]:
    """Directories that may hold the installed engine addons.

    Installed layout: the addons are siblings inside the ``_chainner_addons``
    namespace, i.e. ``<root>/sdcpp/core/runner_pytorch.py`` and
    ``<root>/diffsynth/core/runner_diffsynth.py``. Development layout: the
    packages keep their underscore prefix, i.e.
    ``<root>/sdcpp/_sdcpp_addon/core/runner_pytorch.py``. Both are probed so the
    same helpers work for a checkout and for an installed chaiNNer-C.
    """

    return list(Path(__file__).resolve().parents)


def _first_file(candidates: Iterable[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _first_dir(candidates: Iterable[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _iter_candidate_bin_dirs() -> list[Path]:
    """Directories that may contain ``stable-diffusion.dll`` in any layout."""

    dirs: list[Path] = []
    env_value = os.environ.get(SDCPP_ENV_VAR)
    if env_value:
        env_path = Path(env_value)
        dirs.append(env_path.parent if env_path.suffix.lower() == ".dll" else env_path)
        return dirs

    for parent in _candidate_roots():
        dirs.append(parent / "sdcpp" / "bin")
        dirs.append(parent / "_sdcpp_addon" / "bin")
        dirs.append(parent / "bin")
    return dirs


def _probe_sdcpp_dll(dll: Path) -> bool:
    try:
        lib = ctypes.CDLL(str(dll))
    except OSError:
        return False
    # C API v2 exposes ``sd_ctx_create``; the legacy v1 ABI used ``new_sd_ctx``.
    return hasattr(lib, "sd_ctx_create")


def detect_sdcpp(*, refresh: bool = False) -> bool:
    """Whether a usable stable-diffusion.cpp C API v2 DLL is present."""

    for directory in _iter_candidate_bin_dirs():
        dll = directory / SDCPP_DLL_NAME
        try:
            if dll.is_file() and _probe_sdcpp_dll(dll):
                return True
        except OSError:
            continue
    return False


def sdcpp_probe_error() -> str | None:
    """A human-readable reason SD.cpp is unavailable (for error messages)."""

    env_value = os.environ.get(SDCPP_ENV_VAR)
    if env_value:
        return (
            f"{SDCPP_ENV_VAR}={env_value!r} задан, но usable {SDCPP_DLL_NAME} "
            "с C API v2 там не найден."
        )
    return (
        f"{SDCPP_DLL_NAME} с C API v2 не найдена. Установите аддон SD.cpp "
        f"(DLL) или задайте {SDCPP_ENV_VAR}."
    )


def _pytorch_runner_candidates(root: Path) -> list[Path]:
    """Every place the PyTorch/Kandinsky runner may live under ``root``."""

    return [
        root / "sdcpp" / "core" / "runner_pytorch.py",
        root / "sdcpp" / "_sdcpp_addon" / "core" / "runner_pytorch.py",
        root / "_sdcpp_addon" / "core" / "runner_pytorch.py",
    ]


def _diffsynth_runner_candidates(root: Path) -> list[Path]:
    """Every place the DiffSynth runner may live under ``root``."""

    return [
        root / "diffsynth" / "core" / "runner_diffsynth.py",
        root / "diffsynth" / "_diffsynth_addon" / "core" / "runner_diffsynth.py",
        root / "_diffsynth_addon" / "core" / "runner_diffsynth.py",
    ]


def _diffsynth_vendor_candidates(root: Path) -> list[Path]:
    """Every place the vendored ``diffsynth`` package may live under ``root``."""

    return [
        root / "diffsynth" / "_vendor" / "diffsynth",
        root / "_diffsynth_addon" / "_vendor" / "diffsynth",
    ]


def _diffsynth_runner_present() -> bool:
    for root in _candidate_roots():
        if _first_file(_diffsynth_runner_candidates(root)) is not None:
            return True
    return False


def _diffsynth_vendor_dir() -> Path | None:
    for root in _candidate_roots():
        vendor = _first_dir(_diffsynth_vendor_candidates(root))
        if vendor is not None:
            return vendor
    return None


def has_diffsynth(*, refresh: bool = False) -> bool:
    """Whether the vendored DiffSynth-Studio addon and vendor deps are present."""

    if not _diffsynth_runner_present():
        return False
    vendor = _diffsynth_vendor_dir()
    if vendor is None or not (vendor / "__init__.py").is_file():
        return False
    vendor_root = vendor.parent
    return (vendor_root / "peft" / "__init__.py").is_file() or (
        vendor_root / "diffsynth" / "pipelines" / "qwen_image_21.py"
    ).is_file()


def detect_diffsynth(*, refresh: bool = False) -> bool:
    """Alias of :func:`has_diffsynth` used by the node UI."""

    return has_diffsynth(refresh=refresh)


def detect_pytorch() -> bool:
    """Whether the PyTorch Kandinsky runner addon is importable/present."""

    for root in _candidate_roots():
        if _first_file(_pytorch_runner_candidates(root)) is not None:
            return True
    return False


__all__ = [
    "SDCPP_DLL_NAME",
    "SDCPP_ENV_VAR",
    "detect_diffsynth",
    "detect_pytorch",
    "detect_sdcpp",
    "has_diffsynth",
    "sdcpp_probe_error",
]
