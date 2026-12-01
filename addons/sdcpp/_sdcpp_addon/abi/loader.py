"""Locate, validate and load the stable-diffusion.cpp C API v2 library."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

from sanic.log import logger

from .c_api_v2 import (
    CApiV2,
    LogCallback,
    SdCppAbiError,
    bind_v2,
    validate_v2_library,
)

DLL_NAME = "stable-diffusion.dll"
GGML_DLL_NAME = "ggml.dll"
ENV_VAR = "CHAINNER_SDCPP_DIR"

_PACKAGE_BIN = Path(__file__).resolve().parents[1] / "bin"
_PROJECT_BIN = Path(__file__).resolve().parents[2] / "bin"

# Keep ``os.add_dll_directory`` handles and C callback objects alive for the
# whole process. Dropping them causes WinError 126 or dangling C callbacks.
_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_DLL_DIRS: set[str] = set()
_LOADED_GGML_BACKEND_DIRS: set[str] = set()
_LOG_CALLBACK_REF: LogCallback | None = None


@dataclass(frozen=True)
class Runtime:
    path: Path
    lib: object


_RUNTIME: Runtime | None = None
_HAS_V2: bool | None = None
_PROBE_ERROR: str | None = None


def _candidate_directories() -> list[Path]:
    env_value = os.environ.get(ENV_VAR)
    if env_value:
        return [Path(env_value)]
    return [_PACKAGE_BIN, _PROJECT_BIN]


def _register_dll_dir(directory: Path) -> None:
    if os.name != "nt":
        return
    key = str(directory).lower()
    if key in _REGISTERED_DLL_DIRS or not directory.is_dir():
        return
    try:
        handle = os.add_dll_directory(str(directory))
    except (AttributeError, OSError) as exc:  # pragma: no cover - old Python
        logger.warning("os.add_dll_directory failed for %s: %s", directory, exc)
    else:
        _DLL_DIR_HANDLES.append(handle)
        _REGISTERED_DLL_DIRS.add(key)


def _find_cuda12_runtime_dirs() -> list[Path]:
    """Locate system CUDA 12 bin directories so ggml-cuda.dll loads cleanly."""

    candidates: list[Path] = []
    for env_key, env_val in os.environ.items():
        if not env_val:
            continue
        upper = env_key.upper()
        if upper == "CUDA_PATH" or upper.startswith("CUDA_PATH_V12"):
            candidates.append(Path(env_val) / "bin")
    for part in os.environ.get("PATH", "").split(os.pathsep):
        part = part.strip()
        if part:
            candidates.append(Path(part))

    found: list[Path] = []
    seen: set[str] = set()
    for folder in candidates:
        key = str(folder).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if (folder / "cudart64_12.dll").is_file():
                found.append(folder)
        except OSError:
            continue
    return found


def find_dll_path() -> Path | None:
    """Return the DLL selected by the documented search order.

    When ``CHAINNER_SDCPP_DIR`` is set it is authoritative: a missing DLL there
    raises a configuration error instead of silently falling back elsewhere.
    """

    env_value = os.environ.get(ENV_VAR)
    if env_value:
        candidate = Path(env_value)
        dll = candidate if candidate.suffix.lower() == ".dll" else candidate / DLL_NAME
        if not dll.is_file():
            raise FileNotFoundError(
                f"{ENV_VAR}={env_value!r} задан, но файл {dll} не найден. "
                f"Положите туда {DLL_NAME} и её ggml*.dll или снимите переменную."
            )
        return dll

    for directory in _candidate_directories():
        dll = directory / DLL_NAME
        if dll.is_file():
            return dll
    return None


def _load_library(path: Path) -> object:
    if os.name == "nt":
        _register_dll_dir(path.parent)
        # If this is a CUDA 12 build without bundled cudart64_12.dll, expose
        # the system CUDA 12 Toolkit bin dir (ctypes default winmode ignores PATH).
        if (path.parent / "ggml-cuda.dll").is_file() and not (
            path.parent / "cudart64_12.dll"
        ).is_file():
            for cuda_dir in _find_cuda12_runtime_dirs():
                _register_dll_dir(cuda_dir)
    # stable-diffusion.h is cdecl, so CDLL (not WinDLL). The default winmode keeps
    # LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, which is what makes add_dll_directory work;
    # passing winmode=0 would drop those flags and break ggml*.dll discovery.
    return ctypes.CDLL(str(path))


def _load_ggml_backends(dll_dir: Path) -> None:
    """Explicitly load dynamic ggml-* backend plugins from ``dll_dir``.

    Official ``stable-diffusion.cpp`` releases are built with
    ``GGML_BACKEND_DL=ON``. When loaded from ``python.exe``, ggml's default
    ``ggml_backend_load_all()`` scans the executable directory (``python.exe``)
    instead of ``stable-diffusion.dll``'s folder and finds zero devices unless
    ``ggml_backend_load_all_from_path(dll_dir)`` is invoked.
    """

    key = str(dll_dir).lower()
    if key in _LOADED_GGML_BACKEND_DIRS:
        return
    ggml_path = dll_dir / GGML_DLL_NAME
    if not ggml_path.is_file():
        return
    try:
        ggml = ctypes.CDLL(str(ggml_path))
        load_fn = getattr(ggml, "ggml_backend_load_all_from_path", None)
        if load_fn is None:
            return
        load_fn.argtypes = [ctypes.c_char_p]
        load_fn.restype = None
        load_fn(str(dll_dir).encode("utf-8"))
        _LOADED_GGML_BACKEND_DIRS.add(key)
        logger.info("Loaded dynamic ggml backends from %s", dll_dir)
    except OSError as exc:
        logger.warning("Failed to load dynamic ggml backends from %s: %s", dll_dir, exc)


def _install_log_bridge(lib: object) -> None:
    """Forward sd.cpp warning/error/info diagnostics into chaiNNer's logger."""

    global _LOG_CALLBACK_REF
    set_log = getattr(lib, "sd_set_log_callback", None)
    if set_log is None:
        return

    def _on_sd_log(level: int, text: bytes | None, _user_data: object) -> None:
        try:
            msg = (text or b"").decode("utf-8", errors="replace").strip()
            if not msg:
                return
            if level >= 4:
                logger.error("[sd.cpp] %s", msg)
            elif level == 3:
                logger.warning("[sd.cpp] %s", msg)
            elif level == 2:
                logger.info("[sd.cpp] %s", msg)
        except BaseException:
            pass

    _LOG_CALLBACK_REF = LogCallback(_on_sd_log)
    try:
        set_log(_LOG_CALLBACK_REF, None)
    except BaseException:
        pass


def _bind(path: Path) -> object:
    lib = _load_library(path)
    validate_v2_library(lib)
    bind_v2(lib)
    _load_ggml_backends(path.parent)
    _install_log_bridge(lib)
    return lib


def has_sdcpp_v2(*, refresh: bool = False) -> bool:
    """Whether a usable C API v2 DLL is present.

    Probe failures (no DLL, v1 ABI, missing ggml dependencies) are logged and
    reported as ``False`` so the UI can hide the SD.cpp option. The detailed
    error is raised later by :func:`get_api` when SD.cpp is actually used.
    """

    global _RUNTIME, _HAS_V2, _PROBE_ERROR

    if _HAS_V2 is not None and not refresh:
        return _HAS_V2

    _HAS_V2 = False
    _PROBE_ERROR = None
    try:
        path = find_dll_path()
        if path is None:
            _RUNTIME = None
            _PROBE_ERROR = (
                f"{DLL_NAME} не найдена. Положите DLL в {_PROJECT_BIN} или задайте "
                f"{ENV_VAR}."
            )
            return False
        lib = _bind(path)
    except (SdCppAbiError, OSError) as exc:
        _RUNTIME = None
        _PROBE_ERROR = str(exc)
        logger.warning("SD.cpp C API v2 is unavailable: %s", exc)
        return False

    _RUNTIME = Runtime(path=path, lib=lib)
    _HAS_V2 = True
    logger.info("Loaded stable-diffusion.cpp C API v2 from %s", path)
    return True


def probe_error() -> str | None:
    """The last probe failure, for diagnostics in error messages."""

    return _PROBE_ERROR


def get_api(*, refresh: bool = False) -> CApiV2:
    """Load and bind the v2 API, raising explicit errors on mismatch."""

    global _RUNTIME, _HAS_V2

    if _RUNTIME is not None and not refresh:
        return CApiV2(_RUNTIME.lib, bind=False)

    path = find_dll_path()
    if path is None:
        detail = f" Причина последней проверки: {_PROBE_ERROR}" if _PROBE_ERROR else ""
        raise FileNotFoundError(
            f"{DLL_NAME} (C API v2) не найдена. Положите её и ggml*.dll в "
            f"{_PROJECT_BIN} или задайте {ENV_VAR}.{detail}"
        )

    lib = _bind(path)
    _RUNTIME = Runtime(path=path, lib=lib)
    _HAS_V2 = True
    return CApiV2(lib, bind=False)


def reset_runtime() -> None:
    """Forget the cached library/probe result (used by tests)."""

    global _RUNTIME, _HAS_V2, _PROBE_ERROR
    _RUNTIME = None
    _HAS_V2 = None
    _PROBE_ERROR = None
