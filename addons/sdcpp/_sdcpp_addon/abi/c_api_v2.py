"""Strict ``ctypes`` binding for the stable-diffusion.cpp C API v2.

Only the documented v2 ABI (``sd_ctx_create`` / ``sd_opt_set_*``) is supported.
Every call has explicit ``argtypes`` and ``restype``. Handles are opaque
integers/pointers; the wrapper never guesses v1 structure layouts.
"""

from __future__ import annotations

import ctypes
from typing import Sequence

import numpy as np

# sd_status_t
SD_STATUS_OK = 0
SD_STATUS_INVALID_ARGUMENT = 1
SD_STATUS_UNKNOWN_KEY = 2
SD_STATUS_TYPE_MISMATCH = 3
SD_STATUS_OUT_OF_RANGE = 4
SD_STATUS_UNSUPPORTED = 5
SD_STATUS_OUT_OF_MEMORY = 6
SD_STATUS_LOAD_FAILED = 7
SD_STATUS_GENERATION_FAILED = 8
SD_STATUS_BUSY = 9
SD_STATUS_CANCELLED = 10

# sd_tensor_type_t
SD_TENSOR_U8 = 1

# sd_cancel_mode_t
SD_CANCEL_ALL = 0
SD_CANCEL_NEW_LATENTS = 1
SD_CANCEL_RESET = 2

# sd_result_kind_t
SD_RESULT_INVALID = 0
SD_RESULT_IMAGE = 1
SD_RESULT_VIDEO = 2

SD_STATUS_NAMES = {
    SD_STATUS_OK: "OK",
    SD_STATUS_INVALID_ARGUMENT: "INVALID_ARGUMENT",
    SD_STATUS_UNKNOWN_KEY: "UNKNOWN_KEY",
    SD_STATUS_TYPE_MISMATCH: "TYPE_MISMATCH",
    SD_STATUS_OUT_OF_RANGE: "OUT_OF_RANGE",
    SD_STATUS_UNSUPPORTED: "UNSUPPORTED",
    SD_STATUS_OUT_OF_MEMORY: "OUT_OF_MEMORY",
    SD_STATUS_LOAD_FAILED: "LOAD_FAILED",
    SD_STATUS_GENERATION_FAILED: "GENERATION_FAILED",
    SD_STATUS_BUSY: "BUSY",
    SD_STATUS_CANCELLED: "CANCELLED",
}


class SdCppError(RuntimeError):
    """A non-OK ``sd_status_t`` returned by the C API."""

    def __init__(self, status: int, error_text: str = "") -> None:
        self.status = int(status)
        self.error_text = error_text
        name = SD_STATUS_NAMES.get(self.status, "UNKNOWN")
        super().__init__(f"sd.cpp error ({name}={self.status}): {error_text}")


class SdCppAbiError(RuntimeError):
    """The loaded library is not a compatible C API v2 build."""


class SdLoraT(ctypes.Structure):
    _fields_ = [
        ("is_high_noise", ctypes.c_bool),
        ("multiplier", ctypes.c_float),
        ("path", ctypes.c_char_p),
    ]


class SdGenerationProgressT(ctypes.Structure):
    _fields_ = [
        ("stage", ctypes.c_char_p),
        ("detail", ctypes.c_char_p),
        ("unit", ctypes.c_char_p),
        ("sample_pass", ctypes.c_int),
        ("completed", ctypes.c_int64),
        ("total", ctypes.c_int64),
    ]


ProgressCallback = ctypes.CFUNCTYPE(
    None, ctypes.POINTER(SdGenerationProgressT), ctypes.c_void_p
)
LogCallback = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)

# name -> (argtypes, restype)
SIGNATURES: dict[str, tuple[tuple[object, ...], object]] = {
    "sd_get_last_error": ((), ctypes.c_char_p),
    "sd_commit": ((), ctypes.c_char_p),
    "sd_version": ((), ctypes.c_char_p),
    "sd_list_devices": ((ctypes.c_char_p, ctypes.c_size_t), ctypes.c_size_t),
    "sd_ctx_opt_create": ((), ctypes.c_void_p),
    "sd_img_gen_opt_create": ((), ctypes.c_void_p),
    "sd_opt_free": ((ctypes.c_void_p,), None),
    "sd_opt_set_bool": (
        (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool),
        ctypes.c_int,
    ),
    "sd_opt_set_int": (
        (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64),
        ctypes.c_int,
    ),
    "sd_opt_set_float": (
        (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double),
        ctypes.c_int,
    ),
    "sd_opt_set_string": (
        (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p),
        ctypes.c_int,
    ),
    "sd_opt_set_tensor": (
        (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p),
        ctypes.c_int,
    ),
    "sd_opt_set_loras": (
        (
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(SdLoraT),
            ctypes.c_size_t,
        ),
        ctypes.c_int,
    ),
    "sd_tensor_create": (
        (
            ctypes.c_int32,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ),
        ctypes.c_void_p,
    ),
    "sd_tensor_free": ((ctypes.c_void_p,), None),
    "sd_tensor_type": ((ctypes.c_void_p,), ctypes.c_int32),
    "sd_tensor_rank": ((ctypes.c_void_p,), ctypes.c_size_t),
    "sd_tensor_dim": ((ctypes.c_void_p, ctypes.c_size_t), ctypes.c_int64),
    "sd_tensor_byte_size": ((ctypes.c_void_p,), ctypes.c_size_t),
    "sd_tensor_data": ((ctypes.c_void_p,), ctypes.c_void_p),
    "sd_ctx_create": ((ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), ctypes.c_int),
    "sd_ctx_free": ((ctypes.c_void_p,), None),
    "sd_ctx_supports_image_generation": ((ctypes.c_void_p,), ctypes.c_bool),
    "sd_get_model_version_name": ((ctypes.c_void_p,), ctypes.c_char_p),
    "sd_generate_image": (
        (ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
        ctypes.c_int,
    ),
    "sd_cancel_generation": ((ctypes.c_void_p, ctypes.c_int), None),
    "sd_set_generation_progress_callback": (
        (ctypes.c_void_p, ProgressCallback, ctypes.c_void_p),
        None,
    ),
    "sd_set_log_callback": ((LogCallback, ctypes.c_void_p), None),
    "sd_result_get_kind": ((ctypes.c_void_p,), ctypes.c_int),
    "sd_result_get_image_count": ((ctypes.c_void_p,), ctypes.c_size_t),
    "sd_result_get_image": (
        (ctypes.c_void_p, ctypes.c_size_t),
        ctypes.c_void_p,
    ),
    "sd_result_free": ((ctypes.c_void_p,), None),
}

# Optional C API v2 symbols added in newer stable-diffusion.cpp builds (for
# example ``sd_opt_set_tensors`` used by ``ref_images`` on Qwen-Image-2.1).
OPTIONAL_SIGNATURES: dict[str, tuple[tuple[object, ...], object]] = {
    "sd_opt_set_tensors": (
        (
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ),
        ctypes.c_int,
    ),
}

REQUIRED_V2_SYMBOLS = ("sd_ctx_create", "sd_opt_set_loras")

V1_ABI_ERROR = (
    "Обнаружена старая stable-diffusion.dll (C API v1 с new_sd_ctx). "
    "Для безопасной работы без падений памяти требуется сборка "
    "stable-diffusion.cpp с C API v2 (sd_ctx_create / sd_opt_set_*)."
)

MISSING_V2_ERROR = (
    "Загруженная stable-diffusion.dll не экспортирует обязательные символы "
    "C API v2 (sd_ctx_create / sd_opt_set_loras). Пересоберите "
    "stable-diffusion.cpp по актуальному include/stable-diffusion.h."
)


def has_symbol(lib: object, name: str) -> bool:
    """Whether the loaded library exposes ``name`` (ctypes resolves lazily)."""

    try:
        getattr(lib, name)
    except (AttributeError, OSError):
        return False
    return True


def validate_v2_library(lib: object) -> None:
    """Reject an old v1 build before any structure is interpreted."""

    missing = [name for name in REQUIRED_V2_SYMBOLS if not has_symbol(lib, name)]
    if not missing:
        return

    v1_symbols = ("new_sd_ctx", "sd_ctx_params_init", "free_sd_ctx")
    if any(has_symbol(lib, name) for name in v1_symbols):
        raise SdCppAbiError(V1_ABI_ERROR)
    raise SdCppAbiError(
        f"{MISSING_V2_ERROR} Отсутствуют символы: {', '.join(missing)}."
    )


def bind_v2(lib: object) -> None:
    """Set the strict ``argtypes``/``restype`` of every required v2 function."""

    validate_v2_library(lib)
    for name, (argtypes, restype) in SIGNATURES.items():
        function = getattr(lib, name)
        function.argtypes = argtypes  # type: ignore[attr-defined]
        function.restype = restype  # type: ignore[attr-defined]
    for name, (argtypes, restype) in OPTIONAL_SIGNATURES.items():
        if has_symbol(lib, name):
            function = getattr(lib, name)
            function.argtypes = argtypes  # type: ignore[attr-defined]
            function.restype = restype  # type: ignore[attr-defined]


def _encode(value: str) -> bytes:
    return value.encode("utf-8")


def _decode(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


class CApiV2:
    """Thin, ownership-aware wrapper around a bound v2 library."""

    def __init__(self, lib: object, *, bind: bool = True) -> None:
        if bind:
            bind_v2(lib)
        self.lib = lib

    # ------------------------------------------------------------------ errors

    def last_error(self) -> str:
        return _decode(self.lib.sd_get_last_error())  # type: ignore[attr-defined]

    def check(self, status: int) -> None:
        status = int(status)
        if status != SD_STATUS_OK:
            raise SdCppError(status, self.last_error())

    def _require(self, handle: object, what: str) -> int:
        if not handle:
            raise SdCppError(SD_STATUS_OUT_OF_MEMORY, f"{what} returned NULL")
        return int(handle)  # type: ignore[arg-type]

    # --------------------------------------------------------------- diagnostics

    def version(self) -> str:
        return _decode(self.lib.sd_version())  # type: ignore[attr-defined]

    def commit(self) -> str:
        return _decode(self.lib.sd_commit())  # type: ignore[attr-defined]

    def list_devices(self) -> list[str]:
        size = int(self.lib.sd_list_devices(None, 0))  # type: ignore[attr-defined]
        if size == 0:
            return []
        buffer = ctypes.create_string_buffer(size + 1)
        self.lib.sd_list_devices(buffer, size + 1)  # type: ignore[attr-defined]
        return [
            line
            for line in buffer.value.decode("utf-8", errors="replace").splitlines()
            if line.strip()
        ]

    # ------------------------------------------------------------------ options

    def create_ctx_opt(self) -> int:
        handle = self.lib.sd_ctx_opt_create()  # type: ignore[attr-defined]
        return self._require(handle, "sd_ctx_opt_create")

    def create_img_gen_opt(self) -> int:
        handle = self.lib.sd_img_gen_opt_create()  # type: ignore[attr-defined]
        return self._require(handle, "sd_img_gen_opt_create")

    def free_opt(self, opt: object) -> None:
        if opt:
            self.lib.sd_opt_free(opt)  # type: ignore[attr-defined]

    def try_set_bool(self, opt: object, key: str, value: bool) -> int:
        return int(
            self.lib.sd_opt_set_bool(opt, _encode(key), bool(value))  # type: ignore[attr-defined]
        )

    def try_set_int(self, opt: object, key: str, value: int) -> int:
        return int(
            self.lib.sd_opt_set_int(opt, _encode(key), int(value))  # type: ignore[attr-defined]
        )

    def try_set_float(self, opt: object, key: str, value: float) -> int:
        return int(
            self.lib.sd_opt_set_float(opt, _encode(key), float(value))  # type: ignore[attr-defined]
        )

    def try_set_string(self, opt: object, key: str, value: str) -> int:
        return int(
            self.lib.sd_opt_set_string(  # type: ignore[attr-defined]
                opt, _encode(key), _encode(value)
            )
        )

    def try_set_tensor(self, opt: object, key: str, tensor: object) -> int:
        return int(
            self.lib.sd_opt_set_tensor(opt, _encode(key), tensor)  # type: ignore[attr-defined]
        )

    def has_set_tensors(self) -> bool:
        return has_symbol(self.lib, "sd_opt_set_tensors")

    def try_set_tensors(
        self,
        opt: object,
        key: str,
        tensors: Sequence[int],
    ) -> int:
        if not self.has_set_tensors():
            raise SdCppAbiError(
                "Загруженная stable-diffusion.dll не экспортирует sd_opt_set_tensors "
                "(требуется для ref_images / Qwen-Image-2.1). Обновите сборку "
                "stable-diffusion.cpp по актуальному include/stable-diffusion.h."
            )
        array_type = ctypes.c_void_p * max(len(tensors), 1)
        array = array_type(*tensors) if tensors else array_type()
        return int(
            self.lib.sd_opt_set_tensors(  # type: ignore[attr-defined]
                opt, _encode(key), array, len(tensors)
            )
        )

    def try_set_loras(
        self,
        opt: object,
        key: str,
        values: Sequence[SdLoraT],
        count: int | None = None,
    ) -> int:
        array_type = SdLoraT * max(len(values), 1)
        array = array_type(*values) if values else array_type()
        return int(
            self.lib.sd_opt_set_loras(  # type: ignore[attr-defined]
                opt, _encode(key), array, len(values) if count is None else count
            )
        )

    def set_bool(self, opt: object, key: str, value: bool) -> None:
        self.check(self.try_set_bool(opt, key, value))

    def set_int(self, opt: object, key: str, value: int) -> None:
        self.check(self.try_set_int(opt, key, value))

    def set_float(self, opt: object, key: str, value: float) -> None:
        self.check(self.try_set_float(opt, key, value))

    def set_string(self, opt: object, key: str, value: str) -> None:
        self.check(self.try_set_string(opt, key, value))

    def set_tensor(self, opt: object, key: str, tensor: object) -> None:
        self.check(self.try_set_tensor(opt, key, tensor))

    def set_tensors(self, opt: object, key: str, tensors: Sequence[int]) -> None:
        self.check(self.try_set_tensors(opt, key, tensors))

    def set_loras(
        self,
        opt: object,
        key: str,
        values: Sequence[SdLoraT],
        count: int | None = None,
    ) -> None:
        self.check(self.try_set_loras(opt, key, values, count))

    # ----------------------------------------------------------------- tensors

    def tensor_create_u8(self, rgb: np.ndarray) -> int:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected an (H, W, 3) uint8 RGB array, got {rgb.shape}")
        height, width, _ = rgb.shape
        shape = (ctypes.c_int64 * 3)(3, width, height)
        handle = self.lib.sd_tensor_create(  # type: ignore[attr-defined]
            SD_TENSOR_U8,
            3,
            shape,
            rgb.ctypes.data,
            rgb.nbytes,
        )
        return self._require(handle, "sd_tensor_create")

    def tensor_free(self, tensor: object) -> None:
        if tensor:
            self.lib.sd_tensor_free(tensor)  # type: ignore[attr-defined]

    def read_image_tensor(self, tensor: object) -> np.ndarray:
        """Copy an RGB/RGBA U8 ``[C, W, H]`` tensor into ``(H, W, 3)`` uint8."""

        tensor_type = int(self.lib.sd_tensor_type(tensor))  # type: ignore[attr-defined]
        rank = int(self.lib.sd_tensor_rank(tensor))  # type: ignore[attr-defined]
        if tensor_type != SD_TENSOR_U8 or rank != 3:
            raise SdCppError(
                SD_STATUS_TYPE_MISMATCH,
                "expected a U8 rank-3 image tensor, "
                f"got type={tensor_type} rank={rank}",
            )
        channels = int(self.lib.sd_tensor_dim(tensor, 0))  # type: ignore[attr-defined]
        width = int(self.lib.sd_tensor_dim(tensor, 1))  # type: ignore[attr-defined]
        height = int(self.lib.sd_tensor_dim(tensor, 2))  # type: ignore[attr-defined]
        byte_size = int(self.lib.sd_tensor_byte_size(tensor))  # type: ignore[attr-defined]
        if channels not in (3, 4) or width <= 0 or height <= 0:
            raise SdCppError(
                SD_STATUS_TYPE_MISMATCH,
                f"expected [3|4, W, H] with positive dims, got "
                f"[{channels}, {width}, {height}]",
            )
        if byte_size != channels * width * height:
            raise SdCppError(
                SD_STATUS_TYPE_MISMATCH,
                f"expected {channels * width * height} bytes, got {byte_size}",
            )
        pointer = self.lib.sd_tensor_data(tensor)  # type: ignore[attr-defined]
        if not pointer:
            raise SdCppError(SD_STATUS_INVALID_ARGUMENT, "sd_tensor_data returned NULL")
        raw = ctypes.string_at(pointer, byte_size)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, channels))
        return arr[:, :, :3].copy()

    # ---------------------------------------------------------------- contexts

    def ctx_create(self, opt: object) -> int:
        out = ctypes.c_void_p()
        status = self.lib.sd_ctx_create(opt, ctypes.byref(out))  # type: ignore[attr-defined]
        self.check(int(status))
        return self._require(out.value, "sd_ctx_create")

    def ctx_free(self, ctx: object) -> None:
        if ctx:
            self.lib.sd_ctx_free(ctx)  # type: ignore[attr-defined]

    def supports_image_generation(self, ctx: object) -> bool:
        return bool(self.lib.sd_ctx_supports_image_generation(ctx))  # type: ignore[attr-defined]

    def model_version_name(self, ctx: object) -> str:
        return _decode(self.lib.sd_get_model_version_name(ctx))  # type: ignore[attr-defined]

    # -------------------------------------------------------------- generation

    def generate_image(self, ctx: object, opt: object) -> int:
        out = ctypes.c_void_p()
        status = self.lib.sd_generate_image(  # type: ignore[attr-defined]
            ctx, opt, ctypes.byref(out)
        )
        self.check(int(status))
        return self._require(out.value, "sd_generate_image")

    def cancel_generation(self, ctx: object, mode: int = SD_CANCEL_ALL) -> None:
        self.lib.sd_cancel_generation(ctx, int(mode))  # type: ignore[attr-defined]

    def set_generation_progress_callback(
        self, ctx: object, callback: object, user_data: object = None
    ) -> None:
        self.lib.sd_set_generation_progress_callback(  # type: ignore[attr-defined]
            ctx, callback, user_data
        )

    def set_log_callback(self, callback: object, user_data: object = None) -> None:
        self.lib.sd_set_log_callback(callback, user_data)  # type: ignore[attr-defined]

    @staticmethod
    def make_progress_callback(function: object) -> ProgressCallback:
        return ProgressCallback(function)  # type: ignore[arg-type]

    @staticmethod
    def make_log_callback(function: object) -> LogCallback:
        return LogCallback(function)  # type: ignore[arg-type]

    # ----------------------------------------------------------------- results

    def result_kind(self, result: object) -> int:
        return int(self.lib.sd_result_get_kind(result))  # type: ignore[attr-defined]

    def result_image_count(self, result: object) -> int:
        return int(self.lib.sd_result_get_image_count(result))  # type: ignore[attr-defined]

    def result_get_image(self, result: object, index: int = 0) -> int:
        handle = self.lib.sd_result_get_image(result, index)  # type: ignore[attr-defined]
        return self._require(handle, "sd_result_get_image")

    def result_free(self, result: object) -> None:
        if result:
            self.lib.sd_result_free(result)  # type: ignore[attr-defined]
