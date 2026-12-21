"""SD.cpp inference runner: options, tiling, progress and cancellation."""

from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from api import NodeContext
from sanic.log import logger

from ..abi.c_api_v2 import (
    SD_CANCEL_ALL,
    SD_RESULT_IMAGE,
    SD_STATUS_CANCELLED,
    SD_STATUS_GENERATION_FAILED,
    SD_STATUS_OK,
    SD_STATUS_UNKNOWN_KEY,
    SD_STATUS_UNSUPPORTED,
    CApiV2,
    SdCppError,
    SdGenerationProgressT,
)
from ..abi.loader import get_api
from .cache import (
    CachedSdContext,
    empty_cuda_cache,
    lease_sd_context,
    pytorch_settings,
    release_pytorch_pipeline,
    sd_context_key,
)
from .lora import build_sd_loras, validate_lora_stack
from .types import (
    DetailScalePreset,
    DiffusionModelSpec,
    GenerationParams,
    ImageInputMode,
)

_FALLBACK_UNKNOWN_STATUSES = (SD_STATUS_UNKNOWN_KEY, SD_STATUS_UNSUPPORTED)
DETAILSCALE_ENV_VAR = "CHAINNER_SDCPP_DETAILSCALE_DIR"
RUN_ONCE_ENV_VAR = "CHAINNER_SDCPP_RUN_ONCE"
MAX_VRAM_ENV_VAR = "CHAINNER_SDCPP_MAX_VRAM"
MAX_RAM_ENV_VAR = "CHAINNER_SDCPP_MAX_RAM"
_DETAILSCALE_ARCHES = frozenset({"qwen_image_2_1", "qwen_image"})
_DETAILSCALE_PRESET_PAIRS: dict[DetailScalePreset, tuple[str, str]] = {
    DetailScalePreset.SHARP: (
        "detailscale_s90_f16.safetensors",
        "detailscale_s10_f16.safetensors",
    ),
    DetailScalePreset.BALANCED: (
        "detailscale_s50_f16.safetensors",
        "detailscale_s50_f16.safetensors",
    ),
    DetailScalePreset.SOFT: (
        "detailscale_s10_f16.safetensors",
        "detailscale_s90_f16.safetensors",
    ),
}
_DETAILSCALE_COMPLEMENT_NAMES: dict[str, str] = {
    "detailscale_s90_f16.safetensors": "detailscale_s10_f16.safetensors",
    "detailscale_s10_f16.safetensors": "detailscale_s90_f16.safetensors",
    "detailscale_s50_f16.safetensors": "detailscale_s50_f16.safetensors",
}

_SPLIT_LLM_ARCHES = frozenset(
    {
        "qwen_image",
        "qwen_image_2_1",
        "moss_image",
        "z_image",
        "flux2",
        "flux_2_klein_9b",
        "flux_2_klein_4b",
        "flux_3_image_klein",
    }
)
_LLM_FILENAME_HINTS = ("qwen", "llama", "gemma", "mistral", "llm")
_REF_IMAGE_ARCHES = frozenset({"qwen_image", "qwen_image_2_1"})


@lru_cache(maxsize=4)
def _warn_missing_mmproj(architecture: str) -> None:
    logger.warning(
        "Архитектура `%s` запущена в режиме ref_images без MMProj/Vision Encoder "
        "(llm_vision_path). Для Qwen-Image-2.1-SR / редактирования рекомендуется "
        "положить mmproj*.gguf в папку модели или указать его вручную.",
        architecture,
    )


@dataclass
class _ProgressState:
    base: float = 0.0
    span: float = 1.0
    cancelled: bool = False


@lru_cache(maxsize=2)
def _warn_legacy_keys(keep_clip_on_cpu: bool) -> None:
    logger.warning(
        "This stable-diffusion.cpp build has no `keep_clip_on_cpu` key; "
        "the requested value (%s) was not applied.",
        keep_clip_on_cpu,
    )


@lru_cache(maxsize=4)
def _warn_detailscale_non_qwen(architecture: str) -> None:
    logger.warning(
        "DetailScale-SR пресет предназначен только для `qwen_image_2_1` "
        "(текущая архитектура: `%s`) — параметр пропущен.",
        architecture,
    )


@lru_cache(maxsize=2)
def _warn_detailscale_unsupported() -> None:
    logger.warning(
        "Текущая сборка stable-diffusion.dll не поддерживает ключи "
        "`qwen_detail_scale_path` / `qwen_negative_detail_scale_path`; "
        "пресет DetailScale-SR не применён."
    )


def run_once_enabled() -> bool:
    """Whether upstream should release the model components after every run.

    Upstream's ``run_once`` makes each generation call release every component
    after its last use, so the next call re-reads the weights from disk. That
    is the CLI default (one command, one context) and it is wrong for a
    long-lived chaiNNer context: the model must stay resident between nodes.

    The environment variable exists so the upstream behaviour can be A/B tested
    on a live machine without touching the code.
    """

    raw = os.environ.get(RUN_ONCE_ENV_VAR, "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def memory_budgets() -> tuple[str | None, str | None]:
    """Explicit SD.cpp memory budgets in GiB (``max_vram``, ``max_ram``).

    Upstream leaves both unset (``0``), which makes it size the residency plan
    from the *live* free memory of the machine at the moment the context is
    created. On a busy machine that plan fits neither into VRAM nor into RAM:
    the model manager reports ``RAM graph capacity exceeded ... 0 bytes
    available`` and either fails the generation with ``OUT_OF_MEMORY`` or
    blocks inside the execution engine without returning. Explicit budgets make
    the plan deterministic instead of dependent on what else runs on the box.

    The values are passed to SD.cpp verbatim (GiB per device), e.g.
    ``CHAINNER_SDCPP_MAX_VRAM=6`` and ``CHAINNER_SDCPP_MAX_RAM=10`` were
    verified on an RTX 5060 Ti 16 GB with Qwen-Image-2.1 (DiT 4005 MiB +
    TE 5523 MiB + VAE 644 MiB).
    """

    def _read(name: str) -> str | None:
        raw = os.environ.get(name, "").strip()
        return raw or None

    return _read(MAX_VRAM_ENV_VAR), _read(MAX_RAM_ENV_VAR)


# --------------------------------------------------------------------- pixels


def bgr_float_to_rgb_u8(img: np.ndarray) -> np.ndarray:
    """chaiNNer BGR float32 [0, 1] -> SD.cpp RGB uint8 (H, W, 3)."""

    array = np.asarray(img, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) image, got {array.shape}")
    rgb = array[:, :, ::-1]
    return np.ascontiguousarray(
        np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    )


def rgb_u8_to_bgr_float(rgb: np.ndarray) -> np.ndarray:
    """SD.cpp RGB uint8 (H, W, 3) -> chaiNNer BGR float32 [0, 1]."""

    array = np.asarray(rgb, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got {array.shape}")
    bgr = array.astype(np.float32) / 255.0
    return np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.float32)


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if img.shape[1] == width and img.shape[0] == height:
        return img
    try:
        import cv2
    except ImportError:  # pragma: no cover - chaiNNer ships OpenCV
        ys = np.linspace(0, img.shape[0] - 1, height).astype(np.int64)
        xs = np.linspace(0, img.shape[1] - 1, width).astype(np.int64)
        return np.ascontiguousarray(img[ys][:, xs])
    return np.ascontiguousarray(
        cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    )


def _align(value: int, multiple: int = 16) -> int:
    return max(multiple, ((int(value) + multiple - 1) // multiple) * multiple)


def _blend_window(height: int, width: int) -> np.ndarray:
    """Separable Hann window for feathering overlapping tiles."""

    def taper(length: int) -> np.ndarray:
        if length <= 1:
            return np.ones(length, dtype=np.float32)
        return np.maximum(np.hanning(length).astype(np.float32), 1e-3)

    return np.outer(taper(height), taper(width))[:, :, None]


# -------------------------------------------------------------------- options


def _try_set(api: CApiV2, opt: object, kind: str, key: str, value: object) -> int:
    if kind == "bool":
        return api.try_set_bool(opt, key, bool(value))
    if kind == "int":
        return api.try_set_int(opt, key, int(value))  # type: ignore[arg-type]
    if kind == "float":
        return api.try_set_float(opt, key, float(value))  # type: ignore[arg-type]
    if kind == "string":
        return api.try_set_string(opt, key, str(value))
    raise ValueError(f"unsupported option kind {kind!r}")


def _set_key(api: CApiV2, opt: object, kind: str, key: str, value: object) -> None:
    status = _try_set(api, opt, kind, key, value)
    if status != SD_STATUS_OK:
        raise SdCppError(status, f"key `{key}`: {api.last_error()}")


def _set_with_alias(
    api: CApiV2,
    opt: object,
    kind: str,
    legacy_key: str,
    modern_key: str,
    value: object,
) -> None:
    """Try the TZ key, then the documented modern alias on UNKNOWN_KEY."""

    status = _try_set(api, opt, kind, legacy_key, value)
    if status == SD_STATUS_OK:
        return
    if status in _FALLBACK_UNKNOWN_STATUSES:
        modern_status = _try_set(api, opt, kind, modern_key, value)
        if modern_status == SD_STATUS_OK:
            return
        raise SdCppError(
            modern_status,
            f"keys `{legacy_key}` / `{modern_key}`: {api.last_error()}",
        )
    raise SdCppError(status, f"key `{legacy_key}`: {api.last_error()}")


def _set_ctx_options(api: CApiV2, opt: object, model: DiffusionModelSpec) -> None:
    components_present = any(
        path is not None
        for path in (
            model.vae_path,
            model.clip_l_path,
            model.t5_path,
            model.mmproj_path,
        )
    )
    if components_present:
        _set_key(api, opt, "string", "diffusion_model_path", str(model.resolved_path))
    else:
        _set_key(api, opt, "string", "model_path", str(model.resolved_path))

    if model.vae_path is not None:
        _set_key(api, opt, "string", "vae_path", str(model.vae_path))
    if model.clip_l_path is not None:
        _set_key(api, opt, "string", "clip_l_path", str(model.clip_l_path))
    if model.t5_path is not None:
        architecture = (model.architecture or "").lower()
        t5_name = model.t5_path.name.lower()
        use_llm_key = architecture in _SPLIT_LLM_ARCHES or (
            "t5" not in t5_name and any(hint in t5_name for hint in _LLM_FILENAME_HINTS)
        )
        key = "llm_path" if use_llm_key else "t5xxl_path"
        _set_key(api, opt, "string", key, str(model.t5_path))
    if model.mmproj_path is not None:
        _set_key(api, opt, "string", "llm_vision_path", str(model.mmproj_path))

    _set_key(api, opt, "int", "n_threads", max(1, os.cpu_count() or 4))
    _set_key(api, opt, "bool", "flash_attn", model.flash_attention)

    # Modern DGL/Residency builds (0915ceb+) replace `keep_clip_on_cpu` and
    # simple offload flags with `enable_mmap`, `params_backend` and
    # `disable_prefetch`.
    mmap_status = _try_set(api, opt, "bool", "enable_mmap", True)
    modern_memory_api = mmap_status == SD_STATUS_OK
    if mmap_status not in (SD_STATUS_OK, *_FALLBACK_UNKNOWN_STATUSES):
        raise SdCppError(mmap_status, f"key `enable_mmap`: {api.last_error()}")

    # `run_once` makes upstream release every component after its last use in a
    # generation run, so the *next* run re-reads the weights from disk. A
    # chaiNNer context is long-lived and cached across nodes, therefore the
    # model must stay resident: `run_once` is off unless it is explicitly
    # requested via the environment variable. (The upstream CLI default is `on`,
    # but the CLI runs a single command and never reuses a context, so its
    # default does not apply to a server.)
    run_once = run_once_enabled()
    _set_key(api, opt, "bool", "run_once", run_once)
    logger.info("SD.cpp: run_once=%s (model stays resident between runs)", run_once)

    # Explicit memory budgets. Without them upstream derives the residency plan
    # from the live free memory, and on a busy machine the plan fits nowhere:
    # "RAM graph capacity exceeded ... 0 bytes available" followed either by
    # OUT_OF_MEMORY or by a silent block inside the execution engine.
    max_vram, max_ram = memory_budgets()
    for key, value in (("max_vram", max_vram), ("max_ram", max_ram)):
        if not value:
            continue
        status = _try_set(api, opt, "string", key, value)
        if status not in (SD_STATUS_OK, *_FALLBACK_UNKNOWN_STATUSES):
            raise SdCppError(status, f"key `{key}`: {api.last_error()}")
    if max_vram or max_ram:
        logger.info(
            "SD.cpp: memory budgets max_vram=%s max_ram=%s (GiB)",
            max_vram or "auto",
            max_ram or "auto",
        )

    # The TZ used `vae_tiling` as a context key. Modern builds expose it on
    # image/video options, so this attempt is best-effort; the real assignment
    # happens on `sd_img_gen_opt_t` in `_set_vae_tiling_on_image`.
    tiling_status = _try_set(api, opt, "bool", "vae_tiling", model.vae_tiling)
    if tiling_status not in (SD_STATUS_OK, *_FALLBACK_UNKNOWN_STATUSES):
        raise SdCppError(tiling_status, f"key `vae_tiling`: {api.last_error()}")

    if model.offload_params_to_cpu:
        _set_key(api, opt, "bool", "eager_load", False)
        prefetch_status = _try_set(api, opt, "bool", "disable_prefetch", True)
        if prefetch_status not in (SD_STATUS_OK, *_FALLBACK_UNKNOWN_STATUSES):
            raise SdCppError(
                prefetch_status, f"key `disable_prefetch`: {api.last_error()}"
            )
        # Same mapping as upstream's `--offload-params-to-cpu`: keep the
        # parameters in RAM (`*=cpu`) instead of pinning them to the GPU. A
        # non-empty `params_backend` disables upstream's `auto_fit`, which is
        # what we want here because the placement is explicit.
        pb_status = _try_set(api, opt, "string", "params_backend", "*=cpu")
        if pb_status not in (SD_STATUS_OK, *_FALLBACK_UNKNOWN_STATUSES):
            raise SdCppError(pb_status, f"key `params_backend`: {api.last_error()}")

    if not modern_memory_api:
        keep_status = _try_set(
            api, opt, "bool", "keep_clip_on_cpu", model.keep_clip_on_cpu
        )
        if keep_status in _FALLBACK_UNKNOWN_STATUSES:
            _warn_legacy_keys(model.keep_clip_on_cpu)
        elif keep_status != SD_STATUS_OK:
            raise SdCppError(keep_status, f"key `keep_clip_on_cpu`: {api.last_error()}")


def _set_vae_tiling_on_image(api: CApiV2, opt: object, enabled: bool) -> None:
    """Assign the documented image-option key; tolerate older builds."""

    status = _try_set(api, opt, "bool", "vae_tiling.enabled", enabled)
    if status not in (SD_STATUS_OK, SD_STATUS_UNKNOWN_KEY):
        raise SdCppError(status, f"key `vae_tiling.enabled`: {api.last_error()}")


def _detail_scale_search_dirs(model: DiffusionModelSpec) -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get(DETAILSCALE_ENV_VAR)
    if env_dir:
        dirs.append(Path(env_dir))

    package_root = Path(__file__).resolve().parents[1]
    project_root = Path(__file__).resolve().parents[2]
    dirs.extend(
        [
            package_root / "presets" / "detailscale",
            package_root / "presets",
            project_root / "presets" / "detailscale",
            project_root / "presets",
        ]
    )
    for lora in model.active_loras:
        parent = lora.path.parent
        dirs.extend([parent, parent / "presets", parent / "detailscale"])

    model_dir = model.display_dir
    dirs.extend([model_dir, model_dir / "presets", model_dir / "detailscale"])

    unique: list[Path] = []
    seen: set[str] = set()
    for folder in dirs:
        key = str(folder).lower()
        if key not in seen:
            seen.add(key)
            unique.append(folder)
    return unique


def _find_detail_scale_file(
    filename: str,
    model: DiffusionModelSpec,
    *,
    preferred_dir: Path | None = None,
) -> Path | None:
    search_dirs: list[Path] = []
    if preferred_dir is not None:
        search_dirs.append(preferred_dir)
    search_dirs.extend(_detail_scale_search_dirs(model))
    for folder in search_dirs:
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    return None


def resolve_detail_scale_paths(
    model: DiffusionModelSpec,
    params: GenerationParams,
) -> tuple[Path | None, Path | None]:
    """Resolve (positive, negative) DetailScale-SR KV preset files for Qwen 2.1."""

    preset = DetailScalePreset(params.detail_scale_preset)
    if preset == DetailScalePreset.OFF and params.detail_scale_path is None:
        return None, None

    architecture = (model.architecture or "").lower()
    if architecture and architecture not in _DETAILSCALE_ARCHES:
        _warn_detailscale_non_qwen(architecture)
        return None, None

    needs_negative = float(params.cfg_scale) > 1.0

    if preset == DetailScalePreset.CUSTOM or (
        preset == DetailScalePreset.OFF and params.detail_scale_path is not None
    ):
        pos_path = params.detail_scale_path
        if pos_path is None:
            logger.warning(
                "Выбран режим DetailScale Custom, но файл позитивного пресета "
                "не указан — генерация пойдёт без DetailScale."
            )
            return None, None
        if not pos_path.is_file():
            raise FileNotFoundError(
                f"Файл пресета DetailScale-SR не найден: {pos_path}"
            )
        neg_path: Path | None = None
        if needs_negative:
            if params.negative_detail_scale_path is not None:
                if not params.negative_detail_scale_path.is_file():
                    raise FileNotFoundError(
                        "Файл негативного пресета DetailScale-SR не найден: "
                        f"{params.negative_detail_scale_path}"
                    )
                neg_path = params.negative_detail_scale_path
            else:
                comp_name = _DETAILSCALE_COMPLEMENT_NAMES.get(pos_path.name.lower())
                if comp_name:
                    candidate = pos_path.parent / comp_name
                    if candidate.is_file():
                        neg_path = candidate
        return pos_path, neg_path

    pos_name, neg_name = _DETAILSCALE_PRESET_PAIRS[preset]
    pos_path = _find_detail_scale_file(pos_name, model)
    if pos_path is None:
        default_dir = Path(__file__).resolve().parents[1] / "presets" / "detailscale"
        raise FileNotFoundError(
            f"Пресет DetailScale-SR `{pos_name}` не найден. "
            f"Положите `detailscale_s10/s50/s90_f16.safetensors` в `{default_dir}` "
            f"или задайте переменную `{DETAILSCALE_ENV_VAR}`."
        )

    neg_path = None
    if needs_negative:
        neg_path = _find_detail_scale_file(
            neg_name, model, preferred_dir=pos_path.parent
        )
        if neg_path is None:
            logger.warning(
                "Комплементарный негативный пресет DetailScale-SR `%s` не найден "
                "(CFG=%.2f); негативная ветка пойдёт без шаблона.",
                neg_name,
                params.cfg_scale,
            )
    return pos_path, neg_path


def _set_detail_scale_on_image(
    api: CApiV2,
    opt: object,
    pos_path: Path | None,
    neg_path: Path | None,
) -> None:
    """Pass DetailScale-SR preset paths to sd.cpp v2; tolerate older DLLs."""

    if pos_path is not None:
        status = _try_set(api, opt, "string", "qwen_detail_scale_path", str(pos_path))
        if status in _FALLBACK_UNKNOWN_STATUSES:
            _warn_detailscale_unsupported()
            return
        if status != SD_STATUS_OK:
            raise SdCppError(
                status, f"key `qwen_detail_scale_path`: {api.last_error()}"
            )

    if neg_path is not None:
        status = _try_set(
            api, opt, "string", "qwen_negative_detail_scale_path", str(neg_path)
        )
        if status in _FALLBACK_UNKNOWN_STATUSES:
            _warn_detailscale_unsupported()
            return
        if status != SD_STATUS_OK:
            raise SdCppError(
                status,
                f"key `qwen_negative_detail_scale_path`: {api.last_error()}",
            )


def _resolve_image_input_mode(
    model: DiffusionModelSpec, params: GenerationParams
) -> ImageInputMode:
    if params.input_mode != ImageInputMode.AUTO:
        return params.input_mode
    card_mode = (model.card_input_mode or "").lower()
    if card_mode in ("ref_images", "ref_image"):
        return ImageInputMode.REF_IMAGE
    if card_mode == "init_image":
        return ImageInputMode.INIT_IMAGE
    architecture = (model.architecture or "").lower()
    if architecture in _REF_IMAGE_ARCHES:
        return ImageInputMode.REF_IMAGE
    return ImageInputMode.INIT_IMAGE


def _set_image_options(
    api: CApiV2,
    opt: object,
    params: GenerationParams,
    width: int,
    height: int,
    *,
    input_mode: ImageInputMode = ImageInputMode.INIT_IMAGE,
) -> None:
    _set_key(api, opt, "string", "prompt", params.prompt)
    _set_key(api, opt, "string", "negative_prompt", params.negative_prompt)
    _set_key(api, opt, "int", "width", width)
    _set_key(api, opt, "int", "height", height)
    seed = int(params.seed)
    _set_key(api, opt, "int", "seed", seed if seed >= 0 else -1)
    _set_key(api, opt, "int", "sample.steps", max(1, int(params.steps)))
    _set_with_alias(
        api,
        opt,
        "float",
        "sample.cfg_scale",
        "sample.guidance.txt_cfg",
        float(params.cfg_scale),
    )
    _set_key(api, opt, "string", "sample.method", params.sampler.value)
    if input_mode == ImageInputMode.INIT_IMAGE:
        _set_key(
            api, opt, "float", "strength", min(1.0, max(0.0, params.denoise_strength))
        )


def _set_loras(api: CApiV2, opt: object, model: DiffusionModelSpec) -> list[bytes]:
    active = validate_lora_stack(model.loras)
    if not active:
        return []
    records, buffers = build_sd_loras(active)
    api.set_loras(opt, "loras", records, len(records))
    return buffers


# -------------------------------------------------------------------- context


def _create_cached_context(api: CApiV2, model: DiffusionModelSpec) -> CachedSdContext:
    empty_cuda_cache()
    opt = api.create_ctx_opt()
    try:
        _set_ctx_options(api, opt, model)
        handle = api.ctx_create(opt)
    finally:
        api.free_opt(opt)
    return CachedSdContext(api=api, handle=handle)


def _install_progress(
    api: CApiV2,
    cached: CachedSdContext,
    context: NodeContext,
    state: _ProgressState,
) -> object:
    def handler(progress_ptr: Any, _user_data: Any) -> None:
        try:
            if progress_ptr:
                progress = ctypes.cast(
                    progress_ptr, ctypes.POINTER(SdGenerationProgressT)
                ).contents
                total = int(progress.total)
                completed = int(progress.completed)
                fraction = (
                    state.base
                    if total <= 0
                    else state.base + state.span * (completed / total)
                )
                context.set_progress(min(1.0, max(0.0, fraction)))
        except BaseException:
            # A C callback must never let a Python exception escape.
            pass

        try:
            if context.aborted and not state.cancelled:
                state.cancelled = True
                api.cancel_generation(cached.handle, SD_CANCEL_ALL)
        except BaseException:
            pass

    callback = api.make_progress_callback(handler)
    api.set_generation_progress_callback(cached.handle, callback, None)
    cached.callbacks.append(callback)
    return callback


def _remove_progress(api: CApiV2, cached: CachedSdContext, callback: object) -> None:
    try:
        api.set_generation_progress_callback(cached.handle, None, None)
    except BaseException:
        pass
    try:
        cached.callbacks.remove(callback)
    except ValueError:
        pass


# ---------------------------------------------------------------- single tile


def _generate_tile(
    api: CApiV2,
    cached: CachedSdContext,
    model: DiffusionModelSpec,
    context: NodeContext,
    state: _ProgressState,
    crop_bgr: np.ndarray,
    gen_width: int,
    gen_height: int,
    out_width: int,
    out_height: int,
    params: GenerationParams,
    *,
    detail_pos: Path | None = None,
    detail_neg: Path | None = None,
) -> np.ndarray:
    input_mode = _resolve_image_input_mode(model, params)
    if input_mode == ImageInputMode.REF_IMAGE:
        architecture = (model.architecture or "").lower()
        if architecture in _REF_IMAGE_ARCHES and model.mmproj_path is None:
            _warn_missing_mmproj(architecture)
        input_rgb = bgr_float_to_rgb_u8(crop_bgr)
    else:
        init_bgr = _resize(crop_bgr, gen_width, gen_height)
        input_rgb = bgr_float_to_rgb_u8(init_bgr)

    opt = api.create_img_gen_opt()
    init_tensor = 0
    result = 0
    try:
        _set_image_options(
            api, opt, params, gen_width, gen_height, input_mode=input_mode
        )
        _set_vae_tiling_on_image(api, opt, model.vae_tiling)
        _set_detail_scale_on_image(api, opt, detail_pos, detail_neg)

        init_tensor = api.tensor_create_u8(input_rgb)
        if input_mode == ImageInputMode.REF_IMAGE:
            api.set_tensors(opt, "ref_images", [init_tensor])
        else:
            api.set_tensor(opt, "init_image", init_tensor)
        api.tensor_free(init_tensor)
        init_tensor = 0

        # The C option stores ``const char*`` paths from these buffers, so keep
        # the Python bytes alive until generation and result copying are done.
        _lora_buffers = _set_loras(api, opt, model)

        try:
            result = api.generate_image(cached.handle, opt)
        except SdCppError as exc:
            if exc.status == SD_STATUS_CANCELLED:
                context.suspend()
            raise

        if state.cancelled:
            context.suspend()

        if api.result_kind(result) != SD_RESULT_IMAGE:
            raise SdCppError(
                api.result_kind(result),
                f"result is not an image (kind={api.result_kind(result)})",
            )
        count = api.result_image_count(result)
        if count < 1:
            raise SdCppError(
                SD_STATUS_GENERATION_FAILED, "sd.cpp returned an empty image batch"
            )
        tensor = api.result_get_image(result, 0)
        rgb = api.read_image_tensor(tensor)
        del _lora_buffers
    finally:
        api.result_free(result)
        api.tensor_free(init_tensor)
        api.free_opt(opt)

    bgr = rgb_u8_to_bgr_float(rgb)
    return _resize(bgr, out_width, out_height)


def _tile_positions(length: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    if tile <= 0 or tile >= length:
        return [(0, length)]
    step = max(1, tile - overlap)
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return [(start, start + tile) for start in starts]


def run_sdcpp(
    context: NodeContext,
    model: DiffusionModelSpec,
    img: np.ndarray,
    params: GenerationParams,
    *,
    api: CApiV2 | None = None,
) -> np.ndarray:
    """Run img2img / generation and return a BGR float32 image."""

    if model.is_bundle:
        raise ValueError("SD.cpp runner ожидает одиночный файл модели, не бандл.")

    context.suspend()
    api = api or get_api()
    settings, reuse = pytorch_settings(context)
    # SD.cpp and PyTorch share a GPU; release the other engine before loading.
    release_pytorch_pipeline(context.node_id)

    image = np.asarray(img, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) BGR image, got {image.shape}")

    source_height, source_width = image.shape[:2]
    scale = max(1, int(params.scale))
    out_width = source_width * scale
    out_height = source_height * scale

    detail_pos, detail_neg = resolve_detail_scale_paths(model, params)
    if detail_pos is not None:
        logger.info(
            "DetailScale-SR active: pos=%s neg=%s",
            detail_pos.name,
            detail_neg.name if detail_neg is not None else "none",
        )

    key = sd_context_key(model, backend_device_key=str(settings.device))

    def create() -> CachedSdContext:
        return _create_cached_context(api, model)

    output: np.ndarray | None = None
    with lease_sd_context(context, key, create, reuse=reuse) as cached:
        state = _ProgressState()
        callback = _install_progress(api, cached, context, state)
        try:
            tile = int(params.tile_size)
            if tile > 0:
                overlap = min(64, max(16, tile // 8), max(0, tile // 2))
            else:
                overlap = 0
            xs = _tile_positions(source_width, tile, overlap)
            ys = _tile_positions(source_height, tile, overlap)
            total = len(xs) * len(ys)

            accumulator = np.zeros((out_height, out_width, 3), dtype=np.float32)
            weights = np.zeros((out_height, out_width, 1), dtype=np.float32)

            if total > 1:
                logger.info(
                    "SD.cpp: tiled mode: %d tile(s) of %dpx, output %dx%d",
                    total,
                    tile,
                    out_width,
                    out_height,
                )

            done = 0
            for y0, y1 in ys:
                for x0, x1 in xs:
                    context.suspend()
                    state.base = done / total
                    state.span = 1.0 / total

                    crop = image[y0:y1, x0:x1]
                    crop_h = y1 - y0
                    crop_w = x1 - x0
                    gen_w = _align(crop_w * scale)
                    gen_h = _align(crop_h * scale)
                    out_w = crop_w * scale
                    out_h = crop_h * scale

                    tile_started = time.perf_counter()
                    tile_bgr = _generate_tile(
                        api,
                        cached,
                        model,
                        context,
                        state,
                        crop,
                        gen_w,
                        gen_h,
                        out_w,
                        out_h,
                        params,
                        detail_pos=detail_pos,
                        detail_neg=detail_neg,
                    )

                    dst_y = y0 * scale
                    dst_x = x0 * scale
                    window = _blend_window(out_h, out_w)
                    accumulator[dst_y : dst_y + out_h, dst_x : dst_x + out_w] += (
                        tile_bgr * window
                    )
                    weights[dst_y : dst_y + out_h, dst_x : dst_x + out_w] += window
                    done += 1
                    if total > 1:
                        logger.info(
                            "SD.cpp: tile %d/%d done in %.1fs",
                            done,
                            total,
                            time.perf_counter() - tile_started,
                        )

            logger.info(
                "SD.cpp: all %d tile(s) generated, blending the accumulator", total
            )
            context.set_progress(1.0)
            weights = np.maximum(weights, 1e-8)
            output = np.ascontiguousarray(
                np.clip(accumulator / weights, 0.0, 1.0), dtype=np.float32
            )
        finally:
            # Markers around the cleanup: the native callback reset is the last
            # thing that runs after the final tile, so the log tells us exactly
            # where a run got stuck.
            logger.info("SD.cpp: resetting the progress callback")
            _remove_progress(api, cached, callback)
            logger.info("SD.cpp: progress callback reset")

    logger.info("SD.cpp: context lease released, run finished")
    assert output is not None
    return output


__all__ = [
    "RUN_ONCE_ENV_VAR",
    "bgr_float_to_rgb_u8",
    "resolve_detail_scale_paths",
    "rgb_u8_to_bgr_float",
    "run_once_enabled",
    "run_sdcpp",
]
