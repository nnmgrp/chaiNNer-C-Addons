"""DiffSynth-Studio runner (zero-pip, zero-modelscope, RTX 50-series safe).

Loads a local Qwen-Image safetensors model entirely through ``ModelConfig(path=...)``
with ``DIFFSYNTH_SKIP_DOWNLOAD=True`` (no HuggingFace / ModelScope downloads), and
never uses ``float8`` as the *compute* dtype (RTX 5060 Ti / ``sm_120`` safe).
"""

from __future__ import annotations

import gc
import importlib
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
from api import Aborted, NodeContext
from nodes.impl.pytorch.utils import safe_cuda_cache_empty
from PIL import Image
from sanic.log import logger

from .. import vendor_loader

try:  # dev / unit-test layout
    from _generative_core.core.cache import (
        lease_diffsynth_pipeline,
        pytorch_settings,
        release_sd_contexts,
    )
    from _generative_core.core.types import DetailScalePreset, DiffSynthPrecision
except ImportError:  # installed layout
    from _chainner_addons.generative_core.core.cache import (
        lease_diffsynth_pipeline,
        pytorch_settings,
        release_sd_contexts,
    )
    from _chainner_addons.generative_core.core.types import (
        DetailScalePreset,
        DiffSynthPrecision,
    )

# Never reach out to ModelScope / HuggingFace: every model is loaded locally.
os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")

DETAILSCALE_ENV_VAR = "CHAINNER_SDCPP_DETAILSCALE_DIR"
_TEMPLATE_DIR_NAME = "Template-DetailScale"
_TILE_SIZE = 256
_TILE_STRIDE = 192
_ALIGN = 32
_SHARD_RE = re.compile(r"^(?P<stem>.+)-\d{5}-of-\d{5}$", re.IGNORECASE)
_SCALE_IN_NAME_RE = re.compile(r"_s(?P<scale>10|50|90)(?:_|\b)")

_GGUF_ERROR = (
    "Выбран движок DiffSynth, но модель в формате .gguf. DiffSynth-Studio "
    "работает только с локальными safetensors-моделями Qwen-Image."
)


@dataclass(frozen=True)
class ComponentPaths:
    """Local safetensors component paths resolved from the model descriptor."""

    dit: tuple[Path, ...]
    text_encoder: tuple[Path, ...]
    vae: tuple[Path, ...]
    processor: Path


@dataclass(frozen=True)
class Dtypes:
    """Storage / compute dtypes for the DiffSynth pipeline."""

    offload: torch.dtype
    onload: torch.dtype
    preparing: torch.dtype
    computation: torch.dtype


# --------------------------------------------------------------------- helpers


def align32(value: int) -> int:
    """Round ``value`` up to the nearest multiple of 32 (min 32)."""

    return max(_ALIGN, ((int(value) + _ALIGN - 1) // _ALIGN) * _ALIGN)


def compute_dtypes(params: Any) -> Dtypes:
    """Return the dtypes for the requested precision.

    ``computation`` is ALWAYS ``bfloat16`` — even in FP8-storage mode — so an
    ``sm_120`` (RTX 5060 Ti) GPU never invokes ``torch._scaled_mm`` rowwise FP8.
    """

    precision = DiffSynthPrecision(getattr(params, "diffsynth_precision"))
    if precision == DiffSynthPrecision.FP8_STORAGE:
        fp8 = torch.float8_e4m3fn
        dtypes = Dtypes(
            offload=fp8, onload=fp8, preparing=fp8, computation=torch.bfloat16
        )
    else:
        dtypes = Dtypes(
            offload=torch.bfloat16,
            onload=torch.bfloat16,
            preparing=torch.bfloat16,
            computation=torch.bfloat16,
        )

    assert dtypes.computation != torch.float8_e4m3fn, (
        "DiffSynth computation_dtype must never be float8 (sm_120 safety)."
    )
    return dtypes


def auto_vram_limit(
    params: Any, total_gb: float, *, has_template: bool = False
) -> float:
    """Resolve the ``vram_limit`` (GB) against ``mem_get_info`` total/free headroom.

    DiffSynth's ``AutoTorchModule.check_free_vram()`` compares ``vram_limit``
    against ``total_vram - free_vram`` across the whole GPU (including Windows
    WDDM/GUI overhead, activations and any resident ``TemplatePipeline``).
    An explicit ``diffsynth_vram_limit > 0`` wins; otherwise reserve ~4.5 GB
    (or ~5.5 GB when ``Template-DetailScale`` ~1.2 GB is active), giving
    11.5 GB / 10.5 GB on a 16 GB card to avoid WDDM shared-memory swapping.
    """

    requested = float(getattr(params, "diffsynth_vram_limit", 0.0) or 0.0)
    if requested > 0.0:
        return requested
    if total_gb <= 0.0:
        return 0.0
    reserve = 5.5 if has_template else 4.5
    return round(max(4.0, total_gb - reserve), 2)


def _is_lora_path(path: Path) -> bool:
    return "lora" in path.stem.lower()


def _collect_safetensors(folder: Path, patterns: tuple[str, ...]) -> tuple[Path, ...]:
    if not folder.is_dir():
        return ()
    for pattern in patterns:
        matches = tuple(
            sorted(
                p for p in folder.glob(pattern) if p.is_file() and not _is_lora_path(p)
            )
        )
        if matches:
            return matches
    return ()


def _expand_shards(path: Path) -> tuple[Path, ...]:
    match = _SHARD_RE.match(path.stem)
    if match and path.parent.is_dir():
        stem = match.group("stem")
        shards = tuple(
            sorted(
                p
                for p in path.parent.glob(f"{stem}-*-of-*{path.suffix}")
                if p.is_file()
            )
        )
        if shards:
            return shards
    return (path,)


def _resolve_processor(model_dir: Path, model_path: Path) -> Path | None:
    markers = ("tokenizer.json", "preprocessor_config.json", "tokenizer_config.json")
    candidates = [model_dir / "processor", model_dir, model_path.parent]
    for parent in (model_dir, model_path.parent):
        if parent.is_dir():
            candidates.extend(sorted(p for p in parent.iterdir() if p.is_dir()))
    seen: set[str] = set()
    for folder in candidates:
        key = str(folder).lower()
        if key in seen or not folder.is_dir():
            continue
        seen.add(key)
        if any((folder / marker).is_file() for marker in markers):
            return folder
    return None


def resolve_components(model: Any) -> ComponentPaths:
    """Resolve local ``dit`` / ``text_encoder`` / ``vae`` / ``processor`` paths."""

    model_path = Path(model.model_path)
    if model_path.suffix.lower() == ".gguf":
        raise ValueError(_GGUF_ERROR)

    model_dir = (
        Path(model.model_dir) if model.model_dir is not None else model_path.parent
    )
    if not model_dir.is_dir():
        raise ValueError(f"Каталог модели DiffSynth не найден: {model_dir}")

    # DiT: transformer/diffusion_pytorch_model*.safetensors, or explicit file shards.
    dit = _collect_safetensors(
        model_dir / "transformer",
        ("diffusion_pytorch_model*.safetensors", "*.safetensors"),
    )
    if not dit and model_path.suffix.lower() == ".safetensors" and model_path.is_file():
        dit = _expand_shards(model_path)
    if not dit:
        dit = _collect_safetensors(model_dir, ("*transformer*.safetensors",))
    if not dit:
        raise ValueError(
            "Не найден DiT (transformer/diffusion_pytorch_model*.safetensors) "
            f"в {model_dir}."
        )

    # Text encoder: explicit t5_path shards or text_encoder/model*.safetensors.
    text_encoder: tuple[Path, ...] = ()
    if model.t5_path is not None and Path(model.t5_path).is_file():
        text_encoder = _expand_shards(Path(model.t5_path))
    if not text_encoder:
        text_encoder = _collect_safetensors(
            model_dir / "text_encoder", ("model*.safetensors", "*.safetensors")
        )
    if not text_encoder:
        raise ValueError(
            f"Не найден text_encoder (text_encoder/model*.safetensors) в {model_dir}."
        )

    # VAE: explicit vae_path, vae/*.safetensors, or *vae*.safetensors at root.
    vae: tuple[Path, ...] = ()
    if model.vae_path is not None and Path(model.vae_path).is_file():
        vae = _expand_shards(Path(model.vae_path))
    if not vae:
        vae = _collect_safetensors(model_dir / "vae", ("*.safetensors",))
    if not vae:
        vae = _collect_safetensors(model_dir, ("*vae*.safetensors",))
    if not vae:
        raise ValueError(f"Не найден VAE (vae/*.safetensors) в {model_dir}.")

    processor = _resolve_processor(model_dir, model_path)
    if processor is None:
        raise ValueError(
            "Не найден локальный каталог процессор/токенизатор DiffSynth "
            f"(processor/ с tokenizer.json или preprocessor_config.json) в {model_dir}."
        )

    return ComponentPaths(
        dit=dit, text_encoder=text_encoder, vae=vae, processor=processor
    )


def _is_template_dir(folder: Path) -> bool:
    """A DiffSynth ``TemplatePipeline`` is loaded from a *folder*."""

    return (folder / "model.py").is_file() and (folder / "model.safetensors").is_file()


def _resolve_template_dir(model: Any, params: Any) -> Path | None:
    """Find the ``Template-DetailScale`` folder used by the DiffSynth engine.

    The engine loads a ``TemplatePipeline`` from a folder (``model.py`` +
    ``model.safetensors``), not from a single ``.safetensors`` file. A user
    selected file (Custom preset) is therefore honoured only when it sits
    inside such a folder; otherwise the auto-discovered ``Template-DetailScale``
    folder is used and a warning explains the fallback.
    """

    search: list[Path] = []
    env_dir = os.environ.get(DETAILSCALE_ENV_VAR)
    if env_dir:
        search.append(Path(env_dir))

    custom_path = getattr(params, "detail_scale_path", None)
    if custom_path is not None:
        custom_file = Path(custom_path)
        search.insert(0, custom_file.parent)
        if not _is_template_dir(custom_file.parent):
            logger.warning(
                "DiffSynth: выбранный DetailScale-файл `%s` не является папкой "
                "TemplatePipeline (нужны model.py и model.safetensors рядом) — "
                "используется найденная папка Template-DetailScale.",
                custom_file.name,
            )

    for lora in model.active_loras:
        search.append(lora.path.parent)
    search.append(Path(model.display_dir))

    for folder in search:
        for candidate in (folder / _TEMPLATE_DIR_NAME, folder):
            if _is_template_dir(candidate):
                return candidate
    return None


def _template_scale(preset: str, detail_scale_path: Path | None) -> float | None:
    """DetailScale strength for the requested preset.

    For the Custom preset the strength is derived from the file name when it
    follows the ``detailscale_s90_f16.safetensors`` convention, otherwise the
    balanced value (0.5) is used.
    """

    if preset == "s90":
        return 0.9
    if preset == "s50":
        return 0.5
    if preset == "s10":
        return 0.1
    if preset == "custom":
        if detail_scale_path is not None:
            match = _SCALE_IN_NAME_RE.search(detail_scale_path.stem.lower())
            if match:
                return int(match.group("scale")) / 100.0
        return 0.5
    return None


# ------------------------------------------------------------- DiffSynth API


def _import_diffsynth_classes() -> tuple[Any, Any, Any]:
    """Import ``ModelConfig``, ``QwenImage21Pipeline``, ``TemplatePipeline``."""

    core_mod = importlib.import_module("diffsynth.core")
    pipe_mod = importlib.import_module("diffsynth.pipelines.qwen_image_21")
    tmpl_mod = importlib.import_module("diffsynth.diffusion.template")
    return (
        core_mod.ModelConfig,
        pipe_mod.QwenImage21Pipeline,
        tmpl_mod.TemplatePipeline,
    )


def _model_config_path(paths: tuple[Path, ...]) -> str | list[str]:
    if len(paths) == 1:
        return str(paths[0])
    return [str(p) for p in paths]


def _default_pipeline_factory(
    model: Any,
    components: ComponentPaths,
    dtypes: Dtypes,
    device: str,
    vram_limit: float,
) -> Any:
    ModelConfig, QwenImage21Pipeline, _ = _import_diffsynth_classes()

    def _cfg(paths: tuple[Path, ...]) -> Any:
        return ModelConfig(
            path=_model_config_path(paths),
            offload_device="cpu",
            offload_dtype=dtypes.offload,
            onload_device="cpu",
            onload_dtype=dtypes.onload,
            preparing_device=device,
            preparing_dtype=dtypes.preparing,
            computation_device=device,
            computation_dtype=dtypes.computation,
        )

    return QwenImage21Pipeline.from_pretrained(
        torch_dtype=dtypes.computation,
        device=device,
        model_configs=[
            _cfg(components.dit),
            _cfg(components.text_encoder),
            _cfg(components.vae),
        ],
        processor_config=ModelConfig(path=str(components.processor)),
        vram_limit=vram_limit if vram_limit > 0 else None,
    )


def _default_template_factory(
    template_dir: Path,
    dtypes: Dtypes,
    device: str,
) -> Any:
    ModelConfig, _, TemplatePipeline = _import_diffsynth_classes()
    return TemplatePipeline.from_pretrained(
        torch_dtype=dtypes.computation,
        device=device,
        model_configs=[ModelConfig(path=str(template_dir))],
    )


# ------------------------------------------------------------------- image util


def _bgr_float_to_pil(img: np.ndarray) -> Image.Image:
    rgb = np.clip(img[:, :, ::-1], 0.0, 1.0)
    u8 = np.rint(rgb * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _to_bgr_float(image: Any) -> np.ndarray:
    """Normalize a pipeline result to a BGR float32 [0, 1] ``(H, W, 3)`` array."""

    if hasattr(image, "images"):
        image = image.images[0]
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        rgb = array.astype(np.float32) / 255.0
        return np.ascontiguousarray(rgb[:, :, ::-1], dtype=np.float32)
    if isinstance(image, torch.Tensor):
        array = image.detach().cpu().float().numpy()
        if array.ndim == 4:
            array = array[0]
        if array.shape[0] in (1, 3) and array.shape[0] != array.shape[2]:
            array = np.transpose(array, (1, 2, 0))
        if array.max() > 1.5:
            array = array / 255.0
        rgb = np.clip(array[:, :, :3], 0.0, 1.0)
    else:
        array = np.asarray(image)
        if array.ndim == 4:
            array = array[0]
        if array.dtype == np.uint8:
            rgb = array[:, :, :3].astype(np.float32) / 255.0
        else:
            rgb = np.clip(array[:, :, :3].astype(np.float32), 0.0, 1.0)
    return np.ascontiguousarray(rgb[:, :, ::-1], dtype=np.float32)


def _resize_bgr(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if img.shape[1] == width and img.shape[0] == height:
        return img
    try:
        import cv2

        return np.ascontiguousarray(
            cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
        )
    except ImportError:  # pragma: no cover - chaiNNer ships OpenCV
        ys = np.linspace(0, img.shape[0] - 1, height).astype(np.int64)
        xs = np.linspace(0, img.shape[1] - 1, width).astype(np.int64)
        return np.ascontiguousarray(img[ys][:, xs], dtype=np.float32)


# ------------------------------------------------------------------------- run


def _make_progress_bar_cmd(
    context: NodeContext, total_steps: int
) -> Callable[[Iterable[Any]], Any]:
    def _progress_bar(iterable: Iterable[Any]) -> Any:
        items = list(iterable)
        total = max(1, len(items) or total_steps)
        last_t = time.perf_counter()
        for idx, item in enumerate(items):
            if context.aborted:
                raise Aborted()
            yield item
            now = time.perf_counter()
            logger.debug(
                "DiffSynth step %d/%d completed in %.3fs",
                idx + 1,
                total,
                now - last_t,
            )
            last_t = now
            context.set_progress(min(1.0, (idx + 1) / total))

    return _progress_bar


def run_diffsynth(
    context: NodeContext,
    model: Any,
    img: np.ndarray,
    params: Any,
    *,
    pipeline_factory: Callable[..., Any] | None = None,
    template_factory: Callable[[Path, Dtypes, str], Any] | None = None,
    total_vram_gb: float | None = None,
) -> np.ndarray:
    """Run a local Qwen-Image DiffSynth pipeline and return BGR float32 [0, 1]."""

    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
    vendor_loader.activate()

    components = resolve_components(model)
    dtypes = compute_dtypes(params)

    image = np.asarray(img, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"ожидался кадр (H, W, 3), получено {image.shape}")
    source_h, source_w = image.shape[:2]
    scale = max(1, int(params.scale))
    out_w, out_h = source_w * scale, source_h * scale
    gen_w, gen_h = align32(out_w), align32(out_h)

    preset = DetailScalePreset(params.detail_scale_preset)
    template_dir = (
        _resolve_template_dir(model, params)
        if preset != DetailScalePreset.OFF
        else None
    )
    scale_value = (
        _template_scale(preset.value, params.detail_scale_path)
        if template_dir is not None
        else None
    )
    has_template = template_dir is not None and scale_value is not None
    if preset != DetailScalePreset.OFF and not has_template:
        logger.warning(
            "DiffSynth: не найдена папка Template-DetailScale (model.py + "
            "model.safetensors) — пресет DetailScale-SR (%s) НЕ применён.",
            preset.value,
        )
    if preset != DetailScalePreset.OFF and params.negative_detail_scale_path:
        logger.warning(
            "DiffSynth: отдельный негативный DetailScale-файл игнорируется — "
            "негативная ветка выводится из того же шаблона (scale = 1 - s)."
        )

    free_gb = 0.0
    if total_vram_gb is None:
        if torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                free_gb = free_b / (1024**3)
                total_vram_gb = total_b / (1024**3)
            except Exception:  # noqa: BLE001
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (
                    1024**3
                )
        else:
            total_vram_gb = 0.0
    vram_limit = auto_vram_limit(
        params, float(total_vram_gb), has_template=has_template
    )
    if free_gb > 0.0 and free_gb < 6.0:
        logger.warning(
            "DiffSynth: низкий объём свободной VRAM при старте (free=%.2f GB / "
            "total=%.2f GB) — возможна агрессивная выгрузка.",
            free_gb,
            float(total_vram_gb),
        )

    settings, reuse = pytorch_settings(context)
    device = str(settings.device)
    if pipeline_factory is not None:
        reuse = False
    # SD.cpp and DiffSynth share one GPU: drop a cached sd_ctx_t first.
    release_sd_contexts(context.node_id)

    if torch.cuda.is_available() and device.startswith("cuda"):
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001
            pass

    factory = pipeline_factory or _default_pipeline_factory
    tmpl_factory = template_factory or _default_template_factory

    cache_key = (
        tuple(str(p) for p in components.dit),
        tuple(str(p) for p in components.text_encoder),
        tuple(str(p) for p in components.vae),
        str(components.processor),
        dtypes.offload,
        dtypes.computation,
        vram_limit,
        device,
    )

    started = time.perf_counter()

    def _create_pipe() -> Any:
        load_t0 = time.perf_counter()
        loaded = factory(model, components, dtypes, device, vram_limit)
        logger.info(
            "DiffSynth: loaded model=%s dit_shards=%d te_shards=%d vae_shards=%d "
            "processor=%s compute=%s offload=%s device=%s vram_limit=%.2fGB in %.2fs",
            Path(model.model_path).name,
            len(components.dit),
            len(components.text_encoder),
            len(components.vae),
            components.processor.name,
            dtypes.computation,
            dtypes.offload,
            device,
            vram_limit,
            time.perf_counter() - load_t0,
        )
        return loaded

    pil_img = _bgr_float_to_pil(image)
    active_loras = list(model.active_loras)
    template = None
    output: np.ndarray | None = None

    with lease_diffsynth_pipeline(
        context, cache_key, _create_pipe, reuse=reuse
    ) as pipe:
        try:
            if active_loras:
                ModelConfig, _, _ = _import_diffsynth_classes()
                for lora in active_loras:
                    if lora.path.suffix.lower() != ".safetensors":
                        raise ValueError(
                            "Движок DiffSynth поддерживает только LoRA в формате "
                            f".safetensors, получено: {lora.path.name}"
                        )
                    pipe.load_lora(
                        pipe.dit,
                        ModelConfig(path=str(lora.path)),
                        alpha=float(lora.strength),
                    )
                logger.info("DiffSynth: applied %d LoRA adapter(s)", len(active_loras))

            if has_template and template_dir is not None and scale_value is not None:
                template = tmpl_factory(template_dir, dtypes, device)
                logger.info(
                    "DiffSynth: Template-DetailScale active scale=%.2f dir=%s",
                    scale_value,
                    template_dir,
                )

            steps = max(1, int(params.steps))
            cfg_scale = float(params.cfg_scale)
            seed_val = int(params.seed)
            if seed_val < 0:
                # A negative seed means "random" (same convention as the SD.cpp
                # backend, which forwards -1 to upstream). Pick it here so the
                # value is reproducible from the log.
                seed_val = random.randrange(0, 2**32)
                logger.info("DiffSynth: random seed %d", seed_val)

            gen_kwargs: dict[str, Any] = {
                "prompt": params.prompt if params.prompt else " ",
                "negative_prompt": (
                    params.negative_prompt if params.negative_prompt else " "
                ),
                "edit_image": pil_img,
                "width": gen_w,
                "height": gen_h,
                "num_inference_steps": steps,
                "cfg_scale": cfg_scale,
                "seed": seed_val,
                "tiled": bool(model.vae_tiling),
                "tile_size": _TILE_SIZE,
                "tile_stride": _TILE_STRIDE,
                "use_kv_cache": bool(params.diffsynth_use_kv_cache),
                "progress_bar_cmd": _make_progress_bar_cmd(context, steps),
            }

            step_started = time.perf_counter()
            context.suspend()
            if template is not None and scale_value is not None:
                neg_tmpl = (
                    [{"scale": 1.0 - float(scale_value)}] if cfg_scale > 1.0 else []
                )
                result = template(
                    pipe,
                    template_inputs=[{"scale": float(scale_value)}],
                    negative_template_inputs=neg_tmpl,
                    **gen_kwargs,
                )
            else:
                result = pipe(**gen_kwargs)

            if context.aborted:
                raise Aborted()
            context.set_progress(1.0)
            logger.info(
                "DiffSynth: generation done in %.2fs (steps=%d cfg=%.2f kv_cache=%s "
                "vae_tiling=%s template=%s)",
                time.perf_counter() - step_started,
                steps,
                cfg_scale,
                bool(params.diffsynth_use_kv_cache),
                bool(model.vae_tiling),
                template is not None,
            )

            output = _resize_bgr(_to_bgr_float(result), out_w, out_h)
        finally:
            if template is not None:
                del template
                template = None
            try:
                if active_loras and hasattr(pipe, "clear_lora"):
                    pipe.clear_lora()
            except Exception:  # noqa: BLE001
                pass
            try:
                if hasattr(pipe, "load_models_to_device"):
                    pipe.load_models_to_device([])
            except Exception:  # noqa: BLE001
                pass
            gc.collect()
            safe_cuda_cache_empty()

    if torch.cuda.is_available() and device.startswith("cuda"):
        try:
            logger.info(
                "DiffSynth: torch.cuda.max_memory_allocated=%.2f GB",
                torch.cuda.max_memory_allocated() / (1024**3),
            )
        except Exception:  # noqa: BLE001
            pass
    logger.info("DiffSynth: total time %.2fs", time.perf_counter() - started)
    assert output is not None
    return output


__all__ = [
    "ComponentPaths",
    "Dtypes",
    "align32",
    "auto_vram_limit",
    "compute_dtypes",
    "resolve_components",
    "run_diffsynth",
]
