"""Routing between the SD.cpp, DiffSynth and PyTorch fallback runners."""

from __future__ import annotations

from .types import BackendMode, DiffusionModelSpec

# Architectures the SD.cpp backend is expected to load. The list is intentionally
# a plain, easily extended frozenset.
SDCPP_SUPPORTED_ARCHES: frozenset[str] = frozenset(
    {
        "flux",
        "flux2",
        "flux3",
        "sd1",
        "sd2",
        "sdxl",
        "sd3",
        "qwen_image",
        "qwen_image_2_1",
        "z_image",
        "moss_image",
        "seedvr2",
        "wan",
        "ltxv",
        "hunyuan",
        "hidream",
    }
)

# Architectures handled by the PyTorch runner (Diffusers bundles included).
PYTORCH_SUPPORTED_ARCHES: frozenset[str] = frozenset(
    {
        "kandinsky",
        "kandinsky-imagesr",
        "kandinsky-imagesr2",
        "diffusers",
    }
)

# Architectures the vendored DiffSynth-Studio runner can load from local
# safetensors checkpoints (never GGUF).
DIFFSYNTH_SUPPORTED_ARCHES: frozenset[str] = frozenset(
    {
        "qwen_image_2_1",
        "qwen_image",
    }
)

PYTORCH_ONLY_ARCHES: frozenset[str] = frozenset(
    {"kandinsky", "kandinsky-imagesr", "kandinsky-imagesr2"}
)

_CHECKPOINT_SUFFIXES = frozenset({".safetensors", ".ckpt"})


def normalize_architecture(architecture: str | None) -> str:
    return (architecture or "").strip().lower()


def _is_gguf(model: DiffusionModelSpec) -> bool:
    return (not model.is_bundle) and model.model_path.suffix.lower() == ".gguf"


def _single_file_pytorch_error(model: DiffusionModelSpec) -> ValueError:
    if model.model_path.suffix.lower() == ".gguf":
        return ValueError(
            "Выбран движок PyTorch, но указан одиночный GGUF без Diffusers-бандла; "
            "выберите Auto или SD.cpp"
        )
    return ValueError(
        "Выбран движок PyTorch, но указан одиночный файл без Diffusers-бандла; "
        "выберите Auto или SD.cpp"
    )


def _sdcpp_refusal(architecture: str) -> ValueError:
    label = architecture or "Diffusers-бандл"
    return ValueError(
        f"Модель архитектурой `{label}` не поддерживается SD.cpp — "
        "выберите Auto или PyTorch"
    )


def _sdcpp_unavailable(probe: str | None = None) -> ValueError:
    detail = f" {probe}" if probe else ""
    return ValueError(
        "SD.cpp недоступен: не найдена stable-diffusion.dll с C API v2 "
        "(sd_ctx_create / sd_opt_set_*). Выберите Auto или PyTorch." + detail
    )


def _diffsynth_unavailable() -> ValueError:
    return ValueError(
        "DiffSynth-Studio недоступен: не установлен аддон DiffSynth "
        "(_vendor/diffsynth). Выберите Auto или SD.cpp."
    )


def _diffsynth_refusal(architecture: str) -> ValueError:
    label = architecture or "неизвестна"
    return ValueError(
        f"Архитектура `{label}` не поддерживается движком DiffSynth. "
        "DiffSynth работает только с локальными safetensors-моделями Qwen-Image."
    )


def _diffsynth_rejects_gguf() -> ValueError:
    return ValueError(
        "Выбран движок DiffSynth, но указан файл .gguf. DiffSynth-Studio не "
        "поддерживает GGUF — выберите Auto, SD.cpp или локальную safetensors-модель."
    )


def is_sdcpp_architecture(model: DiffusionModelSpec) -> bool:
    if model.is_bundle:
        return False
    architecture = normalize_architecture(model.architecture)
    if architecture:
        return architecture in SDCPP_SUPPORTED_ARCHES
    # A checkpoint without GGUF architecture metadata defaults to SD.cpp.
    return model.model_path.suffix.lower() in _CHECKPOINT_SUFFIXES


def is_pytorch_architecture(model: DiffusionModelSpec) -> bool:
    if model.is_bundle:
        return True
    return normalize_architecture(model.architecture) in PYTORCH_SUPPORTED_ARCHES


def is_diffsynth_architecture(model: DiffusionModelSpec) -> bool:
    if model.is_bundle or _is_gguf(model):
        return False
    return normalize_architecture(model.architecture) in DIFFSYNTH_SUPPORTED_ARCHES


def choose_backend(
    model: DiffusionModelSpec,
    requested: BackendMode,
    *,
    has_sdcpp: bool,
    probe: str | None = None,
    has_diffsynth: bool = False,
) -> BackendMode:
    """Resolve ``Auto`` or validate an explicit backend choice.

    Never silently switches a user's explicit choice. Every mismatch raises a
    ``ValueError`` naming the architecture and the reason.
    """

    requested = BackendMode(requested)
    architecture = normalize_architecture(model.architecture)
    pytorch_capable = is_pytorch_architecture(model)
    sdcpp_capable = is_sdcpp_architecture(model)

    if requested == BackendMode.PYTORCH:
        if not model.is_bundle:
            raise _single_file_pytorch_error(model)
        return BackendMode.PYTORCH

    if requested == BackendMode.DIFFSYNTH:
        if _is_gguf(model):
            raise _diffsynth_rejects_gguf()
        if model.is_bundle or architecture not in DIFFSYNTH_SUPPORTED_ARCHES:
            raise _diffsynth_refusal(architecture)
        if not has_diffsynth:
            raise _diffsynth_unavailable()
        return BackendMode.DIFFSYNTH

    if requested == BackendMode.SDCPP:
        if model.is_bundle or architecture in PYTORCH_ONLY_ARCHES:
            raise _sdcpp_refusal(architecture)
        if not has_sdcpp:
            raise _sdcpp_unavailable(probe)
        if not sdcpp_capable:
            raise ValueError(
                f"Архитектура `{architecture or 'неизвестна'}` не входит в список "
                "поддерживаемых SD.cpp архитектур. Выберите другой движок или "
                "добавьте архитектуру в SDCPP_SUPPORTED_ARCHES."
            )
        return BackendMode.SDCPP

    # BackendMode.AUTO
    if pytorch_capable:
        return BackendMode.PYTORCH
    if architecture in DIFFSYNTH_SUPPORTED_ARCHES and not model.is_bundle:
        if _is_gguf(model):
            # DiffSynth cannot run GGUF: SD.cpp is the only local option.
            if has_sdcpp:
                return BackendMode.SDCPP
            raise _sdcpp_unavailable(probe)
        # Non-GGUF (safetensors / DiffSynth-ready folder): prefer DiffSynth.
        if has_diffsynth:
            return BackendMode.DIFFSYNTH
        if has_sdcpp:
            return BackendMode.SDCPP
        raise _sdcpp_unavailable(probe)
    if sdcpp_capable:
        if not has_sdcpp:
            raise _sdcpp_unavailable(probe)
        return BackendMode.SDCPP
    raise ValueError(
        f"Архитектура `{architecture or 'неизвестна'}` не поддерживается ни SD.cpp, "
        "ни PyTorch-раннером. Проверьте general.architecture в GGUF или выберите "
        "совместимую модель."
    )


__all__ = [
    "DIFFSYNTH_SUPPORTED_ARCHES",
    "PYTORCH_ONLY_ARCHES",
    "PYTORCH_SUPPORTED_ARCHES",
    "SDCPP_SUPPORTED_ARCHES",
    "choose_backend",
    "is_diffsynth_architecture",
    "is_pytorch_architecture",
    "is_sdcpp_architecture",
    "normalize_architecture",
]
