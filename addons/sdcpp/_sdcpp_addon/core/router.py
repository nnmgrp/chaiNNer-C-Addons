"""Routing between SD.cpp and the PyTorch fallback runner."""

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

PYTORCH_ONLY_ARCHES: frozenset[str] = frozenset(
    {"kandinsky", "kandinsky-imagesr", "kandinsky-imagesr2"}
)

_CHECKPOINT_SUFFIXES = frozenset({".safetensors", ".ckpt"})


def normalize_architecture(architecture: str | None) -> str:
    return (architecture or "").strip().lower()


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


def choose_backend(
    model: DiffusionModelSpec,
    requested: BackendMode,
    *,
    has_sdcpp: bool,
    probe: str | None = None,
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
    if sdcpp_capable:
        if not has_sdcpp:
            raise _sdcpp_unavailable(probe)
        return BackendMode.SDCPP
    raise ValueError(
        f"Архитектура `{architecture or 'неизвестна'}` не поддерживается ни SD.cpp, "
        "ни PyTorch-раннером. Проверьте general.architecture в GGUF или выберите "
        "совместимую модель."
    )
