"""Immutable value types shared by the SD.cpp, PyTorch and DiffSynth backends."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path


class BackendMode(str, Enum):
    """Which execution backend the Process Image node should use."""

    AUTO = "auto"
    SDCPP = "sdcpp"
    DIFFSYNTH = "diffsynth"
    PYTORCH = "pytorch"


class ModelSourceKind(str, Enum):
    """Whether the model is loaded from a directory (default) or a single file."""

    MODEL_DIR = "model_dir"
    FILE = "file"


class ImageInputMode(str, Enum):
    """How the source image is supplied to stable-diffusion.cpp."""

    AUTO = "auto"
    INIT_IMAGE = "init_image"
    REF_IMAGE = "ref_images"


class GenerationPreset(str, Enum):
    """Collapsible generation parameter preset for Process Image."""

    MODEL_CARD = "model_card"
    QWEN_SR = "qwen_sr"
    FAST_LORA = "fast_lora"
    TURBO_4 = "turbo_4"
    CUSTOM = "custom"


class PromptPreset(str, Enum):
    """Collapsible prompt preset for super-resolution and restoration."""

    CUSTOM = "custom"
    QWEN_SR_OFFICIAL = "qwen_sr_official"
    GENERAL_SR = "general_sr"
    EMPTY = "empty"


class DetailScalePreset(str, Enum):
    """Collapsible Qwen-Image-2.1-SR DetailScale KV preset selector."""

    OFF = "off"
    SHARP = "s90"
    BALANCED = "s50"
    SOFT = "s10"
    CUSTOM = "custom"


class DiffSynthPrecision(str, Enum):
    """Storage / compute precision for the DiffSynth (RTX 50-series safe) runner."""

    BF16 = "bf16"
    FP8_STORAGE = "fp8_storage"


class SdSampler(str, Enum):
    """Sampler names accepted by ``sample.method`` in stable-diffusion.cpp."""

    EULER = "euler"
    EULER_A = "euler_a"
    HEUN = "heun"
    DPM2 = "dpm2"
    DPM_PP_2S_A = "dpm++2s_a"
    DPM_PP_2M = "dpm++2m"
    DPM_PP_2MV2 = "dpm++2mv2"
    IPNDM = "ipndm"
    IPNDM_V = "ipndm_v"
    LCM = "lcm"
    DDIM_TRAILING = "ddim_trailing"
    TCD = "tcd"
    RES_MULTISTEP = "res_multistep"
    RES_2S = "res_2s"
    ER_SDE = "er_sde"
    EULER_CFG_PP = "euler_cfg_pp"
    EULER_A_CFG_PP = "euler_a_cfg_pp"
    DPM_PP_2M_SDE = "dpm++2m_sde"
    LMS = "lms"


@dataclass(frozen=True)
class LoraSpec:
    """One LoRA adapter in a model's immutable adapter stack."""

    path: Path
    strength: float = 1.0
    high_noise: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))

    @property
    def active(self) -> bool:
        """Zero-strength adapters are not passed to ``sd_opt_set_loras``."""

        return self.strength != 0.0


@dataclass(frozen=True)
class DiffusionModelSpec:
    """A lazy, immutable description of a generative model.

    No weights are loaded here. Paths, the probed ``general.architecture`` and
    runtime flags are enough to decide routing, build cache keys and later create
    an ``sd_ctx_t`` or a PyTorch pipeline.
    """

    source_kind: ModelSourceKind
    model_path: Path
    architecture: str | None = None
    bundle_dir: Path | None = None
    model_dir: Path | None = None
    model_name: str = ""
    vae_path: Path | None = None
    clip_l_path: Path | None = None
    t5_path: Path | None = None
    mmproj_path: Path | None = None
    flash_attention: bool = True
    vae_tiling: bool = True
    offload_params_to_cpu: bool = False
    keep_clip_on_cpu: bool = True
    loras: tuple[LoraSpec, ...] = ()
    card_id: str | None = None
    card_steps: int | None = None
    card_cfg: float | None = None
    card_sampler: str | None = None
    card_denoise_strength: float | None = None
    card_creativity: int | None = None
    card_input_mode: str | None = None
    missing_components: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))
        for name in (
            "bundle_dir",
            "model_dir",
            "vae_path",
            "clip_l_path",
            "t5_path",
            "mmproj_path",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value))
        object.__setattr__(self, "loras", tuple(self.loras))
        object.__setattr__(self, "missing_components", tuple(self.missing_components))

    @property
    def is_bundle(self) -> bool:
        """True for Diffusers/Kandinsky bundles (directories with model_index.json)."""

        return self.bundle_dir is not None

    @property
    def resolved_path(self) -> Path:
        return self.model_path.resolve()

    @property
    def resolved_bundle(self) -> Path | None:
        if self.bundle_dir is None:
            return None
        return self.bundle_dir.resolve()

    @property
    def display_dir(self) -> Path:
        """Folder exposed through the node's Directory output."""

        if self.model_dir is not None:
            return self.model_dir
        if self.bundle_dir is not None:
            return self.bundle_dir
        return self.model_path.parent

    @property
    def display_name(self) -> str:
        """Name exposed through the node's Name output."""

        if self.model_name:
            return self.model_name
        if self.bundle_dir is not None:
            return self.bundle_dir.name
        return self.model_path.stem

    def flags_key(self) -> tuple[bool, bool, bool, bool]:
        return (
            self.flash_attention,
            self.vae_tiling,
            self.offload_params_to_cpu,
            self.keep_clip_on_cpu,
        )

    def with_lora(self, lora: LoraSpec) -> DiffusionModelSpec:
        """Return a new spec; the original is never mutated."""

        return replace(self, loras=self.loras + (lora,))

    @property
    def active_loras(self) -> tuple[LoraSpec, ...]:
        return tuple(lora for lora in self.loras if lora.active)


@dataclass(frozen=True)
class GenerationParams:
    """Backend-independent generation parameters coming from the node inputs."""

    scale: int = 1
    creativity: int = 4
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 20
    cfg_scale: float = 4.0
    denoise_strength: float = 0.35
    sampler: SdSampler = SdSampler.EULER
    seed: int = -1
    tile_size: int = 0
    input_mode: ImageInputMode = ImageInputMode.AUTO
    detail_scale_preset: DetailScalePreset = DetailScalePreset.OFF
    detail_scale_path: Path | None = None
    negative_detail_scale_path: Path | None = None
    diffsynth_precision: DiffSynthPrecision = DiffSynthPrecision.BF16
    diffsynth_use_kv_cache: bool = True
    diffsynth_vram_limit: float = 0.0

    def __post_init__(self) -> None:
        for name in ("detail_scale_path", "negative_detail_scale_path"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value))
