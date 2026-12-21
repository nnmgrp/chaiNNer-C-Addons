from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np
import pytest
from _sdcpp_addon.abi.c_api_v2 import SD_CANCEL_ALL, SD_STATUS_UNKNOWN_KEY
from _sdcpp_addon.core.router import choose_backend
from _sdcpp_addon.core.runner_sdcpp import (
    DETAILSCALE_ENV_VAR,
    MAX_RAM_ENV_VAR,
    MAX_VRAM_ENV_VAR,
    RUN_ONCE_ENV_VAR,
    memory_budgets,
    resolve_detail_scale_paths,
    run_once_enabled,
    run_sdcpp,
)
from _sdcpp_addon.core.types import (
    BackendMode,
    DetailScalePreset,
    DiffusionModelSpec,
    GenerationParams,
    ImageInputMode,
    ModelSourceKind,
)
from _sdcpp_addon.nodes.load_model import load_model_node
from api import Aborted


def test_auto_routes_kandinsky_bundle_to_pytorch(
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    model = make_model("kandinsky-imagesr", bundle=True)

    assert (
        choose_backend(model, BackendMode.AUTO, has_sdcpp=True) == BackendMode.PYTORCH
    )


@pytest.mark.parametrize("architecture", ["flux", "seedvr2"])
def test_auto_routes_sdcpp_architectures_to_sdcpp(
    make_model: Callable[..., DiffusionModelSpec], architecture: str
) -> None:
    model = make_model(architecture)

    assert choose_backend(model, BackendMode.AUTO, has_sdcpp=True) == BackendMode.SDCPP


def test_explicit_sdcpp_refuses_kandinsky(
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    model = make_model("kandinsky-imagesr", bundle=True)

    with pytest.raises(ValueError) as info:
        choose_backend(model, BackendMode.SDCPP, has_sdcpp=True)

    message = str(info.value)
    assert "`kandinsky-imagesr`" in message
    assert "не поддерживается SD.cpp" in message
    assert "Auto или PyTorch" in message


def test_explicit_pytorch_refuses_single_gguf(
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    model = make_model("flux")

    with pytest.raises(ValueError) as info:
        choose_backend(model, BackendMode.PYTORCH, has_sdcpp=True)

    assert str(info.value) == (
        "Выбран движок PyTorch, но указан одиночный GGUF без Diffusers-бандла; "
        "выберите Auto или SD.cpp"
    )


def test_auto_without_dll_explains_the_missing_library(
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    model = make_model("flux")

    with pytest.raises(ValueError, match="stable-diffusion.dll"):
        choose_backend(
            model,
            BackendMode.AUTO,
            has_sdcpp=False,
            probe="test probe",
        )


def test_auto_unknown_architecture_is_explicit(
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    model = make_model("mystery_arch")

    with pytest.raises(ValueError) as info:
        choose_backend(model, BackendMode.AUTO, has_sdcpp=True)

    assert "`mystery_arch`" in str(info.value)


def test_asymmetric_channel_and_size_mapping(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    image = np.zeros((160, 320, 3), dtype=np.float32)
    image[:, :, 2] = 1.0  # BGR red
    model = make_model("flux")

    output = run_sdcpp(
        fake_context,
        model,
        image,
        GenerationParams(scale=1),
        api=fake_api,
    )

    assert fake_api.last_tensor_shape == (3, 320, 160)
    rgb = fake_api.last_tensor_rgb
    assert rgb is not None
    assert rgb.shape == (160, 320, 3)
    assert np.all(rgb[:, :, 0] == 255)
    assert np.all(rgb[:, :, 1] == 0)
    assert np.all(rgb[:, :, 2] == 0)

    assert output.shape == (160, 320, 3)
    assert np.allclose(output[:, :, 0], 0.0)
    assert np.allclose(output[:, :, 1], 0.0)
    assert np.allclose(output[:, :, 2], 1.0)


def test_scale_changes_output_size(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    image = np.zeros((160, 320, 3), dtype=np.float32)
    model = make_model("flux")

    output = run_sdcpp(
        fake_context,
        model,
        image,
        GenerationParams(scale=2),
        api=fake_api,
    )

    assert output.shape == (320, 640, 3)


def test_cancellation_calls_cancel_all(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    fake_api.abort_context = fake_context
    fake_api.abort_on_generate = True
    model = make_model("flux")
    image = np.zeros((16, 16, 3), dtype=np.float32)

    with pytest.raises(Aborted):
        run_sdcpp(fake_context, model, image, GenerationParams(), api=fake_api)

    assert fake_api.cancel_calls
    assert fake_api.cancel_calls[0][1] == SD_CANCEL_ALL


def test_tiled_mode_covers_the_whole_image(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    image = np.zeros((96, 96, 3), dtype=np.float32)
    image[:, :, 2] = 1.0
    model = make_model("flux")

    output = run_sdcpp(
        fake_context,
        model,
        image,
        GenerationParams(scale=1, tile_size=64),
        api=fake_api,
    )

    assert fake_api.generation_count > 1
    assert output.shape == (96, 96, 3)
    assert np.allclose(output[:, :, 2], 1.0)
    assert fake_context.progress[-1] == 1.0


def test_qwen_image_2_1_folder_uses_llm_vision_and_ref_images(
    tmp_path,
    gguf_writer: Callable[..., object],
    fake_context: object,
    fake_api: object,
    make_lora: Callable[..., object],
) -> None:
    folder = tmp_path / "Qwen-Image-2.1-SR"
    folder.mkdir()
    dit = gguf_writer(
        folder / "qwen-image-2.1-Q4_K_M.gguf",
        architecture="qwen_image_2_1",
    )
    llm = gguf_writer(
        folder / "Qwen3-VL-8B-Q4_K_M.gguf",
        architecture="qwen3vl",
    )
    mmproj = gguf_writer(
        folder / "mmproj-Qwen3-VL-8B-F16.gguf",
        architecture="clip",
    )
    vae = folder / "qwen_image_vae.safetensors"
    vae.write_bytes(b"vae")
    sr_lora = make_lora("sr_lora.safetensors", 1.0)

    spec, out_dir, out_name, out_arch = load_model_node(
        ModelSourceKind.MODEL_DIR,
        folder,
        None,
        False,
        None,
        None,
        None,
        None,
        None,
        True,
        True,
        False,
        True,
    )
    assert out_dir == folder
    assert out_name == "Qwen-Image-2.1-SR"
    assert out_arch == "qwen_image_2_1"
    assert spec.is_bundle is False
    assert spec.card_id == "qwen_image_2_1_sr_gguf"
    assert spec.card_input_mode == "ref_images"
    assert choose_backend(spec, BackendMode.AUTO, has_sdcpp=True) == BackendMode.SDCPP

    spec = spec.with_lora(sr_lora)
    image = np.zeros((32, 48, 3), dtype=np.float32)
    image[:, :, 2] = 1.0  # BGR red

    output = run_sdcpp(
        fake_context,
        spec,
        image,
        GenerationParams(scale=2, prompt="", input_mode=ImageInputMode.AUTO),
        api=fake_api,
    )

    assert output.shape == (64, 96, 3)
    assert fake_api.ctx_options["diffusion_model_path"] == str(dit.resolve())
    assert fake_api.ctx_options["vae_path"] == str(vae)
    assert fake_api.ctx_options["llm_path"] == str(llm)
    assert fake_api.ctx_options["llm_vision_path"] == str(mmproj)
    assert "ref_images" in fake_api.image_options
    assert "init_image" not in fake_api.image_options
    assert "strength" not in fake_api.image_options
    # Reference tensor keeps source crop size (32x48) while target size is 96x64.
    assert fake_api.image_options["ref_images"][0]["rgb"].shape == (32, 48, 3)
    assert fake_api.image_options["width"] == 96
    assert fake_api.image_options["height"] == 64
    assert fake_api.last_loras[-1][0][2] == str(sr_lora.path.resolve()).encode("utf-8")


def test_kandinsky_subfolder_auto_lifts_without_manual_overrides(
    tmp_path,
    gguf_writer: Callable[..., object],
) -> None:
    bundle = tmp_path / "Kandinsky-ImageSR-2.0"
    transformer = bundle / "transformer"
    vae_dir = bundle / "vae"
    transformer.mkdir(parents=True)
    vae_dir.mkdir(parents=True)
    (bundle / "model_index.json").write_text(
        '{"_class_name": "KandinskyImageSRPipeline"}',
        encoding="utf-8",
    )
    (transformer / "config.json").write_text("{}", encoding="utf-8")
    (vae_dir / "config.json").write_text("{}", encoding="utf-8")
    (vae_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"vae")
    gguf_writer(
        bundle / "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf",
        architecture="kandinsky-imagesr",
    )

    # User points Model Directory at `transformer/` with Manual Component Overrides OFF.
    spec, out_dir, out_name, out_arch = load_model_node(
        ModelSourceKind.MODEL_DIR,
        transformer,
        None,
        False,
        None,
        None,
        None,
        None,
        None,
        True,
        True,
        False,
        True,
    )
    assert out_dir == bundle
    assert out_name == "Kandinsky-ImageSR-2.0"
    assert spec.is_bundle is True
    assert spec.bundle_dir == bundle
    assert spec.card_id == "kandinsky_imagesr_2_0_gguf"
    assert spec.card_input_mode == "prompt_free"
    assert "kandinsky" in out_arch.lower()
    assert choose_backend(spec, BackendMode.AUTO, has_sdcpp=True) == BackendMode.PYTORCH


def test_shared_encoders_dir_and_card_defaults_in_process_node(
    tmp_path,
    gguf_writer: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
    fake_context: object,
) -> None:
    from _sdcpp_addon.core.types import GenerationPreset, PromptPreset, SdSampler
    from _sdcpp_addon.nodes import process_image as process_mod
    from nodes.utils.seed import Seed

    model_dir = tmp_path / "Qwen-Image-2.1-SR"
    model_dir.mkdir()
    dit = gguf_writer(
        model_dir / "qwen-image-2.1-Q4_K_M.gguf",
        architecture="qwen_image_2_1",
    )

    shared = tmp_path / "shared_models"
    (shared / "vae").mkdir(parents=True)
    (shared / "llm").mkdir(parents=True)
    (shared / "mmproj").mkdir(parents=True)
    vae = shared / "vae" / "qwen_image_2.1_vae_bf16.safetensors"
    vae.write_bytes(b"vae")
    llm = gguf_writer(
        shared / "llm" / "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
        architecture="qwen3vl",
    )
    mmproj = gguf_writer(
        shared / "mmproj" / "mmproj-F16.gguf",
        architecture="clip",
    )

    spec, _, _, _ = load_model_node(
        ModelSourceKind.MODEL_DIR,
        model_dir,
        None,
        True,
        shared,
        None,
        None,
        None,
        None,
        True,
        True,
        False,
        True,
    )
    assert spec.model_path == dit.resolve()
    assert spec.vae_path == vae
    assert spec.t5_path == llm
    assert spec.mmproj_path == mmproj
    assert spec.card_id == "qwen_image_2_1_sr_gguf"
    assert spec.card_steps is not None
    assert spec.card_cfg is not None

    captured: list[GenerationParams] = []

    def _fake_run_sdcpp(_ctx, _model, img, params):
        captured.append(params)
        return img

    monkeypatch.setattr(process_mod, "has_sdcpp_v2", lambda: True)
    monkeypatch.setattr(process_mod, "run_sdcpp", _fake_run_sdcpp)

    img = np.zeros((16, 16, 3), dtype=np.float32)
    # 1. Model Card preset + Official SR prompt preset
    process_mod.process_image_node(
        fake_context,
        img,
        spec,
        BackendMode.AUTO,
        1,
        GenerationPreset.MODEL_CARD,
        4,
        99,  # overridden by card_steps
        15.0,  # overridden by card_cfg
        0.9,
        SdSampler.HEUN,
        PromptPreset.QWEN_SR_OFFICIAL,
        "",
        "",
        ImageInputMode.AUTO,
        Seed(42),
        0,
    )
    # 2. Fast LoRA preset (8 steps, CFG 1.0)
    process_mod.process_image_node(
        fake_context,
        img,
        spec,
        BackendMode.AUTO,
        1,
        GenerationPreset.FAST_LORA,
        4,
        99,
        15.0,
        0.9,
        SdSampler.HEUN,
        PromptPreset.GENERAL_SR,
        "",
        "",
        ImageInputMode.AUTO,
        Seed(42),
        0,
    )
    # 3. Turbo 4-step preset (4 steps, CFG 1.0)
    process_mod.process_image_node(
        fake_context,
        img,
        spec,
        BackendMode.AUTO,
        1,
        GenerationPreset.TURBO_4,
        4,
        99,
        15.0,
        0.9,
        SdSampler.HEUN,
        PromptPreset.EMPTY,
        "ignored",
        "ignored",
        ImageInputMode.AUTO,
        Seed(42),
        0,
    )

    assert len(captured) == 3
    assert captured[0].steps == spec.card_steps
    assert captured[0].cfg_scale == pytest.approx(spec.card_cfg)
    assert "Restore the degraded" in captured[0].prompt
    assert "blurry" in captured[0].negative_prompt

    assert captured[1].steps == 8
    assert captured[1].cfg_scale == pytest.approx(1.0)
    assert "High-resolution" in captured[1].prompt

    assert captured[2].steps == 4
    assert captured[2].cfg_scale == pytest.approx(1.0)
    assert captured[2].prompt == ""
    assert captured[2].negative_prompt == ""


def test_flux2_klein_routes_qwen_encoder_to_llm_path(
    tmp_path,
    gguf_writer: Callable[..., object],
    fake_context: object,
    fake_api: object,
) -> None:
    folder = tmp_path / "FLUX.2-klein-base-9B-GGUF"
    folder.mkdir()
    dit = gguf_writer(
        folder / "flux-2-klein-base-9b-Q4_K_M.gguf",
        architecture="flux2",
    )
    llm = gguf_writer(
        folder / "Qwen3-8B-Q4_K_M.gguf",
        architecture="qwen3",
    )
    vae = folder / "flux2-vae.safetensors"
    vae.write_bytes(b"vae")

    spec, _, _, _ = load_model_node(
        ModelSourceKind.MODEL_DIR,
        folder,
        None,
        False,
        None,
        None,
        None,
        None,
        None,
        True,
        True,
        False,
        True,
    )
    assert spec.model_path == dit.resolve()
    assert spec.t5_path == llm

    image = np.zeros((32, 32, 3), dtype=np.float32)
    run_sdcpp(
        fake_context,
        spec,
        image,
        GenerationParams(scale=1, steps=4, cfg_scale=1.0),
        api=fake_api,
    )
    assert fake_api.ctx_options["llm_path"] == str(llm)
    assert "t5xxl_path" not in fake_api.ctx_options


def test_detailscale_presets_auto_pair_with_cfg(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    s10 = presets_dir / "detailscale_s10_f16.safetensors"
    s50 = presets_dir / "detailscale_s50_f16.safetensors"
    s90 = presets_dir / "detailscale_s90_f16.safetensors"
    for p in (s10, s50, s90):
        p.write_bytes(b"preset")
    monkeypatch.setenv(DETAILSCALE_ENV_VAR, str(presets_dir))

    qwen = make_model("qwen_image_2_1")
    image = np.zeros((32, 32, 3), dtype=np.float32)

    # Sharp + CFG > 1.0 -> pos s90, neg s10
    run_sdcpp(
        fake_context,
        qwen,
        image,
        GenerationParams(
            scale=1,
            cfg_scale=2.0,
            detail_scale_preset=DetailScalePreset.SHARP,
        ),
        api=fake_api,
    )
    assert fake_api.image_options["qwen_detail_scale_path"] == str(s90)
    assert fake_api.image_options["qwen_negative_detail_scale_path"] == str(s10)

    # Sharp + CFG == 1.0 -> pos s90 only (no negative branch)
    fake_api.image_options.clear()
    run_sdcpp(
        fake_context,
        qwen,
        image,
        GenerationParams(
            scale=1,
            cfg_scale=1.0,
            detail_scale_preset=DetailScalePreset.SHARP,
        ),
        api=fake_api,
    )
    assert fake_api.image_options["qwen_detail_scale_path"] == str(s90)
    assert "qwen_negative_detail_scale_path" not in fake_api.image_options

    # Custom s90 without explicit negative + CFG > 1 -> auto-pairs sibling s10
    pos, neg = resolve_detail_scale_paths(
        qwen,
        GenerationParams(
            cfg_scale=2.0,
            detail_scale_preset=DetailScalePreset.CUSTOM,
            detail_scale_path=s90,
        ),
    )
    assert pos == s90
    assert neg == s10

    # Non-Qwen2.1 architecture skips DetailScale cleanly
    flux = make_model("flux")
    fake_api.image_options.clear()
    run_sdcpp(
        fake_context,
        flux,
        image,
        GenerationParams(
            scale=1,
            cfg_scale=2.0,
            detail_scale_preset=DetailScalePreset.SHARP,
        ),
        api=fake_api,
    )
    assert "qwen_detail_scale_path" not in fake_api.image_options
    assert "qwen_negative_detail_scale_path" not in fake_api.image_options

    # Legacy DLL returning UNKNOWN_KEY does not crash
    orig_try_set = fake_api.try_set_string

    def _legacy_try_set(opt: object, key: str, value: str) -> int:
        if key in ("qwen_detail_scale_path", "qwen_negative_detail_scale_path"):
            return SD_STATUS_UNKNOWN_KEY
        return orig_try_set(opt, key, value)

    monkeypatch.setattr(fake_api, "try_set_string", _legacy_try_set)
    run_sdcpp(
        fake_context,
        qwen,
        image,
        GenerationParams(
            scale=1,
            cfg_scale=2.0,
            detail_scale_preset=DetailScalePreset.BALANCED,
        ),
        api=fake_api,
    )


def test_unsloth_qwen_image_arch_and_offload_flags(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    for name in ("s10", "s50", "s90"):
        (presets_dir / f"detailscale_{name}_f16.safetensors").write_bytes(b"preset")
    monkeypatch.setenv(DETAILSCALE_ENV_VAR, str(presets_dir))

    # Unsloth Qwen-Image-2.1 GGUF reports general.architecture="qwen_image".
    qwen_unsloth = replace(
        make_model("qwen_image"),
        offload_params_to_cpu=True,
        keep_clip_on_cpu=True,
    )
    image = np.zeros((32, 32, 3), dtype=np.float32)

    run_sdcpp(
        fake_context,
        qwen_unsloth,
        image,
        GenerationParams(
            scale=1,
            cfg_scale=2.0,
            detail_scale_preset=DetailScalePreset.SHARP,
        ),
        api=fake_api,
    )

    assert fake_api.ctx_options["enable_mmap"] is True
    # `run_once` must stay off: the chaiNNer context is long-lived and cached,
    # so releasing the components after every run would re-read the weights.
    assert fake_api.ctx_options["run_once"] is False
    assert fake_api.ctx_options["eager_load"] is False
    assert fake_api.ctx_options["disable_prefetch"] is True
    assert fake_api.ctx_options["params_backend"] == "*=cpu"
    assert "keep_clip_on_cpu" not in fake_api.ctx_options
    assert fake_api.image_options["qwen_detail_scale_path"].endswith(
        "detailscale_s90_f16.safetensors"
    )
    assert fake_api.image_options["qwen_negative_detail_scale_path"].endswith(
        "detailscale_s10_f16.safetensors"
    )


def test_context_keeps_the_model_resident_by_default(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    """`run_once` must never be enabled implicitly.

    Upstream releases every component after its last use in a generation run
    when `run_once` is set, so the next run re-reads the weights from disk. The
    cached `sd_ctx_t` would stop keeping the model resident and every image of
    a chain (and every tile of a tiled SR) would pay a full model load.
    """

    image = np.zeros((32, 32, 3), dtype=np.float32)
    model = make_model("flux")  # keep_clip_on_cpu=True, offload_params_to_cpu=False

    run_sdcpp(fake_context, model, image, GenerationParams(scale=1), api=fake_api)

    assert fake_api.ctx_options["run_once"] is False
    assert "params_backend" not in fake_api.ctx_options


def test_run_once_switch_is_off_by_default_and_env_overridable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUN_ONCE_ENV_VAR, raising=False)
    assert run_once_enabled() is False

    monkeypatch.setenv(RUN_ONCE_ENV_VAR, "1")
    assert run_once_enabled() is True

    monkeypatch.setenv(RUN_ONCE_ENV_VAR, "off")
    assert run_once_enabled() is False


def test_run_once_env_var_reaches_the_context_options(
    monkeypatch: pytest.MonkeyPatch,
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    """The upstream behaviour must stay reachable for A/B testing."""

    monkeypatch.setenv(RUN_ONCE_ENV_VAR, "true")
    image = np.zeros((32, 32, 3), dtype=np.float32)
    model = make_model("flux")

    run_sdcpp(fake_context, model, image, GenerationParams(scale=1), api=fake_api)

    assert fake_api.ctx_options["run_once"] is True


def test_memory_budgets_are_unset_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without explicit budgets upstream plans from the live free memory."""

    monkeypatch.delenv(MAX_VRAM_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_RAM_ENV_VAR, raising=False)

    assert memory_budgets() == (None, None)


def test_memory_budgets_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MAX_VRAM_ENV_VAR, " 6 ")
    monkeypatch.setenv(MAX_RAM_ENV_VAR, "10")

    assert memory_budgets() == ("6", "10")

    monkeypatch.setenv(MAX_VRAM_ENV_VAR, "   ")
    assert memory_budgets() == (None, "10")


def test_memory_budgets_reach_the_context_options(
    monkeypatch: pytest.MonkeyPatch,
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    """The budgets must be handed to SD.cpp verbatim (GiB per device)."""

    monkeypatch.setenv(MAX_VRAM_ENV_VAR, "6")
    monkeypatch.setenv(MAX_RAM_ENV_VAR, "10")
    image = np.zeros((32, 32, 3), dtype=np.float32)
    model = make_model("flux")

    run_sdcpp(fake_context, model, image, GenerationParams(scale=1), api=fake_api)

    assert fake_api.ctx_options["max_vram"] == "6"
    assert fake_api.ctx_options["max_ram"] == "10"


def test_context_has_no_memory_budgets_without_the_env_vars(
    monkeypatch: pytest.MonkeyPatch,
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
) -> None:
    monkeypatch.delenv(MAX_VRAM_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_RAM_ENV_VAR, raising=False)
    image = np.zeros((32, 32, 3), dtype=np.float32)
    model = make_model("flux")

    run_sdcpp(fake_context, model, image, GenerationParams(scale=1), api=fake_api)

    assert "max_vram" not in fake_api.ctx_options
    assert "max_ram" not in fake_api.ctx_options
