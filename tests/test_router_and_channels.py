from __future__ import annotations

from typing import Callable

import numpy as np
import pytest
from _sdcpp_addon.abi.c_api_v2 import SD_CANCEL_ALL
from _sdcpp_addon.core.router import choose_backend
from _sdcpp_addon.core.runner_sdcpp import run_sdcpp
from _sdcpp_addon.core.types import (
    BackendMode,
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
