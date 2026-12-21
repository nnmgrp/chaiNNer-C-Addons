from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pytest
from _sdcpp_addon.core.lora import add_lora, build_sd_loras, validate_lora_stack
from _sdcpp_addon.core.runner_pytorch import LORA_UNSUPPORTED, run_pytorch
from _sdcpp_addon.core.runner_sdcpp import run_sdcpp
from _sdcpp_addon.core.types import DiffusionModelSpec, GenerationParams, LoraSpec
from _sdcpp_addon.nodes.apply_lora import apply_lora_node


def test_add_lora_does_not_mutate_input(
    make_model: Callable[..., DiffusionModelSpec],
    make_lora: Callable[..., LoraSpec],
) -> None:
    first = make_lora("first.safetensors", 1.0)
    second = make_lora("second.safetensors", 0.75, high_noise=True)
    model = make_model("flux")

    after_first = add_lora(model, first.path, 1.0)
    after_second = add_lora(after_first, second.path, 0.75, high_noise=True)

    assert model.loras == ()
    assert after_first is not model
    assert len(after_first.loras) == 1
    assert [lora.path for lora in after_second.loras] == [first.path, second.path]
    assert [lora.strength for lora in after_second.loras] == [1.0, 0.75]
    assert [lora.high_noise for lora in after_second.loras] == [False, True]


def test_zero_strength_is_skipped(
    make_model: Callable[..., DiffusionModelSpec],
    make_lora: Callable[..., LoraSpec],
) -> None:
    lora = make_lora("zero.safetensors", 0.0)
    model = make_model("flux")

    assert add_lora(model, lora.path, 0.0) is model
    assert validate_lora_stack((lora,)) == ()


def test_missing_lora_is_rejected(
    make_model: Callable[..., DiffusionModelSpec], tmp_path: Path
) -> None:
    model = make_model("flux")

    with pytest.raises(ValueError, match="не найден"):
        add_lora(model, tmp_path / "missing.safetensors", 1.0)


def test_gguf_lora_is_accepted_for_sdcpp(
    make_model: Callable[..., DiffusionModelSpec], tmp_path: Path
) -> None:
    """SD.cpp understands GGUF adapters, so the node must not reject them."""

    model = make_model("flux")
    gguf = tmp_path / "style.gguf"
    gguf.write_bytes(b"GGUF")

    updated = add_lora(model, gguf, 1.0)

    assert [lora.path for lora in updated.loras] == [gguf]


def test_unsupported_lora_suffix_is_rejected(
    make_model: Callable[..., DiffusionModelSpec], tmp_path: Path
) -> None:
    model = make_model("flux")
    bad = tmp_path / "style.pt"
    bad.write_bytes(b"x")

    with pytest.raises(ValueError, match="safetensors"):
        add_lora(model, bad, 1.0)


def test_sd_lora_array_preserves_order_and_weights(
    make_model: Callable[..., DiffusionModelSpec],
    make_lora: Callable[..., LoraSpec],
) -> None:
    first = make_lora("first.safetensors", 1.0)
    second = make_lora("second.safetensors", 0.75, high_noise=True)
    model = make_model("flux").with_lora(first).with_lora(second)

    records, buffers = build_sd_loras(model.loras)

    assert len(records) == 2
    assert [record.multiplier for record in records] == [1.0, 0.75]
    assert [record.is_high_noise for record in records] == [False, True]
    assert [buffer.decode("utf-8") for buffer in buffers] == [
        str(first.path.resolve()),
        str(second.path.resolve()),
    ]


def test_sdcpp_receives_lora_chain_in_order(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., DiffusionModelSpec],
    make_lora: Callable[..., LoraSpec],
) -> None:
    first = make_lora("first.safetensors", 1.0)
    second = make_lora("second.safetensors", 0.5)
    model = make_model("flux").with_lora(first).with_lora(second)
    image = np.zeros((16, 16, 3), dtype=np.float32)

    run_sdcpp(fake_context, model, image, GenerationParams(), api=fake_api)

    records = fake_api.last_loras[-1]
    assert [record[1] for record in records] == [1.0, 0.5]
    assert [record[2] for record in records] == [
        str(first.path.resolve()).encode("utf-8"),
        str(second.path.resolve()).encode("utf-8"),
    ]


def test_pytorch_runner_rejects_lora_explicitly(
    fake_context: object,
    make_model: Callable[..., DiffusionModelSpec],
    make_lora: Callable[..., LoraSpec],
) -> None:
    lora = make_lora("detail.safetensors", 1.0)
    model = make_model("kandinsky-imagesr", bundle=True, loras=(lora,))
    image = np.zeros((16, 16, 3), dtype=np.float32)

    with pytest.raises(ValueError) as info:
        run_pytorch(fake_context, model, image, GenerationParams())

    assert str(info.value) == LORA_UNSUPPORTED


def test_apply_lora_node_stacks_and_forwards_directory_and_name(
    make_model: Callable[..., DiffusionModelSpec],
    make_lora: Callable[..., LoraSpec],
) -> None:
    model = make_model("qwen_image_2_1")
    first = make_lora("sr_lora.safetensors", 1.0)
    second = make_lora("detail_lora.safetensors", 0.4)

    step1, dir1, name1 = apply_lora_node(model, first.path, 1.0, False)
    step2, dir2, name2 = apply_lora_node(step1, second.path, 0.4, False)

    assert len(step2.loras) == 2
    assert dir1 == model.display_dir
    assert dir2 == model.display_dir
    assert name1 == model.display_name
    assert name2 == model.display_name
