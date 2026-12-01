from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pytest
from _sdcpp_addon.core.gguf_probe import (
    GgufError,
    ProbeKind,
    probe_model_path,
    read_gguf_header,
)


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize(
    "architecture",
    ["flux", "kandinsky-imagesr", "moss_image"],
)
def test_reads_architecture_and_name(
    tmp_path: Path,
    gguf_writer: Callable[..., Path],
    architecture: str,
    version: int,
) -> None:
    path = gguf_writer(
        tmp_path / f"{architecture}-v{version}.gguf",
        architecture=architecture,
        name="Synthetic model",
        version=version,
        extra=[("tokenizer.ggml.tokens", ["alpha", "beta", "gamma"])],
    )

    info = read_gguf_header(path)

    assert info.version == version
    assert info.architecture == architecture
    assert info.name == "Synthetic model"
    assert info.tensor_count == 0
    assert info.file_size == path.stat().st_size


def test_probe_gguf(tmp_path: Path, gguf_writer: Callable[..., Path]) -> None:
    path = gguf_writer(tmp_path / "model.gguf", architecture="seedvr2")

    result = probe_model_path(path)

    assert result.kind == ProbeKind.GGUF
    assert result.architecture == "seedvr2"
    assert result.is_diffusers is False


def test_probe_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")

    result = probe_model_path(path)

    assert result.kind == ProbeKind.CHECKPOINT
    assert result.architecture is None


def test_probe_kandinsky_bundle(tmp_path: Path) -> None:
    bundle = tmp_path / "kandinsky"
    bundle.mkdir()
    (bundle / "model_index.json").write_text(
        json.dumps({"_class_name": "KandinskyImageSRPipeline"}),
        encoding="utf-8",
    )

    result = probe_model_path(bundle)

    assert result.kind == ProbeKind.BUNDLE
    assert result.is_diffusers is True
    assert result.architecture == "kandinsky-imagesr"
    assert result.bundle_dir == bundle


def test_bundle_gguf_architecture_overrides_class_name(
    tmp_path: Path, gguf_writer: Callable[..., Path]
) -> None:
    bundle = tmp_path / "kandinsky"
    (bundle / "transformer").mkdir(parents=True)
    (bundle / "model_index.json").write_text(
        json.dumps({"_class_name": "KandinskyImageSRPipeline"}),
        encoding="utf-8",
    )
    gguf_writer(
        bundle / "transformer" / "model.gguf",
        architecture="kandinsky-imagesr2",
    )

    result = probe_model_path(bundle)

    assert result.kind == ProbeKind.BUNDLE
    assert result.architecture == "kandinsky-imagesr2"


def test_rejects_non_gguf(tmp_path: Path) -> None:
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"NOPE" + b"\x00" * 32)

    with pytest.raises(GgufError, match="magic"):
        read_gguf_header(path)


def test_rejects_truncated_header(tmp_path: Path) -> None:
    path = tmp_path / "short.gguf"
    path.write_bytes(b"GGUF\x03\x00\x00\x00")

    with pytest.raises(GgufError, match="truncated"):
        read_gguf_header(path)


def test_rejects_gguf_v1(tmp_path: Path, gguf_writer: Callable[..., Path]) -> None:
    path = gguf_writer(tmp_path / "old.gguf", architecture="flux", version=1)

    with pytest.raises(GgufError, match="version 1"):
        read_gguf_header(path)


def test_unknown_directory_is_not_a_bundle(tmp_path: Path) -> None:
    folder = tmp_path / "not-a-bundle"
    folder.mkdir()

    result = probe_model_path(folder)

    assert result.kind == ProbeKind.UNKNOWN
    assert "model_index.json" in (result.note or "")


def test_probe_qwen_image_2_1_directory_autodetects_components_and_skips_lora(
    tmp_path: Path, gguf_writer: Callable[..., Path]
) -> None:
    folder = tmp_path / "Qwen-Image-2.1"
    folder.mkdir()
    dit = gguf_writer(
        folder / "qwen-image-2.1-Q4_K_M.gguf",
        architecture="qwen_image_2_1",
        name="Qwen-Image-2.1",
    )
    llm = gguf_writer(
        folder / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
        architecture="qwen3vl",
    )
    mmproj = gguf_writer(
        folder / "mmproj-Qwen3-VL-8B-F16.gguf",
        architecture="clip",
    )
    vae = folder / "qwen_image_vae.safetensors"
    vae.write_bytes(b"vae-bytes")
    # LoRA placed alongside model must NOT be picked as the base model.
    lora = folder / "sr_lora.safetensors"
    lora.write_bytes(b"lora-bytes" * 1024)

    result = probe_model_path(folder)

    assert result.kind == ProbeKind.GGUF
    assert result.is_diffusers is False
    assert result.path == dit
    assert result.architecture == "qwen_image_2_1"
    assert result.vae_path == vae
    assert result.t5_path == llm
    assert result.mmproj_path == mmproj
    assert result.clip_l_path is None
