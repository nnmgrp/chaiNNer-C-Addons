from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pytest
from _sdcpp_addon.abi import loader
from _sdcpp_addon.abi.c_api_v2 import (
    OPTIONAL_SIGNATURES,
    SD_STATUS_GENERATION_FAILED,
    SIGNATURES,
    V1_ABI_ERROR,
    CApiV2,
    SdCppAbiError,
    SdCppError,
    bind_v2,
    validate_v2_library,
)
from _sdcpp_addon.core.cache import release_sd_contexts
from _sdcpp_addon.core.runner_sdcpp import run_sdcpp
from _sdcpp_addon.core.types import GenerationParams


def test_v1_dll_is_rejected_with_exact_message(
    ctypes_lib_factory: Callable[[list[str]], object],
) -> None:
    lib = ctypes_lib_factory(
        ["new_sd_ctx", "sd_ctx_params_init", "free_sd_ctx", "generate_image"]
    )

    with pytest.raises(SdCppAbiError) as info:
        validate_v2_library(lib)

    assert str(info.value) == V1_ABI_ERROR
    assert "new_sd_ctx" in str(info.value)


def test_v2_dll_is_bound_with_strict_signatures(
    ctypes_lib_factory: Callable[[list[str]], object],
) -> None:
    lib = ctypes_lib_factory(list(SIGNATURES))

    bind_v2(lib)

    for name, (argtypes, restype) in SIGNATURES.items():
        function = getattr(lib, name)
        assert tuple(function.argtypes) == tuple(argtypes)
        assert function.restype is restype


def test_find_dll_uses_environment_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dll = tmp_path / "stable-diffusion.dll"
    dll.write_bytes(b"not a real dll")
    monkeypatch.setenv("CHAINNER_SDCPP_DIR", str(tmp_path))

    assert loader.find_dll_path() == dll


def test_environment_directory_without_dll_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHAINNER_SDCPP_DIR", str(tmp_path / "missing"))

    with pytest.raises(FileNotFoundError, match="CHAINNER_SDCPP_DIR"):
        loader.find_dll_path()


def test_probe_reports_false_when_dll_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHAINNER_SDCPP_DIR", str(tmp_path / "missing"))
    loader.reset_runtime()

    assert loader.has_sdcpp_v2(refresh=True) is False
    assert loader.probe_error() is not None
    loader.reset_runtime()


def test_generation_failure_frees_every_handle(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., object],
) -> None:
    fake_api.fail_status = SD_STATUS_GENERATION_FAILED
    model = make_model("flux")
    image = np.zeros((32, 32, 3), dtype=np.float32)

    with pytest.raises(SdCppError):
        run_sdcpp(fake_context, model, image, GenerationParams(), api=fake_api)

    fake_api.assert_all_freed()


def test_success_frees_per_run_objects_and_retains_context(
    fake_context: object,
    fake_api: object,
    make_model: Callable[..., object],
) -> None:
    model = make_model("flux")
    image = np.zeros((32, 32, 3), dtype=np.float32)

    output = run_sdcpp(fake_context, model, image, GenerationParams(), api=fake_api)

    assert output.shape == (32, 32, 3)
    assert fake_api.progress_calls == 1
    assert fake_api.progress_cleared is True
    fake_api.assert_freed("ctx_opt", "img_opt", "tensor", "result", "borrowed_image")

    retained = [
        handle
        for handle, payload in fake_api.handles.items()
        if payload["kind"] == "ctx"
    ]
    assert retained
    assert all(not fake_api.handles[h]["freed"] for h in retained)

    release_sd_contexts(fake_context.node_id)
    assert all(fake_api.handles[h]["freed"] for h in retained)


def test_optional_set_tensors_is_bound_when_present(
    ctypes_lib_factory: Callable[[list[str]], object],
) -> None:
    lib = ctypes_lib_factory(list(SIGNATURES) + list(OPTIONAL_SIGNATURES))

    bind_v2(lib)

    for name, (argtypes, restype) in OPTIONAL_SIGNATURES.items():
        function = getattr(lib, name)
        assert tuple(function.argtypes) == tuple(argtypes)
        assert function.restype is restype


def test_missing_set_tensors_raises_explicit_abi_error(
    ctypes_lib_factory: Callable[[list[str]], object],
) -> None:
    lib = ctypes_lib_factory(list(SIGNATURES))
    api = CApiV2(lib)

    assert api.has_set_tensors() is False
    with pytest.raises(SdCppAbiError, match="sd_opt_set_tensors"):
        api.set_tensors(1, "ref_images", [42])


def test_load_ggml_backends_invokes_load_all_from_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    ggml_dll = tmp_path / "ggml.dll"
    ggml_dll.write_bytes(b"stub")
    called_paths: list[bytes] = []

    def _fake_load(raw_path: bytes) -> None:
        called_paths.append(raw_path)

    fake_ggml = SimpleNamespace(ggml_backend_load_all_from_path=_fake_load)
    monkeypatch.setattr(loader, "_LOADED_GGML_BACKEND_DIRS", set())
    monkeypatch.setattr(loader.ctypes, "CDLL", lambda _p: fake_ggml)

    loader._load_ggml_backends(tmp_path)
    loader._load_ggml_backends(tmp_path)  # idempotent on repeated calls

    assert called_paths == [str(tmp_path).encode("utf-8")]


def test_read_image_tensor_accepts_rgba_and_strips_alpha(
    ctypes_lib_factory: Callable[[list[str]], object],
) -> None:
    rgba = np.zeros((2, 3, 4), dtype=np.uint8)
    rgba[:, :, 0] = 10
    rgba[:, :, 1] = 20
    rgba[:, :, 2] = 30
    rgba[:, :, 3] = 255
    buf = np.ascontiguousarray(rgba)

    lib = ctypes_lib_factory(list(SIGNATURES))
    lib.sd_tensor_type = lambda _t: 1  # SD_TENSOR_U8
    lib.sd_tensor_rank = lambda _t: 3
    dims = (4, 3, 2)
    lib.sd_tensor_dim = lambda _t, axis: dims[axis]
    lib.sd_tensor_byte_size = lambda _t: buf.nbytes
    lib.sd_tensor_data = lambda _t: buf.ctypes.data

    api = CApiV2(lib, bind=False)
    out = api.read_image_tensor(1)
    assert out.shape == (2, 3, 3)
    assert np.all(out[:, :, 0] == 10)
    assert np.all(out[:, :, 1] == 20)
    assert np.all(out[:, :, 2] == 30)
