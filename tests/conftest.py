from __future__ import annotations

import ctypes
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

# Keep test collection deterministic: the real machine may have an old v1 DLL in
# the fallback folder. An empty authoritative directory makes has_sdcpp_v2()
# return False without loading any native library.
_EMPTY_DLL_DIR = Path(tempfile.mkdtemp(prefix="sdcpp-empty-dll-"))
os.environ["CHAINNER_SDCPP_DIR"] = str(_EMPTY_DLL_DIR)

from _sdcpp_addon.abi.c_api_v2 import (  # noqa: E402
    SD_CANCEL_ALL,
    SD_RESULT_IMAGE,
    SD_STATUS_CANCELLED,
    SD_STATUS_OK,
    SD_TENSOR_U8,
    SdCppError,
    SdGenerationProgressT,
)
from _sdcpp_addon.core.types import (  # noqa: E402
    DiffusionModelSpec,
    LoraSpec,
    ModelSourceKind,
)
from api import Aborted  # noqa: E402

_STATUS_NAMES = {
    1: "INVALID_ARGUMENT",
    2: "UNKNOWN_KEY",
    3: "TYPE_MISMATCH",
    4: "OUT_OF_RANGE",
    5: "UNSUPPORTED",
    6: "OUT_OF_MEMORY",
    7: "LOAD_FAILED",
    8: "GENERATION_FAILED",
    9: "BUSY",
    10: "CANCELLED",
}


def _write_string(stream, value: str) -> None:
    encoded = value.encode("utf-8")
    stream.write(struct.pack("<Q", len(encoded)))
    stream.write(encoded)


def _write_value(stream, value: object) -> None:
    if isinstance(value, bool):
        stream.write(struct.pack("<I", 7))
        stream.write(struct.pack("<B", int(value)))
    elif isinstance(value, int):
        stream.write(struct.pack("<I", 5))
        stream.write(struct.pack("<i", value))
    elif isinstance(value, str):
        stream.write(struct.pack("<I", 8))
        _write_string(stream, value)
    elif isinstance(value, list):
        stream.write(struct.pack("<I", 9))
        stream.write(struct.pack("<I", 8))
        stream.write(struct.pack("<Q", len(value)))
        for item in value:
            _write_string(stream, str(item))
    else:
        raise TypeError(f"unsupported GGUF test value: {type(value)!r}")


def write_gguf(
    path: Path,
    *,
    architecture: str | None = None,
    name: str | None = None,
    version: int = 3,
    extra: list[tuple[str, object]] | None = None,
) -> Path:
    pairs: list[tuple[str, object]] = []
    if architecture is not None:
        pairs.append(("general.architecture", architecture))
    if name is not None:
        pairs.append(("general.name", name))
    pairs.extend(extra or [])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(b"GGUF")
        stream.write(struct.pack("<I", version))
        stream.write(struct.pack("<Q", 0))  # tensor_count
        stream.write(struct.pack("<Q", len(pairs)))
        for key, value in pairs:
            _write_string(stream, key)
            _write_value(stream, value)
    return path


class FakeSettings:
    def get_bool(self, key: str, default: bool = False) -> bool:
        if key == "use_cpu":
            return True
        return default

    def get_int(self, key: str, default: int = 0, parse_str: bool = False) -> int:
        return default


class FakeNodeContext:
    """Minimal NodeContext implementation for runner tests."""

    def __init__(self, node_id: str = "test-node") -> None:
        self.node_id = node_id
        self.abort_flag = False
        self.progress: list[float] = []
        self.cleanups: list[tuple[Callable[[], None], str]] = []
        self._settings = FakeSettings()

    @property
    def settings(self) -> FakeSettings:
        return self._settings

    @property
    def aborted(self) -> bool:
        return self.abort_flag

    @property
    def paused(self) -> bool:
        return False

    @property
    def storage_dir(self) -> Path:
        return Path(tempfile.gettempdir())

    def suspend(self) -> None:
        if self.abort_flag:
            raise Aborted()

    def set_progress(self, progress: float) -> None:
        if self.abort_flag:
            raise Aborted()
        self.progress.append(float(progress))

    def add_cleanup(self, fn: Callable[[], None], after: str = "chain") -> None:
        self.cleanups.append((fn, after))


class FakeSdApi:
    """High-level fake with the same surface as ``CApiV2``.

    It copies tensor bytes exactly like the real setter does, tracks every handle
    and can simulate progress, cancellation and generation failures.
    """

    def __init__(self) -> None:
        self._next_handle = 1000
        self.handles: dict[int, dict[str, object]] = {}
        self.freed: list[tuple[str, int]] = []
        self.last_error_text = "mock error"
        self.progress_callback: object | None = None
        self.progress_cleared = False
        self.progress_calls = 0
        self.cancel_calls: list[tuple[int, int]] = []
        self.fail_status: int | None = None
        self.abort_context: FakeNodeContext | None = None
        self.abort_on_generate = False
        self.generation_count = 0
        self.last_tensor_shape: tuple[int, int, int] | None = None
        self.last_tensor_rgb: np.ndarray | None = None
        self.last_loras: list[list[tuple[bool, float, bytes]]] = []
        self.ctx_options: dict[str, object] = {}
        self.image_options: dict[str, object] = {}
        self.result_handle: int | None = None

    # ------------------------------------------------------------- bookkeeping

    def _alloc(self, kind: str, **payload: object) -> int:
        handle = self._next_handle
        self._next_handle += 1
        payload["kind"] = kind
        payload["freed"] = False
        self.handles[handle] = payload
        return handle

    def _get(self, handle: object) -> dict[str, object]:
        assert handle, "NULL handle"
        payload = self.handles[int(handle)]  # type: ignore[arg-type]
        assert not payload["freed"], f"use after free: {handle}"
        return payload

    def _free(self, handle: object, kind: str) -> None:
        if not handle:
            return
        payload = self.handles[int(handle)]  # type: ignore[arg-type]
        assert payload["kind"] == kind, (payload["kind"], kind)
        payload["freed"] = True
        self.freed.append((kind, int(handle)))  # type: ignore[arg-type]

    def assert_all_freed(self) -> None:
        for handle, payload in self.handles.items():
            assert payload["freed"], f"leaked {payload['kind']} handle {handle}"

    def assert_freed(self, *kinds: str) -> None:
        for handle, payload in self.handles.items():
            if payload["kind"] in kinds:
                assert payload["freed"], f"leaked {payload['kind']} handle {handle}"

    # ----------------------------------------------------------------- options

    def create_ctx_opt(self) -> int:
        return self._alloc("ctx_opt")

    def create_img_gen_opt(self) -> int:
        return self._alloc("img_opt")

    def free_opt(self, opt: object) -> None:
        if not opt:
            return
        payload = self.handles[int(opt)]  # type: ignore[arg-type]
        self._free(opt, str(payload["kind"]))

    def _set(self, opt: object, key: str, value: object) -> int:
        payload = self._get(opt)
        payload[key] = value
        return SD_STATUS_OK

    def try_set_bool(self, opt: object, key: str, value: bool) -> int:
        return self._set(opt, key, bool(value))

    def try_set_int(self, opt: object, key: str, value: int) -> int:
        return self._set(opt, key, int(value))

    def try_set_float(self, opt: object, key: str, value: float) -> int:
        return self._set(opt, key, float(value))

    def try_set_string(self, opt: object, key: str, value: str) -> int:
        return self._set(opt, key, str(value))

    def try_set_tensor(self, opt: object, key: str, tensor: object) -> int:
        source = self._get(tensor)
        return self._set(opt, key, {"rgb": source["rgb"].copy()})  # type: ignore[union-attr]

    def has_set_tensors(self) -> bool:
        return True

    def try_set_tensors(
        self, opt: object, key: str, tensors: list[int] | tuple[int, ...]
    ) -> int:
        items = [{"rgb": self._get(t)["rgb"].copy()} for t in tensors]  # type: ignore[union-attr]
        return self._set(opt, key, items)

    def try_set_loras(
        self,
        opt: object,
        key: str,
        values: object,
        count: int | None = None,
    ) -> int:
        records = [
            (
                bool(record.is_high_noise),
                float(record.multiplier),
                bytes(record.path),
            )
            for record in values  # type: ignore[union-attr]
        ]
        self.last_loras.append(records)
        return self._set(opt, key, records)

    def set_bool(self, opt: object, key: str, value: bool) -> None:
        self._check(self.try_set_bool(opt, key, value))

    def set_int(self, opt: object, key: str, value: int) -> None:
        self._check(self.try_set_int(opt, key, value))

    def set_float(self, opt: object, key: str, value: float) -> None:
        self._check(self.try_set_float(opt, key, value))

    def set_string(self, opt: object, key: str, value: str) -> None:
        self._check(self.try_set_string(opt, key, value))

    def set_tensor(self, opt: object, key: str, tensor: object) -> None:
        self._check(self.try_set_tensor(opt, key, tensor))

    def set_tensors(
        self, opt: object, key: str, tensors: list[int] | tuple[int, ...]
    ) -> None:
        self._check(self.try_set_tensors(opt, key, tensors))

    def set_loras(
        self,
        opt: object,
        key: str,
        values: object,
        count: int | None = None,
    ) -> None:
        self._check(self.try_set_loras(opt, key, values, count))

    # ----------------------------------------------------------------- tensors

    def tensor_create_u8(self, rgb: np.ndarray) -> int:
        array = np.ascontiguousarray(rgb, dtype=np.uint8)
        self.last_tensor_shape = (3, int(array.shape[1]), int(array.shape[0]))
        self.last_tensor_rgb = array.copy()
        return self._alloc("tensor", rgb=array, tensor_type=SD_TENSOR_U8)

    def tensor_free(self, tensor: object) -> None:
        if tensor:
            self._free(tensor, "tensor")

    def read_image_tensor(self, tensor: object) -> np.ndarray:
        payload = self._get(tensor)
        assert payload["kind"] in ("tensor", "borrowed_image")
        return np.asarray(payload["rgb"], dtype=np.uint8).copy()

    # ---------------------------------------------------------------- contexts

    def ctx_create(self, opt: object) -> int:
        options = {
            key: value
            for key, value in self._get(opt).items()
            if key not in ("kind", "freed")
        }
        self.ctx_options = dict(options)
        return self._alloc("ctx", options=options, cancelled=False)

    def ctx_free(self, ctx: object) -> None:
        self._free(ctx, "ctx")

    def supports_image_generation(self, ctx: object) -> bool:
        self._get(ctx)
        return True

    def model_version_name(self, ctx: object) -> str:
        self._get(ctx)
        return "mock-v2"

    def generate_image(self, ctx: object, opt: object) -> int:
        self.generation_count += 1
        ctx_payload = self._get(ctx)
        opt_payload = self._get(opt)
        self.image_options = dict(opt_payload)
        init = opt_payload.get("init_image")
        ref_list = opt_payload.get("ref_images")
        if isinstance(init, dict):
            rgb = np.asarray(init["rgb"], dtype=np.uint8).copy()
        elif isinstance(ref_list, list) and ref_list:
            ref_rgb = np.asarray(ref_list[0]["rgb"], dtype=np.uint8)
            width = int(opt_payload.get("width", ref_rgb.shape[1]))
            height = int(opt_payload.get("height", ref_rgb.shape[0]))
            ys = np.linspace(0, ref_rgb.shape[0] - 1, height).astype(np.int64)
            xs = np.linspace(0, ref_rgb.shape[1] - 1, width).astype(np.int64)
            rgb = np.ascontiguousarray(ref_rgb[ys][:, xs], dtype=np.uint8)
        else:
            raise AssertionError("neither init_image nor ref_images was set")
        self.last_tensor_shape = (3, int(rgb.shape[1]), int(rgb.shape[0]))
        self.last_tensor_rgb = rgb.copy()

        if self.abort_on_generate and self.abort_context is not None:
            self.abort_context.abort_flag = True

        if self.progress_callback is not None:
            progress = SdGenerationProgressT()
            progress.stage = b"sample"
            progress.detail = b""
            progress.unit = b"step"
            progress.sample_pass = 1
            progress.completed = 1
            progress.total = 4
            self.progress_callback(ctypes.pointer(progress), None)  # type: ignore[operator]
            self.progress_calls += 1

        if ctx_payload.get("cancelled"):
            raise SdCppError(SD_STATUS_CANCELLED, "mock cancellation")
        if self.fail_status is not None:
            raise SdCppError(
                self.fail_status,
                _STATUS_NAMES.get(self.fail_status, "mock failure"),
            )

        result = self._alloc(
            "result",
            rgb=rgb,
            result_kind=SD_RESULT_IMAGE,
            borrowed=[],
        )
        self.result_handle = result
        return result

    def cancel_generation(self, ctx: object, mode: int = SD_CANCEL_ALL) -> None:
        payload = self._get(ctx)
        payload["cancelled"] = True
        self.cancel_calls.append((int(ctx), int(mode)))  # type: ignore[arg-type]

    def set_generation_progress_callback(
        self, ctx: object, callback: object, user_data: object = None
    ) -> None:
        self._get(ctx)
        self.progress_callback = callback
        if callback is None:
            self.progress_cleared = True

    def set_log_callback(self, callback: object, user_data: object = None) -> None:
        pass

    def make_progress_callback(self, function: object) -> object:
        return function

    def make_log_callback(self, function: object) -> object:
        return function

    # ----------------------------------------------------------------- results

    def result_kind(self, result: object) -> int:
        return int(self._get(result)["result_kind"])  # type: ignore[arg-type]

    def result_image_count(self, result: object) -> int:
        self._get(result)
        return 1

    def result_get_image(self, result: object, index: int = 0) -> int:
        payload = self._get(result)
        borrowed = self._alloc("borrowed_image", rgb=payload["rgb"])
        payload["borrowed"].append(borrowed)  # type: ignore[union-attr]
        return borrowed

    def result_free(self, result: object) -> None:
        if not result:
            return
        payload = self.handles[int(result)]  # type: ignore[arg-type]
        if payload["freed"]:
            return
        for borrowed in payload["borrowed"]:  # type: ignore[union-attr]
            self.handles[borrowed]["freed"] = True
        payload["freed"] = True
        self.freed.append(("result", int(result)))  # type: ignore[arg-type]

    # ------------------------------------------------------------- diagnostics

    def last_error(self) -> str:
        return self.last_error_text

    def version(self) -> str:
        return "mock-v2"

    def commit(self) -> str:
        return "mock-commit"

    def list_devices(self) -> list[str]:
        return ["mock"]

    def _check(self, status: int) -> None:
        if status != SD_STATUS_OK:
            raise SdCppError(status, self.last_error())


class FakeCtypesLib:
    """Object with attribute-style symbols, like a ctypes CDLL."""

    def __init__(self, names: list[str]) -> None:
        object.__setattr__(
            self,
            "_functions",
            {name: (lambda *args, **kwargs: 0) for name in names},
        )

    def __getattr__(self, name: str) -> object:
        functions = object.__getattribute__(self, "_functions")
        if name in functions:
            return functions[name]
        raise AttributeError(name)


@pytest.fixture()
def gguf_writer() -> Callable[..., Path]:
    return write_gguf


@pytest.fixture()
def fake_context() -> FakeNodeContext:
    return FakeNodeContext()


@pytest.fixture()
def fake_api() -> FakeSdApi:
    return FakeSdApi()


@pytest.fixture()
def ctypes_lib_factory() -> Callable[[list[str]], FakeCtypesLib]:
    return FakeCtypesLib


@pytest.fixture()
def make_model(
    tmp_path: Path,
) -> Callable[..., DiffusionModelSpec]:
    def factory(
        architecture: str | None = "flux",
        *,
        bundle: bool = False,
        loras: tuple[LoraSpec, ...] = (),
        name: str | None = None,
    ) -> DiffusionModelSpec:
        if bundle:
            folder = tmp_path / "bundle"
            folder.mkdir(exist_ok=True)
            (folder / "model_index.json").write_text(
                json.dumps({"_class_name": "KandinskyImageSRPipeline"}),
                encoding="utf-8",
            )
            return DiffusionModelSpec(
                source_kind=ModelSourceKind.MODEL_DIR,
                model_path=folder,
                bundle_dir=folder,
                model_dir=folder,
                model_name=folder.name,
                architecture=architecture,
                loras=loras,
            )
        file_name = name or (
            f"{architecture}.gguf" if architecture else "model.safetensors"
        )
        path = tmp_path / file_name
        path.write_bytes(b"placeholder")
        return DiffusionModelSpec(
            source_kind=ModelSourceKind.FILE,
            model_path=path,
            architecture=architecture,
            loras=loras,
        )

    return factory


@pytest.fixture()
def make_lora(
    tmp_path: Path,
) -> Callable[..., LoraSpec]:
    def factory(name: str, strength: float = 1.0, high_noise: bool = False) -> LoraSpec:
        path = tmp_path / name
        path.write_bytes(b"fake safetensors")
        return LoraSpec(path=path, strength=strength, high_noise=high_noise)

    return factory
