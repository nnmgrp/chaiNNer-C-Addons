"""Safe GGUF metadata probe.

Only the header and metadata key/value pairs are read. Tensor payloads are never
loaded, so probing a multi-gigabyte checkpoint is cheap. The parser supports GGUF
v2 and v3 (v1 used 32-bit string lengths and is rejected explicitly).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# GGUF metadata value types.
_GGUF_UINT8 = 0
_GGUF_INT8 = 1
_GGUF_UINT16 = 2
_GGUF_INT16 = 3
_GGUF_UINT32 = 4
_GGUF_INT32 = 5
_GGUF_FLOAT32 = 6
_GGUF_BOOL = 7
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_UINT64 = 10
_GGUF_INT64 = 11
_GGUF_FLOAT64 = 12

_FIXED_SIZES = {
    _GGUF_UINT8: 1,
    _GGUF_INT8: 1,
    _GGUF_UINT16: 2,
    _GGUF_INT16: 2,
    _GGUF_UINT32: 4,
    _GGUF_INT32: 4,
    _GGUF_FLOAT32: 4,
    _GGUF_BOOL: 1,
    _GGUF_UINT64: 8,
    _GGUF_INT64: 8,
    _GGUF_FLOAT64: 8,
}

_ARCH_KEY = "general.architecture"
_NAME_KEY = "general.name"

# Guard rails for hostile or corrupt files. Values are deliberately generous but
# far below "reads the tensors" size.
MAX_STRING_BYTES = 16 * 1024 * 1024
MAX_ARRAY_ITEMS = 50_000_000
MAX_PAIRS = 10_000_000


class GgufError(ValueError):
    """The file is not a readable GGUF v2/v3 header."""


@dataclass(frozen=True)
class GgufInfo:
    version: int
    architecture: str | None
    name: str | None
    tensor_count: int
    metadata_kv_count: int
    file_size: int


class _Reader:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.offset = 0

    def read(self, size: int) -> bytes:
        if size < 0:
            raise GgufError("negative read size")
        data = self._stream.read(size)
        if len(data) != size:
            raise GgufError(
                f"truncated GGUF header at offset {self.offset}: "
                f"wanted {size} bytes, got {len(data)}"
            )
        self.offset += size
        return data

    def seek(self, size: int) -> None:
        if size < 0:
            raise GgufError("negative skip size")
        self._stream.seek(size, 1)
        self.offset += size

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self, *, keep: bool) -> str | None:
        length = self.u64()
        if length > MAX_STRING_BYTES:
            raise GgufError(
                f"GGUF string of {length} bytes at offset {self.offset} exceeds "
                f"the {MAX_STRING_BYTES}-byte metadata limit"
            )
        if not keep:
            self.seek(length)
            return None
        raw = self.read(length)
        return raw.decode("utf-8", errors="replace")


def _skip_value(reader: _Reader, value_type: int, *, depth: int = 0) -> None:
    if depth > 8:
        raise GgufError("GGUF metadata array nesting is too deep")

    fixed = _FIXED_SIZES.get(value_type)
    if fixed is not None:
        reader.seek(fixed)
        return

    if value_type == _GGUF_STRING:
        reader.string(keep=False)
        return

    if value_type == _GGUF_ARRAY:
        item_type = reader.u32()
        count = reader.u64()
        if count > MAX_ARRAY_ITEMS:
            raise GgufError(f"GGUF array with {count} items is too large")
        # Fixed-size elements can be skipped in one seek.
        item_fixed = _FIXED_SIZES.get(item_type)
        if item_fixed is not None:
            if count * item_fixed > 0x7FFF_FFFF_FFFF:
                raise GgufError("GGUF array byte size overflow")
            reader.seek(count * item_fixed)
            return
        for _ in range(count):
            _skip_value(reader, item_type, depth=depth + 1)
        return

    raise GgufError(f"unknown GGUF metadata value type {value_type}")


def _read_string_value(reader: _Reader, value_type: int) -> str | None:
    if value_type != _GGUF_STRING:
        _skip_value(reader, value_type)
        return None
    return reader.string(keep=True)


def read_gguf_header(path: str | Path) -> GgufInfo:
    """Read only the GGUF header and metadata of ``path``."""

    path = Path(path)
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise GgufError(f"cannot stat GGUF file {path}: {exc}") from exc

    try:
        with path.open("rb") as stream:
            reader = _Reader(stream)
            if reader.read(4) != GGUF_MAGIC:
                raise GgufError(f"{path} is not a GGUF file (bad magic)")
            version = reader.u32()
            if version not in SUPPORTED_VERSIONS:
                raise GgufError(
                    f"unsupported GGUF version {version} in {path}; "
                    f"only v2 and v3 are supported"
                )
            tensor_count = reader.u64()
            kv_count = reader.u64()
            if kv_count > MAX_PAIRS:
                raise GgufError(f"GGUF metadata has too many pairs ({kv_count})")

            architecture: str | None = None
            name: str | None = None
            for _ in range(kv_count):
                key = reader.string(keep=True)
                value_type = reader.u32()
                if key == _ARCH_KEY:
                    architecture = _read_string_value(reader, value_type)
                elif key == _NAME_KEY:
                    name = _read_string_value(reader, value_type)
                else:
                    _skip_value(reader, value_type)
    except OSError as exc:
        raise GgufError(f"cannot read GGUF file {path}: {exc}") from exc

    return GgufInfo(
        version=version,
        architecture=architecture,
        name=name,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
        file_size=file_size,
    )


class ProbeKind(str, Enum):
    GGUF = "gguf"
    BUNDLE = "bundle"
    CHECKPOINT = "checkpoint"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProbeResult:
    kind: ProbeKind
    path: Path
    architecture: str | None = None
    name: str | None = None
    bundle_dir: Path | None = None
    is_diffusers: bool = False
    vae_path: Path | None = None
    clip_l_path: Path | None = None
    t5_path: Path | None = None
    mmproj_path: Path | None = None
    note: str | None = None


_MODEL_SUFFIXES = frozenset({".gguf", ".safetensors", ".ckpt"})
_SCAN_SUBDIRS = (
    "transformer",
    "unet",
    "diffusion_models",
    "vae",
    "text_encoder",
    "text_encoders",
    "clip",
    "llm",
    "mmproj",
    "vision",
)
_TEXT_ENCODER_GGUF_ARCHES = frozenset(
    {
        "qwen2",
        "qwen3",
        "qwen2vl",
        "qwen3vl",
        "qwen25vl",
        "llama",
        "t5",
        "t5encoder",
        "gemma",
        "gemma2",
        "gemma3",
        "mistral",
        "clip",
    }
)
_DIFFUSION_ARCH_HINTS = frozenset(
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


def _iter_directory_weight_files(directory: Path) -> list[Path]:
    """Collect weight files at depth 0 and known component subdirectories."""

    found: list[Path] = []
    seen: set[Path] = set()

    def collect(folder: Path) -> None:
        if not folder.is_dir():
            return
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in _MODEL_SUFFIXES:
                continue
            resolved = entry.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(entry)

    collect(directory)
    for subdir in _SCAN_SUBDIRS:
        collect(directory / subdir)
    return found


def _is_lora_filename(path: Path) -> bool:
    name = path.stem.lower()
    parent = path.parent.name.lower()
    return parent in ("lora", "loras") or "lora" in name


def _classify_component(path: Path, directory: Path, gguf_arch: str | None) -> str:
    """Classify a file inside a model directory into a role."""

    name = path.stem.lower()
    parent = path.parent.name.lower() if path.parent != directory else ""
    arch = (gguf_arch or "").lower()

    if (
        "mmproj" in name
        or parent in ("mmproj", "vision")
        or ("vision" in name and "qwen_image" not in name and "qwen-image" not in name)
    ):
        return "mmproj"

    if (
        parent == "vae"
        or "vae" in name
        or name == "ae"
        or name.startswith(("ae_", "ae-"))
    ):
        return "vae"

    if parent == "clip" or any(
        token in name for token in ("clip_l", "clip-l", "clip_g", "clip-g")
    ):
        return "clip_l"

    is_qwen_dit = "qwen_image" in name or "qwen-image" in name
    if (
        parent in ("text_encoder", "text_encoders", "llm")
        or arch in _TEXT_ENCODER_GGUF_ARCHES
        or (
            not is_qwen_dit
            and any(
                token in name
                for token in (
                    "t5xxl",
                    "t5_xxl",
                    "umt5",
                    "qwen2.5",
                    "qwen2_5",
                    "qwen3",
                    "qwen_3",
                    "qwen-3",
                    "text_encoder",
                    "text-encoder",
                    "gemma",
                    "llama",
                    "mistral",
                )
            )
        )
    ):
        return "t5"

    return "model"


def _probe_non_bundle_directory(directory: Path) -> ProbeResult:
    """Discover a standalone/split GGUF or checkpoint model inside ``directory``."""

    files = [
        candidate
        for candidate in _iter_directory_weight_files(directory)
        if not _is_lora_filename(candidate)
    ]
    if not files:
        return ProbeResult(
            kind=ProbeKind.UNKNOWN,
            path=directory,
            note=(
                "model_index.json и файлы весов (.gguf/.safetensors/.ckpt) "
                "не найдены в каталоге"
            ),
        )

    gguf_infos: dict[Path, GgufInfo | None] = {}
    for candidate in files:
        if candidate.suffix.lower() == ".gguf":
            try:
                gguf_infos[candidate] = read_gguf_header(candidate)
            except GgufError:
                gguf_infos[candidate] = None
        else:
            gguf_infos[candidate] = None

    buckets: dict[str, list[Path]] = {
        "model": [],
        "vae": [],
        "clip_l": [],
        "t5": [],
        "mmproj": [],
    }
    for candidate in files:
        info = gguf_infos[candidate]
        role = _classify_component(
            candidate,
            directory,
            info.architecture if info is not None else None,
        )
        buckets[role].append(candidate)

    if not buckets["model"]:
        return ProbeResult(
            kind=ProbeKind.UNKNOWN,
            path=directory,
            vae_path=buckets["vae"][0] if buckets["vae"] else None,
            clip_l_path=buckets["clip_l"][0] if buckets["clip_l"] else None,
            t5_path=buckets["t5"][0] if buckets["t5"] else None,
            mmproj_path=buckets["mmproj"][0] if buckets["mmproj"] else None,
            note=(
                "В каталоге найдены только вспомогательные компоненты "
                "(VAE/TE/mmproj), но не основной файл модели"
            ),
        )

    def _model_rank(candidate: Path) -> tuple[int, int, int, str]:
        info = gguf_infos[candidate]
        arch = (info.architecture or "").lower() if info is not None else ""
        is_known_diffusion = 1 if arch in _DIFFUSION_ARCH_HINTS else 0
        is_gguf = 1 if candidate.suffix.lower() == ".gguf" else 0
        try:
            size = candidate.stat().st_size
        except OSError:
            size = 0
        return (is_known_diffusion, is_gguf, size, candidate.name.lower())

    primary = max(buckets["model"], key=_model_rank)
    primary_info = gguf_infos[primary]
    primary_arch = (
        primary_info.architecture.lower()
        if primary_info is not None and primary_info.architecture
        else None
    )
    primary_kind = (
        ProbeKind.GGUF if primary.suffix.lower() == ".gguf" else ProbeKind.CHECKPOINT
    )

    return ProbeResult(
        kind=primary_kind,
        path=primary,
        architecture=primary_arch,
        name=primary_info.name if primary_info is not None else directory.name,
        vae_path=buckets["vae"][0] if buckets["vae"] else None,
        clip_l_path=buckets["clip_l"][0] if buckets["clip_l"] else None,
        t5_path=buckets["t5"][0] if buckets["t5"] else None,
        mmproj_path=buckets["mmproj"][0] if buckets["mmproj"] else None,
    )


def _find_bundle_gguf(bundle: Path) -> Path | None:
    """Return the first GGUF anywhere in the shallow bundle layout."""

    candidates: list[Path] = []
    for pattern in ("*.gguf", "transformer/*.gguf", "unet/*.gguf"):
        candidates.extend(sorted(bundle.glob(pattern)))
        if len(candidates) >= 8:
            break
    for candidate in candidates[:8]:
        if candidate.is_file():
            return candidate
    return None


def _bundle_architecture(bundle: Path, model_index: dict[str, object]) -> str:
    gguf = _find_bundle_gguf(bundle)
    if gguf is not None:
        try:
            info = read_gguf_header(gguf)
        except GgufError:
            info = None
        if info is not None and info.architecture:
            return info.architecture.lower()

    class_name = model_index.get("_class_name")
    text = str(class_name or "").lower()
    if "kandinsky" in text and ("sr" in text or "super" in text):
        return "kandinsky-imagesr"
    if "kandinsky" in text:
        return "kandinsky"
    if text:
        return text
    return "diffusers"


def probe_model_path(path: str | Path) -> ProbeResult:
    """Classify a model path without loading model weights."""

    path = Path(path)
    if path.is_dir():
        model_index_path = path / "model_index.json"
        if not model_index_path.is_file():
            return _probe_non_bundle_directory(path)
        try:
            model_index = json.loads(
                model_index_path.read_text(encoding="utf-8", errors="replace")
            )
        except (OSError, json.JSONDecodeError) as exc:
            return ProbeResult(
                kind=ProbeKind.UNKNOWN,
                path=path,
                bundle_dir=path,
                note=f"cannot read model_index.json: {exc}",
            )
        if not isinstance(model_index, dict):
            return ProbeResult(
                kind=ProbeKind.UNKNOWN,
                path=path,
                bundle_dir=path,
                note="model_index.json is not a JSON object",
            )
        return ProbeResult(
            kind=ProbeKind.BUNDLE,
            path=path,
            architecture=_bundle_architecture(path, model_index),
            bundle_dir=path,
            is_diffusers=True,
        )

    suffix = path.suffix.lower()
    if suffix == ".gguf":
        info = read_gguf_header(path)
        return ProbeResult(
            kind=ProbeKind.GGUF,
            path=path,
            architecture=(info.architecture.lower() if info.architecture else None),
            name=info.name,
        )
    if suffix in (".safetensors", ".ckpt"):
        return ProbeResult(kind=ProbeKind.CHECKPOINT, path=path)
    return ProbeResult(
        kind=ProbeKind.UNKNOWN,
        path=path,
        note=f"unsupported model file extension {suffix or '<none>'}",
    )
