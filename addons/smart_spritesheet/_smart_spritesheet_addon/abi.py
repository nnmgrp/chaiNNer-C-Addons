"""Thin ctypes ABI wrapper around the pure C++20 smart_spritesheet.dll."""

from __future__ import annotations

import ctypes
import json
import shutil
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

FIT_PAD = 0
FIT_RESIZE_UP = 1
FIT_RESIZE_DOWN = 2
FIT_CROP = 3

ORDER_ROW_MAJOR = 0
ORDER_COL_MAJOR = 1

_SS_OK = 0
_EXPECTED_ABI = 1
_DLL_PATH = Path(__file__).resolve().parent / "bin" / "smart_spritesheet.dll"
_LIB: ctypes.CDLL | None = None


class _CSsPlan(ctypes.Structure):
    _fields_ = [
        ("orig_w", ctypes.c_int32),
        ("orig_h", ctypes.c_int32),
        ("fit_w", ctypes.c_int32),
        ("fit_h", ctypes.c_int32),
        ("core_w", ctypes.c_int32),
        ("core_h", ctypes.c_int32),
        ("overlap", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("tile_h", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("cols", ctypes.c_int32),
        ("tile_count", ctypes.c_int32),
        ("fit_mode", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class SmartPlan:
    orig_w: int
    orig_h: int
    fit_w: int
    fit_h: int
    core_w: int
    core_h: int
    overlap: int
    tile_w: int
    tile_h: int
    rows: int
    cols: int
    tile_count: int
    fit_mode: int
    order: int = ORDER_ROW_MAJOR

    def to_c(self) -> _CSsPlan:
        return _CSsPlan(
            orig_w=self.orig_w,
            orig_h=self.orig_h,
            fit_w=self.fit_w,
            fit_h=self.fit_h,
            core_w=self.core_w,
            core_h=self.core_h,
            overlap=self.overlap,
            tile_w=self.tile_w,
            tile_h=self.tile_h,
            rows=self.rows,
            cols=self.cols,
            tile_count=self.tile_count,
            fit_mode=self.fit_mode,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> SmartPlan:
        data = json.loads(raw)
        return cls(**{k: int(data[k]) for k in cls.__dataclass_fields__})


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(
            f"smart_spritesheet.dll not found at {_DLL_PATH}. "
            "Run addons/smart_spritesheet/native/build.ps1 or reinstall the addon."
        )
    lib = ctypes.CDLL(str(_DLL_PATH))
    lib.ss_abi_version.argtypes = []
    lib.ss_abi_version.restype = ctypes.c_int32

    ver = int(lib.ss_abi_version())
    if ver != _EXPECTED_ABI:
        raise RuntimeError(
            f"smart_spritesheet.dll ABI mismatch: got {ver}, expected {_EXPECTED_ABI}"
        )

    f32_ptr = ctypes.POINTER(ctypes.c_float)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)
    plan_ptr = ctypes.POINTER(_CSsPlan)

    lib.ss_compute_plan.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        plan_ptr,
    ]
    lib.ss_compute_plan.restype = ctypes.c_int32

    lib.ss_prepare_canvas_f32.argtypes = [
        f32_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        plan_ptr,
        f32_ptr,
    ]
    lib.ss_prepare_canvas_f32.restype = ctypes.c_int32

    lib.ss_extract_tile_f32.argtypes = [
        f32_ptr,
        ctypes.c_int32,
        plan_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        f32_ptr,
    ]
    lib.ss_extract_tile_f32.restype = ctypes.c_int32

    lib.ss_compute_merge_size.argtypes = [
        plan_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        i32_ptr,
        i32_ptr,
        i32_ptr,
        i32_ptr,
        i32_ptr,
        i32_ptr,
    ]
    lib.ss_compute_merge_size.restype = ctypes.c_int32

    lib.ss_accumulate_tile_f32.argtypes = [
        f32_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        plan_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        f32_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.ss_accumulate_tile_f32.restype = ctypes.c_int32

    lib.ss_resize_f32.argtypes = [
        f32_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        f32_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.ss_resize_f32.restype = ctypes.c_int32

    lib.ss_merge_tiles_f32.argtypes = [
        ctypes.POINTER(f32_ptr),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        plan_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        f32_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.ss_merge_tiles_f32.restype = ctypes.c_int32

    _LIB = lib
    return lib


def has_native() -> bool:
    try:
        _load_lib()
        return True
    except (OSError, RuntimeError):
        return False


def _ensure_hwc_f32(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return contiguous (H, W, C) float32 buffer and whether input was 2D."""
    was_2d = img.ndim == 2
    arr = img[:, :, None] if was_2d else img
    if arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr, was_2d


def compute_plan(
    orig_w: int,
    orig_h: int,
    rows: int,
    cols: int,
    fit_mode: int = FIT_PAD,
    overlap: int = 0,
    order: int = ORDER_ROW_MAJOR,
) -> SmartPlan:
    lib = _load_lib()
    c_plan = _CSsPlan()
    status = int(
        lib.ss_compute_plan(
            orig_w, orig_h, rows, cols, fit_mode, overlap, ctypes.byref(c_plan)
        )
    )
    if status != _SS_OK:
        raise ValueError(f"ss_compute_plan failed (status={status})")
    return SmartPlan(
        orig_w=c_plan.orig_w,
        orig_h=c_plan.orig_h,
        fit_w=c_plan.fit_w,
        fit_h=c_plan.fit_h,
        core_w=c_plan.core_w,
        core_h=c_plan.core_h,
        overlap=c_plan.overlap,
        tile_w=c_plan.tile_w,
        tile_h=c_plan.tile_h,
        rows=c_plan.rows,
        cols=c_plan.cols,
        tile_count=c_plan.tile_count,
        fit_mode=c_plan.fit_mode,
        order=order,
    )


def prepare_canvas(img: np.ndarray, plan: SmartPlan) -> tuple[np.ndarray, bool]:
    lib = _load_lib()
    src, was_2d = _ensure_hwc_f32(img)
    h, w, c = src.shape
    canvas = np.empty((plan.fit_h, plan.fit_w, c), dtype=np.float32)
    c_plan = plan.to_c()
    status = int(
        lib.ss_prepare_canvas_f32(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w,
            h,
            c,
            ctypes.byref(c_plan),
            canvas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    if status != _SS_OK:
        raise RuntimeError(f"ss_prepare_canvas_f32 failed (status={status})")
    return canvas, was_2d


def extract_tile(
    canvas: np.ndarray,
    plan: SmartPlan,
    index: int,
    was_2d: bool = False,
) -> np.ndarray:
    lib = _load_lib()
    c = canvas.shape[2]
    tile = np.empty((plan.tile_h, plan.tile_w, c), dtype=np.float32)
    c_plan = plan.to_c()
    status = int(
        lib.ss_extract_tile_f32(
            canvas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c,
            ctypes.byref(c_plan),
            index,
            plan.order,
            tile.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    if status != _SS_OK:
        raise RuntimeError(f"ss_extract_tile_f32 failed (status={status})")
    return tile[:, :, 0] if was_2d and c == 1 else tile


def compute_merge_size(
    plan: SmartPlan,
    out_tile_w: int,
    out_tile_h: int,
    restore_original: bool = True,
) -> tuple[int, int]:
    lib = _load_lib()
    c_plan = plan.to_c()
    fw, fh = ctypes.c_int32(), ctypes.c_int32()
    mw, mh = ctypes.c_int32(), ctypes.c_int32()
    ox, oy = ctypes.c_int32(), ctypes.c_int32()
    status = int(
        lib.ss_compute_merge_size(
            ctypes.byref(c_plan),
            out_tile_w,
            out_tile_h,
            1 if restore_original else 0,
            ctypes.byref(fw),
            ctypes.byref(fh),
            ctypes.byref(mw),
            ctypes.byref(mh),
            ctypes.byref(ox),
            ctypes.byref(oy),
        )
    )
    if status != _SS_OK:
        raise ValueError(f"ss_compute_merge_size failed (status={status})")
    return int(fw.value), int(fh.value)


def merge_tiles(
    tiles: list[np.ndarray],
    plan: SmartPlan,
    feather_blend: bool = True,
    restore_original: bool = True,
) -> np.ndarray:
    if len(tiles) != plan.tile_count:
        raise ValueError(
            f"Expected {plan.tile_count} tiles ({plan.rows}x{plan.cols}), "
            f"got {len(tiles)}"
        )
    lib = _load_lib()
    norm_tiles: list[np.ndarray] = []
    was_2d_all = True
    for t in tiles:
        arr, was_2d = _ensure_hwc_f32(t)
        was_2d_all = was_2d_all and was_2d
        norm_tiles.append(arr)

    out_h, out_w, c = norm_tiles[0].shape
    for i, arr in enumerate(norm_tiles[1:], start=1):
        if arr.shape != (out_h, out_w, c):
            raise ValueError(
                f"Tile {i} shape {arr.shape} does not match "
                f"tile 0 shape {(out_h, out_w, c)}"
            )

    final_w, final_h = compute_merge_size(plan, out_w, out_h, restore_original)
    dst = np.empty((final_h, final_w, c), dtype=np.float32)

    f32_ptr = ctypes.POINTER(ctypes.c_float)
    ptrs = (f32_ptr * len(norm_tiles))(
        *(arr.ctypes.data_as(f32_ptr) for arr in norm_tiles)
    )
    c_plan = plan.to_c()
    status = int(
        lib.ss_merge_tiles_f32(
            ptrs,
            out_w,
            out_h,
            c,
            ctypes.byref(c_plan),
            plan.order,
            1 if feather_blend else 0,
            1 if restore_original else 0,
            dst.ctypes.data_as(f32_ptr),
            final_w,
            final_h,
        )
    )
    if status != _SS_OK:
        raise RuntimeError(f"ss_merge_tiles_f32 failed (status={status})")
    return dst[:, :, 0] if was_2d_all and c == 1 else dst


class StreamingTileMerger:
    """Low-memory incremental merger that blends each tile on arrival.

    Uses only the single final output buffer for ``PAD`` / ``CROP`` / no-resize
    cases (zero tile list, zero weight buffer, zero unpad copy).
    """

    def __init__(
        self,
        plan: SmartPlan,
        *,
        feather_blend: bool = True,
        restore_original: bool = True,
    ) -> None:
        self.plan = plan
        self.feather_blend = feather_blend
        self.restore_original = restore_original
        self._buf: np.ndarray | None = None
        self._final_w = 0
        self._final_h = 0
        self._merged_w = 0
        self._merged_h = 0
        self._need_resize = False
        self._tile_shape: tuple[int, int, int] | None = None
        self._was_2d_all = True
        self._index = 0

    def push(self, tile: np.ndarray) -> None:
        if self._index >= self.plan.tile_count:
            raise ValueError(
                f"Received more than {self.plan.tile_count} tiles "
                f"({self.plan.rows}x{self.plan.cols})"
            )
        arr, was_2d = _ensure_hwc_f32(tile)
        self._was_2d_all = self._was_2d_all and was_2d
        h, w, c = arr.shape
        lib = _load_lib()

        if self._buf is None:
            self._tile_shape = (h, w, c)
            c_plan = self.plan.to_c()
            fw, fh = ctypes.c_int32(), ctypes.c_int32()
            mw, mh = ctypes.c_int32(), ctypes.c_int32()
            ox, oy = ctypes.c_int32(), ctypes.c_int32()
            status = int(
                lib.ss_compute_merge_size(
                    ctypes.byref(c_plan),
                    w,
                    h,
                    1 if self.restore_original else 0,
                    ctypes.byref(fw),
                    ctypes.byref(fh),
                    ctypes.byref(mw),
                    ctypes.byref(mh),
                    ctypes.byref(ox),
                    ctypes.byref(oy),
                )
            )
            if status != _SS_OK:
                raise ValueError(f"ss_compute_merge_size failed (status={status})")
            self._final_w = int(fw.value)
            self._final_h = int(fh.value)
            self._merged_w = int(mw.value)
            self._merged_h = int(mh.value)
            self._need_resize = (
                self.restore_original
                and self.plan.fit_mode in (FIT_RESIZE_UP, FIT_RESIZE_DOWN)
                and (self._merged_w != self._final_w or self._merged_h != self._final_h)
            )
            buf_w = self._merged_w if self._need_resize else self._final_w
            buf_h = self._merged_h if self._need_resize else self._final_h
            try:
                if self.feather_blend and self.plan.overlap > 0:
                    self._buf = np.zeros((buf_h, buf_w, c), dtype=np.float32)
                else:
                    self._buf = np.empty((buf_h, buf_w, c), dtype=np.float32)
            except MemoryError as exc:
                gb = (buf_w * buf_h * c * 4) / (1024**3)
                raise MemoryError(
                    f"Not enough RAM for Smart Spritesheet Merge buffer "
                    f"{buf_w}x{buf_h}x{c} float32 ({gb:.2f} GiB)"
                ) from exc
        elif (h, w, c) != self._tile_shape:
            raise ValueError(
                f"Tile {self._index} shape {(h, w, c)} does not match "
                f"tile 0 shape {self._tile_shape}"
            )

        assert self._buf is not None
        buf_h, buf_w, _ = self._buf.shape
        c_plan = self.plan.to_c()
        status = int(
            lib.ss_accumulate_tile_f32(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w,
                h,
                c,
                ctypes.byref(c_plan),
                self._index,
                self.plan.order,
                1 if self.feather_blend else 0,
                self._buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                buf_w,
                buf_h,
            )
        )
        if status != _SS_OK:
            raise RuntimeError(f"ss_accumulate_tile_f32 failed (status={status})")
        self._index += 1

    def finalize(self) -> np.ndarray:
        if self._index != self.plan.tile_count or self._buf is None:
            raise ValueError(
                f"Expected {self.plan.tile_count} tiles "
                f"({self.plan.rows}x{self.plan.cols}), got {self._index}"
            )
        buf = self._buf
        self._buf = None
        c = buf.shape[2]
        if self._need_resize:
            lib = _load_lib()
            out = np.empty((self._final_h, self._final_w, c), dtype=np.float32)
            status = int(
                lib.ss_resize_f32(
                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    buf.shape[1],
                    buf.shape[0],
                    c,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._final_w,
                    self._final_h,
                )
            )
            if status != _SS_OK:
                raise RuntimeError(f"ss_resize_f32 failed (status={status})")
            buf = out
        return buf[:, :, 0] if self._was_2d_all and c == 1 else buf


def default_scratch_root() -> Path:
    """Choose a safe scratch folder (prefers chaiNNer-C's backend-storage/temp
    so we never fill a small C: system drive)."""
    # Installed layout: <root>/resources/src/_chainner_addons/smart_spritesheet/abi.py
    here = Path(__file__).resolve()
    if len(here.parents) >= 5:
        portable_root = here.parents[4]
        storage_temp = portable_root / "backend-storage" / "temp"
        if storage_temp.parent.is_dir():
            return storage_temp / "smart_spritesheet"
    return Path(tempfile.gettempdir()) / "chainner_smart_spritesheet"


def _write_recover_bat(bat_path: Path, is_job_dir: bool) -> None:
    """Write a double-clickable UTF-8 Windows .bat recovery helper.

    Uses ``%~dp0`` so non-ASCII (e.g. Cyrillic) job folders never break encoding
    and remain recoverable even if the folder is moved.
    """
    py_exe = sys.executable
    script = Path(__file__).resolve().with_name("recover_merge.py")
    if is_job_dir:
        call_line = '  "%PY%" "%SCRIPT%" "%~dp0." "%~dp0recovered.png"\r\n'
    else:
        call_line = '  "%PY%" "%SCRIPT%" --root "%~dp0."\r\n'
    content = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        f'set "PY={py_exe}"\r\n'
        f'set "SCRIPT={script}"\r\n'
        'set "PYTHONUTF8=1"\r\n'
        'if "%~1"=="" (\r\n'
        f"{call_line}"
        ") else (\r\n"
        '  "%PY%" "%SCRIPT%" "%~1"\r\n'
        ")\r\n"
        "echo.\r\n"
        "pause\r\n"
    )
    try:
        bat_path.write_text(content, encoding="utf-8", newline="")
    except OSError:
        pass


def create_job_cache_dir(base_dir: str | None = "") -> Path:
    cleaned = (base_dir or "").strip()
    root = Path(cleaned) if cleaned else default_scratch_root()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_dir = root / f"job_{stamp}_{uuid.uuid4().hex[:6]}"
    job_dir.mkdir(parents=True, exist_ok=True)
    _write_recover_bat(root / "recover_latest.bat", is_job_dir=False)
    _write_recover_bat(job_dir / "recover.bat", is_job_dir=True)
    return job_dir


def save_cached_tile(
    job_dir: Path, plan: SmartPlan, index: int, tile: np.ndarray
) -> Path:
    if index == 0:
        (job_dir / "plan.json").write_text(plan.to_json(), encoding="utf-8")
    tile_path = job_dir / f"tile_{index:03d}.npy"
    np.save(tile_path, np.ascontiguousarray(tile, dtype=np.float32), allow_pickle=False)
    return tile_path


def cleanup_job_cache_dir(job_dir: Path | None) -> None:
    if job_dir is not None and job_dir.is_dir():
        shutil.rmtree(job_dir, ignore_errors=True)
