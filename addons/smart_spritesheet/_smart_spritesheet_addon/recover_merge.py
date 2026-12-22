"""Crash-safe tile recovery script for Smart Spritesheet Merge.

Usage:
    python recover_merge.py "<job_cache_dir>" "<out.png>" [--no-feather] [--no-restore]

Stitches saved ``tile_*.npy`` files using ``plan.json`` and the pure C++20
``smart_spritesheet.dll`` via ``StreamingTileMerger`` without re-running GPU nodes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Ensure sibling addon package is importable both installed and in-repo.
if __package__:
    from .abi import SmartPlan, StreamingTileMerger, default_scratch_root
else:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR.parent) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR.parent))
    if _THIS_DIR.name == "_smart_spritesheet_addon":
        from _smart_spritesheet_addon.abi import (  # type: ignore[import-not-found]
            SmartPlan,
            StreamingTileMerger,
            default_scratch_root,
        )
    else:
        from smart_spritesheet.abi import (  # type: ignore[import-not-found]
            SmartPlan,
            StreamingTileMerger,
            default_scratch_root,
        )


def find_latest_job_dir(root: Path | None = None) -> Path:
    base = root if root is not None else default_scratch_root()
    if not base.is_dir():
        raise FileNotFoundError(f"Scratch folder not found: {base}")
    candidates = [
        p for p in base.iterdir() if p.is_dir() and (p / "plan.json").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No saved Smart Spritesheet jobs found in: {base}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def recover_job(
    job_dir: Path,
    *,
    feather_blend: bool = True,
    restore_original: bool = True,
) -> np.ndarray:
    plan_path = job_dir / "plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Missing plan.json in {job_dir}")
    plan = SmartPlan.from_json(plan_path.read_text(encoding="utf-8"))
    merger = StreamingTileMerger(
        plan,
        feather_blend=feather_blend,
        restore_original=restore_original,
    )
    for idx in range(plan.tile_count):
        tile_path = job_dir / f"tile_{idx:03d}.npy"
        if not tile_path.is_file():
            raise FileNotFoundError(
                f"Missing tile {idx}/{plan.tile_count - 1}: {tile_path}"
            )
        tile = np.load(tile_path)
        merger.push(tile)
        del tile
    return merger.finalize()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recover and stitch saved Smart Spritesheet tiles."
    )
    parser.add_argument(
        "job_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Folder containing plan.json and tile_*.npy (omit to use newest job)",
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="Output image path (default: <job_dir>/recovered.png)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Scratch root directory to search when job_dir is omitted",
    )
    parser.add_argument(
        "--no-feather", action="store_true", help="Disable cosine feather blending"
    )
    parser.add_argument(
        "--no-restore",
        action="store_true",
        help="Do not unpad/resize to original aspect",
    )
    args = parser.parse_args(argv)

    job_dir = (
        args.job_dir if args.job_dir is not None else find_latest_job_dir(args.root)
    )
    output = args.output if args.output is not None else (job_dir / "recovered.png")
    print(f"JOB: {job_dir}")

    result = recover_job(
        job_dir,
        feather_blend=not args.no_feather,
        restore_original=not args.no_restore,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # chaiNNer-C keeps images in OpenCV BGR / BGRA order in memory.
    # Save via cv2.imencode + Path.write_bytes so Unicode/Cyrillic paths work
    # reliably on Windows (cv2.imwrite fails silently on non-ASCII paths).
    try:
        import cv2  # type: ignore[import-not-found]

        out_u8 = (np.clip(result, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        ext = output.suffix if output.suffix else ".png"
        ok, buf = cv2.imencode(ext, out_u8)
        if not ok:
            raise RuntimeError(f"cv2.imencode failed for {output}")
        output.write_bytes(buf.tobytes())
    except ImportError:
        from PIL import Image

        out = np.clip(result, 0.0, 1.0)
        if out.ndim == 3 and out.shape[2] == 3:
            out = out[:, :, ::-1]
        elif out.ndim == 3 and out.shape[2] == 4:
            out = out[:, :, [2, 1, 0, 3]]
        out_u8 = (out * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(out_u8).save(output)

    print(f"RECOVERED: {output} shape={result.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
