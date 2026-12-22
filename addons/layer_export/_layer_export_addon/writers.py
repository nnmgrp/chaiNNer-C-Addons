"""Zero-pip binary writers for Adobe PSB/PSD and Krita KRA archives."""

from __future__ import annotations

import os
import struct
import xml.sax.saxutils as saxutils
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np

from .stack import LayerItem, LayerStack

_MAX_PSD_DIM = 30_000
_MAX_PSD_BYTES = 1_950_000_000
_COMP_RAW = 0
_COMP_RLE = 1
_COMP_ZIP = 2
_COMPRESSION_MAP = {
    "raw": _COMP_RAW,
    "rle": _COMP_RLE,
    "zip": _COMP_ZIP,
}


def _packbits_encode_row(row: bytes) -> bytes:
    """Fast PackBits (TIFF/PSD RLE) encoder operating on Python bytes."""
    n = len(row)
    if n == 0:
        return b""
    out = bytearray()
    i = 0
    while i < n:
        # Check for a run of >= 3 identical bytes.
        run_end = i + 1
        b0 = row[i]
        limit = min(n, i + 128)
        while run_end < limit and row[run_end] == b0:
            run_end += 1
        if run_end - i >= 3:
            out.append((257 - (run_end - i)) & 0xFF)
            out.append(b0)
            i = run_end
            continue
        # Otherwise gather up to 128 literal bytes, stopping before a run of >= 3.
        lit_start = i
        lit_limit = min(n, i + 128)
        i += 1
        while i < lit_limit:
            if i + 2 < n and row[i] == row[i + 1] and row[i] == row[i + 2]:
                break
            i += 1
        count = i - lit_start
        out.append(count - 1)
        out.extend(row[lit_start:i])
    return bytes(out)


def _encode_plane_rle(plane: np.ndarray, *, is_psb: bool) -> bytes:
    h, w = plane.shape
    c_plane = np.ascontiguousarray(plane, dtype=np.uint8)
    raw = c_plane.tobytes()
    counts: list[int] = []
    chunks: list[bytes] = []
    for y in range(h):
        enc = _packbits_encode_row(raw[y * w : (y + 1) * w])
        counts.append(len(enc))
        chunks.append(enc)
    fmt = f">{h}I" if is_psb else f">{h}H"
    return struct.pack(">H", _COMP_RLE) + struct.pack(fmt, *counts) + b"".join(chunks)


def _encode_plane(plane: np.ndarray, compression: int, *, is_psb: bool) -> bytes:
    c_plane = np.ascontiguousarray(plane, dtype=np.uint8)
    if compression == _COMP_RAW:
        return struct.pack(">H", _COMP_RAW) + c_plane.tobytes()
    if compression == _COMP_RLE:
        return _encode_plane_rle(c_plane, is_psb=is_psb)
    if compression == _COMP_ZIP:
        return struct.pack(">H", _COMP_ZIP) + zlib.compress(c_plane.tobytes(), level=1)
    raise ValueError(f"Unsupported PSD/PSB compression code: {compression}")


def _pad_to(data: bytes, align: int) -> bytes:
    rem = len(data) % align
    if rem == 0:
        return data
    return data + b"\x00" * (align - rem)


def _psd_pascal_string(name: str, align: int = 4) -> bytes:
    encoded = name.encode("ascii", errors="replace")[:255]
    raw = bytes((len(encoded),)) + encoded
    return _pad_to(raw, align)


def _psd_luni_block(name: str) -> bytes:
    utf16 = name.encode("utf-16-be")
    payload = _pad_to(struct.pack(">I", len(name)) + utf16, 4)
    return b"8BIMluni" + struct.pack(">I", len(payload)) + payload


def _psd_resource_block(res_id: int, data: bytes) -> bytes:
    padded = _pad_to(data, 2)
    return (
        b"8BIM"
        + struct.pack(">H", res_id)
        + b"\x00\x00"
        + struct.pack(">I", len(data))
        + padded
    )


def _build_image_resources(
    dpi: float | None,
    guides_v: tuple[float, ...],
    guides_h: tuple[float, ...],
    add_guides: bool,
) -> bytes:
    blocks = bytearray()
    if dpi is not None and dpi > 0.0:
        fixed = int(round(float(dpi) * 65536.0))
        res_info = struct.pack(">IHH IHH", fixed, 1, 1, fixed, 1, 1)
        blocks.extend(_psd_resource_block(1005, res_info))
    if add_guides and (guides_v or guides_h):
        guide_bytes = bytearray()
        count = len(guides_v) + len(guides_h)
        # Grid header: version=1, 18pt cycle in 1/32 px (576), guide count.
        guide_bytes.extend(struct.pack(">IIII", 1, 576, 576, count))
        for x in guides_v:
            guide_bytes.extend(struct.pack(">iB", int(round(x * 32.0)), 0))
        for y in guides_h:
            guide_bytes.extend(struct.pack(">iB", int(round(y * 32.0)), 1))
        blocks.extend(_psd_resource_block(1032, bytes(guide_bytes)))
    return struct.pack(">I", len(blocks)) + bytes(blocks)


def _layer_planes_rgb_order(
    layer: LayerItem, color_mode: str
) -> list[tuple[int, np.ndarray]]:
    """Return ``(channel_id, 2D uint8 plane)`` list in PSD order."""
    if color_mode == "gray":
        if layer.has_alpha:
            return [(-1, layer.data[:, :, 1]), (0, layer.data[:, :, 0])]
        gray = layer.data if layer.data.ndim == 2 else layer.data[:, :, 0]
        return [(0, gray)]
    # OpenCV BGR/BGRA -> Photoshop R, G, B (and optional Alpha id=-1).
    planes: list[tuple[int, np.ndarray]] = []
    if layer.has_alpha:
        planes.append((-1, layer.data[:, :, 3]))
    planes.append((0, layer.data[:, :, 2]))
    planes.append((1, layer.data[:, :, 1]))
    planes.append((2, layer.data[:, :, 0]))
    return planes


def _composite_stack(stack: LayerStack) -> np.ndarray:
    """Flatten LayerStack bottom-to-top into OpenCV BGR/Gray uint8."""
    base = stack.layers[0]
    if (
        base.offset_x == 0
        and base.offset_y == 0
        and base.width == stack.width
        and base.height == stack.height
    ):
        if stack.color_mode == "gray":
            canvas = (base.data if base.data.ndim == 2 else base.data[:, :, 0]).copy()
        else:
            canvas = base.data[:, :, :3].copy()
    else:
        shape = (
            (stack.height, stack.width)
            if stack.color_mode == "gray"
            else (stack.height, stack.width, 3)
        )
        canvas = np.full(shape, 255, dtype=np.uint8)
        x0, y0 = base.offset_x, base.offset_y
        if stack.color_mode == "gray":
            g = base.data if base.data.ndim == 2 else base.data[:, :, 0]
            canvas[y0 : y0 + base.height, x0 : x0 + base.width] = g
        else:
            canvas[y0 : y0 + base.height, x0 : x0 + base.width] = base.data[:, :, :3]

    for layer in stack.layers[1:]:
        x0 = max(0, layer.offset_x)
        y0 = max(0, layer.offset_y)
        x1 = min(stack.width, layer.offset_x + layer.width)
        y1 = min(stack.height, layer.offset_y + layer.height)
        if x1 <= x0 or y1 <= y0:
            continue
        lx0, ly0 = x0 - layer.offset_x, y0 - layer.offset_y
        lx1, ly1 = lx0 + (x1 - x0), ly0 + (y1 - y0)
        if stack.color_mode == "gray":
            dst = canvas[y0:y1, x0:x1]
            if layer.has_alpha:
                fg = layer.data[ly0:ly1, lx0:lx1, 0].astype(np.float32)
                a = layer.data[ly0:ly1, lx0:lx1, 1].astype(np.float32) * (1.0 / 255.0)
                blended = fg * a + dst.astype(np.float32) * (1.0 - a)
                canvas[y0:y1, x0:x1] = np.clip(blended + 0.5, 0.0, 255.0).astype(
                    np.uint8
                )
            else:
                g = layer.data[ly0:ly1, lx0:lx1]
                canvas[y0:y1, x0:x1] = g if g.ndim == 2 else g[:, :, 0]
        else:
            dst = canvas[y0:y1, x0:x1]
            if layer.has_alpha:
                fg = layer.data[ly0:ly1, lx0:lx1, :3].astype(np.float32)
                a = layer.data[ly0:ly1, lx0:lx1, 3:4].astype(np.float32) * (1.0 / 255.0)
                blended = fg * a + dst.astype(np.float32) * (1.0 - a)
                canvas[y0:y1, x0:x1] = np.clip(blended + 0.5, 0.0, 255.0).astype(
                    np.uint8
                )
            else:
                canvas[y0:y1, x0:x1] = layer.data[ly0:ly1, lx0:lx1, :3]
    return canvas


def _write_atomic(target: Path, write_fn) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        write_fn(tmp)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return target


def _write_psd_stream(
    fh: BinaryIO,
    stack: LayerStack,
    *,
    is_psb: bool,
    compression_code: int,
    dpi: float | None,
    add_guides: bool,
) -> None:
    color_mode_code = 1 if stack.color_mode == "gray" else 3
    num_channels = 1 if stack.color_mode == "gray" else 3
    version = 2 if is_psb else 1
    len_fmt = ">Q" if is_psb else ">I"

    # 1. File header (26 bytes).
    fh.write(
        struct.pack(
            ">4sH6sHIIHH",
            b"8BPS",
            version,
            b"\x00" * 6,
            num_channels,
            stack.height,
            stack.width,
            8,
            color_mode_code,
        )
    )
    # 2. Color mode data (empty).
    fh.write(struct.pack(">I", 0))
    # 3. Image resources (DPI 1005 + Guides 1032).
    eff_dpi = stack.dpi if dpi is None else (dpi if dpi > 0 else None)
    fh.write(
        _build_image_resources(eff_dpi, stack.guides_v, stack.guides_h, add_guides)
    )

    # 4. Layer and mask information.
    records = bytearray()
    channel_payloads: list[bytes] = []
    records.extend(struct.pack(">h", len(stack.layers)))
    for layer in stack.layers:
        top = int(layer.offset_y)
        left = int(layer.offset_x)
        bottom = top + layer.height
        right = left + layer.width
        planes = _layer_planes_rgb_order(layer, stack.color_mode)
        records.extend(struct.pack(">iiiiH", top, left, bottom, right, len(planes)))
        for ch_id, plane in planes:
            encoded = _encode_plane(plane, compression_code, is_psb=is_psb)
            records.extend(struct.pack(">h", ch_id))
            records.extend(struct.pack(len_fmt, len(encoded)))
            channel_payloads.append(encoded)
        # Blend mode=norm, opacity=255, clipping=0, flags=0 (visible), filler=0.
        records.extend(struct.pack(">4s4sBBBB", b"8BIM", b"norm", 255, 0, 0, 0))
        extra = bytearray()
        extra.extend(struct.pack(">I", 0))  # mask data
        extra.extend(struct.pack(">I", 0))  # blending ranges
        extra.extend(_psd_pascal_string(layer.name, align=4))
        extra.extend(_psd_luni_block(layer.name))
        records.extend(struct.pack(">I", len(extra)))
        records.extend(extra)

    layer_info_size = len(records) + sum(len(p) for p in channel_payloads)
    pad_byte = b"\x00" if (layer_info_size & 1) else b""
    layer_info_padded = layer_info_size + len(pad_byte)
    len_size = 8 if is_psb else 4
    global_mask = struct.pack(">I", 0)
    layer_mask_total = len_size + layer_info_padded + len(global_mask)

    if not is_psb and layer_mask_total > _MAX_PSD_BYTES:
        raise ValueError(
            "Output exceeds classic PSD 2 GB limit; use PSB (Large Photoshop) format."
        )

    fh.write(struct.pack(len_fmt, layer_mask_total))
    fh.write(struct.pack(len_fmt, layer_info_padded))
    fh.write(records)
    for payload in channel_payloads:
        fh.write(payload)
    if pad_byte:
        fh.write(pad_byte)
    fh.write(global_mask)

    # 5. Merged Image Data (Photoshop expects RAW=0 or RLE=1 here, never ZIP=2).
    composite = _composite_stack(stack)
    comp_mode = _COMP_RAW if compression_code == _COMP_RAW else _COMP_RLE
    if stack.color_mode == "gray":
        comp_planes = [composite if composite.ndim == 2 else composite[:, :, 0]]
    else:
        comp_planes = [composite[:, :, 2], composite[:, :, 1], composite[:, :, 0]]
    fh.write(struct.pack(">H", comp_mode))
    if comp_mode == _COMP_RAW:
        for pl in comp_planes:
            fh.write(np.ascontiguousarray(pl, dtype=np.uint8).tobytes())
    else:
        counts: list[int] = []
        rows_encoded: list[bytes] = []
        h = stack.height
        w = stack.width
        for pl in comp_planes:
            raw = np.ascontiguousarray(pl, dtype=np.uint8).tobytes()
            for y in range(h):
                enc = _packbits_encode_row(raw[y * w : (y + 1) * w])
                counts.append(len(enc))
                rows_encoded.append(enc)
        cnt_fmt = f">{len(counts)}I" if is_psb else f">{len(counts)}H"
        fh.write(struct.pack(cnt_fmt, *counts))
        for enc in rows_encoded:
            fh.write(enc)


def write_psd_or_psb(
    stack: LayerStack,
    output_path: str | Path,
    *,
    fmt: str = "psb",
    compression: str = "zip",
    dpi: float | None = None,
    add_guides: bool = True,
) -> Path:
    """Write a LayerStack to Adobe ``.psb`` (v2) or ``.psd`` (v1)."""
    fmt_key = fmt.lower()
    if fmt_key not in ("psd", "psb"):
        raise ValueError(f"fmt must be 'psd' or 'psb', got {fmt!r}")
    is_psb = fmt_key == "psb"
    if not is_psb and (stack.width > _MAX_PSD_DIM or stack.height > _MAX_PSD_DIM):
        raise ValueError(
            f"Image {stack.width}x{stack.height} exceeds classic PSD 30000 px limit; "
            "use PSB format."
        )
    comp_key = compression.lower()
    if comp_key not in _COMPRESSION_MAP:
        raise ValueError(
            f"Unknown compression {compression!r}; expected {list(_COMPRESSION_MAP)}"
        )
    comp_code = _COMPRESSION_MAP[comp_key]
    target = Path(output_path)

    def _do_write(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            _write_psd_stream(
                fh,
                stack,
                is_psb=is_psb,
                compression_code=comp_code,
                dpi=dpi,
                add_guides=add_guides,
            )

    return _write_atomic(target, _do_write)


def _encode_krita_tiles(layer: LayerItem, color_mode: str) -> bytes:
    """Encode a layer into Krita VERSION 2 64x64 UNCOMPRESSED tiles (BGRA/GA)."""
    tw, th = 64, 64
    if color_mode == "gray":
        pixel_size = 2
        if layer.has_alpha:
            full = np.ascontiguousarray(layer.data, dtype=np.uint8)
        else:
            g = layer.data if layer.data.ndim == 2 else layer.data[:, :, 0]
            a = np.full(g.shape, 255, dtype=np.uint8)
            full = np.ascontiguousarray(np.dstack((g, a)), dtype=np.uint8)
    else:
        pixel_size = 4
        if layer.has_alpha:
            full = np.ascontiguousarray(layer.data[:, :, :4], dtype=np.uint8)
        else:
            a = np.full(layer.data.shape[:2], 255, dtype=np.uint8)
            full = np.ascontiguousarray(
                np.dstack((layer.data[:, :, :3], a)), dtype=np.uint8
            )

    lh, lw = full.shape[:2]
    # Krita tile coords are multiples of 64 aligned relative to layer origin (0,0);
    # maindoc.xml shifts the layer by x=offset_x, y=offset_y.
    tiles: list[tuple[int, int, bytes]] = []
    for ty in range(0, lh, th):
        y1 = min(lh, ty + th)
        sh = y1 - ty
        for tx in range(0, lw, tw):
            x1 = min(lw, tx + tw)
            sw = x1 - tx
            sub = full[ty:y1, tx:x1]
            if not np.any(sub[:, :, pixel_size - 1]):
                continue
            tile = np.zeros((th, tw, pixel_size), dtype=np.uint8)
            tile[:sh, :sw] = sub
            tiles.append((tx, ty, tile.tobytes()))

    header = (
        "VERSION 2\n"
        f"TILEWIDTH {tw}\n"
        f"TILEHEIGHT {th}\n"
        f"PIXELSIZE {pixel_size}\n"
        f"DATA {len(tiles)}\n"
    ).encode("ascii")
    out = bytearray(header)
    for tx, ty, payload in tiles:
        out.extend(f"{tx},{ty},UNCOMPRESSED,{len(payload)}\n".encode("ascii"))
        out.extend(payload)
    return bytes(out)


def _thumb_png(img_u8: np.ndarray, max_dim: int) -> bytes:
    h, w = img_u8.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(w, h)))
    if scale < 1.0:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        small = cv2.resize(img_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        small = img_u8
    ok, buf = cv2.imencode(".png", small)
    if not ok:
        raise RuntimeError("Failed to encode KRA preview PNG")
    return buf.tobytes()


def write_kra(
    stack: LayerStack,
    output_path: str | Path,
    *,
    dpi: float | None = None,
    add_guides: bool = True,
    compress_level: int = 1,
) -> Path:
    """Write a LayerStack to Krita ``.kra`` archive (zero-pip ZIP/Deflate)."""
    target = Path(output_path)
    doc_name = "document"
    eff_dpi = stack.dpi if dpi is None else (dpi if dpi > 0 else None)
    res = float(eff_dpi) if eff_dpi is not None else 72.0
    if stack.color_mode == "gray":
        cs_name = "GRAYA"
        profile_name = "Gray-D50-elle-V2-g10.icc"
    else:
        cs_name = "RGBA"
        profile_name = "sRGB-elle-V2-srgbtrc.icc"

    # Krita lists layers top-to-bottom in maindoc.xml (opposite of PSD).
    layer_xml_lines: list[str] = []
    layer_entries: list[tuple[str, bytes]] = []
    for idx, layer in enumerate(reversed(stack.layers)):
        fname = f"layer{idx}"
        esc_name = saxutils.quoteattr(layer.name)
        layer_xml_lines.append(
            f'      <layer name={esc_name} filename="{fname}" '
            f'nodetype="paintlayer" colorspacename="{cs_name}" '
            f'opacity="255" visible="1" locked="0" compositeop="normal" '
            f'x="{int(layer.offset_x)}" y="{int(layer.offset_y)}" '
            f'channelflags="" channellockflags="" collapsed="0" '
            f'onionSkin="0" colorlabel="0" intimeline="0"/>'
        )
        layer_entries.append(
            (f"{doc_name}/layers/{fname}", _encode_krita_tiles(layer, stack.color_mode))
        )

    guides_xml = ""
    if add_guides and (stack.guides_v or stack.guides_h):
        h_vals = " ".join(f"{v:.2f}" for v in stack.guides_h)
        v_vals = " ".join(f"{v:.2f}" for v in stack.guides_v)
        guides_xml = (
            "\n    <guides>\n"
            f"      <horizontal>{h_vals}</horizontal>\n"
            f"      <vertical>{v_vals}</vertical>\n"
            "    </guides>"
        )

    maindoc = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE DOC PUBLIC '-//KDE//DTD krita 2.0//EN' "
        "'http://www.calligra.org/DTD/krita-2.0.dtd'>\n"
        '<DOC xmlns="http://www.calligra.org/DTD/krita" editor="Krita" '
        'syntaxVersion="2.0" kritaVersion="5.2.0">\n'
        f'  <IMAGE name="{doc_name}" mime="application/x-kra" '
        f'width="{stack.width}" height="{stack.height}" '
        f'colorspacename="{cs_name}" profile="{profile_name}" '
        f'x-res="{res:.4f}" y-res="{res:.4f}" description="">\n'
        "    <layers>\n"
        + "\n".join(layer_xml_lines)
        + "\n    </layers>"
        + guides_xml
        + "\n  </IMAGE>\n</DOC>\n"
    ).encode("utf-8")

    docinfo = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE document-info PUBLIC '-//KDE//DTD document-info 1.1//EN' "
        "'http://www.calligra.org/DTD/document-info-1.1.dtd'>\n"
        '<document-info xmlns="http://www.calligra.org/DTD/document-info">\n'
        "  <about><title>Panel Layers</title></about>\n"
        "</document-info>\n"
    ).encode("utf-8")

    composite = _composite_stack(stack)
    merged_png = _thumb_png(composite, 1024)
    preview_png = _thumb_png(composite, 256)

    def _do_write(tmp: Path) -> None:
        with zipfile.ZipFile(
            tmp,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=max(0, min(9, int(compress_level))),
        ) as zf:
            # mimetype MUST be first and stored uncompressed per KRA spec.
            zf.writestr(
                "mimetype", b"application/x-kra", compress_type=zipfile.ZIP_STORED
            )
            zf.writestr("maindoc.xml", maindoc)
            zf.writestr("documentinfo.xml", docinfo)
            zf.writestr("mergedimage.png", merged_png)
            zf.writestr("preview.png", preview_png)
            for arcname, payload in layer_entries:
                zf.writestr(arcname, payload)

    return _write_atomic(target, _do_write)
