"""Unit and binary roundtrip tests for addons/layer_export (PSD / PSB / KRA)."""

from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from _layer_export_addon.stack import LayerItem, LayerStack, build_panel_layers
from _layer_export_addon.writers import write_kra, write_psd_or_psb


def _packbits_decode(data: bytes, expected_len: int) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    while i < n and len(out) < expected_len:
        header = data[i]
        i += 1
        if header < 128:
            count = header + 1
            out.extend(data[i : i + count])
            i += count
        elif header > 128:
            count = 257 - header
            out.extend(bytes((data[i],)) * count)
            i += 1
    assert len(out) == expected_len
    return bytes(out)


def _parse_psd_header_and_resources(raw: bytes, *, expect_psb: bool) -> dict:
    sig, ver, _, channels, height, width, depth, mode = struct.unpack_from(
        ">4sH6sHIIHH", raw, 0
    )
    assert sig == b"8BPS"
    assert ver == (2 if expect_psb else 1)
    assert depth == 8
    pos = 26
    (color_len,) = struct.unpack_from(">I", raw, pos)
    pos += 4 + color_len
    (res_len,) = struct.unpack_from(">I", raw, pos)
    pos += 4
    res_end = pos + res_len
    resources: dict[int, bytes] = {}
    while pos < res_end:
        rsig, rid = struct.unpack_from(">4sH", raw, pos)
        assert rsig == b"8BIM"
        pos += 6
        name_len = raw[pos]
        pos += 1 + name_len
        if (1 + name_len) % 2 != 0:
            pos += 1
        (data_len,) = struct.unpack_from(">I", raw, pos)
        pos += 4
        resources[rid] = raw[pos : pos + data_len]
        pos += data_len + (data_len % 2)
    assert pos == res_end

    len_fmt = ">Q" if expect_psb else ">I"
    len_sz = 8 if expect_psb else 4
    (lm_len,) = struct.unpack_from(len_fmt, raw, pos)
    pos += len_sz
    lm_end = pos + lm_len
    (li_len,) = struct.unpack_from(len_fmt, raw, pos)
    pos += len_sz
    li_start = pos
    (layer_count,) = struct.unpack_from(">h", raw, pos)
    pos += 2
    records = []
    for _ in range(layer_count):
        top, left, bottom, right, nch = struct.unpack_from(">iiiiH", raw, pos)
        pos += 18
        ch_info = []
        for _ in range(nch):
            (cid,) = struct.unpack_from(">h", raw, pos)
            pos += 2
            (clen,) = struct.unpack_from(len_fmt, raw, pos)
            pos += len_sz
            ch_info.append((cid, clen))
        bsig, bkey, opacity, clipping, flags, filler = struct.unpack_from(
            ">4s4sBBBB", raw, pos
        )
        assert bsig == b"8BIM" and bkey == b"norm"
        assert opacity == 255 and clipping == 0 and flags == 0 and filler == 0
        pos += 12
        (extra_len,) = struct.unpack_from(">I", raw, pos)
        pos += 4
        extra = raw[pos : pos + extra_len]
        pos += extra_len
        # Decode Pascal name + optional luni Unicode name.
        m_len, b_len = struct.unpack_from(">II", extra, 0)
        epos = 4 + m_len + 4 + b_len
        pname_len = extra[epos]
        pname = extra[epos + 1 : epos + 1 + pname_len].decode("ascii")
        epos += 1 + pname_len
        rem = (1 + pname_len) % 4
        if rem:
            epos += 4 - rem
        uni_name = pname
        if epos + 12 <= len(extra) and extra[epos : epos + 8] == b"8BIMluni":
            (luni_len,) = struct.unpack_from(">I", extra, epos + 8)
            (nchars,) = struct.unpack_from(">I", extra, epos + 12)
            uni_name = extra[epos + 16 : epos + 16 + 2 * nchars].decode("utf-16-be")
            assert luni_len >= 4 + 2 * nchars
        records.append(
            {
                "rect": (top, left, bottom, right),
                "channels": ch_info,
                "name": uni_name,
            }
        )

    layer_planes = []
    for rec in records:
        top, left, bottom, right = rec["rect"]
        bh, bw = bottom - top, right - left
        planes = {}
        for cid, clen in rec["channels"]:
            chunk = raw[pos : pos + clen]
            pos += clen
            (comp,) = struct.unpack_from(">H", chunk, 0)
            body = chunk[2:]
            if comp == 0:
                plane_bytes = body
            elif comp == 1:
                cfmt = f">{bh}I" if expect_psb else f">{bh}H"
                csz = bh * (4 if expect_psb else 2)
                row_counts = struct.unpack_from(cfmt, body, 0)
                rpos = csz
                parts = []
                for rc in row_counts:
                    parts.append(_packbits_decode(body[rpos : rpos + rc], bw))
                    rpos += rc
                plane_bytes = b"".join(parts)
            elif comp == 2:
                plane_bytes = zlib.decompress(body)
            else:
                raise AssertionError(f"Unexpected compression {comp}")
            planes[cid] = np.frombuffer(plane_bytes, dtype=np.uint8).reshape((bh, bw))
        layer_planes.append(planes)

    pos = li_start + li_len
    (global_mask_len,) = struct.unpack_from(">I", raw, pos)
    pos += 4 + global_mask_len
    assert pos == lm_end

    # Parse merged image data section.
    (img_comp,) = struct.unpack_from(">H", raw, pos)
    pos += 2
    assert img_comp in (0, 1)
    if img_comp == 0:
        merged_bytes = raw[pos:]
        assert len(merged_bytes) == channels * height * width
        merged = np.frombuffer(merged_bytes, dtype=np.uint8).reshape(
            (channels, height, width)
        )
    else:
        total_rows = channels * height
        cfmt = f">{total_rows}I" if expect_psb else f">{total_rows}H"
        csz = total_rows * (4 if expect_psb else 2)
        row_counts = struct.unpack_from(cfmt, raw, pos)
        pos += csz
        parts = []
        for rc in row_counts:
            parts.append(_packbits_decode(raw[pos : pos + rc], width))
            pos += rc
        assert pos == len(raw)
        merged = np.frombuffer(b"".join(parts), dtype=np.uint8).reshape(
            (channels, height, width)
        )

    return {
        "width": width,
        "height": height,
        "channels": channels,
        "mode": mode,
        "resources": resources,
        "records": records,
        "planes": layer_planes,
        "merged": merged,
    }


def _sample_meta_and_image() -> tuple[np.ndarray, dict]:
    w, h = 240, 200
    img = np.full((h, w, 3), 0.90, dtype=np.float32)
    pts = np.array([[40, 30], [190, 38], [186, 162], [36, 156]], dtype=np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, (0.04, 0.04, 0.04), 6)
    # Paint a distinct BGR color marker inside the panel (B=20, G=100, R=220).
    img[70:110, 90:130] = (20.0 / 255.0, 100.0 / 255.0, 220.0 / 255.0)
    meta = {
        "schema_version": 2,
        "image": {"width": w, "height": h, "dpi": 2400.0},
        "coords": {"origin": "top_left", "y_axis": "down", "positive_angle": "ccw"},
        "decision": {"mode": "panels", "source": "auto_panels"},
        "panels": {
            "count": 1,
            "pad_px": 8.0,
            "erase_old_edges": True,
            "panels": [
                {
                    "id": 1,
                    "src_quad": [
                        [40.0, 30.0],
                        [190.0, 38.0],
                        [36.0, 156.0],
                        [186.0, 162.0],
                    ],
                    "dst_quad": [
                        [38.0, 34.0],
                        [188.0, 34.0],
                        [38.0, 159.0],
                        [188.0, 159.0],
                    ],
                    "corners_deg": [89.0, 91.0, 91.0, 89.0],
                    "max_dev_deg": 1.0,
                }
            ],
        },
    }
    return img, meta


@pytest.mark.parametrize("fmt", ["psb", "psd"])
@pytest.mark.parametrize("compression", ["zip", "rle", "raw"])
def test_psd_psb_binary_roundtrip_rgb_guides_dpi_cyrillic(
    tmp_path: Path, fmt: str, compression: str
) -> None:
    img, meta = _sample_meta_and_image()
    stack = build_panel_layers(
        img,
        meta,
        color_mode="rgb",
        erase_old_edges=True,
        interpolation="bilinear",
        include_guides=True,
        dpi=2400.0,
    )
    assert len(stack.layers) == 2
    assert stack.layers[0].name == "base"
    assert stack.layers[1].name == "panel_1"
    # ROI layer must be strictly smaller than the full 240x200 canvas.
    assert stack.layers[1].width < 240 and stack.layers[1].height < 200

    # Replace panel name with Cyrillic to exercise `luni` UTF-16BE storage.
    cyr_layers = (
        stack.layers[0],
        LayerItem(
            name="Рамка_1",
            offset_x=stack.layers[1].offset_x,
            offset_y=stack.layers[1].offset_y,
            data=stack.layers[1].data,
            has_alpha=True,
        ),
    )
    cyr_stack = LayerStack(
        width=stack.width,
        height=stack.height,
        color_mode=stack.color_mode,
        layers=cyr_layers,
        dpi=2400.0,
        guides_v=stack.guides_v,
        guides_h=stack.guides_h,
    )
    out = tmp_path / "Экспорт" / f"страница.{fmt}"
    write_psd_or_psb(cyr_stack, out, fmt=fmt, compression=compression, add_guides=True)
    assert out.is_file()

    parsed = _parse_psd_header_and_resources(
        out.read_bytes(), expect_psb=(fmt == "psb")
    )
    assert parsed["width"] == 240 and parsed["height"] == 200
    assert parsed["channels"] == 3 and parsed["mode"] == 3
    assert [r["name"] for r in parsed["records"]] == ["base", "Рамка_1"]

    # Check DPI resource 1005 == 2400 PPI.
    h_res = struct.unpack_from(">I", parsed["resources"][1005], 0)[0]
    assert h_res == 2400 * 65536

    # Check Guides resource 1032 (2 vertical + 2 horizontal edges of panel 1).
    g_raw = parsed["resources"][1032]
    ver, _, _, gcount = struct.unpack_from(">IIII", g_raw, 0)
    assert ver == 1 and gcount == 4
    guides = [struct.unpack_from(">iB", g_raw, 16 + 5 * i) for i in range(gcount)]
    v_locs = [loc / 32.0 for loc, d in guides if d == 0]
    h_locs = [loc / 32.0 for loc, d in guides if d == 1]
    assert v_locs == pytest.approx([38.0, 188.0], abs=0.1)
    assert h_locs == pytest.approx([34.0, 159.0], abs=0.1)

    # Verify BGR -> RGB channel order inside the merged composite marker patch.
    # (R=220, G=100, B=20)
    merged = parsed["merged"]
    sample_rgb = tuple(int(merged[c, 90, 110]) for c in range(3))
    assert sample_rgb[0] == pytest.approx(220, abs=5)
    assert sample_rgb[1] == pytest.approx(100, abs=5)
    assert sample_rgb[2] == pytest.approx(20, abs=5)


def test_psd_grayscale_smaller_and_enforces_30000_limit(tmp_path: Path) -> None:
    img, meta = _sample_meta_and_image()
    rgb_stack = build_panel_layers(img, meta, color_mode="rgb")
    gray_stack = build_panel_layers(img, meta, color_mode="gray")
    rgb_path = write_psd_or_psb(rgb_stack, tmp_path / "rgb.psb", fmt="psb")
    gray_path = write_psd_or_psb(gray_stack, tmp_path / "gray.psb", fmt="psb")
    parsed = _parse_psd_header_and_resources(gray_path.read_bytes(), expect_psb=True)
    assert parsed["channels"] == 1 and parsed["mode"] == 1
    assert gray_path.stat().st_size < rgb_path.stat().st_size

    huge_dummy = LayerStack(
        width=31000,
        height=100,
        color_mode="gray",
        layers=(
            LayerItem("base", 0, 0, np.zeros((1, 1), dtype=np.uint8), has_alpha=False),
        ),
    )
    with pytest.raises(ValueError, match="30000"):
        write_psd_or_psb(huge_dummy, tmp_path / "too_big.psd", fmt="psd")


def test_kra_archive_structure_tiles_and_guides(tmp_path: Path) -> None:
    img, meta = _sample_meta_and_image()
    stack = build_panel_layers(
        img,
        meta,
        color_mode="rgb",
        erase_old_edges=True,
        include_guides=True,
        dpi=2400.0,
    )
    out = tmp_path / "Крита" / "страница.kra"
    write_kra(stack, out, add_guides=True)
    assert out.is_file()

    with zipfile.ZipFile(out, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert zf.read("mimetype") == b"application/x-kra"

        root = ET.fromstring(zf.read("maindoc.xml"))
        ns = {"k": "http://www.calligra.org/DTD/krita"}
        img_el = root.find("k:IMAGE", ns)
        assert img_el is not None
        assert img_el.attrib["width"] == "240"
        assert img_el.attrib["height"] == "200"
        assert img_el.attrib["colorspacename"] == "RGBA"
        assert float(img_el.attrib["x-res"]) == pytest.approx(2400.0)

        # Krita lists layers top-to-bottom: panel_1 first, base second.
        layers = root.findall(".//k:layer", ns)
        assert [el.attrib["name"] for el in layers] == ["panel_1", "base"]
        assert int(layers[0].attrib["x"]) == stack.layers[1].offset_x
        assert int(layers[0].attrib["y"]) == stack.layers[1].offset_y

        guides_el = img_el.find("k:guides", ns)
        assert guides_el is not None
        assert "38.00" in guides_el.find("k:vertical", ns).text
        assert "34.00" in guides_el.find("k:horizontal", ns).text

        # Check tile header format on layer0 (panel_1).
        raw_tiles = zf.read("document/layers/layer0")
        assert raw_tiles.startswith(
            b"VERSION 2\nTILEWIDTH 64\nTILEHEIGHT 64\nPIXELSIZE 4\nDATA "
        )

        # Check preview thumbnails decode cleanly with OpenCV.
        for name in ("mergedimage.png", "preview.png"):
            buf = np.frombuffer(zf.read(name), dtype=np.uint8)
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            assert decoded is not None and decoded.shape[0] > 0


def test_layer_export_nodes_registration_and_roundtrip(tmp_path: Path) -> None:
    import _layer_export_addon.nodes as le_nodes
    import packages.chaiNNer_standard  # noqa: F401
    from api import registry

    registry._refresh_nodes()
    build_node = registry.get_node("chainner:addons:build_panel_layers")
    save_node = registry.get_node("chainner:addons:save_psd_kra")
    assert build_node.name == "Build Panel Layers"
    assert save_node.name == "Save PSD / PSB / KRA"
    assert save_node.side_effects is True

    img, meta = _sample_meta_and_image()
    stack, count, summary = le_nodes.build_panel_layers_node(
        img,
        json.dumps(meta),
        le_nodes.ColorMode.RGB,
        True,
        le_nodes.InterpMode.BILINEAR,
        -1,
        True,
        2400,
    )
    assert count == 2
    assert "layers=2" in summary
    saved_path, size_mb = le_nodes.save_psd_kra_node(
        stack,
        tmp_path / "Выход",
        "test_page",
        le_nodes.ExportFormat.PSB,
        le_nodes.PsdCompression.ZIP,
        True,
        False,
    )
    assert Path(saved_path).is_file()
    assert Path(saved_path).suffix == ".psb"
    assert size_mb >= 0.0

    # Empty Panel Meta wraps the scan cleanly into a single base layer.
    base_only, base_count, _ = le_nodes.build_panel_layers_node(
        img,
        None,
        le_nodes.ColorMode.GRAY,
        False,
        le_nodes.InterpMode.BILINEAR,
        -1,
        True,
        2400,
    )
    assert base_count == 1
    assert base_only.color_mode == "gray"
