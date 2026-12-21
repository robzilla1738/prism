#!/usr/bin/env python3
"""Deterministic builder for Prism Archive Phase 1 Starter Trio (starter_v1).

Rules enforced:
- 100% offline, zero AI model weights.
- Sources ONLY from local holdout-v1..v7-data non-model public files plus
  clean deterministic synthetic assets (SVG, minimal TTF, PNG, JPEG, EPUB, JAR,
  and explicit control_csprng.bin).
- Zero exact duplicates (SHA-256) across ALL files in all three datasets.
- Controlled near-overlap check (64-byte chunk Jaccard on non-binary / small
  files) inside ordinary_folder to ensure no sneaky near-copy pairs.
- Writes frozen SHA-256 manifests and provenance JSON per dataset.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
HOLDOUT_ROOT = PRISM_ROOT / "pzm-review" / "target"
OUT_ROOT = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "starter_v1"

FIXED_MTIME = 1766304000  # 2025-12-21T08:00:00Z (deterministic)
FIXED_ZIP_DATE = (2025, 12, 21, 8, 0, 0)


def find_holdout(name: str) -> Path:
    matches = sorted(HOLDOUT_ROOT.glob(f"holdout-v*-data/{name}"))
    if not matches:
        raise FileNotFoundError(f"Missing holdout file: {name}")
    if name.endswith((".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".ckpt")):
        raise ValueError(f"Refusing model-weight file: {name}")
    return matches[0]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_det(path: Path, data: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.chmod(path, mode)
    os.utime(path, (FIXED_MTIME, FIXED_MTIME))


def zip_add(zf: zipfile.ZipFile, name: str, data: bytes, compress_type: int, compresslevel: int | None = None) -> None:
    zi = zipfile.ZipInfo(name, date_time=FIXED_ZIP_DATE)
    zi.compress_type = compress_type
    zi.external_attr = 0o644 << 16
    if compress_type == zipfile.ZIP_STORED:
        zf.writestr(zi, data)
    else:
        zf.writestr(zi, data, compress_type=compress_type, compresslevel=compresslevel)


def csprng_bytes(length: int, seed: bytes) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        out.extend(hashlib.sha256(seed + ctr.to_bytes(8, "little")).digest())
        ctr += 1
    return bytes(out[:length])


def make_svg(idx: int) -> bytes:
    rng = np.random.default_rng(1000 + idx)
    if idx == 0:
        lines = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500" viewBox="0 0 800 500">',
            '  <title>Synthetic Architecture Diagram</title>',
            '  <rect width="800" height="500" fill="#f8fafc"/>',
        ]
        for i in range(18):
            x, y = int(rng.integers(20, 660)), int(rng.integers(20, 400))
            w, h = int(rng.integers(60, 120)), int(rng.integers(36, 72))
            lines.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#e2e8f0" stroke="#334155" stroke-width="1.5"/>')
            lines.append(f'  <text x="{x + 10}" y="{y + 24}" font-family="sans-serif" font-size="11" fill="#0f172a">node_{i:02d}</text>')
        for i in range(28):
            x1, y1 = int(rng.integers(40, 760)), int(rng.integers(40, 460))
            x2, y2 = int(rng.integers(40, 760)), int(rng.integers(40, 460))
            lines.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#64748b" stroke-width="1" stroke-dasharray="4 3"/>')
        lines.append("</svg>")
        return ("\n".join(lines) + "\n").encode("utf-8")
    elif idx == 1:
        pts = " ".join(f"{i * 8},{int(220 - 110 * np.sin(i * 0.14) - rng.normal(0, 14))}" for i in range(100))
        bars = []
        for i in range(32):
            h = int(rng.integers(20, 180))
            bars.append(f'  <rect x="{30 + i * 23}" y="{420 - h}" width="16" height="{h}" fill="#0071e8" opacity="0.72"/>')
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="460" viewBox="0 0 800 460">\n'
            '  <title>Synthetic Telemetry Plot</title>\n'
            '  <rect width="800" height="460" fill="#ffffff"/>\n'
            + "\n".join(bars)
            + f'\n  <polyline fill="none" stroke="#0f172a" stroke-width="2" points="{pts}"/>\n</svg>\n'
        ).encode("utf-8")
    else:
        paths = []
        for i in range(60):
            cx, cy = int(rng.integers(30, 770)), int(rng.integers(30, 470))
            r = int(rng.integers(8, 42))
            c = f"#{int(rng.integers(0,255)):02x}{int(rng.integers(0,255)):02x}{int(rng.integers(0,255)):02x}"
            paths.append(f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="{c}" fill-opacity="0.35" stroke="#1e293b" stroke-width="0.8"/>')
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500" viewBox="0 0 800 500">\n'
            '  <title>Synthetic Vector Overlay</title>\n'
            + "\n".join(paths)
            + "\n</svg>\n"
        ).encode("utf-8")


def _sfnt_checksum(data: bytes) -> int:
    pad = (4 - (len(data) % 4)) % 4
    padded = data + b"\x00" * pad
    words = struct.unpack(f">{len(padded) // 4}I", padded)
    return sum(words) & 0xFFFFFFFF


def make_minimal_ttf() -> bytes:
    """Build a valid minimal TrueType (SFNT) font covering ASCII 32..126.

    100% synthetic/deterministic public-domain geometry (simple rectangle /
    diagonal outlines) so zero proprietary OS fonts are copied.
    """
    glyph_count = 96  # .notdef + ASCII 32..126
    upm = 1000
    # Build glyf & loca (short format)
    glyf = bytearray()
    offsets = [0]
    rng = np.random.default_rng(4242)
    for g in range(glyph_count):
        if g == 1:  # space
            offsets.append(len(glyf))
            continue
        # Simple 1-contour box + subtle deterministic corner notch per glyph
        x1 = int(60 + (g % 5) * 12)
        y1 = int(0 + (g % 3) * 18)
        x2 = int(420 + (g % 7) * 16)
        y2 = int(620 + (g % 4) * 28)
        mx = (x1 + x2) // 2 + int(rng.integers(-60, 60))
        my = (y1 + y2) // 2 + int(rng.integers(-60, 60))
        pts = [(x1, y1), (x1, y2), (mx, y2), (x2, my), (x2, y1)]
        header = struct.pack(">hhhhh", 1, x1, y1, x2, y2)
        end_pts = struct.pack(">H", len(pts) - 1)
        instr_len = struct.pack(">H", 0)
        flags = bytes([0x01] * len(pts))  # on-curve, 16-bit deltas
        xs = bytearray()
        ys = bytearray()
        px, py = 0, 0
        for x, y in pts:
            xs.extend(struct.pack(">h", x - px))
            ys.extend(struct.pack(">h", y - py))
            px, py = x, y
        rec = header + end_pts + instr_len + flags + xs + ys
        if len(rec) % 2:
            rec += b"\x00"
        glyf.extend(rec)
        offsets.append(len(glyf))

    loca = struct.pack(f">{len(offsets)}H", *(o // 2 for o in offsets))
    # head (checksumAdjustment patched after assembly)
    head = struct.pack(
        ">IIHHIIHHHHHHhhhHHh",
        0x00010000, 0x00010000, 0, 0x5F0F3CF5, 0x000B, upm,
        0, 0,  # created/modified (hi/lo packed below differently)
    ) if False else None
    head = (
        struct.pack(">IIIIIHHQQhhhhHHhhh",
                    0x00010000, 0x00010000, 0, 0x5F0F3CF5, 0x000B, upm,
                    0, 0, 0, 0, 600, 800, 0, 8, 2, 0, 0, 0)
    )
    hhea = struct.pack(">IhhhHhhhhhhHHHHH", 0x00010000, 800, -200, 0, 600, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, glyph_count)
    hmtx = b"".join(struct.pack(">Hh", 560 + (g % 5) * 10, 60) for g in range(glyph_count))
    maxp = struct.pack(">IHHHHHHHHHHHHHH", 0x00010000, glyph_count, 8, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0)
    # cmap format 4 mapping ASCII 32..126 -> glyph 1..95
    seg_count = 2
    end_codes = struct.pack(">HH", 126, 0xFFFF)
    start_codes = struct.pack(">HH", 32, 0xFFFF)
    id_delta = struct.pack(">hh", -31, 1)
    id_range = struct.pack(">HH", 0, 0)
    fmt4_body = struct.pack(">HHHHHHH", 0, 16 + 8 * seg_count, 0, seg_count * 2, 4, 0, 0)
    fmt4 = struct.pack(">H", 4) + fmt4_body[2:] + end_codes + b"\x00\x00" + start_codes + id_delta + id_range
    cmap = struct.pack(">HHII", 0, 1, (3 << 16) | 1, 12) + fmt4
    # name table
    strings = [b"PrismDemoMono", b"Regular", b"PrismDemoMono-Regular", b"Version 1.0"]
    name_ids = [1, 2, 4, 5]
    str_blob = bytearray()
    recs = bytearray()
    for nid, s in zip(name_ids, strings):
        u16 = s.decode("ascii").encode("utf-16-be")
        recs.extend(struct.pack(">HHHHHH", 3, 1, 0x0409, nid, len(u16), len(str_blob)))
        str_blob.extend(u16)
    name_tbl = struct.pack(">HHH", 0, len(name_ids), 6 + len(recs)) + bytes(recs) + bytes(str_blob)
    post = struct.pack(">IIhhIIIII", 0x00030000, 0, -100, 50, 1, 0, 0, 0, 0)
    os2 = bytearray(96)
    struct.pack_into(">HhHH", os2, 0, 2, 560, 400, 5)
    struct.pack_into(">HHhhh", os2, 62, 32, 126, 800, -200, 0)
    tables: Dict[bytes, bytes] = {
        b"OS/2": bytes(os2),
        b"cmap": cmap,
        b"glyf": bytes(glyf),
        b"head": head,
        b"hhea": hhea,
        b"hmtx": hmtx,
        b"loca": loca,
        b"maxp": maxp,
        b"name": name_tbl,
        b"post": post,
    }
    ordered = sorted(tables.items(), key=lambda kv: kv[0])
    num_tables = len(ordered)
    entry_sel = int(np.floor(np.log2(num_tables)))
    search_range = (1 << entry_sel) * 16
    range_shift = num_tables * 16 - search_range
    offset_tbl = struct.pack(">IHHHH", 0x00010000, num_tables, search_range, entry_sel, range_shift)
    cur_off = 12 + num_tables * 16
    dir_entries = bytearray()
    body = bytearray()
    head_offset = 0
    for tag, tdata in ordered:
        csum = _sfnt_checksum(tdata)
        if tag == b"head":
            head_offset = cur_off
        dir_entries.extend(struct.pack(">4sIII", tag, csum, cur_off, len(tdata)))
        pad = (4 - (len(tdata) % 4)) % 4
        body.extend(tdata + b"\x00" * pad)
        cur_off += len(tdata) + pad
    font = bytearray(offset_tbl + bytes(dir_entries) + bytes(body))
    whole_csum = (0xB1B0AFBA - _sfnt_checksum(bytes(font))) & 0xFFFFFFFF
    struct.pack_into(">I", font, head_offset + 8, whole_csum)
    return bytes(font)


def make_synth_images() -> List[Tuple[str, bytes, str]]:
    """Generate deterministic valid PNG and JPEG images with varied content."""
    results: List[Tuple[str, bytes, str]] = []
    # 1. PNG: dashboard UI wireframe (sharp lines + flat regions + text)
    im = Image.new("RGB", (1280, 720), (246, 248, 251))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 220, 720], fill=(24, 30, 42))
    for i in range(10):
        y = 32 + i * 54
        d.rounded_rectangle([18, y, 202, y + 36], radius=6, fill=(45, 58, 82) if i != 2 else (0, 113, 232))
        d.text((34, y + 12), f"Module {i:02d}", fill=(240, 244, 248))
    rng = np.random.default_rng(701)
    for c in range(3):
        x0 = 250 + c * 335
        d.rounded_rectangle([x0, 28, x0 + 310, 170], radius=10, fill=(255, 255, 255), outline=(210, 218, 230), width=2)
        d.text((x0 + 20, 52), f"Metric Panel {c+1}", fill=(55, 65, 81))
        d.text((x0 + 20, 92), f"{int(rng.integers(1000, 99999)):,} ops/s", fill=(17, 24, 39))
    d.rounded_rectangle([250, 198, 1230, 680], radius=10, fill=(255, 255, 255), outline=(210, 218, 230), width=2)
    for i in range(42):
        h = int(120 + 220 * np.abs(np.sin(i * 0.23)) + rng.integers(0, 60))
        bx = 285 + i * 22
        d.rectangle([bx, 635 - h, bx + 14, 635], fill=(0, 113, 232) if i % 2 == 0 else (0, 182, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    results.append(("images/png/ui_dashboard.png", buf.getvalue(), "synthetic PIL wireframe PNG"))

    # 2. PNG: smooth plasma gradient + geometric overlay (960x640 RGB)
    yy, xx = np.mgrid[0:640, 0:960].astype(np.float32)
    r = (127.5 + 127.5 * np.sin(xx * 0.017 + np.cos(yy * 0.013))).astype(np.uint8)
    g = (127.5 + 127.5 * np.sin(yy * 0.021 + xx * 0.008)).astype(np.uint8)
    b = (127.5 + 127.5 * np.cos((xx - yy) * 0.015)).astype(np.uint8)
    arr = np.dstack([r, g, b])
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=9)
    results.append(("images/png/gradient_wave.png", buf.getvalue(), "synthetic smooth wave RGB PNG"))

    # 3. PNG: natural-like textured RGBA surface (512x512 RGBA)
    rng = np.random.default_rng(702)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    base = 120 + 65 * np.sin(xx / 28.0) * np.cos(yy / 23.0)
    noise = rng.normal(0, 14, (512, 512, 3))
    rgb = np.clip(base[:, :, None] + np.array([15, -5, -18]) + noise, 0, 255).astype(np.uint8)
    alpha = np.clip(220 + 35 * np.sin((xx + yy) / 40.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(buf, format="PNG", compress_level=6)
    results.append(("images/png/textured_surface.png", buf.getvalue(), "synthetic textured RGBA PNG"))

    # 4. PNG: crisp technical grid / heatmap (768x512 RGB)
    rng = np.random.default_rng(703)
    coarse = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    grid = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
    buf = io.BytesIO()
    Image.fromarray(grid, mode="RGB").save(buf, format="PNG", compress_level=9)
    results.append(("images/png/block_heatmap.png", buf.getvalue(), "synthetic block heatmap RGB PNG"))

    # 5-8. JPEGs at qualities 75, 85, 92, 95 with realistic smooth + fine-detail frequencies
    specs = [
        ("images/jpeg/scene_sunset_q75.jpg", (1024, 683), 75, 801),
        ("images/jpeg/scene_ridge_q85.jpg", (1200, 800), 85, 802),
        ("images/jpeg/scene_macro_q92.jpg", (1024, 768), 92, 803),
        ("images/jpeg/scene_aerial_q95.jpg", (960, 640), 95, 804),
    ]
    for rel, (w, h), q, seed in specs:
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn, yn = xx / w, yy / h
        base_r = 40 + 190 * np.exp(-((yn - 0.38) ** 2) * 8) + 28 * np.sin(xn * 22 + seed) * np.cos(yn * 18)
        base_g = 60 + 135 * (1 - yn) + 32 * np.cos(xn * 17 - yn * 19 + seed)
        base_b = 90 + 120 * np.exp(-((xn - 0.5) ** 2 + (yn - 0.25) ** 2) * 5) + 26 * np.sin((xn + yn) * 29)
        fine = rng.normal(0, 7.5 + (q - 70) * 0.15, (h, w, 3))
        img = np.clip(np.dstack([base_r, base_g, base_b]) + fine, 0, 255).astype(np.uint8)
        # Add smooth layered contours for real camera-like low/high freq mix
        pil_im = Image.fromarray(img, mode="RGB")
        dr = ImageDraw.Draw(pil_im)
        for k in range(8):
            x0, y0 = int(rng.integers(0, w // 2)), int(rng.integers(0, h // 2))
            x1, y1 = int(rng.integers(w // 2, w)), int(rng.integers(h // 2, h))
            col = tuple(int(v) for v in rng.integers(30, 225, 3))
            dr.ellipse([x0, y0, x1, y1], outline=col, width=int(rng.integers(1, 4)))
        buf = io.BytesIO()
        pil_im.save(buf, format="JPEG", quality=q, optimize=True, subsampling=2 if q < 90 else 0)
        results.append((rel, buf.getvalue(), f"synthetic multi-frequency JPEG q={q}"))
    return results


def make_epub(cover_jpeg: bytes) -> bytes:
    """Build a valid EPUB 3 archive using Moby Dick text (unused in ordinary_folder)."""
    moby = find_holdout("pg2701_moby_dick.txt").read_text("utf-8", errors="replace")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zip_add(zf, "mimetype", b"application/epub+zip", zipfile.ZIP_STORED)
        zip_add(
            zf,
            "META-INF/container.xml",
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
            b'  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>\n'
            b"</container>\n",
            zipfile.ZIP_DEFLATED,
            6,
        )
        chunks = [moby[i : i + 180000] for i in range(0, min(len(moby), 720000), 180000)]
        manifest_items = ['    <item id="cover" href="cover.jpg" media-type="image/jpeg"/>']
        spine_items = []
        for idx, ch in enumerate(chunks, 1):
            esc = ch.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            paras = "\n".join(f"<p>{p.strip()}</p>" for p in esc.split("\n\n") if p.strip())
            xhtml = (
                f'<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Chapter {idx}</title></head>'
                f'<body><h1>Part {idx}</h1>\n{paras}\n</body></html>\n'
            ).encode("utf-8")
            zip_add(zf, f"OEBPS/ch{idx}.xhtml", xhtml, zipfile.ZIP_DEFLATED, 6)
            manifest_items.append(f'    <item id="ch{idx}" href="ch{idx}.xhtml" media-type="application/xhtml+xml"/>')
            spine_items.append(f'    <itemref idref="ch{idx}"/>')
        zip_add(zf, "OEBPS/cover.jpg", cover_jpeg, zipfile.ZIP_STORED)
        opf = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">\n'
            '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            '    <dc:identifier id="uid">urn:prism:starter:epub:1</dc:identifier>\n'
            '    <dc:title>Moby-Dick Excerpt (Starter Fixture)</dc:title>\n'
            '    <dc:language>en</dc:language>\n'
            '  </metadata>\n'
            '  <manifest>\n' + "\n".join(manifest_items) + "\n  </manifest>\n"
            '  <spine>\n' + "\n".join(spine_items) + "\n  </spine>\n</package>\n"
        ).encode("utf-8")
        zip_add(zf, "OEBPS/content.opf", opf, zipfile.ZIP_DEFLATED, 6)
    return buf.getvalue()


def make_jar() -> bytes:
    """Build a valid JAR-style ZIP with manifest, resources, and synthetic class stubs."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zip_add(zf, "META-INF/MANIFEST.MF", b"Manifest-Version: 1.0\r\nCreated-By: prism-starter-v1\r\nMain-Class: org.prism.Demo\r\n\r\n", zipfile.ZIP_DEFLATED, 6)
        resources = [
            ("resources/weather.csv", "vega_seattle_weather.csv"),
            ("resources/pico.min.css", "pico.min.css"),
            ("resources/htmx.min.js", "htmx.min.js"),
            ("resources/package.schema.json", "schemastore_package.json"),
            ("resources/hdfs.log", "loghub_hdfs_2k.log"),
        ]
        for zname, hname in resources:
            zip_add(zf, zname, find_holdout(hname).read_bytes(), zipfile.ZIP_DEFLATED, 6)
        # Valid JVM .class magic headers + deterministic constant-pool-like payload
        rng = np.random.default_rng(910)
        for i in range(6):
            body = b"\xca\xfe\xba\xbe\x00\x00\x00\x3d" + rng.integers(0, 64, 4096, dtype=np.uint8).tobytes()
            zip_add(zf, f"org/prism/Handler{i}.class", body, zipfile.ZIP_DEFLATED, 9)
    return buf.getvalue()


def make_mixed_zip() -> bytes:
    """Build a real ZIP mixing deflate levels 1, 6, 9, and stored members."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        entries = [
            ("docs/frankenstein.txt", "pg84_frankenstein.txt", zipfile.ZIP_DEFLATED, 6),
            ("schemas/eslint.json", "eslint_schema.json", zipfile.ZIP_DEFLATED, 9),
            ("web/marked.min.js", "marked.min.js", zipfile.ZIP_DEFLATED, 1),
            ("web/normalize.css", "normalize.css", zipfile.ZIP_DEFLATED, 6),
            ("data/avengers.csv", "f538_avengers.csv", zipfile.ZIP_DEFLATED, 9),
            ("docs/alice_stored.txt", "pg11_alice.txt", zipfile.ZIP_STORED, None),
        ]
        for zname, hname, ctype, lvl in entries:
            zip_add(zf, zname, find_holdout(hname).read_bytes(), ctype, lvl)
    return buf.getvalue()


def shingles_64(data: bytes, max_bytes: int = 2_000_000) -> set[bytes]:
    if len(data) > max_bytes:
        # Sample evenly across file for fast overlap screening
        step = max(64, (len(data) // (max_bytes // 64)) & ~63)
        return {hashlib.blake2b(data[i : i + 64], digest_size=8).digest() for i in range(0, len(data) - 63, step)}
    return {hashlib.blake2b(data[i : i + 64], digest_size=8).digest() for i in range(0, max(0, len(data) - 63), 64)}


def main() -> None:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    provenance: Dict[str, List[dict]] = {}

    # 1. ordinary_folder/
    ord_dir = OUT_ROOT / "ordinary_folder"
    ord_files: List[Tuple[str, str]] = [
        # src/rust
        ("src/rust/serde_json_de.rs", "serde_json_de.rs"),
        ("src/rust/rg_printer.rs", "rg_printer.rs"),
        ("src/rust/casey_just_analyzer.rs", "casey-just_analyzer.rs"),
        ("src/rust/alacritty_cli.rs", "alacritty-org_cli.rs"),
        ("src/rust/tokio_copy.rs", "tokio_copy.rs"),
        # src/python
        ("src/python/flask_app.py", "flask_app.py"),
        ("src/python/pytest_main.py", "pytest_main.py"),
        ("src/python/requests_api.py", "requests_api.py"),
        # src/js
        ("src/js/echarts.min.js", "echarts.min.js"),
        ("src/js/d3.min.js", "d3.min.js"),
        ("src/js/chart.umd.js", "chart.umd.js"),
        ("src/js/handlebars.min.js", "handlebars.min.js"),
        ("src/js/express_app.js", "express_app.js"),
        # src/ts
        ("src/ts/zod_types.ts", "zod_types.ts"),
        ("src/ts/vite_css_plugin.ts", "vite_css_plugin.ts"),
        ("src/ts/vue_renderer.ts", "vue_renderer.ts"),
        # src/go
        ("src/go/go_http_server.go", "go_http_server.go"),
        ("src/go/cobra_command.go", "cobra_command.go"),
        ("src/go/prom_main.go", "prom_main.go"),
        # src/c
        ("src/c/curl_http.c", "curl_http.c"),
        ("src/c/lua_lvm.c", "lua_lvm.c"),
        ("src/c/jq_execute.c", "jq_execute.c"),
        # docs
        ("docs/sqlite_lang_select.html", "sqlite_lang_select.html"),
        ("docs/postgres17_select.html", "postgres17_select.html"),
        ("docs/python312_datastructures.html", "python312_datastructures.html"),
        ("docs/numpy21_ndarray.html", "numpy21_ndarray.html"),
        ("docs/fastapi_en_bigger_apps.md", "fastapi_en_bigger_apps.md"),
        ("docs/fastapi_en_security.md", "fastapi_en_security.md"),
        ("docs/foundation.min.css", "foundation.min.css"),
        ("docs/primer_2151.css", "primer_2151.css"),
        ("docs/apache_license_2.html", "apache_license_2.html"),
        # data/json
        ("data/json/vega_movies.json", "vega_movies.json"),
        ("data/json/vega_us_10m.json", "vega_us_10m.json"),
        ("data/json/spdx_licenses.json", "spdx_licenses.json"),
        ("data/json/tsconfig_schema.json", "tsconfig_schema.json"),
        ("data/json/k8s_v131_swagger.json", "k8s_v131_swagger.json"),
        # data/csv
        ("data/csv/seaborn_diamonds.csv", "seaborn_diamonds.csv"),
        ("data/csv/seaborn_taxis.csv", "seaborn_taxis.csv"),
        ("data/csv/usgs_eq_2025_01.csv", "usgs_eq_2025_01.csv"),
        ("data/csv/world_cities.csv", "world_cities.csv"),
        ("data/csv/f538_police_killings.csv", "f538_police_killings.csv"),
        # db
        ("db/chinook_sqlite.sqlite", "chinook_sqlite.sqlite"),
        ("db/pb_data.db", "pb_data.db"),
        # logs
        ("logs/loghub_apache_2k.log", "loghub_apache_2k.log"),
        ("logs/loghub_linux_2k.log", "loghub_linux_2k.log"),
        ("logs/loghub_openssh_2k.log", "loghub_openssh_2k.log"),
        ("logs/elastic_312_state-change.log", "elastic_312_state-change.log"),
        # assets/images (BMP)
        ("assets/images/imazen_v4_24bit.bmp", "imazen_v4_24bit.bmp"),
        ("assets/images/imazen_core_8bit.bmp", "imazen_core_8bit.bmp"),
        ("assets/images/imazen_david.bmp", "imazen_david.bmp"),
        ("assets/images/oiio_gracehopper.bmp", "oiio_gracehopper.bmp"),
        # assets/audio (WAV)
        ("assets/audio/mssnsd_clean_clnsp0.wav", "mssnsd_clean_clnsp0.wav"),
        ("assets/audio/mssnsd_noise_aircond8.wav", "mssnsd_noise_aircond8.wav"),
        ("assets/audio/gcl_4OP-FM_kick.wav", "gcl_4OP-FM_kick.wav"),
        ("assets/audio/gcl_4OP-FM_hihat.wav", "gcl_4OP-FM_hihat.wav"),
    ]
    prov_ord: List[dict] = []
    for rel, hname in ord_files:
        src = find_holdout(hname)
        data = src.read_bytes()
        write_det(ord_dir / rel, data)
        prov_ord.append({"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "origin": str(src.relative_to(PRISM_ROOT))})
    for idx in range(3):
        rel = f"assets/vectors/diagram_{idx}.svg"
        data = make_svg(idx)
        write_det(ord_dir / rel, data)
        prov_ord.append({"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "origin": f"synthetic_deterministic:svg_{idx}"})
    font_data = make_minimal_ttf()
    write_det(ord_dir / "assets/fonts/prism_demo_mono.ttf", font_data)
    prov_ord.append({"path": "assets/fonts/prism_demo_mono.ttf", "bytes": len(font_data), "sha256": sha256_bytes(font_data), "origin": "synthetic_deterministic:minimal_sfnt_ttf"})
    provenance["ordinary_folder"] = prov_ord

    # 2. hard_single_file/blob.bin
    hard_dir = OUT_ROOT / "hard_single_file"
    hard_src = find_holdout("skimg_astronaut_GRAY_hog_L1.npy")
    hard_data = hard_src.read_bytes()
    write_det(hard_dir / "blob.bin", hard_data)
    provenance["hard_single_file"] = [{
        "path": "blob.bin",
        "bytes": len(hard_data),
        "sha256": sha256_bytes(hard_data),
        "origin": str(hard_src.relative_to(PRISM_ROOT)),
        "note": "Real float64 HOG scientific array (311364 elements), filename/extension stripped, unrelated to all other fixtures.",
    }]

    # 3. already_compressed/
    ac_dir = OUT_ROOT / "already_compressed"
    prov_ac: List[dict] = []
    ac_copy: List[Tuple[str, str]] = [
        ("office/closedxml_drawing_px.xlsx", "closedxml_drawing_px.xlsx"),
        ("office/closedxml_autofilter.xlsx", "closedxml_autofilter.xlsx"),
        ("office/closedxml_pivot.xlsx", "closedxml_pivot.xlsx"),
        ("office/closedxml_print_titles.xlsx", "closedxml_print_titles.xlsx"),
        ("office/docx_inline_shape.docx", "docx_inline_shape.docx"),
        ("office/exceljs_test-issue-880.xlsx", "exceljs_test-issue-880.xlsx"),
        ("office/exceljs_images.xlsx", "exceljs_images.xlsx"),
        ("pdf/nist_fips_197.pdf", "nist_fips_197.pdf"),
        ("pdf/census_p60_282.pdf", "census_p60_282.pdf"),
        ("pdf/nist_fips_186_5.pdf", "nist_fips_186_5.pdf"),
        ("pdf/pdflib_giraffe.pdf", "pdflib_giraffe.pdf"),
        ("pdf/pdfminer_issue-1061-colour-space-stack.pdf", "pdfminer_issue-1061-colour-space-stack.pdf"),
        ("pdf/pdfminer_nlp2004slides.pdf", "pdfminer_nlp2004slides.pdf"),
        ("gz/dive_linux_amd64.tar.gz", "dive_linux_amd64.tar.gz"),
        ("gz/gum_linux_x86_64.tar.gz", "gum_linux_x86_64.tar.gz"),
    ]
    for rel, hname in ac_copy:
        src = find_holdout(hname)
        data = src.read_bytes()
        write_det(ac_dir / rel, data)
        prov_ac.append({"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "origin": str(src.relative_to(PRISM_ROOT))})

    # Plain non-tar .gz of a distinct text file (pg22367_verwandlung_de.txt)
    de_src = find_holdout("pg22367_verwandlung_de.txt")
    de_gz = gzip.compress(de_src.read_bytes(), compresslevel=6, mtime=FIXED_MTIME)
    write_det(ac_dir / "gz/verwandlung_de.txt.gz", de_gz)
    prov_ac.append({"path": "gz/verwandlung_de.txt.gz", "bytes": len(de_gz), "sha256": sha256_bytes(de_gz), "origin": f"gzip6({de_src.relative_to(PRISM_ROOT)})"})

    # Unique real PNG & JPEG extracted from docx_having_images.docx (NOT image1.png which overlaps docx_inline_shape.docx)
    docx_src = find_holdout("docx_having_images.docx")
    with zipfile.ZipFile(docx_src) as z:
        for zmember, rel in [
            ("word/media/image2.png", "images/png/doc_media_photo.png"),
            ("docProps/thumbnail.jpeg", "images/jpeg/doc_thumbnail.jpeg"),
        ]:
            data = z.read(zmember)
            write_det(ac_dir / rel, data)
            prov_ac.append({"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "origin": f"{docx_src.relative_to(PRISM_ROOT)}::{zmember}"})

    # Synthetic PNGs & JPEGs
    synth_imgs = make_synth_images()
    cover_jpeg = b""
    for rel, data, note in synth_imgs:
        write_det(ac_dir / rel, data)
        prov_ac.append({"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "origin": f"synthetic_deterministic:{note}"})
        if rel.endswith("scene_sunset_q75.jpg"):
            # Separate cover image for epub (avoid exact duplicate between standalone jpg and epub member)
            im = Image.new("RGB", (600, 900), (20, 40, 80))
            dr = ImageDraw.Draw(im)
            for y in range(0, 900, 6):
                dr.line([(0, y), (600, y)], fill=(20 + y // 6, 40 + y // 9, 100 + (900 - y) // 8), width=6)
            dr.rectangle([60, 120, 540, 780], outline=(230, 240, 255), width=4)
            dr.text((120, 320), "MOBY-DICK\nEXCERPT", fill=(255, 255, 255))
            cbuf = io.BytesIO()
            im.save(cbuf, format="JPEG", quality=82, optimize=True)
            cover_jpeg = cbuf.getvalue()

    # Valid EPUB, JAR, mixed ZIP
    for rel, data, note in [
        ("zips/reader_book.epub", make_epub(cover_jpeg), "synthetic EPUB3 wrapping pg2701_moby_dick.txt excerpt + unique cover JPEG"),
        ("zips/service_bundle.jar", make_jar(), "synthetic JAR wrapping 5 holdout assets + 6 JVM class-header stubs"),
        ("zips/mixed_archive.zip", make_mixed_zip(), "synthetic ZIP mixing deflate levels 1/6/9 + stored member"),
    ]:
        write_det(ac_dir / rel, data)
        prov_ac.append({"path": rel, "bytes": len(data), "sha256": sha256_bytes(data), "origin": f"synthetic_deterministic:{note}"})

    # Explicit CSPRNG incompressible control (2 MiB)
    csprng = csprng_bytes(2 * 1024 * 1024, b"prism-archive-starter-v1-control-csprng-2026-12-21")
    write_det(ac_dir / "control_csprng.bin", csprng)
    prov_ac.append({
        "path": "control_csprng.bin",
        "bytes": len(csprng),
        "sha256": sha256_bytes(csprng),
        "origin": "synthetic_csprng:sha256_ctr(seed='prism-archive-starter-v1-control-csprng-2026-12-21')",
        "note": "Explicitly labeled incompressible control file.",
    })
    provenance["already_compressed"] = prov_ac

    # Global exact-duplicate check across ALL three starter folders + nested ZIP member check
    seen_sha: Dict[str, str] = {}
    for ds_name, entries in provenance.items():
        for e in entries:
            h = e["sha256"]
            full_label = f"{ds_name}/{e['path']}"
            if h in seen_sha:
                raise RuntimeError(f"EXACT DUPLICATE detected: {full_label} == {seen_sha[h]}")
            seen_sha[h] = full_label

    # Check nested ZIP member SHA-256 duplicates inside already_compressed
    nested_sha: Dict[str, str] = {}
    ac_dupes: List[Tuple[str, str, int]] = []
    for e in prov_ac:
        p = ac_dir / e["path"]
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for zi in z.infolist():
                    if zi.is_dir() or zi.file_size < 1024:
                        continue
                    mh = sha256_bytes(z.read(zi.filename))
                    label = f"{e['path']}::{zi.filename}"
                    if mh in seen_sha or mh in nested_sha:
                        ac_dupes.append((label, seen_sha.get(mh) or nested_sha[mh], zi.file_size))
                    else:
                        nested_sha[mh] = label

    # Check 64-byte chunk overlap inside ordinary_folder (report any pair >= 5% Jaccard)
    ord_shingles = {}
    for e in prov_ord:
        ord_shingles[e["path"]] = shingles_64((ord_dir / e["path"]).read_bytes())
    ord_pairs = []
    keys = sorted(ord_shingles.keys())
    for i in range(len(keys)):
        si = ord_shingles[keys[i]]
        if not si:
            continue
        for j in range(i + 1, len(keys)):
            sj = ord_shingles[keys[j]]
            if not sj:
                continue
            inter = len(si & sj)
            if inter:
                jacc = inter / len(si | sj)
                if jacc >= 0.02:
                    ord_pairs.append((keys[i], keys[j], round(jacc, 4), inter))

    # Write per-dataset sha256 manifests and master provenance
    manifest_summary = {}
    for ds_name, entries in provenance.items():
        ds_dir = OUT_ROOT / ds_name
        total_bytes = sum(e["bytes"] for e in entries)
        total_alloc = sum((ds_dir / e["path"]).stat().st_blocks * 512 for e in entries)
        lines = [f"{e['sha256']}  {e['bytes']:>10}  {e['path']}" for e in sorted(entries, key=lambda x: x["path"])]
        (OUT_ROOT / f"{ds_name}.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest_summary[ds_name] = {
            "path": str(ds_dir),
            "file_count": len(entries),
            "logical_bytes": total_bytes,
            "allocated_bytes": total_alloc,
            "manifest_sha256": sha256_bytes(("\n".join(lines) + "\n").encode("utf-8")),
        }

    meta = {
        "schema_version": 1,
        "fixture_id": "starter_v1",
        "created_utc": "2026-12-21",
        "offline_only": True,
        "zero_model_weights": True,
        "datasets": manifest_summary,
        "overlap_audit": {
            "exact_top_level_duplicates": 0,
            "ordinary_folder_64b_jaccard_ge_0_02": ord_pairs,
            "already_compressed_nested_member_overlaps_ge_1kb": [
                {"a": a, "b": b, "bytes": sz} for a, b, sz in ac_dupes
            ],
        },
        "files": provenance,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Print summary
    for ds, info in manifest_summary.items():
        print(f"{ds:20s}: {info['file_count']:3d} files, {info['logical_bytes']:>10,} B ({info['logical_bytes']/1e6:.2f} MB), alloc={info['allocated_bytes']:>10,} B, manifest={info['manifest_sha256'][:12]}")
    print("ordinary_folder overlap >=2%:", ord_pairs)
    print("already_compressed nested overlaps >=1KB:", ac_dupes)


if __name__ == "__main__":
    main()
