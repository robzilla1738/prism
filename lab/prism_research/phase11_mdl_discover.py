#!/usr/bin/env python3
"""Phase 11A targeted MDL & real-cf63f4a discovery on reclassified holdout-v5 gaps.

Reuses ONLY formally reclassified holdout-v5 files (phase10-checkpoint cf63f4a)
and strictly refuses any holdout-v6 access. Every reversible transform charges
100% of its header/table/escape bytes, verifies SHA-256 byte-exact roundtrip,
tests against real cf63f4a PrismV7 (L3/L9/L10 via libprism_ffi.dylib), appends
results to registry.jsonl, and writes phase11_report.{json,md}.
"""

from __future__ import annotations

import collections
import csv
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import struct
import sys
import time
import zlib
from typing import Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESEARCH_DIR = pathlib.Path(__file__).resolve().parent
H5_DATA = REPO_ROOT / "target" / "holdout-v5-data"
H5_EVID = REPO_ROOT / "lab" / "realworld" / "v7_bench" / "evidence" / "phase10" / "holdout_v5"
REGISTRY_PATH = RESEARCH_DIR / "registry.jsonl"
OUT_JSON = RESEARCH_DIR / "phase11_report.json"
OUT_MD = RESEARCH_DIR / "phase11_report.md"

sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))
from prism_py import PrismV7  # noqa: E402

assert_not_re = re.compile(r"holdout[-_]v6", re.IGNORECASE)


def assert_not_holdout_v6(path: pathlib.Path) -> None:
    if assert_not_re.search(str(path)):
        raise ValueError(f"Refusing to access sealed holdout-v6 path: {path}")


def shannon_bpb(counts: collections.Counter[int] | list[int], total: int) -> float:
    if total <= 0:
        return 0.0
    lt = math.log2(total)
    vals = counts.values() if isinstance(counts, dict) else counts
    return sum(c * (lt - math.log2(c)) for c in vals if c) / total


def cond_entropy(data: bytes) -> dict[str, float]:
    """Order-0, Order-1, Order-2 conditional entropy (bits/byte) on up to 64 KiB."""
    s = data[:65_536]
    n = len(s)
    if n < 8:
        return {"h0": 0.0, "h1": 0.0, "h2": 0.0}
    h0 = shannon_bpb(collections.Counter(s), n)
    c1_ctx = collections.Counter(s[:-1])
    c1_joint = collections.Counter(zip(s[:-1], s[1:]))
    h1 = max(0.0, shannon_bpb(c1_joint, n - 1) - shannon_bpb(c1_ctx, n - 1))
    c2_ctx = collections.Counter(zip(s[:-2], s[1:-1]))
    c2_joint = collections.Counter(zip(s[:-2], s[1:-1], s[2:]))
    h2 = max(0.0, shannon_bpb(c2_joint, n - 2) - shannon_bpb(c2_ctx, n - 2))
    return {"h0": round(h0, 4), "h1": round(h1, 4), "h2": round(h2, 4)}


def load_h5_baselines() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for fn in ("fast_holdout_v5.csv", "ultra_holdout_v5.csv"):
        p = H5_EVID / fn
        assert_not_holdout_v6(p)
        with p.open() as f:
            for r in csv.DictReader(f):
                out[r["file"]][r["codec"]] = int(r["out_bytes"])
    return out


# ---------------------------------------------------------------------------
# Reversible Domain Transforms & Diagnostic Probes (100% header/table charged)
# ---------------------------------------------------------------------------

def _bypass_hdr_fwd(data: bytes) -> bytes:
    """Lossless 64-byte non-magic prefix probe to expose fallback LZ/BWT size."""
    # Starts with 0xFF 0xD7? No, avoid JPEG/gzip/RIFF/SQLite/ELF/BM magic; use fixed ASCII tag.
    return b"PRISM_DIAG_BYPASS_V1" + b"\x1f\x8e\x9d\xac" * 11 + data


def _bypass_hdr_inv(buf: bytes) -> bytes:
    return buf[64:]


def _jsonl_col_transpose_fwd(data: bytes) -> bytes:
    """Lossless column-major transpose of uniform-key JSONL lines."""
    lines = data.splitlines(keepends=True)
    if len(lines) < 32:
        return b"\x00" + data
    # Parse only the exact flat {"k": v, ...}\n form with verbatim value slices.
    pat = re.compile(rb'"([^"\\]+)":\s*("(?:[^"\\]|\\.)*"|[^,}]+)')
    first_eol = b"\r\n" if lines[0].endswith(b"\r\n") else (b"\n" if lines[0].endswith(b"\n") else b"")
    sample = lines[0].rstrip(b"\r\n")
    if not (sample.startswith(b"{") and sample.endswith(b"}")):
        return b"\x00" + data
    m0 = pat.findall(sample[1:-1])
    if not m0:
        return b"\x00" + data
    keys = [k for k, _ in m0]
    # Reconstruct check on line 0: determine exact separator tokens.
    rebuilt_parts = []
    pos = 1
    for m in pat.finditer(sample, 1, len(sample) - 1):
        rebuilt_parts.append(sample[pos : m.start()])
        rebuilt_parts.append(b"\x00")
        pos = m.end()
    # Extract verbatim key+punct template + value slices; bail cleanly if any line differs.
    # Build literal template pieces between VALUE spans (only value differs across rows!).
    spans0 = list(pat.finditer(sample, 1, len(sample) - 1))
    if len(spans0) != len(keys):
        return b"\x00" + data
    seps: list[bytes] = []
    cur = 0
    for m in spans0:
        vstart = m.start(2)
        seps.append(sample[cur:vstart])
        cur = m.end(2)
    seps.append(sample[cur:])
    n_cols = len(keys)
    cols: list[list[bytes]] = [[] for _ in range(n_cols)]
    bad = 0
    for ln in lines:
        if not ln.endswith(first_eol):
            return b"\x00" + data
        body = ln[: len(ln) - len(first_eol)] if first_eol else ln
        ms = list(pat.finditer(body, 1, len(body) - 1))
        if len(ms) != n_cols:
            return b"\x00" + data
        # Verify exact separator match so reconstruction is 100% byte-identical.
        p = 0
        for ci, m in enumerate(ms):
            if body[p : m.start(2)] != seps[ci]:
                bad += 1
                break
            cols[ci].append(m.group(2))
            p = m.end(2)
        if bad:
            return b"\x00" + data
        if body[p:] != seps[n_cols]:
            return b"\x00" + data

    # Check if any value contains \x00; fallback cleanly if so.
    hdr = bytearray([1, n_cols, len(first_eol)])
    hdr.extend(first_eol)
    hdr.extend(struct.pack("<I", len(lines)))
    for sp in seps:
        hdr.extend(struct.pack("<H", len(sp)))
        hdr.extend(sp)
    body_out = bytearray()
    for ci in range(n_cols):
        joined = b"\n".join(cols[ci])
        if b"\n" in b"".join(cols[ci]):
            return b"\x00" + data
        body_out.extend(struct.pack("<I", len(joined)))
        body_out.extend(joined)
    return bytes(hdr) + bytes(body_out)


def _jsonl_col_transpose_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    n_cols, eol_len = buf[1], buf[2]
    pos = 3
    eol = buf[pos : pos + eol_len]
    pos += eol_len
    n_rows = struct.unpack_from("<I", buf, pos)[0]
    pos += 4
    seps: list[bytes] = []
    for _ in range(n_cols + 1):
        sl = struct.unpack_from("<H", buf, pos)[0]
        pos += 2
        seps.append(buf[pos : pos + sl])
        pos += sl
    cols: list[list[bytes]] = []
    for _ in range(n_cols):
        cl = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        cols.append(buf[pos : pos + cl].split(b"\n"))
        pos += cl
    out = bytearray()
    for r in range(n_rows):
        for ci in range(n_cols):
            out.extend(seps[ci])
            out.extend(cols[ci][r])
        out.extend(seps[n_cols])
        out.extend(eol)
    return bytes(out)


def _csv_col_transpose_fwd(data: bytes) -> bytes:
    """Lossless byte-exact CSV row-to-column transpose (RFC-4180 quote aware, preserves quotes/EOL)."""
    lines = data.splitlines(keepends=True)
    if len(lines) < 32:
        return b"\x00" + data
    eol0 = b"\r\n" if lines[0].endswith(b"\r\n") else (b"\n" if lines[0].endswith(b"\n") else b"")
    # Split preserving exact quoted bytes; bail if embedded newlines inside quotes.
    def split_raw(row: bytes) -> list[bytes] | None:
        fields: list[bytes] = []
        in_q = False
        start = 0
        i = 0
        n = len(row)
        while i < n:
            ch = row[i]
            if ch == 34:  # '"'
                in_q = not in_q
            elif ch == 44 and not in_q:  # ','
                fields.append(row[start:i])
                start = i + 1
            i += 1
        if in_q:
            return None
        fields.append(row[start:])
        return fields

    rows_fields: list[list[bytes]] = []
    n_cols: int | None = None
    eols = bytearray()
    for ln in lines:
        if ln.endswith(b"\r\n"):
            body, el = ln[:-2], 2
        elif ln.endswith(b"\n"):
            body, el = ln[:-1], 1
        else:
            body, el = ln, 0
        eols.append(el)
        fs = split_raw(body)
        if fs is None:
            return b"\x00" + data
        if n_cols is None:
            n_cols = len(fs)
            if n_cols < 2 or n_cols > 255:
                return b"\x00" + data
        elif len(fs) != n_cols:
            return b"\x00" + data
        rows_fields.append(fs)
    assert n_cols is not None
    # Use \x00 field separator inside each column (bail if raw data contains \x00).
    if b"\x00" in data:
        return b"\x00" + data
    uniform_eol = 1 if len(set(eols)) == 1 else 0
    hdr = bytearray([1, n_cols, uniform_eol])
    hdr.extend(struct.pack("<I", len(rows_fields)))
    if uniform_eol:
        hdr.append(eols[0])
    else:
        hdr.extend(eols)
    # Prefix with BYPASS? No — measure pure transpose first (note: Prism TableV2 expects CSV commas so won't fire!).
    body_out = bytearray()
    for ci in range(n_cols):
        joined = b"\x00".join(rf[ci] for rf in rows_fields)
        body_out.extend(struct.pack("<I", len(joined)))
        body_out.extend(joined)
    del eol0
    return bytes(hdr) + bytes(body_out)


def _csv_col_transpose_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    n_cols, uniform_eol = buf[1], buf[2]
    n_rows = struct.unpack_from("<I", buf, 3)[0]
    pos = 7
    if uniform_eol:
        eols = bytes([buf[pos]]) * n_rows
        pos += 1
    else:
        eols = buf[pos : pos + n_rows]
        pos += n_rows
    cols: list[list[bytes]] = []
    for _ in range(n_cols):
        cl = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        cols.append(buf[pos : pos + cl].split(b"\x00"))
        pos += cl
    out = bytearray()
    for r in range(n_rows):
        out.extend(b",".join(cols[ci][r] for ci in range(n_cols)))
        el = eols[r]
        if el == 1:
            out.append(10)
        elif el == 2:
            out.extend(b"\r\n")
    return bytes(out)


def _stride8_delta_plane_fwd(data: bytes, hdr_len: int = 0) -> bytes:
    """Lossless LE u64 lane delta + byte-plane transpose."""
    body_len = len(data) - hdr_len
    n = body_len // 8
    rem = body_len % 8
    if n < 64:
        return b"\x00" + data
    vals = struct.unpack_from(f"<{n}Q", data, hdr_len)
    mask = 0xFFFFFFFFFFFFFFFF
    planes = [bytearray(n) for _ in range(8)]
    prev = 0
    for i, v in enumerate(vals):
        d = (v - prev) & mask
        prev = v
        for l in range(8):
            planes[l][i] = (d >> (8 * l)) & 0xFF
    out = bytearray([1])
    out.extend(struct.pack("<III", hdr_len, n, rem))
    out.extend(data[:hdr_len])
    for pl in planes:
        out.extend(pl)
    if rem:
        out.extend(data[hdr_len + n * 8 :])
    return bytes(out)


def _stride8_delta_plane_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    hdr_len, n, rem = struct.unpack_from("<III", buf, 1)
    pos = 13
    hdr = buf[pos : pos + hdr_len]
    pos += hdr_len
    planes = [buf[pos + l * n : pos + (l + 1) * n] for l in range(8)]
    pos += 8 * n
    tail = buf[pos : pos + rem]
    mask = 0xFFFFFFFFFFFFFFFF
    out = bytearray(hdr_len + n * 8 + rem)
    out[:hdr_len] = hdr
    prev = 0
    for i in range(n):
        d = 0
        for l in range(8):
            d |= planes[l][i] << (8 * l)
        prev = (prev + d) & mask
        struct.pack_into("<Q", out, hdr_len + i * 8, prev)
    if rem:
        out[hdr_len + n * 8 :] = tail
    return bytes(out)


def _shp_vertex_delta_plane_fwd(data: bytes) -> bytes:
    """Lossless ESRI Shapefile Polygon/Polyline vertex (f64 x,y) delta + byte-plane split."""
    if len(data) < 128 or struct.unpack_from(">I", data, 0)[0] != 9994:
        return b"\x00" + data
    stype = struct.unpack_from("<i", data, 32)[0]
    if stype not in (3, 5, 13, 15):
        return b"\x00" + data
    pos = 100
    n = len(data)
    meta = bytearray(data[:100])
    # Collect verbatim header+bbox+parts bytes and raw 16-byte (x,y) vertex slices separately.
    # For each record: 8B rec hdr + content (len_words*2).
    rec_meta: list[bytes] = []
    xs: list[int] = []
    ys: list[int] = []
    pt_counts: list[int] = []
    while pos + 8 <= n:
        rlen = struct.unpack_from(">I", data, pos + 4)[0] * 2
        if pos + 8 + rlen > n:
            return b"\x00" + data
        cstart = pos + 8
        if rlen >= 44:
            rst = struct.unpack_from("<i", data, cstart)[0]
            if rst in (3, 5):
                nparts, npts = struct.unpack_from("<ii", data, cstart + 36)
                voff = cstart + 44 + 4 * nparts
                if voff + npts * 16 == cstart + rlen:
                    meta.extend(data[pos:voff])
                    pt_counts.append(npts)
                    for p in range(npts):
                        xv, yv = struct.unpack_from("<QQ", data, voff + p * 16)
                        xs.append(xv)
                        ys.append(yv)
                    pos += 8 + rlen
                    continue
        # Non-standard or null record preserved verbatim in meta, marked with pt_counts=-1?
        # Bail cleanly if mixed record type for minimal prototype.
        if rlen == 4 and struct.unpack_from("<i", data, cstart)[0] == 0:
            meta.extend(data[pos : pos + 8 + rlen])
            pt_counts.append(0)
            pos += 8 + rlen
            continue
        return b"\x00" + data
    if pos != n or len(xs) < 64:
        return b"\x00" + data
    # XOR delta on IEEE-754 f64 bits preserves exact NaN/-0.0/subnormals, and delta within polygon is tiny!
    mask = 0xFFFFFFFFFFFFFFFF
    xplanes = [bytearray(len(xs)) for _ in range(8)]
    yplanes = [bytearray(len(ys)) for _ in range(8)]
    px = py = 0
    for i, (xv, yv) in enumerate(zip(xs, ys)):
        dx = (xv - px) & mask
        dy = (yv - py) & mask
        px, py = xv, yv
        for l in range(8):
            xplanes[l][i] = (dx >> (8 * l)) & 0xFF
            yplanes[l][i] = (dy >> (8 * l)) & 0xFF
    out = bytearray([1])
    out.extend(struct.pack("<III", len(pt_counts), len(xs), len(meta)))
    for pc in pt_counts:
        out.extend(struct.pack("<I", pc))
    out.extend(meta)
    for pl in xplanes:
        out.extend(pl)
    for pl in yplanes:
        out.extend(pl)
    del rec_meta
    return bytes(out)


def _shp_vertex_delta_plane_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    n_recs, n_pts, meta_len = struct.unpack_from("<III", buf, 1)
    pos = 13
    pt_counts = [struct.unpack_from("<I", buf, pos + i * 4)[0] for i in range(n_recs)]
    pos += n_recs * 4
    meta = buf[pos : pos + meta_len]
    pos += meta_len
    xplanes = [buf[pos + l * n_pts : pos + (l + 1) * n_pts] for l in range(8)]
    pos += 8 * n_pts
    yplanes = [buf[pos + l * n_pts : pos + (l + 1) * n_pts] for l in range(8)]
    out = bytearray(meta[:100])
    mp = 100
    vi = 0
    px = py = 0
    mask = 0xFFFFFFFFFFFFFFFF
    for pc in pt_counts:
        if pc == 0:
            out.extend(meta[mp : mp + 12])
            mp += 12
            continue
        rlen_w = struct.unpack_from(">I", meta, mp + 4)[0]
        rlen = rlen_w * 2
        nparts = struct.unpack_from("<i", meta, mp + 8 + 36)[0]
        hsz = 8 + 44 + 4 * nparts
        assert hsz + pc * 16 == 8 + rlen
        out.extend(meta[mp : mp + hsz])
        mp += hsz
        for _ in range(pc):
            dx = dy = 0
            for l in range(8):
                dx |= xplanes[l][vi] << (8 * l)
                dy |= yplanes[l][vi] << (8 * l)
            px = (px + dx) & mask
            py = (py + dy) & mask
            out.extend(struct.pack("<QQ", px, py))
            vi += 1
    return bytes(out)


def _sqlite_page_group_fwd(data: bytes) -> bytes:
    """Group SQLite3 pages by page-type byte + plane-split 8-byte page headers."""
    if len(data) < 1024 or data[:16] != b"SQLite format 3\x00":
        return b"\x00" + data
    raw_ps = struct.unpack_from(">H", data, 16)[0]
    page_size = 65536 if raw_ps == 1 else raw_ps
    if page_size < 512 or (page_size & (page_size - 1)) != 0:
        return b"\x00" + data
    n_pages = len(data) // page_size
    if n_pages < 4:
        return b"\x00" + data
    rem_off = n_pages * page_size
    order = sorted(range(n_pages), key=lambda p: (data[p * page_size], p))
    inv_perm = bytearray()
    grouped_hdrs = bytearray()
    grouped_bodies = bytearray()
    for p in order:
        base = p * page_size
        inv_perm.extend(struct.pack("<I", p))
        grouped_hdrs.extend(data[base : base + 8])
        grouped_bodies.extend(data[base + 8 : base + page_size])
    h_planes = bytearray()
    for lane in range(8):
        h_planes.extend(grouped_hdrs[lane::8])
    return (
        b"\x01"
        + struct.pack("<IIQ", page_size, n_pages, len(data) - rem_off)
        + bytes(inv_perm)
        + bytes(h_planes)
        + bytes(grouped_bodies)
        + data[rem_off:]
    )


def _sqlite_page_group_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    page_size, n_pages, tail_len = struct.unpack_from("<IIQ", buf, 1)
    pos = 17
    order = [struct.unpack_from("<I", buf, pos + i * 4)[0] for i in range(n_pages)]
    pos += n_pages * 4
    h_planes = buf[pos : pos + n_pages * 8]
    pos += n_pages * 8
    body_len = page_size - 8
    bodies = buf[pos : pos + n_pages * body_len]
    pos += n_pages * body_len
    tail = buf[pos : pos + tail_len]
    out = bytearray(n_pages * page_size + tail_len)
    for rank, p in enumerate(order):
        base = p * page_size
        for lane in range(8):
            out[base + lane] = h_planes[lane * n_pages + rank]
        out[base + 8 : base + page_size] = bodies[rank * body_len : (rank + 1) * body_len]
    if tail_len:
        out[n_pages * page_size :] = tail
    return bytes(out)


def _parse_tga_uncomp_rgb(data: bytes) -> tuple[int, int, int, int, int] | None:
    if len(data) < 18:
        return None
    idlen, cmap, itype = data[0], data[1], data[2]
    if cmap != 0 or itype != 2:
        return None
    w, h, bpp = struct.unpack_from("<HHB", data, 12)
    if w == 0 or h == 0 or bpp not in (24, 32):
        return None
    ch = bpp // 8
    off = 18 + idlen
    px_len = w * h * ch
    if off + px_len > len(data):
        return None
    return off, w, h, ch, len(data) - (off + px_len)


def _tga_bgr_sub_plane_fwd(data: bytes) -> bytes:
    """Lossless uncompressed 24/32bpp TGA: planar BGR(A) + horizontal Sub-delta + verbatim footer."""
    info = _parse_tga_uncomp_rgb(data)
    if info is None:
        return b"\x00" + data
    off, w, h, ch, tail_len = info
    planes = [bytearray(w * h) for _ in range(ch)]
    for y in range(h):
        row_off = off + y * w * ch
        for c in range(ch):
            prev = 0
            dst_row = y * w
            for x in range(w):
                v = data[row_off + x * ch + c]
                planes[c][dst_row + x] = (v - prev) & 0xFF
                prev = v
    out = bytearray([1])
    out.extend(struct.pack("<IHHI", off, w, h, tail_len))
    out.append(ch)
    out.extend(data[:off])
    for pl in planes:
        out.extend(pl)
    if tail_len:
        out.extend(data[off + w * h * ch :])
    return bytes(out)


def _tga_bgr_sub_plane_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    off, w, h, tail_len = struct.unpack_from("<IHHI", buf, 1)
    ch = buf[13]
    pos = 14
    hdr = buf[pos : pos + off]
    pos += off
    npix = w * h
    planes = [buf[pos + c * npix : pos + (c + 1) * npix] for c in range(ch)]
    pos += ch * npix
    tail = buf[pos : pos + tail_len]
    out = bytearray(off + npix * ch + tail_len)
    out[:off] = hdr
    for y in range(h):
        row_off = off + y * w * ch
        dst_row = y * w
        for c in range(ch):
            prev = 0
            pl = planes[c]
            for x in range(w):
                prev = (prev + pl[dst_row + x]) & 0xFF
                out[row_off + x * ch + c] = prev
    if tail_len:
        out[off + npix * ch :] = tail
    return bytes(out)


def _wav_u8_delta_fwd(data: bytes) -> bytes:
    """Lossless 8-bit PCM WAV byte delta (diagnostic vs raw/bypass)."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return b"\x00" + data
    pos = 12
    data_off = data_sz = bps = 0
    while pos + 8 <= len(data):
        cid, csz = struct.unpack_from("<4sI", data, pos)
        if cid == b"fmt " and csz >= 16:
            af, ch, _, _, _, bps = struct.unpack_from("<HHIIHH", data, pos + 8)
            if af != 1 or ch != 1 or bps != 8:
                return b"\x00" + data
        elif cid == b"data":
            data_off, data_sz = pos + 8, csz
            break
        pos += 8 + csz + (csz & 1)
    if bps != 8 or data_sz < 64 or data_off + data_sz > len(data):
        return b"\x00" + data
    body = data[data_off : data_off + data_sz]
    delta = bytearray(len(body))
    prev = 0
    for i, b in enumerate(body):
        delta[i] = (b - prev) & 0xFF
        prev = b
    return b"\x01" + struct.pack("<II", data_off, data_sz) + data[:data_off] + bytes(delta) + data[data_off + data_sz :]


def _wav_u8_delta_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    data_off, data_sz = struct.unpack_from("<II", buf, 1)
    hdr = buf[9 : 9 + data_off]
    delta = buf[9 + data_off : 9 + data_off + data_sz]
    tail = buf[9 + data_off + data_sz :]
    body = bytearray(data_sz)
    prev = 0
    for i, d in enumerate(delta):
        prev = (prev + d) & 0xFF
        body[i] = prev
    return hdr + bytes(body) + tail


def _pdf_stream_split_fwd(data: bytes) -> bytes:
    """Separate PDF object/dict text from binary stream payloads verbatim."""
    if not data.startswith(b"%PDF-"):
        return b"\x00" + data
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(data)
    while True:
        s = data.find(b"stream", pos)
        if s < 0:
            break
        # Must end with \r\n or \n right after "stream".
        ds = s + 6
        if ds < n and data[ds : ds + 2] == b"\r\n":
            ds += 2
        elif ds < n and data[ds : ds + 1] == b"\n":
            ds += 1
        else:
            pos = ds
            continue
        e = data.find(b"endstream", ds)
        if e < 0:
            break
        spans.append((ds, e))
        pos = e + 9
    if len(spans) < 2:
        return b"\x00" + data
    meta = bytearray()
    streams = bytearray()
    meta.extend(struct.pack("<I", len(spans)))
    cur = 0
    for ds, e in spans:
        meta.extend(struct.pack("<II", ds - cur, e - ds))
        cur = e
    cur = 0
    for ds, e in spans:
        meta.extend(data[cur:ds])
        streams.extend(data[ds:e])
        cur = e
    meta.extend(data[cur:])
    return b"\x01" + struct.pack("<I", len(meta)) + bytes(meta) + bytes(streams)


def _pdf_stream_split_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    meta_len = struct.unpack_from("<I", buf, 1)[0]
    meta = buf[5 : 5 + meta_len]
    streams = buf[5 + meta_len :]
    n_sp = struct.unpack_from("<I", meta, 0)[0]
    p = 4
    lens = []
    for _ in range(n_sp):
        lens.append(struct.unpack_from("<II", meta, p))
        p += 8
    out = bytearray()
    sp = 0
    for mlen, slen in lens:
        out.extend(meta[p : p + mlen])
        p += mlen
        out.extend(streams[sp : sp + slen])
        sp += slen
    out.extend(meta[p:])
    return bytes(out)


@dataclasses.dataclass(frozen=True)
class Transform:
    name: str
    forward: Callable[[bytes], bytes]
    inverse: Callable[[bytes], bytes]
    diagnostic: bool = False


XF: dict[str, Transform] = {
    t.name: t
    for t in (
        Transform("identity", lambda b: b, lambda b: b),
        Transform("diag_bypass_router", _bypass_hdr_fwd, _bypass_hdr_inv, diagnostic=True),
        Transform("jsonl_col_transpose", _jsonl_col_transpose_fwd, _jsonl_col_transpose_inv),
        Transform("csv_col_transpose", _csv_col_transpose_fwd, _csv_col_transpose_inv),
        Transform("shp_vertex_delta_plane", _shp_vertex_delta_plane_fwd, _shp_vertex_delta_plane_inv),
        Transform("stride8_delta_plane", _stride8_delta_plane_fwd, _stride8_delta_plane_inv),
        Transform("sqlite_page_group", _sqlite_page_group_fwd, _sqlite_page_group_inv),
        Transform("tga_bgr_sub_plane", _tga_bgr_sub_plane_fwd, _tga_bgr_sub_plane_inv),
        Transform("wav_u8_delta", _wav_u8_delta_fwd, _wav_u8_delta_inv),
        Transform("pdf_stream_split", _pdf_stream_split_fwd, _pdf_stream_split_inv),
    )
}


def analyze_chunk_compressibility(path: pathlib.Path, chunk_sz: int = 262_144) -> dict[str, object]:
    """Slice-by-slice entropy + zlib-3 gain map for raw-bailout containers."""
    assert_not_holdout_v6(path)
    data = path.read_bytes()
    n = len(data)
    compressible = 0
    near_miss = 0
    incomp = 0
    h0_vals: list[float] = []
    zlib_saved = 0
    examples: list[dict[str, object]] = []
    for off in range(0, n, chunk_sz):
        ck = data[off : off + chunk_sz]
        if len(ck) < 4096:
            continue
        h0 = shannon_bpb(collections.Counter(ck), len(ck))
        h0_vals.append(h0)
        zb = len(zlib.compress(ck, 3))
        ratio = zb / len(ck)
        if ratio < 0.99:
            zlib_saved += len(ck) - zb
        if ratio < 0.95:
            compressible += 1
        elif ratio < 0.99:
            near_miss += 1
        else:
            incomp += 1
        if len(examples) < 8 and ratio < 0.985:
            examples.append({"off_mb": round(off / 1e6, 2), "h0": round(h0, 3), "zlib3_ratio": round(ratio, 4)})
    return {
        "file": path.name,
        "bytes": n,
        "chunk_sz": chunk_sz,
        "chunks_total": len(h0_vals),
        "chunks_zlib_lt_0_95": compressible,
        "chunks_zlib_0_95_to_0_99": near_miss,
        "chunks_zlib_ge_0_99": incomp,
        "zlib3_total_saved_bytes": zlib_saved,
        "h0_min": round(min(h0_vals), 4) if h0_vals else 0.0,
        "h0_med": round(sorted(h0_vals)[len(h0_vals) // 2], 4) if h0_vals else 0.0,
        "h0_max": round(max(h0_vals), 4) if h0_vals else 0.0,
        "sample_compressible_chunks": examples,
    }


def analyze_csv_columns(path: pathlib.Path, max_rows: int = 20_000) -> dict[str, object]:
    assert_not_holdout_v6(path)
    with path.open(newline="") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        cols: list[list[bytes]] = [[] for _ in hdr]
        n = 0
        for row in rdr:
            if len(row) != len(hdr):
                continue
            for i, v in enumerate(row):
                cols[i].append(v.encode("utf-8"))
            n += 1
            if n >= max_rows:
                break
    stats = []
    for name, vals in zip(hdr, cols):
        blob = b"\n".join(vals)
        zb = len(zlib.compress(blob, 6))
        empty_pct = 100.0 * sum(1 for v in vals if not v) / max(1, n)
        stats.append({
            "col": name,
            "raw_b": len(blob),
            "zlib6_b": zb,
            "empty_pct": round(empty_pct, 1),
            "uniq": len(set(vals)),
        })
    stats.sort(key=lambda x: x["zlib6_b"], reverse=True)
    return {"file": path.name, "rows_sampled": n, "n_cols": len(hdr), "top_cols_by_zlib6": stats[:10]}


def analyze_sqlite_ascii_nul(path: pathlib.Path) -> dict[str, object]:
    assert_not_holdout_v6(path)
    raw = path.read_bytes()
    n = len(raw)
    nul = raw.count(0)
    printable = sum(1 for b in raw if 32 <= b <= 126 or b in (9, 10, 13))
    return {
        "file": path.name,
        "bytes": n,
        "nul_pct": round(100.0 * nul / max(1, n), 2),
        "ascii_pct": round(100.0 * printable / max(1, n), 2),
        "ascii_plus_nul_pct": round(100.0 * (nul + printable) / max(1, n), 2),
    }


def analyze_wav_stats(path: pathlib.Path) -> dict[str, object]:
    assert_not_holdout_v6(path)
    raw = path.read_bytes()
    pos = 12
    doff = dsz = bps = ch = sr = 0
    while pos + 8 <= len(raw):
        cid, csz = struct.unpack_from("<4sI", raw, pos)
        if cid == b"fmt " and csz >= 16:
            _, ch, sr, _, _, bps = struct.unpack_from("<HHIIHH", raw, pos + 8)
        elif cid == b"data":
            doff, dsz = pos + 8, csz
            break
        pos += 8 + csz + (csz & 1)
    body = raw[doff : doff + dsz]
    same = sum(1 for a, b in zip(body, body[1:]) if a == b)
    return {
        "file": path.name,
        "bytes": len(raw),
        "ch": ch,
        "sr": sr,
        "bps": bps,
        "uniq_bytes": len(set(body)),
        "adj_equal_pct": round(100.0 * same / max(1, len(body) - 1), 2),
        "entropy": cond_entropy(body),
    }


def analyze_pdf_regions(path: pathlib.Path) -> dict[str, object]:
    assert_not_holdout_v6(path)
    raw = path.read_bytes()
    n = len(raw)
    stream_b = flate_b = other_b = 0
    pos = 0
    n_streams = n_flate = 0
    while True:
        s = raw.find(b"stream", pos)
        if s < 0:
            break
        ds = s + 6
        if raw[ds : ds + 2] == b"\r\n":
            ds += 2
        elif raw[ds : ds + 1] == b"\n":
            ds += 1
        else:
            pos = ds
            continue
        e = raw.find(b"endstream", ds)
        if e < 0:
            break
        n_streams += 1
        blen = e - ds
        stream_b += blen
        hdr = raw[max(0, s - 256) : s]
        if b"/FlateDecode" in hdr:
            flate_b += blen
            n_flate += 1
        else:
            other_b += blen
        pos = e + 9
    return {
        "file": path.name,
        "bytes": n,
        "n_streams": n_streams,
        "n_flate_streams": n_flate,
        "flate_bytes": flate_b,
        "raw_stream_bytes": other_b,
        "non_stream_bytes": n - stream_b,
        "entropy_head": cond_entropy(raw),
        "entropy_mid": cond_entropy(raw[n // 2 : n // 2 + 65536]),
    }


def analyze_elf_sections(path: pathlib.Path) -> dict[str, object]:
    """Quick 256 KiB slice entropy + E8/E9 density probe across foundry_forge_x86_64."""
    assert_not_holdout_v6(path)
    sz = path.stat().st_size
    slices = []
    with path.open("rb") as f:
        for frac in (0.0, 0.15, 0.35, 0.55, 0.75, 0.90):
            off = int(sz * frac) & ~4095
            f.seek(off)
            ck = f.read(262_144)
            e89 = ck.count(0xE8) + ck.count(0xE9)
            zb = len(zlib.compress(ck, 3))
            slices.append({
                "off_mb": round(off / 1e6, 1),
                "h0": round(shannon_bpb(collections.Counter(ck), len(ck)), 3),
                "e8e9_per_kb": round(1024.0 * e89 / max(1, len(ck)), 2),
                "zlib3_ratio": round(zb / max(1, len(ck)), 3),
            })
    return {"file": path.name, "bytes": sz, "slices": slices}


def run_experiment_suite(
    prism: PrismV7,
    baselines: dict[str, dict[str, int]],
) -> list[dict[str, object]]:
    groups: list[tuple[str, list[tuple[str, str]], tuple[int, ...], list[str]]] = [
        (
            "logs_jsonl",
            [("orc_date2038.jsonl", "dev"), ("orc_nulls_snappy.jsonl", "val")],
            (3, 9),
            ["identity", "diag_bypass_router", "jsonl_col_transpose"],
        ),
        (
            "tables_csv_tsv",
            [("oa_runways.csv", "dev"), ("oa_navaids.csv", "val"), ("oa_regions.csv", "val"), ("pd_drxfcd_g.csv", "dev")],
            (3, 9),
            ["identity", "diag_bypass_router", "csv_col_transpose"],
        ),
        (
            "geojson_gis_shp",
            [("gpd_qgis_union.shp", "dev"), ("gpd_qgis_diff.shp", "val"), ("gpd_qgis_symdiff.shp", "val")],
            (3, 9),
            ["identity", "diag_bypass_router", "stride8_delta_plane", "shp_vertex_delta_plane"],
        ),
        (
            "databases_sqlite",
            [("pb_auxiliary.db", "dev"), ("sqlpage.db", "val"), ("pb_data.db", "val")],
            (3, 9),
            ["identity", "diag_bypass_router", "sqlite_page_group"],
        ),
        (
            "docs_pdf",
            [("pypdf_fontsampler.pdf", "dev")],
            (3, 9),
            ["identity", "pdf_stream_split"],
        ),
        (
            "audio_wav_u8",
            [("raylib_coin.wav", "dev"), ("raylib_weird.wav", "val"), ("raylib_boom.wav", "val")],
            (3, 9),
            ["identity", "diag_bypass_router", "wav_u8_delta"],
        ),
        (
            "raster_bmp_idx",
            [("sfml_sidebar.bmp", "dev"), ("sfml_header.bmp", "val")],
            (3, 9),
            ["identity", "diag_bypass_router"],
        ),
        (
            "raster_tga",
            [("assimp_duckCM.tga", "dev"), ("assimp_concrete.tga", "val")],
            (3, 9),
            ["identity", "diag_bypass_router", "tga_bgr_sub_plane"],
        ),
    ]

    results: list[dict[str, object]] = []
    for cat, files, levels, tnames in groups:
        loaded: list[tuple[str, str, bytes]] = []
        for fn, split in files:
            p = H5_DATA / fn
            assert_not_holdout_v6(p)
            loaded.append((fn, split, p.read_bytes()))

        ref_codec_by_lvl = {3: "zstd:3", 9: "br:11", 10: "br:11"}
        for lvl in levels:
            ref_c = ref_codec_by_lvl[lvl]
            ref_dev = sum(baselines[fn].get(ref_c, 0) for fn, sp, _ in loaded if sp == "dev")
            ref_val = sum(baselines[fn].get(ref_c, 0) for fn, sp, _ in loaded if sp == "val")
            base_dev = base_val = None
            for tname in tnames:
                xf = XF[tname]
                d_raw = d_out = v_raw = v_out = 0
                ok_all = True
                enc_s = dec_s = 0.0
                per_file: dict[str, int] = {}
                for fn, sp, raw in loaded:
                    sha = hashlib.sha256(raw).digest()
                    t0 = time.perf_counter()
                    tr = xf.forward(raw)
                    pk = prism.compress(tr, level=lvl)
                    enc_s += time.perf_counter() - t0
                    t1 = time.perf_counter()
                    unp = prism.decompress(pk)
                    res = xf.inverse(unp)
                    dec_s += time.perf_counter() - t1
                    if hashlib.sha256(res).digest() != sha:
                        ok_all = False
                    per_file[fn] = len(pk)
                    if sp == "dev":
                        d_raw += len(raw)
                        d_out += len(pk)
                    else:
                        v_raw += len(raw)
                        v_out += len(pk)
                if tname == "identity":
                    base_dev, base_val = d_out, v_out
                assert base_dev is not None and base_val is not None
                dd = 100.0 * (d_out - base_dev) / max(1, base_dev)
                vd = 100.0 * (v_out - base_val) / max(1, base_val)
                if not ok_all:
                    status = "rejected_corrupt"
                elif tname == "identity":
                    status = "baseline"
                elif xf.diagnostic:
                    status = "diagnostic_probe"
                elif v_raw > 0 and dd < -0.5 and vd > 0.2:
                    status = "rejected_overfit"
                elif dd < -0.5 and (v_raw == 0 or vd <= 0.0):
                    status = "kept"
                else:
                    status = "rejected_dominated"
                rec = {
                    "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "campaign": "phase11_targeted_cf63f4a",
                    "category": cat,
                    "backend": f"prism_v7_l{lvl}",
                    "name": f"{cat}:{tname}",
                    "status": status,
                    "byte_exact": ok_all,
                    "dev_raw": d_raw,
                    "dev_out": d_out,
                    "dev_delta_pct": round(dd, 2),
                    "val_raw": v_raw,
                    "val_out": v_out,
                    "val_delta_pct": round(vd, 2),
                    "ref_codec": ref_c,
                    "ref_dev_out": ref_dev,
                    "ref_val_out": ref_val,
                    "enc_mbs": round(((d_raw + v_raw) / 1e6) / max(1e-9, enc_s), 2),
                    "dec_mbs": round(((d_raw + v_raw) / 1e6) / max(1e-9, dec_s), 2),
                    "per_file": per_file,
                }
                results.append(rec)
                print(
                    f"  [{cat:16s} L{lvl}] {tname:24s} {status:18s} "
                    f"dev={d_out:,} ({dd:+.2f}%) val={v_out:,} ({vd:+.2f}%) "
                    f"[{ref_c}: {ref_dev:,}/{ref_val:,}]"
                )
    return results


def main() -> int:
    t0 = time.perf_counter()
    lib_path = REPO_ROOT / "target/w-research/release/libprism_ffi.dylib"
    prism = PrismV7(lib_path)
    baselines = load_h5_baselines()

    print("1. First-principles MDL & structure diagnostics (reclassified holdout-v5, zero holdout-v6)...")
    diagnostics = {
        "raw_bailout_containers": [
            analyze_chunk_compressibility(H5_DATA / "foundry_v111_linux_amd64.tar.gz", 262_144),
            analyze_chunk_compressibility(H5_DATA / "orc_test_seek.orc", 65_536),
        ],
        "csv_columns": [
            analyze_csv_columns(H5_DATA / "oa_runways.csv"),
        ],
        "sqlite_ascii_nul": [
            analyze_sqlite_ascii_nul(H5_DATA / "pb_auxiliary.db"),
            analyze_sqlite_ascii_nul(H5_DATA / "sqlpage.db"),
            analyze_sqlite_ascii_nul(H5_DATA / "pb_data.db"),
        ],
        "wav_u8_stats": [
            analyze_wav_stats(H5_DATA / fn)
            for fn in ("raylib_coin.wav", "raylib_weird.wav", "raylib_boom.wav", "raylib_buttonfx.wav", "raylib_spring.wav")
        ],
        "pdf_regions": [
            analyze_pdf_regions(H5_DATA / "pypdf_fontsampler.pdf"),
        ],
        "elf_sections": [
            analyze_elf_sections(H5_DATA / "foundry_forge_x86_64"),
        ],
    }

    print("2. Real-cf63f4a PrismV7 transform & diagnostic-bypass discovery suite...")
    experiments = run_experiment_suite(prism, baselines)

    with REGISTRY_PATH.open("a") as f:
        for rec in experiments:
            if rec["status"] != "diagnostic_probe":
                row = {k: v for k, v in rec.items() if k != "per_file"}
                f.write(json.dumps(row) + "\n")

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "frozen_codec": "cf63f4a (phase10-checkpoint)",
        "corpus": "reclassified holdout-v5 dev/val (zero holdout-v6 access)",
        "diagnostics": diagnostics,
        "experiments": experiments,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Phase 11A Targeted MDL & Real-`cf63f4a` Discovery Report",
        "",
        f"- Generated: `{report['generated_utc']}` (`{report['elapsed_s']:.1f}s`)",
        "- Codec: `cf63f4a` (`phase10-checkpoint`) via `target/w-research/release/libprism_ffi.dylib`",
        "- Corpus: formally reclassified `holdout-v5` dev/val split (**zero `holdout-v6` access**)",
        "",
        "## 1. Raw-Bailout Container Compressibility Maps (`zlib -3` chunks)",
        "",
    ]
    for c in diagnostics["raw_bailout_containers"]:
        lines.append(
            f"- **`{c['file']}`** ({c['bytes']:,} B, `{c['chunk_sz'] // 1024} KiB` chunks): "
            f"`<0.95`: **{c['chunks_zlib_lt_0_95']}**, `0.95..0.99`: **{c['chunks_zlib_0_95_to_0_99']}**, "
            f"`>=0.99`: {c['chunks_zlib_ge_0_99']} | `zlib:3` total saved: **{c['zlib3_total_saved_bytes']:,} B** | "
            f"`h0` min/med/max = `{c['h0_min']} / {c['h0_med']} / {c['h0_max']}`"
        )
    lines.extend(["", "## 2. Real-`cf63f4a` Transform Experiments (100% Headers Charged, SHA-256 Exact)", "",
                  "| Category | Backend | Transform | Status | Dev B (Δ) | Val B (Δ) | Ref (`z3`/`br11`) |",
                  "|---|---|---|---|---:|---:|---:|"])
    for r in experiments:
        lines.append(
            f"| `{r['category']}` | `{r['backend']}` | `{r['name'].split(':',1)[1]}` | `{r['status']}` | "
            f"{r['dev_out']:,} ({r['dev_delta_pct']:+.2f}%) | {r['val_out']:,} ({r['val_delta_pct']:+.2f}%) | "
            f"{r['ref_dev_out']:,} / {r['ref_val_out']:,} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_JSON} and {OUT_MD} in {report['elapsed_s']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
