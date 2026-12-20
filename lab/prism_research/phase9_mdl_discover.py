#!/usr/bin/env python3
"""Phase 9 targeted MDL + real-b1837e7 reversible-transform discovery.

Analyzes reclassified holdout-v3 problem categories:
  geojson_gis, source_code (< 100 KB), web_css_js_min, databases (SQLite/GPKG),
  archives_tar, numeric_arrays (QuickDraw u8 .npy), bin_wasm.

Uses deterministic disjoint dev/val splits inside reclassified holdout-v3,
charges 100% of every transform header/table/dictionary, verifies SHA-256
byte-exact roundtrip on every input, runs against REAL b1837e7 PrismV7
(L3/L9/L10 via libprism_ffi.dylib), appends all runs to registry.jsonl,
and writes phase9_report.{json,md}. Strictly forbids holdout-v4 access.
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
from typing import Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESEARCH_DIR = pathlib.Path(__file__).resolve().parent
H3_DATA = REPO_ROOT / "target" / "holdout-v3-data"
H3_EVID = REPO_ROOT / "lab" / "realworld" / "v7_bench" / "evidence" / "phase8" / "holdout_v3"
REGISTRY_PATH = RESEARCH_DIR / "registry.jsonl"
OUT_JSON = RESEARCH_DIR / "phase9_report.json"
OUT_MD = RESEARCH_DIR / "phase9_report.md"

sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))
from prism_py import PrismV7  # noqa: E402

TARGET_CATS = (
    "geojson_gis",
    "source_code",
    "web_css_js_min",
    "databases",
    "archives_tar",
    "numeric_arrays",
    "bin_wasm",
)

MAX_SLICE_BYTES = 262_144
MAX_TAR_BYTES = 8 * 1024 * 1024
PHRASE_RE = re.compile(
    rb'[<"][A-Za-z0-9_./:-]{3,20}[>"= :]|[A-Za-z_][A-Za-z0-9_$-]{3,19}'
)
JSON_KEY_RE = re.compile(rb'"([A-Za-z0-9_./-]{2,28})":')
COORD_PAIR_RE = re.compile(rb'\[(-?\d{1,3}(?:\.\d+)?),(-?\d{1,2}(?:\.\d+)?)\]')
CSS_TOK_RE = re.compile(
    rb'(?:--[a-z0-9-]+|[a-z-]+:(?!//)|[.#][a-zA-Z_-][a-zA-Z0-9_-]{2,24}|rgba?\([^)]{3,20}\)|[0-9]+(?:\.[0-9]+)?(?:rem|px|em|%|vw|vh))'
)


def assert_not_holdout_v4(path: pathlib.Path) -> None:
    s = str(path)
    if "holdout-v4" in s or "holdout_v4" in s:
        raise ValueError(f"Refusing to access sealed holdout-v4 path: {path}")


def shannon_bpb(counts: collections.Counter[int] | list[int], total: int) -> float:
    if total <= 0:
        return 0.0
    lt = math.log2(total)
    vals = counts.values() if isinstance(counts, dict) else counts
    return sum(c * (lt - math.log2(c)) for c in vals if c) / total


def stride_o0_and_delta(data: bytes, strides: tuple[int, ...]) -> dict[str, dict[str, float]]:
    h0 = shannon_bpb(collections.Counter(data), len(data))
    out: dict[str, dict[str, float]] = {}
    for s in strides:
        if len(data) <= s * 2:
            continue
        pb = 0.0
        for r in range(s):
            sl = data[r::s]
            pb += shannon_bpb(collections.Counter(sl), len(sl)) * len(sl)
        pb /= len(data)
        dc = collections.Counter((a - b) & 0xFF for a, b in zip(data[s:], data))
        db = shannon_bpb(dc, len(data) - s)
        out[str(s)] = {
            "plane_gain_bpb": round(h0 - pb, 4),
            "delta_gain_bpb": round(h0 - db, 4),
        }
    return out


# ---------------------------------------------------------------------------
# Reversible Domain Transforms (every header/table byte 100% charged)
# ---------------------------------------------------------------------------

def _esc_dict_fwd(data: bytes, pat: re.Pattern[bytes], max_entries: int, esc: int = 0xFD) -> bytes:
    counts = collections.Counter(pat.findall(data))
    esc_c = data.count(esc)
    prof = sorted(
        ((c * (len(t) - 2) - (len(t) + 1), t) for t, c in counts.items() if len(t) >= 4 and c >= 3 and c * (len(t) - 2) > len(t) + 1),
        reverse=True,
    )[:min(max_entries, 255)]
    if not prof or sum(s for s, _ in prof) - esc_c <= 32:
        return b"\x00" + data
    vocab = [t for _, t in prof]
    idx_map = {t: i for i, t in enumerate(vocab)}
    hdr = bytearray([1, esc, len(vocab)])
    for t in vocab:
        hdr.append(len(t))
        hdr.extend(t)
    esc_b = bytes([esc])
    esc_r = bytes([esc, 0xFF])
    body = bytearray()
    pos = 0
    for m in pat.finditer(data):
        ms, me = m.span()
        gap = data[pos:ms]
        body.extend(gap.replace(esc_b, esc_r) if esc in gap else gap)
        tok = m.group(0)
        slot = idx_map.get(tok)
        if slot is not None:
            body.extend((esc, slot))
        else:
            body.extend(tok.replace(esc_b, esc_r) if esc in tok else tok)
        pos = me
    tail = data[pos:]
    body.extend(tail.replace(esc_b, esc_r) if esc in tail else tail)
    return bytes(hdr) + bytes(body)


def _esc_dict_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    esc, n = buf[1], buf[2]
    pos = 3
    vocab = []
    for _ in range(n):
        ln = buf[pos]
        pos += 1
        vocab.append(buf[pos : pos + ln])
        pos += ln
    out = bytearray()
    end = len(buf)
    while pos < end:
        b = buf[pos]
        pos += 1
        if b == esc:
            code = buf[pos]
            pos += 1
            if code == 0xFF:
                out.append(esc)
            else:
                out.extend(vocab[code])
        else:
            out.append(b)
    return bytes(out)


def _sqlite_page_group_fwd(data: bytes) -> bytes:
    """Group SQLite3 page-type flags, 8-byte B-tree header bytes, and bodies verbatim."""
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
    hdr_bytes = bytearray(n_pages * 8)
    body_bytes = bytearray(n_pages * (page_size - 8))
    # Page 0 keeps its 100-byte file header inside bytes 0..8 -> still invertible identically!
    hp = bp = 0
    for p in range(n_pages):
        base = p * page_size
        hdr_bytes[hp : hp + 8] = data[base : base + 8]
        hp += 8
        body_bytes[bp : bp + page_size - 8] = data[base + 8 : base + page_size]
        bp += page_size - 8
    # Group page body by 1-byte page type (leaf table 0x0D, leaf index 0x0A, interior 0x05/0x02, overflow/other).
    order = sorted(range(n_pages), key=lambda p: (data[p * page_size], p))
    inv_perm = bytearray()
    grouped_bodies = bytearray()
    grouped_hdrs = bytearray()
    for p in order:
        inv_perm.extend(struct.pack("<I", p))
        grouped_hdrs.extend(hdr_bytes[p * 8 : (p + 1) * 8])
        grouped_bodies.extend(body_bytes[p * (page_size - 8) : (p + 1) * (page_size - 8)])
    # Also separate 1st byte of each 8-byte header (type plane) for tighter entropy.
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


def _parse_npy_u8_2d(data: bytes) -> tuple[int, int, int] | None:
    if len(data) < 12 or data[:6] != b"\x93NUMPY":
        return None
    ver = data[6]
    if ver == 1:
        hlen = struct.unpack_from("<H", data, 8)[0]
        body_off = 10 + hlen
        hdr_txt = data[10:body_off].decode("latin1")
    elif ver == 2:
        hlen = struct.unpack_from("<I", data, 8)[0]
        body_off = 12 + hlen
        hdr_txt = data[12:body_off].decode("latin1")
    else:
        return None
    if "'|u1'" not in hdr_txt and '"|u1"' not in hdr_txt:
        return None
    m = re.search(r"'shape'\s*:\s*\((\d+),\s*(\d+)(?:,\s*(\d+))?\)", hdr_txt)
    if not m:
        return None
    n_items = int(m.group(1))
    d1 = int(m.group(2))
    d2 = int(m.group(3)) if m.group(3) else 1
    row_len = d1 * d2
    if row_len != 784:
        return None
    if body_off + n_items * row_len != len(data):
        return None
    return body_off, n_items, 28


def _npy_row_delta_2d_fwd(data: bytes) -> bytes:
    """Lossless 2D row-Sub+Up delta on (N, 784) u8 .npy 28x28 image tensors."""
    info = _parse_npy_u8_2d(data)
    if info is None:
        return b"\x00" + data
    body_off, n_items, side = info
    img_sz = side * side
    out = bytearray(1 + 4 + body_off + n_items * img_sz)
    out[0] = 1
    struct.pack_into("<I", out, 1, body_off)
    out[5 : 5 + body_off] = data[:body_off]
    dst = 5 + body_off
    for k in range(n_items):
        src = body_off + k * img_sz
        # Row 0: left-delta; rows 1..27: up-delta (vector-friendly, zero serial dependency!).
        out[dst] = data[src]
        for x in range(1, side):
            out[dst + x] = (data[src + x] - data[src + x - 1]) & 0xFF
        for y in range(1, side):
            r = src + y * side
            p = r - side
            d = dst + y * side
            for x in range(side):
                out[d + x] = (data[r + x] - data[p + x]) & 0xFF
        dst += img_sz
    return bytes(out)


def _npy_row_delta_2d_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    body_off = struct.unpack_from("<I", buf, 1)[0]
    side = 28
    img_sz = side * side
    raw_len = len(buf) - 5
    out = bytearray(raw_len)
    out[:body_off] = buf[5 : 5 + body_off]
    n_items = (raw_len - body_off) // img_sz
    for k in range(n_items):
        s = 5 + body_off + k * img_sz
        d = body_off + k * img_sz
        out[d] = buf[s]
        for x in range(1, side):
            out[d + x] = (buf[s + x] + out[d + x - 1]) & 0xFF
        for y in range(1, side):
            sr = s + y * side
            dr = d + y * side
            dp = dr - side
            for x in range(side):
                out[dr + x] = (buf[sr + x] + out[dp + x]) & 0xFF
    return bytes(out)


def _tar_group_by_ext_fwd(data: bytes) -> bytes:
    """Lossless POSIX ustar tar reordering: headers verbatim, payloads grouped by extension."""
    if len(data) < 2048 or len(data) % 512 != 0:
        return b"\x00" + data
    pos = 0
    members: list[tuple[str, int, int, int]] = []  # (ext, data_off, size, pad_len)
    meta = bytearray()
    n = len(data)
    while pos + 512 <= n:
        hdr = data[pos : pos + 512]
        if not any(hdr):
            # Trailing zero blocks preserved verbatim.
            break
        if hdr[257:262] != b"ustar":
            return b"\x00" + data
        size_raw = hdr[124:136].split(b"\x00", 1)[0].strip()
        try:
            fsize = int(size_raw, 8) if size_raw else 0
        except ValueError:
            return b"\x00" + data
        typeflag = hdr[156:157]
        name = hdr[:100].split(b"\x00", 1)[0].decode("latin1")
        dot = name.rfind(".")
        ext = name[dot:].lower()[:8] if dot >= 0 else ""
        meta.extend(hdr)
        pos += 512
        if typeflag in (b"0", b"\x00") and fsize > 0:
            pad = (512 - (fsize % 512)) % 512
            if pos + fsize + pad > n:
                return b"\x00" + data
            members.append((ext, pos, fsize, pad))
            pos += fsize + pad
        else:
            pad = (512 - (fsize % 512)) % 512 if fsize > 0 else 0
            if pos + fsize + pad > n:
                return b"\x00" + data
            if fsize + pad > 0:
                members.append(("__special__", pos, fsize, pad))
            pos += fsize + pad
    if len(members) < 4:
        return b"\x00" + data
    trailing_zeros = data[pos:]
    # Group payloads by extension so identical code/text filetypes sit contiguous inside LZ window!
    order = sorted(range(len(members)), key=lambda i: (members[i][0], i))
    payloads = bytearray()
    perm_bytes = bytearray()
    for i in order:
        _, off, fsize, pad = members[i]
        perm_bytes.extend(struct.pack("<I", i))
        payloads.extend(data[off : off + fsize])
        # Store padding separately? Keep exact pad bytes (usually zeros) right after file!
        payloads.extend(data[off + fsize : off + fsize + pad])
    return (
        b"\x01"
        + struct.pack("<IIQQ", len(members), len(meta) // 512, len(payloads), len(trailing_zeros))
        + bytes(perm_bytes)
        + bytes(meta)
        + bytes(payloads)
        + trailing_zeros
    )


def _tar_group_by_ext_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    n_mem, n_hdrs, pay_len, tail_len = struct.unpack_from("<IIQQ", buf, 1)
    pos = 25
    order = [struct.unpack_from("<I", buf, pos + i * 4)[0] for i in range(n_mem)]
    pos += n_mem * 4
    meta = buf[pos : pos + n_hdrs * 512]
    pos += n_hdrs * 512
    payloads = buf[pos : pos + pay_len]
    tail = buf[pos + pay_len : pos + pay_len + tail_len]

    # Parse member sizes in original header order.
    sizes: list[int] = []
    for h in range(n_hdrs):
        hdr = meta[h * 512 : (h + 1) * 512]
        size_raw = hdr[124:136].split(b"\x00", 1)[0].strip()
        fsize = int(size_raw, 8) if size_raw else 0
        typeflag = hdr[156:157]
        if (typeflag in (b"0", b"\x00") and fsize > 0) or fsize > 0:
            pad = (512 - (fsize % 512)) % 512
            sizes.append(fsize + pad)

    chunks_by_idx: dict[int, bytes] = {}
    ppos = 0
    for idx in order:
        ln = sizes[idx]
        chunks_by_idx[idx] = payloads[ppos : ppos + ln]
        ppos += ln

    out = bytearray()
    mi = 0
    for h in range(n_hdrs):
        hdr = meta[h * 512 : (h + 1) * 512]
        out.extend(hdr)
        size_raw = hdr[124:136].split(b"\x00", 1)[0].strip()
        fsize = int(size_raw, 8) if size_raw else 0
        if fsize > 0:
            out.extend(chunks_by_idx[mi])
            mi += 1
    out.extend(tail)
    return bytes(out)


def _geojson_coord_delta_fwd(data: bytes) -> bytes:
    """Lossless fixed-precision delta encoding of GeoJSON [lon,lat] decimal pairs."""
    matches = list(COORD_PAIR_RE.finditer(data))
    if len(matches) < 64:
        return b"\x00" + data
    # Only encode pairs whose decimal precision <= 6 and lossless str roundtrip matches verbatim!
    out = bytearray()
    raw_escapes = bytearray()
    # Simple zig-zag delta for scaled integers (1e6), falling back to verbatim text on mismatch.
    pos = 0
    prev_x = prev_y = 0
    deltas = bytearray()
    mask = bytearray()
    encoded = 0
    for m in matches:
        sx, sy = m.group(1), m.group(2)
        if b"." in sx:
            ix_p, fx_p = sx.split(b".", 1)
            dx = len(fx_p)
        else:
            dx = 0
        if b"." in sy:
            iy_p, fy_p = sy.split(b".", 1)
            dy = len(fy_p)
        else:
            dy = 0
        if dx <= 6 and dy <= 6:
            # Parse exact scaled int without floats.
            def parse_scaled(bs: bytes, dec: int) -> int | None:
                neg = bs.startswith(b"-")
                t = bs[1:] if neg else bs
                if b"." in t:
                    a, b = t.split(b".", 1)
                    val = int(a) * (10 ** dec) + int(b)
                else:
                    val = int(t) * (10 ** dec)
                return -val if neg else val
            def fmt_scaled(v: int, dec: int) -> bytes:
                neg = v < 0
                av = -v if neg else v
                if dec == 0:
                    return (b"-" if neg else b"") + str(av).encode()
                scale = 10 ** dec
                return (b"-" if neg else b"") + f"{av // scale}.{av % scale:0{dec}d}".encode()
            vx = parse_scaled(sx, dx)
            vy = parse_scaled(sy, dy)
            if vx is not None and vy is not None and fmt_scaled(vx, dx) == sx and fmt_scaled(vy, dy) == sy:
                # Store deltas in precision-6 units only if dx==dy==6? Even cleaner: store exact dx,dy in tag or group by precision!
                if dx == 6 and dy == 6:
                    # Wait: check sign/leading zero already verified via fmt_scaled==sx.
                    ddx = vx - prev_x
                    ddy = vy - prev_y
                    prev_x, prev_y = vx, vy
                    deltas.extend(struct.pack("<ii", ddx, ddy))
                    out.extend(data[pos : m.start()])
                    out.extend(b"\x01")
                    mask.append(1)
                    encoded += 1
                    pos = m.end()
                    continue
        # Non-6-decimal pair: leave verbatim!
        out.extend(data[pos : m.end()])
        pos = m.end()
    if encoded < 64:
        return b"\x00" + data
    out.extend(data[pos:])
    # Escape any literal 0x01 in out? Avoid sentinel clash cleanly by checking 0x01 absence.
    if b"\x01" in out and out.count(b"\x01") != encoded:
        return b"\x00" + data
    del raw_escapes, mask
    # Transpose 8-byte (ddx, ddy) LE structs into byte lanes for maximum entropy compression!
    lanes = bytearray()
    for l in range(8):
        lanes.extend(deltas[l::8])
    return b"\x01" + struct.pack("<II", encoded, len(out)) + bytes(out) + bytes(lanes)


def _geojson_coord_delta_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    encoded, skel_len = struct.unpack_from("<II", buf, 1)
    skel = buf[9 : 9 + skel_len]
    lanes = buf[9 + skel_len :]
    out = bytearray()
    px = py = idx = 0
    for b in skel:
        if b != 1:
            out.append(b)
            continue
        raw8 = bytes(lanes[l * encoded + idx] for l in range(8))
        ddx, ddy = struct.unpack("<ii", raw8)
        px += ddx
        py += ddy
        def fmt6(v: int) -> bytes:
            neg = v < 0
            av = -v if neg else v
            return (b"-" if neg else b"") + f"{av // 1_000_000}.{av % 1_000_000:06d}".encode()
        out.extend(b"[" + fmt6(px) + b"," + fmt6(py) + b"]")
        idx += 1
    return bytes(out)


@dataclasses.dataclass(frozen=True)
class Transform:
    name: str
    forward: Callable[[bytes], bytes]
    inverse: Callable[[bytes], bytes]


TRANSFORMS: list[Transform] = [
    Transform("identity", lambda b: b, lambda b: b),
    Transform("phrase_dict_64", lambda b: _esc_dict_fwd(b, PHRASE_RE, 64), _esc_dict_inv),
    Transform("phrase_dict_128", lambda b: _esc_dict_fwd(b, PHRASE_RE, 128), _esc_dict_inv),
    Transform("json_key_hoist", lambda b: _esc_dict_fwd(b, JSON_KEY_RE, 128, 0xFE), _esc_dict_inv),
    Transform("css_tok_128", lambda b: _esc_dict_fwd(b, CSS_TOK_RE, 128, 0xFC), _esc_dict_inv),
    Transform("geojson_coord_delta", _geojson_coord_delta_fwd, _geojson_coord_delta_inv),
    Transform("sqlite_page_group", _sqlite_page_group_fwd, _sqlite_page_group_inv),
    Transform("npy_row_delta_2d", _npy_row_delta_2d_fwd, _npy_row_delta_2d_inv),
    Transform("tar_group_by_ext", _tar_group_by_ext_fwd, _tar_group_by_ext_inv),
]


def load_h3_gaps() -> dict[str, dict[str, dict[str, int]]]:
    gaps: dict[str, dict[str, dict[str, int]]] = collections.defaultdict(dict)
    for fn in ("fast_holdout_v3.csv", "ultra_holdout_v3.csv"):
        p = H3_EVID / fn
        assert_not_holdout_v4(p)
        with p.open() as f:
            for r in csv.DictReader(f):
                gaps[r["file"]][r["codec"]] = {
                    "out": int(r["out_bytes"]),
                    "raw": int(r["raw_bytes"]),
                }
    return gaps


def load_items() -> list[dict[str, object]]:
    manifest = REPO_ROOT / "lab" / "realworld" / "holdout-v3" / "manifest.tsv"
    assert_not_holdout_v4(manifest)
    rows = list(csv.DictReader(manifest.open(), delimiter="\t"))
    by_cat: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        if r["category"] in TARGET_CATS:
            by_cat[r["category"]].append(r)

    items: list[dict[str, object]] = []
    for cat in TARGET_CATS:
        # Sort by size, pick representative up to 6 per category (incl. worst regressions!).
        cand = sorted(by_cat[cat], key=lambda x: int(x["bytes"]))
        if cat == "source_code":
            cand = [c for c in cand if int(c["bytes"]) <= 100_000][:6]
        elif cat == "archives_tar":
            cand = [c for c in cand if c["file"].endswith(".tar")]
        elif cat == "geojson_gis":
            # Include ne_10m_time_zones.geojson explicitly!
            picked = [c for c in cand if "time_zones" in c["file"] or int(c["bytes"]) <= 6_000_000][:6]
            cand = picked
        elif cat == "web_css_js_min":
            picked = [c for c in cand if "tailwind" in c["file"] or int(c["bytes"]) <= 300_000][:6]
            cand = picked
        elif cat == "numeric_arrays":
            cand = cand[:4]
        elif cat == "databases":
            cand = [c for c in cand if int(c["bytes"]) <= 15_000_000][:4]
        elif cat == "bin_wasm":
            cand = [c for c in cand if int(c["bytes"]) <= 6_000_000][:5]

        for idx, r in enumerate(cand):
            fp = H3_DATA / r["file"]
            assert_not_holdout_v4(fp)
            if not fp.exists():
                continue
            split = "dev" if idx % 2 == 0 else "val"
            sz = fp.stat().st_size
            if cat == "archives_tar" and sz <= MAX_TAR_BYTES:
                data = fp.read_bytes()
            elif cat == "archives_tar":
                # Keep full fastapi_src.tar up to 40 MB for real tar grouping test!
                data = fp.read_bytes() if sz <= 40 * 1024 * 1024 else fp.read_bytes()[:MAX_TAR_BYTES]
            elif cat == "databases" and sz <= 15_000_000:
                data = fp.read_bytes()
            elif cat == "numeric_arrays":
                # Read whole first 200 images (156,800 B + header) preserving valid .npy shape!
                raw = fp.read_bytes()
                hlen = struct.unpack_from("<H", raw, 8)[0]
                hdr = raw[: 10 + hlen].decode("latin1")
                new_hdr = re.sub(r"\(\d+,\s*784\)", "(400, 784)", hdr)
                pad = (64 - ((10 + len(new_hdr)) % 64)) % 64
                if pad:
                    new_hdr = new_hdr.rstrip("\n") + (" " * pad) + "\n"
                hb = new_hdr.encode("latin1")
                data = raw[:8] + struct.pack("<H", len(hb)) + hb + raw[10 + hlen : 10 + hlen + 400 * 784]
            elif sz <= MAX_SLICE_BYTES:
                data = fp.read_bytes()
            else:
                data = fp.read_bytes()[:MAX_SLICE_BYTES]
            items.append({
                "file": r["file"],
                "category": cat,
                "split": split,
                "full_bytes": sz,
                "data": data,
            })
    return items


def main() -> int:
    t0 = time.perf_counter()
    lib_path = REPO_ROOT / "target/w-research/release/libprism_ffi.dylib"
    prism = PrismV7(lib_path)
    h3_gaps = load_h3_gaps()
    items = load_items()
    print(f"Loaded {len(items)} reclassified holdout-v3 items across {len(TARGET_CATS)} categories (zero holdout-v4).")

    # 1. Exact MDL summary per category.
    mdl_summary: dict[str, dict[str, object]] = {}
    for cat in TARGET_CATS:
        cat_items = [it for it in items if it["category"] == cat]
        if not cat_items:
            continue
        sample = cat_items[0]["data"][:65536]
        h0 = shannon_bpb(collections.Counter(sample), len(sample))
        h1_pair = collections.Counter(zip(sample, sample[1:]))
        ctx = collections.Counter()
        for (a, _), c in h1_pair.items():
            ctx[a] += c
        h1 = max(0.0, shannon_bpb(h1_pair, max(1, len(sample) - 1)) - shannon_bpb(ctx, max(1, len(sample) - 1)))
        strides = (2, 4, 8, 28, 784, 4096) if cat in ("numeric_arrays", "databases") else (2, 4, 8, 16)
        st = stride_o0_and_delta(sample, strides)
        mdl_summary[cat] = {
            "n_items": len(cat_items),
            "sample_file": cat_items[0]["file"],
            "h0_bpb": round(h0, 4),
            "h1_bpb": round(h1, 4),
            "strides": st,
        }

    # 2. Evaluate real b1837e7 PrismV7 (L3, L9, L10) on every domain transform.
    #    Only run transforms matching their domain (plus universal ones) so results stay sharp & fast!
    domain_map = {
        "geojson_gis": ["identity", "json_key_hoist", "phrase_dict_64", "geojson_coord_delta"],
        "source_code": ["identity", "phrase_dict_64", "phrase_dict_128"],
        "web_css_js_min": ["identity", "css_tok_128", "phrase_dict_64", "phrase_dict_128"],
        "databases": ["identity", "sqlite_page_group"],
        "archives_tar": ["identity", "tar_group_by_ext"],
        "numeric_arrays": ["identity", "npy_row_delta_2d"],
        "bin_wasm": ["identity", "phrase_dict_64"],
    }
    xf_by_name = {x.name: x for x in TRANSFORMS}

    # Pre-check CLI note on fastapi_src.tar (real L3 + tar_group_by_ext on full 38.7 MB tar!).
    experiments: list[dict[str, object]] = []
    for cat in TARGET_CATS:
        cat_items = [it for it in items if it["category"] == cat]
        if not cat_items:
            continue
        levels = (3,) if cat in ("archives_tar", "numeric_arrays") else (3, 9, 10)
        for lvl in levels:
            base_dev = base_val = None
            for tname in domain_map[cat]:
                xf = xf_by_name[tname]
                d_raw = d_out = v_raw = v_out = 0
                ok_all = True
                enc_s = dec_s = 0.0
                for it in cat_items:
                    raw: bytes = it["data"]  # type: ignore[assignment]
                    sha = hashlib.sha256(raw).digest()
                    ts = time.perf_counter()
                    tr = xf.forward(raw)
                    pk = prism.compress(tr, level=lvl)
                    enc_s += time.perf_counter() - ts
                    td = time.perf_counter()
                    unp = prism.decompress(pk)
                    res = xf.inverse(unp)
                    dec_s += time.perf_counter() - td
                    if hashlib.sha256(res).digest() != sha:
                        ok_all = False
                    if it["split"] == "dev":
                        d_raw += len(raw); d_out += len(pk)
                    else:
                        v_raw += len(raw); v_out += len(pk)
                if tname == "identity":
                    base_dev, base_val = d_out, v_out
                assert base_dev is not None and base_val is not None
                dd = 100.0 * (d_out - base_dev) / max(1, base_dev)
                vd = 100.0 * (v_out - base_val) / max(1, base_val)
                if not ok_all:
                    status = "rejected_corrupt"
                elif tname == "identity":
                    status = "kept"
                elif v_raw > 0 and dd < -0.5 and vd > 0.2:
                    status = "rejected_overfit"
                elif dd < -0.5 and (v_raw == 0 or vd <= 0.0):
                    status = "kept"
                else:
                    status = "rejected_dominated"
                rec = {
                    "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "campaign": "phase9_targeted_b1837e7",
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
                    "enc_mbs": round(((d_raw + v_raw) / 1e6) / max(1e-9, enc_s), 2),
                    "dec_mbs": round(((d_raw + v_raw) / 1e6) / max(1e-9, dec_s), 2),
                }
                experiments.append(rec)
                print(
                    f"  [{cat:14s} L{lvl:2d}] {tname:22s} {status:18s} "
                    f"dev={d_out:,} ({dd:+.2f}%) val={v_out:,} ({vd:+.2f}%) "
                    f"enc={rec['enc_mbs']:.1f} dec={rec['dec_mbs']:.1f}"
                )

    # Also log exact L9-vs-L10 cliff files from committed holdout_v3 CSVs.
    cliff_files = []
    for fn, g in h3_gaps.items():
        if "v7:ultra" in g and "v7:l10" in g and "br:11" in g:
            l9, l10, br = g["v7:ultra"]["out"], g["v7:l10"]["out"], g["br:11"]["out"]
            if l9 > l10 * 1.05:
                cliff_files.append({
                    "file": fn,
                    "raw": g["v7:ultra"]["raw"],
                    "l9": l9,
                    "l10": l10,
                    "br11": br,
                    "l9_vs_l10_pct": round(100.0 * (l9 - l10) / max(1, l10), 2),
                    "l9_vs_br11_pct": round(100.0 * (l9 - br) / max(1, br), 2),
                    "l10_vs_br11_pct": round(100.0 * (l10 - br) / max(1, br), 2),
                })
    cliff_files.sort(key=lambda x: x["l9"] - x["l10"], reverse=True)

    with REGISTRY_PATH.open("a") as f:
        for rec in experiments:
            f.write(json.dumps(rec) + "\n")

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "frozen_codec": "b1837e7 (phase8-checkpoint)",
        "mdl_summary": mdl_summary,
        "l9_vs_l10_cliffs": cliff_files[:15],
        "experiments": experiments,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Phase 9 Targeted MDL & Real-`b1837e7` Discovery Report",
        "",
        f"- Generated: `{report['generated_utc']}` (`{report['elapsed_s']:.1f}s`)",
        "- Codec: `b1837e7` (`phase8-checkpoint`) via `libprism_ffi.dylib`; reclassified `holdout-v3` **dev/val split** (**zero `holdout-v4` access**)",
        "",
        "## L9 (`v7:ultra`) vs L10 (`v7:l10`) Cliff Files (from `evidence/phase8/holdout_v3/`)",
        "",
        "| File | Raw B | `L9` B (`vs br:11`) | `L10` B (`vs br:11`) | `L9` - `L10` |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in cliff_files[:12]:
        lines.append(
            f"| `{c['file']}` | {c['raw']:,} | {c['l9']:,} ({c['l9_vs_br11_pct']:+.1f}%) | "
            f"{c['l10']:,} ({c['l10_vs_br11_pct']:+.1f}%) | **+{c['l9'] - c['l10']:,} B ({c['l9_vs_l10_pct']:+.1f}%)** |"
        )
    lines.extend([
        "",
        "## Real-`b1837e7` Transform Experiments (All Headers/Tables Charged, SHA-256 Exact)",
        "",
        "| Category | Level | Transform | Status | Dev B (Δ) | Val B (Δ) | Enc/Dec MB/s |",
        "|---|---:|---|---|---:|---:|---:|",
    ])
    for r in experiments:
        lines.append(
            f"| `{r['category']}` | `{r['backend']}` | `{r['name'].split(':',1)[1]}` | `{r['status']}` | "
            f"{r['dev_out']:,} ({r['dev_delta_pct']:+.2f}%) | {r['val_out']:,} ({r['val_delta_pct']:+.2f}%) | "
            f"{r['enc_mbs']:.1f}/{r['dec_mbs']:.1f} |"
        )
    lines.extend(["", "## Stride & Entropy Signals", ""])
    for cat, m in mdl_summary.items():
        lines.append(f"- **`{cat}`** (`{m['sample_file']}`): `H0={m['h0_bpb']}`, `H1={m['h1_bpb']}`, strides=`{m['strides']}`")
    lines.append("")
    OUT_MD.write_text("\n".join(lines))
    print(f"Done in {report['elapsed_s']:.1f}s -> {OUT_JSON}, {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
