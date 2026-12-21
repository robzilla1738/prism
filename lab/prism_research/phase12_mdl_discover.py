#!/usr/bin/env python3
"""Phase 12A targeted MDL & real-ede8292 discovery on reclassified holdout-v6 gaps.

Reuses ONLY formally reclassified holdout-v6 files (phase11-checkpoint ede8292)
and strictly refuses any holdout-v7 access. Charges 100% of headers/tables/tags,
verifies SHA-256 byte-exact roundtrip, tests against real ede8292 PrismV7
(L3/L9 via libprism_ffi.dylib), appends runs to registry.jsonl, and writes
phase12_report.{json,md}. Skips L9 on pdfjs_issue19517.pdf (known 153s BUG-008).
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
H6_DATA = REPO_ROOT / "target" / "holdout-v6-data"
H6_EVID = REPO_ROOT / "lab" / "realworld" / "v7_bench" / "evidence" / "phase11" / "holdout_v6"
REGISTRY_PATH = RESEARCH_DIR / "registry.jsonl"
OUT_JSON = RESEARCH_DIR / "phase12_report.json"
OUT_MD = RESEARCH_DIR / "phase12_report.md"

sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))
from prism_py import PrismV7  # noqa: E402

SEALED_RE = re.compile(r"holdout[-_]v7", re.IGNORECASE)


def assert_not_holdout_v7(path: pathlib.Path) -> None:
    if SEALED_RE.search(str(path)):
        raise ValueError(f"Refusing to access sealed holdout-v7 path: {path}")


def shannon_bpb(counts: collections.Counter[int] | list[int], total: int) -> float:
    if total <= 0:
        return 0.0
    lt = math.log2(total)
    vals = counts.values() if isinstance(counts, dict) else counts
    return sum(c * (lt - math.log2(c)) for c in vals if c) / total


def load_h6_baselines() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for fn in ("fast_holdout_v6.csv", "ultra_holdout_v6.csv"):
        p = H6_EVID / fn
        assert_not_holdout_v7(p)
        with p.open() as f:
            for r in csv.DictReader(f):
                out[r["file"]][r["codec"]] = int(r["out_bytes"])
    return out


# ---------------------------------------------------------------------------
# Reversible Domain Transforms & Diagnostic Probes (100% header/table charged)
# ---------------------------------------------------------------------------

def _bypass_hdr_fwd(data: bytes) -> bytes:
    """Lossless 64-byte non-magic prefix probe to expose fallback LZ/BWT size."""
    return b"PRISM_DIAG_BYPASS_V1" + b"\x1f\x8e\x9d\xac" * 11 + data


def _bypass_hdr_inv(buf: bytes) -> bytes:
    return buf[64:]


def _stride_plane_delta_fwd(data: bytes, stride: int, use_delta: bool, hdr_off: int = 0) -> bytes:
    """Lossless byte-plane transpose (optionally integer-lane delta) on fixed stride."""
    body_len = len(data) - hdr_off
    n = body_len // stride
    rem = body_len % stride
    if n < 64:
        return b"\x00" + data
    planes = [bytearray(n) for _ in range(stride)]
    if use_delta and stride in (4, 8):
        fmt = "<I" if stride == 4 else "<Q"
        mask = (1 << (stride * 8)) - 1
        vals = struct.unpack_from(f"<{n}{fmt[1]}", data, hdr_off)
        prev = 0
        for i, v in enumerate(vals):
            d = (v - prev) & mask
            prev = v
            for l in range(stride):
                planes[l][i] = (d >> (8 * l)) & 0xFF
    else:
        for l in range(stride):
            planes[l][:] = data[hdr_off + l : hdr_off + n * stride : stride]
    out = bytearray([1, stride, 1 if use_delta else 0])
    out.extend(struct.pack("<III", hdr_off, n, rem))
    out.extend(data[:hdr_off])
    for pl in planes:
        out.extend(pl)
    if rem:
        out.extend(data[hdr_off + n * stride :])
    return bytes(out)


def _stride_plane_delta_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    stride, use_delta = buf[1], buf[2]
    hdr_off, n, rem = struct.unpack_from("<III", buf, 3)
    pos = 15
    hdr = buf[pos : pos + hdr_off]
    pos += hdr_off
    planes = [buf[pos + l * n : pos + (l + 1) * n] for l in range(stride)]
    pos += stride * n
    tail = buf[pos : pos + rem]
    out = bytearray(hdr_off + n * stride + rem)
    out[:hdr_off] = hdr
    if use_delta and stride in (4, 8):
        fmt = "<I" if stride == 4 else "<Q"
        mask = (1 << (stride * 8)) - 1
        prev = 0
        for i in range(n):
            d = 0
            for l in range(stride):
                d |= planes[l][i] << (8 * l)
            prev = (prev + d) & mask
            struct.pack_into(fmt, out, hdr_off + i * stride, prev)
    else:
        for l in range(stride):
            out[hdr_off + l : hdr_off + n * stride : stride] = planes[l]
    if rem:
        out[hdr_off + n * stride :] = tail
    return bytes(out)


def _fits_be_plane_fwd(data: bytes, use_delta: bool) -> bytes:
    """Lossless FITS payload byte-plane (and optional BE delta) skipping 2880B ASCII headers."""
    if len(data) < 5760 or not data.startswith(b"SIMPLE  ="):
        return b"\x00" + data
    # Walk 2880B HDU headers to find contiguous binary/image data spans.
    # For minimal prototype, find first END card of each HDU header and parse BITPIX/NAXIS/TFORM.
    spans: list[tuple[int, int, int]] = []  # (start, end, word_bytes)
    pos = 0
    n = len(data)
    while pos + 2880 <= n:
        blk = data[pos : pos + 2880]
        if not (blk.startswith(b"SIMPLE  =") or blk.startswith(b"XTENSION=")):
            break
        # Read header blocks until END card.
        hdr_cards: list[str] = []
        hstart = pos
        found_end = False
        while pos + 2880 <= n:
            hb = data[pos : pos + 2880]
            pos += 2880
            for j in range(0, 2880, 80):
                card = hb[j : j + 80].decode("latin1")
                hdr_cards.append(card)
                if card.startswith("END ") or card == "END" + " " * 77:
                    found_end = True
                    break
            if found_end:
                break
        if not found_end:
            return b"\x00" + data
        kv: dict[str, str] = {}
        for c in hdr_cards:
            if len(c) >= 10 and c[8] == "=":
                kv[c[:8].strip()] = c[10:].split("/", 1)[0].strip().strip("'")
        try:
            bitpix = int(kv.get("BITPIX", "0"))
            naxis = int(kv.get("NAXIS", "0"))
            dims = [int(kv.get(f"NAXIS{k}", "0")) for k in range(1, naxis + 1)]
        except ValueError:
            return b"\x00" + data
        if naxis == 0 or not dims or any(d <= 0 for d in dims):
            continue
        pcount = int(kv.get("PCOUNT", "0"))
        gcount = int(kv.get("GCOUNT", "1"))
        raw_sz = gcount * (pcount + math.prod(dims)) * abs(bitpix) // 8
        padded = ((raw_sz + 2879) // 2880) * 2880
        dstart = pos
        dend = min(n, dstart + padded)
        is_bintable = kv.get("XTENSION", "").strip() == "BINTABLE"
        if is_bintable and raw_sz >= 512:
            # Check TFORMs: split each exact repeat*size field verbatim!
            tfields = int(kv.get("TFIELDS", "0"))
            fpos = dstart
            for fi in range(1, tfields + 1):
                tf = kv.get(f"TFORM{fi}", "").strip()
                m = re.match(r"^(\d*)([A-Z])$", tf)
                if not m or dims[1] != 1:
                    fpos = dstart
                    break
                rep = int(m.group(1) or "1")
                code = m.group(2)
                w = {"E": 4, "J": 4, "D": 8, "K": 8, "I": 2}.get(code, 0)
                if w == 0:
                    fpos = dstart
                    break
                flen = rep * w
                if flen >= 256 and fpos + flen <= dstart + raw_sz:
                    spans.append((fpos, fpos + flen, w))
                fpos += flen
        elif not is_bintable and abs(bitpix) in (16, 32, 64) and raw_sz >= 512:
            spans.append((dstart, dstart + raw_sz, abs(bitpix) // 8))
        pos = dend
        del hstart
    if not spans:
        return b"\x00" + data
    # Apply lossless BE byte-plane (and optional BE integer delta) on each span in place.
    out = bytearray([1, 1 if use_delta else 0])
    out.extend(struct.pack("<I", len(spans)))
    for s, e, w in spans:
        out.extend(struct.pack("<IIB", s, e, w))
    buf = bytearray(data)
    for s, e, w in spans:
        seg = data[s:e]
        cnt = len(seg) // w
        if use_delta and w in (4, 8):
            fmt = ">I" if w == 4 else ">Q"
            mask = (1 << (w * 8)) - 1
            vals = struct.unpack_from(f">{cnt}{fmt[1]}", seg)
            prev = 0
            planes = [bytearray(cnt) for _ in range(w)]
            for i, v in enumerate(vals):
                d = (v - prev) & mask
                prev = v
                for l in range(w):
                    planes[l][i] = (d >> (8 * (w - 1 - l))) & 0xFF
            for l in range(w):
                buf[s + l * cnt : s + (l + 1) * cnt] = planes[l]
        else:
            for l in range(w):
                buf[s + l * cnt : s + (l + 1) * cnt] = seg[l : cnt * w : w]
    out.extend(buf)
    return bytes(out)


def _fits_be_plane_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    use_delta = buf[1]
    n_sp = struct.unpack_from("<I", buf, 2)[0]
    pos = 6
    spans = []
    for _ in range(n_sp):
        spans.append(struct.unpack_from("<IIB", buf, pos))
        pos += 9
    data = bytearray(buf[pos:])
    for s, e, w in spans:
        seg = bytes(data[s:e])
        cnt = len(seg) // w
        planes = [seg[l * cnt : (l + 1) * cnt] for l in range(w)]
        if use_delta and w in (4, 8):
            fmt = ">I" if w == 4 else ">Q"
            mask = (1 << (w * 8)) - 1
            prev = 0
            for i in range(cnt):
                d = 0
                for l in range(w):
                    d = (d << 8) | planes[l][i]
                prev = (prev + d) & mask
                struct.pack_into(fmt, data, s + i * w, prev)
        else:
            for l in range(w):
                data[s + l : s + cnt * w : w] = planes[l]
    return bytes(data)


def _wasm_section_split_fwd(data: bytes) -> bytes:
    """Split WASM code section (id=10) from data/other sections verbatim."""
    if len(data) < 16 or data[:8] != b"\x00asm\x01\x00\x00\x00":
        return b"\x00" + data
    pos = 8
    n = len(data)
    parts: list[tuple[int, int, int]] = []  # (sid, off, end)
    while pos < n:
        so = pos
        sid = data[pos]
        pos += 1
        sz = shift = 0
        while pos < n:
            b = data[pos]
            pos += 1
            sz |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        end = pos + sz
        if end > n:
            return b"\x00" + data
        parts.append((sid, so, end))
        pos = end
    if len(parts) < 2:
        return b"\x00" + data
    # Group code section bodies separately from data/type/import sections; keep order tag.
    code = bytearray()
    other = bytearray()
    order = bytearray()
    order.extend(struct.pack("<I", len(parts)))
    for sid, so, end in parts:
        ln = end - so
        order.extend(struct.pack("<BI", 1 if sid == 10 else 0, ln))
        if sid == 10:
            code.extend(data[so:end])
        else:
            other.extend(data[so:end])
    return b"\x01" + struct.pack("<II", len(order), len(code)) + bytes(order) + bytes(code) + bytes(other)


def _wasm_section_split_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    ord_len, code_len = struct.unpack_from("<II", buf, 1)
    order = buf[9 : 9 + ord_len]
    code = buf[9 + ord_len : 9 + ord_len + code_len]
    other = buf[9 + ord_len + code_len :]
    n_p = struct.unpack_from("<I", order, 0)[0]
    out = bytearray(b"\x00asm\x01\x00\x00\x00")
    op = 4
    cp = tp = 0
    for _ in range(n_p):
        is_code, ln = struct.unpack_from("<BI", order, op)
        op += 5
        if is_code:
            out.extend(code[cp : cp + ln])
            cp += ln
        else:
            out.extend(other[tp : tp + ln])
            tp += ln
    return bytes(out)


def _csv_col_transpose_fwd(data: bytes) -> bytes:
    """Lossless byte-exact CSV row-to-column transpose (RFC-4180 quote aware)."""
    if b"\x00" in data:
        return b"\x00" + data
    lines = data.splitlines(keepends=True)
    if len(lines) < 32:
        return b"\x00" + data

    def split_raw(row: bytes) -> list[bytes] | None:
        fields: list[bytes] = []
        in_q = False
        start = 0
        i = 0
        nr = len(row)
        while i < nr:
            ch = row[i]
            if ch == 34:
                in_q = not in_q
            elif ch == 44 and not in_q:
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
    uniform = 1 if len(set(eols)) == 1 else 0
    hdr = bytearray([1, n_cols, uniform])
    hdr.extend(struct.pack("<I", len(rows_fields)))
    hdr.extend(bytes([eols[0]]) if uniform else eols)
    body_out = bytearray()
    for ci in range(n_cols):
        joined = b"\x00".join(rf[ci] for rf in rows_fields)
        body_out.extend(struct.pack("<I", len(joined)))
        body_out.extend(joined)
    return bytes(hdr) + bytes(body_out)


def _csv_col_transpose_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    n_cols, uniform = buf[1], buf[2]
    n_rows = struct.unpack_from("<I", buf, 3)[0]
    pos = 7
    eols = bytes([buf[pos]]) * n_rows if uniform else buf[pos : pos + n_rows]
    pos += 1 if uniform else n_rows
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
        Transform("stride8_plane", lambda b: _stride_plane_delta_fwd(b, 8, False, 0), _stride_plane_delta_inv),
        Transform("stride8_delta_plane", lambda b: _stride_plane_delta_fwd(b, 8, True, 0), _stride_plane_delta_inv),
        Transform("fits_be_plane", lambda b: _fits_be_plane_fwd(b, False), _fits_be_plane_inv),
        Transform("fits_be_delta_plane", lambda b: _fits_be_plane_fwd(b, True), _fits_be_plane_inv),
        Transform("wasm_section_split", _wasm_section_split_fwd, _wasm_section_split_inv),
        Transform("csv_col_transpose", _csv_col_transpose_fwd, _csv_col_transpose_inv),
    )
}


def analyze_tiff_regions(path: pathlib.Path) -> dict[str, object]:
    assert_not_holdout_v7(path)
    raw = path.read_bytes()
    n = len(raw)
    chunks = []
    for off in range(0, n, 131_072):
        ck = raw[off : off + 131_072]
        zb = len(zlib.compress(ck, 3))
        chunks.append({
            "off_kb": off // 1024,
            "h0": round(shannon_bpb(collections.Counter(ck), len(ck)), 3),
            "zlib3_ratio": round(zb / max(1, len(ck)), 4),
            "zero_pct": round(100.0 * ck.count(0) / max(1, len(ck)), 1),
        })
    return {"file": path.name, "bytes": n, "chunks": chunks}


def analyze_periodic_pathology(path: pathlib.Path) -> dict[str, object]:
    assert_not_holdout_v7(path)
    raw = path.read_bytes()
    p1 = sum(1 for a, b in zip(raw, raw[1:]) if a == b)
    p2 = sum(1 for a, b in zip(raw, raw[2:]) if a == b)
    p4 = sum(1 for a, b in zip(raw, raw[4:]) if a == b)
    # Longest period-2 run scan.
    best_p2 = cur = 0
    best_off = cur_off = 0
    for i in range(2, len(raw)):
        if raw[i] == raw[i - 2]:
            if cur == 0:
                cur_off = i - 2
            cur += 1
            if cur > best_p2:
                best_p2 = cur
                best_off = cur_off
        else:
            cur = 0
    return {
        "file": path.name,
        "bytes": len(raw),
        "match_p1_pct": round(100.0 * p1 / max(1, len(raw) - 1), 2),
        "match_p2_pct": round(100.0 * p2 / max(1, len(raw) - 2), 2),
        "match_p4_pct": round(100.0 * p4 / max(1, len(raw) - 4), 2),
        "longest_p2_run_bytes": best_p2 + 2 if best_p2 else 0,
        "longest_p2_run_off": best_off,
        "sample_pair": raw[best_off : best_off + 6].hex() if best_p2 else "",
    }


def run_suite(prism: PrismV7, baselines: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    groups: list[tuple[str, list[tuple[str, str]], tuple[int, ...], list[str]]] = [
        (
            "parquet_uncomp",
            [("pqjava_nocolidx.parquet", "dev"), ("df_timestamp_tz.parquet", "val"), ("df_single_file_gz.parquet", "val")],
            (3, 9),
            ["identity", "diag_bypass_router", "stride8_plane", "stride8_delta_plane"],
        ),
        (
            "fits_scientific",
            [
                ("sunpy_go15.fits", "dev"),
                ("sunpy_aia171.fits", "val"),
                ("sunpy_efz1.fits", "val"),
                ("sunpy_hsi.fits", "val"),
                ("astropy_m13.fits", "dev"),
                ("astropy_1904_azp.fits", "val"),
            ],
            (3, 9),
            ["identity", "diag_bypass_router", "fits_be_plane", "fits_be_delta_plane"],
        ),
        (
            "tiff_cog_jpeg",
            [("ol_ch_bw.tif", "dev"), ("ol_de_bw.tif", "val"), ("ol_elevation_f32.tif", "val"), ("ol_elevation_i16.tif", "val")],
            (3, 9),
            ["identity", "diag_bypass_router"],
        ),
        (
            "bin_wasm",
            [("argon2.wasm", "dev"), ("quickjs_ng.wasm", "dev"), ("shiki_onig.wasm", "val"), ("ruff_web.wasm", "val")],
            (3,),
            ["identity", "diag_bypass_router", "wasm_section_split"],
        ),
        (
            "databases_sqlite",
            [("libsql_fuzzdata5.db", "dev"), ("libsql_fuzzdata1.db", "val"), ("libsql_fuzzdata8.db", "val")],
            (3, 9),
            ["identity", "diag_bypass_router"],
        ),
        (
            "tables_csv_tsv",
            [("ol_ufo_sighting.csv", "dev"), ("ol_meteorite_landings.csv", "val")],
            (3, 9),
            ["identity", "csv_col_transpose"],
        ),
    ]

    results: list[dict[str, object]] = []
    for cat, files, levels, tnames in groups:
        loaded: list[tuple[str, str, bytes]] = []
        for fn, sp in files:
            p = H6_DATA / fn
            assert_not_holdout_v7(p)
            loaded.append((fn, sp, p.read_bytes()))
        ref_map = {3: "zstd:3", 9: "br:11"}
        for lvl in levels:
            ref_c = ref_map[lvl]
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
                    "campaign": "phase12_targeted_ede8292",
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
                    f"  [{cat:16s} L{lvl}] {tname:22s} {status:18s} "
                    f"dev={d_out:,} ({dd:+.2f}%) val={v_out:,} ({vd:+.2f}%) "
                    f"[{ref_c}: {ref_dev:,}/{ref_val:,}]"
                )
    return results


def main() -> int:
    t0 = time.perf_counter()
    prism = PrismV7(REPO_ROOT / "target/w-research/release/libprism_ffi.dylib")
    baselines = load_h6_baselines()

    print("1. First-principles pathology & container diagnostics (reclassified holdout-v6, zero holdout-v7)...")
    diagnostics = {
        "periodic_pathology": [
            analyze_periodic_pathology(H6_DATA / "pdfjs_issue19517.pdf"),
            analyze_periodic_pathology(H6_DATA / "libsql_fuzzdata5.db"),
        ],
        "tiff_regions": [
            analyze_tiff_regions(H6_DATA / "ol_ch_bw.tif"),
            analyze_tiff_regions(H6_DATA / "ol_de_bw.tif"),
        ],
    }
    print("  BUG-008:", diagnostics["periodic_pathology"])

    print("2. Real-ede8292 PrismV7 discovery suite (skipping L9 on pdfjs_issue19517.pdf)...")
    experiments = run_suite(prism, baselines)

    with REGISTRY_PATH.open("a") as f:
        for rec in experiments:
            if rec["status"] != "diagnostic_probe":
                row = {k: v for k, v in rec.items() if k != "per_file"}
                f.write(json.dumps(row) + "\n")

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "frozen_codec": "ede8292 (phase11-checkpoint)",
        "corpus": "reclassified holdout-v6 dev/val (zero holdout-v7 access)",
        "diagnostics": diagnostics,
        "experiments": experiments,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Phase 12A Targeted MDL & Real-`ede8292` Discovery Report",
        "",
        f"- Generated: `{report['generated_utc']}` (`{report['elapsed_s']:.1f}s`)",
        "- Codec: `ede8292` (`phase11-checkpoint`) via `target/w-research/release/libprism_ffi.dylib`",
        "- Corpus: formally reclassified `holdout-v6` dev/val split (**zero `holdout-v7` access**)",
        "",
        "## 1. Periodic Match-Chain Pathology (`BUG-008`)",
        "",
    ]
    for p in diagnostics["periodic_pathology"]:
        lines.append(
            f"- **`{p['file']}`** ({p['bytes']:,} B): `p1={p['match_p1_pct']}%`, **`p2={p['match_p2_pct']}%`**, "
            f"`p4={p['match_p4_pct']}%`, longest period-2 run = **`{p['longest_p2_run_bytes']:,} B`** "
            f"@ offset `{p['longest_p2_run_off']:,}` (`{p['sample_pair']}`)"
        )
    lines.extend(["", "## 2. Real-`ede8292` Transform Experiments (100% Headers Charged, SHA-256 Exact)", "",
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
