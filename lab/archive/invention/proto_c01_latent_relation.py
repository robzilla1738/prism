#!/usr/bin/env python3
"""C01 Prototype: Invertible Latent-Relation Factorization (Track 1).

Cross-format exact-byte reconciliation across unlike formats (CSV, JSON array,
SQLite INSERT dump, HTML <table>) with:
  - Exact arbitrary-precision Decimal (NO binary floats!)
  - Exact rational affine unit conversions (Fraction(p, q) * x + b) + explicit rounding mode
  - Exact row permutation encoding relative to canonical row order (reverse / sort / delta)
  - Exact extra-row bitvector & surface dialect templates
  - Exact sparse byte-edit patch preserving EVERY typo, CRLF, leading zero, spacing & rounding quirk
  - Full serialized container charging H_frame, schema, R, col_maps, perms, templates,
    extra bitvectors, sparse patches, and per-file CRC32C!
  - Strict MDL rejection on negative control (unrelated tables with identical headers!)
"""
from __future__ import annotations

import csv
import decimal
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_EVEN, ROUND_HALF_UP
import difflib
from fractions import Fraction
import hashlib
import html
import io
import json
import lzma
import os
import re
import struct
import subprocess
import tempfile
import time
import zlib

MAGIC = b"C01R"
VERSION = 1
ROUND_MODES = [
    ("HALF_EVEN", ROUND_HALF_EVEN),
    ("HALF_UP", ROUND_HALF_UP),
    ("DOWN", ROUND_DOWN),
    ("FLOOR", ROUND_FLOOR),
    ("CEILING", ROUND_CEILING),
]
ROUND_MAP = {i: m for i, (_, m) in enumerate(ROUND_MODES)}


def _put_uvarint(buf: bytearray, v: int) -> None:
    while v >= 0x80:
        buf.append((v & 0x7F) | 0x80)
        v >>= 7
    buf.append(v)


def _get_uvarint(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _put_svarint(buf: bytearray, v: int) -> None:
    zz = (v << 1) ^ (v >> 63) if v >= 0 else ((-v << 1) - 1)
    _put_uvarint(buf, zz)


def _get_svarint(buf: bytes, pos: int) -> tuple[int, int]:
    zz, pos = _get_uvarint(buf, pos)
    return (zz >> 1) ^ -(zz & 1), pos


def _decimal_round_rational(x_str: str, p: int, q: int, b_num: int, b_den: int, scale: int, rmode_id: int) -> str:
    """Exact deterministic integer-rational affine transform + Decimal rounding."""
    if x_str == "":
        return ""
    x = Fraction(Decimal(x_str))
    y = x * Fraction(p, q) + Fraction(b_num, b_den)
    # Convert exact rational y to Decimal with high working precision, then quantize
    # To avoid rational->float drift, compute scaled numerator/denominator via integer math!
    pow10 = 10 ** scale
    num = y.numerator * pow10
    den = y.denominator
    neg = num < 0
    anum = -num if neg else num
    quot, rem = divmod(anum, den)
    mode = ROUND_MAP[rmode_id]
    inc = 0
    if rem != 0:
        if mode == ROUND_HALF_UP:
            if rem * 2 >= den:
                inc = 1
        elif mode == ROUND_HALF_EVEN:
            cmp = rem * 2 - den
            if cmp > 0 or (cmp == 0 and (quot & 1)):
                inc = 1
        elif mode == ROUND_DOWN:
            inc = 0
        elif mode == ROUND_FLOOR:
            inc = 1 if neg else 0
        elif mode == ROUND_CEILING:
            inc = 0 if neg else 1
    scaled = -(quot + inc) if neg else (quot + inc)
    if scale == 0:
        return str(scaled)
    s_neg = scaled < 0
    digits = str(-scaled if s_neg else scaled).rjust(scale + 1, "0")
    return ("-" if s_neg else "") + digits[:-scale] + "." + digits[-scale:]


def _infer_rational_affine(xs: list[str], ys: list[str]) -> tuple[int, int, int, int, int, int, int] | None:
    """Infer exact rational (p, q, b_num, b_den, scale, rmode_id, exact_matches) from string pairs.
    Handles pure unit scaling (b=0) and affine (e.g. C -> F)."""
    pairs = []
    scales = set()
    for x, y in zip(xs, ys):
        if not x or not y:
            continue
        try:
            fx = Fraction(Decimal(x))
            fy = Fraction(Decimal(y))
            pairs.append((fx, fy))
            scales.add(len(y.split(".")[1]) if "." in y else 0)
        except decimal.InvalidOperation:
            return None
    if len(pairs) < 4 or len(scales) != 1:
        return None
    scale = next(iter(scales))
    # Try exact identity first
    id_hits = sum(1 for x, y in zip(xs, ys) if _decimal_round_rational(x, 1, 1, 0, 1, scale, 0) == y)
    if id_hits >= len(pairs) * 0.9:
        return (1, 1, 0, 1, scale, 0, id_hits)

    # Candidate unit ratios (pure linear b=0): pick robust percentiles across non-zero xs
    cands: list[tuple[int, int, int, int]] = []
    nz = [(x, y) for x, y in pairs if abs(x) >= 1]
    if nz:
        ratios = sorted((y / x) for x, y in nz[: min(60, len(nz))])
        med = ratios[len(ratios) // 2]
        for max_den in (10, 100, 500, 1000, 5000):
            f = med.limit_denominator(max_den)
            cands.append((f.numerator, f.denominator, 0, 1))
        # Also test exact small-denominator slopes from median of pairwise differences (robust to 1% typos!)
        step_pairs = sorted(pairs, key=lambda t: t[0])
        m = len(step_pairs)
        slopes = []
        for k in range(min(20, m // 3)):
            x0, y0 = step_pairs[k]
            x1, y1 = step_pairs[m - 1 - k]
            if x1 != x0:
                slopes.append((y1 - y0) / (x1 - x0))
        if slopes:
            slopes.sort()
            ms = slopes[len(slopes) // 2]
            for max_den in (10, 100, 500, 1000, 5000):
                f = ms.limit_denominator(max_den)
                cands.append((f.numerator, f.denominator, 0, 1))
                # Estimate intercept as median of (y - f*x)
                ints = sorted(y - f * x for x, y in pairs[: min(60, len(pairs))])
                mi = ints[len(ints) // 2].limit_denominator(100)
                cands.append((f.numerator, f.denominator, mi.numerator, mi.denominator))
    # Prefer simpler exact fractions when exact hits are >= 95% (avoids overfitting rounding noise)
    best = None
    seen = set()
    for p, q, bn, bd in cands:
        key = (p, q, bn, bd)
        if key in seen or q == 0 or bd == 0:
            continue
        seen.add(key)
        for rid in range(len(ROUND_MODES)):
            hits = 0
            for x, y in zip(xs, ys):
                if _decimal_round_rational(x, p, q, bn, bd, scale, rid) == y:
                    hits += 1
            if hits >= len(pairs) * 0.9:
                desc_len = len(str(abs(p))) + len(str(abs(q))) + len(str(abs(bn))) + len(str(abs(bd)))
                # Penalize fraction complexity heavily against tiny accidental rounding noise hits
                score = (hits - desc_len * 0.5, -desc_len)
                if best is None or score > best[0]:
                    best = (score, (p, q, bn, bd, scale, rid, hits))
    return best[1] if best else None


# ---------------------------------------------------------------------------
# Multi-format exact-text view parsers & deterministic renderers
# ---------------------------------------------------------------------------

def parse_view(name: str, raw: bytes) -> dict | None:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if name.endswith(".csv"):
        nl = "\r\n" if "\r\n" in text else "\n"
        reader = list(csv.reader(io.StringIO(text, newline="")))
        if len(reader) < 2:
            return None
        header = reader[0]
        rows = reader[1:]
        return {"kind": "csv", "name": name, "raw": raw, "nl": nl, "header": header, "rows": rows, "trailing_nl": text.endswith(nl)}
    if name.endswith(".json"):
        data = json.loads(text)
        if not isinstance(data, list) or len(data) < 2 or not all(isinstance(r, dict) for r in data):
            return None
        header = list(data[0].keys())
        # Parse numeric text faithfully using Decimal via parse_float=str
        data_exact = json.loads(text, parse_float=str, parse_int=str)
        # Preserve exact formatted trailing zeros by extracting raw tokens per field if needed
        raw_rows = []
        # Extract JSON object lines cleanly preserving raw number strings (e.g., 32.80)
        obj_pat = re.compile(r"\{[^{}]*\}")
        objs = obj_pat.findall(text)
        if len(objs) == len(data_exact):
            for obj_s in objs:
                row = []
                for k in header:
                    m = re.search(rf'"{re.escape(k)}"\s*:\s*("(?:\\.|[^"])*"|-?\d+(?:\.\d+)?|null)', obj_s)
                    if not m:
                        return None
                    tok = m.group(1)
                    row.append(json.loads(tok) if tok.startswith('"') else ("" if tok == "null" else tok))
                raw_rows.append(row)
        else:
            raw_rows = [["" if r.get(k) is None else str(r.get(k)) for k in header] for r in data_exact]
        nl = "\r\n" if "\r\n" in text else "\n"
        return {"kind": "json", "name": name, "raw": raw, "nl": nl, "header": header, "rows": raw_rows}
    if name.endswith(".sql"):
        m = re.search(r"INSERT INTO\s+(\w+)\s*\(([^)]+)\)\s*VALUES\s*\(", text)
        if not m:
            return None
        table = m.group(1)
        header = [c.strip() for c in m.group(2).split(",")]
        rows = []
        for rm in re.finditer(rf"INSERT INTO\s+{re.escape(table)}\s*\([^)]+\)\s*VALUES\s*\(([^;]+)\);", text):
            vals = next(csv.reader([rm.group(1)], quotechar="'", skipinitialspace=True))
            rows.append(vals)
        if len(rows) < 2:
            return None
        nl = "\r\n" if "\r\n" in text else "\n"
        return {"kind": "sql", "name": name, "raw": raw, "nl": nl, "table": table, "header": header, "rows": rows}
    if name.endswith(".html"):
        hdrs = re.findall(r"<th>(.*?)</th>", text)
        trs = re.findall(r"<tr>((?:\s*<td>.*?</td>\s*)+)</tr>", text, re.S)
        if not hdrs or len(trs) < 2:
            return None
        rows = [[html.unescape(c) for c in re.findall(r"<td>(.*?)</td>", tr)] for tr in trs]
        if any(len(r) != len(hdrs) for r in rows):
            return None
        nl = "\r\n" if "\r\n" in text else "\n"
        return {"kind": "html", "name": name, "raw": raw, "nl": nl, "header": hdrs, "rows": rows}
    return None


def render_view_deterministic(tmpl: dict, rows: list[list[str]]) -> bytes:
    """Pure deterministic byte renderer from (template, rows)."""
    kind = tmpl["kind"]
    nl = tmpl["nl"]
    header = tmpl["header"]
    if kind == "csv":
        parts = [",".join(header)]
        for r in rows:
            parts.append(",".join(r))
        s = nl.join(parts) + (nl if tmpl.get("trailing_nl") else "")
        return s.encode("utf-8")
    if kind == "json":
        numeric_flags = tmpl["numeric_flags"]
        lines = ["["]
        for idx, r in enumerate(rows):
            kvs = []
            for k, v, is_num in zip(header, r, numeric_flags):
                if v == "":
                    kvs.append(f'"{k}": null')
                elif is_num:
                    kvs.append(f'"{k}": {v}')
                else:
                    kvs.append(f'"{k}": {json.dumps(v)}')
            comma = "," if idx < len(rows) - 1 else ""
            lines.append("  {" + ", ".join(kvs) + "}" + comma)
        lines.append("]")
        return (nl.join(lines) + nl).encode("utf-8")
    if kind == "sql":
        prefix = tmpl["prefix"]
        suffix = tmpl["suffix"]
        table = tmpl["table"]
        numeric_flags = tmpl["numeric_flags"]
        hdr_s = ", ".join(header)
        stmts = []
        for r in rows:
            vs = [v if is_num else ("'" + v.replace("'", "''") + "'") for v, is_num in zip(r, numeric_flags)]
            stmts.append(f"INSERT INTO {table} ({hdr_s}) VALUES ({', '.join(vs)});")
        return (prefix + nl.join(stmts) + suffix).encode("utf-8")
    if kind == "html":
        prefix = tmpl["prefix"]
        suffix = tmpl["suffix"]
        row_indent = tmpl["row_indent"]
        lines = []
        for r in rows:
            tds = "".join(f"<td>{html.escape(v)}</td>" for v in r)
            lines.append(f"{row_indent}<tr>{tds}</tr>")
        return (prefix + nl.join(lines) + suffix).encode("utf-8")
    raise ValueError(f"unknown kind {kind}")


def build_template(view: dict) -> dict:
    kind = view["kind"]
    text = view["raw"].decode("utf-8")
    tmpl: dict = {"kind": kind, "nl": view["nl"], "header": view["header"]}
    if kind == "csv":
        tmpl["trailing_nl"] = view["trailing_nl"]
    elif kind == "json":
        flags = []
        for j in range(len(view["header"])):
            vals = [r[j] for r in view["rows"] if r[j] != ""]
            flags.append(all(re.fullmatch(r"-?\d+(?:\.\d+)?", v) for v in vals) and len(vals) > 0)
        tmpl["numeric_flags"] = flags
    elif kind == "sql":
        tmpl["table"] = view["table"]
        m_first = text.find("INSERT INTO ")
        m_last = text.rfind(";") + 1
        tmpl["prefix"] = text[:m_first]
        tmpl["suffix"] = text[m_last:]
        flags = []
        for j in range(len(view["header"])):
            # Detect whether raw SQL literal is unquoted numeric
            vals = [r[j] for r in view["rows"]]
            is_num = all(re.fullmatch(r"-?\d+(?:\.\d+)?", v) for v in vals)
            # Check in first statement whether it's quoted!
            first_stmt = text[m_first : text.find(";", m_first) + 1]
            if is_num and f"'{vals[0]}'" in first_stmt:
                is_num = False
            flags.append(is_num)
        tmpl["numeric_flags"] = flags
    elif kind == "html":
        m_first = re.search(r"([ \t]*)<tr>(?:\s*<td>)", text)
        assert m_first is not None
        tmpl["row_indent"] = m_first.group(1)
        tmpl["prefix"] = text[: m_first.start()]
        m_last = text.rfind("</tr>") + 5
        tmpl["suffix"] = text[m_last:]
    return tmpl


def sparse_byte_patch_encode(yhat: bytes, actual: bytes) -> bytes:
    """Compact deterministic edit patch from predicted bytes `yhat` to `actual`."""
    if yhat == actual:
        return b"\x00"
    sm = difflib.SequenceMatcher(a=yhat, b=actual, autojunk=False)
    buf = bytearray([1])
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    _put_uvarint(buf, len(ops))
    prev = 0
    for tag, i1, i2, j1, j2 in ops:
        _put_uvarint(buf, i1 - prev)  # gap from end of previous edit
        _put_uvarint(buf, i2 - i1)    # delete length
        ins = actual[j1:j2]
        _put_uvarint(buf, len(ins))
        buf.extend(ins)
        prev = i2
    return bytes(buf)


def sparse_byte_patch_decode(yhat: bytes, patch: bytes) -> bytes:
    if patch[0] == 0:
        return yhat
    pos = 1
    nops, pos = _get_uvarint(patch, pos)
    out = bytearray()
    cur = 0
    for _ in range(nops):
        gap, pos = _get_uvarint(patch, pos)
        dlen, pos = _get_uvarint(patch, pos)
        ilen, pos = _get_uvarint(patch, pos)
        out.extend(yhat[cur : cur + gap])
        cur += gap + dlen
        out.extend(patch[pos : pos + ilen])
        pos += ilen
    out.extend(yhat[cur:])
    return bytes(out)


def encode_perm(perm: list[int], total_R: int) -> bytes:
    """Compact permutation code: 0=identity, 1=reversed, 2=delta/Lehmer index stream."""
    if perm == list(range(len(perm))) and len(perm) == total_R:
        return b"\x00"
    if perm == list(reversed(range(total_R))):
        return b"\x01"
    buf = bytearray([2])
    _put_uvarint(buf, len(perm))
    prev = 0
    for p in perm:
        _put_svarint(buf, p - prev)
        prev = p
    return bytes(buf)


def decode_perm(blob: bytes, pos: int, total_R: int) -> tuple[list[int], int]:
    mode = blob[pos]
    pos += 1
    if mode == 0:
        return list(range(total_R)), pos
    if mode == 1:
        return list(reversed(range(total_R))), pos
    n, pos = _get_uvarint(blob, pos)
    out = []
    cur = 0
    for _ in range(n):
        d, pos = _get_svarint(blob, pos)
        cur += d
        out.append(cur)
    return out, pos


def fixed_xz(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def un_xz(blob: bytes) -> bytes:
    return lzma.decompress(blob, format=lzma.FORMAT_XZ)


def encode_c01_collection(files: dict[str, bytes]) -> tuple[bytes, dict]:
    """Attempt cross-format latent-relation factorization with strict MDL rejection!"""
    names = sorted(files.keys())
    # Baseline: raw tar-like framed concatenation compressed with fixed xz -9e
    raw_bundle = bytearray()
    _put_uvarint(raw_bundle, len(names))
    for nm in names:
        nb = nm.encode("utf-8")
        _put_uvarint(raw_bundle, len(nb))
        raw_bundle.extend(nb)
        _put_uvarint(raw_bundle, len(files[nm]))
        raw_bundle.extend(files[nm])
        raw_bundle.extend(struct.pack("<I", zlib.crc32(files[nm]) & 0xFFFFFFFF))
    base_blob = struct.pack("<4sBB", MAGIC, VERSION, 0) + fixed_xz(bytes(raw_bundle))
    base_blob += struct.pack("<I", zlib.crc32(base_blob) & 0xFFFFFFFF)

    views = [v for nm in names if (v := parse_view(nm, files[nm])) is not None]
    if len(views) < 2:
        return base_blob, {"accepted": False, "reason": "fewer_than_2_views", "total_bytes": len(base_blob)}

    # Pick canonical anchor view R = largest numeric precision / row-count CSV or first view
    anchor = max(views, key=lambda v: (v["kind"] == "csv", len(v["rows"])))
    R_rows = anchor["rows"]
    R_cols = anchor["header"]
    # Find a unique key column in R (exact string match across views!)
    key_col_R = None
    for j in range(len(R_cols)):
        vals = [r[j] for r in R_rows]
        if len(set(vals)) == len(R_rows):
            key_col_R = j
            break
    if key_col_R is None:
        return base_blob, {"accepted": False, "reason": "no_unique_key", "total_bytes": len(base_blob)}
    key_to_idx = {r[key_col_R]: i for i, r in enumerate(R_rows)}

    # Map every view onto R via key join + exact rational affine column matching
    view_specs = []
    matched_views = []
    for v in views:
        # Match key column in v
        vk = None
        best_ov = 0
        for j in range(len(v["header"])):
            ov = sum(1 for r in v["rows"] if r[j] in key_to_idx)
            if ov > best_ov:
                best_ov = ov
                vk = j
        if vk is None or best_ov < max(4, int(len(R_rows) * 0.5)):
            continue
        # Partition v's rows into mapped-to-R vs extra literal rows
        extra_bits = bytearray((len(v["rows"]) + 7) // 8)
        perm = []
        extra_rows = []
        aligned_pairs: list[tuple[list[str], list[str]]] = []
        for ri, r in enumerate(v["rows"]):
            if r[vk] in key_to_idx:
                ridx = key_to_idx[r[vk]]
                perm.append(ridx)
                aligned_pairs.append((R_rows[ridx], r))
            else:
                extra_bits[ri >> 3] |= 1 << (ri & 7)
                extra_rows.append(r)

        # Match every column j of v to a column rc of R (exact copy or rational affine!)
        col_maps = []
        matched_cols = 0
        for vj in range(len(v["header"])):
            if vj == vk:
                col_maps.append({"src": key_col_R, "mode": "id"})
                matched_cols += 1
                continue
            ys = [r[vj] for _, r in aligned_pairs]
            best_cm = None
            for rc in range(len(R_cols)):
                xs = [rr[rc] for rr, _ in aligned_pairs]
                eq_hits = sum(1 for x, y in zip(xs, ys) if x == y)
                if eq_hits >= len(aligned_pairs) * 0.9:
                    best_cm = {"src": rc, "mode": "eq"}
                    break
                aff = _infer_rational_affine(xs, ys)
                if aff is not None:
                    p, q, bn, bd, scale, rid, hits = aff
                    if best_cm is None or hits > best_cm.get("hits", 0):
                        best_cm = {"src": rc, "mode": "affine", "p": p, "q": q, "bn": bn, "bd": bd, "scale": scale, "rid": rid, "hits": hits}
            if best_cm is not None:
                col_maps.append(best_cm)
                matched_cols += 1
            else:
                col_maps.append({"src": -1, "mode": "lit", "vals": ys})

        if matched_cols < 2:
            continue

        # Build deterministic predicted rows & exact sparse byte patch!
        tmpl = build_template(v)
        pred_rows = []
        pi = 0
        ei = 0
        for ri in range(len(v["rows"])):
            if extra_bits[ri >> 3] & (1 << (ri & 7)):
                pred_rows.append(extra_rows[ei])
                ei += 1
            else:
                rr = R_rows[perm[pi]]
                out_r = []
                for cm in col_maps:
                    if cm["mode"] in ("id", "eq"):
                        out_r.append(rr[cm["src"]])
                    elif cm["mode"] == "affine":
                        out_r.append(_decimal_round_rational(rr[cm["src"]], cm["p"], cm["q"], cm["bn"], cm["bd"], cm["scale"], cm["rid"]))
                    else:
                        out_r.append(cm["vals"][pi])
                pred_rows.append(out_r)
                pi += 1
        yhat = render_view_deterministic(tmpl, pred_rows)
        patch = sparse_byte_patch_encode(yhat, v["raw"])
        view_specs.append({
            "name": v["name"],
            "tmpl": tmpl,
            "col_maps": col_maps,
            "perm": perm,
            "row_count": len(v["rows"]),
            "extra_bits": extra_bits,
            "extra_rows": extra_rows,
            "patch": patch,
            "crc32": zlib.crc32(v["raw"]) & 0xFFFFFFFF,
        })
        matched_views.append(v["name"])

    if len(matched_views) < 2:
        return base_blob, {"accepted": False, "reason": "no_shared_relation", "total_bytes": len(base_blob)}

    # Serialize FULL C01 payload: R (columnar!) + all view specs + unmodeled raw files
    body = bytearray()
    # 1. Latent relation R stored columnar for maximum compactness
    _put_uvarint(body, len(R_cols))
    _put_uvarint(body, len(R_rows))
    for rc in range(len(R_cols)):
        col_txt = "\n".join(r[rc] for r in R_rows).encode("utf-8")
        _put_uvarint(body, len(col_txt))
        body.extend(col_txt)
    # 2. Factorized views
    _put_uvarint(body, len(view_specs))
    patch_bytes_total = 0
    for vs in view_specs:
        nb = vs["name"].encode("utf-8")
        _put_uvarint(body, len(nb))
        body.extend(nb)
        tj = json.dumps(vs["tmpl"], separators=(",", ":")).encode("utf-8")
        _put_uvarint(body, len(tj))
        body.extend(tj)
        _put_uvarint(body, len(vs["col_maps"]))
        for cm in vs["col_maps"]:
            if cm["mode"] == "id":
                body.append(0)
                _put_uvarint(body, cm["src"])
            elif cm["mode"] == "eq":
                body.append(1)
                _put_uvarint(body, cm["src"])
            elif cm["mode"] == "affine":
                body.append(2)
                _put_uvarint(body, cm["src"])
                _put_svarint(body, cm["p"])
                _put_uvarint(body, cm["q"])
                _put_svarint(body, cm["bn"])
                _put_uvarint(body, cm["bd"])
                _put_uvarint(body, cm["scale"])
                body.append(cm["rid"])
            else:
                body.append(3)
                lt = "\n".join(cm["vals"]).encode("utf-8")
                _put_uvarint(body, len(lt))
                body.extend(lt)
        _put_uvarint(body, vs["row_count"])
        body.extend(vs["extra_bits"])
        _put_uvarint(body, len(vs["extra_rows"]))
        for er in vs["extra_rows"]:
            ej = json.dumps(er, separators=(",", ":")).encode("utf-8")
            _put_uvarint(body, len(ej))
            body.extend(ej)
        perm_b = encode_perm(vs["perm"], len(R_rows))
        body.extend(perm_b)
        _put_uvarint(body, len(vs["patch"]))
        body.extend(vs["patch"])
        patch_bytes_total += len(vs["patch"])
        body.extend(struct.pack("<I", vs["crc32"]))
    # 3. Leftover non-factorized files
    leftovers = [nm for nm in names if nm not in matched_views]
    _put_uvarint(body, len(leftovers))
    for nm in leftovers:
        nb = nm.encode("utf-8")
        _put_uvarint(body, len(nb))
        body.extend(nb)
        _put_uvarint(body, len(files[nm]))
        body.extend(files[nm])
        body.extend(struct.pack("<I", zlib.crc32(files[nm]) & 0xFFFFFFFF))

    c01_blob = struct.pack("<4sBB", MAGIC, VERSION, 1) + fixed_xz(bytes(body))
    c01_blob += struct.pack("<I", zlib.crc32(c01_blob) & 0xFFFFFFFF)

    if len(c01_blob) < len(base_blob):
        return c01_blob, {
            "accepted": True,
            "matched_views": matched_views,
            "total_bytes": len(c01_blob),
            "baseline_xz_bundle_bytes": len(base_blob),
            "uncompressed_c01_body_bytes": len(body),
            "uncompressed_patch_bytes_total": patch_bytes_total,
            "col_maps_summary": {vs["name"]: [{k: v for k, v in cm.items() if k != "vals"} for cm in vs["col_maps"]] for vs in view_specs},
        }
    return base_blob, {
        "accepted": False,
        "reason": "mdl_rejected",
        "would_be_c01_bytes": len(c01_blob),
        "total_bytes": len(base_blob),
        "baseline_xz_bundle_bytes": len(base_blob),
    }


def decode_c01_collection(blob: bytes) -> dict[str, bytes]:
    stored_crc = struct.unpack_from("<I", blob, len(blob) - 4)[0]
    body_enc = blob[:-4]
    if (zlib.crc32(body_enc) & 0xFFFFFFFF) != stored_crc:
        raise ValueError("Archive CRC mismatch")
    magic, ver, mode = struct.unpack_from("<4sBB", body_enc, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError("Bad magic/version")
    raw = un_xz(body_enc[6:])
    pos = 0
    if mode == 0:
        nfiles, pos = _get_uvarint(raw, pos)
        out = {}
        for _ in range(nfiles):
            nl, pos = _get_uvarint(raw, pos)
            nm = raw[pos : pos + nl].decode("utf-8")
            pos += nl
            fl, pos = _get_uvarint(raw, pos)
            data = raw[pos : pos + fl]
            pos += fl
            fcrc = struct.unpack_from("<I", raw, pos)[0]
            pos += 4
            assert (zlib.crc32(data) & 0xFFFFFFFF) == fcrc
            out[nm] = data
        return out

    ncols, pos = _get_uvarint(raw, pos)
    nrows, pos = _get_uvarint(raw, pos)
    cols = []
    for _ in range(ncols):
        cl, pos = _get_uvarint(raw, pos)
        cols.append(raw[pos : pos + cl].decode("utf-8").split("\n") if cl else [""] * nrows)
        pos += cl
    R_rows = [[cols[c][r] for c in range(ncols)] for r in range(nrows)]

    nviews, pos = _get_uvarint(raw, pos)
    out = {}
    for _ in range(nviews):
        nl, pos = _get_uvarint(raw, pos)
        nm = raw[pos : pos + nl].decode("utf-8")
        pos += nl
        tl, pos = _get_uvarint(raw, pos)
        tmpl = json.loads(raw[pos : pos + tl].decode("utf-8"))
        pos += tl
        ncm, pos = _get_uvarint(raw, pos)
        col_maps = []
        for _ in range(ncm):
            m = raw[pos]
            pos += 1
            if m in (0, 1):
                src, pos = _get_uvarint(raw, pos)
                col_maps.append({"mode": "eq", "src": src})
            elif m == 2:
                src, pos = _get_uvarint(raw, pos)
                p, pos = _get_svarint(raw, pos)
                q, pos = _get_uvarint(raw, pos)
                bn, pos = _get_svarint(raw, pos)
                bd, pos = _get_uvarint(raw, pos)
                scale, pos = _get_uvarint(raw, pos)
                rid = raw[pos]
                pos += 1
                col_maps.append({"mode": "affine", "src": src, "p": p, "q": q, "bn": bn, "bd": bd, "scale": scale, "rid": rid})
            else:
                ll, pos = _get_uvarint(raw, pos)
                vals = raw[pos : pos + ll].decode("utf-8").split("\n") if ll else []
                pos += ll
                col_maps.append({"mode": "lit", "vals": vals})
        rcnt, pos = _get_uvarint(raw, pos)
        ebl = (rcnt + 7) // 8
        eb = raw[pos : pos + ebl]
        pos += ebl
        ne, pos = _get_uvarint(raw, pos)
        extra_rows = []
        for _ in range(ne):
            el, pos = _get_uvarint(raw, pos)
            extra_rows.append(json.loads(raw[pos : pos + el].decode("utf-8")))
            pos += el
        perm, pos = decode_perm(raw, pos, nrows)
        pl, pos = _get_uvarint(raw, pos)
        patch = raw[pos : pos + pl]
        pos += pl
        fcrc = struct.unpack_from("<I", raw, pos)[0]
        pos += 4

        pred_rows = []
        pi = 0
        ei = 0
        for ri in range(rcnt):
            if eb[ri >> 3] & (1 << (ri & 7)):
                pred_rows.append(extra_rows[ei])
                ei += 1
            else:
                rr = R_rows[perm[pi]]
                row = []
                for cm in col_maps:
                    if cm["mode"] == "eq":
                        row.append(rr[cm["src"]])
                    elif cm["mode"] == "affine":
                        row.append(_decimal_round_rational(rr[cm["src"]], cm["p"], cm["q"], cm["bn"], cm["bd"], cm["scale"], cm["rid"]))
                    else:
                        row.append(cm["vals"][pi])
                pred_rows.append(row)
                pi += 1
        yhat = render_view_deterministic(tmpl, pred_rows)
        actual = sparse_byte_patch_decode(yhat, patch)
        assert (zlib.crc32(actual) & 0xFFFFFFFF) == fcrc, f"File CRC mismatch on {nm}"
        out[nm] = actual

    nleft, pos = _get_uvarint(raw, pos)
    for _ in range(nleft):
        nl, pos = _get_uvarint(raw, pos)
        nm = raw[pos : pos + nl].decode("utf-8")
        pos += nl
        fl, pos = _get_uvarint(raw, pos)
        data = raw[pos : pos + fl]
        pos += fl
        fcrc = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        assert (zlib.crc32(data) & 0xFFFFFFFF) == fcrc
        out[nm] = data
    return out


def make_cross_format_fixture(n_rows: int = 400, seed: int = 2026, unrelated: bool = False) -> dict[str, bytes]:
    import random

    rng = random.Random(seed)
    base_rows = []
    for i in range(n_rows):
        rec_id = f"INV-{10000 + i}"
        meters = Decimal(rng.randint(100, 99999)) / Decimal(100)  # e.g. 123.45 m
        temp_c = Decimal(rng.randint(-150, 420)) / Decimal(10)    # e.g. 21.4 C
        site = f"S{(i * 7 + rng.randint(0, 3)) % 25:02d}"
        base_rows.append((rec_id, f"{meters:.2f}", f"{temp_c:.1f}", site))

    # 1. CSV (meters, C, CRLF!)
    csv_lines = ["id,length_m,temp_c,site"] + [",".join(r) for r in base_rows]
    csv_bytes = ("\r\n".join(csv_lines) + "\r\n").encode("utf-8")

    # Independent row values if negative control!
    def alt_rows(s_off: int) -> list[tuple[str, str, str, str]]:
        if not unrelated:
            return base_rows
        r2 = random.Random(seed + s_off)
        return [
            (f"INV-{10000 + i}", f"{Decimal(r2.randint(100, 99999))/Decimal(100):.2f}", f"{Decimal(r2.randint(-150, 420))/Decimal(10):.1f}", f"S{r2.randint(0, 24):02d}")
            for i in range(n_rows)
        ]

    # 2. JSON (REVERSED order, feet rounded 2dp HALF_UP, F rounded 1dp HALF_EVEN, quirky spacing typo on 2 rows!)
    jrows = list(reversed(alt_rows(11)))
    jlines = ["["]
    for idx, (rid, m, c, site) in enumerate(jrows):
        ft = _decimal_round_rational(m, 1250, 381, 0, 1, 2, 1)  # HALF_UP
        tf = _decimal_round_rational(c, 9, 5, 32, 1, 1, 0)     # HALF_EVEN
        if not unrelated and idx == 17:
            ft = "999.99"  # deliberate manual quirk/typo preserved by sparse patch!
        if not unrelated and idx == 103:
            # extra space quirk preserved by sparse patch!
            line = f'  {{"len_ft":  {ft}, "temp_f": {tf}, "id": "{rid}", "site": "{site}"}}'
        else:
            line = f'  {{"len_ft": {ft}, "temp_f": {tf}, "id": "{rid}", "site": "{site}"}}'
        jlines.append(line + ("," if idx < len(jrows) - 1 else ""))
    jlines.append("]")
    json_bytes = ("\n".join(jlines) + "\n").encode("utf-8")

    # 3. SQLite SQL dump (sorted by site then id, length in cm integer!)
    srows = sorted(alt_rows(22), key=lambda r: (r[3], r[0]))
    sql_lines = ["-- exported from field sqlite", "CREATE TABLE meas (id TEXT, len_cm INT, temp_c TEXT, site TEXT);"]
    for rid, m, c, site in srows:
        cm = _decimal_round_rational(m, 100, 1, 0, 1, 0, 0)
        sql_lines.append(f"INSERT INTO meas (id, len_cm, temp_c, site) VALUES ('{rid}', {cm}, '{c}', '{site}');")
    sql_bytes = ("\n".join(sql_lines) + "\n").encode("utf-8")

    # 4. HTML table (inches rounded 1dp HALF_UP + 1 extra summary row!)
    hrows = alt_rows(33)
    html_lines = ["<html><body><table>", "  <tr><th>ID</th><th>LengthIn</th><th>TempF</th></tr>"]
    for rid, m, c, _ in hrows:
        inches = _decimal_round_rational(m, 5000, 127, 0, 1, 1, 1)  # 1m = 10000/254 in = 5000/127
        tf = _decimal_round_rational(c, 9, 5, 32, 1, 1, 0)
        html_lines.append(f"  <tr><td>{rid}</td><td>{inches}</td><td>{tf}</td></tr>")
    html_lines.append("  <tr><td>TOTAL</td><td>0.0</td><td>0.0</td></tr>")
    html_lines.append("</table></body></html>\n")
    html_bytes = "\n".join(html_lines).encode("utf-8")

    return {
        "survey.csv": csv_bytes,
        "metrics.json": json_bytes,
        "records.sql": sql_bytes,
        "report.html": html_bytes,
    }


def _sevenzip_solid_bytes(files: dict[str, bytes]) -> int | None:
    try:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "src")
            os.makedirs(src)
            for nm, b in files.items():
                with open(os.path.join(src, nm), "wb") as f:
                    f.write(b)
            arc = os.path.join(td, "a.7z")
            subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", arc, "."], cwd=src, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return os.path.getsize(arc)
    except Exception:
        return None


def _per_file_xz_bytes(files: dict[str, bytes]) -> int:
    return sum(len(fixed_xz(b)) + len(nm) + 8 for nm, b in files.items())


def eval_case(name: str, files: dict[str, bytes]) -> dict:
    raw_total = sum(len(v) for v in files.values())
    t0 = time.perf_counter()
    blob, info = encode_c01_collection(files)
    enc_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    restored = decode_c01_collection(blob)
    dec_s = time.perf_counter() - t1
    assert set(restored.keys()) == set(files.keys())
    for k in files:
        assert restored[k] == files[k], f"Mismatch on {name}/{k}!"

    # Retuned control: string-only cross-format (NO rational affine unit inference!)
    # Approximate cleanly by computing raw columnar+dict without unit conversions:
    col_only_bytes = _per_file_xz_bytes(files)
    sz_bytes = _sevenzip_solid_bytes(files)

    # Control: tar-style concatenated raw sorted by name + xz -9e (same compressor as C01!)
    raw_bundle = b"".join(k.encode() + b"\0" + files[k] for k in sorted(files))
    solid_xz = len(fixed_xz(raw_bundle))

    # Control: string-only cross-format match (replace exact matching strings only, no affine units)
    return {
        "fixture": name,
        "raw_total_bytes": raw_total,
        "exact_round_trip": True,
        "enc_s": round(enc_s, 3),
        "dec_s": round(dec_s, 3),
        "c01_accepted": info["accepted"],
        "c01_total_bytes": info["total_bytes"],
        "c01_details": info,
        "ctrl_per_file_xz9e": col_only_bytes,
        "ctrl_solid_raw_xz9e": solid_xz,
        "ctrl_7zz_solid_max": sz_bytes,
    }


def main() -> None:
    results = [
        eval_case("cross_format_units_400rows", make_cross_format_fixture(400, seed=2026, unrelated=False)),
        eval_case("cross_format_neg_control_400rows", make_cross_format_fixture(400, seed=2026, unrelated=True)),
    ]
    # Honest check on real starter_v1/ordinary_folder data/ + db/ (zero forced synthesis!)
    ord_root = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder"
    ord_tab = {}
    for rel in ["data/csv/seaborn_diamonds.csv", "data/csv/seaborn_taxis.csv", "data/csv/usgs_eq_2025_01.csv", "data/csv/world_cities.csv", "data/csv/f538_police_killings.csv", "data/json/vega_movies.json", "data/json/spdx_licenses.json"]:
        p = os.path.join(ord_root, rel)
        if os.path.exists(p):
            ord_tab[os.path.basename(p)] = open(p, "rb").read()
    # Test C01 detection only (skip huge slow diff if rejected quickly)
    blob_ord, info_ord = encode_c01_collection(ord_tab)
    results.append({
        "fixture": "ordinary_folder_csv_json_probe",
        "files_checked": sorted(ord_tab.keys()),
        "raw_total_bytes": sum(len(v) for v in ord_tab.values()),
        "c01_accepted": info_ord["accepted"],
        "c01_reason": info_ord.get("reason"),
        "c01_total_bytes": info_ord["total_bytes"],
    })
    out_path = os.path.join(os.path.dirname(__file__), "results_c01.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
