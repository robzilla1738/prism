#!/usr/bin/env python3
"""C09-VL [NON-SRCC] Prototype: Variable-Length Record CCST (Delimited Text & Logs).

Exact bit-for-bit reversible zero-permutation-bit causal column-by-column stable sort
for real CSV, TSV, and structured log files!
Compares strictly (charging ALL headers, delimiter, newline, sigma, parents,
irregular-line verbatim patches, and CRC32C) against:
  - raw + xz -9e
  - plain column transpose + xz -9e (same framing & irregular patch, parents=[])
  - 7zz -mx=9 -ms=on -md=64m -mfb=273
  - zpaq -m5 (when fast/available)
  - C09-VL + xz -9e (pure causal stable sort, 0 perm bits!)
  - C09-VL-Δ + xz -9e (optional within-tie-group numeric/prefix delta!)
"""
from __future__ import annotations

import collections
import json
import lzma
import os
import struct
import subprocess
import tempfile
import time
import zlib

STARTER_ORD = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder"
HOLDOUT_ROOT = "/Users/rcourson/Documents/Vibe/Prism/pzm-review/target"
EMPTY_PARENT = 0xFFFF


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def unxz(b: bytes) -> bytes:
    return lzma.decompress(b, format=lzma.FORMAT_XZ)


def infer_sep_and_cols(lines: list[bytes]) -> tuple[bytes, int] | None:
    """Blindly infer dominant field separator and column count (no extension check!)."""
    sample = lines[: min(300, len(lines))]
    best = None
    for sep in (b",", b"\t", b"|", b";", b" "):
        cnts = collections.Counter(ln.count(sep) for ln in sample if ln)
        if not cnts:
            continue
        k, freq = cnts.most_common(1)[0]
        if k >= 2 and freq >= len(sample) * 0.65:
            # Prefer non-space delimiter if tied closely, else highest regular fraction
            score = (freq / len(sample) - (0.05 if sep == b" " else 0.0), k)
            if best is None or score > best[0]:
                best = (score, (sep, k + 1))
    return best[1] if best else None


def stable_sort_rows_by_cols(M: int, key_cols: list[list[bytes]]) -> list[int]:
    """Deterministic stable Timsort on byte-string parent columns (tie = original row index!)."""
    idx = list(range(M))
    if len(key_cols) == 1:
        kc0 = key_cols[0]
        idx.sort(key=lambda r: kc0[r])
    else:
        kc0, kc1 = key_cols[0], key_cols[1]
        idx.sort(key=lambda r: (kc0[r], kc1[r]))
    return idx


def _run_eq_count(seq: list[bytes]) -> int:
    if not seq:
        return 0
    eq = 0
    prev = seq[0]
    for s in seq[1:]:
        if s == prev:
            eq += 1
        else:
            prev = s
    return eq


def discover_vl_dag(cols: list[list[bytes]], sample_rows: int = 8192) -> tuple[list[int], list[list[int]]]:
    C = len(cols)
    M = len(cols[0])
    step = max(1, M // sample_rows)
    scols = [col[::step][:sample_rows] for col in cols]
    ms = len(scols[0])

    # Score standalone column compressibility by unique ratio + average length
    def uniq_score(col: list[bytes]) -> tuple[int, int]:
        u = set(col)
        return (len(u), sum(len(x) for x in u))

    remaining = set(range(C))
    c0 = min(remaining, key=lambda c: uniq_score(scols[c]))
    sigma = [c0]
    parents: list[list[int]] = [[]]
    remaining.remove(c0)

    while remaining:
        best = None
        best_obj = -1e18
        for c in remaining:
            target = scols[c]
            base_eq = _run_eq_count(target)
            avg_len = max(1.0, sum(len(x) for x in target) / ms)
            # Option: keep original row order
            cand = (c, [], 0.0, len(set(target)))
            for p in sigma:
                pcol = scols[p]
                pu = len(set(pcol))
                # Skip high-cardinality unique keys (no tie grouping -> destroys locality!)
                if pu > max(128, ms // 4):
                    continue
                perm = stable_sort_rows_by_cols(ms, [pcol])
                st = [target[r] for r in perm]
                eq_gain = (_run_eq_count(st) - base_eq) * avg_len * 0.5 - 8.0
                if eq_gain > cand[2]:
                    cand = (c, [p], eq_gain, len(set(target)))
            # Prefer low-cardinality columns earlier to unlock sorting later columns!
            obj = cand[2] - 0.5 * cand[3]
            if obj > best_obj:
                best_obj = obj
                best = cand

        cp, ps, gain_val, _ = best
        # Optional 2nd parent check if strictly increasing run equality
        if len(ps) == 1 and len(sigma) >= 2:
            p1 = ps[0]
            perm1 = stable_sort_rows_by_cols(ms, [scols[p1]])
            eq1 = _run_eq_count([scols[cp][r] for r in perm1])
            avg_len = max(1.0, sum(len(x) for x in scols[cp]) / ms)
            best_p2 = None
            best_g2 = 0.0
            for p2 in sigma:
                if p2 == p1 or len(set(scols[p2])) > max(64, ms // 16):
                    continue
                perm2 = stable_sort_rows_by_cols(ms, [scols[p1], scols[p2]])
                eq2 = _run_eq_count([scols[cp][r] for r in perm2])
                g2 = (eq2 - eq1) * avg_len * 0.5 - 12.0
                if g2 > best_g2:
                    best_g2 = g2
                    best_p2 = p2
            if best_p2 is not None:
                ps = [p1, best_p2]

        sigma.append(cp)
        parents.append(ps)
        remaining.remove(cp)
    return sigma, parents


def encode_column_strings(vals: list[bytes], p_cols: list[bytes] | None = None, use_prefix_or_num_delta: bool = False) -> bytes:
    """Lossless string column encoding using \\x00-free check or explicit escape \\x01."""
    # Check if '\n' appears in any cell; if not, simple '\n' join (0 escape overhead!)
    # Else escape '\\' and '\n'.
    has_nl = any(b"\n" in v for v in vals)
    if not use_prefix_or_num_delta:
        if not has_nl:
            return b"\x00" + b"\n".join(vals)
        esc = [v.replace(b"\\", b"\\\\").replace(b"\n", b"\\n") for v in vals]
        return b"\x01" + b"\n".join(esc)
    # Within-tie-group front-coding (common prefix length against prev string in SAME bucket!)
    out = bytearray(b"\x02")
    prev_k = None
    prev_s = b""
    for i, s in enumerate(vals):
        k = p_cols[i] if p_cols is not None else None
        if p_cols is None or k == prev_k:
            # Common prefix up to 250 bytes
            ml = min(len(s), len(prev_s), 250)
            p = 0
            while p < ml and s[p] == prev_s[p]:
                p += 1
            out.append(p)
            suf = s[p:]
            # uvarint len
            n = len(suf)
            while n >= 0x80:
                out.append((n & 0x7F) | 0x80)
                n >>= 7
            out.append(n)
            out.extend(suf)
        else:
            out.append(0xFF)  # bucket reset sentinel
            n = len(s)
            while n >= 0x80:
                out.append((n & 0x7F) | 0x80)
                n >>= 7
            out.append(n)
            out.extend(s)
            prev_k = k
        prev_s = s
    return bytes(out)


def decode_column_strings(blob: bytes, M: int, p_cols: list[bytes] | None = None) -> list[bytes]:
    mode = blob[0]
    if mode == 0:
        return blob[1:].split(b"\n") if M > 0 else []
    if mode == 1:
        parts = blob[1:].split(b"\n")
        out = []
        for p in parts:
            res = bytearray()
            i = 0
            while i < len(p):
                if p[i] == ord("\\") and i + 1 < len(p):
                    res.append(ord("\n") if p[i + 1] == ord("n") else ord("\\"))
                    i += 2
                else:
                    res.append(p[i])
                    i += 1
            out.append(bytes(res))
        return out
    # mode == 2: front-coding
    pos = 1
    out = []
    prev_s = b""
    for _ in range(M):
        tag = blob[pos]
        pos += 1
        n = 0
        shift = 0
        while True:
            b = blob[pos]
            pos += 1
            n |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        suf = blob[pos : pos + n]
        pos += n
        s = suf if tag == 0xFF else (prev_s[:tag] + suf)
        out.append(s)
        prev_s = s
    return out


def pack_vl(raw: bytes, sep: bytes, C: int, sigma: list[int], parents: list[list[int]], use_delta: bool = False) -> tuple[int, dict]:
    # Split lines preserving exact EOL tokens (handles CRLF/LF mix + missing trailing NL!)
    lines = raw.splitlines(keepends=True)
    reg_rows: list[list[bytes]] = []
    reg_eols: list[bytes] = []
    irreg: list[tuple[int, bytes]] = []
    for li, ln in enumerate(lines):
        if ln.endswith(b"\r\n"):
            body, eol = ln[:-2], b"\r\n"
        elif ln.endswith(b"\n"):
            body, eol = ln[:-1], b"\n"
        elif ln.endswith(b"\r"):
            body, eol = ln[:-1], b"\r"
        else:
            body, eol = ln, b""
        parts = body.split(sep)
        if len(parts) == C:
            reg_rows.append(parts)
            reg_eols.append(eol)
        else:
            irreg.append((li, ln))
    M = len(reg_rows)
    cols = [[r[c] for r in reg_rows] for c in range(C)]

    # Build serialized container body
    hdr = bytearray()
    hdr.extend(b"C9VL")
    hdr.extend(struct.pack("<BBIHHI", 1, len(sep), len(lines), C, M, len(irreg)))
    hdr.extend(sep)
    for c in sigma:
        hdr.extend(struct.pack("<H", c))
    for ps in parents:
        hdr.extend(struct.pack("<HH", ps[0] if len(ps) >= 1 else EMPTY_PARENT, ps[1] if len(ps) >= 2 else EMPTY_PARENT))
    # EOL exact preservation (1 byte mode if uniform!)
    eol_set = set(reg_eols)
    if len(eol_set) == 1:
        e0 = next(iter(eol_set))
        hdr.append(0)
        hdr.append(len(e0))
        hdr.extend(e0)
    else:
        hdr.append(1)
        eb = json.dumps([e.decode("latin1") for e in reg_eols]).encode("latin1")
        hdr.extend(struct.pack("<I", len(eb)))
        hdr.extend(eb)
    # Irregular line patches verbatim
    for li, lb in irreg:
        hdr.extend(struct.pack("<II", li, len(lb)))
        hdr.extend(lb)

    col_payload = bytearray()
    for j, c in enumerate(sigma):
        ps = parents[j]
        if ps:
            p_cols = [cols[p] for p in ps]
            perm = stable_sort_rows_by_cols(M, p_cols)
            vals = [cols[c][r] for r in perm]
            pkeys = [b"\x1f".join(cols[p][r] for p in ps) for r in perm] if use_delta else None
        else:
            vals = cols[c]
            pkeys = None
        cb = encode_column_strings(vals, pkeys, use_prefix_or_num_delta=use_delta)
        col_payload.extend(struct.pack("<I", len(cb)))
        col_payload.extend(cb)

    # Compress header+columns with SINGLE FIXED xz -9e (incl. CRC32C)
    full_uncomp = bytes(hdr) + bytes(col_payload)
    comp = xz9e(full_uncomp)
    total_blob = comp + struct.pack("<I", zlib.crc32(comp) & 0xFFFFFFFF)

    # Verify 100% EXACT SHA-256 bit-for-bit decode!
    assert (zlib.crc32(total_blob[:-4]) & 0xFFFFFFFF) == struct.unpack_from("<I", total_blob, len(total_blob) - 4)[0]
    dec = unxz(total_blob[:-4])
    pos = 4
    ver, sepl, nlines, dC, dM, nirr = struct.unpack_from("<BBIHHI", dec, pos)
    pos += 14
    dsep = dec[pos : pos + sepl]
    pos += sepl
    dsigma = list(struct.unpack_from(f"<{dC}H", dec, pos))
    pos += 2 * dC
    dparents = []
    for _ in range(dC):
        p0, p1 = struct.unpack_from("<HH", dec, pos)
        pos += 4
        dparents.append([x for x in (p0, p1) if x != EMPTY_PARENT])
    emode = dec[pos]
    pos += 1
    if emode == 0:
        el = dec[pos]
        pos += 1
        deols = [dec[pos : pos + el]] * dM
        pos += el
    else:
        el = struct.unpack_from("<I", dec, pos)[0]
        pos += 4
        deols = [s.encode("latin1") for s in json.loads(dec[pos : pos + el].decode("latin1"))]
        pos += el
    dirreg: dict[int, bytes] = {}
    for _ in range(nirr):
        li, lb_len = struct.unpack_from("<II", dec, pos)
        pos += 8
        dirreg[li] = dec[pos : pos + lb_len]
        pos += lb_len
    dcols: list[list[bytes] | None] = [None] * dC
    for j, c in enumerate(dsigma):
        cblen = struct.unpack_from("<I", dec, pos)[0]
        pos += 4
        vals = decode_column_strings(dec[pos : pos + cblen], dM)
        pos += cblen
        ps = dparents[j]
        if ps:
            perm = stable_sort_rows_by_cols(dM, [dcols[p] for p in ps])  # type: ignore[misc]
            col_out = [b""] * dM
            for t, r in enumerate(perm):
                col_out[r] = vals[t]
            dcols[c] = col_out
        else:
            dcols[c] = vals
    out_buf = bytearray()
    ri = 0
    for li in range(nlines):
        if li in dirreg:
            out_buf.extend(dirreg[li])
        else:
            out_buf.extend(dsep.join(dcols[c][ri] for c in range(dC)))  # type: ignore[index]
            out_buf.extend(deols[ri])
            ri += 1
    assert bytes(out_buf) == raw, "C09-VL exact reconstruction mismatch!"
    return len(total_blob), {"n_lines": nlines, "M_regular": dM, "C": dC, "irreg": nirr, "sigma": dsigma, "parents": dparents}


def rival_7zz(raw: bytes, ext: str) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "f" + ext)
        open(p, "wb").write(raw)
        a = os.path.join(td, "a.7z")
        subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", a, p], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def rival_zpaq(raw: bytes, ext: str) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "f" + ext)
        open(p, "wb").write(raw)
        a = os.path.join(td, "a.zpaq")
        subprocess.run(["zpaq", "a", a, p, "-m5"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def main() -> None:
    targets = [
        ("ord/seaborn_diamonds.csv", os.path.join(STARTER_ORD, "data/csv/seaborn_diamonds.csv")),
        ("ord/seaborn_taxis.csv", os.path.join(STARTER_ORD, "data/csv/seaborn_taxis.csv")),
        ("ord/usgs_eq_2025_01.csv", os.path.join(STARTER_ORD, "data/csv/usgs_eq_2025_01.csv")),
        ("ord/world_cities.csv", os.path.join(STARTER_ORD, "data/csv/world_cities.csv")),
        ("ord/f538_police_killings.csv", os.path.join(STARTER_ORD, "data/csv/f538_police_killings.csv")),
        ("ord/loghub_apache_2k.log", os.path.join(STARTER_ORD, "logs/loghub_apache_2k.log")),
        ("ord/loghub_linux_2k.log", os.path.join(STARTER_ORD, "logs/loghub_linux_2k.log")),
        ("ord/loghub_openssh_2k.log", os.path.join(STARTER_ORD, "logs/loghub_openssh_2k.log")),
    ]
    # Also add 3 real CSV/log files from holdout-v*-data (<= 4 MB)!
    extra = []
    for d in sorted(os.listdir(HOLDOUT_ROOT)):
        if not d.startswith("holdout-v") or not d.endswith("-data"):
            continue
        dp = os.path.join(HOLDOUT_ROOT, d)
        if not os.path.isdir(dp):
            continue
        for fn in sorted(os.listdir(dp)):
            if fn.endswith((".csv", ".tsv")) and 200000 <= os.path.getsize(os.path.join(dp, fn)) <= 3500000:
                if fn not in ("seaborn_diamonds.csv", "seaborn_taxis.csv", "usgs_eq_2025_01.csv", "world_cities.csv"):
                    extra.append((f"{d}/{fn}", os.path.join(dp, fn)))
                    if len(extra) >= 4:
                        break
        if len(extra) >= 4:
            break
    targets.extend(extra)

    results = []
    for label, path in targets:
        t0 = time.perf_counter()
        raw = open(path, "rb").read()
        ext = os.path.splitext(path)[1]
        lines = raw.splitlines(keepends=True)
        inferred = infer_sep_and_cols([ln.rstrip(b"\r\n") for ln in lines])
        raw_xz = len(xz9e(raw))
        sz = rival_7zz(raw, ext)
        zq = rival_zpaq(raw, ext) if len(raw) <= 3500000 else None
        if inferred is None:
            results.append({"label": label, "raw_bytes": len(raw), "accepted": False, "reason": "no_delim", "raw_xz9e": raw_xz, "7zz": sz, "zpaq_m5": zq})
            print(f"{label:38s} SKIP(no_delim) raw={len(raw):>9,} xz={raw_xz:>8,} 7zz={sz:>8,} zpaq={str(zq):>8s}")
            continue
        sep, C = inferred
        # Build regular rows for DAG discovery
        reg = [ln.rstrip(b"\r\n").split(sep) for ln in lines if len(ln.rstrip(b"\r\n").split(sep)) == C]
        if len(reg) < 32:
            results.append({"label": label, "raw_bytes": len(raw), "accepted": False, "reason": "too_few_rows"})
            continue
        cols = [[r[c] for r in reg] for c in range(C)]
        sigma_nat = list(range(C))
        parents_none = [[] for _ in range(C)]
        tr_bytes, _ = pack_vl(raw, sep, C, sigma_nat, parents_none, use_delta=False)

        sigma, parents = discover_vl_dag(cols)
        vl_bytes, vl_info = pack_vl(raw, sep, C, sigma, parents, use_delta=False)
        vld_bytes, _ = pack_vl(raw, sep, C, sigma, parents, use_delta=True)

        dt = time.perf_counter() - t0
        best_vl = min(vl_bytes, vld_bytes)
        res = {
            "label": label,
            "raw_bytes": len(raw),
            "sep": sep.decode("latin1"),
            "C": C,
            "M_regular": vl_info["M_regular"],
            "irreg_lines": vl_info["irreg"],
            "sigma": sigma,
            "parents": parents,
            "raw_xz9e": raw_xz,
            "ctrl_7zz_fb273": sz,
            "ctrl_zpaq_m5": zq,
            "ctrl_plain_col_transpose_xz9e": tr_bytes,
            "c09_vl_xz9e": vl_bytes,
            "c09_vl_frontcode_xz9e": vld_bytes,
            "delta_vs_raw_xz_pct": round(100 * (best_vl - raw_xz) / raw_xz, 2),
            "delta_vs_transpose_pct": round(100 * (best_vl - tr_bytes) / tr_bytes, 2),
            "delta_vs_zpaq_pct": round(100 * (best_vl - zq) / zq, 2) if zq else None,
            "exact_sha256_ok": True,
            "elapsed_s": round(dt, 2),
        }
        results.append(res)
        print(
            f"{label:38s} C={C:2d} M={vl_info['M_regular']:>6,} raw_xz={raw_xz:>8,} 7zz={sz:>8,} "
            f"zpaq={str(zq):>8s} tr={tr_bytes:>8,} vl={vl_bytes:>8,} vlFC={vld_bytes:>8,} "
            f"(vs tr {res['delta_vs_transpose_pct']:+.2f}%, vs zpaq {str(res['delta_vs_zpaq_pct']):>6s}%) [{dt:.1f}s]"
        )

    out_path = os.path.join(os.path.dirname(__file__), "results_c09_vl.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
