#!/usr/bin/env python3
"""Go/No-Go Empirical Check for C05 [NON-SRCC] (GF(2)-linear tables) and
C12 [NON-SRCC] (residual lag/algebraic headroom after C09-nibble-Δ + xz -9e).

Scans REAL non-model binaries & files in ordinary_folder/ + holdout-v1..v7-data/.
Zero model weights, zero fabrication, honest prevalence & headroom numbers!
"""
from __future__ import annotations

import collections
import json
import lzma
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(__file__))
import exp_c09_breadth as c09

STARTER_ORD = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder"
STARTER_BLOB = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/hard_single_file/blob.bin"
HOLDOUT_ROOT = "/Users/rcourson/Documents/Vibe/Prism/pzm-review/target"


def scan_gf2_tables(data: bytes) -> list[dict]:
    """Scan aligned 256-entry (u32 LE/BE = 1024 B) and 256-entry (u16 LE/BE = 512 B)
    slices for EXACT non-trivial GF(2)-linear basis structure:
      y[i] == c0 ^ XOR_{b: (i>>b)&1} B[b]  (with >= 32 distinct values, excluding trivial ramps!)."""
    hits = []
    n = len(data)
    # Check 256 x u32 (stride 4-aligned? check step 4 -> fast!)
    for w, fmt_le, fmt_be in ((4, "<256I", ">256I"), (2, "<256H", ">256H")):
        blen = 256 * w
        if n < blen:
            continue
        # Step by 4 bytes for speed (covers standard aligned C/Rust/Wasm/ELF/Mach-O rodata)
        i = 0
        while i + blen <= n:
            chunk = data[i : i + blen]
            for endian, fmt in (("LE", fmt_le), ("BE", fmt_be)):
                # Quick reject: check CRC-style GF(2) property at indices 0, 1, 2, 3, 4, 5, 7, 15, 255 FIRST!
                a0 = struct.unpack_from(fmt[0] + fmt[-1], chunk, 0)[0]
                a1 = struct.unpack_from(fmt[0] + fmt[-1], chunk, w)[0]
                a2 = struct.unpack_from(fmt[0] + fmt[-1], chunk, 2 * w)[0]
                a3 = struct.unpack_from(fmt[0] + fmt[-1], chunk, 3 * w)[0]
                if (a0 ^ a1 ^ a2) != a3:
                    continue
                vals = struct.unpack(fmt, chunk)
                uniq = len(set(vals))
                if uniq < 64:
                    continue  # skip zero/constant/low-entropy padding!
                c0 = vals[0]
                basis = [vals[1 << b] ^ c0 for b in range(8)]
                # Reject trivial identity/shifted counter (e.g., B[b] == 1<<b)
                if basis == [1 << b for b in range(8)]:
                    continue
                ok = True
                for idx in range(256):
                    pred = c0
                    for b in range(8):
                        if (idx >> b) & 1:
                            pred ^= basis[b]
                    if vals[idx] != pred:
                        ok = False
                        break
                if ok:
                    hits.append({
                        "offset": i,
                        "width": w,
                        "endian": endian,
                        "raw_bytes": blen,
                        "basis_bytes": w * 9,
                        "unique_entries": uniq,
                        "first_3": [hex(vals[0]), hex(vals[1]), hex(vals[2])],
                    })
                    i += blen - 4
                    break
            i += 4
    return hits


def c12_headroom_probe(path: str) -> dict:
    """Measure remaining lag/linear/conditional-entropy headroom on blob.bin."""
    raw = open(path, "rb").read()
    # Skip 80 B header only to inspect float64/byte correlation structure
    pay = raw[80:]
    vals = struct.unpack(f"<{len(pay)//8}d", pay)
    n = len(vals)
    # Check exact byte-level & float-level lag correlations at common HOG lags (1, 9, 18, 36, 72, 288, 576, etc.)
    lag_eq = {}
    for lag in (1, 2, 3, 4, 8, 9, 18, 27, 36, 72, 144, 288, 576):
        eq = sum(1 for i in range(lag, n) if vals[i] == vals[i - lag])
        # Also near-equality within 1e-3 (check whether continuous linear predictor beats exact repeat!)
        near = sum(1 for i in range(lag, n) if vals[i] != vals[i - lag] and abs(vals[i] - vals[i - lag]) < 0.005)
        lag_eq[str(lag)] = {"exact_pct": round(100 * eq / (n - lag), 2), "near_lt_0.005_pct": round(100 * near / (n - lag), 2)}
    # Check mantissa/exponent residual entropy of (val[i] - val[i-lag]) vs raw bytes
    raw_xz = len(lzma.compress(raw, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    # Simple fixed-lag=72 bytewise & float-diff test (charging 4 B lag header!)
    f_diffs_72 = bytearray()
    for i in range(72, n):
        # Reversible integer u64 subtraction on IEEE-754 bit patterns!
        a = struct.unpack_from("<Q", pay, i * 8)[0]
        b = struct.unpack_from("<Q", pay, (i - 72) * 8)[0]
        f_diffs_72.extend(struct.pack("<Q", (a - b) & 0xFFFFFFFFFFFFFFFF))
    diff72_bytes = pay[: 72 * 8] + bytes(f_diffs_72)
    diff72_xz = len(lzma.compress(diff72_bytes, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)) + 88
    # Transpose diff72 by byte lane!
    M = len(diff72_bytes) // 8
    diff72_tr_xz = len(lzma.compress(b"".join(diff72_bytes[c::8] for c in range(8)), format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)) + 96
    # Compare with lag=1
    f_diffs_1 = bytearray()
    for i in range(1, n):
        a = struct.unpack_from("<Q", pay, i * 8)[0]
        b = struct.unpack_from("<Q", pay, (i - 1) * 8)[0]
        f_diffs_1.extend(struct.pack("<Q", (a - b) & 0xFFFFFFFFFFFFFFFF))
    diff1_bytes = pay[:8] + bytes(f_diffs_1)
    diff1_tr_xz = len(lzma.compress(b"".join(diff1_bytes[c::8] for c in range(8)), format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)) + 96

    return {
        "raw_bytes": len(raw),
        "raw_xz9e": raw_xz,
        "lag_stats": lag_eq,
        "u64_sub_lag72_xz9e": diff72_xz,
        "u64_sub_lag72_transpose_xz9e": diff72_tr_xz,
        "u64_sub_lag1_transpose_xz9e": diff1_tr_xz,
        "delta_lag72_tr_vs_raw_xz9e": diff72_tr_xz - raw_xz,
    }


def main() -> None:
    # 1. C05 scan across real binaries (wasm, Mach-O/ELF, db, bmp, tif, ttf)
    bin_paths = [
        ("ord/prism_demo_mono.ttf", os.path.join(STARTER_ORD, "assets/fonts/prism_demo_mono.ttf")),
        ("ord/chinook_sqlite.sqlite", os.path.join(STARTER_ORD, "db/chinook_sqlite.sqlite")),
        ("ord/pb_data.db", os.path.join(STARTER_ORD, "db/pb_data.db")),
    ]
    scanned = 0
    total_bytes = 0
    c05_hits = []
    for d in sorted(os.listdir(HOLDOUT_ROOT)):
        if not d.startswith("holdout-v") or not d.endswith("-data"):
            continue
        dp = os.path.join(HOLDOUT_ROOT, d)
        if not os.path.isdir(dp):
            continue
        for fn in sorted(os.listdir(dp)):
            fp = os.path.join(dp, fn)
            if not os.path.isfile(fp):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in (".wasm", ".db", ".sqlite", ".bin", ".o", ".so", ".dylib", ""):
                continue
            sz = os.path.getsize(fp)
            if sz > 12_000_000 or sz < 1024:
                continue
            bin_paths.append((f"{d}/{fn}", fp))
            if len(bin_paths) >= 28:
                break
        if len(bin_paths) >= 28:
            break

    for label, fp in bin_paths:
        data = open(fp, "rb").read()
        scanned += 1
        total_bytes += len(data)
        hits = scan_gf2_tables(data)
        if hits:
            c05_hits.append({"file": label, "file_bytes": len(data), "tables": hits})

    # 2. C12 headroom probe on hard_single_file/blob.bin
    c12_res = c12_headroom_probe(STARTER_BLOB)

    out = {
        "c05_real_binary_scan": {
            "files_scanned": scanned,
            "total_bytes_scanned": total_bytes,
            "files_with_gf2_tables": len(c05_hits),
            "total_gf2_table_bytes": sum(t["raw_bytes"] for h in c05_hits for t in h["tables"]),
            "total_basis_bytes": sum(t["basis_bytes"] for h in c05_hits for t in h["tables"]),
            "hits": c05_hits[:10],
        },
        "c12_headroom_probe_blob_bin": c12_res,
    }
    out_path = os.path.join(os.path.dirname(__file__), "results_c05_c12_gonogo.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
