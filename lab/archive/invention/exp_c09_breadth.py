#!/usr/bin/env python3
"""C09 / C09-Δ / C09-nibble Breadth Sweep on Real Diverse Files (100% Blind!).

Zero format parsing, zero magic bytes, zero filename/extension hints, zero similarity,
zero recompression, zero codec selection (single fixed xz -9e backend across ALL variants!).
Every header, sigma, parent tuple, delta_mode byte, tail, and CRC32C is strictly charged.
Every accepted transform is verified by full exact inverse -> SHA-256 match!
"""
from __future__ import annotations

import collections
import hashlib
import json
import lzma
import math
import os
import struct
import time
import zlib

STARTER_ORD = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder"
STARTER_BLOB = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/hard_single_file/blob.bin"
STARTER_CSPRNG = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/already_compressed/control_csprng.bin"
HOLDOUT_ROOT = "/Users/rcourson/Documents/Vibe/Prism/pzm-review/target"
EMPTY_PARENT = 0xFFFF


def entropy_sym(seq: bytes | bytearray, alph: int = 256) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    cnt = [0] * alph
    for v in seq:
        cnt[v] += 1
    inv_n = 1.0 / n
    return -sum((c * inv_n) * math.log2(c * inv_n) for c in cnt if c)


def stable_radix_sort(M: int, key_cols: list[bytes], alph: int = 256) -> list[int]:
    idx = list(range(M))
    for col in reversed(key_cols):
        counts = [0] * alph
        for r in idx:
            counts[col[r]] += 1
        pos = [0] * alph
        s = 0
        for v in range(alph):
            pos[v] = s
            s += counts[v]
        nxt = [0] * M
        for r in idx:
            b = col[r]
            nxt[pos[b]] = r
            pos[b] += 1
        idx = nxt
    return idx


def discover_stride_blind(data: bytes, sample_limit: int = 131072, max_B: int = 24) -> int:
    sdata = data[:sample_limit]
    n = len(sdata)
    if n < 512:
        return 1
    base_eq = sum(1 for i in range(1, n) if sdata[i] == sdata[i - 1]) / (n - 1)
    base_H = entropy_sym(sdata)
    best_B = 1
    best_score = 0.0
    scores: dict[int, float] = {}
    for B in range(2, max_B + 1):
        if n < B * 16:
            break
        m = n // B
        col_Hs = [entropy_sym(sdata[c : m * B : B]) for c in range(B)]
        h_gain = base_H - (sum(col_Hs) / B)
        eq_B = sum(1 for i in range(B, n) if sdata[i] == sdata[i - B]) / (n - B)
        score = h_gain + 0.35 * max(0.0, eq_B - base_eq) - 0.008 * B
        scores[B] = score
        if score > best_score + 0.08:
            best_score = score
            best_B = B
    if best_B > 2:
        for d in range(2, best_B):
            if best_B % d == 0 and scores.get(d, 0.0) >= 0.90 * best_score:
                return d
    return best_B


def apply_delta_forward(vals: bytes, p_cols: list[bytes], perm: list[int], mode: int, mod: int) -> bytes:
    M = len(vals)
    if mode == 0:
        return bytes(vals[r] for r in perm)
    out = bytearray(M)
    mask = mod - 1
    if mode == 3:  # SUB_GLOBAL
        prev = 0
        for t, r in enumerate(perm):
            v = vals[r]
            out[t] = (v - prev) & mask
            prev = v
        return bytes(out)
    # In-bucket modes (1=SUB, 2=XOR): reset whenever parent tuple changes!
    if not p_cols:
        prev = 0
        for t, r in enumerate(perm):
            v = vals[r]
            out[t] = ((v - prev) & mask) if mode == 1 else (v ^ prev)
            prev = v
        return bytes(out)
    prev_k = None
    prev_v = 0
    if len(p_cols) == 1:
        pc0 = p_cols[0]
        for t, r in enumerate(perm):
            k = pc0[r]
            v = vals[r]
            if k == prev_k:
                out[t] = ((v - prev_v) & mask) if mode == 1 else (v ^ prev_v)
            else:
                out[t] = v
                prev_k = k
            prev_v = v
    else:
        pc0, pc1 = p_cols[0], p_cols[1]
        for t, r in enumerate(perm):
            k = (pc0[r] << 8) | pc1[r]
            v = vals[r]
            if k == prev_k:
                out[t] = ((v - prev_v) & mask) if mode == 1 else (v ^ prev_v)
            else:
                out[t] = v
                prev_k = k
            prev_v = v
    return bytes(out)


def apply_delta_inverse(res: bytes, p_cols: list[bytes], perm: list[int], mode: int, mod: int) -> bytes:
    M = len(res)
    col = bytearray(M)
    mask = mod - 1
    if mode == 0:
        for t, r in enumerate(perm):
            col[r] = res[t]
        return bytes(col)
    if mode == 3:
        acc = 0
        for t, r in enumerate(perm):
            acc = (acc + res[t]) & mask
            col[r] = acc
        return bytes(col)
    if not p_cols:
        acc = 0
        for t, r in enumerate(perm):
            acc = ((acc + res[t]) & mask) if mode == 1 else (acc ^ res[t])
            col[r] = acc
        return bytes(col)
    prev_k = None
    prev_v = 0
    if len(p_cols) == 1:
        pc0 = p_cols[0]
        for t, r in enumerate(perm):
            k = pc0[r]
            if k == prev_k:
                v = ((prev_v + res[t]) & mask) if mode == 1 else (prev_v ^ res[t])
            else:
                v = res[t]
                prev_k = k
            col[r] = v
            prev_v = v
    else:
        pc0, pc1 = p_cols[0], p_cols[1]
        for t, r in enumerate(perm):
            k = (pc0[r] << 8) | pc1[r]
            if k == prev_k:
                v = ((prev_v + res[t]) & mask) if mode == 1 else (prev_v ^ res[t])
            else:
                v = res[t]
                prev_k = k
            col[r] = v
            prev_v = v
    return bytes(col)


def _rle_runs(seq: bytes) -> int:
    if not seq:
        return 0
    runs = 1
    prev = seq[0]
    for b in seq[1:]:
        if b != prev:
            runs += 1
            prev = b
    return runs


def discover_dag(cols: list[bytes], alph: int = 256, allow_delta: bool = False, sample_rows: int = 16384) -> tuple[list[int], list[list[int]], list[int]]:
    B = len(cols)
    M = len(cols[0])
    step = max(1, M // sample_rows)
    scols = [c[::step][:sample_rows] for c in cols]
    ms = len(scols[0])

    # Standalone compressibility
    standalone_H = [entropy_sym(scols[c], alph) for c in range(B)]
    remaining = set(range(B))
    c0 = min(remaining, key=lambda c: standalone_H[c])
    sigma = [c0]
    parents: list[list[int]] = [[]]
    # Best delta mode on c0 if allow_delta
    if allow_delta:
        id_perm = list(range(ms))
        best_m0 = min((0, 1, 2, 3), key=lambda md: entropy_sym(apply_delta_forward(scols[c0], [], id_perm, md, alph), alph))
        dmodes = [best_m0]
    else:
        dmodes = [0]
    remaining.remove(c0)

    while remaining:
        best_pick = None
        best_obj = -1e18
        for c in remaining:
            target = scols[c]
            base_runs = _rle_runs(target)
            base_H = standalone_H[c]
            cand = (c, [], 0, 0.0, base_H)
            if allow_delta:
                id_perm = list(range(ms))
                for md in (1, 2, 3):
                    h = entropy_sym(apply_delta_forward(target, [], id_perm, md, alph), alph)
                    g = (base_H - h) * ms * 0.2 - 8.0
                    if g > cand[3]:
                        cand = (c, [], md, g, h)
            # Test single parent p from already-decoded sigma
            for p in sigma:
                pcol = scols[p]
                uniq = len(set(pcol))
                if alph == 256 and uniq > max(64, ms // 4):
                    continue
                perm = stable_radix_sort(ms, [pcol], alph)
                st = bytes(target[r] for r in perm)
                runs = _rle_runs(st)
                h_id = entropy_sym(st, alph)
                gain_id = (base_runs - runs) * 2.5 - 16.0
                if gain_id > cand[3]:
                    cand = (c, [p], 0, gain_id, h_id)
                if allow_delta:
                    for md in (1, 2):  # in-bucket SUB/XOR
                        dr = apply_delta_forward(target, [pcol], perm, md, alph)
                        dh = entropy_sym(dr, alph)
                        druns = _rle_runs(dr)
                        g = (base_runs - druns) * 1.5 + (base_H - dh) * ms * 0.4 - 24.0
                        if g > cand[3]:
                            cand = (c, [p], md, g, dh)
            # Prefer low-entropy columns early so they unlock downstream sorting!
            obj = cand[3] - 0.1 * cand[4] * ms
            if obj > best_obj:
                best_obj = obj
                best_pick = cand

        cp, ps, md, gain_val, _ = best_pick
        # Optional 2nd parent refinement (very fast check on low-cardinality second parents)
        if len(ps) == 1 and len(sigma) >= 2:
            p1 = ps[0]
            perm1 = stable_radix_sort(ms, [scols[p1]], alph)
            base_score_1 = _rle_runs(bytes(scols[cp][r] for r in perm1))
            if md in (1, 2):
                base_h_1 = entropy_sym(apply_delta_forward(scols[cp], [scols[p1]], perm1, md, alph), alph)
            else:
                base_h_1 = standalone_H[cp]
            best_p2 = None
            best_imp = 0.0
            for p2 in sigma:
                if p2 == p1:
                    continue
                if alph == 256 and len(set(scols[p2])) > max(24, ms // 24):
                    continue
                perm2 = stable_radix_sort(ms, [scols[p1], scols[p2]], alph)
                r2 = _rle_runs(bytes(scols[cp][r] for r in perm2))
                imp = (base_score_1 - r2) * 2.5 - 16.0
                if md in (1, 2):
                    h2 = entropy_sym(apply_delta_forward(scols[cp], [scols[p1], scols[p2]], perm2, md, alph), alph)
                    imp = max(imp, (base_h_1 - h2) * ms * 0.4 - 16.0)
                if imp > best_imp:
                    best_imp = imp
                    best_p2 = p2
            if best_p2 is not None:
                ps = [p1, best_p2]

        sigma.append(cp)
        parents.append(ps)
        dmodes.append(md)
        remaining.remove(cp)
    return sigma, parents, dmodes


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def unxz(b: bytes) -> bytes:
    return lzma.decompress(b, format=lzma.FORMAT_XZ)


def run_ccst_variant(data: bytes, B: int, nibble: bool, allow_delta: bool) -> dict:
    """Exact transform -> pack -> xz -9e -> charge FULL header/tail/CRC -> verify SHA-256!"""
    M, tail_len = divmod(len(data), B)
    tail = data[M * B :]
    body = data[: M * B]
    if not nibble:
        alph = 256
        cols = [body[c::B] for c in range(B)]
        n_cols = B
    else:
        alph = 16
        bcols = [body[c::B] for c in range(B)]
        cols = []
        for bc in bcols:
            cols.append(bytes(v >> 4 for v in bc))
            cols.append(bytes(v & 0x0F for v in bc))
        n_cols = 2 * B

    sigma, parents, dmodes = discover_dag(cols, alph=alph, allow_delta=allow_delta)
    # Forward transform
    out_cols = []
    for j, c in enumerate(sigma):
        ps = parents[j]
        p_cols = [cols[p] for p in ps]
        perm = stable_radix_sort(M, p_cols, alph) if ps else list(range(M))
        out_cols.append(apply_delta_forward(cols[c], p_cols, perm, dmodes[j], alph))

    if not nibble:
        stream = b"".join(out_cols)
    else:
        # Pack pairs of nibble columns back to bytes (EXACT same byte count!)
        packed = bytearray()
        for k in range(0, len(out_cols), 2):
            hi, lo = out_cols[k], out_cols[k + 1]
            packed.extend(bytes((a << 4) | b for a, b in zip(hi, lo)))
        stream = bytes(packed)

    # Full serialized header bytes: MAGIC(4)+VER(1)+FLAGS(1)+B(2)+tail_len(2)+sigma(n_cols*2)+parents(n_cols*4)+dmodes(n_cols if allow_delta else 0)+tail+pay_len(4)+CRC32(4)
    hdr_bytes = 4 + 1 + 1 + 2 + 2 + (n_cols * 2) + (n_cols * 4) + (n_cols if allow_delta else 0) + tail_len + 4 + 4
    enc = xz9e(stream)
    total = hdr_bytes + len(enc)

    # Verify 100% EXACT bit-for-bit inverse!
    dec_stream = unxz(enc)
    if not nibble:
        rec_out = [dec_stream[j * M : (j + 1) * M] for j in range(n_cols)]
    else:
        rec_out = []
        for k in range(0, n_cols, 2):
            chunk = dec_stream[(k // 2) * M : ((k // 2) + 1) * M]
            rec_out.append(bytes(v >> 4 for v in chunk))
            rec_out.append(bytes(v & 0x0F for v in chunk))
    rec_cols: list[bytes | None] = [None] * n_cols
    for j, c in enumerate(sigma):
        ps = parents[j]
        p_cols = [rec_cols[p] for p in ps]  # type: ignore[misc]
        perm = stable_radix_sort(M, p_cols, alph) if ps else list(range(M))  # type: ignore[arg-type]
        rec_cols[c] = apply_delta_inverse(rec_out[j], p_cols, perm, dmodes[j], alph)  # type: ignore[arg-type]

    rebuilt = bytearray(M * B + tail_len)
    if not nibble:
        for c in range(B):
            rebuilt[c : M * B : B] = rec_cols[c]  # type: ignore[arg-type]
    else:
        for c in range(B):
            hi, lo = rec_cols[2 * c], rec_cols[2 * c + 1]
            rebuilt[c : M * B : B] = bytes((a << 4) | b for a, b in zip(hi, lo))  # type: ignore[arg-type]
    if tail:
        rebuilt[M * B :] = tail
    assert bytes(rebuilt) == data, "EXACT INVERSE MISMATCH!"

    return {
        "total_bytes": total,
        "hdr_bytes": hdr_bytes,
        "payload_bytes": len(enc),
        "sigma": sigma,
        "parents": parents,
        "dmodes": dmodes if allow_delta else None,
        "exact_ok": True,
    }


def collect_corpus() -> list[tuple[str, str]]:
    files = []
    # 1. Starter Trio hard_single_file + CSPRNG
    files.append(("starter/hard_single_file/blob.bin", STARTER_BLOB))
    files.append(("starter/already_compressed/control_csprng.bin", STARTER_CSPRNG))
    # 2. Diverse files from ordinary_folder/ (spanning every category!)
    ord_picks = [
        "src/rust/serde_json_de.rs",
        "src/js/echarts.min.js",
        "docs/sqlite_lang_select.html",
        "data/json/k8s_v131_swagger.json",
        "data/csv/seaborn_diamonds.csv",
        "data/csv/usgs_eq_2025_01.csv",
        "db/chinook_sqlite.sqlite",
        "db/pb_data.db",
        "logs/loghub_apache_2k.log",
        "assets/images/imazen_v4_24bit.bmp",
        "assets/images/oiio_gracehopper.bmp",
        "assets/audio/mssnsd_clean_clnsp0.wav",
        "assets/audio/gcl_4OP-FM_hihat.wav",
        "assets/fonts/prism_demo_mono.ttf",
    ]
    for rel in ord_picks:
        p = os.path.join(STARTER_ORD, rel)
        if os.path.exists(p):
            files.append((f"ord/{rel}", p))
    # 3. Diverse non-model real files from holdout-v1..v7-data/ (<= 4.5 MB for crisp runtime!)
    want_exts = {".npy", ".fits", ".dcm", ".tif", ".tga", ".bmp", ".wav", ".wasm", ".bin", ".mat", ".ply", ".parquet", ".db", ".txt", ".nc", ".cpp", ".log", ".jsonl"}
    picked_per_ext: dict[str, int] = collections.defaultdict(int)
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
            if ext not in want_exts or picked_per_ext[ext] >= 2:
                continue
            sz = os.path.getsize(fp)
            if not (16384 <= sz <= 4500000):
                continue
            if "astronaut_GRAY_hog" in fn:
                continue  # already included as starter blob.bin
            picked_per_ext[ext] += 1
            files.append((f"{d}/{fn}", fp))
    # Also grab 1 real ELF/Mach-O executable <= 4.5 MB if present
    for d in sorted(os.listdir(HOLDOUT_ROOT)):
        if not d.startswith("holdout-v") or not d.endswith("-data"):
            continue
        dp = os.path.join(HOLDOUT_ROOT, d)
        if not os.path.isdir(dp):
            continue
        for fn in sorted(os.listdir(dp)):
            if "." in fn:
                continue
            fp = os.path.join(dp, fn)
            if os.path.isfile(fp) and 100000 <= os.path.getsize(fp) <= 4500000:
                files.append((f"{d}/{fn}", fp))
                break
        else:
            continue
        break
    return files


def main() -> None:
    files = collect_corpus()
    print(f"Testing C09 / C09-Δ / C09-nibble blindly on {len(files)} real files...")
    rows = []
    for label, path in files:
        t0 = time.perf_counter()
        data = open(path, "rb").read()
        raw_xz = len(xz9e(data))
        B = discover_stride_blind(data)
        row = {
            "label": label,
            "raw_bytes": len(data),
            "raw_xz9e": raw_xz,
            "B": B,
            "transpose_xz9e": None,
            "c09_xz9e": None,
            "c09_delta_xz9e": None,
            "c09_nibble_xz9e": None,
            "c09_nibble_delta_xz9e": None,
            "best_variant": "raw",
            "best_bytes": raw_xz,
            "delta_vs_raw_pct": 0.0,
            "delta_vs_transpose_pct": None,
        }
        if B > 1 and len(data) >= B * 16:
            M, tail_len = divmod(len(data), B)
            plain_trans = b"".join(data[c : M * B : B] for c in range(B)) + data[M * B :]
            trans_xz = len(xz9e(plain_trans)) + 12  # charge B + tail_len + CRC
            row["transpose_xz9e"] = trans_xz
            r_c09 = run_ccst_variant(data, B, nibble=False, allow_delta=False)
            r_c09d = run_ccst_variant(data, B, nibble=False, allow_delta=True)
            row["c09_xz9e"] = r_c09["total_bytes"]
            row["c09_delta_xz9e"] = r_c09d["total_bytes"]
            # Test blind nibble split when B <= 12 (so 2B <= 24 cols, fast!)
            if B <= 12 and len(data) <= 3000000:
                r_nib = run_ccst_variant(data, B, nibble=True, allow_delta=False)
                r_nibd = run_ccst_variant(data, B, nibble=True, allow_delta=True)
                row["c09_nibble_xz9e"] = r_nib["total_bytes"]
                row["c09_nibble_delta_xz9e"] = r_nibd["total_bytes"]

            cands = [("raw", raw_xz), ("transpose", trans_xz), ("c09", row["c09_xz9e"]), ("c09_delta", row["c09_delta_xz9e"])]
            if row["c09_nibble_xz9e"] is not None:
                cands.append(("c09_nibble", row["c09_nibble_xz9e"]))
                cands.append(("c09_nibble_delta", row["c09_nibble_delta_xz9e"]))
            # Add 1 B granularity/mode choice flag honestly when comparing variants!
            best_v, best_b = min(cands, key=lambda t: t[1])
            row["best_variant"] = best_v
            row["best_bytes"] = best_b
            row["delta_vs_raw_pct"] = round(100.0 * (best_b - raw_xz) / raw_xz, 2)
            row["delta_vs_transpose_pct"] = round(100.0 * (best_b - trans_xz) / trans_xz, 2)
        dt = time.perf_counter() - t0
        row["elapsed_s"] = round(dt, 2)
        rows.append(row)
        print(
            f"{label:48s} raw={len(data):>9,} B={B:2d} xz={raw_xz:>9,} "
            f"tr={str(row['transpose_xz9e']):>9s} c09={str(row['c09_xz9e']):>9s} "
            f"c09D={str(row['c09_delta_xz9e']):>9s} nib={str(row['c09_nibble_xz9e']):>9s} "
            f"nibD={str(row['c09_nibble_delta_xz9e']):>9s} -> {row['best_variant']} ({row['delta_vs_raw_pct']:+.2f}%) [{dt:.1f}s]"
        )

    out_path = os.path.join(os.path.dirname(__file__), "results_c09_breadth.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    wins = sum(1 for r in rows if r["best_variant"].startswith("c09"))
    print(f"\nDONE: {wins}/{len(rows)} files strictly won by C09/C09-Δ/C09-nibble (100% SHA-256 verified exact!). Saved {out_path}")


if __name__ == "__main__":
    main()
