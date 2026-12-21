#!/usr/bin/env python3
"""Explicitly Labeled Research Oracle (#251 — NOT a valid compressor!).

Measures exact hindsight entropy decomposition across representative dev targets
to quantify WHERE slow symmetric predictors (ZPAQ / PAQ8PX / cmix / cm_max) beat
fast asymmetric decoders (7zz LZMA2 / Zstd / static o1-tANS):
  1. Static o0 / o1 / o2 / o3 conditional entropy (hindsight lower bound + rough
     charged table cost so we see REAL distillable headroom!)
  2. Top-8 single-byte-lag mutual information MI(X_t; X_{t-L}) for L in [1..128]
     + pos_mod_m lane entropy gain (m in {2,4,8,16})
  3. Greedy-LZ77 (window=64KB/1MB, min_match=4) match coverage & literal entropy:
     H0(lit), H1(lit), H2(lit), H3(lit), and H1(lit | mismatch_eq_prev_dist!)
  4. Fast-decoder baselines: zstd -19, xz -9e, 7zz -mx=9 -md=64m -mfb=273 (size + enc/dec ms).

NOTE: All H_k values are explicitly ORACLE DIAGNOSTICS (not serialized archives).
"""
from __future__ import annotations

import collections
import json
import math
import os
import subprocess
import tempfile
import time

ST = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1"
TARGETS = [
    ("hard_binary_blob", os.path.join(ST, "hard_single_file/blob.bin")),
    ("js_echarts_1m", os.path.join(ST, "ordinary_folder/src/js/echarts.min.js")),
    ("html_sqlite_select", os.path.join(ST, "ordinary_folder/docs/sqlite_lang_select.html")),
    ("csv_diamonds", os.path.join(ST, "ordinary_folder/data/csv/seaborn_diamonds.csv")),
    ("json_k8s_swagger", os.path.join(ST, "ordinary_folder/data/json/k8s_v131_swagger.json")),
    ("log_openssh", os.path.join(ST, "ordinary_folder/logs/loghub_openssh_2k.log")),
]


def _entropy_counts(counts: collections.Counter, total: int) -> float:
    if total <= 0:
        return 0.0
    inv = 1.0 / total
    h = 0.0
    for c in counts.values():
        p = c * inv
        h -= p * math.log2(p)
    return h


def h0_bytes(data: bytes) -> float:
    return _entropy_counts(collections.Counter(data), len(data)) * len(data) / 8.0


def hk_oracle_bytes(data: bytes, k: int, max_ctx: int = 200_000) -> dict:
    """Exact empirical H(X_t | X_{t-k..t-1}) in bytes (ORACLE, plus rough sparse-table MDL cost!)."""
    n = len(data)
    if n <= k:
        return {"oracle_B": 0, "n_ctx": 0, "n_active_pairs": 0, "rough_table_B": 0}
    # Use integer rolling key for speed
    ctx_cnt: dict[int, list[int] | dict[int, int]] = {}
    ctx_tot = collections.Counter()
    mask = (1 << (8 * k)) - 1
    key = 0
    for i in range(k):
        key = ((key << 8) | data[i]) & mask
    n_pairs = 0
    for i in range(k, n):
        b = data[i]
        d = ctx_cnt.get(key)
        if d is None:
            ctx_cnt[key] = {b: 1}
            n_pairs += 1
        else:
            prev = d.get(b, 0)
            if prev == 0:
                n_pairs += 1
            d[b] = prev + 1
        ctx_tot[key] += 1
        key = ((key << 8) | b) & mask
    bits = 0.0
    for ky, d in ctx_cnt.items():
        tot = ctx_tot[ky]
        lt = math.log2(tot)
        for c in d.values():
            bits += c * (lt - math.log2(c))
    # Rough sparse distribution cost (~1.5 B/pair + 2 B/ctx) — purely diagnostic!
    rough_tbl = int(1.5 * n_pairs + 2 * len(ctx_cnt))
    return {
        "oracle_B": int(round(bits / 8.0)),
        "bpb": round(bits / max(1, n - k), 4),
        "n_ctx": len(ctx_cnt),
        "n_active_pairs": n_pairs,
        "rough_table_B": rough_tbl,
        "rough_charged_B": int(round(bits / 8.0)) + rough_tbl,
    }


def lag_mi_scan(data: bytes, max_lag: int = 128) -> dict:
    """Measure MI(X_t; X_{t-lag}) / 8 in bytes saved over H0 (sampled up to 256 KB for speed)."""
    s = data[: min(len(data), 262_144)]
    n = len(s)
    h0 = h0_bytes(s) * 8.0 / n
    best = []
    # Check lags 1..32, plus multiples of 4/8/9/12/16 up to max_lag (and exact 72 for stride tests)
    lags = list(range(1, 33)) + sorted(set(range(36, max_lag + 1, 4)) | {48, 64, 72, 80, 96, 128})
    lags = [L for L in lags if L <= max_lag and L < n]
    for L in lags:
        # Pair histogram via packed 16-bit int
        c = collections.Counter((s[i - L] << 8) | s[i] for i in range(L, n))
        tot = n - L
        h_joint = _entropy_counts(c, tot)
        # H(X_t | X_{t-L}) = H(joint) - H(X_{t-L}) ~= H(joint) - h0
        gain_bpb = h0 - (h_joint - h0)
        best.append((round(gain_bpb, 4), L))
    best.sort(reverse=True)
    # Check pos_mod_m gain
    mod_gains = {}
    for m in (2, 4, 8, 16):
        bits = 0.0
        for r in range(m):
            sub = s[r::m]
            bits += h0_bytes(sub) * 8.0
        mod_gains[str(m)] = round(h0 - bits / n, 4)
    return {
        "top8_lags_bpb_gain": [{"lag": L, "gain_bpb": g} for g, L in best[:8]],
        "pos_mod_gain_bpb": mod_gains,
    }


def lz_lit_oracle(data: bytes, max_len: int = 1_048_576) -> dict:
    """Fast hash-chain LZ77 parse (min_match=4, max_match=258, window=1MB) to separate
    EXACT COPY bytes from LITERAL bytes and measure literal entropy gap H1 -> H2 -> H3
    and match-mismatch prediction byte X_{t - last_dist}!"""
    s = data[: max_len]
    n = len(s)
    ht: dict[bytes, int] = {}
    lits = bytearray()
    lit_prev1 = bytearray()
    lit_prev2 = bytearray()
    lit_prev3 = bytearray()
    lit_mismatch = bytearray()
    lit_pos_after_match = 0
    n_matches = 0
    matched_bytes = 0
    last_dist = 0
    pos = 0
    while pos < n:
        best_l = 0
        best_d = 0
        if pos + 4 <= n:
            k = s[pos : pos + 4]
            cand = ht.get(k, -1)
            ht[k] = pos
            if cand >= 0 and pos - cand <= 1_048_576:
                d = pos - cand
                lim = min(258, n - pos)
                l = 4
                while l < lim and s[cand + l] == s[pos + l]:
                    l += 1
                best_l = l
                best_d = d
        if best_l >= 4:
            n_matches += 1
            matched_bytes += best_l
            last_dist = best_d
            # Index a few interior positions for decent match rate
            step = 1 if best_l <= 16 else 4
            for j in range(1, best_l, step):
                if pos + j + 4 <= n:
                    ht[s[pos + j : pos + j + 4]] = pos + j
            pos += best_l
        else:
            b = s[pos]
            lits.append(b)
            lit_prev1.append(s[pos - 1] if pos >= 1 else 0)
            lit_prev2.append(s[pos - 2] if pos >= 2 else 0)
            lit_prev3.append(s[pos - 3] if pos >= 3 else 0)
            lit_mismatch.append(s[pos - last_dist] if (last_dist > 0 and pos >= last_dist) else 0)
            pos += 1
    nl = len(lits)
    if nl == 0:
        return {"n": n, "n_lits": 0, "matched_pct": 100.0}

    def cond_bytes(ctx_iter) -> int:
        cnt = collections.defaultdict(lambda: collections.Counter())
        tot = collections.Counter()
        for ctx, b in zip(ctx_iter, lits):
            cnt[ctx][b] += 1
            tot[ctx] += 1
        bits = 0.0
        for ky, d in cnt.items():
            t = tot[ky]
            lt = math.log2(t)
            for c in d.values():
                bits += c * (lt - math.log2(c))
        return int(round(bits / 8.0))

    h0_l = int(round(h0_bytes(bytes(lits))))
    h1_l = cond_bytes(lit_prev1)
    h2_l = cond_bytes(((lit_prev2[i] << 8) | lit_prev1[i]) for i in range(nl))
    h3_l = cond_bytes(((lit_prev3[i] << 16) | (lit_prev2[i] << 8) | lit_prev1[i]) for i in range(nl))
    # Mismatch-conditioned: (prev1, mismatch_byte) and exact match-to-mismatch rate
    h1_mm_eq = sum(1 for i in range(nl) if lits[i] == lit_mismatch[i])
    h1_mm = cond_bytes(((lit_prev1[i] << 8) | lit_mismatch[i]) for i in range(nl))
    return {
        "scanned_B": n,
        "n_matches": n_matches,
        "matched_pct": round(100.0 * matched_bytes / n, 2),
        "n_lits": nl,
        "lit_H0_B": h0_l,
        "lit_H1_B": h1_l,
        "lit_H2_B": h2_l,
        "lit_H3_B": h3_l,
        "lit_H1_plus_mm_B": h1_mm,
        "lit_mm_exact_pct": round(100.0 * h1_mm_eq / nl, 2),
        "gap_H1_to_H3_B": h1_l - h3_l,
        "gap_H1_to_H1mm_B": h1_l - h1_mm,
    }


def bench_ref_tools(path: str) -> dict:
    res = {}
    with tempfile.TemporaryDirectory() as td:
        # 7zz tuned
        ap = os.path.join(td, "a.7z")
        t0 = time.perf_counter()
        subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", ap, path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        enc7 = time.perf_counter() - t0
        out_d = os.path.join(td, "o7")
        os.makedirs(out_d)
        t0 = time.perf_counter()
        subprocess.run(["7zz", "x", "-y", f"-o{out_d}", ap], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dec7 = time.perf_counter() - t0
        res["7zz_fb273_B"] = os.path.getsize(ap)
        res["7zz_enc_ms"] = round(enc7 * 1000, 1)
        res["7zz_dec_ms"] = round(dec7 * 1000, 1)
        # zstd -19 if present
        zp = os.path.join(td, "a.zst")
        if subprocess.run(["which", "zstd"], stdout=subprocess.DEVNULL).returncode == 0:
            t0 = time.perf_counter()
            subprocess.run(["zstd", "-19", "-q", "-o", zp, path], check=True)
            encz = time.perf_counter() - t0
            zo = os.path.join(td, "oz.bin")
            t0 = time.perf_counter()
            subprocess.run(["zstd", "-d", "-q", "-o", zo, zp], check=True)
            decz = time.perf_counter() - t0
            res["zstd19_B"] = os.path.getsize(zp)
            res["zstd19_enc_ms"] = round(encz * 1000, 1)
            res["zstd19_dec_ms"] = round(decz * 1000, 1)
    return res


def main() -> None:
    out = []
    for label, path in TARGETS:
        if not os.path.exists(path):
            print(f"SKIP {label}: missing {path}")
            continue
        data = open(path, "rb").read()
        refs = bench_ref_tools(path)
        s = data[: min(len(data), 1_048_576)]
        row = {
            "label": label,
            "file": os.path.basename(path),
            "bytes": len(data),
            "oracle_prefix_B": len(s),
            "H0_prefix_B": int(round(h0_bytes(s))),
            "H1": hk_oracle_bytes(s, 1),
            "H2": hk_oracle_bytes(s, 2),
            "H3": hk_oracle_bytes(s, 3),
            "lag_mi": lag_mi_scan(data),
            "lz_lit": lz_lit_oracle(data),
            "refs": refs,
        }
        out.append(row)
        lz = row["lz_lit"]
        print(
            f"{label:20s} raw={len(data):9,d} | 7zz={refs['7zz_fb273_B']:9,d} ({refs['7zz_dec_ms']:5.1f}ms) "
            f"| zst19={refs.get('zstd19_B',0):9,d} ({refs.get('zstd19_dec_ms',0):4.1f}ms) "
            f"| match={lz['matched_pct']:5.1f}% lits={lz['n_lits']:7,d} "
            f"| H1->H3={lz['gap_H1_to_H3_B']:+7,d}B H1->mm={lz['gap_H1_to_H1mm_B']:+7,d}B "
            f"| topLag=({row['lag_mi']['top8_lags_bpb_gain'][0]['lag']},{row['lag_mi']['top8_lags_bpb_gain'][0]['gain_bpb']}) "
            f"mod8={row['lag_mi']['pos_mod_gain_bpb']['8']}"
        )
    op = os.path.join(os.path.dirname(__file__), "results_asym_oracle.json")
    json.dump(out, open(op, "w"), indent=2)
    print(f"Saved {op}")


if __name__ == "__main__":
    main()
