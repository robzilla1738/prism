#!/usr/bin/env python3
"""C03 v2 (#219): Cost-Based / Distance-Aware Lazy-Match Simulator
(discovered from sheet9.xml: tok#477/479/485/487/490/492 ALL deferred (44,808) -> (44,83)!)

Tests whether adding clean-room distance/cost-aware lazy matching inside theta:
  - collapses the 25,347 tag==2 misses on the 100 real ZIP/OOXML streams
  - beats official precomp 0.4.7 (preflate v0.3.5) + 7zz-fb273 (54,241 B)
  - measures exact ablation of C03's pooled theta* + persistent RC + C09(fallback)
    vs the EXACT SAME simulator with per-stream theta_i + solid xz-9e / 7zz-fb273
    (both % of ReplayResiduals and % of total compressed streams!)
"""
from __future__ import annotations

import collections
import json
import lzma
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c09_breadth as c09
import exp_c03_full_ac as ac

# theta = (lazy_rule, good_len, max_lazy, nice_len, max_chain, too_far, skip_ins, tie_mode)
# lazy_rule:
#   0 = standard zlib len-only (nxt.len > cur.len)
#   1 = dist-aware lazy (nxt.len > cur.len OR (nxt.len == cur.len and nxt.dist*2 < cur.dist) OR (nxt.len == cur.len-1 and nxt.dist*4 < cur.dist))
#   2 = zlib-ng / bit-cost lazy (approx bit gain of nxt vs cur using dist extra bits + len!)
#   3 = aggressive dist-saving lazy (nxt.len >= cur.len - 1 and nxt.dist < cur.dist)
#   4 = greedy (no lazy)
# tie_mode:
#   0 = nearest dist, 1 = farthest dist, 2 = dist-bucket prefer <1024
V2_THETAS = [
    (0, 32, 258, 258, 256, 4096, 258, 0),  # 0: zlib-9 len-only lazy
    (1, 32, 258, 258, 256, 4096, 258, 0),  # 1: dist-ratio lazy (2x/4x)
    (2, 32, 258, 258, 256, 4096, 258, 0),  # 2: bit-cost lazy (extra_bits)
    (3, 32, 258, 258, 256, 4096, 258, 0),  # 3: aggressive dist-saving lazy
    (1, 32, 258, 258, 256, 0,    258, 0),  # 4: dist-ratio lazy, no TOO_FAR
    (2, 32, 258, 258, 256, 0,    258, 0),  # 5: bit-cost lazy, no TOO_FAR
    (4, 32, 0,   258, 256, 4096, 258, 0),  # 6: greedy, chain=256
    (0, 8,  16,  128, 128, 4096, 258, 0),  # 7: zlib-6 len-only lazy
    (1, 8,  16,  128, 128, 4096, 258, 0),  # 8: zlib-6 dist-ratio lazy
    (3, 32, 258, 258, 256, 0,    258, 0),  # 9: aggressive dist-saving, no TOO_FAR
    (2, 8,  32,  128, 256, 0,    258, 0),  # 10: bit-cost lazy, max_lazy=32
    (1, 32, 258, 258, 64,  0,    258, 0),  # 11: dist-ratio lazy, chain=64
]


def _dist_bits(d: int) -> int:
    if d <= 1:
        return 0
    return (d - 1).bit_length()


def _lazy_prefers_next(cur: tuple[int, int], nxt: tuple[int, int], rule: int) -> bool:
    cl, cd = cur
    nl, nd = nxt
    if rule == 4:
        return False
    if rule == 0:
        return nl > cl
    if rule == 1:
        return (nl > cl) or (nl == cl and nd * 2 < cd) or (nl == cl - 1 and nd * 4 < cd)
    if rule == 2:
        # Compare approximate net cost of (lit + match(nl, nd)) vs match(cl, cd)
        # Match dist cost ~ 1 + _dist_bits(d); literal cost ~ 8 bits (1 extra byte when nl == cl-1)
        cur_save = cl * 8 - (10 + _dist_bits(cd))
        nxt_save = nl * 8 - (10 + _dist_bits(nd))
        # Defer if next saves strictly more bits in net (or >= same bits with much closer dist)
        if nl > cl:
            return True
        if nl == cl and nd < cd:
            return _dist_bits(nd) + 1 <= _dist_bits(cd)
        if nl == cl - 1 and nd * 4 < cd:
            return True
        return False
    if rule == 3:
        return (nl > cl) or (nl >= cl - 1 and nd < cd)
    return False


def sim_v2(payload: bytes, blocks: list[dict], tokens: list, th: tuple) -> list[tuple]:
    lazy_rule, good_len, max_lazy, nice_len, max_chain, too_far, skip_ins, tie_mode = th
    wsize = 32768
    head: dict[int, int] = {}
    prev: dict[int, int] = {}
    n = len(payload)

    def ins(p: int) -> None:
        if p + 2 >= n:
            return
        h = (payload[p] << 16) | (payload[p + 1] << 8) | payload[p + 2]
        prev[p] = head.get(h, -1)
        head[h] = p

    def find(p: int, prev_len: int = 2) -> tuple[list[tuple[int, int]], int]:
        if p + 2 >= n:
            return [], 0
        h = (payload[p] << 16) | (payload[p + 1] << 8) | payload[p + 2]
        cur = head.get(h, -1)
        limit = p - wsize if p > wsize else 0
        max_l = min(258, n - p)
        chain = max_chain >> 2 if prev_len >= good_len else max_chain
        cands = []
        steps = 0
        while cur >= limit and cur >= 0 and steps < chain:
            steps += 1
            dist = p - cur
            ml = c03._match_len(payload, cur, p, max_l)
            if ml >= 3 and not (ml == 3 and too_far and dist > too_far):
                cands.append((ml, dist))
                if ml >= nice_len:
                    break
            cur = prev.get(cur, -1)
        if tie_mode == 0:
            cands.sort(key=lambda t: (-t[0], t[1]))
        elif tie_mode == 1:
            cands.sort(key=lambda t: (-t[0], -t[1]))
        else:
            cands.sort(key=lambda t: (-(t[0] if t[1] <= 1024 else t[0] - 1), t[1]))
        uniq = []
        seen = set()
        for t in cands:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
                if len(uniq) == 8:
                    break
        return uniq, steps

    out = []
    pos = 0
    tpos = 0
    prev_miss = 0
    for blk in blocks:
        if blk["btype"] == 0:
            for k in range(pos, pos + blk["len"]):
                ins(k)
            pos += blk["len"]
            continue
        for _ in range(blk["ntok"]):
            tok = tokens[tpos]
            tpos += 1
            cands, steps = find(pos)
            best_here = cands[0] if cands else None
            lazy_better = 0
            if lazy_rule != 4 and best_here is not None and best_here[0] < max_lazy and pos + 1 < n:
                ins(pos)
                nxt, _ = find(pos + 1, best_here[0])
                # Also check 2nd candidate? Wait: best nxt match
                if nxt and _lazy_prefers_next(best_here, nxt[0], lazy_rule):
                    lazy_better = 1
                pred = None if lazy_better else best_here
            else:
                pred = best_here
                ins(pos)

            p_is_m = 1 if pred is not None else 0
            p_lb = 0 if pred is None else (0 if pred[0] <= 3 else (1 if pred[0] <= 8 else (2 if pred[0] <= 20 else 3)))
            ch_b = 0 if steps == 0 else (1 if steps == 1 else (2 if steps <= 7 else 3))
            nt = 1 if (len(cands) >= 2 and cands[0][0] - cands[1][0] <= 1) else 0
            db = 0 if pred is None else (1 if pred[1] <= 1024 else 2)
            s_ctx = (p_is_m << 8) | (lazy_better << 7) | (nt << 6) | (prev_miss << 5) | (p_lb << 3) | (ch_b << 1) | (1 if db >= 2 else 0)

            if isinstance(tok, int):
                tag, rank = (0, 0) if pred is None else (2, 0)
                prev_miss = 0 if tag == 0 else 1
                step_len = 1
            else:
                ml, md, _ = tok
                if pred is not None and pred == (ml, md):
                    tag, rank = 0, 0
                    prev_miss = 0
                else:
                    found = -1
                    for r_i, c in enumerate(cands):
                        if c == (ml, md):
                            found = r_i
                            break
                    tag, rank = (1, found) if found >= 0 else (3, 0)
                    prev_miss = 1
                step_len = ml
            out.append((tag, rank, s_ctx, tok, pred))
            if step_len > 1 and step_len <= skip_ins:
                for k in range(pos + 1, min(pos + step_len, n)):
                    ins(k)
            pos += step_len
    return out


def run_7zz(b: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.bin")
        open(p, "wb").write(b)
        a = os.path.join(td, "a.7z")
        subprocess.run(["7zz", "a", "-mx=9", "-ms=on", "-md=64m", "-mfb=273", a, p], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.getsize(a)


def xz9e(b: bytes) -> bytes:
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def eval_suite(label: str, streams: list[tuple[str, bytes]], preset_ids: list[int] | None = None) -> dict:
    t0 = time.perf_counter()
    parsed = [(nm, rd, c03.parse_deflate_exact(rd)) for nm, rd in streams]
    K = len(parsed)
    tot_tok = sum(len(p["tokens"]) for _, _, p in parsed)
    raw_bytes = sum(len(rd) for _, rd, _ in parsed)
    p_blob = b"".join(struct.pack("<I", len(p["payload"])) + p["payload"] for _, _, p in parsed)
    p_xz = len(xz9e(p_blob))
    p_7z = run_7zz(p_blob)
    a_list = [{"blocks": p["blocks"], "end_pad": p["end_pad"]} for _, _, p in parsed]
    a_raw = json.dumps(a_list, separators=(",", ":")).encode("ascii")
    a_xz = len(xz9e(a_raw))
    a_7z = run_7zz(a_raw)

    pids = preset_ids if preset_ids is not None else list(range(len(V2_THETAS)))
    sim_cache = []
    miss_counts = []
    print(f"\n=== {label}: {K} streams, {raw_bytes:,} raw B, {tot_tok:,} tokens ===")
    for pi in pids:
        sc = []
        mc = []
        for nm, rd, p in parsed:
            ops = sim_v2(p["payload"], p["blocks"], p["tokens"], V2_THETAS[pi])
            sc.append(ops)
            mc.append(sum(1 for t, *_ in ops if t != 0))
        sim_cache.append(sc)
        miss_counts.append(mc)
        tc = collections.Counter(t for ops in sc for t, *_ in ops)
        print(f"  preset {pi:2d} {V2_THETAS[pi]}: misses={sum(mc):6d} ({100*sum(mc)/tot_tok:5.2f}%) tags={dict(tc)}")

    # Exact same-simulator ablations!
    best_per_stream = [min(range(len(pids)), key=lambda j: miss_counts[j][i]) for i in range(K)]
    best_flat = b"".join(struct.pack("<I", len(tr)) + tr for tr in (c03._serialize_trace_flat_for_xz(sim_cache[best_per_stream[i]][i]) for i in range(K)))
    best_flat_xz = len(xz9e(best_flat))
    best_flat_7z = run_7zz(best_flat)
    indep_xz_total = 16 + p_xz + a_xz + 8 * K + best_flat_xz
    indep_7z_total = 16 + p_7z + a_7z + 8 * K + best_flat_7z

    # Same simulator with per-stream theta_i + reset RC
    rc_rst, fb_rst_raw, q_rst = ac.encode_trace_with_fb_raw([(0, sim_cache[best_per_stream[i]][i]) for i in range(K)], persist=False)
    fb_rst_xz = len(xz9e(struct.pack("<I", len(fb_rst_raw)) + fb_rst_raw + q_rst))
    indep_rst_total = 16 + p_xz + a_xz + 8 * K + len(rc_rst) + fb_rst_xz

    # C03: pooled G<=4 + persistent state-conditioned RC + optional C09(fallback)!
    best_c03 = None
    for G in (1, 2, 4):
        if G > len(pids):
            continue
        chosen = []
        while len(chosen) < G:
            j = min((x for x in range(len(pids)) if x not in chosen), key=lambda x: sum(min(miss_counts[c][i] for c in chosen + [x]) for i in range(K)))
            chosen.append(j)
        assign = [min(range(G), key=lambda c: miss_counts[chosen[c]][i]) for i in range(K)]
        rc, fb_raw, q_raw = ac.encode_trace_with_fb_raw([(assign[i], sim_cache[chosen[assign[i]]][i]) for i in range(K)], persist=True)
        fb_blob = struct.pack("<I", len(fb_raw)) + fb_raw + q_raw
        fb_xz = len(xz9e(fb_blob))
        fb_7z = run_7zz(fb_blob)
        cid_b = math.ceil((K * math.ceil(math.log2(max(2, G)))) / 8.0) if G > 1 else 0
        tr_xz = len(rc) + fb_xz
        tr_7z = len(rc) + fb_7z
        tot_xz = 16 + p_xz + a_xz + 8 * G + cid_b + tr_xz
        tot_7z = 16 + p_7z + a_7z + 8 * G + cid_b + tr_7z
        mm = sum(miss_counts[chosen[assign[i]]][i] for i in range(K))
        cand = {
            "G": G,
            "chosen": [pids[j] for j in chosen],
            "misses": mm,
            "miss_pct": round(100 * mm / tot_tok, 2),
            "theta_plus_cid_B": 8 * G + cid_b,
            "rc_B": len(rc),
            "fb_raw_B": len(fb_raw),
            "fb_xz_B": fb_xz,
            "fb_7z_B": fb_7z,
            "trace_xz_B": tr_xz,
            "trace_7z_B": tr_7z,
            "total_xz_B": tot_xz,
            "total_7z_B": tot_7z,
        }
        if best_c03 is None or tot_xz < best_c03["total_xz_B"]:
            best_c03 = cand

    assert best_c03 is not None
    # Note: trace ablation % vs per-stream theta_i + solid xz-9e / 7zz-fb273!
    indep_res_xz = 8 * K + best_flat_xz
    indep_res_7z = 8 * K + best_flat_7z
    c03_res_xz = best_c03["theta_plus_cid_B"] + best_c03["trace_xz_B"]
    c03_res_7z = best_c03["theta_plus_cid_B"] + best_c03["trace_7z_B"]
    res_gain_xz_pct = round(100 * (c03_res_xz - indep_res_xz) / indep_res_xz, 2)
    res_gain_7z_pct = round(100 * (c03_res_7z - indep_res_7z) / indep_res_7z, 2)
    tot_gain_xz_pct = round(100 * (best_c03["total_xz_B"] - indep_xz_total) / indep_xz_total, 2)
    tot_gain_7z_pct = round(100 * (best_c03["total_7z_B"] - indep_7z_total) / indep_7z_total, 2)

    out = {
        "label": label,
        "streams": K,
        "raw_bytes": raw_bytes,
        "p_xz": p_xz, "p_7z": p_7z,
        "a_xz": a_xz, "a_7z": a_7z,
        "indep_best_solid_xz": {"theta_B": 8 * K, "trace_B": best_flat_xz, "residual_total_B": indep_res_xz, "total_B": indep_xz_total},
        "indep_best_solid_7z": {"theta_B": 8 * K, "trace_B": best_flat_7z, "residual_total_B": indep_res_7z, "total_B": indep_7z_total},
        "indep_best_reset_rc_xz": {"theta_B": 8 * K, "rc_B": len(rc_rst), "fb_xz_B": fb_rst_xz, "total_B": indep_rst_total},
        "c03_v2": best_c03,
        "ablation_residual_vs_indep_xz_pct": res_gain_xz_pct,
        "ablation_residual_vs_indep_7z_pct": res_gain_7z_pct,
        "ablation_total_vs_indep_xz_pct": tot_gain_xz_pct,
        "ablation_total_vs_indep_7z_pct": tot_gain_7z_pct,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  RESULT {label}: indep_xz={indep_xz_total:,} vs C03_xz={best_c03['total_xz_B']:,} (res {res_gain_xz_pct:+.2f}%, tot {tot_gain_xz_pct:+.2f}%) | indep_7z={indep_7z_total:,} vs C03_7z={best_c03['total_7z_B']:,} (res {res_gain_7z_pct:+.2f}%, tot {tot_gain_7z_pct:+.2f}%)")
    return out


def main() -> None:
    res = []
    # 1. 100-stream ZIP/OOXML set (head-to-head vs precomp+7zz-fb273 = 54,241 B!)
    s100, _ = c03.extract_real_deflate_streams(max_streams=100, max_raw_bytes=30000)
    r100 = eval_suite("real_100_zip_ooxml", s100)
    r100["vs_precomp_7zz_54241_B"] = r100["c03_v2"]["total_7z_B"] - 54241
    res.append(r100)

    # 2. All 1,661 already_compressed/ streams using top 4 winning presets!
    top_p = sorted(set([0, 1, 2, 3, 4] + r100["c03_v2"]["chosen"]))[:4]
    s_all, _ = ac.extract_all_streams(max_raw_bytes=131072)
    res.append(eval_suite("real_1661_all_already_compressed", [(lbl, rd) for _, lbl, rd in s_all], preset_ids=top_p))

    # 3. dev_corpus_v1/sb4_hard_compressed_nested/02_nested_pdfs_ooxml (fresh non-starter set!)
    sb4_dir = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/dev_corpus_v1/sb4_hard_compressed_nested/02_nested_pdfs_ooxml"
    if os.path.isdir(sb4_dir):
        orig_ac = ac.AC_ROOT
        ac.AC_ROOT = sb4_dir
        try:
            s_sb4, st_sb4 = ac.extract_all_streams(max_raw_bytes=131072)
        finally:
            ac.AC_ROOT = orig_ac
        if s_sb4:
            # Deduplicate exact same raw streams only? Keep all real streams in folder!
            r_sb4 = eval_suite("sb4_02_nested_pdfs_ooxml", [(lbl, rd) for _, lbl, rd in s_sb4[:300]], preset_ids=top_p)
            r_sb4["extraction"] = st_sb4
            res.append(r_sb4)

    out_path = os.path.join(os.path.dirname(__file__), "results_c03_v2.json")
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
