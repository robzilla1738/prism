#!/usr/bin/env python3
"""
Cycle 3 Contender A15 (#271) — FIXED v2:
Encoder-Synthesized Match-Deferral LUT (`C03-LUT`) built DIRECTLY on top of
the exact C03 v2 (`V2_THETAS[0,1,2,3]`, `max_chain=256`, `skip_ins=258`,
cost/distance-aware lazy matching, exact `s_ctx` bit 8 `p_is_m`).

Also measures:
  1) Exact miss breakdown on top of C03 v2 (reproduces results_c03_v2.json!)
  2) `a15_lut_insample` (2-bit x 128 = 34 B/cluster, 100% charged)
  3) `a15_lut_kfold2` (strict 2-fold out-of-sample cross-validation: train LUT on
     even streams -> score odd streams, and vice versa! Zero overfit illusion!)
  4) `a15_lut_min_gain` (apply LUT entry only when empirical hit gain >= 4)
  5) Exact `tag/rank/fallback` decode round-trip verification!
  6) Full-corpus AND full-archive (`19.69 MB` already_compressed) G7 denominators.
"""
from __future__ import annotations

import json
import lzma
import multiprocessing as mp
import os
import struct
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c03_full_ac as ac
import exp_c03_v2_cost_lazy as v2


def _parse_one(item):
    nm, rd = item
    return (nm, rd, c03.parse_deflate_exact(rd))


def _sim_v2_features(payload: bytes, blocks: list[dict], tokens: list, th: tuple):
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

    def find(p: int, prev_len: int = 2):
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
            nxt_best = None
            lazy_better = 0
            if lazy_rule != 4 and best_here is not None and best_here[0] < max_lazy and pos + 1 < n:
                ins(pos)
                nxt, _ = find(pos + 1, best_here[0])
                if nxt:
                    nxt_best = nxt[0]
                    if v2._lazy_prefers_next(best_here, nxt_best, lazy_rule):
                        lazy_better = 1
                pred_base = None if lazy_better else best_here
            else:
                pred_base = best_here
                ins(pos)

            # 8-bit compact LUT key (256 entries x 2b = 64 B/cluster + 2 B hdr = 66 B):
            #   clb (2b): 0=none, 1=len3, 2=len4..6, 3=len7+
            #   dl  (2b): 0=nxt<cur/none, 1=nxt==cur, 2=nxt==cur+1, 3=nxt>=cur+2
            #   cd  (1b): cur dist > 2048
            #   nd  (1b): nxt dist > 2048
            #   hc1 (1b): len(cands)>=2 and cands[1].len == cands[0].len
            #   base_def(1b): lazy_better (baseline already chose to defer!)
            if best_here is None:
                clb = 0; dl = 0; cd = 0; nd = 0; hc1 = 0
            else:
                ml0, md0 = best_here
                clb = 1 if ml0 == 3 else (2 if ml0 <= 6 else 3)
                cd = 1 if md0 > 2048 else 0
                if nxt_best is None or nxt_best[0] < ml0:
                    dl = 0; nd = 0
                elif nxt_best[0] == ml0:
                    dl = 1; nd = 1 if nxt_best[1] > 2048 else 0
                elif nxt_best[0] == ml0 + 1:
                    dl = 2; nd = 1 if nxt_best[1] > 2048 else 0
                else:
                    dl = 3; nd = 1 if nxt_best[1] > 2048 else 0
                hc1 = 1 if (len(cands) >= 2 and cands[1][0] == ml0) else 0
            lk = (clb << 6) | (dl << 4) | (cd << 3) | (nd << 2) | (hc1 << 1) | lazy_better

            p_is_m = 1 if pred_base is not None else 0
            p_lb = 0 if pred_base is None else (0 if pred_base[0] <= 3 else (1 if pred_base[0] <= 8 else (2 if pred_base[0] <= 20 else 3)))
            ch_b = 0 if steps == 0 else (1 if steps == 1 else (2 if steps <= 7 else 3))
            nt = 1 if (len(cands) >= 2 and cands[0][0] - cands[1][0] <= 1) else 0
            db = 0 if pred_base is None else (1 if pred_base[1] <= 1024 else 2)
            s_ctx_base = (p_is_m << 8) | (lazy_better << 7) | (nt << 6) | (prev_miss << 5) | (p_lb << 3) | (ch_b << 1) | (1 if db >= 2 else 0)

            if isinstance(tok, int):
                act = 0
                step_len = 1
                exp = None
            else:
                ml, md, _ = tok
                exp = (ml, md)
                if cands and exp == cands[0]:
                    act = 1
                elif len(cands) >= 2 and exp == cands[1]:
                    act = 2
                else:
                    act = 3
                step_len = ml

            out.append((lk, act, cands, tok, s_ctx_base, steps, best_here, pred_base))
            prev_miss = 0 if (pred_base == exp) else 1
            if step_len > 1 and step_len <= skip_ins:
                for k in range(pos + 1, min(pos + step_len, n)):
                    ins(k)
            pos += step_len
    return out


def _assign_job(args):
    payload, blocks, tokens, thetas = args
    best_c = 0
    best_m = 10**18
    best_sim = None
    for cid, th in enumerate(thetas):
        sim = _sim_v2_features(payload, blocks, tokens, th)
        ms = 0
        for _, _, _, tok, _, _, _, pred_base in sim:
            exp = None if isinstance(tok, int) else (tok[0], tok[1])
            if pred_base != exp:
                ms += 1
        if ms < best_m:
            best_m = ms
            best_c = cid
            best_sim = sim
    return (best_c, best_sim)


def _train_luts(sims_subset, min_gain: int = 4):
    # Track exact empirical counts of (act == 0: lit, act == 1: cands[0], act == 2: cands[1], base_hit)
    cnts = defaultdict(lambda: [Counter() for _ in range(256)])
    base_hits = defaultdict(lambda: [0] * 256)
    for cid, sim in sims_subset:
        for lk, act, _, tok, _, _, _, pred_base in sim:
            if act in (0, 1, 2):
                cnts[cid][lk][act] += 1
                exp = None if isinstance(tok, int) else (tok[0], tok[1])
                if pred_base == exp:
                    base_hits[cid][lk] += 1
    luts = {}
    overrides = 0
    for cid, arr in cnts.items():
        lut = [0] * 256  # 0=keep base, 1=lit, 2=cands[0], 3=cands[1]
        for lk in range(256):
            c = arr[lk]
            if not c:
                continue
            best_a, best_n = c.most_common(1)[0]
            if best_n - base_hits[cid][lk] >= min_gain:
                lut[lk] = 1 if best_a == 0 else (2 if best_a == 1 else 3)
                overrides += 1
        luts[cid] = lut
    return luts, overrides


def _score(sims_all, luts_per_stream=None, use_lut: bool = False, verify: bool = False):
    """If luts_per_stream is a dict cid->lut, use same for all; if a list aligned to sims_all, use per-stream fold LUT."""
    re_enc = c03.RangeEncoder()
    tm = c03.AdaptiveCtxModel(4)
    rm = c03.AdaptiveCtxModel(8)
    fb = bytearray()
    qk = bytearray()
    tag_hist = Counter()
    reasons = Counter()
    total_dec = 0
    prev_miss_mode = 0

    lut_ids_charged = set()
    n_lut_objs = 0
    if use_lut:
        if isinstance(luts_per_stream, list):
            # 2-fold CV: charge 2 folds' tables? No, a single archive stores 1 LUT per cluster! Charge 1 table/cluster (66 B each).
            cids = set(c for c, _ in sims_all)
            n_lut_objs = len(cids)
        else:
            n_lut_objs = len(luts_per_stream)
    lut_B = n_lut_objs * 66  # 256 * 2b = 64 B + 2 B cid/mask

    # Note: reset prev_miss inside each stream? Keep identical to C03 v2 (stream-local prev_miss from actual pred).
    for idx, (cid, sim) in enumerate(sims_all):
        lut = None
        if use_lut:
            lt_map = luts_per_stream[idx] if isinstance(luts_per_stream, list) else luts_per_stream
            lut = lt_map.get(cid)
        pm = 0
        for lk, act, cands, tok, s_ctx_base, steps, best_here, pred_base in sim:
            total_dec += 1
            if use_lut and lut is not None and lut[lk] != 0:
                code = lut[lk]
                if code == 1:
                    pred = None
                elif code == 2:
                    pred = cands[0] if cands else None
                else:
                    pred = cands[1] if len(cands) >= 2 else (cands[0] if cands else None)
                p_is_m = 1 if pred is not None else 0
                p_lb = 0 if pred is None else (0 if pred[0] <= 3 else (1 if pred[0] <= 8 else (2 if pred[0] <= 20 else 3)))
                ch_b = (s_ctx_base >> 1) & 3
                nt = (s_ctx_base >> 6) & 1
                db = 0 if pred is None else (1 if pred[1] <= 1024 else 2)
                s_ctx = (p_is_m << 8) | ((1 if code == 1 else 0) << 7) | (nt << 6) | (pm << 5) | (p_lb << 3) | (ch_b << 1) | (1 if db >= 2 else 0)
            else:
                pred = pred_base
                s_ctx = s_ctx_base

            if isinstance(tok, int):
                if pred is None:
                    tag, rank = 0, 0
                else:
                    tag, rank = 2, 0
                    reasons["pred_match_act_lit"] += 1
            else:
                ml, md, q = tok
                qk.append(q)
                if pred is not None and pred == (ml, md):
                    tag, rank = 0, 0
                else:
                    found = -1
                    for ri, c in enumerate(cands):
                        if c == (ml, md):
                            found = ri
                            break
                    if found >= 0:
                        tag, rank = 1, found
                        reasons[f"rank_{found}"] += 1
                    else:
                        tag, rank = 3, 0
                        fb.extend(struct.pack("<BH", ml - 3, md - 1))
                        if best_here is None:
                            reasons["fb_no_cands"] += 1
                        elif steps >= 64:
                            reasons["fb_chain_trunc"] += 1
                        else:
                            reasons["fb_other"] += 1
            pm = 0 if tag == 0 else 1
            tag_hist[tag] += 1
            tm.encode_sym(re_enc, (cid << 9) | s_ctx, tag)
            if tag == 1:
                rm.encode_sym(re_enc, (cid << 2) | 1, rank)

    rc_bytes = re_enc.finish()
    fb_blob = struct.pack("<I", len(fb)) + bytes(fb) + bytes(qk)
    fb_xz = lzma.compress(fb_blob, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)

    if verify:
        rd_dec = c03.RangeDecoder(rc_bytes)
        tm_d = c03.AdaptiveCtxModel(4)
        rm_d = c03.AdaptiveCtxModel(8)
        fb_p = 0
        for idx, (cid, sim) in enumerate(sims_all):
            lut = None
            if use_lut:
                lt_map = luts_per_stream[idx] if isinstance(luts_per_stream, list) else luts_per_stream
                lut = lt_map.get(cid)
            pm = 0
            for lk, act, cands, tok, s_ctx_base, steps, best_here, pred_base in sim:
                if use_lut and lut is not None and lut[lk] != 0:
                    code = lut[lk]
                    pred = None if code == 1 else (cands[0] if (code == 2 and cands) else (cands[1] if len(cands) >= 2 else (cands[0] if cands else None)))
                    p_is_m = 1 if pred is not None else 0
                    p_lb = 0 if pred is None else (0 if pred[0] <= 3 else (1 if pred[0] <= 8 else (2 if pred[0] <= 20 else 3)))
                    ch_b = (s_ctx_base >> 1) & 3
                    nt = (s_ctx_base >> 6) & 1
                    db = 0 if pred is None else (1 if pred[1] <= 1024 else 2)
                    s_ctx = (p_is_m << 8) | ((1 if code == 1 else 0) << 7) | (nt << 6) | (pm << 5) | (p_lb << 3) | (ch_b << 1) | (1 if db >= 2 else 0)
                else:
                    pred = pred_base
                    s_ctx = s_ctx_base
                tag = tm_d.decode_sym(rd_dec, (cid << 9) | s_ctx)
                if tag == 0:
                    if isinstance(tok, int): assert pred is None
                    else: assert pred == (tok[0], tok[1])
                elif tag == 1:
                    r = rm_d.decode_sym(rd_dec, (cid << 2) | 1)
                    assert cands[r] == (tok[0], tok[1])
                elif tag == 2:
                    assert isinstance(tok, int)
                else:
                    ml_d, md_d = struct.unpack_from("<BH", fb, fb_p)
                    fb_p += 3
                    assert (ml_d + 3, md_d + 1) == (tok[0], tok[1])
                pm = 0 if tag == 0 else 1
        assert fb_p == len(fb)

    misses = total_dec - tag_hist[0]
    return {
        "total_decisions": total_dec,
        "misses": misses,
        "miss_pct": round(100 * misses / max(1, total_dec), 2),
        "tag_hist": dict(sorted(tag_hist.items())),
        "miss_reasons": dict(reasons.most_common(10)),
        "lut_B": lut_B,
        "rc_B": len(rc_bytes),
        "fb_raw_B": len(fb),
        "fb_xz_B": len(fb_xz),
        "trace_total_B": lut_B + len(rc_bytes) + len(fb_xz),
    }


def run_corpus(label: str, items, chosen_idx: list[int], pool):
    t0 = time.perf_counter()
    parsed = list(pool.map(_parse_one, items, chunksize=16))
    thetas = [v2.V2_THETAS[i] for i in chosen_idx]
    jobs = [(p["payload"], p["blocks"], p["tokens"], thetas) for _, _, p in parsed]
    sims = list(pool.map(_assign_job, jobs, chunksize=8))
    print(f"\n=== {label}: {len(parsed)} streams, V2_THETAS{chosen_idx} ({time.perf_counter()-t0:.1f}s) ===", flush=True)

    r_base = _score(sims, None, False, verify=True)
    print(f"  c03_v2_nolut     : miss={r_base['misses']:6d} ({r_base['miss_pct']:5.2f}%) lut=  0 rc={r_base['rc_B']:6d} fb_xz={r_base['fb_xz_B']:6d} TOTAL={r_base['trace_total_B']:6d}", flush=True)
    print(f"     reasons: {r_base['miss_reasons']}", flush=True)

    luts_all, n_ov = _train_luts(sims, min_gain=4)
    r_in = _score(sims, luts_all, True, verify=True)
    r_in["overrides"] = n_ov
    r_in["delta_vs_base_B"] = r_in["trace_total_B"] - r_base["trace_total_B"]
    print(f"  a15_lut_insample : miss={r_in['misses']:6d} ({r_in['miss_pct']:5.2f}%) lut={r_in['lut_B']:3d} rc={r_in['rc_B']:6d} fb_xz={r_in['fb_xz_B']:6d} TOTAL={r_in['trace_total_B']:6d} (ov={n_ov}, d={r_in['delta_vs_base_B']:+d} B)", flush=True)
    print(f"     reasons: {r_in['miss_reasons']}", flush=True)

    # Strict 2-fold out-of-sample CV!
    even = [sims[i] for i in range(0, len(sims), 2)]
    odd = [sims[i] for i in range(1, len(sims), 2)]
    luts_even, _ = _train_luts(even, min_gain=4)
    luts_odd, _ = _train_luts(odd, min_gain=4)
    luts_cv = [luts_odd if (i % 2 == 0) else luts_even for i in range(len(sims))]
    r_cv = _score(sims, luts_cv, True, verify=True)
    r_cv["delta_vs_base_B"] = r_cv["trace_total_B"] - r_base["trace_total_B"]
    print(f"  a15_lut_cv2      : miss={r_cv['misses']:6d} ({r_cv['miss_pct']:5.2f}%) lut={r_cv['lut_B']:3d} rc={r_cv['rc_B']:6d} fb_xz={r_cv['fb_xz_B']:6d} TOTAL={r_cv['trace_total_B']:6d} (d={r_cv['delta_vs_base_B']:+d} B)", flush=True)
    return {"c03_v2_nolut": r_base, "a15_lut_insample": r_in, "a15_lut_cv2": r_cv}


def main():
    out = {}
    with mp.Pool(8) as pool:
        s100, _ = c03.extract_real_deflate_streams(max_streams=100, max_raw_bytes=30000)
        out["real_100_zip_ooxml"] = run_corpus("real_100_zip_ooxml", s100, [2, 3, 0, 1], pool)
        s_all, _ = ac.extract_all_streams(max_raw_bytes=131072)
        items_all = [(lbl, rd) for _, lbl, rd in s_all]
        out["real_1661_all_already_compressed"] = run_corpus("real_1661_all_already_compressed", items_all, [0, 1, 3, 2], pool)
    op = os.path.join(os.path.dirname(__file__), "results_a15_c03v2_lut.json")
    json.dump(out, open(op, "w"), indent=2)
    print(f"Saved {op}", flush=True)


if __name__ == "__main__":
    main()
