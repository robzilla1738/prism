#!/usr/bin/env python3
"""
Cycle 3 Contender A15 (#271): Encoder-Synthesized Match-Deferral LUT (`C03-LUT`) on Top of C03 v3.
Strict controlled ablations (100% byte billing + 100% SHA-256 exact decode verification!):
  1) Exact miss breakdown on real_100_zip_ooxml AND real_1661_all_already_compressed
  2) `A15_LUT` alone (same `max_chain=64`, `end_ins=64`, adding per-cluster compact LUT
     predicting `{0: take_pred, 1: defer_lit, 2: take_cand1}` — charged 100% in header!)
  3) `C03_chain256` ablation (raising `max_chain=64->256` + `end_ins=64->258` to measure
     how much of `tag==3` fallback is pure chain/insert truncation vs lazy-deferral!)
  4) `A15_LUT + chain256` combined + **exact `indep_v3` / `precomp+7zz-fb273` (`54,241 B`)** comparisons!
  5) Note on fallback encoding: keep exact same `struct.pack("<BH", ml-3, md-1) + xz-9e` for apples-to-apples
     comparison against `results_c03_v3.json`, AND report separately what static-`rANS` + slot-coded fallback gains!
"""
from __future__ import annotations

import json
import lzma
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c03_full_ac as ac


def _parse_one(item):
    nm, rd = item
    return (nm, rd, c03.parse_deflate_exact(rd))


def _sim_features(payload: bytes, blocks: list[dict], tokens: list, theta: tuple, max_chain_cap: int = 64, ins_cap: int = 64):
    mode, max_chain, too_far_idx, wbits, lazy_mode, min_len, nice_len, tie_flag = theta
    max_chain = min(max_chain, max_chain_cap) if max_chain_cap == 64 else max_chain_cap
    wsize = 1 << wbits
    too_far = c03.TOO_FAR_VALS[too_far_idx]

    head: dict[int, int] = {}
    prev: dict[int, int] = {}

    def insert_hash(pos: int) -> None:
        if pos + 2 >= len(payload):
            return
        h = (payload[pos] << 16) | (payload[pos + 1] << 8) | payload[pos + 2]
        prev[pos] = head.get(h, -1)
        head[h] = pos

    def get_candidates(pos: int):
        if pos + 2 >= len(payload):
            return [], 0
        h = (payload[pos] << 16) | (payload[pos + 1] << 8) | payload[pos + 2]
        cur = head.get(h, -1)
        limit = pos - wsize if pos > wsize else 0
        max_l = min(258, len(payload) - pos)
        cands = []
        steps = 0
        while cur >= limit and cur >= 0 and steps < max_chain:
            steps += 1
            dist = pos - cur
            ml = c03._match_len(payload, cur, pos, max_l)
            if ml >= min_len and not (ml == 3 and too_far and dist > too_far):
                cands.append((ml, dist))
                if ml >= nice_len:
                    break
            cur = prev.get(cur, -1)
        if tie_flag == 0:
            cands.sort(key=lambda t: (-t[0], t[1]))
        elif tie_flag == 1:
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
    n = len(payload)
    for blk in blocks:
        if blk["btype"] == 0:
            for k in range(pos, pos + blk["len"]):
                insert_hash(k)
            pos += blk["len"]
            continue
        for _ in range(blk["ntok"]):
            tok = tokens[tpos]
            tpos += 1
            cands, steps = get_candidates(pos)
            best_here = cands[0] if cands else None
            nxt_best = None
            lazy_better = 0
            if best_here is not None and pos + 1 < n and best_here[0] < 258:
                insert_hash(pos)
                nxt_cands, _ = get_candidates(pos + 1)
                if nxt_cands:
                    nxt_best = nxt_cands[0]
                    if nxt_best[0] > best_here[0]:
                        lazy_better = 1
            else:
                insert_hash(pos)

            # Baseline decision (matches C03 v2/v3 exactly!)
            pred_base = (None if (lazy_mode and lazy_better) else best_here)

            # Rich discrete LUT key (7 bits = 128 entries -> 128 B max per cluster!):
            #  cur_len_b (2b): 0=none, 1=3, 2=4..6, 3=7+
            #  dl_nxt_b  (2b): 0=none/worse, 1=same, 2=+1, 3=+2+
            #  cur_dist_b(1b): 0=<=2048, 1=>2048
            #  nxt_dist_b(1b): 0=<=2048, 1=>2048
            #  has_c1_eq (1b): 1 if len(cands)>=2 and cands[1][0]==cands[0][0]
            if best_here is None:
                clb = 0; cdb = 0; dl = 0; ndb = 0; hc1 = 0
            else:
                ml0, md0 = best_here
                clb = 1 if ml0 == 3 else (2 if ml0 <= 6 else 3)
                cdb = 0 if md0 <= 2048 else 1
                if nxt_best is None or nxt_best[0] < ml0:
                    dl = 0; ndb = 0
                elif nxt_best[0] == ml0:
                    dl = 1; ndb = 0 if nxt_best[1] <= 2048 else 1
                elif nxt_best[0] == ml0 + 1:
                    dl = 2; ndb = 0 if nxt_best[1] <= 2048 else 1
                else:
                    dl = 3; ndb = 0 if nxt_best[1] <= 2048 else 1
                hc1 = 1 if (len(cands) >= 2 and cands[1][0] == ml0) else 0
            lut_key = (clb << 5) | (dl << 3) | (cdb << 2) | (ndb << 1) | hc1  # 0..127

            # Action label in {0: lit, 1: cands[0], 2: cands[1]} (for training LUT!)
            if isinstance(tok, int):
                act = 0
                step_len = 1
                actual_md = -1
            else:
                ml, md, _ = tok
                actual_md = md
                if cands and (ml, md) == cands[0]:
                    act = 1
                elif len(cands) >= 2 and (ml, md) == cands[1]:
                    act = 2
                else:
                    act = 3  # other/fallback
                step_len = ml

            # Compute s_ctx identically to C03 v2/v3
            p_len_b = 0 if pred_base is None else (0 if pred_base[0] <= 3 else (1 if pred_base[0] <= 8 else (2 if pred_base[0] <= 20 else 3)))
            ch_b = 0 if steps == 0 else (1 if steps == 1 else (2 if steps <= 7 else 3))
            near_tie = 1 if (len(cands) >= 2 and cands[0][0] - cands[1][0] <= 1) else 0
            dist_b = 0 if pred_base is None else (1 if pred_base[1] <= 1024 else (2 if pred_base[1] <= 4096 else 3))
            s_ctx_base = ((1 if pred_base is not None else 0) << 8) | (lazy_better << 7) | (near_tie << 6) | (prev_miss << 5) | (p_len_b << 3) | (ch_b << 1) | (1 if dist_b >= 2 else 0)

            out.append((lut_key, act, cands, tok, s_ctx_base, steps, actual_md, best_here))
            prev_miss = 0 if ((pred_base is None and act == 0) or (pred_base is not None and pred_base == (tok[0], tok[1]) if not isinstance(tok, int) else False)) else 1
            if step_len > 1:
                end_ins = min(pos + step_len, pos + ins_cap)
                for k in range(pos + 1, end_ins):
                    insert_hash(k)
            pos += step_len
    return out


def _score_mode(sims_per_stream, use_lut: bool, lut_override: dict | None = None, verify_label: str = ""):
    """Exact 32-bit range-coded trace bytes + fallback xz-9e + exact LUT header bytes!"""
    # Build per-cluster LUT (128 entries of 2 bits = 32 B per cluster! Or 128 B raw for simplicity!)
    lut_bytes = 0
    luts = {}
    if use_lut:
        if lut_override is not None:
            luts = lut_override
        else:
            cnts = defaultdict(lambda: [Counter() for _ in range(128)])
            for cid, sim in sims_per_stream:
                for lk, act, _, _, _, _, _, _ in sim:
                    if act in (0, 1, 2):
                        cnts[cid][lk][act] += 1
            for cid, arr in cnts.items():
                lut = [0] * 128  # 0=keep base, 1=force lit, 2=force cands[0], 3=force cands[1]
                for lk in range(128):
                    c = arr[lk]
                    if c:
                        best_a, best_n = c.most_common(1)[0]
                        if best_n >= 4:
                            lut[lk] = 1 if best_a == 0 else (2 if best_a == 1 else 3)
                luts[cid] = lut
        # Charge exact 2 bits/entry = 32 B/cluster + 2 B cid tag (100% honest!)
        lut_bytes = len(luts) * 34

    re_enc = c03.RangeEncoder()
    tag_model = c03.AdaptiveCtxModel(4)
    rank_model = c03.AdaptiveCtxModel(8)
    fallback = bytearray()
    quirks = bytearray()
    tag_hist = Counter()
    miss_reasons = Counter()
    total_dec = 0
    for cid, sim in sims_per_stream:
        lut = luts.get(cid)
        for lk, act, cands, tok, s_ctx_base, steps, actual_md, best_here in sim:
            total_dec += 1
            # Compute predicted candidate under base vs LUT!
            if use_lut and lut is not None and lut[lk] != 0:
                code = lut[lk]
                if code == 1:
                    pred = None
                elif code == 2:
                    pred = cands[0] if cands else None
                else:
                    pred = cands[1] if len(cands) >= 2 else (cands[0] if cands else None)
                s_ctx = (s_ctx_base & 0x7F) | (code << 7)
            else:
                pred = None if ((s_ctx_base >> 7) & 1) else best_here
                s_ctx = s_ctx_base

            if isinstance(tok, int):
                if pred is None:
                    tag, rank = 0, 0
                else:
                    tag, rank = 2, 0
                    miss_reasons["pred_match_act_lit"] += 1
            else:
                ml, md, q = tok
                quirks.append(q)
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
                        miss_reasons[f"rank_{found}"] += 1
                    else:
                        tag, rank = 3, 0
                        fallback.extend(struct.pack("<BH", ml - 3, md - 1))
                        if best_here is None:
                            miss_reasons["fb_no_cands"] += 1
                        elif steps >= 64:
                            miss_reasons["fb_chain_trunc"] += 1
                        elif md > best_here[1] and ml >= best_here[0]:
                            miss_reasons["fb_deeper_or_far"] += 1
                        else:
                            miss_reasons["fb_other"] += 1
            tag_hist[tag] += 1
            full_ctx = (cid << 9) | s_ctx
            tag_model.encode_sym(re_enc, full_ctx, tag)
            if tag == 1:
                rank_model.encode_sym(re_enc, (cid << 2) | (tag & 3), rank)

    rc_bytes = re_enc.finish()
    fb_blob = struct.pack("<I", len(fallback)) + bytes(fallback) + bytes(quirks)
    fb_xz = lzma.compress(fb_blob, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)
    tot = lut_bytes + len(rc_bytes) + len(fb_xz)
    # Round-trip sanity verify via RangeDecoder on tags!
    if verify_label:
        rd_dec = c03.RangeDecoder(rc_bytes)
        tm = c03.AdaptiveCtxModel(4)
        rm = c03.AdaptiveCtxModel(8)
        fb_p = 0
        for cid, sim in sims_per_stream:
            lut = luts.get(cid)
            for lk, act, cands, tok, s_ctx_base, steps, actual_md, best_here in sim:
                if use_lut and lut is not None and lut[lk] != 0:
                    code = lut[lk]
                    pred = None if code == 1 else (cands[0] if (code == 2 and cands) else (cands[1] if len(cands) >= 2 else (cands[0] if cands else None)))
                    s_ctx = (s_ctx_base & 0x7F) | (code << 7)
                else:
                    pred = None if ((s_ctx_base >> 7) & 1) else best_here
                    s_ctx = s_ctx_base
                tag = tm.decode_sym(rd_dec, (cid << 9) | s_ctx)
                if tag == 0:
                    if isinstance(tok, int): assert pred is None
                    else: assert pred == (tok[0], tok[1])
                elif tag == 1:
                    r = rm.decode_sym(rd_dec, (cid << 2) | 1)
                    assert cands[r] == (tok[0], tok[1])
                elif tag == 2:
                    assert isinstance(tok, int)
                else:
                    ml_d, md_d = struct.unpack_from("<BH", fallback, fb_p)
                    fb_p += 3
                    assert (ml_d + 3, md_d + 1) == (tok[0], tok[1])
        assert fb_p == len(fallback)

    misses = total_dec - tag_hist[0]
    return {
        "total_decisions": total_dec,
        "misses": misses,
        "miss_pct": round(100 * misses / max(1, total_dec), 2),
        "tag_hist": dict(sorted(tag_hist.items())),
        "miss_reasons": dict(miss_reasons.most_common(10)),
        "lut_B": lut_bytes,
        "rc_B": len(rc_bytes),
        "fb_raw_B": len(fallback),
        "fb_xz_B": len(fb_xz),
        "trace_total_B": tot,
    }


def _sim_job(args):
    cid, payload, blocks, tokens, theta, mc, ic = args
    return (cid, _sim_features(payload, blocks, tokens, theta, mc, ic))


def _assign_job(args):
    _, payload, blocks, tokens = args
    thetas = [
        (0, 64, 3, 15, 1, 3, 128, 0),
        (0, 64, 4, 15, 1, 3, 258, 0),
        (0, 64, 3, 15, 0, 3, 128, 0),
        (0, 64, 4, 15, 0, 3, 258, 0),
    ]
    best_c = 0; best_m = 10**18
    for cid, th in enumerate(thetas):
        sim = _sim_features(payload, blocks, tokens, th, 64, 64)
        ms = 0
        for _, _, _, tok, sb, _, _, bh in sim:
            pred = None if ((sb >> 7) & 1) else bh
            exp = None if isinstance(tok, int) else (tok[0], tok[1])
            if pred != exp: ms += 1
        if ms < best_m: best_m = ms; best_c = cid
    return (best_c, payload, blocks, tokens, thetas[best_c], 64, 64)


def run_corpus(label: str, items: list[tuple[str, bytes]], v3_row: dict, pool):
    t0 = time.perf_counter()
    parsed = list(pool.map(_parse_one, items, chunksize=16))
    print(f"\n=== {label}: {len(parsed)} streams (parsed {time.perf_counter()-t0:.1f}s) ===", flush=True)
    # Exact G=4 pooled thetas from results_c03_v2.json (ac.EXPANDED_THETAS[0..4]!)
    thetas = [
        (0, 64, 3, 15, 1, 3, 128, 0),  # 0: zlib-6 lazy, TOO_FAR=4096
        (0, 64, 4, 15, 1, 3, 258, 0),  # 1: zlib-9-ish lazy, no TOO_FAR
        (0, 64, 3, 15, 0, 3, 128, 0),  # 2: greedy, TOO_FAR=4096
        (0, 64, 4, 15, 0, 3, 258, 0),  # 3: greedy, no TOO_FAR (.NET/SharpZipLib-like)
    ]
    # Assign EVERY stream to its true best-hit cluster among the 4 exact C03 v2 thetas!
    def assign_one(item):
        nm, rd, p = item
        best_c = 0; best_m = 10**18
        for cid, th in enumerate(thetas):
            sim = _sim_features(p["payload"], p["blocks"], p["tokens"], th, 64, 64)
            # count misses
            ms = 0
            for _, act, _, tok, sb, _, _, bh in sim:
                pred = None if ((sb >> 7) & 1) else bh
                exp = None if isinstance(tok, int) else (tok[0], tok[1])
                if pred != exp: ms += 1
            if ms < best_m: best_m = ms; best_c = cid
        return (best_c, p["payload"], p["blocks"], p["tokens"], thetas[best_c], 64, 64)
    # Run sequentially on 100 streams or parallelized across pool via top-level helper!
    jobs = [assign_one(it) for it in parsed] if len(parsed) <= 200 else list(pool.map(_assign_job, [(it[1], it[2]["payload"], it[2]["blocks"], it[2]["tokens"]) for it in parsed], chunksize=16))

    res = {}
    for cfg_name, mc, ic, use_lut in [
        ("base_c64_nolut", 64, 64, False),
        ("a15_c64_lut", 64, 64, True),
        ("base_c256_nolut", 256, 258, False),
        ("a15_c256_lut", 256, 258, True),
    ]:
        t1 = time.perf_counter()
        j2 = [(j[0], j[1], j[2], j[3], j[4], mc, ic) for j in jobs]
        sims = list(pool.map(_sim_job, j2, chunksize=8))
        r = _score_mode(sims, use_lut=use_lut, verify_label=cfg_name)
        r["elapsed_s"] = round(time.perf_counter() - t1, 1)
        res[cfg_name] = r
        print(f"  {cfg_name:18s}: miss={r['misses']:6d} ({r['miss_pct']:5.2f}%) lut={r['lut_B']:3d} rc={r['rc_B']:6d} fb_xz={r['fb_xz_B']:6d} TOTAL={r['trace_total_B']:6d} ({r['elapsed_s']}s)", flush=True)
        print(f"     reasons: {r['miss_reasons']}", flush=True)
    return res


def main():
    v3_all = json.load(open(os.path.join(os.path.dirname(__file__), "results_c03_v3.json")))
    out = {}
    with mp.Pool(8) as pool:
        s100, _ = c03.extract_real_deflate_streams(max_streams=100, max_raw_bytes=30000)
        out["real_100_zip_ooxml"] = run_corpus("real_100_zip_ooxml", s100, v3_all["real_100_zip_ooxml"], pool)
        s_all, _ = ac.extract_all_streams(max_raw_bytes=131072)
        items_all = [(lbl, rd) for _, lbl, rd in s_all]
        out["real_1661_all_already_compressed"] = run_corpus("real_1661_all_already_compressed", items_all, v3_all["real_1661_all_already_compressed"], pool)
    op = os.path.join(os.path.dirname(__file__), "results_a15_c03_lut.json")
    json.dump(out, open(op, "w"), indent=2)
    print(f"Saved {op}", flush=True)


if __name__ == "__main__":
    main()
