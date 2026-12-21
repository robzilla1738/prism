#!/usr/bin/env python3
"""Quick Cycle 3 C03 v3b test: keep TOO_FAR only for pred_base, NOT for candidate collector!
Tests whether 15,825 filtered ml==3,dist>4096 candidates drop real_1661 fb_xz by ~36 KB at 0 header cost!"""
from __future__ import annotations

import json
import lzma
import multiprocessing as mp
import os
import struct
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c03_full_ac as ac
import exp_c03_v2_cost_lazy as v2


def _parse_one(it):
    return (it[0], it[1], c03.parse_deflate_exact(it[1]))


def _sim_cand(args):
    payload, blocks, tokens, thetas, drop_toofar_in_cands = args

    def run_th(th):
        lazy_rule, good_len, max_lazy, nice_len, max_chain, too_far, skip_ins, tie_mode = th
        head: dict[int, int] = {}
        prev: dict[int, int] = {}
        n = len(payload)
        wsize = 32768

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
                if ml >= 3 and (drop_toofar_in_cands or not (ml == 3 and too_far and dist > too_far)):
                    cands.append((ml, dist))
                    if ml >= nice_len:
                        break
                cur = prev.get(cur, -1)
            cands.sort(key=lambda t: (-t[0], t[1]))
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
        pm = 0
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
                best_pred = None
                for c in cands:
                    if not (c[0] == 3 and too_far and c[1] > too_far):
                        best_pred = c
                        break
                lb = 0
                if lazy_rule != 4 and best_pred is not None and best_pred[0] < max_lazy and pos + 1 < n:
                    ins(pos)
                    nxt, _ = find(pos + 1, best_pred[0])
                    np = None
                    for c in nxt:
                        if not (c[0] == 3 and too_far and c[1] > too_far):
                            np = c
                            break
                    if np and v2._lazy_prefers_next(best_pred, np, lazy_rule):
                        lb = 1
                    pred = None if lb else best_pred
                else:
                    pred = best_pred
                    ins(pos)
                pim = 1 if pred is not None else 0
                plb = 0 if pred is None else (0 if pred[0] <= 3 else (1 if pred[0] <= 8 else (2 if pred[0] <= 20 else 3)))
                chb = 0 if steps == 0 else (1 if steps == 1 else (2 if steps <= 7 else 3))
                nt = 1 if (len(cands) >= 2 and cands[0][0] - cands[1][0] <= 1) else 0
                db = 0 if pred is None else (1 if pred[1] <= 1024 else 2)
                sctx = (pim << 8) | (lb << 7) | (nt << 6) | (pm << 5) | (plb << 3) | (chb << 1) | (1 if db >= 2 else 0)
                if isinstance(tok, int):
                    tag, rank = (0, 0) if pred is None else (2, 0)
                    sl = 1
                else:
                    ml, md, _ = tok
                    if pred is not None and pred == (ml, md):
                        tag, rank = 0, 0
                    else:
                        found = -1
                        for ri, c in enumerate(cands):
                            if c == (ml, md):
                                found = ri
                                break
                        tag, rank = (1, found) if found >= 0 else (3, 0)
                    sl = ml
                pm = 0 if tag == 0 else 1
                out.append((tag, rank, sctx, tok))
                if sl > 1 and sl <= skip_ins:
                    for k in range(pos + 1, min(pos + sl, n)):
                        ins(k)
                pos += sl
        return out

    best_c = 0
    best_m = 10**18
    best_o = None
    for ci, th in enumerate(thetas):
        o = run_th(th)
        ms = sum(1 for t in o if t[0] != 0)
        if ms < best_m:
            best_m = ms
            best_c = ci
            best_o = o
    return (best_c, best_o)


def _score(res):
    re_enc = c03.RangeEncoder()
    tm = c03.AdaptiveCtxModel(4)
    rm = c03.AdaptiveCtxModel(8)
    fb = bytearray()
    qk = bytearray()
    th = Counter()
    for cid, o in res:
        for tag, rank, sctx, tok in o:
            th[tag] += 1
            tm.encode_sym(re_enc, (cid << 9) | sctx, tag)
            if not isinstance(tok, int):
                qk.append(tok[2])
            if tag == 1:
                rm.encode_sym(re_enc, (cid << 2) | 1, rank)
            elif tag == 3:
                ml, md, _ = tok
                fb.extend(struct.pack("<BH", ml - 3, md - 1))
    rc = re_enc.finish()
    fbb = struct.pack("<I", len(fb)) + bytes(fb) + bytes(qk)
    fx = lzma.compress(fbb, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)
    return {
        "miss": sum(th.values()) - th[0],
        "tag1": th[1],
        "tag2": th[2],
        "tag3": th[3],
        "rc_B": len(rc),
        "fb_raw_B": len(fb),
        "fb_xz_B": len(fx),
        "TOTAL_B": len(rc) + len(fx),
    }


def main():
    out = {}
    with mp.Pool(8) as pool:
        s_all, _ = ac.extract_all_streams(max_raw_bytes=131072)
        parsed = list(pool.map(_parse_one, [(lbl, rd) for _, lbl, rd in s_all], chunksize=16))
        thetas = [v2.V2_THETAS[i] for i in [0, 1, 3, 2]]
        for drop in (False, True):
            t0 = time.perf_counter()
            jobs = [(p["payload"], p["blocks"], p["tokens"], thetas, drop) for _, _, p in parsed]
            res = list(pool.map(_sim_cand, jobs, chunksize=8))
            sc = _score(res)
            sc["elapsed_s"] = round(time.perf_counter() - t0, 1)
            out[f"real_1661_drop_toofar={drop}"] = sc
            print(f"real_1661 drop_toofar_in_cands={str(drop):5s}: {sc}", flush=True)
    op = os.path.join(os.path.dirname(__file__), "results_c03_v3b_toofar.json")
    json.dump(out, open(op, "w"), indent=2)
    print(f"Saved {op}", flush=True)


if __name__ == "__main__":
    main()
