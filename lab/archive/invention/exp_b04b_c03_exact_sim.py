#!/usr/bin/env python3
"""B04b: C03 Exact Hash-Chain Diagnosis & Head-to-Head vs precomp 0.4.7 (54,241 B).

Tests why C03's initial 10-preset simulator missed 25.3% on the 100 real ZIP/OOXML streams
(81% of misses were tag==1 — already inside the simulator's hash chain!), checking:
  - exact zlib deflate_slow (good_len chain >>= 2, max_lazy, prev_length lazy commit,
    TOO_FAR=4096, 3-byte hash)
  - tie-break >= vs > (keeping older vs newer match), lazy skip, and insert_string depth
  - exact byte totals of pooled G<=4 + persistent RC + C09(fallback) vs precomp+7zz-fb273!
"""
from __future__ import annotations

import collections
import json
import lzma
import math
import os
import struct
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c09_breadth as c09

# (mode: 0=greedy 1=zlib_slow, good_len, max_lazy, nice_len, max_chain, too_far, tie_ge, wbits, skip_ins_len)
# Note: max_chain <= 64 hard DoS cap for fast prototype (note real zlib -6 uses 128, -9 uses 4096;
# we test chain=64 AND chain=256 as ablation to quantify chain-depth mismatch explicitly!).
ZLIB_PRESETS = [
    (1, 8,   16,  128, 64,   4096, 0, 15, 3),    # 0: zlib-6 slow (cap 64)
    (1, 8,   16,  128, 128,  4096, 0, 15, 3),    # 1: zlib-6 slow EXACT (chain=128)
    (1, 32,  258, 258, 256,  4096, 0, 15, 258),  # 2: zlib-9-ish slow (chain=256)
    (1, 4,   4,   16,  16,   4096, 0, 15, 3),    # 3: zlib-4 slow
    (1, 8,   32,  128, 32,   4096, 0, 15, 3),    # 4: zlib-5 slow
    (0, 4,   0,   32,  32,   4096, 0, 15, 32),   # 5: zlib-3 fast
    (0, 32,  0,   258, 128,  0,    1, 15, 258),  # 6: greedy oldest-tie (>=)
    (1, 8,   16,  128, 128,  4096, 1, 15, 3),    # 7: zlib-6 slow, >= tie-break (older)
    (1, 8,   16,  128, 128,  0,    0, 15, 258),  # 8: zlib-6 slow, no TOO_FAR, full insert
    (1, 32,  258, 258, 256,  0,    0, 15, 258),  # 9: SharpZipLib/.NET DeflateStream max
    (0, 4,   0,   128, 128,  0,    0, 15, 258),  # 10: .NET Optimal/Fastest greedy
    (1, 8,   16,  128, 128,  4096, 0, 15, 258),  # 11: zlib-6 slow, full insert
]


def sim_zlib(payload: bytes, blocks: list[dict], tokens: list, preset: tuple) -> list[tuple]:
    mode, good_len, max_lazy, nice_len, max_chain, too_far, tie_ge, wbits, skip_ins = preset
    wsize = 1 << wbits
    head: dict[int, int] = {}
    prev: dict[int, int] = {}
    n = len(payload)

    def ins(p: int) -> None:
        if p + 2 >= n:
            return
        h = (payload[p] << 16) | (payload[p + 1] << 8) | payload[p + 2]
        prev[p] = head.get(h, -1)
        head[h] = p

    def find(p: int, prev_len: int) -> tuple[list[tuple[int, int]], int]:
        if p + 2 >= n:
            return [], 0
        h = (payload[p] << 16) | (payload[p + 1] << 8) | payload[p + 2]
        cur = head.get(h, -1)
        limit = p - wsize if p > wsize else 0
        max_l = min(258, n - p)
        chain = max_chain >> 2 if prev_len >= good_len else max_chain
        best_l = prev_len
        cands: list[tuple[int, int]] = []
        steps = 0
        while cur >= limit and cur >= 0 and steps < chain:
            steps += 1
            dist = p - cur
            ml = c03._match_len(payload, cur, p, max_l)
            if ml >= 3 and not (ml == 3 and too_far and dist > too_far):
                cands.append((ml, dist))
                if (ml >= best_l if tie_ge else ml > best_l):
                    best_l = ml
                if ml >= nice_len:
                    break
            cur = prev.get(cur, -1)
        # Keep zlib's exact first-better selection order at index 0!
        if tie_ge:
            cands.sort(key=lambda t: (-t[0], -t[1]))
        else:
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
    prev_miss = 0
    for blk in blocks:
        if blk["btype"] == 0:
            for k in range(pos, pos + blk["len"]):
                ins(k)
            pos += blk["len"]
            continue
        # Reset? Wait: zlib keeps dict across blocks in same stream!
        lazy_pending = None
        for _ in range(blk["ntok"]):
            tok = tokens[tpos]
            tpos += 1
            cands, steps = find(pos, lazy_pending[0] if lazy_pending else 2)
            best_here = cands[0] if cands else None
            lazy_better = 0
            if mode == 1 and lazy_pending is not None:
                # zlib deflate_slow: compare match at pos vs prev_match at pos-1!
                if best_here is not None and best_here[0] > lazy_pending[0]:
                    # Wait: better match found at pos! Emit literal pos-1 earlier -> here emit pending? No, teacher-forced!
                    pred = best_here
                else:
                    pred = lazy_pending
                lazy_pending = None
            elif mode == 1 and best_here is not None and best_here[0] < max_lazy and pos + 1 < n:
                ins(pos)
                nxt, _ = find(pos + 1, best_here[0])
                if nxt and nxt[0][0] > best_here[0]:
                    lazy_better = 1
                    pred = None
                else:
                    pred = best_here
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


def main() -> None:
    t0 = time.perf_counter()
    streams, _ = c03.extract_real_deflate_streams(max_streams=100, max_raw_bytes=30000)
    parsed = [(nm, rd, c03.parse_deflate_exact(rd)) for nm, rd in streams]
    K = len(parsed)
    tot_tok = sum(len(p["tokens"]) for _, _, p in parsed)

    print(f"Testing {len(ZLIB_PRESETS)} exact zlib/slow presets on {K} real ZIP/OOXML streams ({tot_tok:,} tokens):")
    sim_cache = []
    miss_counts = []
    for ti, pr in enumerate(ZLIB_PRESETS):
        sc = []
        mc = []
        t1 = time.perf_counter()
        for nm, rd, p in parsed:
            ops = sim_zlib(p["payload"], p["blocks"], p["tokens"], pr)
            sc.append(ops)
            mc.append(sum(1 for t, *_ in ops if t != 0))
        sim_cache.append(sc)
        miss_counts.append(mc)
        tot_m = sum(mc)
        t_cnt = collections.Counter(t for ops in sc for t, *_ in ops)
        print(f"  preset {ti:2d} {pr}: misses={tot_m:6d}/{tot_tok} ({100*tot_m/tot_tok:5.2f}%) tags={dict(t_cnt)} [{time.perf_counter()-t1:.2f}s]")

    # Shared P & A
    p_blob = b"".join(struct.pack("<I", len(p["payload"])) + p["payload"] for _, _, p in parsed)
    p_xz = len(lzma.compress(p_blob, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    a_list = [{"blocks": p["blocks"], "end_pad": p["end_pad"]} for _, _, p in parsed]
    a_xz = len(lzma.compress(json.dumps(a_list, separators=(",", ":")).encode("ascii"), format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))

    # Measure best pooled G=1..4 + persistent RC + C09(fallback)!
    for G in (1, 2, 4):
        chosen = []
        while len(chosen) < G:
            j = min((x for x in range(len(ZLIB_PRESETS)) if x not in chosen), key=lambda x: sum(min(miss_counts[c][i] for c in chosen + [x]) for i in range(K)))
            chosen.append(j)
        assign = [min(range(G), key=lambda c: miss_counts[chosen[c]][i]) for i in range(K)]
        rc, fb_xz = c03._encode_trace_adaptive([(assign[i], sim_cache[chosen[assign[i]]][i]) for i in range(K)], persist_across_streams=True)
        cid_b = math.ceil((K * math.ceil(math.log2(max(2, G)))) / 8.0) if G > 1 else 0
        tot = 16 + p_xz + a_xz + 8 * G + cid_b + len(rc) + len(fb_xz)
        mm = sum(miss_counts[chosen[assign[i]]][i] for i in range(K))
        print(f"  C03-zlib G={G} chosen={chosen}: misses={mm} ({100*mm/tot_tok:.2f}%) rc={len(rc)} fb_xz={len(fb_xz)} TOTAL={tot:,} B (vs precomp+7zz 54,241 B: {tot-54241:+d})")
    print(f"Done in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
