#!/usr/bin/env python3
"""
Clean, zero-external-dict bit-level Context Mixing diagnostic on `02_code_file.js` (16 KiB).
Answers:
  1) How close does pure adaptive bit-level CM (orders 0..6 + word + sparse + match + logistic mixer)
     get to PAQ8PX -8 (4,165 B) and cmix -c (4,243 B) with ZERO external dictionary?
  2) Wait: could PAQ8PX -8 / cmix -c's massive -1,800 B lead over PPM-C (6,001 B) & zpaq -m5 (6,101 B)
     be explained by bit-level mixing + MatchModel + WordModel alone?
"""
import math
import time


def stretch(p):
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def squash(x):
    if x > 12.0:
        return 1.0 - 1e-5
    if x < -12.0:
        return 1e-5
    return 1.0 / (1.0 + math.exp(-x))


def run_bit_cm(data, use_mixer=True, lr=0.05):
    n = len(data)
    # State tables: map context key -> [n0, n1]
    t0 = {}
    t1 = {}
    t2 = {}
    t3 = {}
    t4 = {}
    t5 = {}
    t6 = {}
    tw1 = {}
    tw2 = {}
    tsp1 = {}  # skip-1: data[i-2]
    tsp2 = {}  # skip-2: data[i-3]
    tm = {}    # match table: 4-byte hash -> last pos
    tables = [t0, t1, t2, t3, t4, t5, t6, tw1, tw2, tsp1, tsp2]
    nm = len(tables) + 1  # + match model
    # Simple per-order-0-partial-byte-context logistic mixer weights (12 models)
    w_global = [0.15, 0.25, 0.35, 0.45, 0.45, 0.35, 0.25, 0.35, 0.25, 0.2, 0.15, 0.6]
    w_ctx = {}

    h_w1 = 0
    h_w2 = 0
    match_pos = -1
    match_len = 0
    tot_bits = 0.0
    bits_by_half = [0.0, 0.0]

    for i in range(n):
        b = data[i]
        # Update/check match model at byte boundary
        if match_pos >= 0 and i > 0 and data[match_pos - 1] == data[i - 1]:
            match_len = min(match_len + 1, 255)
        else:
            match_len = 0
            match_pos = -1
        if match_len == 0 and i >= 4:
            k4 = data[i - 4:i]
            p4 = tm.get(k4, -1)
            if p4 >= 0:
                match_pos = p4
                match_len = 4
        if i >= 4:
            tm[data[i - 4:i]] = i

        b1 = data[i - 1] if i >= 1 else 0
        b2 = data[i - 2] if i >= 2 else 0
        b3 = data[i - 3] if i >= 3 else 0
        b4 = data[i - 4] if i >= 4 else 0
        b5 = data[i - 5] if i >= 5 else 0
        b6 = data[i - 6] if i >= 6 else 0

        k_prefix = (b1, b2, b3, b4, b5, b6)
        partial = 1
        for bit_i in range(7, -1, -1):
            bit = (b >> bit_i) & 1
            keys = [
                partial,
                (b1, partial),
                (b1, b2, partial),
                (b1, b2, b3, partial),
                (b1, b2, b3, b4, partial),
                (b1, b2, b3, b4, b5, partial),
                (k_prefix, partial),
                (h_w1, partial),
                (h_w2, partial),
                (b2, partial),
                (b3, partial),
            ]
            xs = [0.0] * nm
            ents = [None] * len(tables)
            for mi, (tbl, key) in enumerate(zip(tables, keys)):
                e = tbl.get(key)
                if e is None:
                    p = 0.5
                else:
                    n0, n1 = e
                    p = (n1 + 0.5) / (n0 + n1 + 1.0)
                ents[mi] = e
                xs[mi] = stretch(p)
            # Match model prediction
            if match_pos >= 0 and match_pos < n:
                mb = data[match_pos]
                mp_byte = mb >> (bit_i + 1)
                if mp_byte == (partial & ((1 << (7 - bit_i)) - 1)):
                    mbit = (mb >> bit_i) & 1
                    conf = 1.0 - 0.5 / (1.0 + match_len * 0.5)
                    mp = conf if mbit == 1 else (1.0 - conf)
                    xs[-1] = stretch(mp)
                else:
                    match_pos = -1
                    match_len = 0
                    xs[-1] = 0.0

            if use_mixer:
                wc_k = (b1 >> 5, bit_i)
                wc = w_ctx.get(wc_k)
                if wc is None:
                    wc = list(w_global)
                    w_ctx[wc_k] = wc
                logit = sum(w * x for w, x in zip(wc, xs))
                p_mix = squash(logit)
                err = bit - p_mix
                for mi in range(nm):
                    wc[mi] += lr * err * xs[mi]
                    w_global[mi] += (lr * 0.1) * err * xs[mi]
            else:
                p_mix = squash(sum(xs) / nm)

            cb = -math.log2(p_mix if bit == 1 else (1.0 - p_mix))
            tot_bits += cb
            bits_by_half[0 if i < n // 2 else 1] += cb

            # Update count tables
            for mi, (tbl, key) in enumerate(zip(tables, keys)):
                e = ents[mi]
                if e is None:
                    tbl[key] = [1, 0] if bit == 0 else [0, 1]
                else:
                    e[bit] += 1
                    if e[0] + e[1] > 500:
                        e[0] = (e[0] + 1) >> 1
                        e[1] = (e[1] + 1) >> 1

            partial = (partial << 1) | bit

        # Update word hashes (ASCII ident/digit runs)
        if (65 <= b <= 90) or (97 <= b <= 122) or (48 <= b <= 57) or b in (95, 36):
            h_w1 = ((h_w1 * 131 + b) & 0xFFFFFFFF)
        else:
            if h_w1 != 0:
                h_w2 = h_w1
                h_w1 = 0

        if match_pos >= 0:
            match_pos += 1

    return tot_bits / 8.0, bits_by_half[0] / 8.0, bits_by_half[1] / 8.0


def main():
    p = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/all4_calib_v1/02_code_file.js"
    d = open(p, "rb").read()
    t0 = time.time()
    tot, h1, h2 = run_bit_cm(d, use_mixer=True, lr=0.04)
    print(f"02_code_file.js (16,384 B) Pure bit-level CM (0..6 + word + sparse + match, ZERO dict): {tot:.1f} B (h1={h1:.1f}, h2={h2:.1f}) [{time.time()-t0:.1f}s]")
    # Also test WITHOUT match model? Just check!
    # Also test echarts 64K? Only ~4s!
    p2 = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/ordinary_folder/src/js/echarts.min.js"
    d2 = open(p2, "rb").read()[:65536]
    t0 = time.time()
    tot2, h21, h22 = run_bit_cm(d2, use_mixer=True, lr=0.04)
    print(f"echarts_64K (65,536 B) Pure bit-level CM (ZERO dict): {tot2:.1f} B (h1={h21:.1f}, h2={h22:.1f}) [{time.time()-t0:.1f}s]")
    # Wait: check 02_code_file.js on 0..2048 vs 2048..16384!
    tot_hdr, _, _ = run_bit_cm(d[:2048], use_mixer=True, lr=0.04)
    tot_js, _, _ = run_bit_cm(d[2048:], use_mixer=True, lr=0.04)
    print(f"  split: hdr(2048)={tot_hdr:.1f} B, js(14336)={tot_js:.1f} B, sum={tot_hdr+tot_js:.1f} B")


if __name__ == "__main__":
    main()
