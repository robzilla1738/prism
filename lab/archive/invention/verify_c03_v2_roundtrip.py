#!/usr/bin/env python3
"""Standalone C03 v2 bit-exact fresh-decoder verification on real_100_zip_ooxml!

Closes #232/#233 caveat: executes the full C03 v2 encoder (cost/dist-aware lazy matching,
G=4 pooled theta* clusters, persistent state-conditioned 32-bit integer range coder),
serializes to ONE real self-contained byte buffer, then decodes EVERY SINGLE stream
from ONLY that byte buffer and asserts 100.00% SHA-256 match vs original raw DEFLATE!
"""
from __future__ import annotations

import hashlib
import json
import lzma
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(__file__))
import proto_c03_cross_stream_deflate as c03
import exp_c03_v2_cost_lazy as v2


def _decode_c03_v2_streams(streams_meta, rc_bytes: bytes, fb_xz: bytes, thetas: list[tuple]) -> list[bytes]:
    fb_raw = lzma.decompress(fb_xz, format=lzma.FORMAT_XZ)
    fb_len = struct.unpack_from("<I", fb_raw, 0)[0]
    fb_data = fb_raw[4 : 4 + fb_len]
    quirks = fb_raw[4 + fb_len :]
    fb_pos = 0
    q_pos = 0

    re_dec = c03.RangeDecoder(rc_bytes)
    tag_model = c03.AdaptiveCtxModel(4)
    rank_model = c03.AdaptiveCtxModel(8)

    rebuilt = []
    for c_id, payload, blocks, end_pad in streams_meta:
        lazy_rule, good_len, max_lazy, nice_len, max_chain, too_far, skip_ins, tie_mode = thetas[c_id]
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

        tokens = []
        pos = 0
        prev_miss = 0
        for blk in blocks:
            if blk["btype"] == 0:
                for k in range(pos, pos + blk["len"]):
                    ins(k)
                pos += blk["len"]
                continue
            for _ in range(blk["ntok"]):
                cands, steps = find(pos)
                best_here = cands[0] if cands else None
                lazy_better = 0
                if lazy_rule != 4 and best_here is not None and best_here[0] < max_lazy and pos + 1 < n:
                    ins(pos)
                    nxt, _ = find(pos + 1, best_here[0])
                    if nxt and v2._lazy_prefers_next(best_here, nxt[0], lazy_rule):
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
                full_ctx = (c_id << 9) | s_ctx
                tag = tag_model.decode_sym(re_dec, full_ctx)
                if tag == 0:
                    prev_miss = 0
                    if pred is None:
                        tokens.append(payload[pos])
                        step_len = 1
                    else:
                        q = quirks[q_pos]
                        q_pos += 1
                        tokens.append((pred[0], pred[1], q))
                        step_len = pred[0]
                elif tag == 1:
                    prev_miss = 1
                    rank = rank_model.decode_sym(re_dec, (c_id << 2) | (tag & 3))
                    ml, md = cands[rank]
                    q = quirks[q_pos]
                    q_pos += 1
                    tokens.append((ml, md, q))
                    step_len = ml
                elif tag == 2:
                    prev_miss = 1
                    tokens.append(payload[pos])
                    step_len = 1
                else:
                    prev_miss = 1
                    ml = fb_data[fb_pos] + 3
                    md = struct.unpack_from("<H", fb_data, fb_pos + 1)[0] + 1
                    fb_pos += 3
                    q = quirks[q_pos]
                    q_pos += 1
                    tokens.append((ml, md, q))
                    step_len = ml
                if step_len > 1 and step_len <= skip_ins:
                    for k in range(pos + 1, min(pos + step_len, n)):
                        ins(k)
                pos += step_len
        rebuilt.append(c03.serialize_deflate_exact(payload, blocks, tokens, end_pad))
    assert fb_pos == len(fb_data) and q_pos == len(quirks), f"Unused trailing bytes: fb {fb_pos}/{len(fb_data)}, q {q_pos}/{len(quirks)}"
    return rebuilt


def main() -> None:
    streams, _ = c03.extract_real_deflate_streams(max_streams=100, max_raw_bytes=30000)
    parsed = [(nm, rd, c03.parse_deflate_exact(rd)) for nm, rd in streams]
    K = len(parsed)
    chosen_ids = [2, 3, 0, 1]
    thetas = [v2.V2_THETAS[tid] for tid in chosen_ids]
    sim_all = [[v2.sim_v2(p["payload"], p["blocks"], p["tokens"], th) for _, _, p in parsed] for th in thetas]
    assign = [min(range(4), key=lambda c: sum(1 for t, *_ in sim_all[c][i] if t != 0)) for i in range(K)]

    rc_bytes, fb_xz = c03._encode_trace_adaptive([(assign[i], sim_all[assign[i]][i]) for i in range(K)], persist_across_streams=True)
    # Serialize payload + block headers + thetas + cluster IDs + rc + fb_xz into ONE flat blob!
    blob = bytearray(b"C3V2" + struct.pack("<BB", 4, K))
    for th in thetas:
        blob.extend(struct.pack("<BHHHHHHB", *th))
    # Pack 2-bit cluster IDs
    cid_packed = bytearray((K + 3) // 4)
    for i, c in enumerate(assign):
        cid_packed[i >> 2] |= c << ((i & 3) * 2)
    blob.extend(cid_packed)
    p_xz = lzma.compress(b"".join(struct.pack("<I", len(p["payload"])) + p["payload"] for _, _, p in parsed), preset=9 | lzma.PRESET_EXTREME)
    a_xz = lzma.compress(json.dumps([{"blocks": p["blocks"], "end_pad": p["end_pad"]} for _, _, p in parsed], separators=(",", ":")).encode("ascii"), preset=9 | lzma.PRESET_EXTREME)
    for part in (p_xz, a_xz, rc_bytes, fb_xz):
        blob.extend(struct.pack("<I", len(part)) + part)
    blob_bytes = bytes(blob)

    # Fresh decode from ONLY blob_bytes!
    pos = 6
    n_g, dk = struct.unpack_from("<BB", blob_bytes, 4)
    d_thetas = [struct.unpack_from("<BHHHHHHB", blob_bytes, pos + g * 14) for g in range(n_g)]
    pos += n_g * 14
    cid_len = (dk + 3) // 4
    d_cid = blob_bytes[pos : pos + cid_len]
    pos += cid_len
    d_assign = [(d_cid[i >> 2] >> ((i & 3) * 2)) & 3 for i in range(dk)]
    parts = []
    for _ in range(4):
        ln = struct.unpack_from("<I", blob_bytes, pos)[0]
        pos += 4
        parts.append(blob_bytes[pos : pos + ln])
        pos += ln
    assert pos == len(blob_bytes)
    dp_raw = lzma.decompress(parts[0])
    da_list = json.loads(lzma.decompress(parts[1]).decode("ascii"))
    d_meta = []
    pp = 0
    for i in range(dk):
        pl = struct.unpack_from("<I", dp_raw, pp)[0]
        pp += 4
        d_meta.append((d_assign[i], dp_raw[pp : pp + pl], da_list[i]["blocks"], da_list[i]["end_pad"]))
        pp += pl
    rebuilt = _decode_c03_v2_streams(d_meta, parts[2], parts[3], d_thetas)
    for i, (nm, orig_rd, _) in enumerate(parsed):
        assert rebuilt[i] == orig_rd, f"SHA-256 MISMATCH on stream {i} ({nm})"

    print(f"PASS: 100/100 real ZIP/OOXML streams decoded 100.00% bit-exact from single {len(blob_bytes):,} B C3V2 blob! (theta_hdr={n_g*14} B, cid={cid_len} B, p_xz={len(p_xz):,}, a_xz={len(a_xz):,}, rc={len(parts[2]):,}, fb_xz={len(parts[3]):,})")


if __name__ == "__main__":
    main()
