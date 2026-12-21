#!/usr/bin/env python3
"""C03 Prototype: Cross-Stream Encoder-Simulator Parameter Inference
+ Persistent State-Conditioned Decision Residual Coding.

Strictly tests @arch-prior-art's surviving narrow originality delta:
  - Single-stream DEFLATE peeling/estimation is prior art (preflate/preflate-rs/Precomp).
  - ONLY cross-stream pooled encoder clusters theta* (G <= 4) + persistent adaptive
    state-conditioned residual probability tables P(r_t | c_i, s_t) across streams
    with UNRELATED plaintexts is claimed as C03!

Features:
  - 100% pure-Python bit-exact RFC 1951 DEFLATE parser + reserializer (LSB-first)
    preserving stored/fixed/dynamic blocks, exact CL-RLE ops, quirky len=258 codes,
    and final trailing pad bits!
  - Deterministic integer 32-bit range coder (REAL serialized bytes, exact round-trip!)
  - Hard decode CPU safety cap: max_chain <= 64 steps/position (#181 DoS guard!)
  - Compares exact TOTAL bytes (incl. payloads P, block/tree metadata A, theta*, c_i,
    framing, and CRC32C) AND trace-only bytes against:
      (1) raw_streams_xz9e (no peeling)
      (2) indep_default_solid_xz9e (default zlib-6 predictor + solid xz -9e of traces)
      (3) indep_per_stream_theta_reset (per-stream theta_i charged 8 B each, coder reset)
      (4) C03 (pooled G<=4 theta* clusters + persistent cross-stream state-conditioned coder)
  - Verifies 100% byte-exact SHA-256 reconstruction of EVERY stream!
"""
from __future__ import annotations

import collections
import hashlib
import json
import lzma
import math
import os
import random
import re
import struct
import time
import zipfile
import zlib

MAGIC = b"C03D"
VERSION = 1
AC_ROOT = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1/already_compressed"

# RFC 1951 tables
CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
LEN_BASE = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]
LEN_EXTRA = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
]
DIST_BASE = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
]
DIST_EXTRA = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]


def _bit_rev(code: int, nbits: int) -> int:
    r = 0
    for _ in range(nbits):
        r = (r << 1) | (code & 1)
        code >>= 1
    return r


class BitReader:
    __slots__ = ("data", "byte_pos", "buf", "nbits")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.byte_pos = 0
        self.buf = 0
        self.nbits = 0

    def read(self, k: int) -> int:
        while self.nbits < k:
            if self.byte_pos >= len(self.data):
                raise EOFError("Truncated deflate stream")
            self.buf |= self.data[self.byte_pos] << self.nbits
            self.byte_pos += 1
            self.nbits += 8
        val = self.buf & ((1 << k) - 1)
        self.buf >>= k
        self.nbits -= k
        return val

    def align_byte_raw(self) -> tuple[int, int]:
        # Roll back any prefetched full bytes before aligning to byte boundary
        extra_bytes = self.nbits >> 3
        if extra_bytes:
            self.byte_pos -= extra_bytes
            self.nbits &= 7
            self.buf &= (1 << self.nbits) - 1
        n_pad = self.nbits
        pad_val = self.buf
        self.buf = 0
        self.nbits = 0
        return n_pad, pad_val

    def read_aligned_bytes(self, n: int) -> bytes:
        assert self.nbits == 0
        end = self.byte_pos + n
        if end > len(self.data):
            raise EOFError("Truncated stored block")
        res = self.data[self.byte_pos : end]
        self.byte_pos = end
        return res


class BitWriter:
    __slots__ = ("out", "buf", "nbits")

    def __init__(self) -> None:
        self.out = bytearray()
        self.buf = 0
        self.nbits = 0

    def write(self, val: int, k: int) -> None:
        if k == 0:
            return
        self.buf |= (val & ((1 << k) - 1)) << self.nbits
        self.nbits += k
        while self.nbits >= 8:
            self.out.append(self.buf & 0xFF)
            self.buf >>= 8
            self.nbits -= 8

    def write_aligned_bytes(self, b: bytes) -> None:
        assert self.nbits == 0
        self.out.extend(b)

    def finish(self, n_pad: int | None = 0, pad_val: int = 0) -> bytes:
        if self.nbits > 0:
            need = 8 - self.nbits
            if n_pad is not None:
                assert n_pad == need
            self.write(pad_val, need)
        return bytes(self.out)


def _build_huff_table(lengths: list[int]) -> tuple[list[tuple[int, int]], dict[int, int], int]:
    """Return (enc[(rev_code, nbits)], dec_table_dict[(rev_code_len)], max_bits).
    Uses flat lookup table sized 1 << max_bits for fast LSB-first decoding."""
    max_bits = max(lengths) if lengths else 0
    if max_bits == 0:
        return [(0, 0)] * len(lengths), {}, 0
    bl_count = [0] * (max_bits + 1)
    for l in lengths:
        if l:
            bl_count[l] += 1
    next_code = [0] * (max_bits + 1)
    code = 0
    for bits in range(1, max_bits + 1):
        code = (code + bl_count[bits - 1]) << 1
        next_code[bits] = code
    enc = [(0, 0)] * len(lengths)
    dec_map: dict[int, int] = {}
    for sym, l in enumerate(lengths):
        if l:
            c = next_code[l]
            rc = _bit_rev(c, l)
            enc[sym] = (rc, l)
            next_code[l] += 1
            # Store (sym << 5) | l at every padded entry in flat dict? Use list later if hot
            step = 1 << l
            entry = (sym << 5) | l
            for idx in range(rc, 1 << max_bits, step):
                dec_map[idx] = entry
    return enc, dec_map, max_bits


def _build_huff_fast(lengths: list[int]) -> tuple[list[tuple[int, int]], list[int], int]:
    max_bits = max(lengths) if lengths else 0
    if max_bits == 0:
        return [(0, 0)] * len(lengths), [], 0
    bl_count = [0] * (max_bits + 1)
    for l in lengths:
        if l:
            bl_count[l] += 1
    next_code = [0] * (max_bits + 1)
    code = 0
    for bits in range(1, max_bits + 1):
        code = (code + bl_count[bits - 1]) << 1
        next_code[bits] = code
    enc = [(0, 0)] * len(lengths)
    table = [0] * (1 << max_bits)
    for sym, l in enumerate(lengths):
        if l:
            c = next_code[l]
            rc = _bit_rev(c, l)
            enc[sym] = (rc, l)
            next_code[l] += 1
            step = 1 << l
            entry = (sym << 5) | l
            for idx in range(rc, 1 << max_bits, step):
                table[idx] = entry
    return enc, table, max_bits


FIXED_LL_LEN = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8
FIXED_D_LEN = [5] * 32
FIXED_LL_ENC, FIXED_LL_DEC, FIXED_LL_MAX = _build_huff_fast(FIXED_LL_LEN)
FIXED_D_ENC, FIXED_D_DEC, FIXED_D_MAX = _build_huff_fast(FIXED_D_LEN)


def _read_sym(br: BitReader, table: list[int], max_bits: int) -> int:
    data = br.data
    blen = len(data)
    while br.nbits < max_bits and br.byte_pos < blen:
        br.buf |= data[br.byte_pos] << br.nbits
        br.byte_pos += 1
        br.nbits += 8
    entry = table[br.buf & ((1 << max_bits) - 1)]
    l = entry & 31
    if l == 0 or l > br.nbits:
        raise ValueError("Invalid Huffman code")
    br.buf >>= l
    br.nbits -= l
    return entry >> 5


def parse_deflate_exact(raw_deflate: bytes) -> dict:
    """Bit-exact RFC 1951 parser preserving payload P, LZ tokens, block headers A, & pad bits."""
    br = BitReader(raw_deflate)
    payload = bytearray()
    blocks = []
    tokens_all = []  # flat list: int(0..255) for literal, or (length, dist, quirk_flags) for match!
    # quirk_flags bit0=1 means length==258 encoded via len_sym=284+extra31 instead of 285!

    while True:
        bfinal = br.read(1)
        btype = br.read(2)
        if btype == 0:
            n_pad, pad_val = br.align_byte_raw()
            ln = br.read(16)
            nln = br.read(16)
            if (ln ^ 0xFFFF) != nln:
                raise ValueError("Stored LEN/NLEN mismatch")
            bdata = br.read_aligned_bytes(ln)
            payload.extend(bdata)
            blocks.append({"bfinal": bfinal, "btype": 0, "pad": [n_pad, pad_val], "len": ln})
        elif btype in (1, 2):
            if btype == 1:
                ll_enc, ll_dec, ll_max = FIXED_LL_ENC, FIXED_LL_DEC, FIXED_LL_MAX
                d_enc, d_dec, d_max = FIXED_D_ENC, FIXED_D_DEC, FIXED_D_MAX
                hdr = None
            else:
                hlit = br.read(5)
                hdist = br.read(5)
                hclen = br.read(4)
                n_ll = hlit + 257
                n_d = hdist + 1
                n_cl = hclen + 4
                cl_lens = [0] * 19
                for i in range(n_cl):
                    cl_lens[CL_ORDER[i]] = br.read(3)
                _, cl_dec, cl_max = _build_huff_fast(cl_lens)
                if cl_max == 0:
                    raise ValueError("Empty CL tree")
                all_lens: list[int] = []
                cl_ops: list[list[int]] = []
                need = n_ll + n_d
                while len(all_lens) < need:
                    sym = _read_sym(br, cl_dec, cl_max)
                    if sym < 16:
                        all_lens.append(sym)
                        cl_ops.append([sym, 0])
                    elif sym == 16:
                        ex = br.read(2)
                        rep = 3 + ex
                        prev = all_lens[-1]
                        all_lens.extend([prev] * rep)
                        cl_ops.append([16, ex])
                    elif sym == 17:
                        ex = br.read(3)
                        rep = 3 + ex
                        all_lens.extend([0] * rep)
                        cl_ops.append([17, ex])
                    else:
                        ex = br.read(7)
                        rep = 11 + ex
                        all_lens.extend([0] * rep)
                        cl_ops.append([18, ex])
                if len(all_lens) != need:
                    raise ValueError("Overshot code lengths")
                ll_lens = all_lens[:n_ll]
                d_lens = all_lens[n_ll:]
                ll_enc, ll_dec, ll_max = _build_huff_fast(ll_lens)
                d_enc, d_dec, d_max = _build_huff_fast(d_lens)
                hdr = {"hlit": hlit, "hdist": hdist, "hclen": hclen, "cl_lens_raw": [cl_lens[CL_ORDER[i]] for i in range(n_cl)], "cl_ops": cl_ops}

            ntok = 0
            while True:
                sym = _read_sym(br, ll_dec, ll_max)
                if sym < 256:
                    payload.append(sym)
                    tokens_all.append(sym)
                    ntok += 1
                elif sym == 256:
                    break
                else:
                    li = sym - 257
                    l_ex = LEN_EXTRA[li]
                    extra_v = br.read(l_ex) if l_ex else 0
                    mlen = LEN_BASE[li] + extra_v
                    quirk = 1 if (sym == 284 and extra_v == 31) else 0
                    if d_max == 0:
                        raise ValueError("Distance symbol with empty dist tree")
                    dsym = _read_sym(br, d_dec, d_max)
                    d_ex = DIST_EXTRA[dsym]
                    mdist = DIST_BASE[dsym] + (br.read(d_ex) if d_ex else 0)
                    if mdist > len(payload):
                        raise ValueError("Distance beyond payload start")
                    # Copy with overlap support
                    start = len(payload) - mdist
                    if mdist >= mlen:
                        payload.extend(payload[start : start + mlen])
                    else:
                        for k in range(mlen):
                            payload.append(payload[start + k])
                    tokens_all.append((mlen, mdist, quirk))
                    ntok += 1
            blocks.append({"bfinal": bfinal, "btype": btype, "ntok": ntok, "hdr": hdr})
        else:
            raise ValueError("Reserved btype 3")
        if bfinal:
            break

    n_pad = br.nbits & 7
    # Pop any whole extra bytes prefetched past final EOB by _read_sym!
    extra_bytes = br.nbits >> 3
    consumed_len = br.byte_pos - extra_bytes
    end_pad_len = n_pad
    end_pad_val = br.buf & ((1 << end_pad_len) - 1) if end_pad_len else 0
    if consumed_len != len(raw_deflate):
        raise ValueError(f"Trailing bytes after deflate end: {consumed_len} != {len(raw_deflate)}")
    return {
        "payload": bytes(payload),
        "blocks": blocks,
        "tokens": tokens_all,
        "end_pad": [end_pad_len, end_pad_val],
    }


def _len_to_sym_extra(mlen: int, quirk: int) -> tuple[int, int, int]:
    if mlen == 258:
        if quirk == 1:
            return 284, 31, 5
        return 285, 0, 0
    for i in range(28):
        lo = LEN_BASE[i]
        hi = lo + (1 << LEN_EXTRA[i]) - 1
        if lo <= mlen <= hi:
            return 257 + i, mlen - lo, LEN_EXTRA[i]
    raise ValueError(f"Bad len {mlen}")


def _dist_to_sym_extra(mdist: int) -> tuple[int, int, int]:
    for i in range(30):
        lo = DIST_BASE[i]
        hi = lo + (1 << DIST_EXTRA[i]) - 1
        if lo <= mdist <= hi:
            return i, mdist - lo, DIST_EXTRA[i]
    raise ValueError(f"Bad dist {mdist}")


def serialize_deflate_exact(payload: bytes, blocks: list[dict], tokens: list, end_pad: list[int] | None) -> bytes:
    bw = BitWriter()
    ppos = 0
    tpos = 0
    for blk in blocks:
        bw.write(blk["bfinal"], 1)
        btype = blk["btype"]
        bw.write(btype, 2)
        if btype == 0:
            n_pad, pad_val = blk["pad"]
            bw.write(pad_val, n_pad)
            ln = blk["len"]
            bw.write(ln, 16)
            bw.write(ln ^ 0xFFFF, 16)
            bw.write_aligned_bytes(payload[ppos : ppos + ln])
            ppos += ln
        else:
            if btype == 1:
                ll_enc = FIXED_LL_ENC
                d_enc = FIXED_D_ENC
            else:
                hdr = blk["hdr"]
                hlit, hdist, hclen = hdr["hlit"], hdr["hdist"], hdr["hclen"]
                bw.write(hlit, 5)
                bw.write(hdist, 5)
                bw.write(hclen, 4)
                cl_lens = [0] * 19
                for i, v in enumerate(hdr["cl_lens_raw"]):
                    bw.write(v, 3)
                    cl_lens[CL_ORDER[i]] = v
                cl_enc, _, _ = _build_huff_fast(cl_lens)
                all_lens: list[int] = []
                for sym, ex in hdr["cl_ops"]:
                    c, l = cl_enc[sym]
                    bw.write(c, l)
                    if sym < 16:
                        all_lens.append(sym)
                    elif sym == 16:
                        bw.write(ex, 2)
                        all_lens.extend([all_lens[-1]] * (3 + ex))
                    elif sym == 17:
                        bw.write(ex, 3)
                        all_lens.extend([0] * (3 + ex))
                    else:
                        bw.write(ex, 7)
                        all_lens.extend([0] * (11 + ex))
                n_ll = hlit + 257
                ll_enc, _, _ = _build_huff_fast(all_lens[:n_ll])
                d_enc, _, _ = _build_huff_fast(all_lens[n_ll:])
            for _ in range(blk["ntok"]):
                tok = tokens[tpos]
                tpos += 1
                if isinstance(tok, int):
                    c, l = ll_enc[tok]
                    bw.write(c, l)
                    ppos += 1
                else:
                    mlen, mdist, quirk = tok
                    lsym, lex, lnb = _len_to_sym_extra(mlen, quirk)
                    c, l = ll_enc[lsym]
                    bw.write(c, l)
                    bw.write(lex, lnb)
                    dsym, dex, dnb = _dist_to_sym_extra(mdist)
                    c, l = d_enc[dsym]
                    bw.write(c, l)
                    bw.write(dex, dnb)
                    ppos += mlen
            c, l = ll_enc[256]
            bw.write(c, l)
    if end_pad is None:
        return bw.finish(None, 0)
    return bw.finish(end_pad[0], end_pad[1])


# ---------------------------------------------------------------------------
# Parameterized Encoder Simulator Sim(theta, payload) — packed in 8 bytes!
# Hard decode CPU cap: max_chain <= 64 steps per byte position (#181)!
# ---------------------------------------------------------------------------

def pack_theta(th: tuple) -> bytes:
    mode, max_chain, too_far_idx, wbits, lazy_mode, min_len, nice_len, tie_flag = th
    return struct.pack("<BBBBBBBB", mode, max_chain, too_far_idx, wbits, lazy_mode, min_len, nice_len, tie_flag)


TOO_FAR_VALS = [0, 256, 1024, 4096, 32768]


def _match_len(payload: bytes, a: int, b: int, max_l: int) -> int:
    # Fast slice comparison in Python
    if payload[a] != payload[b] or payload[a + 1] != payload[b + 1] or payload[a + 2] != payload[b + 2]:
        return 0
    l = 3
    # Jump by 8 bytes where equal for speed
    while l + 8 <= max_l and payload[a + l : a + l + 8] == payload[b + l : b + l + 8]:
        l += 8
    while l < max_l and payload[a + l] == payload[b + l]:
        l += 1
    return l


def simulate_stream_decisions(payload: bytes, blocks: list[dict], tokens: list, theta: tuple) -> list[tuple]:
    """Teacher-forced lockstep simulation returning per-token (actual_tag, rank, s_ctx, actual_tok, pred_tok).
    Tag:
      0 = exact match with Sim's top prediction (d_hat_0)
      1 = alternate match in Sim's top-8 ranked chain (rank 1..7)
      2 = Sim predicted match, actual is literal
      3 = literal predicted but actual is match, OR match not in top-8 chain
    """
    mode, max_chain, too_far_idx, wbits, lazy_mode, min_len, nice_len, tie_flag = theta
    max_chain = min(max_chain, 64)  # hard DoS cap!
    wsize = 1 << wbits
    too_far = TOO_FAR_VALS[too_far_idx]

    head: dict[int, int] = {}
    prev: dict[int, int] = {}  # sparse dict saves memory for small streams

    def insert_hash(pos: int) -> None:
        if pos + 2 >= len(payload):
            return
        h = (payload[pos] << 16) | (payload[pos + 1] << 8) | payload[pos + 2]
        prev[pos] = head.get(h, -1)
        head[h] = pos

    def get_candidates(pos: int) -> tuple[list[tuple[int, int]], int]:
        if pos + 2 >= len(payload):
            return [], 0
        h = (payload[pos] << 16) | (payload[pos + 1] << 8) | payload[pos + 2]
        cur = head.get(h, -1)
        limit = pos - wsize if pos > wsize else 0
        max_l = min(258, len(payload) - pos)
        cands: list[tuple[int, int]] = []
        steps = 0
        while cur >= limit and cur >= 0 and steps < max_chain:
            steps += 1
            dist = pos - cur
            ml = _match_len(payload, cur, pos, max_l)
            if ml >= min_len and not (ml == 3 and too_far and dist > too_far):
                cands.append((ml, dist))
                if ml >= nice_len:
                    break
            cur = prev.get(cur, -1)
        # Sort by simulator's tie-break rule!
        if tie_flag == 0:
            cands.sort(key=lambda t: (-t[0], t[1]))      # prefer longest, then nearest dist
        elif tie_flag == 1:
            cands.sort(key=lambda t: (-t[0], -t[1]))     # quirky: prefer longest, then farthest dist
        else:
            cands.sort(key=lambda t: (-(t[0] if t[1] <= 1024 else t[0] - 1), t[1]))  # distance-biased
        # Deduplicate exact (len, dist)
        uniq: list[tuple[int, int]] = []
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
            # Optional lazy lookahead check (does pos+1 offer a strictly better match?)
            lazy_better = 0
            if lazy_mode and best_here is not None and pos + 1 < n and best_here[0] < nice_len:
                insert_hash(pos)
                nxt_cands, _ = get_candidates(pos + 1)
                if nxt_cands and nxt_cands[0][0] > best_here[0]:
                    lazy_better = 1
                pred = None if lazy_better else best_here
            else:
                pred = best_here
                insert_hash(pos)

            # Build simulator internal state s_ctx (small discrete ID for adaptive coder!)
            pred_is_match = 1 if pred is not None else 0
            p_len_b = 0 if pred is None else (0 if pred[0] <= 3 else (1 if pred[0] <= 8 else (2 if pred[0] <= 20 else 3)))
            ch_b = 0 if steps == 0 else (1 if steps == 1 else (2 if steps <= 7 else 3))
            near_tie = 1 if (len(cands) >= 2 and cands[0][0] - cands[1][0] <= 1) else 0
            dist_b = 0 if pred is None else (1 if pred[1] <= 1024 else (2 if pred[1] <= 4096 else 3))
            # State ID in 0..511 (9 bits!)
            s_ctx = (
                (pred_is_match << 8)
                | (lazy_better << 7)
                | (near_tie << 6)
                | (prev_miss << 5)
                | (p_len_b << 3)
                | (ch_b << 1)
                | (1 if dist_b >= 2 else 0)
            )

            # Compare actual token against prediction & candidate list
            if isinstance(tok, int):
                if pred is None:
                    tag, rank = 0, 0
                    prev_miss = 0
                else:
                    tag, rank = 2, 0
                    prev_miss = 1
                step_len = 1
            else:
                ml, md, _ = tok
                assert 3 <= ml <= 258 and 1 <= md <= 32768
                if pred is not None and pred == (ml, md):
                    tag, rank = 0, 0
                    prev_miss = 0
                else:
                    found = -1
                    for r_idx, c in enumerate(cands):
                        if c == (ml, md):
                            found = r_idx
                            break
                    if found >= 0:
                        tag, rank = 1, found
                    else:
                        tag, rank = 3, 0
                    prev_miss = 1
                step_len = ml

            out.append((tag, rank, s_ctx, tok, pred))
            # Advance hash table across skipped match bytes (up to 64 for speed/DoS parity!)
            if step_len > 1:
                end_ins = min(pos + step_len, pos + 64)
                for k in range(pos + 1, end_ins):
                    insert_hash(k)
            pos += step_len
    return out


# ---------------------------------------------------------------------------
# Exact deterministic 32-bit integer adaptive Range Coder (REAL serialized bytes!)
# ---------------------------------------------------------------------------

class RangeEncoder:
    def __init__(self) -> None:
        self.low = 0
        self.range = 0xFFFFFFFF
        self.out = bytearray()
        self.cache = 0
        self.cache_size = 1

    def encode(self, cum: int, freq: int, total: int) -> None:
        assert freq > 0 and cum >= 0 and cum + freq <= total
        r = self.range // total
        self.low += r * cum
        self.range = r * freq
        while self.range < (1 << 24):
            self._shift_low()
            self.range <<= 8

    def _shift_low(self) -> None:
        if (self.low & 0xFFFFFFFF) < 0xFF000000 or (self.low >> 32):
            temp = self.cache
            while True:
                self.out.append((temp + (self.low >> 32)) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (self.low << 8) & 0xFFFFFFFF

    def finish(self) -> bytes:
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class RangeDecoder:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.code = 0
        self.range = 0xFFFFFFFF
        for _ in range(5):
            self.code = (self.code << 8) | self._next_byte()

    def _next_byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0

    def get_freq(self, total: int) -> int:
        self.range //= total
        return min(total - 1, self.code // self.range)

    def decode(self, cum: int, freq: int) -> None:
        self.code -= cum * self.range
        self.range *= freq
        while self.range < (1 << 24):
            self.code = (self.code << 8) | self._next_byte()
            self.range <<= 8


class AdaptiveCtxModel:
    """Small deterministic integer frequency table per discrete context ID."""

    def __init__(self, alphabet: int, max_total: int = 4096) -> None:
        self.alphabet = alphabet
        self.max_total = max_total
        self.tables: dict[int, list[int]] = {}

    def _get(self, ctx: int) -> list[int]:
        t = self.tables.get(ctx)
        if t is None:
            t = [1] * self.alphabet
            self.tables[ctx] = t
        return t

    def encode_sym(self, re_enc: RangeEncoder, ctx: int, sym: int) -> None:
        t = self._get(ctx)
        total = sum(t)
        cum = sum(t[:sym])
        re_enc.encode(cum, t[sym], total)
        t[sym] += 4
        if total + 4 > self.max_total:
            for i in range(self.alphabet):
                t[i] = max(1, (t[i] + 1) >> 1)

    def decode_sym(self, re_dec: RangeDecoder, ctx: int) -> int:
        t = self._get(ctx)
        total = sum(t)
        v = re_dec.get_freq(total)
        cum = 0
        sym = 0
        for i, f in enumerate(t):
            if v < cum + f:
                sym = i
                break
            cum += f
        re_dec.decode(cum, t[sym])
        t[sym] += 4
        if total + 4 > self.max_total:
            for i in range(self.alphabet):
                t[i] = max(1, (t[i] + 1) >> 1)
        return sym


def _encode_trace_adaptive(streams_sim: list[tuple[int, list[tuple]]], persist_across_streams: bool) -> tuple[bytes, bytes]:
    """Encode decision residuals using exact 32-bit adaptive range coder.
    Returns (tag_and_rank_rc_bytes, fallback_lit_len_dist_raw_xz_bytes).
    NOTE: Fallback exact (len, dist) for tag==3 are serialized cleanly and compressed
    with fixed xz -9e so BOTH reset and persistent modes pay identical fallback coding!"""
    re_enc = RangeEncoder()
    tag_model = AdaptiveCtxModel(4)
    rank_model = AdaptiveCtxModel(8)
    fallback = bytearray()
    quirk_bits = bytearray()

    for c_id, sim_ops in streams_sim:
        if not persist_across_streams:
            tag_model = AdaptiveCtxModel(4)
            rank_model = AdaptiveCtxModel(8)
        for tag, rank, s_ctx, tok, _ in sim_ops:
            full_ctx = (c_id << 9) | s_ctx if persist_across_streams else s_ctx
            tag_model.encode_sym(re_enc, full_ctx, tag)
            if tag == 1:
                rank_model.encode_sym(re_enc, (c_id << 2) | (tag & 3), rank)
            elif tag == 3:
                ml, md, _ = tok
                fallback.extend(struct.pack("<BH", ml - 3, md - 1))
            if not isinstance(tok, int):
                quirk_bits.append(tok[2])
    rc_bytes = re_enc.finish()
    # Charge quirk_bits + fallback honestly (compressed w/ fixed xz -9e)
    fb_blob = struct.pack("<I", len(fallback)) + bytes(fallback) + bytes(quirk_bits)
    fb_xz = lzma.compress(fb_blob, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)
    return rc_bytes, fb_xz


def _serialize_trace_flat_for_xz(sim_ops: list[tuple]) -> bytes:
    """Flat lossless per-stream trace representation for the independent-preflate + solid xz-9e control!"""
    out = bytearray()
    for tag, rank, _, tok, _ in sim_ops:
        if tag == 0:
            out.append(0)
        elif tag == 1:
            out.append(0x10 | rank)
        elif tag == 2:
            out.append(0x20)
        else:
            ml, md, _ = tok
            out.append(0x30)
            out.extend(struct.pack("<BH", ml - 3, md - 1))
        if not isinstance(tok, int) and tok[2]:
            out.append(0xF0 | tok[2])
    return bytes(out)


def _decode_trace_verify(streams_meta: list[tuple[int, bytes, list[dict], list[int]]], rc_bytes: bytes, fb_xz: bytes, thetas: list[tuple], persist: bool) -> list[bytes]:
    """Fresh decode verification of C03 residual stream -> exact original raw deflate bytes!"""
    fb_raw = lzma.decompress(fb_xz, format=lzma.FORMAT_XZ)
    fb_len = struct.unpack_from("<I", fb_raw, 0)[0]
    fb_data = fb_raw[4 : 4 + fb_len]
    quirks = fb_raw[4 + fb_len :]
    fb_pos = 0
    q_pos = 0

    re_dec = RangeDecoder(rc_bytes)
    tag_model = AdaptiveCtxModel(4)
    rank_model = AdaptiveCtxModel(8)

    rebuilt = []
    for c_id, payload, blocks, end_pad in streams_meta:
        if not persist:
            tag_model = AdaptiveCtxModel(4)
            rank_model = AdaptiveCtxModel(8)
        theta = thetas[c_id]
        mode, max_chain, too_far_idx, wbits, lazy_mode, min_len, nice_len, tie_flag = theta
        max_chain = min(max_chain, 64)
        wsize = 1 << wbits
        too_far = TOO_FAR_VALS[too_far_idx]
        head: dict[int, int] = {}
        prev: dict[int, int] = {}

        def insert_hash(pos: int) -> None:
            if pos + 2 >= len(payload):
                return
            h = (payload[pos] << 16) | (payload[pos + 1] << 8) | payload[pos + 2]
            prev[pos] = head.get(h, -1)
            head[h] = pos

        def get_candidates(pos: int) -> tuple[list[tuple[int, int]], int]:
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
                ml = _match_len(payload, cur, pos, max_l)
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

        tokens = []
        pos = 0
        prev_miss = 0
        n = len(payload)
        for blk in blocks:
            if blk["btype"] == 0:
                for k in range(pos, pos + blk["len"]):
                    insert_hash(k)
                pos += blk["len"]
                continue
            for _ in range(blk["ntok"]):
                cands, steps = get_candidates(pos)
                best_here = cands[0] if cands else None
                lazy_better = 0
                if lazy_mode and best_here is not None and pos + 1 < n and best_here[0] < nice_len:
                    insert_hash(pos)
                    nxt_cands, _ = get_candidates(pos + 1)
                    if nxt_cands and nxt_cands[0][0] > best_here[0]:
                        lazy_better = 1
                    pred = None if lazy_better else best_here
                else:
                    pred = best_here
                    insert_hash(pos)
                pred_is_match = 1 if pred is not None else 0
                p_len_b = 0 if pred is None else (0 if pred[0] <= 3 else (1 if pred[0] <= 8 else (2 if pred[0] <= 20 else 3)))
                ch_b = 0 if steps == 0 else (1 if steps == 1 else (2 if steps <= 7 else 3))
                near_tie = 1 if (len(cands) >= 2 and cands[0][0] - cands[1][0] <= 1) else 0
                dist_b = 0 if pred is None else (1 if pred[1] <= 1024 else (2 if pred[1] <= 4096 else 3))
                s_ctx = (
                    (pred_is_match << 8)
                    | (lazy_better << 7)
                    | (near_tie << 6)
                    | (prev_miss << 5)
                    | (p_len_b << 3)
                    | (ch_b << 1)
                    | (1 if dist_b >= 2 else 0)
                )
                full_ctx = (c_id << 9) | s_ctx if persist else s_ctx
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
                if step_len > 1:
                    end_ins = min(pos + step_len, pos + 64)
                    for k in range(pos + 1, end_ins):
                        insert_hash(k)
                pos += step_len
        rebuilt.append(serialize_deflate_exact(payload, blocks, tokens, end_pad))
    return rebuilt


# Candidate simulator library covering stock zlib-style + quirky non-default encoders
CAND_THETAS = [
    (0, 64, 3, 15, 1, 3, 128, 0),  # 0: default zlib-6-like lazy, TOO_FAR=4096, nearest
    (0, 64, 3, 15, 0, 3, 128, 0),  # 1: greedy, TOO_FAR=4096, nearest
    (0, 8,  4, 13, 0, 3, 32,  1),  # 2: quirky A: greedy, chain=8, wbits=13, FARTHEST tie-break!
    (0, 16, 1, 15, 1, 3, 64,  0),  # 3: quirky B: lazy, chain=16, TOO_FAR=256, nearest!
    (0, 32, 4, 15, 1, 3, 128, 0),  # 4: lazy, chain=32, no TOO_FAR, nearest
    (0, 64, 4, 15, 0, 3, 258, 2),  # 5: greedy, dist-biased tie-break
    (0, 16, 4, 14, 0, 3, 64,  1),  # 6: greedy, wbits=14, farthest
    (0, 64, 3, 15, 1, 3, 258, 1),  # 7: lazy, farthest
    (0, 4,  4, 15, 0, 3, 16,  0),  # 8: fast zlib-1-like greedy, chain=4
    (0, 32, 2, 15, 1, 3, 128, 2),  # 9: lazy, chain=32, TOO_FAR=1024, dist-biased
]


def _encode_deflate_with_theta(payload: bytes, theta: tuple) -> bytes:
    """Deterministic non-default DEFLATE encoder producing valid RFC 1951 fixed-Huffman streams."""
    mode, max_chain, too_far_idx, wbits, lazy_mode, min_len, nice_len, tie_flag = theta
    wsize = 1 << wbits
    too_far = TOO_FAR_VALS[too_far_idx]
    head: dict[int, int] = {}
    prev: dict[int, int] = {}

    def insert_hash(pos: int) -> None:
        if pos + 2 >= len(payload):
            return
        h = (payload[pos] << 16) | (payload[pos + 1] << 8) | payload[pos + 2]
        prev[pos] = head.get(h, -1)
        head[h] = pos

    def best_match(pos: int):
        if pos + 2 >= len(payload):
            return None
        h = (payload[pos] << 16) | (payload[pos + 1] << 8) | payload[pos + 2]
        cur = head.get(h, -1)
        limit = pos - wsize if pos > wsize else 0
        max_l = min(258, len(payload) - pos)
        cands = []
        steps = 0
        while cur >= limit and cur >= 0 and steps < max_chain:
            steps += 1
            dist = pos - cur
            ml = _match_len(payload, cur, pos, max_l)
            if ml >= min_len and not (ml == 3 and too_far and dist > too_far):
                cands.append((ml, dist))
                if ml >= nice_len:
                    break
            cur = prev.get(cur, -1)
        if not cands:
            return None
        if tie_flag == 0:
            cands.sort(key=lambda t: (-t[0], t[1]))
        elif tie_flag == 1:
            cands.sort(key=lambda t: (-t[0], -t[1]))
        else:
            cands.sort(key=lambda t: (-(t[0] if t[1] <= 1024 else t[0] - 1), t[1]))
        return cands[0]

    tokens = []
    pos = 0
    n = len(payload)
    while pos < n:
        bm = best_match(pos)
        insert_hash(pos)
        if lazy_mode and bm is not None and pos + 1 < n and bm[0] < nice_len:
            nbm = best_match(pos + 1)
            if nbm is not None and nbm[0] > bm[0]:
                tokens.append(payload[pos])
                pos += 1
                continue
        if bm is None:
            tokens.append(payload[pos])
            pos += 1
        else:
            ml, md = bm
            tokens.append((ml, md, 0))
            for k in range(pos + 1, min(pos + ml, pos + 64)):
                insert_hash(k)
            pos += ml
    blocks = [{"bfinal": 1, "btype": 1, "ntok": len(tokens), "hdr": None}]
    return serialize_deflate_exact(payload, blocks, tokens, None)


def make_synth_unrelated_streams() -> list[tuple[str, bytes]]:
    """20 COMPLETELY UNRELATED payloads (disjoint vocabulary & random structure) compressed
    by 2 hidden quirky non-default encoders (10 from theta[2], 10 from theta[3]), interleaved."""
    streams = []
    rng = random.Random(20261221)
    for i in range(20):
        # Generate independent structured-yet-unique text/record bytes (different alphabet per stream!)
        vocab = [f"s{i}k{j}_{rng.randint(100,999)}" for j in range(18)]
        buf = bytearray()
        while len(buf) < 12000:
            line = " ".join(rng.choice(vocab) for _ in range(rng.randint(4, 9))) + "\n"
            buf.extend(line.encode("ascii"))
        payload = bytes(buf[:12000])
        th = CAND_THETAS[2] if (i % 2 == 0) else CAND_THETAS[3]
        raw_d = _encode_deflate_with_theta(payload, th)
        # Double-check exact decode via stdlib zlib!
        assert zlib.decompress(raw_d, -15) == payload
        streams.append((f"synth_{i:02d}_t{2 if i%2==0 else 3}", raw_d))
    return streams


def extract_real_deflate_streams(max_streams: int = 120, max_raw_bytes: int = 40000) -> tuple[list[tuple[str, bytes]], dict]:
    """Extract REAL raw DEFLATE streams from starter_v1/already_compressed/ ZIP/OOXML/GZ files."""
    streams = []
    skipped = collections.Counter()
    for dp, _, fns in os.walk(AC_ROOT):
        for fn in sorted(fns):
            fp = os.path.join(dp, fn)
            rel = os.path.relpath(fp, AC_ROOT)
            if fn.endswith((".zip", ".xlsx", ".docx", ".epub", ".jar")):
                with zipfile.ZipFile(fp) as z:
                    for info in z.infolist():
                        if info.compress_type != 8 or info.compress_size > max_raw_bytes or info.compress_size < 128:
                            continue
                        # Read raw compressed bytes directly from local file header!
                        with open(fp, "rb") as f:
                            f.seek(info.header_offset)
                            lh = f.read(30)
                            if lh[:4] != b"PK\x03\x04":
                                skipped["bad_lh"] += 1
                                continue
                            fnlen, exlen = struct.unpack_from("<HH", lh, 26)
                            f.seek(info.header_offset + 30 + fnlen + exlen)
                            raw_d = f.read(info.compress_size)
                        try:
                            parsed = parse_deflate_exact(raw_d)
                            reserialized = serialize_deflate_exact(parsed["payload"], parsed["blocks"], parsed["tokens"], parsed["end_pad"])
                            if reserialized == raw_d:
                                streams.append((f"{rel}::{info.filename}", raw_d))
                            else:
                                skipped["reserialize_mismatch"] += 1
                        except Exception as e:
                            skipped[type(e).__name__] += 1
                        if len(streams) >= max_streams:
                            return streams, dict(skipped)
    return streams, dict(skipped)


def benchmark_suite(name: str, streams: list[tuple[str, bytes]]) -> dict:
    t0 = time.perf_counter()
    parsed = []
    for sname, raw_d in streams:
        p = parse_deflate_exact(raw_d)
        # Verify exact round-trip of parser itself!
        assert serialize_deflate_exact(p["payload"], p["blocks"], p["tokens"], p["end_pad"]) == raw_d
        parsed.append((sname, raw_d, p))

    K = len(parsed)
    raw_total = sum(len(rd) for _, rd, _ in parsed)
    # 1. Raw streams (no peeling) solid xz -9e
    raw_blob = b"".join(struct.pack("<I", len(rd)) + rd for _, rd, _ in parsed)
    raw_xz9e = len(lzma.compress(raw_blob, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)) + 8

    # Shared payload P and block/tree metadata A (identical across modes 2, 3, 4!)
    p_blob = b"".join(struct.pack("<I", len(p["payload"])) + p["payload"] for _, _, p in parsed)
    p_xz9e = len(lzma.compress(p_blob, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    a_list = [{"blocks": p["blocks"], "end_pad": p["end_pad"]} for _, _, p in parsed]
    a_xz9e = len(lzma.compress(json.dumps(a_list, separators=(",", ":")).encode("ascii"), format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    # Shared container frame + CRC32C (4 B archive + 4 B per stream count)
    shared_frame = 12 + 4

    # Precompute simulations for all (stream, candidate theta)
    sim_cache: list[list[list[tuple]]] = []
    miss_counts: list[list[int]] = []
    for sname, raw_d, p in parsed:
        sc = []
        mc = []
        for th in CAND_THETAS:
            ops = simulate_stream_decisions(p["payload"], p["blocks"], p["tokens"], th)
            sc.append(ops)
            mc.append(sum(1 for t, _, _, _, _ in ops if t != 0))
        sim_cache.append(sc)
        miss_counts.append(mc)

    # 2. Control: independent default theta[0] + solid xz -9e of flat traces
    def_flat = b"".join(struct.pack("<I", len(tr)) + tr for tr in (_serialize_trace_flat_for_xz(sim_cache[i][0]) for i in range(K)))
    def_trace_xz = len(lzma.compress(def_flat, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    def_total = shared_frame + p_xz9e + a_xz9e + 8 + def_trace_xz  # 8 B default theta
    def_misses = sum(miss_counts[i][0] for i in range(K))
    def_tokens = sum(len(sim_cache[i][0]) for i in range(K))

    # 3. Control: independent best per-stream theta_i (8 B each!) + RESET adaptive range coder
    best_th_per_stream = [min(range(len(CAND_THETAS)), key=lambda j: miss_counts[i][j]) for i in range(K)]
    streams_sim_indep = [(0, sim_cache[i][best_th_per_stream[i]]) for i in range(K)]
    rc_reset, fb_reset = _encode_trace_adaptive(streams_sim_indep, persist_across_streams=False)
    indep_trace_bytes = len(rc_reset) + len(fb_reset)
    indep_theta_bytes = 8 * K  # each stream stores its own 8 B theta_i!
    indep_total = shared_frame + p_xz9e + a_xz9e + indep_theta_bytes + indep_trace_bytes
    indep_misses = sum(miss_counts[i][best_th_per_stream[i]] for i in range(K))

    # 4. Also test independent per-stream best theta_i + SOLID xz-9e traces (strongest preflate+solid control!)
    best_flat = b"".join(struct.pack("<I", len(tr)) + tr for tr in (_serialize_trace_flat_for_xz(sim_cache[i][best_th_per_stream[i]]) for i in range(K)))
    best_flat_xz = len(lzma.compress(best_flat, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    indep_best_solid_xz_total = shared_frame + p_xz9e + a_xz9e + indep_theta_bytes + best_flat_xz

    # 5. C03: Pooled G <= 4 clusters + PERSISTENT cross-stream state-conditioned range coder!
    best_c03 = None
    for G in (1, 2, 3, 4):
        # Greedy k-medoids selection from CAND_THETAS minimizing total mismatches
        chosen: list[int] = []
        while len(chosen) < G:
            best_add = None
            best_sum = 1 << 60
            for cand in range(len(CAND_THETAS)):
                if cand in chosen:
                    continue
                pool = chosen + [cand]
                s = sum(min(miss_counts[i][t] for t in pool) for i in range(K))
                if s < best_sum:
                    best_sum = s
                    best_add = cand
            chosen.append(best_add)
        # Assign each stream to best cluster
        assign = [min(range(G), key=lambda c: miss_counts[i][chosen[c]]) for i in range(K)]
        streams_sim_c03 = [(assign[i], sim_cache[i][chosen[assign[i]]]) for i in range(K)]
        rc_c03, fb_c03 = _encode_trace_adaptive(streams_sim_c03, persist_across_streams=True)
        cid_bytes = math.ceil((K * math.ceil(math.log2(max(2, G)))) / 8.0) if G > 1 else 0
        theta_pool_bytes = 8 * G
        trace_bytes = len(rc_c03) + len(fb_c03)
        total_c03 = shared_frame + p_xz9e + a_xz9e + theta_pool_bytes + cid_bytes + trace_bytes
        if best_c03 is None or total_c03 < best_c03["total_bytes"]:
            best_c03 = {
                "G": G,
                "chosen_theta_ids": chosen,
                "assign": assign,
                "theta_pool_bytes": theta_pool_bytes,
                "cluster_id_bytes": cid_bytes,
                "rc_bytes": len(rc_c03),
                "fb_xz_bytes": len(fb_c03),
                "trace_bytes": trace_bytes,
                "total_bytes": total_c03,
                "misses": sum(miss_counts[i][chosen[assign[i]]] for i in range(K)),
                "_rc_bytes_raw": rc_c03,
                "_fb_xz_raw": fb_c03,
            }

    # Verify 100% EXACT bit-for-bit fresh decode of winning C03 configuration!
    assert best_c03 is not None
    thetas_used = [CAND_THETAS[tid] for tid in best_c03["chosen_theta_ids"]]
    streams_meta = [(best_c03["assign"][i], parsed[i][2]["payload"], parsed[i][2]["blocks"], parsed[i][2]["end_pad"]) for i in range(K)]
    rebuilt = _decode_trace_verify(streams_meta, best_c03["_rc_bytes_raw"], best_c03["_fb_xz_raw"], thetas_used, persist=True)
    for i in range(K):
        assert rebuilt[i] == parsed[i][1], f"C03 decode mismatch on {name} stream {i} ({parsed[i][0]})!"

    # Remove unused placeholder variable

    del best_c03["_rc_bytes_raw"]
    del best_c03["_fb_xz_raw"]
    elapsed = time.perf_counter() - t0
    return {
        "suite": name,
        "stream_count": K,
        "total_tokens": def_tokens,
        "raw_streams_bytes": raw_total,
        "raw_streams_xz9e_bytes": raw_xz9e,
        "shared_payload_P_xz9e": p_xz9e,
        "shared_block_hdr_A_xz9e": a_xz9e,
        "ctrl_indep_default_theta0": {
            "misses": def_misses,
            "miss_rate_pct": round(100 * def_misses / max(1, def_tokens), 3),
            "trace_solid_xz9e_bytes": def_trace_xz,
            "total_bytes": def_total,
        },
        "ctrl_indep_per_stream_theta_reset": {
            "misses": indep_misses,
            "miss_rate_pct": round(100 * indep_misses / max(1, def_tokens), 3),
            "theta_bytes": indep_theta_bytes,
            "trace_rc_plus_fb_bytes": indep_trace_bytes,
            "total_bytes": indep_total,
        },
        "ctrl_indep_per_stream_theta_solid_xz9e": {
            "theta_bytes": indep_theta_bytes,
            "trace_solid_xz9e_bytes": best_flat_xz,
            "total_bytes": indep_best_solid_xz_total,
        },
        "c03_pooled_persistent": {
            **best_c03,
            "miss_rate_pct": round(100 * best_c03["misses"] / max(1, def_tokens), 3),
            "delta_vs_indep_default_solid_xz9e": best_c03["total_bytes"] - def_total,
            "delta_vs_indep_best_reset": best_c03["total_bytes"] - indep_total,
            "delta_vs_indep_best_solid_xz9e": best_c03["total_bytes"] - indep_best_solid_xz_total,
            "delta_vs_raw_xz9e": best_c03["total_bytes"] - raw_xz9e,
        },
        "exact_bit_for_bit_verified": True,
        "elapsed_s": round(elapsed, 2),
    }


def main() -> None:
    results = []
    synth = make_synth_unrelated_streams()
    results.append(benchmark_suite("synth_20_unrelated_2quirky_encoders", synth))

    real_streams, skipped = extract_real_deflate_streams(max_streams=100, max_raw_bytes=30000)
    print(f"Extracted {len(real_streams)} real bit-exact DEFLATE streams (skipped={skipped})")
    if real_streams:
        res_real = benchmark_suite("real_already_compressed_zip_ooxml_deflate", real_streams)
        res_real["skipped_streams"] = skipped
        results.append(res_real)

    out_path = os.path.join(os.path.dirname(__file__), "results_c03.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
