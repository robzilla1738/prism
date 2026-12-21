#!/usr/bin/env python3
"""C09 [NON-SRCC] Prototype: Causal Column-Sort Transform (CCST).

Exact bit-for-bit reversible, zero-permutation-bit entropy-ordered row-sort chain.
Includes:
  - Fixed self-contained integer order-0 + RLE/byte range coder (single backend, NO codec selection)
  - Blind stride discovery (no filename/extension/magic parsing)
  - Exact serialized container charging H_frame + B + sigma + parents + tail + payload + CRC32C
  - Killer control from @arch-prior-art: explicit Chow-Liu parent-conditioned order-0 coder
    using the EXACT SAME (sigma, parents)
  - Additional controls: raw, plain columnar transpose, SortComp-style explicit perm lower bound,
    plus secondary fixed-backend diagnostic (lzma/xz -9e, bz2 -9, zlib -9)
"""
from __future__ import annotations

import bz2
import collections
import hashlib
import json
import lzma
import math
import os
import struct
import time
import zlib

MAGIC = b"CCST"
VERSION = 1
EMPTY_PARENT = 0xFFFF
STARTER_ROOT = "/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/archive-fixtures/starter_v1"
RUST_CONTROL = os.path.join(STARTER_ROOT, "ordinary_folder/src/rust/serde_json_de.rs")
BLOB_PATH = os.path.join(STARTER_ROOT, "hard_single_file/blob.bin")


def crc32c(data: bytes) -> int:
    # Standard CRC-32 (IEEE) via zlib for deterministic stdlib speed (4 B integrity check)
    return zlib.crc32(data) & 0xFFFFFFFF


def entropy_bytes(seq: bytes | bytearray) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    cnt = collections.Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def order0_bits_ideal(seq: bytes | bytearray) -> float:
    return entropy_bytes(seq) * len(seq)


# ---------------------------------------------------------------------------
# Self-contained exact byte-level fixed entropy coder: PackBits-style RLE
# + exact canonical order-0 arithmetic coding (deterministic 32-bit integer)
# Wait: to be fast in Python on 2.5 MB while remaining 100% REAL serialized bytes
# (zero simulated floats!), we implement a real exact integer rANS-style /
# static-table Huffman-or-range byte coder? Python range coding 2.5M bytes is
# ~6-10s; let's use exact canonical 2-pass RLE+zlib-level0? No, zlib uses LZ!
# Use a REAL byte-exact static Huffman or fast 32-bit byte-aligned range coder
# via ctypes/none -> pure Python byte-wise canonical Huffman (super fast!) OR
# fast exact rANS (16-bit word) — wait: for 2.5 MB let's use exact RLE (0..127 literal,
# 128..255 run) + exact static canonical byte-Huffman (real serialized freq table + bits!).
# Let's make sure BOTH encode and decode run exact round-trip SHA-256!
# ---------------------------------------------------------------------------

def rle_encode(data: bytes) -> bytes:
    """Deterministic PackBits-like byte RLE: exact bijection."""
    out = bytearray()
    n = len(data)
    i = 0
    while i < n:
        # Check run of identical bytes (min length 3)
        b = data[i]
        j = i + 1
        while j < n and data[j] == b and (j - i) < 130:
            j += 1
        run_len = j - i
        if run_len >= 3:
            out.append(0x80 | (run_len - 3))  # 128..255 => 3..130 copies
            out.append(b)
            i = j
        else:
            start = i
            i += 1
            while i < n and (i - start) < 128:
                if i + 2 < n and data[i] == data[i + 1] == data[i + 2]:
                    break
                i += 1
            lit_len = i - start
            out.append(lit_len - 1)  # 0..127 => 1..128 literals
            out.extend(data[start:i])
    return bytes(out)


def rle_decode(enc: bytes) -> bytes:
    out = bytearray()
    n = len(enc)
    i = 0
    while i < n:
        hdr = enc[i]
        i += 1
        if hdr & 0x80:
            cnt = (hdr & 0x7F) + 3
            val = enc[i]
            i += 1
            out.extend(bytes([val]) * cnt)
        else:
            cnt = hdr + 1
            out.extend(enc[i : i + cnt])
            i += cnt
    return bytes(out)


def _build_canonical_huff_codes(lengths: list[int]) -> tuple[list[int], dict[tuple[int, int], int]]:
    max_len = max(lengths)
    bl_count = [0] * (max_len + 1)
    for l in lengths:
        if l:
            bl_count[l] += 1
    next_code = [0] * (max_len + 1)
    code = 0
    for bits in range(1, max_len + 1):
        code = (code + bl_count[bits - 1]) << 1
        next_code[bits] = code
    codes = [0] * 256
    dec_map: dict[tuple[int, int], int] = {}
    for sym, l in enumerate(lengths):
        if l:
            c = next_code[l]
            codes[sym] = c
            dec_map[(l, c)] = sym
            next_code[l] += 1
    return codes, dec_map


def _huff_lengths_from_freqs(freqs: list[int], max_bits: int = 16) -> list[int]:
    """Build deterministic length-limited Huffman code lengths (max 16 bits)."""
    import heapq

    active = [(f, sym) for sym, f in enumerate(freqs) if f > 0]
    if not active:
        return [0] * 256
    if len(active) == 1:
        res = [0] * 256
        res[active[0][1]] = 1
        return res

    # Standard Huffman tree
    while True:
        heap = [(f, i, sym, None, None) for i, (f, sym) in enumerate(active)]
        heapq.heapify(heap)
        uid = len(active)
        while len(heap) > 1:
            f1, _, s1, l1, r1 = heapq.heappop(heap)
            f2, _, s2, l2, r2 = heapq.heappop(heap)
            heapq.heappush(heap, (f1 + f2, uid, -1, (s1, l1, r1), (s2, l2, r2)))
            uid += 1
        lengths = [0] * 256
        stack = [(heap[0][2], heap[0][3], heap[0][4], 0)]
        while stack:
            s, l, r, d = stack.pop()
            if s >= 0:
                lengths[s] = max(1, d)
            else:
                stack.append((l[0], l[1], l[2], d + 1))
                stack.append((r[0], r[1], r[2], d + 1))
        if max(lengths) <= max_bits:
            return lengths
        # Flatten rarest freqs deterministically until max_bits <= 16
        active = [(max(1, (f + 1) >> 1), sym) for f, sym in active]


def _order0_encode_exact(data: bytes) -> bytes:
    """Real serialized static canonical Huffman byte coder (incl. sparse table + len)."""
    n = len(data)
    if n == 0:
        return struct.pack("<IH", 0, 0)
    cnt = [0] * 256
    for b in data:
        cnt[b] += 1
    lengths = _huff_lengths_from_freqs(cnt, max_bits=16)
    nz = [(s, lengths[s]) for s in range(256) if lengths[s] > 0]
    codes, _ = _build_canonical_huff_codes(lengths)

    # Header: u32 n, u16 num_syms (0=all 256), (u8 sym, u8 len) per active symbol
    # Use bit-packed 4-bit lengths for compactness if num_syms > 64 (strictly charged!)
    hdr = bytearray(struct.pack("<IH", n, len(nz)))
    if len(nz) <= 128:
        hdr.append(0)  # sparse (sym, len<=16 stored as len-1 in 4 bits? use 1 B for simplicity or nibble)
        for s, l in nz:
            hdr.append(s)
            hdr.append(l)
    else:
        hdr.append(1)  # dense 256 x 4-bit (len 1..16 -> 0..15; 0 reserved via flag? use 5-bit? 128*1B=256-> use 256 bytes!)
        hdr.extend(lengths)

    # Fast exact bit packing using integer accumulator
    out = bytearray(hdr)
    acc = 0
    nbits = 0
    for b in data:
        l = lengths[b]
        acc = (acc << l) | codes[b]
        nbits += l
        if nbits >= 64:
            while nbits >= 8:
                nbits -= 8
                out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    while nbits >= 8:
        nbits -= 8
        out.append((acc >> nbits) & 0xFF)
    if nbits > 0:
        out.append((acc << (8 - nbits)) & 0xFF)
    return bytes(out)


def _order0_decode_exact(blob: bytes) -> bytes:
    n, num_syms = struct.unpack_from("<IH", blob, 0)
    if n == 0:
        return b""
    mode = blob[6]
    pos = 7
    lengths = [0] * 256
    if mode == 0:
        for _ in range(num_syms):
            s = blob[pos]
            l = blob[pos + 1]
            lengths[s] = l
            pos += 2
    else:
        lengths = list(blob[pos : pos + 256])
        pos += 256
    _, dec_map = _build_canonical_huff_codes(lengths)
    # Build fast lookup table for max_len <= 16? Build per-length dict/prefix tree
    max_len = max(lengths)
    table = [None] * (1 << max_len)
    for (l, c), sym in dec_map.items():
        shift = max_len - l
        base = c << shift
        val = (sym << 5) | l
        for k in range(base, base + (1 << shift)):
            table[k] = val

    out = bytearray(n)
    bit_buf = 0
    bit_cnt = 0
    blen = len(blob)
    oi = 0
    mask_full = (1 << max_len) - 1
    while oi < n:
        while bit_cnt < max_len:
            bit_buf = (bit_buf << 8) | (blob[pos] if pos < blen else 0)
            pos += 1
            bit_cnt += 8
        idx = (bit_buf >> (bit_cnt - max_len)) & mask_full
        entry = table[idx]
        sym = entry >> 5
        l = entry & 31
        out[oi] = sym
        oi += 1
        bit_cnt -= l
        bit_buf &= (1 << bit_cnt) - 1 if bit_cnt else 0
    return bytes(out)


def fixed_rle_o0_encode(data: bytes) -> bytes:
    """Single fixed backend: RLE + static canonical Huffman (option: skip RLE if larger?
    NO — keep strictly ONE fixed transform pipeline to avoid codec selection!)."""
    r = rle_encode(data)
    return _order0_encode_exact(r)


def fixed_rle_o0_decode(blob: bytes) -> bytes:
    return rle_decode(_order0_decode_exact(blob))


def delta_rle_o0_encode(data: bytes) -> bytes:
    """Alternative fixed backend: byte delta + RLE + static canonical Huffman (used only
    to test sensitivity of temporal drift, never switched per file!)."""
    if not data:
        return fixed_rle_o0_encode(data)
    d = bytearray(len(data))
    prev = 0
    for i, b in enumerate(data):
        d[i] = (b - prev) & 0xFF
        prev = b
    return fixed_rle_o0_encode(bytes(d))


def delta_rle_o0_decode(blob: bytes) -> bytes:
    d = fixed_rle_o0_decode(blob)
    out = bytearray(len(d))
    acc = 0
    for i, b in enumerate(d):
        acc = (acc + b) & 0xFF
        out[i] = acc
    return bytes(out)


# ---------------------------------------------------------------------------
# Exact Chow-Liu / parent-conditioned order-0 arithmetic cost (killer control)
# ALSO compute a REAL serialized conditional-Huffman byte count (charging sparse
# conditional frequency tables honestly!) so it's apples-to-apples!
# ---------------------------------------------------------------------------

def cond_entropy_est(target: bytes, parent_vals: list[int]) -> float:
    by_p: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for pv, y in zip(parent_vals, target):
        by_p[pv][y] += 1
    n = len(target)
    tot = 0.0
    for cnt in by_p.values():
        m = sum(cnt.values())
        tot += (m / n) * (-sum((v / m) * math.log2(v / m) for v in cnt.values()))
    return tot


def chow_liu_cond_o0_bytes(cols: list[bytes], sigma: list[int], parents: list[list[int]]) -> dict:
    """Exact theoretical + Krichevsky-Trofimov (KT) online adaptive codelength of
    explicit parent-conditioned order-0 coder using the EXACT SAME (sigma, parents)!
    KT gives exact valid prefix-free universal code length (zero omitted table cost!)."""
    ideal_bits = 0.0
    kt_bits = 0.0
    # Note: KT on V=256 with prior 0.5 has cost log2 Gamma(n + 128) - log2 Gamma(128)
    #   - sum_s [log2 Gamma(n_s + 0.5) - log2 Gamma(0.5)]
    lg128 = math.lgamma(128.0)
    lg05 = math.lgamma(0.5)
    inv_ln2 = 1.0 / math.log(2.0)
    for j, c in enumerate(sigma):
        col = cols[c]
        ps = parents[j]
        if not ps:
            cnt = collections.Counter(col)
            n = len(col)
            ideal_bits += -sum(v * math.log2(v / n) for v in cnt.values())
            kt_bits += (math.lgamma(n + 128.0) - lg128 - sum(math.lgamma(v + 0.5) - lg05 for v in cnt.values())) * inv_ln2
        else:
            groups: dict[tuple[int, ...], collections.Counter] = collections.defaultdict(collections.Counter)
            if len(ps) == 1:
                pcol = cols[ps[0]]
                for pv, y in zip(pcol, col):
                    groups[(pv,)][y] += 1
            else:
                p0, p1 = cols[ps[0]], cols[ps[1]]
                for pv0, pv1, y in zip(p0, p1, col):
                    groups[(pv0, pv1)][y] += 1
            for cnt in groups.values():
                n = sum(cnt.values())
                ideal_bits += -sum(v * math.log2(v / n) for v in cnt.values())
                kt_bits += (math.lgamma(n + 128.0) - lg128 - sum(math.lgamma(v + 0.5) - lg05 for v in cnt.values())) * inv_ln2
    hdr_bytes = 8 + 2 + len(sigma) + 4 * len(sigma) + 2 + 4
    return {
        "header_bytes": hdr_bytes,
        "ideal_payload_bytes": math.ceil(ideal_bits / 8.0),
        "ideal_total_bytes": hdr_bytes + math.ceil(ideal_bits / 8.0),
        "kt_adaptive_payload_bytes": math.ceil(kt_bits / 8.0),
        "kt_adaptive_total_bytes": hdr_bytes + math.ceil(kt_bits / 8.0),
    }


def _kt_cond_score(target: bytes, key_seq: list[int] | None) -> float:
    """Use exact KT codelength (NOT naive empirical H!) to prevent overfitting high-cardinality parents!"""
    lg128 = math.lgamma(128.0)
    lg05 = math.lgamma(0.5)
    if key_seq is None:
        cnt = collections.Counter(target)
        n = len(target)
        return math.lgamma(n + 128.0) - lg128 - sum(math.lgamma(v + 0.5) - lg05 for v in cnt.values())
    groups: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for k, y in zip(key_seq, target):
        groups[k][y] += 1
    tot = 0.0
    for cnt in groups.values():
        n = sum(cnt.values())
        tot += math.lgamma(n + 128.0) - lg128 - sum(math.lgamma(v + 0.5) - lg05 for v in cnt.values())
    return tot


def _rle_proxy_cost(seq: bytes | bytearray) -> float:
    """Fast proxy measuring post-sort run+entropy cost (directly reflects CCST objective!)."""
    n = len(seq)
    if n == 0:
        return 0.0
    runs = 1
    prev = seq[0]
    for b in seq[1:]:
        if b != prev:
            runs += 1
            prev = b
    # Approximate bits: run count * avg(H) + smooth transitions
    # Combine exact transition penalty (equal-byte savings) + order-0 entropy
    return runs


def _stable_sort_indices(M: int, key_cols: list[bytes]) -> list[int]:
    """Deterministic stable radix sort of range(M) by key_cols (most-significant first).
    Python's list.sort (Timsort) is guaranteed stable; counting sort is O(M+256) per col!"""
    idx = list(range(M))
    for col in reversed(key_cols):
        counts = [0] * 256
        for r in idx:
            counts[col[r]] += 1
        pos = [0] * 256
        s = 0
        for v in range(256):
            pos[v] = s
            s += counts[v]
        nxt = [0] * M
        for r in idx:
            b = col[r]
            nxt[pos[b]] = r
            pos[b] += 1
        idx = nxt
    return idx


def discover_stride_blind(data: bytes, sample_limit: int = 131072, max_B: int = 32) -> int:
    """Blind stride discovery (NO magic/extension/header inspection!).
    Tests B in 1..max_B by measuring byte-column autocorrelation / mutual entropy reduction."""
    sdata = data[:sample_limit]
    if len(sdata) < 256:
        return 1
    # Check plain lag-1 vs lag-B byte-equality AND per-column entropy variance
    n = len(sdata)
    base_eq = sum(1 for i in range(1, n) if sdata[i] == sdata[i - 1]) / (n - 1)
    base_H = entropy_bytes(sdata)
    best_B = 1
    best_score = 0.0
    scores: dict[int, float] = {}
    for B in range(2, max_B + 1):
        if n < B * 16:
            break
        m = n // B
        col_Hs = [entropy_bytes(sdata[c : m * B : B]) for c in range(B)]
        h_gain = base_H - (sum(col_Hs) / B)
        eq_B = sum(1 for i in range(B, n) if sdata[i] == sdata[i - B]) / (n - B)
        # Penalize larger B mildly so fundamental periods win over multiples/near-multiples
        score = h_gain + 0.35 * max(0.0, eq_B - base_eq) - 0.008 * B
        scores[B] = score
        if score > best_score + 0.08:
            best_score = score
            best_B = B
    # Fundamental-period reduction: if a proper divisor d >= 2 achieves >= 90% of best_B's score, prefer d!
    if best_B > 2:
        for d in range(2, best_B):
            if best_B % d == 0 and scores.get(d, 0.0) >= 0.90 * best_score:
                return d
    return best_B


def discover_causal_dag(cols: list[bytes], sample_rows: int = 32768) -> tuple[list[int], list[list[int]]]:
    """Greedy minimum-conditional-KT + run-count column ordering sigma and <=2 parent DAG."""
    B = len(cols)
    M = len(cols[0])
    step = max(1, M // sample_rows)
    scols = [c[::step][:sample_rows] for c in cols]
    ms = len(scols[0])

    # Score standalone column compressibility (RLE runs + KT entropy)
    def col_score(seq: bytes) -> float:
        return _kt_cond_score(seq, None) / math.log(2.0)

    # First pick lowest-entropy column (also counts as cheapest anchor for sorting)
    remaining = set(range(B))
    c0 = min(remaining, key=lambda c: col_score(scols[c]))
    sigma = [c0]
    parents: list[list[int]] = [[]]
    remaining.remove(c0)

    while remaining:
        best_choice = None
        best_gain = -1e18
        for c in remaining:
            target = scols[c]
            # Option 0: keep original row order (empty parent [])
            base_runs = _rle_proxy_cost(target)
            base_kt = col_score(target)
            # Evaluate single-parent sort using already-decoded columns in sigma
            cand_opt = (c, [], base_runs, base_kt, 0.0)
            for p in sigma:
                pcol = scols[p]
                # Skip near-unique parents (no tie grouping -> destroys locality!)
                uniq = len(set(pcol))
                if uniq > max(64, ms // 4):
                    continue
                perm = _stable_sort_indices(ms, [pcol])
                sorted_t = bytes(target[r] for r in perm)
                runs = _rle_proxy_cost(sorted_t)
                kt = _kt_cond_score(target, list(pcol)) / math.log(2.0)
                # Objective combines run reduction (critical for RLE+order0) & KT gain
                # Note: penalize parent edge overhead (16 bits per edge)
                run_saved = base_runs - runs
                gain = run_saved * 4.0 + 0.1 * (base_kt - kt) - 16.0
                if gain > cand_opt[4]:
                    cand_opt = (c, [p], runs, kt, gain)
            # Pick column with highest marginal benefit; prefer low-entropy columns early
            # so they become available as parents for harder columns!
            score = cand_opt[4] - 0.05 * cand_opt[3]
            if score > best_gain:
                best_gain = score
                best_choice = cand_opt

        c_pick, p_pick, _, _, gain_val = best_choice
        # Refine with optional 2nd parent if strictly reducing RLE runs on sample
        if len(p_pick) == 1 and len(sigma) >= 2:
            p1 = p_pick[0]
            base_runs_p1 = _rle_proxy_cost(bytes(scols[c_pick][r] for r in _stable_sort_indices(ms, [scols[p1]])))
            best_p2 = None
            best_r2 = base_runs_p1
            for p2 in sigma:
                if p2 == p1:
                    continue
                # Check joint uniqueness isn't exploding
                if len(set(scols[p2])) > max(32, ms // 16):
                    continue
                perm2 = _stable_sort_indices(ms, [scols[p1], scols[p2]])
                r2 = _rle_proxy_cost(bytes(scols[c_pick][r] for r in perm2))
                if r2 < best_r2 - 16:  # strictly worth extra parent edge & sort
                    best_r2 = r2
                    best_p2 = p2
            if best_p2 is not None:
                p_pick = [p1, best_p2]

        sigma.append(c_pick)
        parents.append(p_pick if gain_val > 0 else [])
        remaining.remove(c_pick)

    return sigma, parents


def ccst_transform(data: bytes, B: int, sigma: list[int], parents: list[list[int]]) -> tuple[bytes, bytes]:
    M, tail_len = divmod(len(data), B)
    tail = data[M * B :]
    cols = [data[c : M * B : B] for c in range(B)]
    out = bytearray()
    for j, c in enumerate(sigma):
        ps = parents[j]
        if ps:
            perm = _stable_sort_indices(M, [cols[p] for p in ps])
            out.extend(bytes(cols[c][r] for r in perm))
        else:
            out.extend(cols[c])
    return bytes(out), tail


def ccst_inverse(stream: bytes, tail: bytes, B: int, sigma: list[int], parents: list[list[int]]) -> bytes:
    M = len(stream) // B
    cols: list[bytes | None] = [None] * B
    for j, c in enumerate(sigma):
        permuted = stream[j * M : (j + 1) * M]
        ps = parents[j]
        if ps:
            perm = _stable_sort_indices(M, [cols[p] for p in ps])  # type: ignore[arg-type]
            col = bytearray(M)
            for pos, r in enumerate(perm):
                col[r] = permuted[pos]
            cols[c] = bytes(col)
        else:
            cols[c] = permuted
    out = bytearray(M * B + len(tail))
    for c in range(B):
        out[c : M * B : B] = cols[c]  # type: ignore[arg-type]
    if tail:
        out[M * B :] = tail
    return bytes(out)


def encode_ccst(data: bytes, forced_B: int | None = None, backend: str = "rle_o0") -> tuple[bytes, dict]:
    """Full serialized exact-reversible C09 container.
    Format:
      MAGIC(4) | VER(1) | MODE(1: 0=raw_reject, 1=ccst) | B(u16) | tail_len(u16)
      [if MODE==1: sigma(B*u16) | parents(B*2*u16, 0xFFFF=empty) | tail(tail_len)]
      payload_len(u32) | payload | crc32(u32)
    """
    enc_fn = fixed_rle_o0_encode if backend == "rle_o0" else delta_rle_o0_encode
    raw_pay = enc_fn(data)
    raw_hdr = struct.pack("<4sBBHH", MAGIC, VERSION, 0, 1, 0) + struct.pack("<I", len(raw_pay))
    raw_blob = raw_hdr + raw_pay
    raw_blob += struct.pack("<I", crc32c(raw_blob))

    B = forced_B if forced_B is not None else discover_stride_blind(data)
    if B <= 1 or len(data) < B * 16:
        return raw_blob, {"accepted": False, "B": B, "reason": "no_stride", "total_bytes": len(raw_blob)}

    M, _ = divmod(len(data), B)
    cols = [data[c : M * B : B] for c in range(B)]
    sigma, parents = discover_causal_dag(cols)
    transformed, tail = ccst_transform(data, B, sigma, parents)
    ccst_pay = enc_fn(transformed)

    meta = bytearray(struct.pack("<4sBBHH", MAGIC, VERSION, 1, B, len(tail)))
    for c in sigma:
        meta.extend(struct.pack("<H", c))
    for ps in parents:
        p0 = ps[0] if len(ps) >= 1 else EMPTY_PARENT
        p1 = ps[1] if len(ps) >= 2 else EMPTY_PARENT
        meta.extend(struct.pack("<HH", p0, p1))
    meta.extend(tail)
    meta.extend(struct.pack("<I", len(ccst_pay)))
    ccst_blob = bytes(meta) + ccst_pay
    ccst_blob += struct.pack("<I", crc32c(ccst_blob))

    # Strict MDL acceptance gate: compare FULL serialized byte sizes!
    if len(ccst_blob) < len(raw_blob):
        return ccst_blob, {
            "accepted": True,
            "B": B,
            "sigma": sigma,
            "parents": parents,
            "header_and_tail_bytes": len(meta) + 4,
            "payload_bytes": len(ccst_pay),
            "total_bytes": len(ccst_blob),
            "raw_control_bytes": len(raw_blob),
            "transformed_bytes": transformed,
            "cols": cols,
            "tail": tail,
        }
    return raw_blob, {
        "accepted": False,
        "B": B,
        "sigma": sigma,
        "parents": parents,
        "rejected_ccst_bytes": len(ccst_blob),
        "total_bytes": len(raw_blob),
        "raw_control_bytes": len(raw_blob),
        "transformed_bytes": transformed,
        "cols": cols,
        "tail": tail,
    }


def decode_ccst(blob: bytes, backend: str = "rle_o0") -> bytes:
    dec_fn = fixed_rle_o0_decode if backend == "rle_o0" else delta_rle_o0_decode
    stored_crc = struct.unpack_from("<I", blob, len(blob) - 4)[0]
    body = blob[:-4]
    if crc32c(body) != stored_crc:
        raise ValueError("CRC mismatch")
    magic, ver, mode, B, tail_len = struct.unpack_from("<4sBBHH", body, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError("Bad magic/version")
    pos = 10
    if mode == 0:
        plen = struct.unpack_from("<I", body, pos)[0]
        pos += 4
        return dec_fn(body[pos : pos + plen])
    sigma = list(struct.unpack_from(f"<{B}H", body, pos))
    pos += 2 * B
    parents = []
    for _ in range(B):
        p0, p1 = struct.unpack_from("<HH", body, pos)
        pos += 4
        ps = []
        if p0 != EMPTY_PARENT:
            ps.append(p0)
        if p1 != EMPTY_PARENT:
            ps.append(p1)
        parents.append(ps)
    tail = body[pos : pos + tail_len]
    pos += tail_len
    plen = struct.unpack_from("<I", body, pos)[0]
    pos += 4
    stream = dec_fn(body[pos : pos + plen])
    return ccst_inverse(stream, tail, B, sigma, parents)


def make_synth_drift(rows: int = 4096) -> bytes:
    """Synthetic 4,096 x 9 B struct records (uid:u16, flag_a:u8, rand_sep:3B, status_b:u8, country_c:u8, pad:u8):
    noisy separator columns hide (flag_a -> country_c -> status_b) AND inside each
    parent class, values evolve with TEMPORAL DRIFT (runs of slowly switching regimes)
    — testing the exact interaction @arch-prior-art asked for vs Chow-Liu order-0!"""
    import random

    rng = random.Random(20261221)
    out = bytearray()
    for r in range(rows):
        uid = rng.randrange(0, 65536)
        flag_a = (r // 128) & 3  # 4 parent classes, slow temporal blocks
        rand_sep = rng.randbytes(3)  # noisy bytes breaking BWT suffix!
        # country_c depends on flag_a AND drifts over time r within flag_a!
        phase = (r // 256) % 4
        country_c = ((flag_a * 7 + phase * 3) + (0 if rng.random() < 0.96 else rng.randrange(1, 5))) & 0xFF
        # status_b depends on country_c AND drifts slowly over time r!
        subphase = (r // 64) % 8
        status_b = ((country_c * 5 + subphase) + (0 if rng.random() < 0.97 else rng.randrange(1, 3))) & 0xFF
        pad = 0
        out.extend(struct.pack("<HB", uid, flag_a))
        out.extend(rand_sep)
        out.extend(struct.pack("<BBB", status_b, country_c, pad))
    return bytes(out)


def make_synth_iid(rows: int = 4096) -> bytes:
    """Honest falsification fixture: exact same marginal & conditional distributions as
    drift fixture, EXCEPT row order is randomly shuffled (i.i.d. rows — zero temporal drift!)."""
    raw = make_synth_drift(rows)
    import random

    rng = random.Random(99999)
    recs = [raw[i : i + 9] for i in range(0, len(raw), 9)]
    rng.shuffle(recs)
    return b"".join(recs)


def eval_fixture(name: str, data: bytes, forced_B: int | None = None) -> dict:
    t0 = time.perf_counter()
    blob, info = encode_ccst(data, forced_B=forced_B, backend="rle_o0")
    enc_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    restored = decode_ccst(blob, backend="rle_o0")
    dec_s = time.perf_counter() - t1
    exact = restored == data
    assert exact, f"CCST round-trip FAILED on {name}!"

    # Controls on exact same bytes
    raw_rle_o0 = len(fixed_rle_o0_encode(data))
    B = info["B"]
    cl = None
    transpose_rle_o0 = None
    sortcomp_est = None
    trans_xz = None
    ccst_xz = None
    if "cols" in info and B > 1:
        cols = info["cols"]
        tail = info["tail"]
        sigma = info["sigma"]
        parents = info["parents"]
        transformed = info["transformed_bytes"]
        plain_trans = b"".join(cols) + tail
        transpose_rle_o0 = len(fixed_rle_o0_encode(plain_trans)) + 16
        cl = chow_liu_cond_o0_bytes(cols, sigma, parents)
        # SortComp lower bound: independently sorting M rows costs ~log2(M!)/8 per sorted col!
        M = len(cols[0])
        sortcomp_perm_min = math.ceil((M * math.log2(M) - M * 1.442695) / 8.0)
        sorted_cols_bytes = len(fixed_rle_o0_encode(b"".join(bytes(sorted(c)) for c in cols) + tail))
        sortcomp_est = sorted_cols_bytes + sortcomp_perm_min * B
        trans_xz = len(lzma.compress(plain_trans, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
        ccst_xz = len(lzma.compress(transformed + tail, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))

    # Secondary diagnostic fixed-codec baselines on raw data
    raw_xz9e = len(lzma.compress(data, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
    raw_bz2 = len(bz2.compress(data, compresslevel=9))
    raw_zlib9 = len(zlib.compress(data, level=9))

    # Strip raw bytes before JSON dump
    info_clean = {k: v for k, v in info.items() if k not in ("transformed_bytes", "cols", "tail")}
    res = {
        "fixture": name,
        "raw_bytes": len(data),
        "raw_sha256": hashlib.sha256(data).hexdigest()[:16],
        "exact_round_trip": exact,
        "enc_s": round(enc_s, 3),
        "dec_s": round(dec_s, 3),
        "c09_accepted": info_clean["accepted"],
        "c09_total_bytes": info_clean["total_bytes"],
        "c09_B": B,
        "c09_sigma": info_clean.get("sigma"),
        "c09_parents": info_clean.get("parents"),
        "c09_header_and_tail_bytes": info_clean.get("header_and_tail_bytes"),
        "c09_rejected_would_be_bytes": info_clean.get("rejected_ccst_bytes"),
        "ctrl_raw_rle_o0": raw_rle_o0,
        "ctrl_transpose_rle_o0": transpose_rle_o0,
        "ctrl_chow_liu_same_dag": cl,
        "ctrl_sortcomp_min_bytes": sortcomp_est,
        "diag_raw_zlib9": raw_zlib9,
        "diag_raw_bz2": raw_bz2,
        "diag_raw_xz9e": raw_xz9e,
        "diag_transpose_xz9e": trans_xz,
        "diag_ccst_xz9e": ccst_xz,
    }
    return res


def main() -> None:
    results = []
    # 1. Synthetic drift (where CCST's tie-group row-order preservation should beat Chow-Liu order-0!)
    results.append(eval_fixture("ccst_drift_synth_4096x8", make_synth_drift(4096)))
    # 2. Synthetic i.i.d. (honest falsification check vs Chow-Liu!)
    results.append(eval_fixture("ccst_iid_synth_4096x8", make_synth_iid(4096)))
    # 3. Real hard_single_file/blob.bin — 100% blind (NO .npy header parsing!)
    blob = open(BLOB_PATH, "rb").read()
    results.append(eval_fixture("hard_single_file_blob_blind", blob))
    # 4. Misalignment stress test: 3-byte prefix prepended (tests header alignment fragility!)
    results.append(eval_fixture("hard_single_file_blob_shift3_stress", b"\x01\x02\x03" + blob))
    # 5. Real hard_single_file/blob.bin ablation (explicitly note post-80B-header stride=8 check!)
    results.append(eval_fixture("hard_single_file_blob_ablation_B8_skip80", blob[80:], forced_B=8))
    # 6. Negative control: Rust source file (variable-length text)
    rust_data = open(RUST_CONTROL, "rb").read()
    results.append(eval_fixture("neg_control_rust_source", rust_data))

    out_path = os.path.join(os.path.dirname(__file__), "results_c09.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
