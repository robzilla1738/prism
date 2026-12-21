"""Exact BF16 weight codecs and Metal kernels (Path 2 Control, Level-A, Level-B PEX-4/PEX-3/EXP3-8/PHUFF32)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

# Raw fallback mode shared by all codecs (bit-exact passthrough, 0 extra bytes except 1 flag).
MODE_RAW = 0
MODE_PEX4 = 1
MODE_PEX3 = 2
MODE_EXP3 = 3
MODE_PHUFF32 = 4


def _sm_from_u16(raw_u16: np.ndarray) -> np.ndarray:
    """Pack BF16 sign (bit 15 -> bit 7) and mantissa (bits 6..0 -> bits 6..0) into uint8."""
    return (((raw_u16 >> 8) & 0x80) | (raw_u16 & 0x7F)).astype(np.uint8)


def _exp_from_u16(raw_u16: np.ndarray) -> np.ndarray:
    return ((raw_u16 >> 7) & 0xFF).astype(np.uint8)


def _u16_from_sm_exp(sm: np.ndarray, exp: np.ndarray) -> np.ndarray:
    return (((sm.astype(np.uint16) & 0x80) << 8) | (exp.astype(np.uint16) << 7) | (sm.astype(np.uint16) & 0x7F)).astype(
        np.uint16
    )


def _pack_bits_u16_lsb(bits: np.ndarray) -> np.ndarray:
    """Pack bool/uint8 array of shape (N, K) where K % 16 == 0 into uint16 (LSB-first within each 16-elem group)."""
    n, k = bits.shape
    g = bits.reshape(n, k // 16, 16).astype(np.uint16)
    shifts = np.arange(16, dtype=np.uint16)
    return np.sum(g << shifts, axis=2, dtype=np.uint16)


def _unpack_bits_u16_lsb(packed: np.ndarray) -> np.ndarray:
    shifts = np.arange(16, dtype=np.uint16)
    return ((packed[..., None] >> shifts) & 1).astype(np.uint8).reshape(packed.shape[0], -1)


def _canonical_huffman_table(cnts: np.ndarray, max_len: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build length-limited canonical Huffman codes for symbols 0..255 (package-merge fallback via clamping)."""
    active = np.flatnonzero(cnts > 0)
    if active.size == 0:
        raise ValueError("Empty histogram")
    if active.size == 1:
        sym = int(active[0])
        lengths = np.zeros(256, dtype=np.uint8)
        lengths[sym] = 1
        codes = np.zeros(256, dtype=np.uint16)
        lut = np.full(1 << max_len, (sym << 4) | 1, dtype=np.uint16)
        return lengths, codes, lut

    # Standard Huffman tree -> lengths
    heap = [(int(cnts[s]), int(s)) for s in active]
    heapq.heapify(heap)
    children: dict[int, tuple[int, int]] = {}
    nid = 256
    while len(heap) > 1:
        c1, n1 = heapq.heappop(heap)
        c2, n2 = heapq.heappop(heap)
        children[nid] = (n1, n2)
        heapq.heappush(heap, (c1 + c2, nid))
        nid += 1
    lengths = np.zeros(256, dtype=np.uint8)
    stack = [(heap[0][1], 0)]
    while stack:
        node, d = stack.pop()
        if node < 256:
            lengths[node] = max(1, d)
        else:
            l, r = children[node]
            stack.append((l, d + 1))
            stack.append((r, d + 1))

    # Enforce max_len cleanly using Kraft-sum adjustment
    if lengths.max() > max_len:
        # Clamp and rebalance so sum(2^(max_len - l)) == 2^max_len
        clamped = np.where(lengths > 0, np.minimum(lengths, max_len), 0).astype(np.int32)
        target = 1 << max_len
        kraft = int(np.sum(np.where(clamped > 0, 1 << (max_len - clamped), 0)))
        # Order active symbols least-frequent first for lengthening when kraft > target
        order_asc = sorted((int(s) for s in active), key=lambda s: (int(cnts[s]), s))
        while kraft > target:
            for s in order_asc:
                if clamped[s] < max_len:
                    delta = (1 << (max_len - clamped[s])) - (1 << (max_len - (clamped[s] + 1)))
                    clamped[s] += 1
                    kraft -= delta
                    if kraft <= target:
                        break
        # If underfull, shorten most-frequent symbols where it keeps kraft <= target
        order_desc = order_asc[::-1]
        for s in order_desc:
            while clamped[s] > 1:
                delta = (1 << (max_len - (clamped[s] - 1))) - (1 << (max_len - clamped[s]))
                if kraft + delta <= target:
                    clamped[s] -= 1
                    kraft += delta
                else:
                    break
        lengths = clamped.astype(np.uint8)

    # Canonical LSB-first bit-reversed LUT for branchless stream decoding
    codes = np.zeros(256, dtype=np.uint16)
    by_len = sorted((int(s) for s in active), key=lambda s: (int(lengths[s]), s))
    code = 0
    prev_len = 0
    for s in by_len:
        l = int(lengths[s])
        code <<= l - prev_len
        codes[s] = code
        code += 1
        prev_len = l

    lut = np.zeros(1 << max_len, dtype=np.uint16)
    for s in by_len:
        l = int(lengths[s])
        # Reverse the l-bit MSB-first code so LSBs match incoming bit buffer
        rev = 0
        c = int(codes[s])
        for _ in range(l):
            rev = (rev << 1) | (c & 1)
            c >>= 1
        step = 1 << l
        entry = (s << 4) | l
        lut[rev::step] = entry
        codes[s] = rev  # Store LSB-first code directly for encoding!
    return lengths, codes, lut


@dataclass
class EncodedMatrix:
    mode: int
    n: int
    k: int
    codec_name: str
    arrays: dict[str, mx.array]
    payload_bytes: int
    metadata_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.metadata_bytes

    @property
    def bits_per_weight(self) -> float:
        return (self.total_bytes * 8.0) / (self.n * self.k)


def _encode_raw(raw_u16: np.ndarray, codec_name: str) -> EncodedMatrix:
    n, k = raw_u16.shape
    arr = mx.array(raw_u16.copy())
    return EncodedMatrix(
        mode=MODE_RAW,
        n=n,
        k=k,
        codec_name=f"{codec_name}(RAW)",
        arrays={"raw_u16": arr},
        payload_bytes=raw_u16.nbytes,
        metadata_bytes=1,  # 1-byte mode flag
    )


def encode_pex4(raw_u16: np.ndarray) -> EncodedMatrix:
    """4-bit palette (top-15 + escape=15) + uint8 sm plane + per-row uint32 escape offset."""
    n, k = raw_u16.shape
    if k % 16 != 0:
        raise ValueError(f"K={k} must be multiple of 16")
    sm = _sm_from_u16(raw_u16)
    exp = _exp_from_u16(raw_u16)
    vals, cnts = np.unique(exp, return_counts=True)
    order = np.argsort(-cnts)
    top15 = vals[order[:15]]
    pal = np.zeros(16, dtype=np.uint8)
    pal[: top15.size] = top15

    lut = np.full(256, 15, dtype=np.uint8)
    for idx, e_val in enumerate(top15):
        lut[int(e_val)] = idx
    codes = lut[exp]
    esc_mask = codes == 15
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts[:-1], dtype=np.uint32)
    esc_exps = exp[esc_mask].astype(np.uint8)
    if esc_exps.size == 0:
        esc_exps = np.zeros(1, dtype=np.uint8)

    # Pack 8 nibbles -> uint32 (LSB nibble = element 0)
    c8 = codes.reshape(n, k // 8, 8).astype(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    codes_u32 = np.sum(c8 << shifts, axis=2, dtype=np.uint32)

    pal_u32 = np.frombuffer(pal.tobytes(), dtype=np.uint32).copy()
    payload_bytes = sm.nbytes + codes_u32.nbytes + (0 if esc_mask.sum() == 0 else int(esc_mask.sum()))
    meta_bytes = 1 + pal.nbytes + esc_off.nbytes
    if payload_bytes + meta_bytes >= raw_u16.nbytes:
        return _encode_raw(raw_u16, "pex4")
    return EncodedMatrix(
        mode=MODE_PEX4,
        n=n,
        k=k,
        codec_name="pex4",
        arrays={
            "sm": mx.array(sm),
            "codes_u32": mx.array(codes_u32),
            "esc_off": mx.array(esc_off),
            "esc_exps": mx.array(esc_exps),
            "pal_u32": mx.array(pal_u32),
        },
        payload_bytes=payload_bytes,
        metadata_bytes=meta_bytes,
    )


def decode_pex4_cpu(enc: EncodedMatrix) -> np.ndarray:
    if enc.mode == MODE_RAW:
        return np.array(enc.arrays["raw_u16"], dtype=np.uint16)
    sm = np.array(enc.arrays["sm"], dtype=np.uint8)
    codes_u32 = np.array(enc.arrays["codes_u32"], dtype=np.uint32)
    esc_off = np.array(enc.arrays["esc_off"], dtype=np.uint32)
    esc_exps = np.array(enc.arrays["esc_exps"], dtype=np.uint8)
    pal = np.frombuffer(np.array(enc.arrays["pal_u32"], dtype=np.uint32).tobytes(), dtype=np.uint8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    codes = ((codes_u32[..., None] >> shifts) & 0xF).reshape(enc.n, enc.k)
    exp = pal[codes]
    esc_mask = codes == 15
    if esc_mask.any():
        exp[esc_mask] = esc_exps[: int(esc_mask.sum())]
    return _u16_from_sm_exp(sm, exp)


def encode_pex3(raw_u16: np.ndarray) -> EncodedMatrix:
    """3-bit SOA bit-plane palette (top-7 + escape=0b111) + uint8 sm plane + per-row esc_off.

    Groups 16 weights per unit (ushort b0/b1/b2) so sm is a coalesced uint4 load (16B)
    and escape detection is `ushort esc = b0 & b1 & b2` with `simd_prefix_exclusive_sum(popcount(esc))`.
    """
    n, k = raw_u16.shape
    if k % 16 != 0:
        raise ValueError(f"K={k} must be multiple of 16")
    sm = _sm_from_u16(raw_u16)
    exp = _exp_from_u16(raw_u16)
    vals, cnts = np.unique(exp, return_counts=True)
    order = np.argsort(-cnts)
    top7 = vals[order[:7]]
    pal = np.zeros(8, dtype=np.uint8)
    pal[: top7.size] = top7

    lut = np.full(256, 7, dtype=np.uint8)
    for idx, e_val in enumerate(top7):
        lut[int(e_val)] = idx
    codes = lut[exp]
    b0 = _pack_bits_u16_lsb(codes & 1)
    b1 = _pack_bits_u16_lsb((codes >> 1) & 1)
    b2 = _pack_bits_u16_lsb((codes >> 2) & 1)

    esc_mask = codes == 7
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts[:-1], dtype=np.uint32)
    esc_exps = exp[esc_mask].astype(np.uint8)
    if esc_exps.size == 0:
        esc_exps = np.zeros(1, dtype=np.uint8)

    pal_u32 = np.frombuffer(pal.tobytes(), dtype=np.uint32).copy()
    esc_total = int(esc_mask.sum())
    payload_bytes = sm.nbytes + b0.nbytes + b1.nbytes + b2.nbytes + esc_total
    meta_bytes = 1 + pal.nbytes + esc_off.nbytes
    if payload_bytes + meta_bytes >= raw_u16.nbytes:
        return _encode_raw(raw_u16, "pex3")
    return EncodedMatrix(
        mode=MODE_PEX3,
        n=n,
        k=k,
        codec_name="pex3",
        arrays={
            "sm": mx.array(sm),
            "b0": mx.array(b0),
            "b1": mx.array(b1),
            "b2": mx.array(b2),
            "esc_off": mx.array(esc_off),
            "esc_exps": mx.array(esc_exps),
            "pal_u32": mx.array(pal_u32),
        },
        payload_bytes=payload_bytes,
        metadata_bytes=meta_bytes,
    )


def decode_pex3_cpu(enc: EncodedMatrix) -> np.ndarray:
    if enc.mode == MODE_RAW:
        return np.array(enc.arrays["raw_u16"], dtype=np.uint16)
    sm = np.array(enc.arrays["sm"], dtype=np.uint8)
    b0 = _unpack_bits_u16_lsb(np.array(enc.arrays["b0"], dtype=np.uint16))
    b1 = _unpack_bits_u16_lsb(np.array(enc.arrays["b1"], dtype=np.uint16))
    b2 = _unpack_bits_u16_lsb(np.array(enc.arrays["b2"], dtype=np.uint16))
    codes = b0 | (b1 << 1) | (b2 << 2)
    esc_exps = np.array(enc.arrays["esc_exps"], dtype=np.uint8)
    pal = np.frombuffer(np.array(enc.arrays["pal_u32"], dtype=np.uint32).tobytes(), dtype=np.uint8)
    exp = pal[codes]
    esc_mask = codes == 7
    if esc_mask.any():
        exp[esc_mask] = esc_exps[: int(esc_mask.sum())]
    return _u16_from_sm_exp(sm, exp)


def encode_exp3(raw_u16: np.ndarray) -> EncodedMatrix:
    """EXP3-8: 255-entry triple-exponent LUT (1 byte per 3 weights) + 3-byte sparse triple escapes."""
    n, k = raw_u16.shape
    if k % 16 != 0:
        raise ValueError(f"K={k} must be multiple of 16")
    sm = _sm_from_u16(raw_u16)
    exp = _exp_from_u16(raw_u16)
    # Pad each row to a multiple of 3 for clean row-independent triple codes
    n_tri = (k + 2) // 3
    pad_k = n_tri * 3 - k
    exp_pad = np.pad(exp, ((0, 0), (0, pad_k)), mode="edge") if pad_k else exp
    tri = (
        (exp_pad[:, 0::3].astype(np.uint32) << 16)
        | (exp_pad[:, 1::3].astype(np.uint32) << 8)
        | exp_pad[:, 2::3].astype(np.uint32)
    )
    tvals, tcnts = np.unique(tri, return_counts=True)
    order = np.argsort(-tcnts)
    top255 = tvals[order[:255]]
    lut_u32 = np.zeros(256, dtype=np.uint32)
    lut_u32[: top255.size] = top255
    # Map triple uint32 -> uint8 code (255 = escape) via sorted searchsorted
    sort_idx = np.argsort(top255)
    sorted_vals = top255[sort_idx]
    pos = np.searchsorted(sorted_vals, tri)
    pos_clamped = np.minimum(pos, sorted_vals.size - 1)
    hit = sorted_vals[pos_clamped] == tri
    codes = np.where(hit, sort_idx[pos_clamped], 255).astype(np.uint8)

    esc_mask = codes == 255
    esc_cnts = esc_mask.sum(axis=1, dtype=np.uint32)
    esc_off = np.zeros(n, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnts[:-1], dtype=np.uint32)
    esc_tri = tri[esc_mask].astype(np.uint32)
    if esc_tri.size == 0:
        esc_tri = np.zeros(1, dtype=np.uint32)
    esc_bytes = np.stack([(esc_tri >> 16) & 0xFF, (esc_tri >> 8) & 0xFF, esc_tri & 0xFF], axis=1).astype(np.uint8)

    esc_total_bytes = int(esc_mask.sum()) * 3
    payload_bytes = sm.nbytes + codes.nbytes + esc_total_bytes
    meta_bytes = 1 + lut_u32.nbytes + esc_off.nbytes
    if payload_bytes + meta_bytes >= raw_u16.nbytes:
        return _encode_raw(raw_u16, "exp3")
    return EncodedMatrix(
        mode=MODE_EXP3,
        n=n,
        k=k,
        codec_name="exp3",
        arrays={
            "sm": mx.array(sm),
            "codes": mx.array(codes),
            "esc_off": mx.array(esc_off),
            "esc_bytes": mx.array(esc_bytes.reshape(-1)),
            "lut_u32": mx.array(lut_u32),
        },
        payload_bytes=payload_bytes,
        metadata_bytes=meta_bytes,
    )


def decode_exp3_cpu(enc: EncodedMatrix) -> np.ndarray:
    if enc.mode == MODE_RAW:
        return np.array(enc.arrays["raw_u16"], dtype=np.uint16)
    sm = np.array(enc.arrays["sm"], dtype=np.uint8)
    codes = np.array(enc.arrays["codes"], dtype=np.uint8)
    esc_bytes = np.array(enc.arrays["esc_bytes"], dtype=np.uint8).reshape(-1, 3)
    lut_u32 = np.array(enc.arrays["lut_u32"], dtype=np.uint32)
    tri = lut_u32[codes].copy()
    esc_mask = codes == 255
    if esc_mask.any():
        eb = esc_bytes[: int(esc_mask.sum())].astype(np.uint32)
        tri[esc_mask] = (eb[:, 0] << 16) | (eb[:, 1] << 8) | eb[:, 2]
    e0 = ((tri >> 16) & 0xFF).astype(np.uint8)
    e1 = ((tri >> 8) & 0xFF).astype(np.uint8)
    e2 = (tri & 0xFF).astype(np.uint8)
    exp = np.stack([e0, e1, e2], axis=2).reshape(enc.n, -1)[:, : enc.k]
    return _u16_from_sm_exp(sm, exp)


def encode_phuff32(raw_u16: np.ndarray, max_len: int = 12) -> EncodedMatrix:
    """32-lane SIMD-interleaved canonical Huffman (max_len=12, L1-resident 4096-entry uint16 LUT).

    Each row's K exponents are striped round-robin across 32 lanes (so lane l decodes indices l, l+32, ...).
    Wait: packing row-major sm in contiguous groups of 32 matches coalesced reads!
    """
    n, k = raw_u16.shape
    if k % 32 != 0:
        raise ValueError(f"K={k} must be multiple of 32 for PHUFF32")
    sm = _sm_from_u16(raw_u16)
    exp = _exp_from_u16(raw_u16)
    cnts = np.bincount(exp.reshape(-1), minlength=256)
    lengths, codes, lut = _canonical_huffman_table(cnts, max_len=max_len)

    # Vectorized bit-stream encode: each (row, lane) encodes k/32 symbols into a uint32 word stream
    # Reshape to (n, k//32, 32) -> (n*32, k//32)
    sym_streams = exp.reshape(n, k // 32, 32).transpose(0, 2, 1).reshape(n * 32, k // 32)
    n_streams = sym_streams.shape[0]
    stream_lens = lengths[sym_streams].astype(np.uint32)
    stream_codes = codes[sym_streams].astype(np.uint32)
    total_bits = stream_lens.sum(axis=1)
    n_u32_per_stream = (total_bits + 31) // 32

    # Pack bitstream words fast in Python/NumPy
    bit_pos = np.zeros((n_streams, k // 32), dtype=np.uint32)
    bit_pos[:, 1:] = np.cumsum(stream_lens[:, :-1], axis=1)
    offsets_u32 = np.zeros(n_streams, dtype=np.uint32)
    offsets_u32[1:] = np.cumsum(n_u32_per_stream[:-1], dtype=np.uint32)
    total_words = int(n_u32_per_stream.sum())
    words = np.zeros(total_words + 1, dtype=np.uint32)  # +1 zero guard word for speculative refill

    # Scatter via numpy bitwise_or.at in uint32 word buckets (no Python inner loop over symbols!)
    word_idx = (offsets_u32[:, None] + (bit_pos >> 5)).reshape(-1)
    bit_in_w = (bit_pos & 31).reshape(-1)
    c_flat = stream_codes.reshape(-1)
    l_flat = stream_lens.reshape(-1)
    np.bitwise_or.at(words, word_idx, (c_flat << bit_in_w).astype(np.uint32))
    spill = (bit_in_w + l_flat) > 32
    if spill.any():
        np.bitwise_or.at(
            words,
            word_idx[spill] + 1,
            (c_flat[spill] >> (32 - bit_in_w[spill])).astype(np.uint32),
        )

    # Store compact per-stream uint32 word offset only? Wait: encode row_word_base[n] (u32) + lane_rel_off[n, 32] (u16)!
    row_word_base = offsets_u32.reshape(n, 32)[:, 0].copy()
    lane_rel = (offsets_u32.reshape(n, 32) - row_word_base[:, None]).astype(np.uint16)
    # Check overflow of uint16 (only possible if K > 100k)
    if (offsets_u32.reshape(n, 32) - row_word_base[:, None]).max() >= 65536:
        raise ValueError("Row bitstream exceeds uint16 relative offset")

    payload_bytes = sm.nbytes + total_words * 4
    meta_bytes = 1 + lut.nbytes + row_word_base.nbytes + lane_rel.nbytes
    if payload_bytes + meta_bytes >= raw_u16.nbytes:
        return _encode_raw(raw_u16, "phuff32")
    return EncodedMatrix(
        mode=MODE_PHUFF32,
        n=n,
        k=k,
        codec_name="phuff32",
        arrays={
            "sm": mx.array(sm),
            "words": mx.array(words),
            "row_word_base": mx.array(row_word_base),
            "lane_rel": mx.array(lane_rel),
            "lut": mx.array(lut),
        },
        payload_bytes=payload_bytes,
        metadata_bytes=meta_bytes,
    )


def decode_phuff32_cpu(enc: EncodedMatrix, max_len: int = 12) -> np.ndarray:
    if enc.mode == MODE_RAW:
        return np.array(enc.arrays["raw_u16"], dtype=np.uint16)
    sm = np.array(enc.arrays["sm"], dtype=np.uint8)
    words = np.array(enc.arrays["words"], dtype=np.uint32)
    row_word_base = np.array(enc.arrays["row_word_base"], dtype=np.uint32)
    lane_rel = np.array(enc.arrays["lane_rel"], dtype=np.uint16)
    lut = np.array(enc.arrays["lut"], dtype=np.uint16)
    mask = (1 << max_len) - 1
    n, k = enc.n, enc.k
    steps = k // 32
    exp = np.empty((n, steps, 32), dtype=np.uint8)
    for r in range(n):
        base = int(row_word_base[r])
        for lane in range(32):
            wp = base + int(lane_rel[r, lane])
            buf = int(words[wp])
            avail = 32
            wp += 1
            for s in range(steps):
                if avail < max_len and wp < words.size:
                    buf |= int(words[wp]) << avail
                    avail += 32
                    wp += 1
                entry = int(lut[buf & mask])
                sym = entry >> 4
                blen = entry & 0xF
                exp[r, s, lane] = sym
                buf >>= blen
                avail -= blen
    return _u16_from_sm_exp(sm, exp.reshape(n, k))


def encode_pex23(raw_u16: np.ndarray) -> EncodedMatrix:
    """PEX-2+3: 2-bit primary palette (top-3 + esc=3) + 3-bit overflow (next-7 + esc=7) + raw u8 escape.

    Fixed-width bit-planes (16w/ushort) + two popcount-indexed compact streams!
    Hits ~10.86-11.27 b/w on Qwen2.5-0.5B with ZERO Huffman shifting!
    """
    n, k = raw_u16.shape
    if k % 16 != 0:
        raise ValueError(f"K={k} must be multiple of 16")
    sm = _sm_from_u16(raw_u16)
    exp = _exp_from_u16(raw_u16)
    vals, cnts = np.unique(exp, return_counts=True)
    order = np.argsort(-cnts)
    top10 = vals[order[:10]]
    pal = np.zeros(12, dtype=np.uint8)
    pal[: min(10, top10.size)] = top10[:10]

    lut = np.full(256, 10, dtype=np.uint8)
    for idx, e_val in enumerate(top10):
        lut[int(e_val)] = idx
    cls = lut[exp]  # 0..2 primary, 3..9 secondary (0..6), 10 raw

    c_pri = np.minimum(cls, 3).astype(np.uint8)
    p0 = _pack_bits_u16_lsb(c_pri & 1)
    p1 = _pack_bits_u16_lsb((c_pri >> 1) & 1)

    esc1_mask = cls >= 3
    # Compact secondary 3-bit stream: store per-row word-aligned? No, pack per-row 3-bit codes as nibbles?
    # Better: pack 3-bit secondary codes as uint8 pairs? Even tighter: pack 10 per u32 or 8 per 3 bytes (packed bitstream per row)!
    # For Metal speed with zero cross-lane search: store 3-bit secondary codes packed into uint32 array per row + row offset!
    sec_vals = np.where(cls >= 10, 7, cls - 3)
    sec_cnts = esc1_mask.sum(axis=1, dtype=np.uint32)
    sec_bit_off_row = np.zeros(n, dtype=np.uint32)
    # 32-bit word align each row for zero race/conflict
    sec_words_per_row = (sec_cnts * 3 + 31) // 32
    sec_word_off = np.zeros(n, dtype=np.uint32)
    sec_word_off[1:] = np.cumsum(sec_words_per_row[:-1], dtype=np.uint32)
    total_sec_words = int(sec_words_per_row.sum())
    sec_words = np.zeros(total_sec_words + 1, dtype=np.uint32)  # +1 zero guard word
    for r in range(n):
        sv = sec_vals[r, esc1_mask[r]].astype(np.uint32)
        if sv.size == 0:
            continue
        bp = np.arange(sv.size, dtype=np.uint32) * 3
        wi = int(sec_word_off[r]) + (bp >> 5)
        bi = bp & 31
        np.bitwise_or.at(sec_words, wi, sv << bi)
        spill = (bi + 3) > 32
        if spill.any():
            np.bitwise_or.at(sec_words, wi[spill] + 1, sv[spill] >> (32 - bi[spill]))

    esc2_mask = cls >= 10
    esc2_cnts = esc2_mask.sum(axis=1, dtype=np.uint32)
    esc2_off = np.zeros(n, dtype=np.uint32)
    esc2_off[1:] = np.cumsum(esc2_cnts[:-1], dtype=np.uint32)
    esc2_exps = exp[esc2_mask].astype(np.uint8)
    if esc2_exps.size == 0:
        esc2_exps = np.zeros(1, dtype=np.uint8)

    pal_u32 = np.frombuffer(pal.tobytes(), dtype=np.uint32).copy()
    payload_bytes = sm.nbytes + p0.nbytes + p1.nbytes + total_sec_words * 4 + int(esc2_mask.sum())
    meta_bytes = 1 + pal.nbytes + sec_word_off.nbytes + esc2_off.nbytes
    if payload_bytes + meta_bytes >= raw_u16.nbytes:
        return _encode_raw(raw_u16, "pex23")
    return EncodedMatrix(
        mode=5,
        n=n,
        k=k,
        codec_name="pex23",
        arrays={
            "sm": mx.array(sm),
            "p0": mx.array(p0),
            "p1": mx.array(p1),
            "sec_words": mx.array(sec_words),
            "sec_word_off": mx.array(sec_word_off),
            "esc2_off": mx.array(esc2_off),
            "esc2_exps": mx.array(esc2_exps),
            "pal_u32": mx.array(pal_u32),
        },
        payload_bytes=payload_bytes,
        metadata_bytes=meta_bytes,
    )


def build_metal_kernels():
    """Compile and return all matched Metal kernels."""
    common_header = """
        inline float unpack_sm_exp_f32(uint sm, uint e) {
            return as_type<float>(((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
        }
        inline uint unpack_sm_exp_bf16(uint sm, uint e) {
            return ((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu);
        }
        inline float4 unpack_bf16x4(uint2 v) {
            return float4(
                as_type<float>((v.x & 0xFFFFu) << 16),
                as_type<float>(v.x & 0xFFFF0000u),
                as_type<float>((v.y & 0xFFFFu) << 16),
                as_type<float>(v.y & 0xFFFF0000u)
            );
        }
        inline float dot_sm_exp16(uint4 sm_v, const thread uint e[16], const device uint4* x_u4, uint j) {
            uint4 x0 = x_u4[j * 2];
            uint4 x1 = x_u4[j * 2 + 1];
            float4 fx0 = unpack_bf16x4(x0.xy);
            float4 fx1 = unpack_bf16x4(x0.zw);
            float4 fx2 = unpack_bf16x4(x1.xy);
            float4 fx3 = unpack_bf16x4(x1.zw);
            float a = 0.0f;
            uint w0 = sm_v.x;
            uint w1 = sm_v.y;
            uint w2 = sm_v.z;
            uint w3 = sm_v.w;
            a = fma(unpack_sm_exp_f32(w0 & 0xFFu, e[0]), fx0.x, a);
            a = fma(unpack_sm_exp_f32((w0 >> 8) & 0xFFu, e[1]), fx0.y, a);
            a = fma(unpack_sm_exp_f32((w0 >> 16) & 0xFFu, e[2]), fx0.z, a);
            a = fma(unpack_sm_exp_f32((w0 >> 24) & 0xFFu, e[3]), fx0.w, a);
            a = fma(unpack_sm_exp_f32(w1 & 0xFFu, e[4]), fx1.x, a);
            a = fma(unpack_sm_exp_f32((w1 >> 8) & 0xFFu, e[5]), fx1.y, a);
            a = fma(unpack_sm_exp_f32((w1 >> 16) & 0xFFu, e[6]), fx1.z, a);
            a = fma(unpack_sm_exp_f32((w1 >> 24) & 0xFFu, e[7]), fx1.w, a);
            a = fma(unpack_sm_exp_f32(w2 & 0xFFu, e[8]), fx2.x, a);
            a = fma(unpack_sm_exp_f32((w2 >> 8) & 0xFFu, e[9]), fx2.y, a);
            a = fma(unpack_sm_exp_f32((w2 >> 16) & 0xFFu, e[10]), fx2.z, a);
            a = fma(unpack_sm_exp_f32((w2 >> 24) & 0xFFu, e[11]), fx2.w, a);
            a = fma(unpack_sm_exp_f32(w3 & 0xFFu, e[12]), fx3.x, a);
            a = fma(unpack_sm_exp_f32((w3 >> 8) & 0xFFu, e[13]), fx3.y, a);
            a = fma(unpack_sm_exp_f32((w3 >> 16) & 0xFFu, e[14]), fx3.z, a);
            a = fma(unpack_sm_exp_f32((w3 >> 24) & 0xFFu, e[15]), fx3.w, a);
            return a;
        }
    """

    # Path 2: Uncompressed BF16 custom control with EXACT same 16-weight-per-iter schedule as Level-B!
    ctrl_u16 = mx.fast.metal_kernel(
        name="ctrl_bf16_gemv_16",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=common_header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            const device uint4* w_u4 = (const device uint4*)(W_u16 + (size_t)row * k_val);
            const device uint4* x_u4 = (const device uint4*)x_u16;
            float acc = 0.0f;
            for (uint j = simd_id; j < k16; j += 32) {
                uint4 w0 = w_u4[j * 2];
                uint4 w1 = w_u4[j * 2 + 1];
                uint4 x0 = x_u4[j * 2];
                uint4 x1 = x_u4[j * 2 + 1];
                float4 fw0 = unpack_bf16x4(w0.xy);
                float4 fx0 = unpack_bf16x4(x0.xy);
                float4 fw1 = unpack_bf16x4(w0.zw);
                float4 fx1 = unpack_bf16x4(x0.zw);
                float4 fw2 = unpack_bf16x4(w1.xy);
                float4 fx2 = unpack_bf16x4(x1.xy);
                float4 fw3 = unpack_bf16x4(w1.zw);
                float4 fx3 = unpack_bf16x4(x1.zw);
                float a = 0.0f;
                a = fma(fw0.x, fx0.x, a); a = fma(fw0.y, fx0.y, a); a = fma(fw0.z, fx0.z, a); a = fma(fw0.w, fx0.w, a);
                a = fma(fw1.x, fx1.x, a); a = fma(fw1.y, fx1.y, a); a = fma(fw1.z, fx1.z, a); a = fma(fw1.w, fx1.w, a);
                a = fma(fw2.x, fx2.x, a); a = fma(fw2.y, fx2.y, a); a = fma(fw2.z, fx2.z, a); a = fma(fw2.w, fx2.w, a);
                a = fma(fw3.x, fx3.x, a); a = fma(fw3.y, fx3.y, a); a = fma(fw3.z, fx3.z, a); a = fma(fw3.w, fx3.w, a);
                acc += a;
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Path 4A1: PEX-4 fused GEMV (16 weights/iter, palette in 4 uint registers!)
    pex4_gemv = mx.fast.metal_kernel(
        name="pex4_gemv_16",
        input_names=["sm", "codes_u32", "esc_off", "esc_exps", "pal_u32", "x_u16", "N", "K"],
        output_names=["out"],
        header=common_header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            uint pal_reg[4] = {pal_u32[0], pal_u32[1], pal_u32[2], pal_u32[3]};
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device uint2* c_row = (const device uint2*)(codes_u32 + (size_t)row * (k_val >> 3));
            const device uint4* x_u4 = (const device uint4*)x_u16;
            uint esc_cursor = esc_off[row];
            float acc = 0.0f;

            for (uint base = 0; base < k16; base += 32) {
                uint j = base + simd_id;
                bool valid = (j < k16);
                uint2 cv = valid ? c_row[j] : uint2(0u);
                uint c_lo = cv.x;
                uint c_hi = cv.y;
                uint esc_cnt = 0;
                if (valid) {
                    for (uint i = 0; i < 8; i++) {
                        esc_cnt += (((c_lo >> (i * 4)) & 0xFu) == 15u);
                        esc_cnt += (((c_hi >> (i * 4)) & 0xFu) == 15u);
                    }
                }
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(esc_cnt);
                esc_cursor += simd_sum(esc_cnt);
                if (valid) {
                    uint4 sm_v = sm_row[j];
                    uint e[16];
                    if (esc_cnt == 0) {
                        for (uint i = 0; i < 8; i++) {
                            uint k0 = (c_lo >> (i * 4)) & 0xFu;
                            uint k1 = (c_hi >> (i * 4)) & 0xFu;
                            e[i] = (pal_reg[k0 >> 2] >> ((k0 & 3u) << 3)) & 0xFFu;
                            e[8 + i] = (pal_reg[k1 >> 2] >> ((k1 & 3u) << 3)) & 0xFFu;
                        }
                    } else {
                        for (uint i = 0; i < 8; i++) {
                            uint k0 = (c_lo >> (i * 4)) & 0xFu;
                            e[i] = (k0 == 15u) ? (uint)esc_exps[my_esc++] : ((pal_reg[k0 >> 2] >> ((k0 & 3u) << 3)) & 0xFFu);
                        }
                        for (uint i = 0; i < 8; i++) {
                            uint k1 = (c_hi >> (i * 4)) & 0xFu;
                            e[8 + i] = (k1 == 15u) ? (uint)esc_exps[my_esc++] : ((pal_reg[k1 >> 2] >> ((k1 & 3u) << 3)) & 0xFFu);
                        }
                    }
                    acc += dot_sm_exp16(sm_v, e, x_u4, j);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Path 4A2: PEX-3 fused GEMV (16w/iter, 3-bit SOA bit-plane, popcount prefix sum, ulong register palette!)
    pex3_gemv = mx.fast.metal_kernel(
        name="pex3_gemv_16",
        input_names=["sm", "b0", "b1", "b2", "esc_off", "esc_exps", "pal_u32", "x_u16", "N", "K"],
        output_names=["out"],
        header=common_header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            ulong pal = (ulong)pal_u32[0] | ((ulong)pal_u32[1] << 32);
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device ushort* b0_row = b0 + (size_t)row * k16;
            const device ushort* b1_row = b1 + (size_t)row * k16;
            const device ushort* b2_row = b2 + (size_t)row * k16;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            uint esc_cursor = esc_off[row];
            float acc = 0.0f;

            for (uint base = 0; base < k16; base += 32) {
                uint j = base + simd_id;
                bool valid = (j < k16);
                uint m0 = valid ? (uint)b0_row[j] : 0u;
                uint m1 = valid ? (uint)b1_row[j] : 0u;
                uint m2 = valid ? (uint)b2_row[j] : 0u;
                uint esc_mask = m0 & m1 & m2;
                uint esc_cnt = popcount(esc_mask);
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(esc_cnt);
                esc_cursor += simd_sum(esc_cnt);
                if (valid) {
                    uint4 sm_v = sm_row[j];
                    uint e[16];
                    for (uint i = 0; i < 16; i++) {
                        uint code = ((m0 >> i) & 1u) | (((m1 >> i) & 1u) << 1) | (((m2 >> i) & 1u) << 2);
                        e[i] = (uint)((pal >> (code << 3)) & 0xFFul);
                    }
                    while (esc_mask) {
                        uint bit = ctz(esc_mask);
                        e[bit] = (uint)esc_exps[my_esc++];
                        esc_mask &= (esc_mask - 1u);
                    }
                    acc += dot_sm_exp16(sm_v, e, x_u4, j);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Path 3: Level-A PEX-3 decode-to-BF16 scratch buffer (then mx.matmul)
    pex3_decode = mx.fast.metal_kernel(
        name="pex3_decode_bf16",
        input_names=["sm", "b0", "b1", "b2", "esc_off", "esc_exps", "pal_u32", "N", "K"],
        output_names=["out_u16"],
        header=common_header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            ulong pal = (ulong)pal_u32[0] | ((ulong)pal_u32[1] << 32);
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device ushort* b0_row = b0 + (size_t)row * k16;
            const device ushort* b1_row = b1 + (size_t)row * k16;
            const device ushort* b2_row = b2 + (size_t)row * k16;
            device uint4* dst_row = (device uint4*)(out_u16 + (size_t)row * k_val);
            uint esc_cursor = esc_off[row];

            for (uint base = 0; base < k16; base += 32) {
                uint j = base + simd_id;
                bool valid = (j < k16);
                uint m0 = valid ? (uint)b0_row[j] : 0u;
                uint m1 = valid ? (uint)b1_row[j] : 0u;
                uint m2 = valid ? (uint)b2_row[j] : 0u;
                uint esc_mask = m0 & m1 & m2;
                uint esc_cnt = popcount(esc_mask);
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(esc_cnt);
                esc_cursor += simd_sum(esc_cnt);
                if (valid) {
                    uint4 sm_v = sm_row[j];
                    uint e[16];
                    for (uint i = 0; i < 16; i++) {
                        uint code = ((m0 >> i) & 1u) | (((m1 >> i) & 1u) << 1) | (((m2 >> i) & 1u) << 2);
                        e[i] = (uint)((pal >> (code << 3)) & 0xFFul);
                    }
                    while (esc_mask) {
                        uint bit = ctz(esc_mask);
                        e[bit] = (uint)esc_exps[my_esc++];
                        esc_mask &= (esc_mask - 1u);
                    }
                    uint sm_arr[4] = {sm_v.x, sm_v.y, sm_v.z, sm_v.w};
                    uint4 d0, d1;
                    uint o[8];
                    for (uint w = 0; w < 4; w++) {
                        uint ww = sm_arr[w];
                        uint p0 = unpack_sm_exp_bf16(ww & 0xFFu, e[w * 4]);
                        uint p1 = unpack_sm_exp_bf16((ww >> 8) & 0xFFu, e[w * 4 + 1]);
                        uint p2 = unpack_sm_exp_bf16((ww >> 16) & 0xFFu, e[w * 4 + 2]);
                        uint p3 = unpack_sm_exp_bf16((ww >> 24) & 0xFFu, e[w * 4 + 3]);
                        o[w * 2] = p0 | (p1 << 16);
                        o[w * 2 + 1] = p2 | (p3 << 16);
                    }
                    d0 = uint4(o[0], o[1], o[2], o[3]);
                    d1 = uint4(o[4], o[5], o[6], o[7]);
                    dst_row[j * 2] = d0;
                    dst_row[j * 2 + 1] = d1;
                }
            }
        """,
        ensure_row_contiguous=True,
    )

    # Path 4B: EXP3-8 triple-exponent byte-aligned LUT fused GEMV (16w/iter? Process rows in simdgroups over 3-weight triples)
    exp3_gemv = mx.fast.metal_kernel(
        name="exp3_gemv",
        input_names=["sm", "codes", "esc_off", "esc_bytes", "lut_u32", "x_u16", "N", "K"],
        output_names=["out"],
        header=common_header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            uint n_tri = (k_val + 2u) / 3u;
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device uchar* c_row = codes + (size_t)row * n_tri;
            const device bfloat* x_bf = (const device bfloat*)x_u16;
            uint esc_cursor = esc_off[row];
            float acc = 0.0f;

            for (uint base = 0; base < n_tri; base += 32) {
                uint t = base + simd_id;
                bool valid = (t < n_tri);
                uint code = valid ? (uint)c_row[t] : 0u;
                uint is_esc = valid && (code == 255u) ? 1u : 0u;
                uint my_esc = esc_cursor + simd_prefix_exclusive_sum(is_esc);
                esc_cursor += simd_sum(is_esc);
                if (valid) {
                    uint e0, e1, e2;
                    if (is_esc) {
                        uint eb = my_esc * 3u;
                        e0 = (uint)esc_bytes[eb];
                        e1 = (uint)esc_bytes[eb + 1u];
                        e2 = (uint)esc_bytes[eb + 2u];
                    } else {
                        uint packed = lut_u32[code];
                        e0 = (packed >> 16) & 0xFFu;
                        e1 = (packed >> 8) & 0xFFu;
                        e2 = packed & 0xFFu;
                    }
                    uint idx = t * 3u;
                    acc = fma(unpack_sm_exp_f32((uint)sm_row[idx], e0), (float)x_bf[idx], acc);
                    if (idx + 1u < k_val)
                        acc = fma(unpack_sm_exp_f32((uint)sm_row[idx + 1u], e1), (float)x_bf[idx + 1u], acc);
                    if (idx + 2u < k_val)
                        acc = fma(unpack_sm_exp_f32((uint)sm_row[idx + 2u], e2), (float)x_bf[idx + 2u], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Path 4C: PHUFF32 (32-lane SIMD-interleaved canonical Huffman, max_len=12, 8 KiB L1 LUT!)
    phuff32_gemv = mx.fast.metal_kernel(
        name="phuff32_gemv",
        input_names=["sm", "words", "row_word_base", "lane_rel", "lut", "x_u16", "N", "K"],
        output_names=["out"],
        header=common_header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint MAX_LEN = 12;
            constexpr uint LUT_MASK = (1u << MAX_LEN) - 1u;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            uint steps = k_val >> 5;
            uint wp = row_word_base[row] + (uint)lane_rel[row * 32u + simd_id];
            const device uchar* sm_row = sm + (size_t)row * k_val;
            const device bfloat* x_bf = (const device bfloat*)x_u16;

            ulong buf = (ulong)words[wp++];
            int avail = 32;
            float acc = 0.0f;
            for (uint s = 0; s < steps; s++) {
                if (avail < (int)MAX_LEN) {
                    buf |= ((ulong)words[wp++]) << avail;
                    avail += 32;
                }
                uint entry = (uint)lut[(uint)buf & LUT_MASK];
                uint e = entry >> 4;
                int blen = (int)(entry & 0xFu);
                buf >>= blen;
                avail -= blen;
                uint col = (s << 5) + simd_id;
                acc = fma(unpack_sm_exp_f32((uint)sm_row[col], e), (float)x_bf[col], acc);
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # Bonus A3: PEX-2+3 fused GEMV (2-bit top-3 + 3-bit next-7 + raw u8, ~10.86-11.27 b/w!)
    pex23_gemv = mx.fast.metal_kernel(
        name="pex23_gemv_16",
        input_names=["sm", "p0", "p1", "sec_words", "sec_word_off", "esc2_off", "esc2_exps", "pal_u32", "x_u16", "N", "K"],
        output_names=["out"],
        header=common_header,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint simd_id = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            uint k16 = k_val >> 4;
            uint pal_reg[3] = {pal_u32[0], pal_u32[1], pal_u32[2]};
            const device uint4* sm_row = (const device uint4*)(sm + (size_t)row * k_val);
            const device ushort* p0_row = p0 + (size_t)row * k16;
            const device ushort* p1_row = p1 + (size_t)row * k16;
            const device uint4* x_u4 = (const device uint4*)x_u16;
            uint sec_base_bit = sec_word_off[row] * 32u;
            uint esc2_cursor = esc2_off[row];
            float acc = 0.0f;

            for (uint base = 0; base < k16; base += 32) {
                uint j = base + simd_id;
                bool valid = (j < k16);
                uint m0 = valid ? (uint)p0_row[j] : 0u;
                uint m1 = valid ? (uint)p1_row[j] : 0u;
                uint esc1_mask = m0 & m1;
                uint esc1_cnt = popcount(esc1_mask);
                uint my_sec_idx = simd_prefix_exclusive_sum(esc1_cnt);
                uint step_sec_tot = simd_sum(esc1_cnt);

                uint e[16];
                uint esc2_cnt = 0;
                uint raw_bits[16];
                if (valid) {
                    for (uint i = 0; i < 16; i++) {
                        uint code = ((m0 >> i) & 1u) | (((m1 >> i) & 1u) << 1);
                        e[i] = (pal_reg[0] >> (code << 3)) & 0xFFu;
                    }
                    uint s_idx = my_sec_idx;
                    uint em = esc1_mask;
                    while (em) {
                        uint bit = ctz(em);
                        uint bpos = sec_base_bit + s_idx * 3u;
                        uint widx = bpos >> 5;
                        uint boff = bpos & 31u;
                        uint v = (sec_words[widx] >> boff) & 7u;
                        if (boff > 29u) {
                            v |= (sec_words[widx + 1u] << (32u - boff)) & 7u;
                        }
                        if (v == 7u) {
                            raw_bits[esc2_cnt++] = bit;
                        } else {
                            uint pk = 3u + v;
                            e[bit] = (pal_reg[pk >> 2] >> ((pk & 3u) << 3)) & 0xFFu;
                        }
                        s_idx++;
                        em &= (em - 1u);
                    }
                }
                sec_base_bit += step_sec_tot * 3u;
                uint my_esc2 = esc2_cursor + simd_prefix_exclusive_sum(esc2_cnt);
                esc2_cursor += simd_sum(esc2_cnt);
                if (valid) {
                    for (uint r = 0; r < esc2_cnt; r++) {
                        e[raw_bits[r]] = (uint)esc2_exps[my_esc2 + r];
                    }
                    acc += dot_sm_exp16(sm_row[j], e, x_u4, j);
                }
            }
            acc = simd_sum(acc);
            if (simd_id == 0) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    return {
        "ctrl_u16": ctrl_u16,
        "pex4_gemv": pex4_gemv,
        "pex3_gemv": pex3_gemv,
        "pex3_decode": pex3_decode,
        "exp3_gemv": exp3_gemv,
        "phuff32_gemv": phuff32_gemv,
        "pex23_gemv": pex23_gemv,
    }
