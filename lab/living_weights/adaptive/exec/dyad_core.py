"""DYAD-SPEC Core Codecs & DVFS-Cool Metal Kernels (Zero-Duplicate, Lossless BF16).

Implements:
  1. `DYAD4+8` (`SM4_g32_e8m0` half-up + 1-byte exact monotonic tail + raw-BF16 CSR escapes
     + `MODE_RAW` CSPRNG fallback at 16.00 b/w).
     - Exact branch-free constant `0x7779b4980uL` (from @inventor #110, verified by assert).
     - Stream 1 (`q4` lane-major uint2 + `e8` E8M0/32) = 4.250 b/w for draft (`M_d = 1, 2`).
     - Stream 2 (`t8` lane-major uint4 + rare `b==255` CSR `esc_u16`) = ~8.05 b/w.
     - Verify (`M_v = 1..8`) reads Stream 1 + Stream 2 ONCE in exact `L32_e4_fma` order
       with `(float)as_type<bfloat>` hardware cast -> 0 bit diffs vs seq M=1 MLX BF16
       and zero cross-lane escape overhead on the fast path (`simd_any` SWAR 0xFF guard).
  2. Zero-Duplicate `INT6_g32_e8m0` Exact Tail for Contract-A Adaptive `lm_head` (`<= 12.0 b/w`!):
     - Stream 1 (scan-only, ~6.27 b/w): `q_lo4` + `q_hi2` + `e8` + `row_meta [rn2_up, wmax_n2_up]`.
     - Stream 2 (exact conditional `var`-bit tail, 3..8b per weight strictly from `qmag`!):
       per-chunk `uint16` rel byte offset (`0.125 b/w`) + `row_tail_off` + `b==255` `esc_u16`
       -> ~11.84 b/w TOTAL on Qwen2.5-7B `lm_head` (NO duplicate BF16/REX-4 copy!).
     - Supports BOTH:
       * Batched adaptive exact `lm_head` (`M=1..8`, single Stream 1 read, 0-CPU-round-trip,
         FTZ guard, dense exact fallback reading the SAME Stream 1+2!).
       * Dense exact `verify_m` (`M=1..8`, Contract B full logits) and `draft_m` (`M=1..2`, INT6).

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

MODE_RAW = 0
MODE_DYAD_512 = 1
MODE_DYAD_128 = 2
MODE_INT6_TAIL = 3

SM4_RND_PACK_U64 = 0x7779B4980
SM4_REL_LO_1_7 = (0, 192, 288, 352, 400, 432, 464)
SM4_REL_LO_ALL = np.array([0, 0, 192, 288, 352, 400, 432, 464], dtype=np.int32)

SM6_REL_LO_1_31 = (
    0, 192, 288, 352, 400, 432, 464, 496, 520, 536, 552, 568, 584, 600, 616, 632,
    644, 652, 660, 668, 676, 684, 692, 700, 708, 716, 724, 732, 740, 748, 756,
)
SM6_LENS_1_31 = (
    192, 96, 64, 48, 32, 32, 32, 24, 16, 16, 16, 16, 16, 16, 16, 12,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 12,
)
SM6_REL_LO_ALL = np.array([0] + list(SM6_REL_LO_1_31), dtype=np.int32)
SM6_LENS_ALL = np.array([255] + list(SM6_LENS_1_31), dtype=np.int32)
SM6_BITS_ALL = np.array(
    [8, 8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4],
    dtype=np.int32,
)

MAX_SURV = 16384


def _verify_tables() -> None:
    for m in range(1, 8):
        off = ((SM4_RND_PACK_U64 >> ((m - 1) * 5)) & 0x1F) << 4
        assert off == SM4_REL_LO_1_7[m - 1], (m, off)
    # Cross-check SM6 tables against exact half-up rounding at E_b=127 (scale=1.0).
    base = 126 << 7
    for q in range(1, 32):
        lo = base + SM6_REL_LO_1_31[q - 1]
        hi = lo + SM6_LENS_1_31[q - 1] - 1
        assert SM6_LENS_1_31[q - 1] <= (1 << int(SM6_BITS_ALL[q])), (q, SM6_LENS_1_31[q - 1])
        for bf in (lo, hi):
            val = float(np.uint32(bf << 16).view(np.float32))
            rq = int(min(max(np.floor(val + 0.5), 0.0), 31.0))
            assert rq == q, (q, bf, val, rq)


_verify_tables()


def gamma_d_up_f32(k: int) -> float:
    """Exact nextup FP32 of D*u/(1-D*u) for L32_e4_fma depth D = 4*ceil(K/128)+5."""
    d = 4 * ((k + 127) // 128) + 5
    u = 2.0 ** -24
    g = (d * u) / (1.0 - d * u)
    return float(np.nextafter(np.float32(g), np.float32(np.inf)))


def _up_n2_f32(mat64: np.ndarray) -> np.ndarray:
    n2_f64 = np.sqrt(np.sum(mat64 * mat64, axis=1)) * (1.0 + 1e-12)
    f32 = n2_f64.astype(np.float32)
    bad = f32.astype(np.float64) < n2_f64
    while np.any(bad):
        f32[bad] = np.nextafter(f32[bad], np.float32(np.inf))
        bad = f32.astype(np.float64) < n2_f64
    return np.nextafter(f32, np.float32(np.inf))


@dataclass
class DyadMatrix:
    mode: int
    n: int
    k: int
    shift: int
    arrays: dict[str, mx.array]
    s1_bytes: int
    s2_bytes: int
    orig_bytes: int
    esc_count: int
    meta_bytes: int = 0

    @property
    def resident_bytes(self) -> int:
        return self.s1_bytes + self.s2_bytes + self.meta_bytes

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_dyad48(raw_u16: np.ndarray, shift: int = 2) -> DyadMatrix:
    """Encode BF16 [N, K] into lossless DYAD4+8 (SM4_g32_e8m0 + 1B tail + CSR u16 esc).

    Falls back to MODE_RAW (16.00 b/w) if K % 128 != 0, non-finite weights exist,
    or compressed size >= orig_bytes (CSPRNG safety).
    """
    n, k = raw_u16.shape
    orig = raw_u16.nbytes
    if k % 128 != 0 or shift not in (2, 3):
        return DyadMatrix(MODE_RAW, n, k, shift, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)

    exp = ((raw_u16 >> 7) & 0xFF).astype(np.int32)
    if np.any(exp == 0xFF):
        return DyadMatrix(MODE_RAW, n, k, shift, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)

    ng = k // 32
    u = raw_u16.reshape(n, ng, 32)
    sgn = (u >> 15) & 1
    mag_u16 = (u & 0x7FFF).astype(np.int32)
    e3 = exp.reshape(n, ng, 32)
    gmax = np.max(e3, axis=2, keepdims=True)
    e_b = np.clip(gmax - shift, 3, 250).astype(np.int32)
    scale = np.ldexp(np.ones(1, dtype=np.float64), e_b - 127).astype(np.float32)
    wf = (u.astype(np.uint32) << 16).view(np.float32)
    qmag = np.clip(np.floor(np.abs(wf) / scale + 0.5), 0, 7).astype(np.int32)

    base = (e_b - 1) << 7
    b_nz = mag_u16 - (base + SM4_REL_LO_ALL[qmag])
    max_b_lut = np.array([254, 191, 95, 63, 47, 31, 31, 47 if shift == 2 else 175], dtype=np.int32)
    nz_ok = (qmag >= 1) & (b_nz >= 0) & (b_nz <= max_b_lut[qmag])
    b_z = (base - 1) - mag_u16
    z_ok = (qmag == 0) & (b_z >= 0) & (b_z <= 254)
    esc_mask = ~(nz_ok | z_ok)
    b_code = np.where(z_ok, b_z, np.where(nz_ok, b_nz, 255)).astype(np.uint8)

    q4_nib = ((sgn << 3) | qmag).astype(np.uint16)  # (N, ng, 32)
    # Pack 4 weights/lane into uint16 matching L32_e4_fma order.
    q4_g4 = q4_nib.reshape(n, k // 4, 4)
    q4_u16 = (
        q4_g4[..., 0] | (q4_g4[..., 1] << 4) | (q4_g4[..., 2] << 8) | (q4_g4[..., 3] << 12)
    ).astype(np.uint16)  # (N, K/4)
    t8_u32 = np.frombuffer(b_code.reshape(n, k).tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()
    e8_u8 = e_b.reshape(n, ng).astype(np.uint8).copy()

    # Exact per-row escape CSR (2B raw BF16 u16 per escape, 4B offset per row).
    esc_flat = esc_mask.reshape(n, k)
    esc_cnt_row = esc_flat.sum(axis=1).astype(np.uint32)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_cnt_row, dtype=np.uint32)
    esc_cnt = int(esc_off[-1])
    if esc_cnt > 0:
        esc_vals = raw_u16[esc_flat].astype(np.uint16).copy()
    else:
        esc_vals = np.zeros(64, dtype=np.uint16)  # 128 B dummy avoids constant-space compile issue.

    if k % 512 == 0:
        mode = MODE_DYAD_512
        ch = k // 512
        # Lane-major per 512w chunk: 4 sub-steps per lane -> coalesced uint2 q4 + uint4 t8!
        q4_t = q4_u16.reshape(n, ch, 4, 32).transpose(0, 1, 3, 2).copy()
        q4_arr = np.frombuffer(q4_t.tobytes(), dtype=np.uint32).reshape(n, ch, 32, 2).copy()
        t8_arr = t8_u32.reshape(n, ch, 4, 32).transpose(0, 1, 3, 2).copy()  # (N, ch, 32, 4) uint32
    else:
        mode = MODE_DYAD_128
        ch = k // 128
        q4_arr = q4_u16.reshape(n, ch, 32).copy()
        t8_arr = t8_u32.reshape(n, ch, 32).copy()

    s1_bytes = q4_arr.nbytes + e8_u8.nbytes
    s2_bytes = t8_arr.nbytes + esc_off.nbytes + esc_vals.nbytes
    if s1_bytes + s2_bytes >= orig:
        return DyadMatrix(MODE_RAW, n, k, shift, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)

    # Store e8 as uint32-view or uint8 (mx.uint8 works cleanly in Metal!).
    return DyadMatrix(
        mode=mode, n=n, k=k, shift=shift,
        arrays={
            "q4": mx.array(q4_arr),
            "e8": mx.array(e8_u8),
            "t8": mx.array(t8_arr),
            "esc_off": mx.array(esc_off),
            "esc_u16": mx.array(esc_vals),
        },
        s1_bytes=s1_bytes, s2_bytes=s2_bytes, orig_bytes=orig, esc_count=esc_cnt,
    )


def decode_dyad48_cpu(mat: DyadMatrix) -> np.ndarray:
    if mat.mode == MODE_RAW:
        return np.array(mat.arrays["raw_u16"], dtype=np.uint16)
    n, k = mat.n, mat.k
    q4_raw = np.array(mat.arrays["q4"])
    t8_raw = np.array(mat.arrays["t8"])
    e8 = np.array(mat.arrays["e8"], dtype=np.int32).reshape(n, k // 32, 1)
    esc_u16 = np.array(mat.arrays["esc_u16"], dtype=np.uint16)
    if mat.mode == MODE_DYAD_512:
        ch = k // 512
        q4_u16 = np.frombuffer(q4_raw.tobytes(), dtype=np.uint16).reshape(n, ch, 32, 4).transpose(0, 1, 3, 2).reshape(n, k // 4)
        t8_u32 = t8_raw.reshape(n, ch, 32, 4).transpose(0, 1, 3, 2).reshape(n, k // 4)
    else:
        q4_u16 = q4_raw.reshape(n, k // 4)
        t8_u32 = t8_raw.reshape(n, k // 4)
    q4_nib = np.stack([(q4_u16 >> (4 * j)) & 0xF for j in range(4)], axis=2).reshape(n, k // 32, 32)
    b_code = np.frombuffer(t8_u32.tobytes(), dtype=np.uint8).reshape(n, k // 32, 32)
    sgn = (q4_nib >> 3) & 1
    qmag = (q4_nib & 7).astype(np.int32)
    base = (e8 - 1) << 7
    rec_mag = np.where(qmag == 0, (base - 1) - b_code.astype(np.int32), base + SM4_REL_LO_ALL[qmag] + b_code.astype(np.int32))
    out = ((sgn << 15) | (rec_mag & 0x7FFF)).astype(np.uint16).reshape(n, k)
    esc_mask = (b_code.reshape(n, k) == 255)
    cnt = int(esc_mask.sum())
    if cnt > 0:
        out[esc_mask] = esc_u16[:cnt]
    return out


def encode_int6_e8m0_tail(raw_u16: np.ndarray) -> DyadMatrix:
    """Encode BF16 [V, K] (K % 128 == 0) into zero-duplicate INT6_g32_e8m0 + exact var-bit tail!

    Stream 1 (~6.27 b/w, scan-only for pruning AND draft lm_head!):
      - `s1`: per 128w chunk (32 lanes x 4w/lane):
          lo4: 32 x uint16 (64 B)  — low 4 bits of [s:1][mag:5]
          hi2: 32 x uint8  (32 B)  — top 2 bits [s:1][mag[4]] (8b/lane: 4 x 2b!)
          e8:   4 x uint8   (4 B)  — E_b per 32 weights
          Total = 100 B/128w = 6.250 b/w!
      - `row_meta`: [V, 2] FP32 = [rn2_up, wmax_n2_up] (8 B/row = 0.018 b/w on 7B)
    Stream 2 (~5.57 b/w, ZERO duplicate, read ONLY for surviving rows!):
      - Exact `bits_var[qmag] ∈ {3..8}` packed sequentially per 128w chunk (LSB-first,
        each lane packs its 4 weights into <= 32 bits!).
      - `chunk_rel_off`: [V, K/128] uint16 relative byte offset inside row (`0.125 b/w`).
      - `row_tail_off`: [V+1] uint32 byte offset into `tail_bytes` (`0.009 b/w`).
      - `esc_off`: [V+1] uint32 + `esc_u16`: raw BF16 escapes for `qmag==0 && b==255`.
    Total on Qwen2.5-7B `lm_head`: ~11.84 b/w (806 MB vs 1,090 MB BF16, 0 duplicates!).
    """
    v, k = raw_u16.shape
    orig = raw_u16.nbytes
    if k % 128 != 0:
        return DyadMatrix(MODE_RAW, v, k, 4, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)

    exp = ((raw_u16 >> 7) & 0xFF).astype(np.int32)
    if np.any(exp == 0xFF):
        return DyadMatrix(MODE_RAW, v, k, 4, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)

    ng = k // 32
    ch = k // 128
    u = raw_u16.reshape(v, ng, 32)
    sgn = (u >> 15) & 1
    mag_u16 = (u & 0x7FFF).astype(np.int32)
    gmax = np.max(exp.reshape(v, ng, 32), axis=2, keepdims=True)
    e_b = np.clip(gmax - 4, 4, 249).astype(np.int32)
    scale = np.ldexp(np.ones(1, dtype=np.float64), e_b - 127).astype(np.float32)
    wf = (u.astype(np.uint32) << 16).view(np.float32)
    if float(np.max(np.abs(wf))) >= 2.0 ** 60:
        return DyadMatrix(MODE_RAW, v, k, 4, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)
    qmag = np.clip(np.floor(np.abs(wf) / scale + 0.5), 0, 31).astype(np.int32)

    # Certified residual + max norm metadata (FP64 -> nextafter(+inf) FP32).
    w64 = wf.astype(np.float64).reshape(v, k)
    wh64 = (np.where(sgn != 0, -1.0, 1.0) * qmag.astype(np.float64) * scale.astype(np.float64)).reshape(v, k)
    rn2_up = _up_n2_f32(w64 - wh64)
    wmax_n2_up = np.maximum(_up_n2_f32(w64), _up_n2_f32(wh64)).astype(np.float32)
    row_meta = np.stack([rn2_up, wmax_n2_up], axis=1).astype(np.float32).copy()

    # Pack Stream 1 (100 B/128w = 25 uint32/128w: 16 lo4 + 8 hi2 + 1 e8).
    q6 = ((sgn << 5) | qmag).reshape(v, ch, 32, 4).astype(np.uint32)
    lo4 = (
        (q6[..., 0] & 0xF) | ((q6[..., 1] & 0xF) << 4)
        | ((q6[..., 2] & 0xF) << 8) | ((q6[..., 3] & 0xF) << 12)
    ).astype(np.uint16)  # (V, ch, 32)
    hi2 = (
        ((q6[..., 0] >> 4) & 3) | (((q6[..., 1] >> 4) & 3) << 2)
        | (((q6[..., 2] >> 4) & 3) << 4) | (((q6[..., 3] >> 4) & 3) << 6)
    ).astype(np.uint8)  # (V, ch, 32)
    lo_u32 = np.frombuffer(lo4.tobytes(), dtype=np.uint32).reshape(v, ch, 16)
    hi_u32 = np.frombuffer(hi2.tobytes(), dtype=np.uint32).reshape(v, ch, 8)
    e8_u32 = np.frombuffer(e_b.reshape(v, ch, 4).astype(np.uint8).tobytes(), dtype=np.uint32).reshape(v, ch, 1)
    s1 = np.concatenate([lo_u32, hi_u32, e8_u32], axis=2).copy()  # (V, ch, 25) uint32 = 100 B/128w!

    # Compute exact tail codes `b_code` (0..254, 255 -> escape on mag==0).
    base = (e_b - 1) << 7
    b_nz = mag_u16 - (base + SM6_REL_LO_ALL[qmag])
    max_b = np.maximum(SM6_LENS_ALL[qmag] - 1, 0)
    nz_ok = (qmag >= 1) & (b_nz >= 0) & (b_nz <= max_b)
    b_z = (base - 1) - mag_u16
    z_ok = (qmag == 0) & (b_z >= 0) & (b_z <= 254)
    esc_mask = ~(nz_ok | z_ok)
    b_code = np.where(z_ok, b_z, np.where(nz_ok, b_nz, 255)).astype(np.uint32)

    # Escape CSR (per row).
    esc_flat = esc_mask.reshape(v, k)
    esc_off = np.zeros(v + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_flat.sum(axis=1), dtype=np.uint32)
    esc_cnt = int(esc_off[-1])
    esc_u16 = raw_u16[esc_flat].astype(np.uint16).copy() if esc_cnt > 0 else np.zeros(64, dtype=np.uint16)

    # Vectorized bit-packing of var-bit tail per 128w chunk (byte-aligned chunks!).
    q_c = qmag.reshape(v * ch, 128)
    b_c = b_code.reshape(v * ch, 128)
    bits_c = SM6_BITS_ALL[q_c]  # (V*ch, 128) int32 in {3..8}
    bit_pos = np.zeros((v * ch, 128), dtype=np.int32)
    np.cumsum(bits_c[:, :-1], axis=1, out=bit_pos[:, 1:])
    chunk_bytes = ((bit_pos[:, -1] + bits_c[:, -1] + 7) // 8).astype(np.int32)  # <= 128 B/chunk!
    # Guarantee 4-byte padded end of buffer so GPU can safely read unaligned uint32 words!
    row_cb = chunk_bytes.reshape(v, ch)
    row_rel = np.zeros((v, ch), dtype=np.uint16)
    row_rel[:, 1:] = np.cumsum(row_cb[:, :-1], axis=1, dtype=np.uint32).astype(np.uint16)
    row_bytes = row_cb.sum(axis=1, dtype=np.uint32)
    assert int(np.max(row_bytes)) <= 65535, "row tail bytes exceed uint16 rel offset!"
    row_tail_off = np.zeros(v + 1, dtype=np.uint32)
    row_tail_off[1:] = np.cumsum(row_bytes, dtype=np.uint32)
    total_tail_bytes = int(row_tail_off[-1])
    tail_buf = np.zeros(total_tail_bytes + 8, dtype=np.uint8)

    # Fast exact vectorized scatter into uint8 chunks via 128-lane byte-slice!
    # Max bits per chunk is 1024 -> 128 B = 16 x uint64? Pack per 128w chunk into uint8 array [V*ch, 132]:
    # Each element spans at most 2 bytes (`bp>>3` and `(bp>>3)+1`).
    byte_i = bit_pos >> 3
    bit_sh = bit_pos & 7
    row_byte_base = np.repeat(row_tail_off[:-1], ch) + row_rel.reshape(-1).astype(np.uint32)
    abs_bi = row_byte_base[:, None] + byte_i
    lo_b = ((b_c << bit_sh) & 0xFF).astype(np.uint8)
    hi_b = ((b_c >> (8 - bit_sh)) & 0xFF).astype(np.uint8)
    # Process in slices of 16 columns so collisions never occur? No, within one byte multiple elems collide -> loop 1..128?
    # Better: group by `b_len`? Actually bit_pos advances monotonically -> within 1 chunk, max 3 elems hit 1 byte (min 3 bits/elem)!
    # So split columns by `col % 3`? Still could collide? Use `np.bitwise_or.at` on chunks of rows (super fast in C)!
    step = max(1, 32768 // ch)
    for r0 in range(0, v, step):
        r1 = min(v, r0 + step)
        c0, c1 = r0 * ch, r1 * ch
        ai = abs_bi[c0:c1].reshape(-1)
        np.bitwise_or.at(tail_buf, ai, lo_b[c0:c1].reshape(-1))
        nz = hi_b[c0:c1].reshape(-1) != 0
        if np.any(nz):
            np.bitwise_or.at(tail_buf, ai[nz] + 1, hi_b[c0:c1].reshape(-1)[nz])

    s1_bytes = s1.nbytes
    meta_bytes = row_meta.nbytes
    s2_bytes = tail_buf.nbytes + row_rel.nbytes + row_tail_off.nbytes + esc_off.nbytes + esc_u16.nbytes
    if s1_bytes + meta_bytes + s2_bytes >= orig:
        return DyadMatrix(MODE_RAW, v, k, 4, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)

    return DyadMatrix(
        mode=MODE_INT6_TAIL, n=v, k=k, shift=4,
        arrays={
            "s1": mx.array(s1),
            "row_meta": mx.array(row_meta),
            "tail": mx.array(tail_buf),
            "row_rel": mx.array(row_rel),
            "row_tail_off": mx.array(row_tail_off),
            "esc_off": mx.array(esc_off),
            "esc_u16": mx.array(esc_u16),
        },
        s1_bytes=s1_bytes, s2_bytes=s2_bytes, orig_bytes=orig, esc_count=esc_cnt, meta_bytes=meta_bytes,
    )


def decode_int6_tail_cpu(mat: DyadMatrix) -> np.ndarray:
    if mat.mode == MODE_RAW:
        return np.array(mat.arrays["raw_u16"], dtype=np.uint16)
    v, k = mat.n, mat.k
    ch = k // 128
    s1 = np.array(mat.arrays["s1"], dtype=np.uint32)
    lo4 = np.frombuffer(s1[:, :, :16].tobytes(), dtype=np.uint16).reshape(v, ch, 32)
    hi2 = np.frombuffer(s1[:, :, 16:24].tobytes(), dtype=np.uint8).reshape(v, ch, 32)
    e8 = np.frombuffer(s1[:, :, 24:25].tobytes(), dtype=np.uint8).reshape(v, k // 32, 1).astype(np.int32)
    q6 = np.stack(
        [((lo4 >> (4 * j)) & 0xF) | (((hi2 >> (2 * j)) & 3) << 4) for j in range(4)], axis=3
    ).reshape(v * ch, 128)
    sgn = (q6 >> 5) & 1
    qmag = (q6 & 31).astype(np.int32)
    bits_c = SM6_BITS_ALL[qmag]
    bit_pos = np.zeros((v * ch, 128), dtype=np.int32)
    np.cumsum(bits_c[:, :-1], axis=1, out=bit_pos[:, 1:])

    tail_buf = np.array(mat.arrays["tail"], dtype=np.uint8)
    row_rel = np.array(mat.arrays["row_rel"], dtype=np.uint16)
    row_tail_off = np.array(mat.arrays["row_tail_off"], dtype=np.uint32)
    base_b = (np.repeat(row_tail_off[:-1], ch) + row_rel.reshape(-1).astype(np.uint32))[:, None] + (bit_pos >> 3)
    sh = bit_pos & 7
    word = tail_buf[base_b].astype(np.uint32) | (tail_buf[base_b + 1].astype(np.uint32) << 8)
    b_code = ((word >> sh) & ((1 << bits_c) - 1)).astype(np.int32).reshape(v, k // 32, 32)

    qmag3 = qmag.reshape(v, k // 32, 32)
    sgn3 = sgn.reshape(v, k // 32, 32)
    base = (e8 - 1) << 7
    rec_mag = np.where(qmag3 == 0, (base - 1) - b_code, base + SM6_REL_LO_ALL[qmag3] + b_code)
    out = ((sgn3 << 15) | (rec_mag & 0x7FFF)).astype(np.uint16).reshape(v, k)
    esc_mask = (qmag3.reshape(v, k) == 0) & (b_code.reshape(v, k) == 255)
    cnt = int(esc_mask.sum())
    if cnt > 0:
        out[esc_mask] = np.array(mat.arrays["esc_u16"], dtype=np.uint16)[:cnt]
    return out


# ---------------------------------------------------------------------------
# DVFS-Cool Metal Headers & Kernels (DYAD4+8 + Zero-Duplicate INT6_g32_e8m0)
# ---------------------------------------------------------------------------
_DYAD_HDR = """
#include <metal_stdlib>
using namespace metal;

constant ulong SM4_PACK = 0x7779b4980uL;
constant short SM6_REL[32] = {
    0, 0, 192, 288, 352, 400, 432, 464, 496, 520, 536, 552, 568, 584, 600, 616,
    632, 644, 652, 660, 668, 676, 684, 692, 700, 708, 716, 724, 732, 740, 748, 756
};
constant uchar SM6_BLEN[32] = {
    8, 8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4,
    4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4
};

inline float4 unpack_bf16x4_hw(uint2 v) {
    return float4(
        (float)as_type<bfloat>((ushort)(v.x & 0xFFFFu)),
        (float)as_type<bfloat>((ushort)(v.x >> 16)),
        (float)as_type<bfloat>((ushort)(v.y & 0xFFFFu)),
        (float)as_type<bfloat>((ushort)(v.y >> 16))
    );
}

inline float simd_sum_ordered(float acc) {
    acc += simd_shuffle_down(acc, 16);
    acc += simd_shuffle_down(acc, 8);
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);
    return acc;
}

inline uint swar_has_ff(uint x) {
    uint inv = ~x;
    return (inv - 0x01010101u) & ~inv & 0x80808080u;
}

// Fast branch-free DYAD4 draft decode for 4 nibbles packed in `ushort q4` at E8M0 `E_b`.
inline float4 dyad_draft4(ushort q4, uchar E_b) {
    uint sb = (uint)E_b << 23;
    uint q0 = (uint)(q4 & 0xFu);
    uint q1 = (uint)((q4 >> 4) & 0xFu);
    uint q2 = (uint)((q4 >> 8) & 0xFu);
    uint q3 = (uint)((q4 >> 12) & 0xFu);
    return float4(
        as_type<float>(sb | ((q0 & 8u) << 28)) * (float)(q0 & 7u),
        as_type<float>(sb | ((q1 & 8u) << 28)) * (float)(q1 & 7u),
        as_type<float>(sb | ((q2 & 8u) << 28)) * (float)(q2 & 7u),
        as_type<float>(sb | ((q3 & 8u) << 28)) * (float)(q3 & 7u)
    );
}

// Fast branch-free DYAD4+8 exact decode for 4 weights (fast path: no escape in lane!).
inline float dyad_exact_one(uint q_nib, uint b, uint base) {
    uint s = (q_nib >> 3) << 15;
    uint mag = q_nib & 7u;
    uint sh = (mag > 0u ? (mag - 1u) : 0u) * 5u;
    uint off = (uint)((SM4_PACK >> sh) & 0x1Fu) << 4;
    uint m_u16 = (mag == 0u) ? ((base - 1u) - b) : (base + off + b);
    return (float)as_type<bfloat>((ushort)(s | m_u16));
}

inline float4 dyad_exact4_fast(ushort q4, uint b_u32, uint base) {
    return float4(
        dyad_exact_one((uint)(q4 & 0xFu), b_u32 & 0xFFu, base),
        dyad_exact_one((uint)((q4 >> 4) & 0xFu), (b_u32 >> 8) & 0xFFu, base),
        dyad_exact_one((uint)((q4 >> 8) & 0xFu), (b_u32 >> 16) & 0xFFu, base),
        dyad_exact_one((uint)((q4 >> 12) & 0xFu), (b_u32 >> 24) & 0xFFu, base)
    );
}

inline float4 dyad_exact4_esc(
    ushort q4, uint b_u32, uint base,
    const device ushort* esc_u16, thread uint& esc_cur, uint lane
) {
    uint b0 = b_u32 & 0xFFu, b1 = (b_u32 >> 8) & 0xFFu;
    uint b2 = (b_u32 >> 16) & 0xFFu, b3 = (b_u32 >> 24) & 0xFFu;
    uint e0 = (b0 == 255u) ? 1u : 0u;
    uint e1 = (b1 == 255u) ? 1u : 0u;
    uint e2 = (b2 == 255u) ? 1u : 0u;
    uint e3 = (b3 == 255u) ? 1u : 0u;
    uint my_cnt = e0 + e1 + e2 + e3;
    uint pref = simd_prefix_exclusive_sum(my_cnt);
    uint tot = simd_sum(my_cnt);
    uint idx = esc_cur + pref;
    float w0 = e0 ? (float)as_type<bfloat>(esc_u16[idx++]) : dyad_exact_one((uint)(q4 & 0xFu), b0, base);
    float w1 = e1 ? (float)as_type<bfloat>(esc_u16[idx++]) : dyad_exact_one((uint)((q4 >> 4) & 0xFu), b1, base);
    float w2 = e2 ? (float)as_type<bfloat>(esc_u16[idx++]) : dyad_exact_one((uint)((q4 >> 8) & 0xFu), b2, base);
    float w3 = e3 ? (float)as_type<bfloat>(esc_u16[idx++]) : dyad_exact_one((uint)((q4 >> 12) & 0xFu), b3, base);
    esc_cur += tot;
    return float4(w0, w1, w2, w3);
}

inline float sm6_exact_one(uint q6, uint b, uint base) {
    uint s = (q6 >> 5) << 15;
    uint mag = q6 & 31u;
    uint m_u16 = (mag == 0u) ? ((base - 1u) - b) : (uint)((int)base + (int)SM6_REL[mag] + (int)b);
    return (float)as_type<bfloat>((ushort)(s | m_u16));
}

inline uint read_bits_u32(const device uchar* p, uint bit_off, uint nbits) {
    uint bi = bit_off >> 3;
    uint sh = bit_off & 7u;
    uint w = (uint)p[bi] | ((uint)p[bi + 1] << 8) | ((uint)p[bi + 2] << 16) | ((uint)p[bi + 3] << 24);
    uint hi = (uint)p[bi + 4];
    uint64_t full = (uint64_t)w | ((uint64_t)hi << 32);
    return (uint)(full >> sh) & (uint)((1uL << nbits) - 1uL);
}
"""


def _make_dyad_draft_kernel(mv: int, mode: int):
    is_512 = mode == MODE_DYAD_512
    accs_init = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    if is_512:
        body = f"""
            uint chunks = k_val >> 9;
            uint k4 = k_val >> 2;
            uint ng = k_val >> 5;
            const device uint2* qp = (const device uint2*)q4 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint2* xp = (const device uint2*)x_u16;
            uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {{
                uint2 qv = qp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                float4 w0 = dyad_draft4((ushort)(qv.x & 0xFFFFu), ep[ec]);
                float4 w1 = dyad_draft4((ushort)(qv.x >> 16),     ep[ec + 4u]);
                float4 w2 = dyad_draft4((ushort)(qv.y & 0xFFFFu), ep[ec + 8u]);
                float4 w3 = dyad_draft4((ushort)(qv.y >> 16),     ep[ec + 12u]);
                uint xb = (ch << 7) + lane;
                {" ".join(f'''
                {{
                    float4 fx0 = unpack_bf16x4_hw(xp[{m}u * k4 + xb]);
                    float4 fx1 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 32u]);
                    float4 fx2 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 64u]);
                    float4 fx3 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 96u]);
                    acc{m} = fma(w0.x, fx0.x, acc{m}); acc{m} = fma(w0.y, fx0.y, acc{m}); acc{m} = fma(w0.z, fx0.z, acc{m}); acc{m} = fma(w0.w, fx0.w, acc{m});
                    acc{m} = fma(w1.x, fx1.x, acc{m}); acc{m} = fma(w1.y, fx1.y, acc{m}); acc{m} = fma(w1.z, fx1.z, acc{m}); acc{m} = fma(w1.w, fx1.w, acc{m});
                    acc{m} = fma(w2.x, fx2.x, acc{m}); acc{m} = fma(w2.y, fx2.y, acc{m}); acc{m} = fma(w2.z, fx2.z, acc{m}); acc{m} = fma(w2.w, fx2.w, acc{m});
                    acc{m} = fma(w3.x, fx3.x, acc{m}); acc{m} = fma(w3.y, fx3.y, acc{m}); acc{m} = fma(w3.z, fx3.z, acc{m}); acc{m} = fma(w3.w, fx3.w, acc{m});
                }}''' for m in range(mv))}
            }}
        """
    else:
        body = f"""
            uint chunks = k_val >> 7;
            uint k4 = k_val >> 2;
            uint ng = k_val >> 5;
            const device ushort* qp = q4 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint2* xp = (const device uint2*)x_u16;
            uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {{
                float4 w0 = dyad_draft4(qp[ch * 32u], ep[ch * 4u + e_lane]);
                uint xb = (ch << 5) + lane;
                {" ".join(f'''
                {{
                    float4 fx0 = unpack_bf16x4_hw(xp[{m}u * k4 + xb]);
                    acc{m} = fma(w0.x, fx0.x, acc{m}); acc{m} = fma(w0.y, fx0.y, acc{m}); acc{m} = fma(w0.z, fx0.z, acc{m}); acc{m} = fma(w0.w, fx0.w, acc{m});
                }}''' for m in range(mv))}
            }}
        """
    outs = "\n".join(
        f"float s{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)s{m};"
        for m in range(mv)
    )
    return mx.fast.metal_kernel(
        name=f"dyad_draft_{'512' if is_512 else '128'}_m{mv}",
        input_names=["q4", "e8", "x_u16", "N", "K"],
        output_names=["out"],
        header=_DYAD_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            {accs_init}
            {body}
            {outs}
        """,
        ensure_row_contiguous=True,
    )


def _make_dyad_verify_kernel(mv: int, mode: int):
    is_512 = mode == MODE_DYAD_512
    accs_init = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    if is_512:
        body = f"""
            uint chunks = k_val >> 9;
            uint k4 = k_val >> 2;
            uint ng = k_val >> 5;
            const device uint2* qp = (const device uint2*)q4 + (size_t)row * chunks * 32u + lane;
            const device uint4* tp = (const device uint4*)t8 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint2* xp = (const device uint2*)x_u16;
            uint esc_cur = esc_off[row];
            uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {{
                uint2 qv = qp[ch * 32u];
                uint4 tv = tp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                uint b0 = ((uint)ep[ec] - 1u) << 7;
                uint b1 = ((uint)ep[ec + 4u] - 1u) << 7;
                uint b2 = ((uint)ep[ec + 8u] - 1u) << 7;
                uint b3 = ((uint)ep[ec + 12u] - 1u) << 7;
                ushort q0 = (ushort)(qv.x & 0xFFFFu), q1 = (ushort)(qv.x >> 16);
                ushort q2 = (ushort)(qv.y & 0xFFFFu), q3 = (ushort)(qv.y >> 16);
                uint has_e = swar_has_ff(tv.x) | swar_has_ff(tv.y) | swar_has_ff(tv.z) | swar_has_ff(tv.w);
                float4 w0, w1, w2, w3;
                if (!simd_any(has_e != 0u)) {{
                    w0 = dyad_exact4_fast(q0, tv.x, b0);
                    w1 = dyad_exact4_fast(q1, tv.y, b1);
                    w2 = dyad_exact4_fast(q2, tv.z, b2);
                    w3 = dyad_exact4_fast(q3, tv.w, b3);
                }} else {{
                    w0 = dyad_exact4_esc(q0, tv.x, b0, esc_u16, esc_cur, lane);
                    w1 = dyad_exact4_esc(q1, tv.y, b1, esc_u16, esc_cur, lane);
                    w2 = dyad_exact4_esc(q2, tv.z, b2, esc_u16, esc_cur, lane);
                    w3 = dyad_exact4_esc(q3, tv.w, b3, esc_u16, esc_cur, lane);
                }}
                uint xb = (ch << 7) + lane;
                {" ".join(f'''
                {{
                    float4 fx0 = unpack_bf16x4_hw(xp[{m}u * k4 + xb]);
                    float4 fx1 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 32u]);
                    float4 fx2 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 64u]);
                    float4 fx3 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 96u]);
                    acc{m} = fma(w0.x, fx0.x, acc{m}); acc{m} = fma(w0.y, fx0.y, acc{m}); acc{m} = fma(w0.z, fx0.z, acc{m}); acc{m} = fma(w0.w, fx0.w, acc{m});
                    acc{m} = fma(w1.x, fx1.x, acc{m}); acc{m} = fma(w1.y, fx1.y, acc{m}); acc{m} = fma(w1.z, fx1.z, acc{m}); acc{m} = fma(w1.w, fx1.w, acc{m});
                    acc{m} = fma(w2.x, fx2.x, acc{m}); acc{m} = fma(w2.y, fx2.y, acc{m}); acc{m} = fma(w2.z, fx2.z, acc{m}); acc{m} = fma(w2.w, fx2.w, acc{m});
                    acc{m} = fma(w3.x, fx3.x, acc{m}); acc{m} = fma(w3.y, fx3.y, acc{m}); acc{m} = fma(w3.z, fx3.z, acc{m}); acc{m} = fma(w3.w, fx3.w, acc{m});
                }}''' for m in range(mv))}
            }}
        """
    else:
        body = f"""
            uint chunks = k_val >> 7;
            uint k4 = k_val >> 2;
            uint ng = k_val >> 5;
            const device ushort* qp = q4 + (size_t)row * chunks * 32u + lane;
            const device uint* tp = t8 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint2* xp = (const device uint2*)x_u16;
            uint esc_cur = esc_off[row];
            uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {{
                ushort q0 = qp[ch * 32u];
                uint tv0 = tp[ch * 32u];
                uint b0 = ((uint)ep[ch * 4u + e_lane] - 1u) << 7;
                float4 w0;
                if (!simd_any(swar_has_ff(tv0) != 0u)) w0 = dyad_exact4_fast(q0, tv0, b0);
                else w0 = dyad_exact4_esc(q0, tv0, b0, esc_u16, esc_cur, lane);
                uint xb = (ch << 5) + lane;
                {" ".join(f'''
                {{
                    float4 fx0 = unpack_bf16x4_hw(xp[{m}u * k4 + xb]);
                    acc{m} = fma(w0.x, fx0.x, acc{m}); acc{m} = fma(w0.y, fx0.y, acc{m}); acc{m} = fma(w0.z, fx0.z, acc{m}); acc{m} = fma(w0.w, fx0.w, acc{m});
                }}''' for m in range(mv))}
            }}
        """
    outs = "\n".join(
        f"float s{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)s{m};"
        for m in range(mv)
    )
    return mx.fast.metal_kernel(
        name=f"dyad_verify_{'512' if is_512 else '128'}_m{mv}",
        input_names=["q4", "e8", "t8", "esc_off", "esc_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=_DYAD_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            {accs_init}
            {body}
            {outs}
        """,
        ensure_row_contiguous=True,
    )


def _make_dyad_embed_kernel(mode: int):
    is_512 = mode == MODE_DYAD_512
    if is_512:
        body = """
            uint chunks = k_val >> 9;
            uint ng = k_val >> 5;
            const device uint2* qp = (const device uint2*)q4 + (size_t)row * chunks * 32u + lane;
            const device uint4* tp = (const device uint4*)t8 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            uint esc_cur = esc_off[row];
            uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {
                uint2 qv = qp[ch * 32u];
                uint4 tv = tp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                uint b0 = ((uint)ep[ec] - 1u) << 7;
                uint b1 = ((uint)ep[ec + 4u] - 1u) << 7;
                uint b2 = ((uint)ep[ec + 8u] - 1u) << 7;
                uint b3 = ((uint)ep[ec + 12u] - 1u) << 7;
                float4 w[4];
                uint has_e = swar_has_ff(tv.x) | swar_has_ff(tv.y) | swar_has_ff(tv.z) | swar_has_ff(tv.w);
                if (!simd_any(has_e != 0u)) {
                    w[0] = dyad_exact4_fast((ushort)(qv.x & 0xFFFFu), tv.x, b0);
                    w[1] = dyad_exact4_fast((ushort)(qv.x >> 16), tv.y, b1);
                    w[2] = dyad_exact4_fast((ushort)(qv.y & 0xFFFFu), tv.z, b2);
                    w[3] = dyad_exact4_fast((ushort)(qv.y >> 16), tv.w, b3);
                } else {
                    w[0] = dyad_exact4_esc((ushort)(qv.x & 0xFFFFu), tv.x, b0, esc_u16, esc_cur, lane);
                    w[1] = dyad_exact4_esc((ushort)(qv.x >> 16), tv.y, b1, esc_u16, esc_cur, lane);
                    w[2] = dyad_exact4_esc((ushort)(qv.y & 0xFFFFu), tv.z, b2, esc_u16, esc_cur, lane);
                    w[3] = dyad_exact4_esc((ushort)(qv.y >> 16), tv.w, b3, esc_u16, esc_cur, lane);
                }
                uint ob = (size_t)tok * k_val + (ch << 9) + (lane << 2);
                for (uint sub = 0; sub < 4u; sub++) {
                    uint o = ob + sub * 128u;
                    out[o] = as_type<ushort>((bfloat)w[sub].x);
                    out[o + 1] = as_type<ushort>((bfloat)w[sub].y);
                    out[o + 2] = as_type<ushort>((bfloat)w[sub].z);
                    out[o + 3] = as_type<ushort>((bfloat)w[sub].w);
                }
            }
        """
    else:
        body = """
            uint chunks = k_val >> 7;
            uint ng = k_val >> 5;
            const device ushort* qp = q4 + (size_t)row * chunks * 32u + lane;
            const device uint* tp = t8 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            uint esc_cur = esc_off[row];
            uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {
                ushort q0 = qp[ch * 32u];
                uint tv0 = tp[ch * 32u];
                uint b0 = ((uint)ep[ch * 4u + e_lane] - 1u) << 7;
                float4 w0 = !simd_any(swar_has_ff(tv0) != 0u) ? dyad_exact4_fast(q0, tv0, b0) : dyad_exact4_esc(q0, tv0, b0, esc_u16, esc_cur, lane);
                uint o = (size_t)tok * k_val + (ch << 7) + (lane << 2);
                out[o] = as_type<ushort>((bfloat)w0.x); out[o + 1] = as_type<ushort>((bfloat)w0.y);
                out[o + 2] = as_type<ushort>((bfloat)w0.z); out[o + 3] = as_type<ushort>((bfloat)w0.w);
            }
        """
    return mx.fast.metal_kernel(
        name=f"dyad_embed_{'512' if is_512 else '128'}",
        input_names=["q4", "e8", "t8", "esc_off", "esc_u16", "ids", "K"],
        output_names=["out"],
        header=_DYAD_HDR,
        source=f"""
            uint tok = threadgroup_position_in_grid.x;
            uint lane = thread_index_in_simdgroup;
            uint row = ids[tok];
            uint k_val = K[0];
            {body}
        """,
        ensure_row_contiguous=True,
    )


def _make_dyad_dec_slab_kernel(mode: int):
    is_512 = mode == MODE_DYAD_512
    if is_512:
        body = """
            uint chunks = k_val >> 9;
            uint ng = k_val >> 5;
            const device uint2* qp = (const device uint2*)q4 + (size_t)row * chunks * 32u + lane;
            const device uint4* tp = (const device uint4*)t8 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            uint esc_cur = esc_off[row];
            uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {
                uint2 qv = qp[ch * 32u]; uint4 tv = tp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                uint b0 = ((uint)ep[ec] - 1u) << 7; uint b1 = ((uint)ep[ec + 4u] - 1u) << 7;
                uint b2 = ((uint)ep[ec + 8u] - 1u) << 7; uint b3 = ((uint)ep[ec + 12u] - 1u) << 7;
                float4 w[4];
                if (!simd_any((swar_has_ff(tv.x)|swar_has_ff(tv.y)|swar_has_ff(tv.z)|swar_has_ff(tv.w)) != 0u)) {
                    w[0] = dyad_exact4_fast((ushort)(qv.x & 0xFFFFu), tv.x, b0);
                    w[1] = dyad_exact4_fast((ushort)(qv.x >> 16), tv.y, b1);
                    w[2] = dyad_exact4_fast((ushort)(qv.y & 0xFFFFu), tv.z, b2);
                    w[3] = dyad_exact4_fast((ushort)(qv.y >> 16), tv.w, b3);
                } else {
                    w[0] = dyad_exact4_esc((ushort)(qv.x & 0xFFFFu), tv.x, b0, esc_u16, esc_cur, lane);
                    w[1] = dyad_exact4_esc((ushort)(qv.x >> 16), tv.y, b1, esc_u16, esc_cur, lane);
                    w[2] = dyad_exact4_esc((ushort)(qv.y & 0xFFFFu), tv.z, b2, esc_u16, esc_cur, lane);
                    w[3] = dyad_exact4_esc((ushort)(qv.y >> 16), tv.w, b3, esc_u16, esc_cur, lane);
                }
                uint ob = (size_t)lr * k_val + (ch << 9) + (lane << 2);
                for (uint sub = 0; sub < 4u; sub++) {
                    uint o = ob + sub * 128u;
                    out[o] = as_type<ushort>((bfloat)w[sub].x); out[o+1] = as_type<ushort>((bfloat)w[sub].y);
                    out[o+2] = as_type<ushort>((bfloat)w[sub].z); out[o+3] = as_type<ushort>((bfloat)w[sub].w);
                }
            }
        """
    else:
        body = """
            uint chunks = k_val >> 7; uint ng = k_val >> 5;
            const device ushort* qp = q4 + (size_t)row * chunks * 32u + lane;
            const device uint* tp = t8 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            uint esc_cur = esc_off[row]; uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {
                ushort q0 = qp[ch * 32u]; uint tv0 = tp[ch * 32u];
                uint b0 = ((uint)ep[ch * 4u + e_lane] - 1u) << 7;
                float4 w0 = !simd_any(swar_has_ff(tv0) != 0u) ? dyad_exact4_fast(q0, tv0, b0) : dyad_exact4_esc(q0, tv0, b0, esc_u16, esc_cur, lane);
                uint o = (size_t)lr * k_val + (ch << 7) + (lane << 2);
                out[o] = as_type<ushort>((bfloat)w0.x); out[o+1] = as_type<ushort>((bfloat)w0.y);
                out[o+2] = as_type<ushort>((bfloat)w0.z); out[o+3] = as_type<ushort>((bfloat)w0.w);
            }
        """
    return mx.fast.metal_kernel(
        name=f"dyad_dec_slab_{'512' if is_512 else '128'}",
        input_names=["q4", "e8", "t8", "esc_off", "esc_u16", "row_start", "n_sub", "K"],
        output_names=["out"],
        header=_DYAD_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * SGS + sg_id;
            uint ns = n_sub[0]; if (lr >= ns) return;
            uint row = row_start[0] + lr; uint k_val = K[0];
            {body}
        """,
        ensure_row_contiguous=True,
    )


def build_int6_tail_lm_head_kernels():
    """Zero-duplicate INT6_g32_e8m0 + exact var-bit tail kernels for lm_head!"""
    # 1. INT6 draft (M=1, 2) using Stream 1 ONLY (6.25 b/w!)
    def make_draft(mv: int):
        accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
        loads = "\n".join(f"""{{
            float4 fx = unpack_bf16x4_hw(xp[{m}u * k4 + (ch << 5) + lane]);
            acc{m} = fma(w0, fx.x, acc{m}); acc{m} = fma(w1, fx.y, acc{m});
            acc{m} = fma(w2, fx.z, acc{m}); acc{m} = fma(w3, fx.w, acc{m});
        }}""" for m in range(mv))
        outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * v_val + row] = (bfloat)sum_{m};" for m in range(mv))
        return mx.fast.metal_kernel(
            name=f"int6_lmh_draft_m{mv}",
            input_names=["s1", "x_u16", "V", "K"],
            output_names=["out"],
            header=_DYAD_HDR,
            source=f"""
                constexpr uint SGS = 8;
                uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * SGS + sg_id;
                uint v_val = V[0]; uint k_val = K[0];
                if (row >= v_val) return;
                uint chunks = k_val >> 7; uint k4 = k_val >> 2;
                const device uint* base_s1 = s1 + (size_t)row * chunks * 25u;
                const device uint2* xp = (const device uint2*)x_u16;
                uint e_lane = lane >> 3;
                {accs}
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_s1 + ch * 25u;
                    ushort lo = ((const device ushort*)cp)[lane];
                    uchar hi = ((const device uchar*)(cp + 16u))[lane];
                    uchar eb = ((const device uchar*)(cp + 24u))[e_lane];
                    uint sb = (uint)eb << 23;
                    uint q0 = (uint)(lo & 0xFu) | (((uint)hi & 3u) << 4);
                    uint q1 = (uint)((lo >> 4) & 0xFu) | ((((uint)hi >> 2) & 3u) << 4);
                    uint q2 = (uint)((lo >> 8) & 0xFu) | ((((uint)hi >> 4) & 3u) << 4);
                    uint q3 = (uint)((lo >> 12) & 0xFu) | ((((uint)hi >> 6) & 3u) << 4);
                    float w0 = as_type<float>(sb | ((q0 & 32u) << 26)) * (float)(q0 & 31u);
                    float w1 = as_type<float>(sb | ((q1 & 32u) << 26)) * (float)(q1 & 31u);
                    float w2 = as_type<float>(sb | ((q2 & 32u) << 26)) * (float)(q2 & 31u);
                    float w3 = as_type<float>(sb | ((q3 & 32u) << 26)) * (float)(q3 & 31u);
                    {loads}
                }}
                {outs}
            """,
            ensure_row_contiguous=True,
        )

    # 2. Dense exact INT6+tail verify (for Contract B full logits AND zero-duplicate fallback!)
    def make_exact_verify(mv: int):
        accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
        loads = "\n".join(f"""{{
            float4 fx = unpack_bf16x4_hw(xp[{m}u * k4 + (ch << 5) + lane]);
            acc{m} = fma(w0, fx.x, acc{m}); acc{m} = fma(w1, fx.y, acc{m});
            acc{m} = fma(w2, fx.z, acc{m}); acc{m} = fma(w3, fx.w, acc{m});
        }}""" for m in range(mv))
        outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * v_val + row] = (bfloat)sum_{m};" for m in range(mv))
        return mx.fast.metal_kernel(
            name=f"int6_lmh_exact_m{mv}",
            input_names=["s1", "tail", "row_rel", "row_tail_off", "esc_off", "esc_u16", "x_u16", "V", "K"],
            output_names=["out"],
            header=_DYAD_HDR,
            source=f"""
                constexpr uint SGS = 8;
                uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * SGS + sg_id;
                uint v_val = V[0]; uint k_val = K[0];
                if (row >= v_val) return;
                uint chunks = k_val >> 7; uint k4 = k_val >> 2;
                const device uint* base_s1 = s1 + (size_t)row * chunks * 25u;
                const device uchar* rt = tail + row_tail_off[row];
                const device ushort* rr = row_rel + (size_t)row * chunks;
                const device uint2* xp = (const device uint2*)x_u16;
                uint esc_cur = esc_off[row];
                uint e_lane = lane >> 3;
                {accs}
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_s1 + ch * 25u;
                    ushort lo = ((const device ushort*)cp)[lane];
                    uchar hi = ((const device uchar*)(cp + 16u))[lane];
                    uchar eb = ((const device uchar*)(cp + 24u))[e_lane];
                    uint base = ((uint)eb - 1u) << 7;
                    uint q0 = (uint)(lo & 0xFu) | (((uint)hi & 3u) << 4);
                    uint q1 = (uint)((lo >> 4) & 0xFu) | ((((uint)hi >> 2) & 3u) << 4);
                    uint q2 = (uint)((lo >> 8) & 0xFu) | ((((uint)hi >> 4) & 3u) << 4);
                    uint q3 = (uint)((lo >> 12) & 0xFu) | ((((uint)hi >> 6) & 3u) << 4);
                    uint l0 = SM6_BLEN[q0 & 31u], l1 = SM6_BLEN[q1 & 31u], l2 = SM6_BLEN[q2 & 31u], l3 = SM6_BLEN[q3 & 31u];
                    uint nb = l0 + l1 + l2 + l3;
                    uint bit_off = simd_prefix_exclusive_sum(nb);
                    const device uchar* ct = rt + rr[ch];
                    uint wbits = read_bits_u32(ct, bit_off, nb);
                    uint b0 = wbits & ((1u << l0) - 1u); wbits >>= l0;
                    uint b1 = wbits & ((1u << l1) - 1u); wbits >>= l1;
                    uint b2 = wbits & ((1u << l2) - 1u); wbits >>= l2;
                    uint b3 = wbits & ((1u << l3) - 1u);
                    uint e0 = ((q0 & 31u) == 0u && b0 == 255u) ? 1u : 0u;
                    uint e1 = ((q1 & 31u) == 0u && b1 == 255u) ? 1u : 0u;
                    uint e2 = ((q2 & 31u) == 0u && b2 == 255u) ? 1u : 0u;
                    uint e3 = ((q3 & 31u) == 0u && b3 == 255u) ? 1u : 0u;
                    uint mc = e0 + e1 + e2 + e3;
                    float w0, w1, w2, w3;
                    if (!simd_any(mc != 0u)) {{
                        w0 = sm6_exact_one(q0, b0, base); w1 = sm6_exact_one(q1, b1, base);
                        w2 = sm6_exact_one(q2, b2, base); w3 = sm6_exact_one(q3, b3, base);
                    }} else {{
                        uint idx = esc_cur + simd_prefix_exclusive_sum(mc);
                        uint tot = simd_sum(mc);
                        w0 = e0 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q0, b0, base);
                        w1 = e1 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q1, b1, base);
                        w2 = e2 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q2, b2, base);
                        w3 = e3 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q3, b3, base);
                        esc_cur += tot;
                    }}
                    {loads}
                }}
                {outs}
            """,
            ensure_row_contiguous=True,
        )

    # 3. Zero-CPU-round-trip 5-stage Adaptive Exact Contract-A `lm_head` over Stream 1 + Stream 2!
    #    Reads Stream 1 (6.27 b/w) ONCE, prunes ~99.5-99.95% of rows using certified @inventor #90/#91 bounds,
    #    then refines ONLY surviving rows from Stream 2 (`tail`) — ZERO duplicate copy!
    prep_x = mx.fast.metal_kernel(
        name="int6t_prep_x",
        input_names=["x_u16", "K"],
        output_names=["x_meta", "fb0"],
        source="""
            uint tid = thread_index_in_threadgroup;
            uint k_val = K[0];
            float sum2 = 0.0f; float mxabs = 0.0f; uint bad = 0u;
            for (uint c = tid; c < k_val; c += 256u) {
                float v = (float)as_type<bfloat>(x_u16[c]);
                if (!isfinite(v)) bad = 1u;
                float av = fabs(v); mxabs = max(mxabs, av); sum2 = fma(v, v, sum2);
            }
            threadgroup float s_sum[8]; threadgroup float s_max[8]; threadgroup uint s_bad[8];
            uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
            sum2 = simd_sum(sum2); mxabs = simd_max(mxabs); bad = simd_max(bad);
            if (lane == 0u) { s_sum[sg] = sum2; s_max[sg] = mxabs; s_bad[sg] = bad; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float ts = 0.0f; float tm = 0.0f; uint tb = 0u;
                for (uint i = 0; i < 8u; i++) { ts += s_sum[i]; tm = max(tm, s_max[i]); tb |= s_bad[i]; }
                if (tm >= exp2(60.0f) || !isfinite(ts)) tb = 1u;
                // Certified upward-rounded ||x||_2 (conservative FP32 nextafter slack).
                float n2 = sqrt(ts) * (1.0f + 1e-4f);
                x_meta[0] = n2;
                fb0[0] = tb;
            }
        """,
        ensure_row_contiguous=True,
    )

    stage1 = mx.fast.metal_kernel(
        name="int6t_stage1_bounds",
        input_names=["s1", "row_meta", "x_u16", "x_meta", "V", "K", "gamma_a"],
        output_names=["bounds_u32", "tg_max_val", "tg_max_idx", "s1_bad"],
        header=_DYAD_HDR,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint tg_id = threadgroup_position_in_grid.x;
            uint row = tg_id * SGS + sg_id;
            uint v_val = V[0]; uint k_val = K[0];
            float xn2 = x_meta[0]; float gamma_d = gamma_a[0];
            float lb_f = -INFINITY; uint bad_row = 0u;
            if (row < v_val) {
                uint chunks = k_val >> 7;
                const device uint* base_s1 = s1 + (size_t)row * chunks * 25u;
                const device uint2* xp = (const device uint2*)x_u16;
                uint e_lane = lane >> 3;
                float acc = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_s1 + ch * 25u;
                    ushort lo = ((const device ushort*)cp)[lane];
                    uchar hi = ((const device uchar*)(cp + 16u))[lane];
                    uchar eb = ((const device uchar*)(cp + 24u))[e_lane];
                    uint sb = (uint)eb << 23;
                    uint q0 = (uint)(lo & 0xFu) | (((uint)hi & 3u) << 4);
                    uint q1 = (uint)((lo >> 4) & 0xFu) | ((((uint)hi >> 2) & 3u) << 4);
                    uint q2 = (uint)((lo >> 8) & 0xFu) | ((((uint)hi >> 4) & 3u) << 4);
                    uint q3 = (uint)((lo >> 12) & 0xFu) | ((((uint)hi >> 6) & 3u) << 4);
                    float w0 = as_type<float>(sb | ((q0 & 32u) << 26)) * (float)(q0 & 31u);
                    float w1 = as_type<float>(sb | ((q1 & 32u) << 26)) * (float)(q1 & 31u);
                    float w2 = as_type<float>(sb | ((q2 & 32u) << 26)) * (float)(q2 & 31u);
                    float w3 = as_type<float>(sb | ((q3 & 32u) << 26)) * (float)(q3 & 31u);
                    float4 fx = unpack_bf16x4_hw(xp[(ch << 5) + lane]);
                    acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc);
                    acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
                }
                float yhat = simd_sum_ordered(acc);
                if (lane == 0u) {
                    float rn2 = row_meta[row * 2u];
                    float wn2 = row_meta[row * 2u + 1u];
                    // Rigorous @inventor #90/#91 slack (with 2-ULP FP32 mul upward guard + exact BF16 half-ULP bound).
                    float rad_f32 = (rn2 + 2.0f * gamma_d * wn2) * xn2 * (1.0f + 1e-5f);
                    float ay = fabs(yhat);
                    if (!isfinite(yhat) || !isfinite(rad_f32)) {
                        bad_row = 1u;
                        atomic_store_explicit(&bounds_u32[row], (0x7F80u << 16) | 0xFF80u, memory_order_relaxed);
                    } else {
                        // Conservative BF16 outward rounding: round_down(yhat - rad) and round_up(yhat + rad)!
                        float lo_r = yhat - rad_f32; float hi_r = yhat + rad_f32;
                        lo_r -= max(fabs(lo_r) * (1.0f / 128.0f), exp2(-126.0f));
                        hi_r += max(fabs(hi_r) * (1.0f / 128.0f), exp2(-126.0f));
                        bfloat lbf = (bfloat)lo_r; bfloat ubf = (bfloat)hi_r;
                        // Extra 1-ULP guard guarantees strict soundness vs exact BF16 RNE!
                        float l_chk = (float)lbf; float u_chk = (float)ubf;
                        if (l_chk > yhat - rad_f32) l_chk = nextafter(l_chk, -INFINITY);
                        if (u_chk < yhat + rad_f32) u_chk = nextafter(u_chk, INFINITY);
                        ushort lu = as_type<ushort>((bfloat)l_chk);
                        ushort uu = as_type<ushort>((bfloat)u_chk);
                        atomic_store_explicit(&bounds_u32[row], ((uint)uu << 16) | (uint)lu, memory_order_relaxed);
                        lb_f = (float)as_type<bfloat>(lu);
                    }
                }
            }
            threadgroup float sm_v[SGS]; threadgroup uint sm_i[SGS]; threadgroup uint sm_b[SGS];
            if (lane == 0u) { sm_v[sg_id] = lb_f; sm_i[sg_id] = row; sm_b[sg_id] = bad_row; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && lane == 0u) {
                float bv = -INFINITY; uint bi = 0xFFFFFFFFu; uint bb = 0u;
                for (uint i = 0; i < SGS; i++) {
                    bb |= sm_b[i];
                    if (sm_v[i] > bv || (sm_v[i] == bv && sm_i[i] < bi)) { bv = sm_v[i]; bi = sm_i[i]; }
                }
                atomic_store_explicit(&tg_max_val[tg_id], as_type<uint>(bv), memory_order_relaxed);
                atomic_store_explicit(&tg_max_idx[tg_id], bi, memory_order_relaxed);
                if (bb != 0u) atomic_store_explicit(&s1_bad[0], 1u, memory_order_relaxed);
            }
        """,
        atomic_outputs=True,
        ensure_row_contiguous=True,
    )

    stage2a = mx.fast.metal_kernel(
        name="int6t_stage2a_gmax",
        input_names=["tg_max_val", "tg_max_idx", "n_tg", "s1_bad", "fb0"],
        output_names=["gbest_val", "gbest_idx", "fb1"],
        source="""
            uint tid = thread_index_in_threadgroup;
            uint nt = n_tg[0];
            float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
            for (uint i = tid; i < nt; i += 256u) {
                float v = as_type<float>(tg_max_val[i]); uint idx = tg_max_idx[i];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            threadgroup float sv[8]; threadgroup uint si[8];
            uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off); uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float fv = -INFINITY; uint fi = 0xFFFFFFFFu;
                for (uint i = 0; i < 8u; i++) {
                    if (sv[i] > fv || (sv[i] == fv && si[i] < fi)) { fv = sv[i]; fi = si[i]; }
                }
                uint fb = fb0[0] | s1_bad[0];
                // MLX 0.33.0 FTZ guard (@inventor #96): fallback if |L_best| < 2^-126 or non-finite!
                if (!isfinite(fv) || fabs(fv) < exp2(-126.0f)) fb = 1u;
                gbest_val[0] = fv; gbest_idx[0] = fi; fb1[0] = fb;
            }
        """,
        ensure_row_contiguous=True,
    )

    stage2b = mx.fast.metal_kernel(
        name="int6t_stage2b_compact",
        input_names=["bounds_u32", "gbest_val", "gbest_idx", "V", "fb1", "max_surv_a"],
        output_names=["surv_idx", "surv_cnt", "fb2"],
        source="""
            uint tid = thread_position_in_grid.x;
            uint v_val = V[0]; uint maxs = max_surv_a[0];
            uint fb_in = fb1[0];
            if (tid == 0u && fb_in != 0u) atomic_store_explicit(&fb2[0], 1u, memory_order_relaxed);
            if (fb_in != 0u) return;
            float lbest = gbest_val[0]; uint bidx = gbest_idx[0];
            uint hit = 0u;
            if (tid < v_val) {
                ushort uu = (ushort)(bounds_u32[tid] >> 16);
                float ub = (float)as_type<bfloat>(uu);
                if (!isfinite(ub)) atomic_store_explicit(&fb2[0], 1u, memory_order_relaxed);
                else if (ub > lbest || (ub == lbest && tid <= bidx)) hit = 1u;
            }
            uint loc = simd_prefix_exclusive_sum(hit);
            uint ssum = simd_sum(hit);
            uint base = 0u;
            if (thread_index_in_simdgroup == 0u && ssum > 0u) {
                base = atomic_fetch_add_explicit(&surv_cnt[0], ssum, memory_order_relaxed);
            }
            base = simd_broadcast_first(base);
            if (hit != 0u) {
                uint pos = base + loc;
                if (pos < maxs) atomic_store_explicit(&surv_idx[pos], tid, memory_order_relaxed);
                else atomic_store_explicit(&fb2[0], 1u, memory_order_relaxed);
            }
        """,
        atomic_outputs=True,
        ensure_row_contiguous=True,
    )

    stage3_tail = mx.fast.metal_kernel(
        name="int6t_stage3_exact_tail",
        input_names=["s1", "tail", "row_rel", "row_tail_off", "esc_off", "esc_u16", "x_u16", "surv_idx", "surv_cnt", "fb2", "max_surv_a", "K"],
        output_names=["surv_logits"],
        header=_DYAD_HDR,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint s_slot = threadgroup_position_in_grid.x * SGS + sg_id;
            uint stride = threadgroups_per_grid.x * SGS;
            uint sc = surv_cnt[0];
            if (fb2[0] != 0u || sc <= 1u || sc > max_surv_a[0]) return;
            uint k_val = K[0]; uint chunks = k_val >> 7; uint e_lane = lane >> 3;
            const device uint2* xp = (const device uint2*)x_u16;
            for (uint si = s_slot; si < sc; si += stride) {
                uint row = surv_idx[si];
                const device uint* base_s1 = s1 + (size_t)row * chunks * 25u;
                const device uchar* rt = tail + row_tail_off[row];
                const device ushort* rr = row_rel + (size_t)row * chunks;
                uint esc_cur = esc_off[row];
                float acc = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_s1 + ch * 25u;
                    ushort lo = ((const device ushort*)cp)[lane];
                    uchar hi = ((const device uchar*)(cp + 16u))[lane];
                    uchar eb = ((const device uchar*)(cp + 24u))[e_lane];
                    uint base = ((uint)eb - 1u) << 7;
                    uint q0 = (uint)(lo & 0xFu) | (((uint)hi & 3u) << 4);
                    uint q1 = (uint)((lo >> 4) & 0xFu) | ((((uint)hi >> 2) & 3u) << 4);
                    uint q2 = (uint)((lo >> 8) & 0xFu) | ((((uint)hi >> 4) & 3u) << 4);
                    uint q3 = (uint)((lo >> 12) & 0xFu) | ((((uint)hi >> 6) & 3u) << 4);
                    uint l0 = SM6_BLEN[q0 & 31u], l1 = SM6_BLEN[q1 & 31u], l2 = SM6_BLEN[q2 & 31u], l3 = SM6_BLEN[q3 & 31u];
                    uint nb = l0 + l1 + l2 + l3;
                    uint bit_off = simd_prefix_exclusive_sum(nb);
                    uint wbits = read_bits_u32(rt + rr[ch], bit_off, nb);
                    uint b0 = wbits & ((1u << l0) - 1u); wbits >>= l0;
                    uint b1 = wbits & ((1u << l1) - 1u); wbits >>= l1;
                    uint b2 = wbits & ((1u << l2) - 1u); wbits >>= l2;
                    uint b3 = wbits & ((1u << l3) - 1u);
                    uint e0 = ((q0 & 31u) == 0u && b0 == 255u) ? 1u : 0u;
                    uint e1 = ((q1 & 31u) == 0u && b1 == 255u) ? 1u : 0u;
                    uint e2 = ((q2 & 31u) == 0u && b2 == 255u) ? 1u : 0u;
                    uint e3 = ((q3 & 31u) == 0u && b3 == 255u) ? 1u : 0u;
                    uint mc = e0 + e1 + e2 + e3;
                    float w0, w1, w2, w3;
                    if (!simd_any(mc != 0u)) {
                        w0 = sm6_exact_one(q0, b0, base); w1 = sm6_exact_one(q1, b1, base);
                        w2 = sm6_exact_one(q2, b2, base); w3 = sm6_exact_one(q3, b3, base);
                    } else {
                        uint idx = esc_cur + simd_prefix_exclusive_sum(mc);
                        uint tot = simd_sum(mc);
                        w0 = e0 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q0, b0, base);
                        w1 = e1 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q1, b1, base);
                        w2 = e2 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q2, b2, base);
                        w3 = e3 ? (float)as_type<bfloat>(esc_u16[idx++]) : sm6_exact_one(q3, b3, base);
                        esc_cur += tot;
                    }
                    float4 fx = unpack_bf16x4_hw(xp[(ch << 5) + lane]);
                    acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc);
                    acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
                }
                float s = simd_sum_ordered(acc);
                if (lane == 0u) surv_logits[si] = (float)(bfloat)s;
            }
        """,
        ensure_row_contiguous=True,
    )

    stage4 = mx.fast.metal_kernel(
        name="int6t_stage4_argmax",
        input_names=["surv_logits", "surv_idx", "surv_cnt", "gbest_idx", "fb2", "max_surv_a"],
        output_names=["tok_out", "meta_out"],
        source="""
            uint tid = thread_index_in_threadgroup;
            uint sc = surv_cnt[0]; uint fb = fb2[0]; uint maxs = max_surv_a[0];
            if (fb != 0u || sc > maxs) {
                if (tid == 0u) { tok_out[0] = gbest_idx[0]; meta_out[0] = sc; meta_out[1] = 1u; meta_out[2] = 0u; }
                return;
            }
            if (sc <= 1u) {
                if (tid == 0u) { tok_out[0] = (sc == 1u ? surv_idx[0] : gbest_idx[0]); meta_out[0] = sc; meta_out[1] = 0u; meta_out[2] = 0u; }
                return;
            }
            float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
            for (uint i = tid; i < sc; i += 256u) {
                float v = surv_logits[i]; uint idx = surv_idx[i];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            threadgroup float sv[8]; threadgroup uint si[8];
            uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off); uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float fv = -INFINITY; uint fi = 0xFFFFFFFFu;
                for (uint i = 0; i < 8u; i++) {
                    if (sv[i] > fv || (sv[i] == fv && si[i] < fi)) { fv = sv[i]; fi = si[i]; }
                }
                tok_out[0] = fi; meta_out[0] = sc; meta_out[1] = 0u; meta_out[2] = 1u;
            }
        """,
        ensure_row_contiguous=True,
    )

    return {
        "draft_m1": make_draft(1),
        "draft_m2": make_draft(2),
        "exact_m": {m: make_exact_verify(m) for m in (1, 2, 3, 4, 5, 6, 7, 8)},
        "prep_x": prep_x,
        "stage1": stage1,
        "stage2a": stage2a,
        "stage2b": stage2b,
        "stage3_tail": stage3_tail,
        "stage4": stage4,
    }


class DyadRunner:
    """Dispatches DYAD4+8 body kernels + zero-duplicate INT6_g32_e8m0 lm_head kernels."""

    def __init__(self, track_bytes: bool = False) -> None:
        self.d_draft = {(mode, mv): _make_dyad_draft_kernel(mv, mode) for mode in (MODE_DYAD_512, MODE_DYAD_128) for mv in (1, 2)}
        self.d_verify = {(mode, mv): _make_dyad_verify_kernel(mv, mode) for mode in (MODE_DYAD_512, MODE_DYAD_128) for mv in range(1, 9)}
        self.d_embed = {mode: _make_dyad_embed_kernel(mode) for mode in (MODE_DYAD_512, MODE_DYAD_128)}
        self.d_slab = {mode: _make_dyad_dec_slab_kernel(mode) for mode in (MODE_DYAD_512, MODE_DYAD_128)}
        self.lmh = build_int6_tail_lm_head_kernels()
        self._u32: dict[int, mx.array] = {}
        self._f32: dict[int, mx.array] = {}
        self.max_surv_a = mx.array([MAX_SURV], dtype=mx.uint32)
        mx.eval(self.max_surv_a)
        self.track_bytes = track_bytes
        self.reset_counters()

    def reset_counters(self) -> None:
        self.bytes_orig_bf16 = 0
        self.bytes_draft_read = 0
        self.bytes_verify_read = 0
        self.bytes_lmh_s1 = 0
        self.bytes_lmh_s2_cl = 0
        self.bytes_lmh_inter = 0
        self.bytes_lmh_fallback = 0
        self.lmh_fallbacks = 0
        self.lmh_calls = 0
        self.lmh_survivors_sum = 0

    @property
    def total_prism_bytes(self) -> int:
        return (
            self.bytes_draft_read + self.bytes_verify_read
            + self.bytes_lmh_s1 + self.bytes_lmh_s2_cl
            + self.bytes_lmh_inter + self.bytes_lmh_fallback
        )

    def _u32a(self, v: int) -> mx.array:
        a = self._u32.get(v)
        if a is None:
            a = mx.array([v], dtype=mx.uint32); mx.eval(a); self._u32[v] = a
        return a

    def _gamma(self, k: int) -> mx.array:
        a = self._f32.get(k)
        if a is None:
            a = mx.array([gamma_d_up_f32(k)], dtype=mx.float32); mx.eval(a); self._f32[k] = a
        return a

    def draft_linear(self, x_bf16: mx.array, mat: DyadMatrix) -> mx.array:
        orig = x_bf16.shape
        m = 1
        for d in orig[:-1]:
            m *= d
        x2 = x_bf16.reshape(m, mat.k)
        if self.track_bytes:
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_draft_read += mat.s1_bytes
        if mat.mode == MODE_RAW:
            return mx.matmul(x2, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig[:-1], mat.n)
        if mat.mode == MODE_INT6_TAIL:
            kern = self.lmh["draft_m1"] if m == 1 else self.lmh["draft_m2"]
            gx = ((mat.n + 7) // 8) * 256
            return kern(
                inputs=[mat.arrays["s1"], x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
                grid=(gx, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)
        kern = self.d_draft[(mat.mode, m)]
        gx = ((mat.n + 7) // 8) * 256
        a = mat.arrays
        return kern(
            inputs=[a["q4"], a["e8"], x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
        )[0].reshape(*orig[:-1], mat.n)

    def verify_linear(self, x_bf16: mx.array, mat: DyadMatrix) -> mx.array:
        orig = x_bf16.shape
        m = 1
        for d in orig[:-1]:
            m *= d
        x2 = x_bf16.reshape(m, mat.k)
        if mat.mode == MODE_RAW:
            if self.track_bytes:
                self.bytes_orig_bf16 += mat.orig_bytes
                self.bytes_verify_read += mat.orig_bytes
            return mx.matmul(x2, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig[:-1], mat.n)
        a = mat.arrays
        if m <= 8:
            if self.track_bytes:
                self.bytes_orig_bf16 += mat.orig_bytes
                self.bytes_verify_read += mat.resident_bytes
            gx = ((mat.n + 7) // 8) * 256
            if mat.mode == MODE_INT6_TAIL:
                kern = self.lmh["exact_m"][m]
                return kern(
                    inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"],
                            x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
                    grid=(gx, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
                )[0].reshape(*orig[:-1], mat.n)
            kern = self.d_verify[(mat.mode, m)]
            return kern(
                inputs=[a["q4"], a["e8"], a["t8"], a["esc_off"], a["esc_u16"], x2.view(mx.uint16),
                        self._u32a(mat.n), self._u32a(mat.k)],
                grid=(gx, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)

        # Prefill (M > 8): exact layer-slab decode -> native MLX NAX (0 bit diffs!).
        if self.track_bytes:
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_verify_read += mat.resident_bytes
        if mat.mode == MODE_INT6_TAIL:
            # Rare prefill path on lm_head: slice last token or decode in chunks of 8!
            parts = [self.verify_linear(x2[i : min(m, i + 8)], mat) for i in range(0, m, 8)]
            return mx.concatenate(parts, axis=0).reshape(*orig[:-1], mat.n)
        dec_k = self.d_slab[mat.mode]
        ns_max = max(128, ((128 * 1024 * 1024) // (mat.k * 2)) & ~127)
        if m <= 128 and mat.n * mat.k * 2 <= 192 * 1024 * 1024:
            ns_max = mat.n
        parts = []
        for rs in range(0, mat.n, ns_max):
            ns = min(ns_max, mat.n - rs)
            ws = dec_k(
                inputs=[a["q4"], a["e8"], a["t8"], a["esc_off"], a["esc_u16"],
                        self._u32a(rs), self._u32a(ns), self._u32a(mat.k)],
                grid=(((ns + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
            p = mx.matmul(x2, ws.T)
            if mat.n * mat.k * 2 > 8 * 1024 * 1024:
                mx.eval(p)
            parts.append(p)
        out_y = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
        return out_y.reshape(*orig[:-1], mat.n)

    def embed(self, ids: mx.array, mat: DyadMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mat.arrays["raw_u16"].view(mx.bfloat16)[ids]
        if mat.mode == MODE_INT6_TAIL:
            # Tied embedding fallback if needed: rarely called; handled directly in loader if tied.
            raise ValueError("Use DYAD4+8 for embed gather or keep tied raw copy separately.")
        orig = ids.shape
        flat = ids.reshape(-1).astype(mx.uint32)
        t_cnt = int(flat.size)
        a = mat.arrays
        y = self.d_embed[mat.mode](
            inputs=[a["q4"], a["e8"], a["t8"], a["esc_off"], a["esc_u16"], flat, self._u32a(mat.k)],
            grid=(t_cnt * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16],
        )[0].view(mx.bfloat16)
        return y.reshape(*orig, mat.k)

    def adaptive_lm_head_argmax(self, x_bf16: mx.array, mat: DyadMatrix, measure_exact_bytes: bool = False) -> tuple[mx.array, mx.array]:
        """Zero-duplicate Contract-A adaptive exact argmax for x_bf16 [1, K].

        When `fb != 0`, triggers dense exact fallback over the SAME Stream 1 + Stream 2
        inside the call (VETO #2 & VETO #3 resolved!).
        """
        v, k = mat.n, mat.k
        a = mat.arrays
        if mat.mode == MODE_RAW:
            lg = mx.matmul(x_bf16.reshape(1, k), a["raw_u16"].view(mx.bfloat16).T)
            tok = mx.argmax(lg, axis=-1).astype(mx.uint32)
            meta = mx.array([0, 1, 0], dtype=mx.uint32)
            mx.eval(tok, meta)
            if self.track_bytes or measure_exact_bytes:
                self.lmh_calls += 1
                self.lmh_fallbacks += 1
                self.bytes_orig_bf16 += mat.orig_bytes
                self.bytes_lmh_fallback += mat.orig_bytes
            return tok, meta
        x_u16 = x_bf16.reshape(1, k).view(mx.uint16)
        n_tg_s1 = (v + 7) // 8
        n_tg_s2b = (v + 255) // 256
        xm, fb0 = self.lmh["prep_x"](
            inputs=[x_u16, self._u32a(k)],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1,), (1,)], output_dtypes=[mx.float32, mx.uint32],
        )
        b_u32, tgv, tgi, s1b = self.lmh["stage1"](
            inputs=[a["s1"], a["row_meta"], x_u16, xm, self._u32a(v), self._u32a(k), self._gamma(k)],
            grid=(n_tg_s1 * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(v,), (n_tg_s1,), (n_tg_s1,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
            init_value=0,
        )
        gbv, gbi, fb1 = self.lmh["stage2a"](
            inputs=[tgv, tgi, self._u32a(n_tg_s1), s1b, fb0],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1,), (1,), (1,)], output_dtypes=[mx.float32, mx.uint32, mx.uint32],
        )
        s_idx, s_cnt, fb2 = self.lmh["stage2b"](
            inputs=[b_u32, gbv, gbi, self._u32a(v), fb1, self.max_surv_a],
            grid=(n_tg_s2b * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(MAX_SURV,), (1,), (1,)], output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
            init_value=0,
        )
        s_log = self.lmh["stage3_tail"](
            inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"],
                    x_u16, s_idx, s_cnt, fb2, self.max_surv_a, self._u32a(k)],
            grid=(64 * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(MAX_SURV,)], output_dtypes=[mx.float32],
        )[0]
        tok, meta = self.lmh["stage4"](
            inputs=[s_log, s_idx, s_cnt, gbi, fb2, self.max_surv_a],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1,), (3,)], output_dtypes=[mx.uint32, mx.uint32],
        )
        # Also guard fallback even when track_bytes is False (exact Contract A!).
        mx.eval(tok, meta)
        sc = int(meta[0].item())
        fb = int(meta[1].item())
        if self.track_bytes or measure_exact_bytes:
            n_ref = 0 if (sc <= 1 and fb == 0) else sc
            avg_tail_row = (mat.s2_bytes / v)
            ref_cl_per_row = int(((avg_tail_row + 127) // 128) * 128) + int((((k // 128) * 100 + 127) // 128) * 128)
            self.lmh_calls += 1
            self.lmh_survivors_sum += sc
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_lmh_s1 += mat.s1_bytes + mat.meta_bytes
            self.bytes_lmh_inter += v * 8 + n_tg_s1 * 16 + n_ref * 16
            self.bytes_lmh_s2_cl += n_ref * ref_cl_per_row
            if fb != 0:
                self.lmh_fallbacks += 1
                self.bytes_lmh_fallback += mat.resident_bytes
        if fb != 0:
            lg = self.verify_linear(x_bf16.reshape(1, k), mat)
            tok = mx.argmax(lg, axis=-1).astype(mx.uint32)
            mx.eval(tok)
        return tok, meta
