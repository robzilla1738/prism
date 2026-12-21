"""INT5_rnd_e3 (5.25 b/w Draft + 1B Flat Exact Tail) + Zero-Dup INT6_g32_e8m0 lm_head.

512w lane-major layout (100% coalesced across all 32 lanes, 16 weights/lane):
  - Stream 1 (5.250 b/w, DRAFT):
      * lo4: uint2 (8 B/lane -> low 4 bits of 16 weights)
      * hi1: ushort (2 B/lane -> sign/msb bit 4 of 16 weights, ZERO lane pairing!)
      * e8:  16 x uchar per 512w chunk (0.25 b/w)
  - Stream 2 (8.00 b/w + CSR raw BF16 escapes for mag==0 & exp<E-3, VERIFY):
      * t8:  uint4 (16 B/lane -> 1B monotonic offset b in 0..254; 255 -> escape)
      * esc_off: [N+1] uint32 + esc_u16: 2B raw BF16 (0 bit diffs incl. ±0/subnormal!)
  - Automatic MODE_RAW fallback (16.00 b/w) on K % 512 != 0, non-finite, or expansion.

Reuses zero-duplicate `INT6_g32_e8m0` (`11.85 b/w` on Qwen2.5-7B `lm_head`, NO duplicate
BF16/REX-4 copy!) from `dyad_core.py`, adding a **batched `M=1..8` adaptive exact `lm_head`**
so speculative verify reads Stream 1 (`6.27 b/w`) ONCE across all `M_v` verify tokens and
reads Stream 2 (`tail`) ONLY for surviving rows (zero-CPU-round-trip per token + FTZ guard
+ dense fallback over the SAME Stream 1+2 timed inside the call!).

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from dyad_core import (
    MAX_SURV,
    MODE_INT6_TAIL,
    MODE_RAW,
    _DYAD_HDR,
    DyadMatrix,
    build_int6_tail_lm_head_kernels,
    encode_int6_e8m0_tail,
    gamma_d_up_f32,
)

MODE_INT5_512 = 10


def _build_sm5_tables() -> tuple[list[int], list[int]]:
    rel = [0] * 16
    lens = [255] * 16
    base = 126 << 7
    lo, hi = [-1] * 16, [-1] * 16
    for bf in range(base, 131 << 7):
        val = float(np.uint32(bf << 16).view(np.float32))
        q = int(min(max(np.floor(val + 0.5), 0.0), 15.0))
        if q >= 1:
            r = bf - base
            if lo[q] == -1:
                lo[q] = r
            hi[q] = r
    for q in range(1, 16):
        rel[q] = lo[q]
        lens[q] = hi[q] - lo[q] + 1
    return rel, lens


SM5_REL_LO, SM5_LENS = _build_sm5_tables()
SM5_REL_NP = np.array(SM5_REL_LO, dtype=np.int32)
SM5_LEN_NP = np.array(SM5_LENS, dtype=np.int32)
SM5_F_LUT = [float(i) for i in range(16)] + [-float(i) for i in range(16)]


@dataclass
class Int5Matrix:
    mode: int
    n: int
    k: int
    arrays: dict[str, mx.array]
    s1_bytes: int
    s2_bytes: int
    orig_bytes: int
    esc_count: int

    @property
    def resident_bytes(self) -> int:
        return self.s1_bytes + self.s2_bytes

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_int5_512(raw_u16: np.ndarray) -> Int5Matrix:
    """Encode BF16 [N, K] (K % 512 == 0) into 512w lane-major INT5_rnd_e3 + 1B flat tail."""
    n, k = raw_u16.shape
    orig = raw_u16.nbytes
    if k % 512 != 0:
        return Int5Matrix(MODE_RAW, n, k, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.int32)
    if np.any(exp == 0xFF):
        return Int5Matrix(MODE_RAW, n, k, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)

    ng = k // 32
    ch = k // 512
    u = raw_u16.reshape(n, ng, 32)
    sgn = (u >> 15) & 1
    mag_u16 = (u & 0x7FFF).astype(np.int32)
    e_b = np.clip(np.max(exp.reshape(n, ng, 32), axis=2, keepdims=True) - 3, 4, 249).astype(np.int32)
    sc = np.ldexp(np.ones(1, dtype=np.float64), e_b - 127).astype(np.float32)
    wf = (u.astype(np.uint32) << 16).view(np.float32)
    qmag = np.clip(np.floor(np.abs(wf) / sc + 0.5), 0, 15).astype(np.int32)

    base = (e_b - 1) << 7
    b_nz = mag_u16 - (base + SM5_REL_NP[qmag])
    nz_ok = (qmag >= 1) & (b_nz >= 0) & (b_nz < SM5_LEN_NP[qmag])
    b_z = (base - 1) - mag_u16
    z_ok = (qmag == 0) & (b_z >= 0) & (b_z <= 254)
    esc_mask = ~(nz_ok | z_ok)
    b_code = np.where(z_ok, b_z, np.where(nz_ok, b_nz, 255)).astype(np.uint8)

    # Pack 4 weights/lane -> lo4 (uint16) + hi1 (4 bits), then transpose (4 sub-steps, 32 lanes) -> lane-major!
    q5 = ((sgn << 4) | qmag).reshape(n, ch, 4, 32, 4).astype(np.uint32)
    lo4_sub = (
        (q5[..., 0] & 0xF) | ((q5[..., 1] & 0xF) << 4)
        | ((q5[..., 2] & 0xF) << 8) | ((q5[..., 3] & 0xF) << 12)
    ).astype(np.uint16)  # (N, ch, 4, 32)
    hi1_sub = (
        ((q5[..., 0] >> 4) & 1) | (((q5[..., 1] >> 4) & 1) << 1)
        | (((q5[..., 2] >> 4) & 1) << 2) | (((q5[..., 3] >> 4) & 1) << 3)
    ).astype(np.uint16)  # (N, ch, 4, 32)
    lo4_lm = lo4_sub.transpose(0, 1, 3, 2).copy()  # (N, ch, 32, 4) uint16 -> uint2!
    lo4_arr = np.frombuffer(lo4_lm.tobytes(), dtype=np.uint32).reshape(n, ch, 32, 2).copy()
    hi1_lm = hi1_sub.transpose(0, 1, 3, 2).copy()  # (N, ch, 32, 4) uint16 -> 1 ushort/lane!
    hi1_arr = (
        hi1_lm[..., 0] | (hi1_lm[..., 1] << 4) | (hi1_lm[..., 2] << 8) | (hi1_lm[..., 3] << 12)
    ).astype(np.uint16).copy()  # (N, ch, 32)

    e8_arr = e_b.reshape(n, ng).astype(np.uint8).copy()
    t8_sub = np.frombuffer(b_code.reshape(n, k).tobytes(), dtype=np.uint32).reshape(n, ch, 4, 32)
    t8_arr = t8_sub.transpose(0, 1, 3, 2).copy()  # (N, ch, 32, 4) uint32 -> uint4!

    esc_flat = esc_mask.reshape(n, k)
    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(esc_flat.sum(axis=1), dtype=np.uint32)
    esc_cnt = int(esc_off[-1])
    esc_u16 = raw_u16[esc_flat].astype(np.uint16).copy() if esc_cnt > 0 else np.zeros(64, dtype=np.uint16)

    s1_bytes = lo4_arr.nbytes + hi1_arr.nbytes + e8_arr.nbytes
    s2_bytes = t8_arr.nbytes + esc_off.nbytes + esc_u16.nbytes
    if s1_bytes + s2_bytes >= orig:
        return Int5Matrix(MODE_RAW, n, k, {"raw_u16": mx.array(raw_u16.copy())}, orig, 0, orig, 0)
    return Int5Matrix(
        mode=MODE_INT5_512, n=n, k=k,
        arrays={
            "lo4": mx.array(lo4_arr), "hi1": mx.array(hi1_arr), "e8": mx.array(e8_arr),
            "t8": mx.array(t8_arr), "esc_off": mx.array(esc_off), "esc_u16": mx.array(esc_u16),
        },
        s1_bytes=s1_bytes, s2_bytes=s2_bytes, orig_bytes=orig, esc_count=esc_cnt,
    )


def decode_int5_512_cpu(mat: Int5Matrix) -> np.ndarray:
    if mat.mode == MODE_RAW:
        return np.array(mat.arrays["raw_u16"], dtype=np.uint16)
    n, k = mat.n, mat.k
    ch = k // 512
    lo4_lm = np.frombuffer(np.array(mat.arrays["lo4"]).tobytes(), dtype=np.uint16).reshape(n, ch, 32, 4)
    hi1_u16 = np.array(mat.arrays["hi1"], dtype=np.uint16).reshape(n, ch, 32)
    hi1_lm = np.stack([(hi1_u16 >> (4 * s)) & 0xF for s in range(4)], axis=3)
    lo4_sub = lo4_lm.transpose(0, 1, 3, 2).reshape(n, k // 4)
    hi1_sub = hi1_lm.transpose(0, 1, 3, 2).reshape(n, k // 4)
    q5 = np.stack([((lo4_sub >> (4 * j)) & 0xF) | (((hi1_sub >> j) & 1) << 4) for j in range(4)], axis=2).reshape(n, k // 32, 32)
    e8 = np.array(mat.arrays["e8"], dtype=np.int32).reshape(n, k // 32, 1)
    t8_lm = np.array(mat.arrays["t8"], dtype=np.uint32).reshape(n, ch, 32, 4)
    b_code = np.frombuffer(t8_lm.transpose(0, 1, 3, 2).tobytes(), dtype=np.uint8).reshape(n, k // 32, 32)
    sgn = (q5 >> 4) & 1
    qmag = (q5 & 15).astype(np.int32)
    base = (e8 - 1) << 7
    rec_mag = np.where(qmag == 0, (base - 1) - b_code.astype(np.int32), base + SM5_REL_NP[qmag] + b_code.astype(np.int32))
    out = ((sgn << 15) | (rec_mag & 0x7FFF)).astype(np.uint16).reshape(n, k)
    esc_mask = (b_code.reshape(n, k) == 255)
    cnt = int(esc_mask.sum())
    if cnt > 0:
        out[esc_mask] = np.array(mat.arrays["esc_u16"], dtype=np.uint16)[:cnt]
    return out


_INT5_HDR = _DYAD_HDR + f"""
constant float SM5_F[32] = {{{",".join(f"{v:.1f}f" for v in SM5_F_LUT)}}};
constant short SM5_REL[16] = {{{",".join(str(x) for x in SM5_REL_LO)}}};

inline float4 int5_draft4(ushort lo, uint h4, float sc) {{
    return float4(
        SM5_F[(lo & 0xFu) | ((h4 & 1u) << 4)] * sc,
        SM5_F[((lo >> 4) & 0xFu) | (((h4 >> 1) & 1u) << 4)] * sc,
        SM5_F[((lo >> 8) & 0xFu) | (((h4 >> 2) & 1u) << 4)] * sc,
        SM5_F[((lo >> 12) & 0xFu) | (((h4 >> 3) & 1u) << 4)] * sc
    );
}}

inline float int5_exact_one(uint q5, uint b, uint base) {{
    uint s = (q5 >> 4) << 15;
    uint mag = q5 & 15u;
    uint m_u16 = (mag == 0u) ? ((base - 1u) - b) : (uint)((int)base + (int)SM5_REL[mag] + (int)b);
    return (float)as_type<bfloat>((ushort)(s | m_u16));
}}

inline float4 int5_exact4_fast(ushort lo, uint h4, uint tv, uint base) {{
    return float4(
        int5_exact_one((uint)(lo & 0xFu) | ((h4 & 1u) << 4), tv & 0xFFu, base),
        int5_exact_one((uint)((lo >> 4) & 0xFu) | (((h4 >> 1) & 1u) << 4), (tv >> 8) & 0xFFu, base),
        int5_exact_one((uint)((lo >> 8) & 0xFu) | (((h4 >> 2) & 1u) << 4), (tv >> 16) & 0xFFu, base),
        int5_exact_one((uint)((lo >> 12) & 0xFu) | (((h4 >> 3) & 1u) << 4), (tv >> 24) & 0xFFu, base)
    );
}}

inline float4 int5_exact4_esc(
    ushort lo, uint h4, uint tv, uint base,
    const device ushort* esc_u16, thread uint& esc_cur
) {{
    uint b0 = tv & 0xFFu, b1 = (tv >> 8) & 0xFFu, b2 = (tv >> 16) & 0xFFu, b3 = (tv >> 24) & 0xFFu;
    uint e0 = (b0 == 255u) ? 1u : 0u;
    uint e1 = (b1 == 255u) ? 1u : 0u;
    uint e2 = (b2 == 255u) ? 1u : 0u;
    uint e3 = (b3 == 255u) ? 1u : 0u;
    uint mc = e0 + e1 + e2 + e3;
    uint idx = esc_cur + simd_prefix_exclusive_sum(mc);
    uint tot = simd_sum(mc);
    float w0 = e0 ? (float)as_type<bfloat>(esc_u16[idx++]) : int5_exact_one((uint)(lo & 0xFu) | ((h4 & 1u) << 4), b0, base);
    float w1 = e1 ? (float)as_type<bfloat>(esc_u16[idx++]) : int5_exact_one((uint)((lo >> 4) & 0xFu) | (((h4 >> 1) & 1u) << 4), b1, base);
    float w2 = e2 ? (float)as_type<bfloat>(esc_u16[idx++]) : int5_exact_one((uint)((lo >> 8) & 0xFu) | (((h4 >> 2) & 1u) << 4), b2, base);
    float w3 = e3 ? (float)as_type<bfloat>(esc_u16[idx++]) : int5_exact_one((uint)((lo >> 12) & 0xFu) | (((h4 >> 3) & 1u) << 4), b3, base);
    esc_cur += tot;
    return float4(w0, w1, w2, w3);
}}
"""


def _make_int5_draft(mv: int):
    accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    # Multiply group scale ONCE per 4 weights (31% fewer muls on draft fast path!).
    body = "\n".join(f"""{{
        float4 f0 = unpack_bf16x4_hw(xp[{m}u * k4 + xb]);
        float4 f1 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 32u]);
        float4 f2 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 64u]);
        float4 f3 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 96u]);
        float g0 = fma(SM5_F[(l0&0xFu)|((h0&1u)<<4)], f0.x, fma(SM5_F[((l0>>4)&0xFu)|(((h0>>1)&1u)<<4)], f0.y, fma(SM5_F[((l0>>8)&0xFu)|(((h0>>2)&1u)<<4)], f0.z, SM5_F[((l0>>12)&0xFu)|(((h0>>3)&1u)<<4)]*f0.w)));
        float g1 = fma(SM5_F[(l1&0xFu)|((h1&1u)<<4)], f1.x, fma(SM5_F[((l1>>4)&0xFu)|(((h1>>1)&1u)<<4)], f1.y, fma(SM5_F[((l1>>8)&0xFu)|(((h1>>2)&1u)<<4)], f1.z, SM5_F[((l1>>12)&0xFu)|(((h1>>3)&1u)<<4)]*f1.w)));
        float g2 = fma(SM5_F[(l2&0xFu)|((h2&1u)<<4)], f2.x, fma(SM5_F[((l2>>4)&0xFu)|(((h2>>1)&1u)<<4)], f2.y, fma(SM5_F[((l2>>8)&0xFu)|(((h2>>2)&1u)<<4)], f2.z, SM5_F[((l2>>12)&0xFu)|(((h2>>3)&1u)<<4)]*f2.w)));
        float g3 = fma(SM5_F[(l3&0xFu)|((h3&1u)<<4)], f3.x, fma(SM5_F[((l3>>4)&0xFu)|(((h3>>1)&1u)<<4)], f3.y, fma(SM5_F[((l3>>8)&0xFu)|(((h3>>2)&1u)<<4)], f3.z, SM5_F[((l3>>12)&0xFu)|(((h3>>3)&1u)<<4)]*f3.w)));
        acc{m} = fma(sc0, g0, fma(sc1, g1, fma(sc2, g2, fma(sc3, g3, acc{m}))));
    }}""" for m in range(mv))
    outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)sum_{m};" for m in range(mv))
    return mx.fast.metal_kernel(
        name=f"int5_512_draft_m{mv}",
        input_names=["lo4", "hi1", "e8", "x_u16", "N", "K"], output_names=["out"], header=_INT5_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0]; if (row >= n_val) return;
            uint chunks = k_val >> 9; uint k4 = k_val >> 2; uint ng = k_val >> 5;
            const device uint2* lp = (const device uint2*)lo4 + (size_t)row * chunks * 32u + lane;
            const device ushort* hp = hi1 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint2* xp = (const device uint2*)x_u16;
            uint e_lane = lane >> 3;
            {accs}
            for (uint ch = 0; ch < chunks; ch++) {{
                uint2 lv = lp[ch * 32u];
                uint hv = (uint)hp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                ushort l0 = (ushort)(lv.x & 0xFFFFu), l1 = (ushort)(lv.x >> 16);
                ushort l2 = (ushort)(lv.y & 0xFFFFu), l3 = (ushort)(lv.y >> 16);
                uint h0 = hv & 0xFu, h1 = (hv >> 4) & 0xFu, h2 = (hv >> 8) & 0xFu, h3 = (hv >> 12) & 0xFu;
                float sc0 = as_type<float>((uint)ep[ec] << 23);
                float sc1 = as_type<float>((uint)ep[ec + 4u] << 23);
                float sc2 = as_type<float>((uint)ep[ec + 8u] << 23);
                float sc3 = as_type<float>((uint)ep[ec + 12u] << 23);
                uint xb = (ch << 7) + lane;
                {body}
            }}
            {outs}
        """, ensure_row_contiguous=True,
    )


def _make_int5_verify(mv: int):
    accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    body = "\n".join(f"""{{
        float4 f0 = unpack_bf16x4_hw(xp[{m}u * k4 + xb]);
        float4 f1 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 32u]);
        float4 f2 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 64u]);
        float4 f3 = unpack_bf16x4_hw(xp[{m}u * k4 + xb + 96u]);
        acc{m} = fma(w0.x, f0.x, acc{m}); acc{m} = fma(w0.y, f0.y, acc{m}); acc{m} = fma(w0.z, f0.z, acc{m}); acc{m} = fma(w0.w, f0.w, acc{m});
        acc{m} = fma(w1.x, f1.x, acc{m}); acc{m} = fma(w1.y, f1.y, acc{m}); acc{m} = fma(w1.z, f1.z, acc{m}); acc{m} = fma(w1.w, f1.w, acc{m});
        acc{m} = fma(w2.x, f2.x, acc{m}); acc{m} = fma(w2.y, f2.y, acc{m}); acc{m} = fma(w2.z, f2.z, acc{m}); acc{m} = fma(w2.w, f2.w, acc{m});
        acc{m} = fma(w3.x, f3.x, acc{m}); acc{m} = fma(w3.y, f3.y, acc{m}); acc{m} = fma(w3.z, f3.z, acc{m}); acc{m} = fma(w3.w, f3.w, acc{m});
    }}""" for m in range(mv))
    outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)sum_{m};" for m in range(mv))
    return mx.fast.metal_kernel(
        name=f"int5_512_verify_m{mv}",
        input_names=["lo4", "hi1", "e8", "t8", "esc_off", "esc_u16", "x_u16", "N", "K"],
        output_names=["out"], header=_INT5_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0]; if (row >= n_val) return;
            uint chunks = k_val >> 9; uint k4 = k_val >> 2; uint ng = k_val >> 5;
            const device uint2* lp = (const device uint2*)lo4 + (size_t)row * chunks * 32u + lane;
            const device ushort* hp = hi1 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint4* tp = (const device uint4*)t8 + (size_t)row * chunks * 32u + lane;
            const device uint2* xp = (const device uint2*)x_u16;
            uint esc_cur = esc_off[row]; uint e_lane = lane >> 3;
            {accs}
            for (uint ch = 0; ch < chunks; ch++) {{
                uint2 lv = lp[ch * 32u]; uint hv = (uint)hp[ch * 32u]; uint4 tv = tp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                uint b0 = ((uint)ep[ec] - 1u) << 7; uint b1 = ((uint)ep[ec + 4u] - 1u) << 7;
                uint b2 = ((uint)ep[ec + 8u] - 1u) << 7; uint b3 = ((uint)ep[ec + 12u] - 1u) << 7;
                ushort l0 = (ushort)(lv.x & 0xFFFFu), l1 = (ushort)(lv.x >> 16);
                ushort l2 = (ushort)(lv.y & 0xFFFFu), l3 = (ushort)(lv.y >> 16);
                uint h0 = hv & 0xFu, h1 = (hv >> 4) & 0xFu, h2 = (hv >> 8) & 0xFu, h3 = (hv >> 12) & 0xFu;
                uint has_e = swar_has_ff(tv.x) | swar_has_ff(tv.y) | swar_has_ff(tv.z) | swar_has_ff(tv.w);
                float4 w0, w1, w2, w3;
                if (!simd_any(has_e != 0u)) {{
                    w0 = int5_exact4_fast(l0, h0, tv.x, b0); w1 = int5_exact4_fast(l1, h1, tv.y, b1);
                    w2 = int5_exact4_fast(l2, h2, tv.z, b2); w3 = int5_exact4_fast(l3, h3, tv.w, b3);
                }} else {{
                    w0 = int5_exact4_esc(l0, h0, tv.x, b0, esc_u16, esc_cur);
                    w1 = int5_exact4_esc(l1, h1, tv.y, b1, esc_u16, esc_cur);
                    w2 = int5_exact4_esc(l2, h2, tv.z, b2, esc_u16, esc_cur);
                    w3 = int5_exact4_esc(l3, h3, tv.w, b3, esc_u16, esc_cur);
                }}
                uint xb = (ch << 7) + lane;
                {body}
            }}
            {outs}
        """, ensure_row_contiguous=True,
    )


def _make_int5_embed():
    return mx.fast.metal_kernel(
        name="int5_512_embed",
        input_names=["lo4", "hi1", "e8", "t8", "esc_off", "esc_u16", "ids", "K"],
        output_names=["out"], header=_INT5_HDR,
        source="""
            uint tok = threadgroup_position_in_grid.x;
            uint lane = thread_index_in_simdgroup;
            uint row = ids[tok]; uint k_val = K[0];
            uint chunks = k_val >> 9; uint ng = k_val >> 5;
            const device uint2* lp = (const device uint2*)lo4 + (size_t)row * chunks * 32u + lane;
            const device ushort* hp = hi1 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint4* tp = (const device uint4*)t8 + (size_t)row * chunks * 32u + lane;
            uint esc_cur = esc_off[row]; uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {
                uint2 lv = lp[ch * 32u]; uint hv = (uint)hp[ch * 32u]; uint4 tv = tp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                uint b0 = ((uint)ep[ec] - 1u) << 7; uint b1 = ((uint)ep[ec + 4u] - 1u) << 7;
                uint b2 = ((uint)ep[ec + 8u] - 1u) << 7; uint b3 = ((uint)ep[ec + 12u] - 1u) << 7;
                ushort l0 = (ushort)(lv.x & 0xFFFFu), l1 = (ushort)(lv.x >> 16);
                ushort l2 = (ushort)(lv.y & 0xFFFFu), l3 = (ushort)(lv.y >> 16);
                uint h0 = hv & 0xFu, h1 = (hv >> 4) & 0xFu, h2 = (hv >> 8) & 0xFu, h3 = (hv >> 12) & 0xFu;
                float4 w[4];
                if (!simd_any((swar_has_ff(tv.x)|swar_has_ff(tv.y)|swar_has_ff(tv.z)|swar_has_ff(tv.w)) != 0u)) {
                    w[0] = int5_exact4_fast(l0, h0, tv.x, b0); w[1] = int5_exact4_fast(l1, h1, tv.y, b1);
                    w[2] = int5_exact4_fast(l2, h2, tv.z, b2); w[3] = int5_exact4_fast(l3, h3, tv.w, b3);
                } else {
                    w[0] = int5_exact4_esc(l0, h0, tv.x, b0, esc_u16, esc_cur);
                    w[1] = int5_exact4_esc(l1, h1, tv.y, b1, esc_u16, esc_cur);
                    w[2] = int5_exact4_esc(l2, h2, tv.z, b2, esc_u16, esc_cur);
                    w[3] = int5_exact4_esc(l3, h3, tv.w, b3, esc_u16, esc_cur);
                }
                uint ob = (size_t)tok * k_val + (ch << 9) + (lane << 2);
                for (uint sub = 0; sub < 4u; sub++) {
                    uint o = ob + sub * 128u;
                    out[o] = as_type<ushort>((bfloat)w[sub].x); out[o+1] = as_type<ushort>((bfloat)w[sub].y);
                    out[o+2] = as_type<ushort>((bfloat)w[sub].z); out[o+3] = as_type<ushort>((bfloat)w[sub].w);
                }
            }
        """, ensure_row_contiguous=True,
    )


def _make_int5_slab():
    return mx.fast.metal_kernel(
        name="int5_512_dec_slab",
        input_names=["lo4", "hi1", "e8", "t8", "esc_off", "esc_u16", "row_start", "n_sub", "K"],
        output_names=["out"], header=_INT5_HDR,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * SGS + sg_id;
            uint ns = n_sub[0]; if (lr >= ns) return;
            uint row = row_start[0] + lr; uint k_val = K[0];
            uint chunks = k_val >> 9; uint ng = k_val >> 5;
            const device uint2* lp = (const device uint2*)lo4 + (size_t)row * chunks * 32u + lane;
            const device ushort* hp = hi1 + (size_t)row * chunks * 32u + lane;
            const device uchar* ep = e8 + (size_t)row * ng;
            const device uint4* tp = (const device uint4*)t8 + (size_t)row * chunks * 32u + lane;
            uint esc_cur = esc_off[row]; uint e_lane = lane >> 3;
            for (uint ch = 0; ch < chunks; ch++) {
                uint2 lv = lp[ch * 32u]; uint hv = (uint)hp[ch * 32u]; uint4 tv = tp[ch * 32u];
                uint ec = ch * 16u + e_lane;
                uint b0 = ((uint)ep[ec] - 1u) << 7; uint b1 = ((uint)ep[ec + 4u] - 1u) << 7;
                uint b2 = ((uint)ep[ec + 8u] - 1u) << 7; uint b3 = ((uint)ep[ec + 12u] - 1u) << 7;
                ushort l0 = (ushort)(lv.x & 0xFFFFu), l1 = (ushort)(lv.x >> 16);
                ushort l2 = (ushort)(lv.y & 0xFFFFu), l3 = (ushort)(lv.y >> 16);
                uint h0 = hv & 0xFu, h1 = (hv >> 4) & 0xFu, h2 = (hv >> 8) & 0xFu, h3 = (hv >> 12) & 0xFu;
                float4 w[4];
                if (!simd_any((swar_has_ff(tv.x)|swar_has_ff(tv.y)|swar_has_ff(tv.z)|swar_has_ff(tv.w)) != 0u)) {
                    w[0] = int5_exact4_fast(l0, h0, tv.x, b0); w[1] = int5_exact4_fast(l1, h1, tv.y, b1);
                    w[2] = int5_exact4_fast(l2, h2, tv.z, b2); w[3] = int5_exact4_fast(l3, h3, tv.w, b3);
                } else {
                    w[0] = int5_exact4_esc(l0, h0, tv.x, b0, esc_u16, esc_cur);
                    w[1] = int5_exact4_esc(l1, h1, tv.y, b1, esc_u16, esc_cur);
                    w[2] = int5_exact4_esc(l2, h2, tv.z, b2, esc_u16, esc_cur);
                    w[3] = int5_exact4_esc(l3, h3, tv.w, b3, esc_u16, esc_cur);
                }
                uint ob = (size_t)lr * k_val + (ch << 9) + (lane << 2);
                for (uint sub = 0; sub < 4u; sub++) {
                    uint o = ob + sub * 128u;
                    out[o] = as_type<ushort>((bfloat)w[sub].x); out[o+1] = as_type<ushort>((bfloat)w[sub].y);
                    out[o+2] = as_type<ushort>((bfloat)w[sub].z); out[o+3] = as_type<ushort>((bfloat)w[sub].w);
                }
            }
        """, ensure_row_contiguous=True,
    )


def _make_int6_stage1_batched(mv: int):
    """Read INT6_g32_e8m0 Stream 1 (`6.27 b/w`) ONCE across ALL `mv` verify tokens!"""
    accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    loads = "\n".join(f"""{{
        float4 fx = unpack_bf16x4_hw(xp[{m}u * k4 + (ch << 5) + lane]);
        acc{m} = fma(w0, fx.x, acc{m}); acc{m} = fma(w1, fx.y, acc{m});
        acc{m} = fma(w2, fx.z, acc{m}); acc{m} = fma(w3, fx.w, acc{m});
    }}""" for m in range(mv))
    lb_decls = "\n".join(f"float lb{m} = -INFINITY;" for m in range(mv))
    emit_bounds = "\n".join(f"""{{
        float yhat = simd_sum_ordered(acc{m});
        if (lane == 0u) {{
            float rad = (rn2 + 2.0f * gamma_d * wn2) * x_meta[{m}u] * (1.0f + 1e-5f);
            if (!isfinite(yhat) || !isfinite(rad)) {{
                bad_row = 1u;
                atomic_store_explicit(&bounds_u32[{m}u * v_val + row], (0x7F80u << 16) | 0xFF80u, memory_order_relaxed);
            }} else {{
                float lo_r = yhat - rad; float hi_r = yhat + rad;
                lo_r -= max(fabs(lo_r) * (1.0f / 128.0f), exp2(-126.0f));
                hi_r += max(fabs(hi_r) * (1.0f / 128.0f), exp2(-126.0f));
                float lc = (float)(bfloat)lo_r; float uc = (float)(bfloat)hi_r;
                if (lc > yhat - rad) lc = nextafter(lc, -INFINITY);
                if (uc < yhat + rad) uc = nextafter(uc, INFINITY);
                ushort lu = as_type<ushort>((bfloat)lc); ushort uu = as_type<ushort>((bfloat)uc);
                atomic_store_explicit(&bounds_u32[{m}u * v_val + row], ((uint)uu << 16) | (uint)lu, memory_order_relaxed);
                lb{m} = (float)as_type<bfloat>(lu);
            }}
        }}
    }}""" for m in range(mv))
    tg_reduce = "\n".join(f"""{{
        if (lane == 0u) {{ sm_v[sg_id] = lb{m}; sm_i[sg_id] = row; sm_b[sg_id] = bad_row; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u && lane == 0u) {{
            float bv = -INFINITY; uint bi = 0xFFFFFFFFu; uint bb = 0u;
            for (uint i = 0; i < SGS; i++) {{
                bb |= sm_b[i];
                if (sm_v[i] > bv || (sm_v[i] == bv && sm_i[i] < bi)) {{ bv = sm_v[i]; bi = sm_i[i]; }}
            }}
            atomic_store_explicit(&tg_max_val[{m}u * n_tg + tg_id], as_type<uint>(bv), memory_order_relaxed);
            atomic_store_explicit(&tg_max_idx[{m}u * n_tg + tg_id], bi, memory_order_relaxed);
            if (bb != 0u) atomic_store_explicit(&s1_bad[0], 1u, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}""" for m in range(mv))
    return mx.fast.metal_kernel(
        name=f"int6t_stage1_batched_m{mv}",
        input_names=["s1", "row_meta", "x_u16", "x_meta", "V", "K", "gamma_a"],
        output_names=["bounds_u32", "tg_max_val", "tg_max_idx", "s1_bad"],
        header=_DYAD_HDR,
        source=f"""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint tg_id = threadgroup_position_in_grid.x; uint n_tg = threadgroups_per_grid.x;
            uint row = tg_id * SGS + sg_id;
            uint v_val = V[0]; uint k_val = K[0]; uint k4 = k_val >> 2;
            float gamma_d = gamma_a[0];
            uint bad_row = 0u;
            {lb_decls}
            if (row < v_val) {{
                uint chunks = k_val >> 7;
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
                float rn2 = row_meta[row * 2u];
                float wn2 = row_meta[row * 2u + 1u];
                {emit_bounds}
            }}
            threadgroup float sm_v[SGS]; threadgroup uint sm_i[SGS]; threadgroup uint sm_b[SGS];
            {tg_reduce}
        """,
        atomic_outputs=True,
        ensure_row_contiguous=True,
    )


def _make_prep_x_batched(mv: int):
    return mx.fast.metal_kernel(
        name=f"int6t_prep_x_m{mv}",
        input_names=["x_u16", "K"], output_names=["x_meta", "fb0"],
        source=f"""
            uint tid = thread_index_in_threadgroup; uint k_val = K[0];
            uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
            threadgroup float s_sum[8]; threadgroup float s_max[8]; threadgroup uint s_bad[8];
            uint all_bad = 0u;
            for (uint m = 0; m < {mv}u; m++) {{
                const device ushort* rowp = x_u16 + (size_t)m * k_val;
                float sum2 = 0.0f; float mxabs = 0.0f; uint bad = 0u;
                for (uint c = tid; c < k_val; c += 256u) {{
                    float v = (float)as_type<bfloat>(rowp[c]);
                    if (!isfinite(v)) bad = 1u;
                    mxabs = max(mxabs, fabs(v)); sum2 = fma(v, v, sum2);
                }}
                sum2 = simd_sum(sum2); mxabs = simd_max(mxabs); bad = simd_max(bad);
                if (lane == 0u) {{ s_sum[sg] = sum2; s_max[sg] = mxabs; s_bad[sg] = bad; }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {{
                    float ts = 0.0f; float tm = 0.0f; uint tb = 0u;
                    for (uint i = 0; i < 8u; i++) {{ ts += s_sum[i]; tm = max(tm, s_max[i]); tb |= s_bad[i]; }}
                    if (tm >= exp2(60.0f) || !isfinite(ts)) tb = 1u;
                    x_meta[m] = sqrt(ts) * (1.0f + 1e-4f);
                    all_bad |= tb;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            if (tid == 0u) fb0[0] = all_bad;
        """,
        ensure_row_contiguous=True,
    )


def _make_int6_embed():
    return mx.fast.metal_kernel(
        name="int6t_embed",
        input_names=["s1", "tail", "row_rel", "row_tail_off", "esc_off", "esc_u16", "ids", "K"],
        output_names=["out"], header=_INT5_HDR,
        source="""
            uint tok = threadgroup_position_in_grid.x;
            uint lane = thread_index_in_simdgroup;
            uint row = ids[tok]; uint k_val = K[0];
            uint chunks = k_val >> 7; uint e_lane = lane >> 3;
            const device uint* base_s1 = s1 + (size_t)row * chunks * 25u;
            const device uchar* rt = tail + row_tail_off[row];
            const device ushort* rr = row_rel + (size_t)row * chunks;
            uint esc_cur = esc_off[row];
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
                uint o = (size_t)tok * k_val + (ch << 7) + (lane << 2);
                out[o] = as_type<ushort>((bfloat)w0); out[o+1] = as_type<ushort>((bfloat)w1);
                out[o+2] = as_type<ushort>((bfloat)w2); out[o+3] = as_type<ushort>((bfloat)w3);
            }
        """, ensure_row_contiguous=True,
    )


class Int5Runner:
    """Runs INT5_rnd_e3 body + zero-duplicate batched INT6_g32_e8m0 lm_head."""

    def __init__(self, track_bytes: bool = False) -> None:
        self.d_draft = {m: _make_int5_draft(m) for m in (1, 2)}
        self.d_verify = {m: _make_int5_verify(m) for m in range(1, 9)}
        self.d_embed = _make_int5_embed()
        self.d_embed_int6 = _make_int6_embed()
        self.d_slab = _make_int5_slab()
        self.lmh = build_int6_tail_lm_head_kernels()
        self.prep_m = {m: _make_prep_x_batched(m) for m in range(1, 9)}
        self.stage1_m = {m: _make_int6_stage1_batched(m) for m in range(1, 9)}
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

    def draft_linear(self, x_bf16: mx.array, mat: Int5Matrix | DyadMatrix) -> mx.array:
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
        gx = ((mat.n + 7) // 8) * 256
        a = mat.arrays
        if mat.mode == MODE_INT6_TAIL:
            kern = self.lmh["draft_m1"] if m == 1 else self.lmh["draft_m2"]
            return kern(
                inputs=[a["s1"], x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
                grid=(gx, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)
        return self.d_draft[m](
            inputs=[a["lo4"], a["hi1"], a["e8"], x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
        )[0].reshape(*orig[:-1], mat.n)

    def verify_linear(self, x_bf16: mx.array, mat: Int5Matrix | DyadMatrix) -> mx.array:
        orig = x_bf16.shape
        m = 1
        for d in orig[:-1]:
            m *= d
        x2 = x_bf16.reshape(m, mat.k)
        if self.track_bytes:
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_verify_read += mat.resident_bytes
        if mat.mode == MODE_RAW:
            return mx.matmul(x2, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig[:-1], mat.n)
        a = mat.arrays
        if m <= 8:
            gx = ((mat.n + 7) // 8) * 256
            if mat.mode == MODE_INT6_TAIL:
                return self.lmh["exact_m"][m](
                    inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"],
                            x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
                    grid=(gx, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
                )[0].reshape(*orig[:-1], mat.n)
            return self.d_verify[m](
                inputs=[a["lo4"], a["hi1"], a["e8"], a["t8"], a["esc_off"], a["esc_u16"], x2.view(mx.uint16),
                        self._u32a(mat.n), self._u32a(mat.k)],
                grid=(gx, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)
        if mat.mode == MODE_INT6_TAIL:
            parts = [self.verify_linear(x2[i : min(m, i + 8)], mat) for i in range(0, m, 8)]
            return mx.concatenate(parts, axis=0).reshape(*orig[:-1], mat.n)
        ns_max = mat.n if (m <= 128 and mat.n * mat.k * 2 <= 192 * 1024 * 1024) else max(128, ((128 * 1024 * 1024) // (mat.k * 2)) & ~127)
        parts = []
        for rs in range(0, mat.n, ns_max):
            ns = min(ns_max, mat.n - rs)
            ws = self.d_slab(
                inputs=[a["lo4"], a["hi1"], a["e8"], a["t8"], a["esc_off"], a["esc_u16"],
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

    def embed(self, ids: mx.array, mat: Int5Matrix | DyadMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mat.arrays["raw_u16"].view(mx.bfloat16)[ids]
        orig = ids.shape
        flat = ids.reshape(-1).astype(mx.uint32)
        t_cnt = int(flat.size)
        a = mat.arrays
        if mat.mode == MODE_INT6_TAIL:
            y = self.d_embed_int6(
                inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"], flat, self._u32a(mat.k)],
                grid=(t_cnt * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
            return y.reshape(*orig, mat.k)
        y = self.d_embed(
            inputs=[a["lo4"], a["hi1"], a["e8"], a["t8"], a["esc_off"], a["esc_u16"], flat, self._u32a(mat.k)],
            grid=(t_cnt * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16],
        )[0].view(mx.bfloat16)
        return y.reshape(*orig, mat.k)

    def adaptive_lm_head_argmax_batch(self, x_bf16: mx.array, mat: DyadMatrix) -> tuple[list[int], int, int]:
        """Batched zero-duplicate Contract-A adaptive exact argmax for x_bf16 [M, K] (M in 1..8).

        Reads `INT6_g32_e8m0` Stream 1 (`6.27 b/w`) ONCE across ALL `M` verify positions,
        then runs zero-CPU-round-trip `stage2a -> stage2b -> stage3_tail -> stage4` per position
        (with exact dense fallback over the SAME Stream 1+2 if any position trips `fb != 0`!).
        """
        m = int(x_bf16.reshape(-1, mat.k).shape[0])
        v, k = mat.n, mat.k
        a = mat.arrays
        if mat.mode == MODE_RAW:
            # CSPRNG / non-finite / awkward-K raw fallback (16.00 b/w, exact match to stock MLX BF16).
            lg = mx.matmul(x_bf16.reshape(m, k), a["raw_u16"].view(mx.bfloat16).T)
            out_toks = [int(t) for t in np.array(mx.argmax(lg, axis=-1)).tolist()]
            if self.track_bytes:
                self.lmh_calls += m
                self.lmh_fallbacks += m
                self.bytes_orig_bf16 += mat.orig_bytes
                self.bytes_lmh_fallback += mat.orig_bytes
            return out_toks, 0, m
        x_u16 = x_bf16.reshape(m, k).view(mx.uint16)
        n_tg_s1 = (v + 7) // 8
        n_tg_s2b = (v + 255) // 256
        xm, fb0 = self.prep_m[m](
            inputs=[x_u16, self._u32a(k)],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m,), (1,)], output_dtypes=[mx.float32, mx.uint32],
        )
        b_all, tgv_all, tgi_all, s1b = self.stage1_m[m](
            inputs=[a["s1"], a["row_meta"], x_u16, xm, self._u32a(v), self._u32a(k), self._gamma(k)],
            grid=(n_tg_s1 * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m * v,), (m * n_tg_s1,), (m * n_tg_s1,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
            init_value=0,
        )
        toks_mx, metas_mx = [], []
        for j in range(m):
            gbv, gbi, fb1 = self.lmh["stage2a"](
                inputs=[tgv_all[j * n_tg_s1 : (j + 1) * n_tg_s1], tgi_all[j * n_tg_s1 : (j + 1) * n_tg_s1],
                        self._u32a(n_tg_s1), s1b, fb0],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1,), (1,), (1,)], output_dtypes=[mx.float32, mx.uint32, mx.uint32],
            )
            s_idx, s_cnt, fb2 = self.lmh["stage2b"](
                inputs=[b_all[j * v : (j + 1) * v], gbv, gbi, self._u32a(v), fb1, self.max_surv_a],
                grid=(n_tg_s2b * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(MAX_SURV,), (1,), (1,)], output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
                init_value=0,
            )
            s_log = self.lmh["stage3_tail"](
                inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"],
                        x_u16[j : j + 1], s_idx, s_cnt, fb2, self.max_surv_a, self._u32a(k)],
                grid=(64 * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(MAX_SURV,)], output_dtypes=[mx.float32],
            )[0]
            tok, meta = self.lmh["stage4"](
                inputs=[s_log, s_idx, s_cnt, gbi, fb2, self.max_surv_a],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1,), (3,)], output_dtypes=[mx.uint32, mx.uint32],
            )
            toks_mx.append(tok); metas_mx.append(meta)
        mx.eval(*toks_mx, *metas_mx)
        out_toks: list[int] = []
        tot_surv = 0
        tot_fb = 0
        fb_rows = []
        for j in range(m):
            sc = int(metas_mx[j][0].item())
            fb = int(metas_mx[j][1].item())
            tot_surv += sc
            if fb != 0:
                tot_fb += 1
                fb_rows.append(j)
                out_toks.append(-1)
            else:
                out_toks.append(int(toks_mx[j].item()))
        if fb_rows:
            # Exact dense fallback using the SAME Stream 1 + Stream 2!
            prev_tb = self.track_bytes
            self.track_bytes = False
            try:
                lg_fb = self.verify_linear(x_bf16.reshape(m, k)[mx.array(fb_rows, dtype=mx.uint32)], mat)
            finally:
                self.track_bytes = prev_tb
            fb_toks = [int(t) for t in np.array(mx.argmax(lg_fb, axis=-1)).tolist()]
            for pos, ft in zip(fb_rows, fb_toks):
                out_toks[pos] = ft
        if self.track_bytes:
            avg_tail_row = mat.s2_bytes / v
            ref_cl_per_row = int(((avg_tail_row + 127) // 128) * 128) + int((((k // 128) * 100 + 127) // 128) * 128)
            self.lmh_calls += m
            self.lmh_survivors_sum += tot_surv
            self.lmh_fallbacks += tot_fb
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_lmh_s1 += mat.s1_bytes + mat.meta_bytes  # Read ONCE across all M positions!
            self.bytes_lmh_inter += m * (v * 8 + n_tg_s1 * 16) + tot_surv * 16
            self.bytes_lmh_s2_cl += tot_surv * ref_cl_per_row
            if tot_fb:
                self.bytes_lmh_fallback += mat.resident_bytes
        return out_toks, tot_surv, tot_fb
