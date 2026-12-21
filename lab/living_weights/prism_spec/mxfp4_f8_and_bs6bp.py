"""PRISM-SPEC Zero-Branch Coalesced Champions:
  1. BS6e4-BP (12.05 b/w, -24.7%):
       - s1_c4 (4b/w, ushort/4w): code4 (exact REX-4 window, 0.12% escapes)
       - s1_sm2 (2b/w, uchar/4w): (sign << 1) | mant_hi1
       - s2_lo6 (6b/w): s2_m4 (4b/w, ushort/4w) + s2_m2 (2b/w, uchar/4w)
       -> ZERO unpack_6b_at branches, 100% power-of-two coalesced loads, 0 DRAM scratch, 0 bit diffs!
  2. MXFP4-F8 (~12.6 b/w, -21.2%):
       - Stream 1 (4.25 b/w, 100% unmodified native MLX MXFP4 `s1_q`, `s1_s`!)
       - Stream 2 (8.00 b/w fixed `uchar`/weight + ~0.3 b/w tiny CSR `u16` escape for q==0 & exp<=S-5):
           * q in 1..7: byte = rem = mag15 - lo_mag(S, q) (0..190, ZERO escapes!)
           * q == 0:    0..127 -> (exp=S-3, mant=byte); 128..254 -> (exp=S-4, mant=byte-128);
                        255 -> CSR escape (u16 mag15 in esc_items!).
       -> ZERO HiReader, ZERO W_tg, ZERO variable-bit loops, 100% coalesced, 0 bit diffs!
       -> Native MLX MXFP4 draft (4.25 b/w) + coalesced fixed-byte exact verify!
  3. Also note BS4_E3M0 vs MXFP4-F8: MXFP4-F8 keeps native MLX MXFP4 (0 custom draft kernel!).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

MODE_RAW = 0
MODE_BS6E4_BP = 1
MODE_MXFP4_F8 = 2

_LO_OFF = np.array([0, -255, -64, 33, 96, 161, 224, 289], dtype=np.int32)


def _best_contig_base(exp: np.ndarray, width: int = 15) -> int:
    cnts = np.bincount(exp.reshape(-1), minlength=256)
    cs = np.concatenate([[0], np.cumsum(cnts)])
    return int(np.argmax(cs[width:] - cs[:-width]))


@dataclass
class FastSpecMatrix:
    mode: int
    n: int
    k: int
    base_exp: int
    orig_bytes: int
    resident_bytes: int
    arrays: dict[str, mx.array]

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_bs6e4_bp(w_bf16: mx.array) -> FastSpecMatrix:
    n, k = w_bf16.shape
    orig_bytes = n * k * 2
    if k % 128 != 0:
        mx.eval(w_bf16)
        return FastSpecMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, {"raw": w_bf16})
    mx.eval(w_bf16)
    raw = np.array(w_bf16.view(mx.uint16))
    sign = ((raw >> 15) & 1).astype(np.uint8)
    exp = ((raw >> 7) & 0xFF).astype(np.uint8)
    mant = (raw & 0x7F).astype(np.uint8)
    base = _best_contig_base(exp, 15)
    diff = exp.astype(np.int16) - base
    in_rng = (diff >= 0) & (diff < 15)
    code = np.where(in_rng, diff, 15).astype(np.uint8)

    # 4 weights per element slot (coalesced across 32 lanes = 128 weights = 1 cache line!)
    c4 = code.reshape(n, k // 4, 4).astype(np.uint16)
    s1_c4 = (c4[:, :, 0] | (c4[:, :, 1] << 4) | (c4[:, :, 2] << 8) | (c4[:, :, 3] << 12)).astype(np.uint16)
    sm2 = ((sign << 1) | (mant >> 6)).reshape(n, k // 4, 4).astype(np.uint8)
    s1_sm2 = (sm2[:, :, 0] | (sm2[:, :, 1] << 2) | (sm2[:, :, 2] << 4) | (sm2[:, :, 3] << 6)).astype(np.uint8)

    # Mantissa low 6 bits split into 4b (bits 3..0) + 2b (bits 5..4) for branch-free power-of-two loads!
    ml4 = (mant & 0x0F).reshape(n, k // 4, 4).astype(np.uint16)
    s2_m4 = (ml4[:, :, 0] | (ml4[:, :, 1] << 4) | (ml4[:, :, 2] << 8) | (ml4[:, :, 3] << 12)).astype(np.uint16)
    ml2 = ((mant >> 4) & 0x03).reshape(n, k // 4, 4).astype(np.uint8)
    s2_m2 = (ml2[:, :, 0] | (ml2[:, :, 1] << 2) | (ml2[:, :, 2] << 4) | (ml2[:, :, 3] << 6)).astype(np.uint8)

    esc_mask = ~in_rng
    esc_off = np.concatenate([[np.uint32(0)], np.cumsum(esc_mask.sum(axis=1), dtype=np.uint32)])
    er, ec = np.nonzero(esc_mask)
    esc_items = ((ec.astype(np.uint32) << 8) | exp[er, ec].astype(np.uint32))
    if esc_items.size == 0:
        esc_items = np.zeros(1, dtype=np.uint32)

    res = s1_c4.nbytes + s1_sm2.nbytes + s2_m4.nbytes + s2_m2.nbytes + esc_off.nbytes + esc_items.nbytes + 16
    if res >= orig_bytes:
        return FastSpecMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, {"raw": w_bf16})
    arrs = {
        "s1_c4": mx.array(s1_c4),
        "s1_sm2": mx.array(s1_sm2),
        "s2_m4": mx.array(s2_m4),
        "s2_m2": mx.array(s2_m2),
        "esc_off": mx.array(esc_off),
        "esc_items": mx.array(esc_items),
    }
    mx.eval(*arrs.values())
    return FastSpecMatrix(MODE_BS6E4_BP, n, k, base, orig_bytes, res, arrs)


def encode_mxfp4_f8(w_bf16: mx.array) -> FastSpecMatrix:
    """Native MLX MXFP4 (4.25 b/w) + fixed 1-byte/weight conditional residual + tiny CSR u16 esc."""
    n, k = w_bf16.shape
    orig_bytes = n * k * 2
    if k % 128 != 0:
        mx.eval(w_bf16)
        return FastSpecMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, {"raw": w_bf16})
    wq, sc = mx.quantize(w_bf16, group_size=32, bits=4, mode="mxfp4")
    mx.eval(w_bf16, wq, sc)

    raw = np.array(w_bf16.view(mx.uint16))
    q_u32 = np.array(wq)
    s_u8 = np.array(sc.view(mx.uint8))

    # Extract 4-bit nibbles -> (N, K)
    nib = np.stack([(q_u32 >> (j * 4)) & 0xF for j in range(8)], axis=-1).reshape(n, k)
    q = (nib & 7).astype(np.int32)
    S = np.broadcast_to(s_u8.astype(np.int32)[:, :, None], (n, k // 32, 32)).reshape(n, k)
    mag15 = (raw & 0x7FFF).astype(np.int32)
    exp = ((raw >> 7) & 0xFF).astype(np.int32)
    mant = (raw & 0x7F).astype(np.int32)

    # Check S bounds (rare edge matrices fall back cleanly to RAW)
    if np.any((S < 4) | (S > 250)):
        return FastSpecMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, {"raw": w_bf16})

    # q in 1..7: exact rem = mag15 - lo_mag(S, q) in 0..190 (zero escapes!)
    lo_mag = (S << 7) + _LO_OFF[q]
    rem = mag15 - lo_mag
    # q == 0: 0..127 -> (exp==S-3, mant); 128..254 -> (exp==S-4, mant<=126); else 255 -> CSR u16 mag15!
    m0 = q == 0
    m0_d0 = m0 & (exp == (S - 3))
    m0_d1 = m0 & (exp == (S - 4)) & (mant <= 126)
    bad_nz = (~m0) & ((rem < 0) | (rem > 190))
    if np.any(bad_nz):
        return FastSpecMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, {"raw": w_bf16})

    s2_u8 = np.full((n, k), 255, dtype=np.uint8)
    s2_u8 = np.where(~m0, rem.astype(np.uint8), s2_u8)
    s2_u8 = np.where(m0_d0, mant.astype(np.uint8), s2_u8)
    s2_u8 = np.where(m0_d1, (128 + mant).astype(np.uint8), s2_u8)

    esc_mask = m0 & (~m0_d0) & (~m0_d1)
    esc_off = np.concatenate([[np.uint32(0)], np.cumsum(esc_mask.sum(axis=1), dtype=np.uint32)])
    esc_mag = mag15[esc_mask].astype(np.uint16)
    if esc_mag.size == 0:
        esc_mag = np.zeros(1, dtype=np.uint16)

    # Pack s2_u8 as uint32[N, K/4] for coalesced 4-weight/lane loads!
    s2_u32 = np.frombuffer(s2_u8.tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()
    # Repack s1_q? NO — keep exact unmodified MLX wq [N, K/8] uint32 so linear_draft is 100% native!
    res = q_u32.nbytes + s_u8.nbytes + s2_u32.nbytes + esc_off.nbytes + esc_mag.nbytes + 16
    if res >= orig_bytes:
        return FastSpecMatrix(MODE_RAW, n, k, 0, orig_bytes, orig_bytes, {"raw": w_bf16})
    arrs = {
        "s1_q": wq,
        "s1_s": sc,
        "s2_u32": mx.array(s2_u32),
        "esc_off": mx.array(esc_off),
        "esc_mag": mx.array(esc_mag),
    }
    mx.eval(*arrs.values())
    return FastSpecMatrix(MODE_MXFP4_F8, n, k, 0, orig_bytes, res, arrs)


_HEADER = """
#include <metal_simdgroup>
using namespace metal;

constant int LO_OFF[8] = {0, -255, -64, 33, 96, 161, 224, 289};

inline float4 unpack_bf16x4(uint2 v) {
    return float4(
        as_type<float>((v.x & 0xFFFFu) << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>((v.y & 0xFFFFu) << 16),
        as_type<float>(v.y & 0xFFFF0000u)
    );
}
"""


def make_bs6e4_bp_draft_kernel():
    """Zero-branch coalesced 6.00 b/w draft GEMV (`s1_c4` + `s1_sm2`, midpoint fill 0x20)."""
    return mx.fast.metal_kernel(
        name="bs6e4_bp_draft_m1",
        input_names=["s1_c4", "s1_sm2", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_HEADER,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint k4 = k_val >> 2;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device ushort* c4_row = s1_c4 + (size_t)row * k4;
            const device uchar* sm_row = s1_sm2 + (size_t)row * k4;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            bool has_esc = (eb < ee);
            uint e_cur = eb;
            for (uint ch = 0; ch < chunks; ch++) {
                uint idx = ch * 32u + lane;
                uint c = (uint)c4_row[idx];
                uint sm = (uint)sm_row[idx];
                uint c0 = c & 0xFu; uint c1 = (c >> 4) & 0xFu;
                uint c2 = (c >> 8) & 0xFu; uint c3 = (c >> 12) & 0xFu;
                uint e0 = base_sh + (c0 << 23); uint e1 = base_sh + (c1 << 23);
                uint e2 = base_sh + (c2 << 23); uint e3 = base_sh + (c3 << 23);
                if (has_esc) {
                    uint em = (c & (c >> 1) & (c >> 2) & (c >> 3)) & 0x1111u;
                    if (simd_any(em != 0u)) {
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if (c0 == 15u) e0 = (esc_items[me++] & 0xFFu) << 23;
                        if (c1 == 15u) e1 = (esc_items[me++] & 0xFFu) << 23;
                        if (c2 == 15u) e2 = (esc_items[me++] & 0xFFu) << 23;
                        if (c3 == 15u) e3 = (esc_items[me++] & 0xFFu) << 23;
                    }
                }
                float w0 = as_type<float>(((sm & 0x02u) << 30) | e0 | ((sm & 0x01u) << 22) | 0x00200000u);
                float w1 = as_type<float>(((sm & 0x08u) << 28) | e1 | ((sm & 0x04u) << 20) | 0x00200000u);
                float w2 = as_type<float>(((sm & 0x20u) << 26) | e2 | ((sm & 0x10u) << 18) | 0x00200000u);
                float w3 = as_type<float>(((sm & 0x80u) << 24) | e3 | ((sm & 0x40u) << 16) | 0x00200000u);
                float4 fx = unpack_bf16x4(x_u2[idx]);
                acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc);
                acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
            }
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )


def make_bs6e4_bp_verify_kernel(m_val: int):
    """Exact MLX L32_e4_fma BS6e4-BP verify (M=1..8, 0 bit diffs, 0 DRAM scratch, 100% coalesced)."""
    return mx.fast.metal_kernel(
        name=f"bs6e4_bp_verify_m{m_val}",
        input_names=["s1_c4", "s1_sm2", "s2_m4", "s2_m2", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_HEADER,
        source=f"""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint M_VAL = {m_val};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint k4 = k_val >> 2;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device ushort* c4_row = s1_c4 + (size_t)row * k4;
            const device uchar* sm_row = s1_sm2 + (size_t)row * k4;
            const device ushort* m4_row = s2_m4 + (size_t)row * k4;
            const device uchar* m2_row = s2_m2 + (size_t)row * k4;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc[M_VAL];
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) acc[m] = 0.0f;
            bool has_esc = (eb < ee);
            uint e_cur = eb;
            for (uint ch = 0; ch < chunks; ch++) {{
                uint idx = ch * 32u + lane;
                uint c = (uint)c4_row[idx];
                uint sm = (uint)sm_row[idx];
                uint m4 = (uint)m4_row[idx];
                uint m2 = (uint)m2_row[idx];
                uint c0 = c & 0xFu; uint c1 = (c >> 4) & 0xFu;
                uint c2 = (c >> 8) & 0xFu; uint c3 = (c >> 12) & 0xFu;
                uint e0 = base_sh + (c0 << 23); uint e1 = base_sh + (c1 << 23);
                uint e2 = base_sh + (c2 << 23); uint e3 = base_sh + (c3 << 23);
                if (has_esc) {{
                    uint em = (c & (c >> 1) & (c >> 2) & (c >> 3)) & 0x1111u;
                    if (simd_any(em != 0u)) {{
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if (c0 == 15u) e0 = (esc_items[me++] & 0xFFu) << 23;
                        if (c1 == 15u) e1 = (esc_items[me++] & 0xFFu) << 23;
                        if (c2 == 15u) e2 = (esc_items[me++] & 0xFFu) << 23;
                        if (c3 == 15u) e3 = (esc_items[me++] & 0xFFu) << 23;
                    }}
                }}
                float w0 = as_type<float>(((sm & 0x02u) << 30) | e0 | ((sm & 0x01u) << 22) | ((m2 & 0x03u) << 20) | ((m4 & 0x000Fu) << 16));
                float w1 = as_type<float>(((sm & 0x08u) << 28) | e1 | ((sm & 0x04u) << 20) | ((m2 & 0x0Cu) << 18) | ((m4 & 0x00F0u) << 12));
                float w2 = as_type<float>(((sm & 0x20u) << 26) | e2 | ((sm & 0x10u) << 18) | ((m2 & 0x30u) << 16) | ((m4 & 0x0F00u) <<  8));
                float w3 = as_type<float>(((sm & 0x80u) << 24) | e3 | ((sm & 0x40u) << 16) | ((m2 & 0xC0u) << 14) | ((m4 & 0xF000u) <<  4));
                #pragma unroll
                for (uint m = 0; m < M_VAL; m++) {{
                    float4 fx = unpack_bf16x4(x_u2[(size_t)m * k4 + idx]);
                    acc[m] = fma(w0, fx.x, acc[m]);
                    acc[m] = fma(w1, fx.y, acc[m]);
                    acc[m] = fma(w2, fx.z, acc[m]);
                    acc[m] = fma(w3, fx.w, acc[m]);
                }}
            }}
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) {{
                float s = acc[m];
                s += simd_shuffle_down(s, 16);
                s += simd_shuffle_down(s, 8);
                s += simd_shuffle_down(s, 4);
                s += simd_shuffle_down(s, 2);
                s += simd_shuffle_down(s, 1);
                if (lane == 0u) out[(size_t)m * n_val + row] = (bfloat)s;
            }}
        """,
        ensure_row_contiguous=True,
    )


def make_mxfp4_f8_verify_kernel(m_val: int):
    """Zero-branch coalesced MXFP4-F8 verify (M=1..8, 0 bit diffs, 0 W_tg, 0 DRAM scratch!)."""
    return mx.fast.metal_kernel(
        name=f"mxfp4_f8_verify_m{m_val}",
        input_names=["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "x_u16", "N", "K"],
        output_names=["out"],
        header=_HEADER,
        source=f"""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint M_VAL = {m_val};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 7;
            uint k4 = k_val >> 2;
            uint k8 = k_val >> 3;
            uint k32 = k_val >> 5;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device ushort* q_row = (const device ushort*)(s1_q + (size_t)row * k8);
            const device uchar* s_row = s1_s + (size_t)row * k32;
            const device uint* s2_row = s2_u32 + (size_t)row * k4;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc[M_VAL];
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) acc[m] = 0.0f;
            bool has_esc = (eb < ee);
            uint e_cur = eb;

            for (uint ch = 0; ch < chunks; ch++) {{
                uint idx = ch * 32u + lane;
                uint q16 = (uint)q_row[idx];
                uint S = (uint)s_row[idx >> 3];
                int s_base = (int)(S << 7);
                uint b4 = s2_row[idx];
                uint n0 = q16 & 0xFu; uint n1 = (q16 >> 4) & 0xFu;
                uint n2 = (q16 >> 8) & 0xFu; uint n3 = q16 >> 12;
                uint r0 = b4 & 0xFFu; uint r1 = (b4 >> 8) & 0xFFu;
                uint r2 = (b4 >> 16) & 0xFFu; uint r3 = b4 >> 24;
                uint q0 = n0 & 7u; uint q1 = n1 & 7u; uint q2 = n2 & 7u; uint q3 = n3 & 7u;

                uint e_base0 = (q0 == 0u) ? ((r0 < 128u) ? ((S - 3u) << 7) | r0 : ((S - 4u) << 7) | (r0 - 128u)) : (uint)(s_base + LO_OFF[q0] + (int)r0);
                uint e_base1 = (q1 == 0u) ? ((r1 < 128u) ? ((S - 3u) << 7) | r1 : ((S - 4u) << 7) | (r1 - 128u)) : (uint)(s_base + LO_OFF[q1] + (int)r1);
                uint e_base2 = (q2 == 0u) ? ((r2 < 128u) ? ((S - 3u) << 7) | r2 : ((S - 4u) << 7) | (r2 - 128u)) : (uint)(s_base + LO_OFF[q2] + (int)r2);
                uint e_base3 = (q3 == 0u) ? ((r3 < 128u) ? ((S - 3u) << 7) | r3 : ((S - 4u) << 7) | (r3 - 128u)) : (uint)(s_base + LO_OFF[q3] + (int)r3);

                if (has_esc) {{
                    uint em = ((q0 == 0u && r0 == 255u) ? 1u : 0u) | ((q1 == 0u && r1 == 255u) ? 2u : 0u)
                            | ((q2 == 0u && r2 == 255u) ? 4u : 0u) | ((q3 == 0u && r3 == 255u) ? 8u : 0u);
                    if (simd_any(em != 0u)) {{
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if (q0 == 0u && r0 == 255u) e_base0 = (uint)esc_mag[me++];
                        if (q1 == 0u && r1 == 255u) e_base1 = (uint)esc_mag[me++];
                        if (q2 == 0u && r2 == 255u) e_base2 = (uint)esc_mag[me++];
                        if (q3 == 0u && r3 == 255u) e_base3 = (uint)esc_mag[me++];
                    }}
                }}
                float w0 = as_type<float>((((n0 >> 3) << 15) | e_base0) << 16);
                float w1 = as_type<float>((((n1 >> 3) << 15) | e_base1) << 16);
                float w2 = as_type<float>((((n2 >> 3) << 15) | e_base2) << 16);
                float w3 = as_type<float>((((n3 >> 3) << 15) | e_base3) << 16);
                #pragma unroll
                for (uint m = 0; m < M_VAL; m++) {{
                    float4 fx = unpack_bf16x4(x_u2[(size_t)m * k4 + idx]);
                    acc[m] = fma(w0, fx.x, acc[m]);
                    acc[m] = fma(w1, fx.y, acc[m]);
                    acc[m] = fma(w2, fx.z, acc[m]);
                    acc[m] = fma(w3, fx.w, acc[m]);
                }}
            }}
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) {{
                float s = acc[m];
                s += simd_shuffle_down(s, 16);
                s += simd_shuffle_down(s, 8);
                s += simd_shuffle_down(s, 4);
                s += simd_shuffle_down(s, 2);
                s += simd_shuffle_down(s, 1);
                if (lane == 0u) out[(size_t)m * n_val + row] = (bfloat)s;
            }}
        """,
        ensure_row_contiguous=True,
    )


class FastSpecRunner:
    def __init__(self, mode: int):
        self.mode = mode
        self._draft_bs6 = make_bs6e4_bp_draft_kernel() if mode == MODE_BS6E4_BP else None
        self._verify: dict[int, object] = {}
        self._u32_cache: dict[int, mx.array] = {}

    def _u32(self, v: int) -> mx.array:
        a = self._u32_cache.get(v)
        if a is None:
            a = mx.array([v], dtype=mx.uint32)
            mx.eval(a)
            self._u32_cache[v] = a
        return a

    def linear_draft(self, x: mx.array, mat: FastSpecMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.arrays["raw"].T)
        if mat.mode == MODE_MXFP4_F8:
            return mx.quantized_matmul(
                x, mat.arrays["s1_q"], scales=mat.arrays["s1_s"], transpose=True, group_size=32, bits=4, mode="mxfp4"
            )
        orig_shape = x.shape
        x2 = x.reshape(-1, mat.k)
        assert x2.shape[0] == 1
        a = mat.arrays
        out = self._draft_bs6(
            inputs=[a["s1_c4"], a["s1_sm2"], a["esc_off"], a["esc_items"], self._u32(mat.base_exp), x2.view(mx.uint16), self._u32(mat.n), self._u32(mat.k)],
            grid=(((mat.n + 7) // 8) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, mat.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig_shape[:-1], mat.n)

    def linear_verify(self, x: mx.array, mat: FastSpecMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.arrays["raw"].T)
        orig_shape = x.shape
        x2 = x.reshape(-1, mat.k)
        m = int(x2.shape[0])
        if m > 8:
            outs = [self.linear_verify(x2[i : i + 8], mat) for i in range(0, m, 8)]
            return mx.concatenate(outs, axis=0).reshape(*orig_shape[:-1], mat.n)
        kern = self._verify.get(m)
        if kern is None:
            kern = make_mxfp4_f8_verify_kernel(m) if mat.mode == MODE_MXFP4_F8 else make_bs6e4_bp_verify_kernel(m)
            self._verify[m] = kern
        a = mat.arrays
        if mat.mode == MODE_MXFP4_F8:
            inputs = [a["s1_q"], a["s1_s"].view(mx.uint8), a["s2_u32"], a["esc_off"], a["esc_mag"], x2.view(mx.uint16), self._u32(mat.n), self._u32(mat.k)]
        else:
            inputs = [a["s1_c4"], a["s1_sm2"], a["s2_m4"], a["s2_m2"], a["esc_off"], a["esc_items"], self._u32(mat.base_exp), x2.view(mx.uint16), self._u32(mat.n), self._u32(mat.k)]
        out = kern(
            inputs=inputs,
            grid=(((mat.n + 7) // 8) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, mat.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig_shape[:-1], mat.n)
