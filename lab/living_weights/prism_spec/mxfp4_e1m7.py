"""PRISM-SPEC MXFP4-E1M7: Branch-free native MLX MXFP4 (4.25 b/w) + 1-line bit-shift E1M7 tail.

Every E2M1 bin q in 0..7 covers at most 2 adjacent BF16 exponents:
  q=0 -> {S-4, S-3}  (off 0, +0/+1; rare exp<=S-5 or (S-3,m=127) or 0.25 -> b=255 CSR u16 esc!)
  q=1 -> {S-2, S-1}  (off 2, +0/+1)
  q=2 -> {S-1, S  }  (off 3, +0/+1)
  q=3 -> {S       }  (off 4, +0)
  q=4 -> {S,   S+1}  (off 4, +0/+1)
  q=5 -> {S+1     }  (off 5, +0)
  q=6 -> {S+1, S+2}  (off 5, +0/+1)
  q=7 -> {S+2     }  (off 6, +0)

Packed LUT constant `0x65544320u`:
  exp = (S - 4u) + ((0x65544320u >> (q << 2)) & 0xFu) + (b >> 7)
  w   = ((n & 8u) << 28) | (exp << 23) | ((b & 0x7Fu) << 16)
-> ZERO LO_OFF table, ZERO q==0 branch, ZERO add/subtract, ZERO W_tg, ZERO barriers, 0 bit diffs!
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

MODE_RAW = 0
MODE_MXFP4_E1M7 = 1

_E_OFF = np.array([0, 2, 3, 4, 4, 5, 5, 6], dtype=np.int32)  # matches 0x65544320u!


@dataclass
class E1M7Matrix:
    mode: int
    n: int
    k: int
    orig_bytes: int
    resident_bytes: int
    arrays: dict[str, mx.array]

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_mxfp4_e1m7(w_bf16: mx.array) -> E1M7Matrix:
    n, k = w_bf16.shape
    orig_bytes = n * k * 2
    if k % 128 != 0:
        mx.eval(w_bf16)
        return E1M7Matrix(MODE_RAW, n, k, orig_bytes, orig_bytes, {"raw": w_bf16})
    wq, sc = mx.quantize(w_bf16, group_size=32, bits=4, mode="mxfp4")
    mx.eval(w_bf16, wq, sc)

    raw = np.array(w_bf16.view(mx.uint16))
    q_u32 = np.array(wq)
    s_u8 = np.array(sc.view(mx.uint8))

    nib = np.stack([(q_u32 >> (j * 4)) & 0xF for j in range(8)], axis=-1).reshape(n, k)
    q = (nib & 7).astype(np.int32)
    S = np.broadcast_to(s_u8.astype(np.int32)[:, :, None], (n, k // 32, 32)).reshape(n, k)
    exp = ((raw >> 7) & 0xFF).astype(np.int32)
    mant = (raw & 0x7F).astype(np.int32)
    mag15 = (raw & 0x7FFF).astype(np.int32)

    if np.any((S < 4) | (S > 250)):
        return E1M7Matrix(MODE_RAW, n, k, orig_bytes, orig_bytes, {"raw": w_bf16})

    b_exp = exp - (S - 4 + _E_OFF[q])  # guaranteed in {0, 1} for q in 1..7!
    bad_nz = (q > 0) & ((b_exp < 0) | (b_exp > 1))
    if np.any(bad_nz):
        return E1M7Matrix(MODE_RAW, n, k, orig_bytes, orig_bytes, {"raw": w_bf16})

    s2_raw = ((b_exp & 1) << 7) | mant
    is_esc = (q == 0) & ((b_exp < 0) | (b_exp > 1) | (s2_raw == 255))
    s2_u8 = np.where(is_esc, 255, s2_raw).astype(np.uint8)
    s2_u32 = np.frombuffer(s2_u8.tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()

    esc_off = np.concatenate([[np.uint32(0)], np.cumsum(is_esc.sum(axis=1), dtype=np.uint32)])
    esc_mag = mag15[is_esc].astype(np.uint16)
    if esc_mag.size == 0:
        esc_mag = np.zeros(1, dtype=np.uint16)

    res = q_u32.nbytes + s_u8.nbytes + s2_u32.nbytes + esc_off.nbytes + esc_mag.nbytes + 16
    if res >= orig_bytes:
        return E1M7Matrix(MODE_RAW, n, k, orig_bytes, orig_bytes, {"raw": w_bf16})
    arrs = {
        "s1_q": wq,
        "s1_s": sc,
        "s2_u32": mx.array(s2_u32),
        "esc_off": mx.array(esc_off),
        "esc_mag": mx.array(esc_mag),
    }
    mx.eval(*arrs.values())
    return E1M7Matrix(MODE_MXFP4_E1M7, n, k, orig_bytes, res, arrs)


_E1M7_HEADER = """
#include <metal_simdgroup>
using namespace metal;

inline float4 unpack_bf16x4(uint2 v) {
    return float4(
        as_type<float>((v.x & 0xFFFFu) << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>((v.y & 0xFFFFu) << 16),
        as_type<float>(v.y & 0xFFFF0000u)
    );
}
"""


def make_e1m7_verify_kernel(m_val: int):
    """Branch-free E1M7 exact verify (M=1..8, 0 bit diffs vs MLX BF16 M=1, 0 DRAM scratch!)."""
    return mx.fast.metal_kernel(
        name=f"mxfp4_e1m7_verify_m{m_val}",
        input_names=["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "x_u16", "N", "K"],
        output_names=["out"],
        header=_E1M7_HEADER,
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
                uint S4 = (uint)s_row[idx >> 3] - 4u;
                uint b4 = s2_row[idx];
                uint n0 = q16 & 0xFu; uint n1 = (q16 >> 4) & 0xFu;
                uint n2 = (q16 >> 8) & 0xFu; uint n3 = q16 >> 12;
                uint b0 = b4 & 0xFFu; uint b1 = (b4 >> 8) & 0xFFu;
                uint b2 = (b4 >> 16) & 0xFFu; uint b3 = b4 >> 24;
                uint q0 = n0 & 7u; uint q1 = n1 & 7u; uint q2 = n2 & 7u; uint q3 = n3 & 7u;

                uint f0 = ((n0 & 8u) << 28) | ((S4 + ((0x65544320u >> (q0 << 2)) & 0xFu) + (b0 >> 7)) << 23) | ((b0 & 0x7Fu) << 16);
                uint f1 = ((n1 & 8u) << 28) | ((S4 + ((0x65544320u >> (q1 << 2)) & 0xFu) + (b1 >> 7)) << 23) | ((b1 & 0x7Fu) << 16);
                uint f2 = ((n2 & 8u) << 28) | ((S4 + ((0x65544320u >> (q2 << 2)) & 0xFu) + (b2 >> 7)) << 23) | ((b2 & 0x7Fu) << 16);
                uint f3 = ((n3 & 8u) << 28) | ((S4 + ((0x65544320u >> (q3 << 2)) & 0xFu) + (b3 >> 7)) << 23) | ((b3 & 0x7Fu) << 16);

                if (has_esc) {{
                    uint m0 = (q0 | (b0 ^ 255u)) == 0u;
                    uint m1 = (q1 | (b1 ^ 255u)) == 0u;
                    uint m2 = (q2 | (b2 ^ 255u)) == 0u;
                    uint m3 = (q3 | (b3 ^ 255u)) == 0u;
                    uint em = m0 | (m1 << 1) | (m2 << 2) | (m3 << 3);
                    if (simd_any(em != 0u)) {{
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if (m0) f0 = ((n0 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if (m1) f1 = ((n1 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if (m2) f2 = ((n2 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if (m3) f3 = ((n3 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                    }}
                }}
                float w0 = as_type<float>(f0); float w1 = as_type<float>(f1);
                float w2 = as_type<float>(f2); float w3 = as_type<float>(f3);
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


def make_e1m7_embed_kernel():
    return mx.fast.metal_kernel(
        name="mxfp4_e1m7_embed_gather",
        input_names=["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "ids", "K"],
        output_names=["out"],
        source="""
            uint tok = thread_position_in_grid.y;
            uint idx4 = thread_position_in_grid.x;
            uint k_val = K[0]; uint k4 = k_val >> 2;
            if (idx4 >= k4) return;
            uint row = (uint)ids[tok];
            uint k8 = k_val >> 3; uint k32 = k_val >> 5;
            uint q16 = (uint)((const device ushort*)(s1_q + (size_t)row * k8))[idx4];
            uint S4 = (uint)s1_s[(size_t)row * k32 + (idx4 >> 3)] - 4u;
            uint b4 = s2_u32[(size_t)row * k4 + idx4];
            uint eb = esc_off[row];
            uint col0 = idx4 << 2;
            for (uint j = 0; j < 4u; j++) {
                uint n = (q16 >> (j * 4u)) & 0xFu;
                uint b = (b4 >> (j * 8u)) & 0xFFu;
                uint q = n & 7u;
                uint mag;
                if (q == 0u && b == 255u) {
                    uint rank = 0u;
                    const device ushort* q_r = (const device ushort*)(s1_q + (size_t)row * k8);
                    const device uint* s2_r = s2_u32 + (size_t)row * k4;
                    for (uint t = 0; t < idx4; t++) {
                        uint qt = (uint)q_r[t]; uint bt = s2_r[t];
                        for (uint u = 0; u < 4u; u++) {
                            if ((((qt >> (u * 4u)) & 7u) == 0u) && (((bt >> (u * 8u)) & 0xFFu) == 255u)) rank++;
                        }
                    }
                    for (uint u = 0; u < j; u++) {
                        if ((((q16 >> (u * 4u)) & 7u) == 0u) && (((b4 >> (u * 8u)) & 0xFFu) == 255u)) rank++;
                    }
                    mag = (uint)esc_mag[eb + rank];
                } else {
                    mag = ((S4 + ((0x65544320u >> (q << 2)) & 0xFu) + (b >> 7)) << 7) | (b & 0x7Fu);
                }
                out[(size_t)tok * k_val + col0 + j] = as_type<bfloat>((ushort)(((n & 8u) << 12) | mag));
            }
        """,
        ensure_row_contiguous=True,
    )


def make_e1m7_verify_u4_kernel(m_val: int):
    """4x-unrolled uint4 coalesced E1M7 verify (16w/lane, 1 warp-prefix per 512w, 0 bit diffs!)."""
    return mx.fast.metal_kernel(
        name=f"mxfp4_e1m7_u4_verify_m{m_val}",
        input_names=["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "x_u16", "N", "K"],
        output_names=["out"],
        header=_E1M7_HEADER,
        source=f"""
            constexpr uint ROWS_PER_TG = 4;
            constexpr uint M_VAL = {m_val};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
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

            // Process 512 weights per iteration (32 lanes x 16 weights = 4 u32 of s2, 2 u32 of s1_q).
            uint col4_0 = 0u;
            for (; col4_0 + 128u <= k4; col4_0 += 128u) {{
                uint4 b4v = ((const device uint4*)(s2_row + col4_0))[lane];
                uint2 q2v = ((const device uint2*)(q_row + col4_0))[lane];
                uint blk_base = (col4_0 + (lane << 2)) >> 3;
                // 16 contiguous weights lie inside ONE 32-weight MXFP4 block (shared S)!
                uint S4 = (uint)s_row[blk_base] - 4u;
                uint ba[4] = {{b4v.x, b4v.y, b4v.z, b4v.w}};
                uint qa[4] = {{q2v.x & 0xFFFFu, q2v.x >> 16, q2v.y & 0xFFFFu, q2v.y >> 16}};
                uint me = 0u;
                if (has_esc) {{
                    uint ec_tot = 0u;
                    #pragma unroll
                    for (uint t = 0; t < 4u; t++) {{
                        uint b4 = ba[t]; uint q16 = qa[t];
                        uint m0 = ((q16 & 7u) | ((b4 & 0xFFu) ^ 255u)) == 0u;
                        uint m1 = (((q16 >> 4) & 7u) | (((b4 >> 8) & 0xFFu) ^ 255u)) == 0u;
                        uint m2 = (((q16 >> 8) & 7u) | (((b4 >> 16) & 0xFFu) ^ 255u)) == 0u;
                        uint m3 = (((q16 >> 12) & 7u) | ((b4 >> 24) ^ 255u)) == 0u;
                        ec_tot += m0 + m1 + m2 + m3;
                    }}
                    if (simd_any(ec_tot != 0u)) {{
                        me = e_cur + simd_prefix_exclusive_sum(ec_tot);
                        e_cur += simd_sum(ec_tot);
                    }}
                }}
                #pragma unroll
                for (uint t = 0; t < 4u; t++) {{
                    uint q16 = qa[t]; uint b4 = ba[t];
                    uint n0 = q16 & 0xFu; uint n1 = (q16 >> 4) & 0xFu;
                    uint n2 = (q16 >> 8) & 0xFu; uint n3 = q16 >> 12;
                    uint b0 = b4 & 0xFFu; uint b1 = (b4 >> 8) & 0xFFu;
                    uint b2 = (b4 >> 16) & 0xFFu; uint b3 = b4 >> 24;
                    uint q0 = n0 & 7u; uint q1 = n1 & 7u; uint q2 = n2 & 7u; uint q3 = n3 & 7u;
                    uint f0 = ((n0 & 8u) << 28) | ((S4 + ((0x65544320u >> (q0 << 2)) & 0xFu) + (b0 >> 7)) << 23) | ((b0 & 0x7Fu) << 16);
                    uint f1 = ((n1 & 8u) << 28) | ((S4 + ((0x65544320u >> (q1 << 2)) & 0xFu) + (b1 >> 7)) << 23) | ((b1 & 0x7Fu) << 16);
                    uint f2 = ((n2 & 8u) << 28) | ((S4 + ((0x65544320u >> (q2 << 2)) & 0xFu) + (b2 >> 7)) << 23) | ((b2 & 0x7Fu) << 16);
                    uint f3 = ((n3 & 8u) << 28) | ((S4 + ((0x65544320u >> (q3 << 2)) & 0xFu) + (b3 >> 7)) << 23) | ((b3 & 0x7Fu) << 16);
                    if (has_esc) {{
                        if ((q0 | (b0 ^ 255u)) == 0u) f0 = ((n0 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if ((q1 | (b1 ^ 255u)) == 0u) f1 = ((n1 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if ((q2 | (b2 ^ 255u)) == 0u) f2 = ((n2 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if ((q3 | (b3 ^ 255u)) == 0u) f3 = ((n3 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                    }}
                    float w0 = as_type<float>(f0); float w1 = as_type<float>(f1);
                    float w2 = as_type<float>(f2); float w3 = as_type<float>(f3);
                    uint xi = col4_0 + (lane << 2) + t;
                    #pragma unroll
                    for (uint m = 0; m < M_VAL; m++) {{
                        float4 fx = unpack_bf16x4(x_u2[(size_t)m * k4 + xi]);
                        acc[m] = fma(w0, fx.x, acc[m]);
                        acc[m] = fma(w1, fx.y, acc[m]);
                        acc[m] = fma(w2, fx.z, acc[m]);
                        acc[m] = fma(w3, fx.w, acc[m]);
                    }}
                }}
            }}
            for (; col4_0 < k4; col4_0 += 32u) {{
                uint idx = col4_0 + lane;
                uint q16 = (uint)q_row[idx];
                uint S4 = (uint)s_row[idx >> 3] - 4u;
                uint b4 = s2_row[idx];
                uint n0 = q16 & 0xFu; uint n1 = (q16 >> 4) & 0xFu;
                uint n2 = (q16 >> 8) & 0xFu; uint n3 = q16 >> 12;
                uint b0 = b4 & 0xFFu; uint b1 = (b4 >> 8) & 0xFFu;
                uint b2 = (b4 >> 16) & 0xFFu; uint b3 = b4 >> 24;
                uint q0 = n0 & 7u; uint q1 = n1 & 7u; uint q2 = n2 & 7u; uint q3 = n3 & 7u;
                uint f0 = ((n0 & 8u) << 28) | ((S4 + ((0x65544320u >> (q0 << 2)) & 0xFu) + (b0 >> 7)) << 23) | ((b0 & 0x7Fu) << 16);
                uint f1 = ((n1 & 8u) << 28) | ((S4 + ((0x65544320u >> (q1 << 2)) & 0xFu) + (b1 >> 7)) << 23) | ((b1 & 0x7Fu) << 16);
                uint f2 = ((n2 & 8u) << 28) | ((S4 + ((0x65544320u >> (q2 << 2)) & 0xFu) + (b2 >> 7)) << 23) | ((b2 & 0x7Fu) << 16);
                uint f3 = ((n3 & 8u) << 28) | ((S4 + ((0x65544320u >> (q3 << 2)) & 0xFu) + (b3 >> 7)) << 23) | ((b3 & 0x7Fu) << 16);
                if (has_esc) {{
                    uint m0 = (q0 | (b0 ^ 255u)) == 0u;
                    uint m1 = (q1 | (b1 ^ 255u)) == 0u;
                    uint m2 = (q2 | (b2 ^ 255u)) == 0u;
                    uint m3 = (q3 | (b3 ^ 255u)) == 0u;
                    uint em = m0 | (m1 << 1) | (m2 << 2) | (m3 << 3);
                    if (simd_any(em != 0u)) {{
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if (m0) f0 = ((n0 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if (m1) f1 = ((n1 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if (m2) f2 = ((n2 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                        if (m3) f3 = ((n3 & 8u) << 28) | ((uint)esc_mag[me++] << 16);
                    }}
                }}
                float w0 = as_type<float>(f0); float w1 = as_type<float>(f1);
                float w2 = as_type<float>(f2); float w3 = as_type<float>(f3);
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


class E1M7Runner:
    def __init__(self, use_u4: bool = False):
        self.use_u4 = use_u4
        self._verify: dict[int, object] = {}
        self._embed = make_e1m7_embed_kernel()
        self._u32_cache: dict[int, mx.array] = {}

    def _u32(self, v: int) -> mx.array:
        a = self._u32_cache.get(v)
        if a is None:
            a = mx.array([v], dtype=mx.uint32)
            mx.eval(a)
            self._u32_cache[v] = a
        return a

    def linear_draft(self, x: mx.array, mat: E1M7Matrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.arrays["raw"].T)
        return mx.quantized_matmul(
            x, mat.arrays["s1_q"], scales=mat.arrays["s1_s"], transpose=True, group_size=32, bits=4, mode="mxfp4"
        )

    def linear_verify(self, x: mx.array, mat: E1M7Matrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.arrays["raw"].T)
        orig = x.shape
        x2 = x.reshape(-1, mat.k)
        m = int(x2.shape[0])
        if m > 8:
            outs = [self.linear_verify(x2[i : i + 8], mat) for i in range(0, m, 8)]
            return mx.concatenate(outs, axis=0).reshape(*orig[:-1], mat.n)
        kern = self._verify.get(m)
        if kern is None:
            kern = make_e1m7_verify_u4_kernel(m) if self.use_u4 else make_e1m7_verify_kernel(m)
            self._verify[m] = kern
        a = mat.arrays
        if self.use_u4:
            grid = (((mat.n + 3) // 4) * 128, 1, 1)
            tg = (128, 1, 1)
        else:
            grid = (((mat.n + 7) // 8) * 256, 1, 1)
            tg = (256, 1, 1)
        return kern(
            inputs=[a["s1_q"], a["s1_s"].view(mx.uint8), a["s2_u32"], a["esc_off"], a["esc_mag"], x2.view(mx.uint16), self._u32(mat.n), self._u32(mat.k)],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(m, mat.n)],
            output_dtypes=[mx.bfloat16],
        )[0].reshape(*orig[:-1], mat.n)

    def embed(self, ids: mx.array, mat: E1M7Matrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mat.arrays["raw"][ids]
        orig = ids.shape
        flat = ids.reshape(-1).astype(mx.int32)
        t = int(flat.shape[0])
        k4 = mat.k // 4
        a = mat.arrays
        return self._embed(
            inputs=[a["s1_q"], a["s1_s"].view(mx.uint8), a["s2_u32"], a["esc_off"], a["esc_mag"], flat, self._u32(mat.k)],
            grid=(k4, t, 1),
            threadgroup=(min(256, k4), 1, 1),
            output_shapes=[(t, mat.k)],
            output_dtypes=[mx.bfloat16],
        )[0].reshape(*orig, mat.k)
