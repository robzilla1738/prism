"""Metal 4.10 M5 Max NAX (`mpp::tensor_ops::matmul2d`) batched verify kernels (M = 2..16, 0 B scratch)
plus `uint4`-coalesced BS8 draft kernel for PRISM-SPEC.

Reuses @metal-kern's `#62` `sknax16` split-K pattern (BN=32, 4 SGs, BK=128, 8 KiB W_tg):
  - `mxfp4_f8_sknax16`: decodes native MXFP4 + fixed 1B residual + SWAR u16 CSR escapes directly into W_tg.
  - `bs8_sknax16`:      decodes BS8 (u8 s1 + nibble s2 + SWAR u32 CSR escapes) directly into W_tg.
  - `bs8_draft_u4`:     4x-unrolled `uint4` coalesced 8.0 b/w draft GEMV (midpoint fill 0x08).

Note on numerical honesty: `sknax16` runs exact BF16 weights through M5 Max NAX `matmul2d`
(same hardware unit as stock MLX `M >= 2` prefill; ~1 ULP vs M=1 `gemv_t`!). Callers needing
strict 0-ULP vs M=1 `gemv_t` keep using `FastSpecRunner` / `BsRunner` exact verify.
"""

from __future__ import annotations

import mlx.core as mx

_SKNAX_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
using namespace metal;
using namespace mpp::tensor_ops;

constant int LO_OFF[8] = {0, -255, -64, 33, 96, 161, 224, 289};

inline short2 nax_coord() {
    const ushort lid = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = lid >> 2;
    const short fm = ((qid & 4) | ((lid >> 1) & 3));
    const short fn = ((qid & 2) | (lid & 1)) * 4;
    return short2{fn, fm};
}

inline float4 unpack_bf16x4(uint2 v) {
    return float4(
        as_type<float>((v.x & 0xFFFFu) << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>((v.y & 0xFFFFu) << 16),
        as_type<float>(v.y & 0xFFFF0000u)
    );
}
"""


def _sknax_epilogue_and_loop(decode_snippet: str, input_names: list[str], name: str):
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=_SKNAX_HEADER,
        source=f"""
            constexpr uint BN = 32;
            constexpr uint NSG = 4;
            constexpr uint BK = 128;
            constexpr uint WR = 8;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint m_base = threadgroup_position_in_grid.y * 16u;
            uint n_base = threadgroup_position_in_grid.x * BN;
            uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
            uint total_bk = k_val >> 7;
            uint k4 = k_val >> 2;
            (void)k4;

            threadgroup ushort W_tg[BN * BK]; // 8 KiB
            uint esc_cur[WR];
            #pragma unroll
            for (uint r = 0; r < WR; r++) {{
                uint gn = n_base + sg_id * WR + r;
                esc_cur[r] = (gn < n_val) ? esc_off[gn] : 0u;
            }}
            short2 sc = nax_coord();
            constexpr auto desc = matmul2d_descriptor(
                16, 32, 16, false, true, true,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            auto ct_c = op.template get_destination_cooperative_tensor<
                remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
            #pragma unroll
            for (short i = 0; i < 16; i++) ct_c[i] = 0.0f;

            uint sg_k0 = sg_id * 32u;
            for (uint bk = 0; bk < total_bk; bk++) {{
                uint k0 = bk << 7;
                uint idx = (bk << 5) + lane;
                #pragma unroll
                for (uint r = 0; r < WR; r++) {{
                    uint wr = sg_id * WR + r;
                    uint gn = n_base + wr;
                    threadgroup uint2* dst = (threadgroup uint2*)(W_tg + wr * BK);
                    if (gn < n_val) {{
                        {decode_snippet}
                    }} else {{
                        dst[lane] = uint2(0u, 0u);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0; kk < 32u; kk += 16u) {{
                    uint k_off = sg_k0 + kk;
                    #pragma unroll
                    for (uint hf = 0; hf < 2u; hf++) {{
                        uint bo = hf * 8u;
                        const threadgroup uint2* b0 = (const threadgroup uint2*)(W_tg + (hf * 16u + (uint)sc.y) * BK + k_off + (uint)sc.x);
                        uint2 bv0 = b0[0];
                        uint2 bv1 = *(const threadgroup uint2*)(((const threadgroup ushort*)b0) + 8u * BK);
                        ct_b[bo + 0] = as_type<bfloat>((ushort)(bv0.x & 0xFFFFu)); ct_b[bo + 1] = as_type<bfloat>((ushort)(bv0.x >> 16));
                        ct_b[bo + 2] = as_type<bfloat>((ushort)(bv0.y & 0xFFFFu)); ct_b[bo + 3] = as_type<bfloat>((ushort)(bv0.y >> 16));
                        ct_b[bo + 4] = as_type<bfloat>((ushort)(bv1.x & 0xFFFFu)); ct_b[bo + 5] = as_type<bfloat>((ushort)(bv1.x >> 16));
                        ct_b[bo + 6] = as_type<bfloat>((ushort)(bv1.y & 0xFFFFu)); ct_b[bo + 7] = as_type<bfloat>((ushort)(bv1.y >> 16));
                    }}
                    uint gm0 = m_base + (uint)sc.y;
                    uint gm1 = gm0 + 8u;
                    uint col = k0 + k_off + (uint)sc.x;
                    if (gm0 < m_val) {{
                        uint2 xv = *(const device uint2*)(x_u16 + (size_t)gm0 * k_val + col);
                        ct_a[0] = as_type<bfloat>((ushort)(xv.x & 0xFFFFu)); ct_a[1] = as_type<bfloat>((ushort)(xv.x >> 16));
                        ct_a[2] = as_type<bfloat>((ushort)(xv.y & 0xFFFFu)); ct_a[3] = as_type<bfloat>((ushort)(xv.y >> 16));
                    }} else {{ ct_a[0] = ct_a[1] = ct_a[2] = ct_a[3] = (bfloat)0.0f; }}
                    if (gm1 < m_val) {{
                        uint2 xv = *(const device uint2*)(x_u16 + (size_t)gm1 * k_val + col);
                        ct_a[4] = as_type<bfloat>((ushort)(xv.x & 0xFFFFu)); ct_a[5] = as_type<bfloat>((ushort)(xv.x >> 16));
                        ct_a[6] = as_type<bfloat>((ushort)(xv.y & 0xFFFFu)); ct_a[7] = as_type<bfloat>((ushort)(xv.y >> 16));
                    }} else {{ ct_a[4] = ct_a[5] = ct_a[6] = ct_a[7] = (bfloat)0.0f; }}
                    op.run(ct_a, ct_b, ct_c);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            threadgroup float C_red[NSG * 16 * 32]; // 8 KiB
            #pragma unroll
            for (uint hf = 0; hf < 2u; hf++) {{
                uint bo = hf * 8u; uint gn = hf * 16u + (uint)sc.x;
                for (uint c = 0; c < 4u; c++) {{
                    C_red[(sg_id * 16u + (uint)sc.y) * 32u + gn + c] = ct_c[bo + c];
                    C_red[(sg_id * 16u + (uint)sc.y + 8u) * 32u + gn + c] = ct_c[bo + 4u + c];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 16u * 32u; i += NSG * 32u) {{
                uint rr = i >> 5; uint cc = i & 31u;
                uint gm = m_base + rr; uint gn = n_base + cc;
                if (gm < m_val && gn < n_val) {{
                    float s = 0.0f;
                    #pragma unroll
                    for (uint sg = 0; sg < NSG; sg++) s += C_red[(sg * 16u + rr) * 32u + cc];
                    out[(size_t)gm * n_val + gn] = (bfloat)s;
                }}
            }}
        """,
        ensure_row_contiguous=True,
    )


def make_mxfp4_f8_sknax16():
    dec = """
        uint q16 = (uint)((const device ushort*)(s1_q + (size_t)gn * (k_val >> 3)))[idx];
        uint S = (uint)s1_s[(size_t)gn * (k_val >> 5) + (idx >> 3)];
        int s_base = (int)(S << 7);
        uint b4 = s2_u32[(size_t)gn * k4 + idx];
        uint n0 = q16 & 0xFu; uint n1 = (q16 >> 4) & 0xFu;
        uint n2 = (q16 >> 8) & 0xFu; uint n3 = q16 >> 12;
        uint r0 = b4 & 0xFFu; uint r1 = (b4 >> 8) & 0xFFu;
        uint r2 = (b4 >> 16) & 0xFFu; uint r3 = b4 >> 24;
        uint q0 = n0 & 7u; uint q1 = n1 & 7u; uint q2 = n2 & 7u; uint q3 = n3 & 7u;
        uint e0 = (q0 == 0u) ? ((r0 < 128u) ? ((S - 3u) << 7) | r0 : ((S - 4u) << 7) | (r0 - 128u)) : (uint)(s_base + LO_OFF[q0] + (int)r0);
        uint e1 = (q1 == 0u) ? ((r1 < 128u) ? ((S - 3u) << 7) | r1 : ((S - 4u) << 7) | (r1 - 128u)) : (uint)(s_base + LO_OFF[q1] + (int)r1);
        uint e2 = (q2 == 0u) ? ((r2 < 128u) ? ((S - 3u) << 7) | r2 : ((S - 4u) << 7) | (r2 - 128u)) : (uint)(s_base + LO_OFF[q2] + (int)r2);
        uint e3 = (q3 == 0u) ? ((r3 < 128u) ? ((S - 3u) << 7) | r3 : ((S - 4u) << 7) | (r3 - 128u)) : (uint)(s_base + LO_OFF[q3] + (int)r3);
        uint em = ((q0 == 0u && r0 == 255u) ? 1u : 0u) | ((q1 == 0u && r1 == 255u) ? 2u : 0u)
                | ((q2 == 0u && r2 == 255u) ? 4u : 0u) | ((q3 == 0u && r3 == 255u) ? 8u : 0u);
        if (simd_any(em != 0u)) {
            uint ec = popcount(em);
            uint me = esc_cur[r] + simd_prefix_exclusive_sum(ec);
            esc_cur[r] += simd_sum(ec);
            if (q0 == 0u && r0 == 255u) e0 = (uint)esc_mag[me++];
            if (q1 == 0u && r1 == 255u) e1 = (uint)esc_mag[me++];
            if (q2 == 0u && r2 == 255u) e2 = (uint)esc_mag[me++];
            if (q3 == 0u && r3 == 255u) e3 = (uint)esc_mag[me++];
        }
        uint p0 = ((n0 >> 3) << 15) | e0;
        uint p1 = ((n1 >> 3) << 15) | e1;
        uint p2 = ((n2 >> 3) << 15) | e2;
        uint p3 = ((n3 >> 3) << 15) | e3;
        dst[lane] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
    """
    return _sknax_epilogue_and_loop(
        dec,
        ["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "x_u16", "M", "N", "K"],
        "mxfp4_f8_sknax16",
    )


def make_bs8_sknax16():
    dec = """
        uint base_exp = base_arr[0];
        uint sw = s1[(size_t)gn * k4 + idx];
        uint lw = (uint)s2[(size_t)gn * k4 + idx];
        uint b0 = sw & 0xFFu; uint b1 = (sw >> 8) & 0xFFu;
        uint b2 = (sw >> 16) & 0xFFu; uint b3 = sw >> 24;
        uint e0 = base_exp + ((b0 >> 3) & 0xFu);
        uint e1 = base_exp + ((b1 >> 3) & 0xFu);
        uint e2 = base_exp + ((b2 >> 3) & 0xFu);
        uint e3 = base_exp + ((b3 >> 3) & 0xFu);
        uint em = (((b0 & 0x78u) == 0x78u) ? 1u : 0u) | (((b1 & 0x78u) == 0x78u) ? 2u : 0u)
                | (((b2 & 0x78u) == 0x78u) ? 4u : 0u) | (((b3 & 0x78u) == 0x78u) ? 8u : 0u);
        if (simd_any(em != 0u)) {
            uint ec = popcount(em);
            uint me = esc_cur[r] + simd_prefix_exclusive_sum(ec);
            esc_cur[r] += simd_sum(ec);
            if ((b0 & 0x78u) == 0x78u) e0 = esc_items[me++] & 0xFFu;
            if ((b1 & 0x78u) == 0x78u) e1 = esc_items[me++] & 0xFFu;
            if ((b2 & 0x78u) == 0x78u) e2 = esc_items[me++] & 0xFFu;
            if ((b3 & 0x78u) == 0x78u) e3 = esc_items[me++] & 0xFFu;
        }
        uint p0 = ((b0 & 0x80u) << 8) | (e0 << 7) | ((b0 & 7u) << 4) | (lw & 0xFu);
        uint p1 = ((b1 & 0x80u) << 8) | (e1 << 7) | ((b1 & 7u) << 4) | ((lw >> 4) & 0xFu);
        uint p2 = ((b2 & 0x80u) << 8) | (e2 << 7) | ((b2 & 7u) << 4) | ((lw >> 8) & 0xFu);
        uint p3 = ((b3 & 0x80u) << 8) | (e3 << 7) | ((b3 & 7u) << 4) | (lw >> 12);
        dst[lane] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
    """
    return _sknax_epilogue_and_loop(
        dec,
        ["s1", "s2", "esc_off", "esc_items", "base_arr", "x_u16", "M", "N", "K"],
        "bs8_sknax16",
    )


def make_bs8_draft_u4():
    """4x-unrolled uint4 coalesced BS8 draft GEMV (16 weights/lane, 512w/iter, 8.0 b/w)."""
    return mx.fast.metal_kernel(
        name="bs8_draft_u4_m1",
        input_names=["s1", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=_SKNAX_HEADER,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint k4 = k_val >> 2;
            uint base_sh = base_arr[0] << 23;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device uint* s1_row = s1 + (size_t)row * k4;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            uint e_cur = eb;
            bool has_esc = (eb < ee);
            uint col4_0 = 0u;
            for (; col4_0 + 128u <= k4; col4_0 += 128u) {
                uint4 sw4 = ((const device uint4*)(s1_row + col4_0))[lane];
                uint sw_arr[4] = {sw4.x, sw4.y, sw4.z, sw4.w};
                uint me = 0u;
                if (has_esc) {
                    uint ec_tot = 0u;
                    #pragma unroll
                    for (uint t = 0; t < 4u; t++) {
                        uint sw = sw_arr[t];
                        uint em = (((sw & 0x78u) == 0x78u) ? 1u : 0u) | ((((sw >> 8) & 0x78u) == 0x78u) ? 2u : 0u)
                                | ((((sw >> 16) & 0x78u) == 0x78u) ? 4u : 0u) | ((((sw >> 24) & 0x78u) == 0x78u) ? 8u : 0u);
                        ec_tot += popcount(em);
                    }
                    if (simd_any(ec_tot != 0u)) {
                        me = e_cur + simd_prefix_exclusive_sum(ec_tot);
                        e_cur += simd_sum(ec_tot);
                    }
                }
                #pragma unroll
                for (uint t = 0; t < 4u; t++) {
                    uint sw = sw_arr[t];
                    uint b0 = sw & 0xFFu; uint b1 = (sw >> 8) & 0xFFu;
                    uint b2 = (sw >> 16) & 0xFFu; uint b3 = sw >> 24;
                    uint e0 = ((b0 & 0x78u) == 0x78u) ? ((esc_items[me++] & 0xFFu) << 23) : (base_sh + ((b0 & 0x78u) << 20));
                    uint e1 = ((b1 & 0x78u) == 0x78u) ? ((esc_items[me++] & 0xFFu) << 23) : (base_sh + ((b1 & 0x78u) << 20));
                    uint e2 = ((b2 & 0x78u) == 0x78u) ? ((esc_items[me++] & 0xFFu) << 23) : (base_sh + ((b2 & 0x78u) << 20));
                    uint e3 = ((b3 & 0x78u) == 0x78u) ? ((esc_items[me++] & 0xFFu) << 23) : (base_sh + ((b3 & 0x78u) << 20));
                    float4 fx = unpack_bf16x4(x_u2[col4_0 + (lane << 2) + t]);
                    acc = fma(as_type<float>(((b0 & 0x80u) << 24) | e0 | ((b0 & 7u) << 20) | 0x00080000u), fx.x, acc);
                    acc = fma(as_type<float>(((b1 & 0x80u) << 24) | e1 | ((b1 & 7u) << 20) | 0x00080000u), fx.y, acc);
                    acc = fma(as_type<float>(((b2 & 0x80u) << 24) | e2 | ((b2 & 7u) << 20) | 0x00080000u), fx.z, acc);
                    acc = fma(as_type<float>(((b3 & 0x80u) << 24) | e3 | ((b3 & 7u) << 20) | 0x00080000u), fx.w, acc);
                }
            }
            for (; col4_0 < k4; col4_0 += 32u) {
                uint idx = col4_0 + lane;
                uint sw = s1_row[idx];
                uint b0 = sw & 0xFFu; uint b1 = (sw >> 8) & 0xFFu;
                uint b2 = (sw >> 16) & 0xFFu; uint b3 = sw >> 24;
                uint e0 = base_sh + ((b0 & 0x78u) << 20); uint e1 = base_sh + ((b1 & 0x78u) << 20);
                uint e2 = base_sh + ((b2 & 0x78u) << 20); uint e3 = base_sh + ((b3 & 0x78u) << 20);
                if (has_esc) {
                    uint em = (((b0 & 0x78u) == 0x78u) ? 1u : 0u) | (((b1 & 0x78u) == 0x78u) ? 2u : 0u)
                            | (((b2 & 0x78u) == 0x78u) ? 4u : 0u) | (((b3 & 0x78u) == 0x78u) ? 8u : 0u);
                    if (simd_any(em != 0u)) {
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if ((b0 & 0x78u) == 0x78u) e0 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b1 & 0x78u) == 0x78u) e1 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b2 & 0x78u) == 0x78u) e2 = (esc_items[me++] & 0xFFu) << 23;
                        if ((b3 & 0x78u) == 0x78u) e3 = (esc_items[me++] & 0xFFu) << 23;
                    }
                }
                float4 fx = unpack_bf16x4(x_u2[idx]);
                acc = fma(as_type<float>(((b0 & 0x80u) << 24) | e0 | ((b0 & 7u) << 20) | 0x00080000u), fx.x, acc);
                acc = fma(as_type<float>(((b1 & 0x80u) << 24) | e1 | ((b1 & 7u) << 20) | 0x00080000u), fx.y, acc);
                acc = fma(as_type<float>(((b2 & 0x80u) << 24) | e2 | ((b2 & 7u) << 20) | 0x00080000u), fx.z, acc);
                acc = fma(as_type<float>(((b3 & 0x80u) << 24) | e3 | ((b3 & 7u) << 20) | 0x00080000u), fx.w, acc);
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
