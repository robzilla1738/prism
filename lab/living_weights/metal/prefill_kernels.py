"""Phase 3 high-performance Level-B prefill kernels for REX-4 / REX-3 on Apple M5 Max.

Uses Metal 4.10 M5 Max Neural Accelerator (`mpp::tensor_ops::matmul2d`, `16x32x16`) with:
  - `make_sknax16(is_rex3, chunk_w)`: M = 2..16 split-K NAX (`BN=32`, 4 SGs splitting K across
    each 128-wide chunk in `8 KiB` `W_tg`, O(1) SWAR escapes, ZERO DRAM scratch!).
  - `make_nax64_p8(is_rex3, chunk_w)`: M >= 17 NAX (`BM=64, BN=64, BK=128, XK=32`,
    bank-conflict-free `+8` padding, 8 SGs / `16x32` per SG, `22.5 KiB` SRAM, ZERO DRAM scratch!).

Supports all 4 warp-interleaved modes: `REX-4 ILV-512/128` and `REX-3 ILV-512/128`.
"""

from __future__ import annotations

import mlx.core as mx

_NAX_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
using namespace metal;
using namespace mpp::tensor_ops;

inline bfloat unpack_sm_exp_bf16_n(uint sm, uint e) {
    return as_type<bfloat>((ushort)(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)));
}
inline short2 nax_coord() {
    const ushort lid = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = lid >> 2;
    const short fm = ((qid & 4) | ((lid >> 1) & 3));
    const short fn = ((qid & 2) | (lid & 1)) * 4;
    return short2{fn, fm};
}
"""


def _decode_row_snippet(is_rex3: bool, sm_words: int, pl_words: int, esc_idx: str) -> str:
    if is_rex3:
        return f"""
            uint sm0 = cp[idx];
            uint m0b = (cp[{sm_words}u + wi] >> sh) & 0xFu;
            uint m1b = (cp[{sm_words + pl_words}u + wi] >> sh) & 0xFu;
            uint m2b = (cp[{sm_words + 2 * pl_words}u + wi] >> sh) & 0xFu;
            uint em = m0b & m1b & m2b;
            uint c0 = (m0b & 1u) | ((m1b & 1u) << 1) | ((m2b & 1u) << 2);
            uint c1 = ((m0b >> 1) & 1u) | (((m1b >> 1) & 1u) << 1) | (((m2b >> 1) & 1u) << 2);
            uint c2 = ((m0b >> 2) & 1u) | (((m1b >> 2) & 1u) << 1) | (((m2b >> 2) & 1u) << 2);
            uint c3 = ((m0b >> 3) & 1u) | (((m1b >> 3) & 1u) << 1) | (((m2b >> 3) & 1u) << 2);
            uint e0, e1, e2, e3;
            if (simd_any(em != 0u)) {{
                uint ec = popcount(em);
                uint me = {esc_idx} + simd_prefix_exclusive_sum(ec);
                {esc_idx} += simd_sum(ec);
                e0 = (c0 == 7u) ? (uint)esc_buf[me++] : (base_exp + c0);
                e1 = (c1 == 7u) ? (uint)esc_buf[me++] : (base_exp + c1);
                e2 = (c2 == 7u) ? (uint)esc_buf[me++] : (base_exp + c2);
                e3 = (c3 == 7u) ? (uint)esc_buf[me++] : (base_exp + c3);
            }} else {{
                e0 = base_exp + c0; e1 = base_exp + c1; e2 = base_exp + c2; e3 = base_exp + c3;
            }}
        """
    return f"""
        uint sm0 = cp[idx];
        uint c = (uint)((const device ushort*)(cp + {sm_words}u))[idx];
        uint em = (c & (c >> 1) & (c >> 2) & (c >> 3)) & 0x1111u;
        uint c0 = c & 0xFu; uint c1 = (c >> 4) & 0xFu; uint c2 = (c >> 8) & 0xFu; uint c3 = (c >> 12) & 0xFu;
        uint e0, e1, e2, e3;
        if (simd_any(em != 0u)) {{
            uint ec = popcount(em);
            uint me = {esc_idx} + simd_prefix_exclusive_sum(ec);
            {esc_idx} += simd_sum(ec);
            e0 = (c0 == 15u) ? (esc_buf[me++] & 0xFFu) : (base_exp + c0);
            e1 = (c1 == 15u) ? (esc_buf[me++] & 0xFFu) : (base_exp + c1);
            e2 = (c2 == 15u) ? (esc_buf[me++] & 0xFFu) : (base_exp + c2);
            e3 = (c3 == 15u) ? (esc_buf[me++] & 0xFFu) : (base_exp + c3);
        }} else {{
            e0 = base_exp + c0; e1 = base_exp + c1; e2 = base_exp + c2; e3 = base_exp + c3;
        }}
    """


def make_sknax16(is_rex3: bool, chunk_w: int):
    """M = 2..16 split-K M5 Max NAX kernel (BN=32, 4 SGs splitting K across 128-wide W_tg)."""
    n_sub = chunk_w // 128
    sm_words = 128 if chunk_w == 512 else 32
    pl_words = 16 if chunk_w == 512 else 4
    stride = (sm_words + 3 * pl_words) if is_rex3 else (192 if chunk_w == 512 else 48)
    ch_shift = 9 if chunk_w == 512 else 7
    codec_tag = "rex3" if is_rex3 else "rex4"
    dec = _decode_row_snippet(is_rex3, sm_words, pl_words, "esc_cur[r]")
    return mx.fast.metal_kernel(
        name=f"{codec_tag}_ilv{chunk_w}_sknax16",
        input_names=["stream", "esc_off", "esc_buf", "base_arr", "x_u16", "M", "N", "K"],
        output_names=["out"],
        header=_NAX_HEADER,
        source=f"""
            constexpr uint BN = 32;
            constexpr uint NSG = 4;
            constexpr uint BK = 128;
            constexpr uint WR = 8; // BN / NSG
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint m_base = threadgroup_position_in_grid.y * 16u;
            uint n_base = threadgroup_position_in_grid.x * BN;
            uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
            uint base_exp = base_arr[0];
            uint row_stride = (k_val >> {ch_shift}) * {stride}u;
            uint total_bk = k_val >> 7;

            threadgroup bfloat W_tg[BN * BK]; // 8 KiB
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
            for (short i = 0; i < 16; i++) ct_c[i] = 0.0f;

            uint sg_k0 = sg_id * 32u;
            for (uint bk = 0; bk < total_bk; bk++) {{
                uint k0 = bk << 7;
                uint ch = bk >> {2 if n_sub == 4 else 0};
                uint sub = bk & {n_sub - 1}u;
                uint idx = (sub << 5) + lane;
                uint wi = idx >> 3; uint sh = (idx & 7u) << 2;
                (void)wi; (void)sh;
                #pragma unroll
                for (uint r = 0; r < WR; r++) {{
                    uint wr = sg_id * WR + r; uint gn = n_base + wr;
                    threadgroup uint2* dst = (threadgroup uint2*)(W_tg + wr * BK);
                    if (gn < n_val) {{
                        const device uint* cp = stream + (size_t)gn * row_stride + ch * {stride}u;
                        {dec}
                        uint p0 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0      ) & 0xFFu, e0));
                        uint p1 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0 >>  8) & 0xFFu, e1));
                        uint p2 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0 >> 16) & 0xFFu, e2));
                        uint p3 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0 >> 24) & 0xFFu, e3));
                        dst[lane] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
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
                        uint2 bv1 = *(const threadgroup uint2*)(((const threadgroup bfloat*)b0) + 8u * BK);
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
                uint r = i >> 5; uint c = i & 31u;
                uint gm = m_base + r; uint gn = n_base + c;
                if (gm < m_val && gn < n_val) {{
                    float s = 0.0f;
                    #pragma unroll
                    for (uint sg = 0; sg < NSG; sg++) s += C_red[(sg * 16u + r) * 32u + c];
                    out[(size_t)gm * n_val + gn] = (bfloat)s;
                }}
            }}
        """,
        ensure_row_contiguous=True,
    )


def make_nax64_p8(is_rex3: bool, chunk_w: int):
    """M >= 17 M5 Max NAX kernel (BM=64, BN=64, BK=128, XK=32, pad=+8 bank-conflict-free, 8 SGs)."""
    n_sub = chunk_w // 128
    sm_words = 128 if chunk_w == 512 else 32
    pl_words = 16 if chunk_w == 512 else 4
    stride = (sm_words + 3 * pl_words) if is_rex3 else (192 if chunk_w == 512 else 48)
    ch_shift = 9 if chunk_w == 512 else 7
    codec_tag = "rex3" if is_rex3 else "rex4"
    dec = _decode_row_snippet(is_rex3, sm_words, pl_words, "esc_cur[r]")
    return mx.fast.metal_kernel(
        name=f"{codec_tag}_ilv{chunk_w}_nax64_p8",
        input_names=["stream", "esc_off", "esc_buf", "base_arr", "x_u16", "M", "N", "K"],
        output_names=["out"],
        header=_NAX_HEADER,
        source=f"""
            constexpr uint BM = 64; constexpr uint BN = 64; constexpr uint BK = 128;
            constexpr uint XK = 32; constexpr uint WS = BK + 8; constexpr uint XS = XK + 8;
            constexpr uint WR = 8; // 64 rows / 8 SGs
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint m_base = threadgroup_position_in_grid.y * BM;
            uint n_base = threadgroup_position_in_grid.x * BN;
            uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
            uint base_exp = base_arr[0];
            uint row_stride = (k_val >> {ch_shift}) * {stride}u;
            threadgroup bfloat W_tg[BN * WS]; // 17.4 KiB
            threadgroup bfloat X_tg[BM * XS]; //  5.1 KiB -> 22.5 KiB total
            uint esc_cur[WR];
            #pragma unroll
            for (uint r = 0; r < WR; r++) {{
                uint gn = n_base + sg_id * WR + r;
                esc_cur[r] = (gn < n_val) ? esc_off[gn] : 0u;
            }}
            uint sgm = sg_id >> 1; // 0..3
            uint sgn = sg_id & 1u; // 0..1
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
            for (uint i = 0; i < 16u; i++) ct_c[i] = 0.0f;

            for (uint k0 = 0; k0 < k_val; k0 += BK) {{
                uint ch = k0 >> {ch_shift}; uint sub = (k0 >> 7) & {n_sub - 1}u;
                uint idx = (sub << 5) + lane; uint wi = idx >> 3; uint sh = (idx & 7u) << 2;
                (void)wi; (void)sh;
                #pragma unroll
                for (uint r = 0; r < WR; r++) {{
                    uint wr = sg_id * WR + r; uint gn = n_base + wr;
                    threadgroup uint2* dst = (threadgroup uint2*)(W_tg + wr * WS);
                    if (gn < n_val) {{
                        const device uint* cp = stream + (size_t)gn * row_stride + ch * {stride}u;
                        {dec}
                        uint p0 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0      ) & 0xFFu, e0));
                        uint p1 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0 >>  8) & 0xFFu, e1));
                        uint p2 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0 >> 16) & 0xFFu, e2));
                        uint p3 = (uint)as_type<ushort>(unpack_sm_exp_bf16_n((sm0 >> 24) & 0xFFu, e3));
                        dst[lane] = uint2(p0 | (p1 << 16), p2 | (p3 << 16));
                    }} else {{
                        dst[lane] = uint2(0u, 0u);
                    }}
                }}
                for (uint kk0 = 0; kk0 < BK; kk0 += XK) {{
                    uint xr = tid >> 2; uint xc = (tid & 3u) << 3;
                    uint gm = m_base + xr; uint gk = k0 + kk0 + xc;
                    *(threadgroup uint4*)(X_tg + xr * XS + xc) = (gm < m_val) ? *(const device uint4*)(x_u16 + (size_t)gm * k_val + gk) : uint4(0u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint ks = 0; ks < XK; ks += 16u) {{
                        const threadgroup uint2* a0 = (const threadgroup uint2*)(X_tg + (sgm * 16u + (uint)sc.y) * XS + ks + (uint)sc.x);
                        uint2 av0 = a0[0];
                        uint2 av1 = *(const threadgroup uint2*)(((const threadgroup bfloat*)a0) + 8u * XS);
                        ct_a[0] = as_type<bfloat>((ushort)(av0.x & 0xFFFFu)); ct_a[1] = as_type<bfloat>((ushort)(av0.x >> 16));
                        ct_a[2] = as_type<bfloat>((ushort)(av0.y & 0xFFFFu)); ct_a[3] = as_type<bfloat>((ushort)(av0.y >> 16));
                        ct_a[4] = as_type<bfloat>((ushort)(av1.x & 0xFFFFu)); ct_a[5] = as_type<bfloat>((ushort)(av1.x >> 16));
                        ct_a[6] = as_type<bfloat>((ushort)(av1.y & 0xFFFFu)); ct_a[7] = as_type<bfloat>((ushort)(av1.y >> 16));
                        #pragma unroll
                        for (uint hf = 0; hf < 2u; hf++) {{
                            const threadgroup uint2* b0 = (const threadgroup uint2*)(W_tg + (sgn * 32u + hf * 16u + (uint)sc.y) * WS + kk0 + ks + (uint)sc.x);
                            uint2 bv0 = b0[0];
                            uint2 bv1 = *(const threadgroup uint2*)(((const threadgroup bfloat*)b0) + 8u * WS);
                            uint bo = hf * 8u;
                            ct_b[bo + 0] = as_type<bfloat>((ushort)(bv0.x & 0xFFFFu)); ct_b[bo + 1] = as_type<bfloat>((ushort)(bv0.x >> 16));
                            ct_b[bo + 2] = as_type<bfloat>((ushort)(bv0.y & 0xFFFFu)); ct_b[bo + 3] = as_type<bfloat>((ushort)(bv0.y >> 16));
                            ct_b[bo + 4] = as_type<bfloat>((ushort)(bv1.x & 0xFFFFu)); ct_b[bo + 5] = as_type<bfloat>((ushort)(bv1.x >> 16));
                            ct_b[bo + 6] = as_type<bfloat>((ushort)(bv1.y & 0xFFFFu)); ct_b[bo + 7] = as_type<bfloat>((ushort)(bv1.y >> 16));
                        }}
                        op.run(ct_a, ct_b, ct_c);
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }}
            }}

            uint gm0 = m_base + sgm * 16u + (uint)sc.y;
            uint gm1 = gm0 + 8u;
            #pragma unroll
            for (uint hf = 0; hf < 2u; hf++) {{
                uint gn = n_base + sgn * 32u + hf * 16u + (uint)sc.x;
                uint bo = hf * 8u;
                if (gm0 < m_val && gn + 3u < n_val) {{
                    uint p0 = (uint)as_type<ushort>((bfloat)ct_c[bo + 0]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 1]) << 16);
                    uint p1 = (uint)as_type<ushort>((bfloat)ct_c[bo + 2]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 3]) << 16);
                    *(device uint2*)(out + (size_t)gm0 * n_val + gn) = uint2(p0, p1);
                }} else if (gm0 < m_val) {{
                    for (uint c = 0; c < 4u; c++) if (gn + c < n_val) out[(size_t)gm0 * n_val + gn + c] = (bfloat)ct_c[bo + c];
                }}
                if (gm1 < m_val && gn + 3u < n_val) {{
                    uint p0 = (uint)as_type<ushort>((bfloat)ct_c[bo + 4]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 5]) << 16);
                    uint p1 = (uint)as_type<ushort>((bfloat)ct_c[bo + 6]) | ((uint)as_type<ushort>((bfloat)ct_c[bo + 7]) << 16);
                    *(device uint2*)(out + (size_t)gm1 * n_val + gn) = uint2(p0, p1);
                }} else if (gm1 < m_val) {{
                    for (uint c = 0; c < 4u; c++) if (gn + c < n_val) out[(size_t)gm1 * n_val + gn + c] = (bfloat)ct_c[bo + 4u + c];
                }}
            }}
        """,
        ensure_row_contiguous=True,
    )


def build_nax_prefill_kernels() -> dict:
    return {
        "rex4_512_sk16": make_sknax16(False, 512),
        "rex4_128_sk16": make_sknax16(False, 128),
        "rex3_512_sk16": make_sknax16(True, 512),
        "rex3_128_sk16": make_sknax16(True, 128),
        "rex4_512_nax64": make_nax64_p8(False, 512),
        "rex4_128_nax64": make_nax64_p8(False, 128),
        "rex3_512_nax64": make_nax64_p8(True, 512),
        "rex3_128_nax64": make_nax64_p8(True, 128),
    }
