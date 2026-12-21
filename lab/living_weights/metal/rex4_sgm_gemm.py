"""Level-B fused REX-4 ILV-128 tiled GEMM using Metal simdgroup_matrix<bfloat, 8, 8>.

Zero expanded weight matrices in DRAM! Each threadgroup decodes a tiny `BN x BK` (`32 x 32` or `64 x 32`)
tile of REX-4 weights straight into `threadgroup bfloat` (only 2-4 KiB!) and immediately executes
hardware `simdgroup_multiply_accumulate` against `BM x BK` tiles of `X`!
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen_block import QWEN25_05B_CFG, compare_bf16, load_safetensors_raw
from rex_core import encode_rex4

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")


def build_rex4_sgm_gemm():
    """Tile: BM=32, BN=32, BK=32, 4 simdgroups (128 threads), each SG computes 16x16 (2x2 of 8x8)."""
    header = """
        #include <metal_simdgroup_matrix>
        using namespace metal;

        inline bfloat unpack_sm_exp_bf16(uint sm, uint e) {
            ushort bits = (ushort)(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            return as_type<bfloat>(bits);
        }
    """
    # 4 simdgroups (128 threads): cooperatively load X[32, 32] (1024 bf16 = 8/thread)
    # and decode W[32, 32] (1024 bf16 = 8/thread) into threadgroup bfloat tiles!
    # Wait: in REX-4 ILV-128, 1 row x 128 cols = 48 u32 (32 sm u32 + 16 codes u32).
    # So BK=32 cols maps to 1/4 chunk (8 sm u32 + 8 codes u16 = 32 weights per row!).
    # 32 rows x 8 lanes = 256 u32 sm (2 loads/thread for 128 threads!), transposed into W_tg[BK][BN] or [BN][BK]!
    # Using W_tg[BN][BK] with simdgroup_load(..., transpose=true) avoids ALL transpose indexing!
    source_32 = """
        constexpr uint BM = 32;
        constexpr uint BN = 32;
        constexpr uint BK = 32;

        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg_id = simdgroup_index_in_threadgroup; // 0..3
        uint m_base = threadgroup_position_in_grid.y * BM;
        uint n_base = threadgroup_position_in_grid.x * BN;
        uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
        uint chunks = k_val >> 7;
        uint row_stride = chunks * 48u;
        uint base_exp = base_arr[0];

        threadgroup bfloat X_tg[BM * BK]; // 2 KiB
        threadgroup bfloat W_tg[BN * BK]; // 2 KiB (row-major [n, k], loaded transposed!)

        uint sg_r = (sg_id >> 1) * 16u; // 0 or 16
        uint sg_c = (sg_id & 1u) * 16u; // 0 or 16
        simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

        for (uint k0 = 0; k0 < k_val; k0 += BK) {
            // 1. Load X[BM, BK] cooperatively (128 threads x 8 bf16 = 1024)
            uint x_r0 = tid >> 2;            // 0..31
            uint x_c0 = (tid & 3u) << 3;     // 0, 8, 16, 24
            uint gm = m_base + x_r0;
            uint gk = k0 + x_c0;
            if (gm < m_val && gk + 7u < k_val) {
                *(threadgroup uint4*)(X_tg + x_r0 * BK + x_c0) = *(const device uint4*)(x_u16 + (size_t)gm * k_val + gk);
            } else {
                for (uint i = 0; i < 8u; i++) {
                    X_tg[x_r0 * BK + x_c0 + i] = (gm < m_val && gk + i < k_val)
                        ? as_type<bfloat>(x_u16[(size_t)gm * k_val + gk + i]) : (bfloat)0.0f;
                }
            }

            // 2. Decode REX-4 ILV-128 W[BN, BK] cooperatively!
            // Each thread handles 2 rows? Better: 128 threads -> 4 threads/row x 32 rows -> 8 weights/thread!
            uint ch = k0 >> 7;
            uint sub_blk = (k0 >> 5) & 3u;   // 0..3 (which 32-col slice inside 128-col chunk)
            uint w_r = tid >> 2;             // 0..31 (row inside BN)
            uint w_q = tid & 3u;             // 0..3 (each loads 2 u32 sm = 8B + 2 u16 codes = 4B -> 8 weights!)
            uint gn = n_base + w_r;
            if (gn < n_val) {
                const device uint* cp = stream + (size_t)gn * row_stride + ch * 48u;
                uint lane_base = sub_blk * 8u + w_q * 2u; // 0..30 (2 lanes = 8 weights!)
                uint2 sm_v = *(const device uint2*)(cp + lane_base);
                uint c_v = *(const device uint*)((const device ushort*)(cp + 32u) + lane_base);
                uint col_tg = w_q * 8u;
                uint s0 = sm_v.x; uint c0 = c_v & 0xFFFFu;
                uint s1 = sm_v.y; uint c1 = c_v >> 16;
                uint e00 = (c0      ) & 0xFu; uint e01 = (c0 >>  4) & 0xFu;
                uint e02 = (c0 >>  8) & 0xFu; uint e03 = (c0 >> 12) & 0xFu;
                uint e10 = (c1      ) & 0xFu; uint e11 = (c1 >>  4) & 0xFu;
                uint e12 = (c1 >>  8) & 0xFu; uint e13 = (c1 >> 12) & 0xFu;
                threadgroup bfloat* dst = W_tg + w_r * BK + col_tg;
                dst[0] = (e00 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0      ) & 0xFFu, base_exp + e00);
                dst[1] = (e01 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0 >>  8) & 0xFFu, base_exp + e01);
                dst[2] = (e02 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0 >> 16) & 0xFFu, base_exp + e02);
                dst[3] = (e03 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0 >> 24) & 0xFFu, base_exp + e03);
                dst[4] = (e10 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1      ) & 0xFFu, base_exp + e10);
                dst[5] = (e11 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1 >>  8) & 0xFFu, base_exp + e11);
                dst[6] = (e12 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1 >> 16) & 0xFFu, base_exp + e12);
                dst[7] = (e13 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1 >> 24) & 0xFFu, base_exp + e13);

                // Patch any escapes falling inside [k0, k0+32) (ONLY 0.026% of weights!)
                if (w_q == 0u) {
                    uint eb = esc_off[gn]; uint ee = esc_off[gn + 1u];
                    for (uint p = eb; p < ee; p++) {
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        if (col >= k0 && col < k0 + BK) {
                            uint sm_b = (uint)((const device uchar*)cp)[col & 127u];
                            W_tg[w_r * BK + (col - k0)] = unpack_sm_exp_bf16(sm_b, item & 0xFFu);
                        }
                    }
                }
            } else {
                for (uint i = 0; i < 8u; i++) W_tg[w_r * BK + w_q * 8u + i] = (bfloat)0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Hardware simdgroup_multiply_accumulate (4 k-steps of 8x8 -> 16x16 per SG!)
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, X_tg + sg_r * BK + kk, BK);
                simdgroup_load(ma1, X_tg + (sg_r + 8u) * BK + kk, BK);
                simdgroup_load(mb0, W_tg + sg_c * BK + kk, BK, 0, true);
                simdgroup_load(mb1, W_tg + (sg_c + 8u) * BK + kk, BK, 0, true);
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
                simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
                simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write 16x16 output via threadgroup staging (or direct guarded store)
        threadgroup float C_tg[BM * BN]; // 4 KiB
        simdgroup_store(acc00, C_tg + sg_r * BN + sg_c, BN);
        simdgroup_store(acc01, C_tg + sg_r * BN + sg_c + 8u, BN);
        simdgroup_store(acc10, C_tg + (sg_r + 8u) * BN + sg_c, BN);
        simdgroup_store(acc11, C_tg + (sg_r + 8u) * BN + sg_c + 8u, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BM * BN; i += 128u) {
            uint r = i / BN; uint c = i % BN;
            uint gm = m_base + r; uint gn = n_base + c;
            if (gm < m_val && gn < n_val) {
                out[(size_t)gm * n_val + gn] = (bfloat)C_tg[i];
            }
        }
    """

    # Larger tile: BM=64, BN=64, BK=32, 4 simdgroups (128 threads), each SG computes 32x32 (4x4 of 8x8 -> 4x better reuse!)
    source_64 = """
        constexpr uint BM = 64;
        constexpr uint BN = 64;
        constexpr uint BK = 32;

        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg_id = simdgroup_index_in_threadgroup; // 0..3
        uint m_base = threadgroup_position_in_grid.y * BM;
        uint n_base = threadgroup_position_in_grid.x * BN;
        uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
        uint chunks = k_val >> 7;
        uint row_stride = chunks * 48u;
        uint base_exp = base_arr[0];

        threadgroup bfloat X_tg[BM * BK]; // 4 KiB
        threadgroup bfloat W_tg[BN * BK]; // 4 KiB

        uint sg_r = (sg_id >> 1) * 32u; // 0 or 32
        uint sg_c = (sg_id & 1u) * 32u; // 0 or 32
        simdgroup_matrix<float, 8, 8> acc[4][4];
        for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0; k0 < k_val; k0 += BK) {
            // 1. Load X[64, 32] (2048 bf16 = 16/thread = 2 rows/pass)
            for (uint pass = 0; pass < 2u; pass++) {
                uint idx = pass * 128u + tid;
                uint x_r = idx >> 2;
                uint x_c = (idx & 3u) << 3;
                uint gm = m_base + x_r;
                uint gk = k0 + x_c;
                if (gm < m_val && gk + 7u < k_val) {
                    *(threadgroup uint4*)(X_tg + x_r * BK + x_c) = *(const device uint4*)(x_u16 + (size_t)gm * k_val + gk);
                } else {
                    for (uint i = 0; i < 8u; i++) {
                        X_tg[x_r * BK + x_c + i] = (gm < m_val && gk + i < k_val)
                            ? as_type<bfloat>(x_u16[(size_t)gm * k_val + gk + i]) : (bfloat)0.0f;
                    }
                }
            }
            // 2. Decode W[64, 32] (2 passes of 32 rows)
            uint ch = k0 >> 7;
            uint sub_blk = (k0 >> 5) & 3u;
            for (uint pass = 0; pass < 2u; pass++) {
                uint w_r = pass * 32u + (tid >> 2);
                uint w_q = tid & 3u;
                uint gn = n_base + w_r;
                if (gn < n_val) {
                    const device uint* cp = stream + (size_t)gn * row_stride + ch * 48u;
                    uint lane_base = sub_blk * 8u + w_q * 2u;
                    uint2 sm_v = *(const device uint2*)(cp + lane_base);
                    uint c_v = *(const device uint*)((const device ushort*)(cp + 32u) + lane_base);
                    uint s0 = sm_v.x; uint c0 = c_v & 0xFFFFu;
                    uint s1 = sm_v.y; uint c1 = c_v >> 16;
                    threadgroup bfloat* dst = W_tg + w_r * BK + w_q * 8u;
                    uint e00 = c0 & 0xFu; uint e01 = (c0 >> 4) & 0xFu; uint e02 = (c0 >> 8) & 0xFu; uint e03 = (c0 >> 12) & 0xFu;
                    uint e10 = c1 & 0xFu; uint e11 = (c1 >> 4) & 0xFu; uint e12 = (c1 >> 8) & 0xFu; uint e13 = (c1 >> 12) & 0xFu;
                    dst[0] = (e00 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0      ) & 0xFFu, base_exp + e00);
                    dst[1] = (e01 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0 >>  8) & 0xFFu, base_exp + e01);
                    dst[2] = (e02 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0 >> 16) & 0xFFu, base_exp + e02);
                    dst[3] = (e03 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s0 >> 24) & 0xFFu, base_exp + e03);
                    dst[4] = (e10 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1      ) & 0xFFu, base_exp + e10);
                    dst[5] = (e11 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1 >>  8) & 0xFFu, base_exp + e11);
                    dst[6] = (e12 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1 >> 16) & 0xFFu, base_exp + e12);
                    dst[7] = (e13 == 15u) ? (bfloat)0.0f : unpack_sm_exp_bf16((s1 >> 24) & 0xFFu, base_exp + e13);
                    if (w_q == 0u) {
                        uint eb = esc_off[gn]; uint ee = esc_off[gn + 1u];
                        for (uint p = eb; p < ee; p++) {
                            uint item = esc_items[p];
                            uint col = item >> 8;
                            if (col >= k0 && col < k0 + BK) {
                                uint sm_b = (uint)((const device uchar*)cp)[col & 127u];
                                W_tg[w_r * BK + (col - k0)] = unpack_sm_exp_bf16(sm_b, item & 0xFFu);
                            }
                        }
                    }
                } else {
                    for (uint i = 0; i < 8u; i++) W_tg[w_r * BK + w_q * 8u + i] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], X_tg + (sg_r + i * 8u) * BK + kk, BK);
                for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], W_tg + (sg_c + j * 8u) * BK + kk, BK, 0, true);
                for (uint i = 0; i < 4; i++)
                    for (uint j = 0; j < 4; j++)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write 32x32 tile per SG via shared 16 KiB staging? Reuse X_tg+W_tg (8 KiB) for 1 SG? Better: direct store per SG row-major with staging 4x1024 floats = 16 KiB
        threadgroup float C_tg[BM * BN]; // 16 KiB
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++)
                simdgroup_store(acc[i][j], C_tg + (sg_r + i * 8u) * BN + (sg_c + j * 8u), BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BM * BN; i += 128u) {
            uint r = i / BN; uint c = i % BN;
            uint gm = m_base + r; uint gn = n_base + c;
            if (gm < m_val && gn < n_val) out[(size_t)gm * n_val + gn] = (bfloat)C_tg[i];
        }
    """

    k32 = mx.fast.metal_kernel(
        name="rex4_sgm32",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "M", "N", "K"],
        output_names=["out"],
        header=header,
        source=source_32,
        ensure_row_contiguous=True,
    )
    k64 = mx.fast.metal_kernel(
        name="rex4_sgm64",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "M", "N", "K"],
        output_names=["out"],
        header=header,
        source=source_64,
        ensure_row_contiguous=True,
    )
    return k32, k64


def main():
    k32, k64 = build_rex4_sgm_gemm()
    raw = load_safetensors_raw(QWEN_PATH)
    for kname in [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.embed_tokens.weight",
    ]:
        w_np = raw[kname]
        w_bf = mx.array(w_np).view(mx.bfloat16)
        enc = encode_rex4(w_np, prefer_512=False)
        mx.eval(w_bf, *enc.arrays.values())
        a = enc.arrays
        n_arr = mx.array([enc.n], dtype=mx.uint32)
        k_arr = mx.array([enc.k], dtype=mx.uint32)
        for m in (32, 128, 512):
            if "embed" in kname and m == 512:
                continue
            xb = (mx.random.normal((m, enc.k), key=mx.random.key(11)) * 0.1).astype(mx.bfloat16)
            mx.eval(xb)
            m_arr = mx.array([m], dtype=mx.uint32)
            ref = mx.matmul(xb, w_bf.T)
            gx32 = ((enc.n + 31) // 32) * 128
            gy32 = (m + 31) // 32
            y32 = k32(inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], xb.view(mx.uint16), m_arr, n_arr, k_arr], grid=(gx32, gy32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, enc.n)], output_dtypes=[mx.bfloat16])[0]
            gx64 = ((enc.n + 63) // 64) * 128
            gy64 = (m + 63) // 64
            y64 = k64(inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], xb.view(mx.uint16), m_arr, n_arr, k_arr], grid=(gx64, gy64, 1), threadgroup=(128, 1, 1), output_shapes=[(m, enc.n)], output_dtypes=[mx.bfloat16])[0]
            mx.eval(ref, y32, y64)
            d32 = compare_bf16(ref, y32)
            d64 = compare_bf16(ref, y64)
            # Time warm
            def tf(fn):
                for _ in range(3): mx.eval(fn())
                mx.synchronize()
                ts = []
                for _ in range(9):
                    t0 = time.perf_counter(); mx.eval(fn()); mx.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                return float(np.median(ts))
            tm = tf(lambda: mx.matmul(xb, w_bf.T))
            t32 = tf(lambda: k32(inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], xb.view(mx.uint16), m_arr, n_arr, k_arr], grid=(gx32, gy32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, enc.n)], output_dtypes=[mx.bfloat16])[0])
            t64 = tf(lambda: k64(inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], xb.view(mx.uint16), m_arr, n_arr, k_arr], grid=(gx64, gy64, 1), threadgroup=(128, 1, 1), output_shapes=[(m, enc.n)], output_dtypes=[mx.bfloat16])[0])
            print(f"{kname:38s} M={m:3d}: MLX={tm:.4f}ms | sgm32={t32:.4f}ms ({tm/t32:.3f}x, maxd={d32['max_abs_diff']:.5f}) | sgm64={t64:.4f}ms ({tm/t64:.3f}x, maxd={d64['max_abs_diff']:.5f})")


if __name__ == "__main__":
    main()
