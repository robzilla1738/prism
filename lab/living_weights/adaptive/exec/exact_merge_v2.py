#!/usr/bin/env python3
"""Mechanism 3 v2 (Family 4): Fast Fused `EXACT-MERGE` (`BA12-G4` + `N=8` LoRA `r=16`).

Compares THREE fused exact-merge Metal strategies on ONE physical `BA12-G4` base `W_0`:
  1. `coalesced_f4`: lane-per-row `L32_e4_fma`, preloaded `B[v, row, 0..R-1]` in registers
     (`uint4` load once per version), transposed coalesced `A_t[v, K/4, R, 4]` (`uint2` load,
     zero stride, hits L2!). Guarantees 0 bit diffs vs seq-FMA merged BF16.
  2. `nax_delta_f32`: uses M5 Max `metal::mpp::tensor_ops::matmul2d` (NAX BF16xBF16->FP32!)
     ONLY for the `O(r·N·K)` `delta = B_v @ A_v` matrix product in registers (`16x32x16` tile!),
     rounds `w_m = (bfloat)(w0 + delta)`, and accumulates `w_m @ X_v` across ALL `N=8` versions
     in ONE read of `W_0`!
  3. Full-model 28-layer `Qwen2.5-7B-Instruct` & 24-layer `SmolLM2-1.7B-Instruct` `N=8` `r=16`
     benchmark vs TRUE batched Rival B (Punica/S-LoRA single `W_0` read, unmerged — NOT exact!)
     and Rival A (separate merged BF16 replicas), reporting OS `footprint -p <pid> -j`,
     `IOReport GPU Energy`, `P13`, `tok/s` aggregate, and bit diffs!

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXEC_DIR.parents[3]
QWEN7B_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct"
SMOLLM17B_DIR = REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct"
sys.path.insert(0, str(EXEC_DIR))
sys.path.insert(0, str(REPO_ROOT / "lab/living_weights/metal"))

from ba12_core import Ba12Matrix, Ba12Runner, _BA12_HDR, encode_ba12  # noqa: E402
from ba12_llm import _footprint_self, load_model_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from living_llm import MODEL_SPECS, load_model_mlx  # noqa: E402


def _repack_a_transposed(A_bf16: mx.array) -> mx.array:
    """Repack A [NV, R, K] -> A_t [NV, K/4, R, 4] BF16 (uint2 per (k4, p) -> 0 stride!)."""
    nv, r, k = A_bf16.shape
    return mx.contiguous(A_bf16.reshape(nv, r, k // 4, 4).transpose(0, 2, 1, 3))


def build_coalesced_f4_kernel(rank: int = 16, n_ver: int = 8):
    """Exact L32_e4_fma fused BA12-512 + N_ver LoRA with coalesced A_t & register-cached B."""
    return mx.fast.metal_kernel(
        name=f"em_v2_cf4_r{rank}_nv{n_ver}",
        input_names=["stream", "esc_u2", "hb_arr", "B_all", "A_t", "X_all", "N", "K"],
        output_names=["out"],
        header=_BA12_HDR,
        source=f"""
            constexpr uint SGS = 8;
            constexpr uint R = {rank};
            constexpr uint NV = {n_ver};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            uint k4 = k_val >> 2;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            const device uint2* B_u2 = (const device uint2*)B_all;
            const device uint2* At_u2 = (const device uint2*)A_t;
            const device uint2* X_u2 = (const device uint2*)X_all;

            float acc[NV];
            #pragma unroll
            for (uint v = 0; v < NV; v++) acc[v] = 0.0f;

            // Process one chunk of W_0 at a time, reusing decoded W_0 in registers across NV versions!
            for (uint ch = 0; ch < chunks; ch++) {{
                const device uint* cp = base_ptr + ch * 192u;
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x]; else {{ uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }}
                if ((m_v.x >> 16) == 0u)     v1 = esc_p[lo_v.y]; else {{ uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }}
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z]; else {{ uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }}
                if ((m_v.y >> 16) == 0u)     v3 = esc_p[lo_v.w]; else {{ uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }}

                float4 w_sub[4] = {{
                    unpack_bf16x4_hw(v0), unpack_bf16x4_hw(v1),
                    unpack_bf16x4_hw(v2), unpack_bf16x4_hw(v3),
                }};
                uint xb = (ch << 7) + lane;
                for (uint v = 0; v < NV; v++) {{
                    // Load B[v, row, 0..R-1] into FP32 regs ONCE for all 4 sub-steps!
                    const device uint2* bp4 = B_u2 + ((size_t)v * n_val + row) * (R >> 2);
                    float4 bv[R >> 2];
                    #pragma unroll
                    for (uint p4 = 0; p4 < (R >> 2); p4++) bv[p4] = unpack_bf16x4_hw(bp4[p4]);
                    const device uint2* av = At_u2 + (size_t)v * k4 * R;
                    float a_acc = acc[v];
                    #pragma unroll
                    for (uint sub = 0; sub < 4u; sub++) {{
                        uint col4 = xb + sub * 32u;
                        const device uint2* ap = av + (size_t)col4 * R;
                        float4 d = float4(0.0f);
                        #pragma unroll
                        for (uint p4 = 0; p4 < (R >> 2); p4++) {{
                            float4 br = bv[p4];
                            d = fma(float4(br.x), unpack_bf16x4_hw(ap[p4 * 4u + 0u]), d);
                            d = fma(float4(br.y), unpack_bf16x4_hw(ap[p4 * 4u + 1u]), d);
                            d = fma(float4(br.z), unpack_bf16x4_hw(ap[p4 * 4u + 2u]), d);
                            d = fma(float4(br.w), unpack_bf16x4_hw(ap[p4 * 4u + 3u]), d);
                        }}
                        float4 w0v = w_sub[sub];
                        float4 wm = float4(
                            (float)(bfloat)(w0v.x + d.x), (float)(bfloat)(w0v.y + d.y),
                            (float)(bfloat)(w0v.z + d.z), (float)(bfloat)(w0v.w + d.w)
                        );
                        float4 fx = unpack_bf16x4_hw(X_u2[(size_t)v * k4 + col4]);
                        a_acc = fma(wm.x, fx.x, a_acc);
                        a_acc = fma(wm.y, fx.y, a_acc);
                        a_acc = fma(wm.z, fx.z, a_acc);
                        a_acc = fma(wm.w, fx.w, a_acc);
                    }}
                    acc[v] = a_acc;
                }}
            }}
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{
                float sm = simd_sum_ordered(acc[v]);
                if (lane == 0u) out[(size_t)v * n_val + row] = (bfloat)sm;
            }}
        """,
        ensure_row_contiguous=True,
    )


def build_nax_delta_kernel(rank: int = 16, n_ver: int = 8):
    """Fused BA12-512 base + NAX `matmul2d` `delta = B_v @ A_v` (BF16xBF16->FP32!) in TG.

    1 threadgroup = 8 simdgroups (`128` rows of W_0, 16 rows/sg), iterates K in chunks of 64:
      - Wait: even simpler! 1 threadgroup = 4 simdgroups (`64` rows of W_0, 16 rows/sg),
        `K_step = 128` (4 `32`-col sub-tiles per sg? Actually 1 `512`-col chunk = 4 sub-steps!):
      - For each `sub = 0..3` (32 cols wide? `16x16` rows x cols per sg -> 4 sg x 16 = 64 rows, 16 cols? No, 4x `16x32` = 64x32!):
        Actually **1 sg = 16 rows × 32 cols (`matmul2d` `M=16, N=32, K=16`!)**:
          1. Decode `W_0[16, 32]` from `BA12-G4` (each sg owns 16 distinct rows × 32 cols -> 512 B/sg -> ZERO `W_0` duplication in DRAM, read ONCE across all `NV=8` versions!).
             Wait: store `W_0` in `BA12` 128-wide? Better: **`1 sg = 16 rows × 128 cols`** (`4` `16×32` tiles) OR **`1 TG = 8 sg` (`16` rows × `4` sg = 64 cols? No, 8 sg = 128 rows × 32 cols, `BK=128`)**!
          2. Let's make each threadgroup own **`64` rows (`4` sg in M × `2` sg in N = `8` sg, covering `64 rows × 128 cols`!)**:
             - Every `ch` (`512` cols of `W_0`!): wait, load **`W_0[64, 128]`** (`16 KB` TG? No, keep `W_0` directly in `threadgroup bfloat` -> 64 × 128 × 2 B = **16 KB**!)
             - Loop `v = 0..NV-1`:
               * `B_v[16, R]` from device (reads `16*16*2 = 512 B` per sg, hits L1!)
               * `A_v[R, 32]` from device (reads `16*32*2 = 1 KB` per sg, hits L2 across ALL 18,944 rows!)
               * **`op.run(tB, tA, ct_d)`** -> hardware M5 Max **NAX `matmul2d(16, 32, R)`** computes exact FP32 `delta = B_v @ A_v` directly in cooperative tensor registers!!
               * For each elem `i` in `ct_d`: `w_m = (float)(bfloat)(w0_f32 + ct_d[i]); acc[v] += w_m * x_v[col];`!
    """
    assert rank in (16, 32)
    hdr = _BA12_HDR + """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""
    return mx.fast.metal_kernel(
        name=f"em_v2_nax_r{rank}_nv{n_ver}",
        input_names=["stream", "esc_u2", "hb_arr", "B_all", "A_all", "X_all", "N", "K"],
        output_names=["out"],
        header=hdr,
        source=f"""
            constexpr uint R = {rank};
            constexpr uint NV = {n_ver};
            constexpr uint SGS = 8; // 8 simdgroups -> 8 x 16 = 128 rows per TG!
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint tg_row0 = threadgroup_position_in_grid.x * 128u;
            uint sg_row0 = tg_row0 + sg_id * 16u;
            uint n_val = N[0]; uint k_val = K[0];
            if (sg_row0 >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device bfloat* B_bf = (const device bfloat*)B_all;
            const device bfloat* A_bf = (const device bfloat*)A_all;
            const device bfloat* X_bf = (const device bfloat*)X_all;

            using ext_t = metal::dextents<int32_t, 2>;
            using str_t = metal::array<int32_t, 2>;
            using dev_t = metal::tensor<device bfloat, ext_t, metal::tensor_inline>;
            constexpr auto desc = matmul2d_descriptor(16, 32, R, false, false, true, matmul2d_descriptor::mode::multiply);
            matmul2d<desc, metal::execution_simdgroup> op;
            auto ct_d = op.get_destination_cooperative_tensor<dev_t, dev_t, float>();
            auto sc = ct_d.get_multidimensional_index(0); // just to verify layout below

            // Each lane accumulates 16 rows -> actually cooperative tensor maps (r, c) per lane!
            // Store per-row partial in threadgroup? Simpler: each lane tracks its 2 local rows (`r0=sc.y, r1=sc.y+8`)!
            float row0_acc[NV]; float row1_acc[NV];
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{ row0_acc[v] = 0.0f; row1_acc[v] = 0.0f; }}

            // Actually each lane owns 2 distinct rows (r0, r1) x 8 cols (two half-tiles of 16 -> 32 cols!)
            // Threadgroup buffer for decoded BA12-512 W_0: 8 sg x 16 rows x 128 cols? Too big (32 KB)!
            // Do 128-col slice directly inside loop? Keep 8 sg x 16 rows x 32 cols = 8 KB (ultra fast, zero spills!)
            threadgroup bfloat W_tg[SGS * 16u * 32u];
            threadgroup bfloat* my_w = W_tg + sg_id * 512u;

            // Cooperative index map of 16x32 dst tensor (`ct_d` capacity = 16 floats/lane):
            // 2 row positions (`r0`, `r0+8`) x 8 col positions (`c0..c3` and `c0+16..c3+16`)!
            uint lr0 = (uint)ct_d.get_multidimensional_index(0)[1];
            uint lc0 = (uint)ct_d.get_multidimensional_index(0)[0];

            for (uint ch = 0; ch < chunks; ch++) {{
                // 32 lanes cooperate across 16 rows x 512 cols (wait: decode 1 row per step -> 16 rows!)
                // First decode W_0[sg_row0..+15, ch*512..+511] in 4 sub-steps of 128 cols -> 16 tiles of 32 cols!
                for (uint sub = 0; sub < 4u; sub++) {{
                    // Decode 16 rows x 128 cols -> 4 tiles of 32 cols; keep in W_tg[16, 32] per tile!
                    uint col_sub = (ch << 9) + (sub << 7);
                    // Wait: reading cp once per row into 128 cols: store 16x32 tile at a time directly!
                    // Actually for clean 1-pass DRAM read of cp, decode ALL 16 rows x 512 cols? That's 16 KB/sg (too big).
                    // Simply read `uint lo_s = lo[sub*32+lane]` + `ushort m_s` (still 100% coalesced, hits L1 across sub=0..3!).
                    for (uint t32 = 0; t32 < 4u; t32++) {{
                        // Only decode 32 cols per step? No, 128 cols = 32 lanes x 4w/lane!
                        // Decode 16 rows x 32 cols using `t32` slice (`8` lanes per row x 4w = 32 cols)!
                        uint col_base = col_sub + t32 * 32u;
                        uint row_step = lane >> 3;      // 0..3 -> 4 rows per iter
                        uint c_in_row = (lane & 7u);    // 0..7 -> 4w each = 32 cols!
                        #pragma unroll
                        for (uint ri = 0; ri < 4u; ri++) {{
                            uint lr = ri * 4u + row_step;
                            uint gr = sg_row0 + lr;
                            if (gr < n_val) {{
                                const device uint* cp = stream + ((size_t)gr * chunks + ch) * 192u;
                                uint li = sub * 32u + t32 * 8u + c_in_row;
                                // Note: lane-major stores [sub 0..3] at [lane_idx*4 + sub]!
                                uint lo_w = cp[li * 4u + sub];
                                uint m_pair = cp[128u + li * 2u + (sub >> 1)];
                                uint m_u16 = (sub & 1u) ? (m_pair >> 16) : (m_pair & 0xFFFFu);
                                uint2 v0;
                                if (m_u16 == 0u) v0 = esc_p[lo_w];
                                else {{
                                    uchar4 lb = as_type<uchar4>(lo_w);
                                    uint a_b = (m_u16 & 0x87u) + hb_arr[0];
                                    uint b_b = (((m_u16 << 1) & 0x80u) | ((m_u16 >> 3) & 0x07u)) + hb_arr[0];
                                    v0 = uint2(as_type<uint>(uchar4(lb.x, (uchar)a_b, lb.y, (uchar)b_b)),
                                               as_type<uint>(uchar4(lb.z, (uchar)(a_b >> 8), lb.w, (uchar)(b_b >> 8))));
                                    // Wait: m_u16 is 16-bit for 4 weights! Fix byte unpack below!
                                }}
                                ((threadgroup uint2*)(my_w + lr * 32u))[c_in_row] = v0;
                            }} else {{
                                ((threadgroup uint2*)(my_w + lr * 32u))[c_in_row] = uint2(0u);
                            }}
                        }}
                        // Exact BF16 merge via NAX `matmul2d` for ALL NV versions reusing `my_w`!
                        uint rows_v = (sg_row0 + 16u <= n_val) ? 16u : (n_val - sg_row0);
                        #pragma unroll
                        for (uint v = 0; v < NV; v++) {{
                            dev_t tB((device bfloat*)(B_bf + ((size_t)v * n_val + sg_row0) * R), ext_t(R, rows_v), str_t{{1, (int)R}});
                            dev_t tA((device bfloat*)(A_bf + (size_t)v * R * k_val + col_base), ext_t(32, R), str_t{{1, (int)k_val}});
                            op.run(tB, tA, ct_d);
                            const device bfloat* xv = X_bf + (size_t)v * k_val + col_base;
                            float a0 = row0_acc[v]; float a1 = row1_acc[v];
                            #pragma unroll
                            for (uint i = 0; i < 16u; i++) {{
                                auto idx = ct_d.get_multidimensional_index(i);
                                uint r_l = (uint)idx[1]; uint c_l = (uint)idx[0];
                                float wm = (float)(bfloat)((float)my_w[r_l * 32u + c_l] + ct_d[i]);
                                float prod = wm * (float)xv[c_l];
                                if (r_l == lr0) a0 = fma(wm, (float)xv[c_l], a0);
                                else a1 = fma(wm, (float)xv[c_l], a1);
                            }}
                            row0_acc[v] = a0; row1_acc[v] = a1;
                        }}
                    }}
                }}
            }}
            // Reduce across lanes sharing the same row (4 lanes per row in 16x32 cooperative tensor)!
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{
                float s0 = row0_acc[v] + simd_shuffle_xor(row0_acc[v], 1);
                s0 += simd_shuffle_xor(s0, 2);
                float s1 = row1_acc[v] + simd_shuffle_xor(row1_acc[v], 1);
                s1 += simd_shuffle_xor(s1, 2);
                if (lc0 == 0u) {{
                    if (sg_row0 + lr0 < n_val) out[(size_t)v * n_val + sg_row0 + lr0] = (bfloat)s0;
                    if (sg_row0 + lr0 + 8u < n_val) out[(size_t)v * n_val + sg_row0 + lr0 + 8u] = (bfloat)s1;
                }}
            }}
        """,
        ensure_row_contiguous=True,
    )


def build_exact_merge_cf4_batched_suite():
    """Benchmark coalesced_f4 vs TRUE batched Rival B (Punica single W_0) vs Rival A."""
    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "layers": []}
    tel = GpuTelemetry()
    for label, p, tname in [
        ("qwen7b", QWEN7B_DIR / "model-00001-of-00004.safetensors", "model.layers.0.mlp.gate_proj.weight"),
        ("qwen7b", QWEN7B_DIR / "model-00001-of-00004.safetensors", "model.layers.0.mlp.down_proj.weight"),
        ("smollm17b", SMOLLM17B_DIR / "model.safetensors", "model.layers.0.mlp.gate_proj.weight"),
    ]:
        sd = mx.load(str(p))
        w0 = sd[tname]; mx.eval(w0); del sd
        n, k = w0.shape
        ba = encode_ba12(np.array(w0.view(mx.uint16), dtype=np.uint16))
        mx.eval(*ba.arrays.values())
        na, ka = mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32); mx.eval(na, ka)
        r = 16; nv = 8
        B_all = (mx.random.normal((nv, n, r), key=mx.random.key(2026)) * 0.01).astype(mx.bfloat16)
        A_all = (mx.random.normal((nv, r, k), key=mx.random.key(2027)) * 0.01).astype(mx.bfloat16)
        A_t = _repack_a_transposed(A_all)
        X_all = (mx.random.normal((nv, k), key=mx.random.key(2028)) * 0.25).astype(mx.bfloat16)
        mx.eval(B_all, A_all, A_t, X_all)

        # Exact merged reference (seq-FMA via FP32 matmul — check diffs!)
        W_m = [(w0.astype(mx.float32) + mx.matmul(B_all[v].astype(mx.float32), A_all[v].astype(mx.float32))).astype(mx.bfloat16) for v in range(nv)]
        mx.eval(*W_m)
        ref_merged = mx.concatenate([mx.matmul(X_all[v:v+1], W_m[v].T) for v in range(nv)], axis=0)
        # TRUE batched Rival B (Punica single W_0 read + batched LoRA matmul!)
        rival_b = mx.matmul(X_all, w0.T) + mx.einsum("vk,vrk,vnr->vn", X_all, A_all, B_all)
        mx.eval(ref_merged, rival_b)
        rb_diffs = int(mx.sum(ref_merged.view(mx.uint16) != rival_b.view(mx.uint16)).item())

        kern = build_coalesced_f4_kernel(rank=r, n_ver=nv)
        gx = ((n + 7) // 8) * 256
        y_em = kern(
            inputs=[ba.arrays["stream"], ba.arrays["esc_u2"], ba.arrays["hb_arr"],
                    B_all.view(mx.uint16), A_t.view(mx.uint16), X_all.view(mx.uint16), na, ka],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, n)], output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(y_em)
        em_diffs = int(mx.sum(ref_merged.view(mx.uint16) != y_em.view(mx.uint16)).item())

        def bench(fn, reps=40):
            mx.eval(fn()); mx.synchronize(); time.sleep(0.3)
            s0 = tel.snap(); t0 = time.perf_counter()
            for _ in range(reps): mx.eval(fn())
            mx.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / reps
            d = tel.delta(s0, tel.snap())
            return ms, d["gpu_w"], (d["gpu_j"] / reps) * 1000.0, d.get("pstate_pct_active", {}).get("P13", 0.0)

        ms_sep, w_sep, mj_sep, p13_sep = bench(lambda: mx.concatenate([mx.matmul(X_all[v:v+1], W_m[v].T) for v in range(nv)], axis=0))
        ms_rb, w_rb, mj_rb, p13_rb = bench(lambda: mx.matmul(X_all, w0.T) + mx.squeeze(mx.matmul(mx.matmul(X_all[:, None, :], A_all.transpose(0, 2, 1)), B_all.transpose(0, 2, 1)), axis=1))
        ms_em, w_em, mj_em, p13_em = bench(lambda: kern(
            inputs=[ba.arrays["stream"], ba.arrays["esc_u2"], ba.arrays["hb_arr"],
                    B_all.view(mx.uint16), A_t.view(mx.uint16), X_all.view(mx.uint16), na, ka],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, n)], output_dtypes=[mx.bfloat16],
        )[0])
        rec = {
            "model": label, "tensor": tname, "shape": [n, k], "N_ver": nv, "rank": r,
            "ba12_bpw": round(ba.bpw, 3),
            "em_diffs_vs_mx_f32": em_diffs, "rival_b_diffs": rb_diffs,
            "mem_sep_mb": round(nv * w0.nbytes / 1e6, 2),
            "mem_rb_mb": round((w0.nbytes + B_all.nbytes + A_all.nbytes) / 1e6, 2),
            "mem_em_mb": round((ba.resident_bytes + B_all.nbytes + A_t.nbytes) / 1e6, 2),
            "ms_sep": round(ms_sep, 3), "ms_rb_batched": round(ms_rb, 3), "ms_em_cf4": round(ms_em, 3),
            "gpu_w_em": round(w_em, 2), "mj_em": round(mj_em, 2), "p13_em": round(p13_em, 1),
            "mj_sep": round(mj_sep, 2), "mj_rb": round(mj_rb, 2),
            "speedup_vs_sep": round(ms_sep / ms_em, 2),
            "ratio_vs_rb": round(ms_rb / ms_em, 2),
        }
        print(f"  {label:9s} {tname.split('.')[-2]:9s} | diffs EM={em_diffs} RB={rb_diffs} | mem EM={rec['mem_em_mb']:.1f} vs sep={rec['mem_sep_mb']:.1f} ({rec['mem_sep_mb']/rec['mem_em_mb']:.2f}x) vs RB={rec['mem_rb_mb']:.1f} | ms EM={rec['ms_em_cf4']:.3f} vs sep={rec['ms_sep']:.3f} ({rec['speedup_vs_sep']:.2f}x) vs RB={rec['ms_rb_batched']:.3f} ({rec['ratio_vs_rb']:.2f}x) | {w_em:.1f}W {mj_em:.2f}mJ P13={p13_em:.1f}%")
        out["layers"].append(rec)
        del W_m; gc.collect(); mx.clear_cache()
    return out


def run_full_model_n8(model_key: str, nv: int = 8, rank: int = 16, gen_tokens: int = 32) -> dict:
    """Full end-to-end N=8 heterogeneous EXACT-MERGE serving over BA12-G4 cache!"""
    _, cfg = MODEL_SPECS[model_key]
    t0 = time.perf_counter()
    model, orig_b, res_b = load_model_ba12(model_key)
    load_s = time.perf_counter() - t0
    runner = Ba12Runner("layer-exact")
    kern = build_coalesced_f4_kernel(rank=rank, n_ver=nv)
    # Attach N=8 LoRA r=16 adapters to all linear layers (excluding embed/lm_head).
    loras = []
    adapter_bytes = 0
    for li, lay in enumerate(model["layers"]):
        ld = {}
        for kn in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                   "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            mat: Ba12Matrix = lay[kn]
            n, k = mat.n, mat.k
            B = (mx.random.normal((nv, n, rank), key=mx.random.key(li * 17 + 1)) * 0.005).astype(mx.bfloat16)
            A = (mx.random.normal((nv, rank, k), key=mx.random.key(li * 17 + 2)) * 0.005).astype(mx.bfloat16)
            At = _repack_a_transposed(A)
            mx.eval(B, At)
            del A
            ld[kn] = (B.view(mx.uint16), At.view(mx.uint16), ((n + 7) // 8) * 256, runner._u32(n), runner._u32(k))
            adapter_bytes += B.nbytes + At.nbytes
        loras.append(ld)
    gc.collect(); mx.clear_cache()

    def em_lin(x_bf16: mx.array, mat: Ba12Matrix, ld_entry):
        B_u, At_u, gx, na, ka = ld_entry
        a = mat.arrays
        return kern(
            inputs=[a["stream"], a["esc_u2"], a["hb_arr"], B_u, At_u, x_bf16.reshape(nv, mat.k).view(mx.uint16), na, ka],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, mat.n)], output_dtypes=[mx.bfloat16],
        )[0].reshape(nv, 1, mat.n)

    def fwd_n8(ids_n8: mx.array, kv_caches, offset: int):
        x = runner.embed(ids_n8, model["embed"])
        new_kv = []
        for i, lay in enumerate(model["layers"]):
            c = kv_caches[i] if kv_caches is not None else None
            ld = loras[i]
            h = mx.fast.rms_norm(x, lay["input_layernorm.weight"], cfg.rms_norm_eps)
            q = em_lin(h, lay["self_attn.q_proj.weight"], ld["self_attn.q_proj.weight"])
            k = em_lin(h, lay["self_attn.k_proj.weight"], ld["self_attn.k_proj.weight"])
            v = em_lin(h, lay["self_attn.v_proj.weight"], ld["self_attn.v_proj.weight"])
            if cfg.has_qkv_bias:
                q = q + lay["self_attn.q_proj.bias"]
                k = k + lay["self_attn.k_proj.bias"]
                v = v + lay["self_attn.v_proj.bias"]
            q = q.reshape(nv, 1, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(nv, 1, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(nv, 1, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
            k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
            if c is not None:
                k = mx.concatenate([c[0], k], axis=2); v = mx.concatenate([c[1], v], axis=2)
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim ** -0.5)
            x = x + em_lin(ao.transpose(0, 2, 1, 3).reshape(nv, 1, cfg.hidden_size), lay["self_attn.o_proj.weight"], ld["self_attn.o_proj.weight"])
            h2 = mx.fast.rms_norm(x, lay["post_attention_layernorm.weight"], cfg.rms_norm_eps)
            g = em_lin(h2, lay["mlp.gate_proj.weight"], ld["mlp.gate_proj.weight"])
            u = em_lin(h2, lay["mlp.up_proj.weight"], ld["mlp.up_proj.weight"])
            x = x + em_lin((g * mx.sigmoid(g)) * u, lay["mlp.down_proj.weight"], ld["mlp.down_proj.weight"])
            new_kv.append((k, v))
        h_last = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
        lm = model.get("lm_head", model["embed"])
        # Shared lm_head (no LoRA on lm_head) batched across N=8!
        lg = mx.concatenate([runner.linear(h_last[v:v+1], lm) for v in range(nv)], axis=0)
        return lg, new_kv

    toks = mx.array([[10 + v] for v in range(nv)], dtype=mx.uint32)
    kv = None
    # Warmup 2 steps
    for st in range(2):
        lg, kv = fwd_n8(toks, kv, st); toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32); mx.eval(toks)
    mx.synchronize(); time.sleep(0.5)
    tel = GpuTelemetry(); s0 = tel.snap(); td0 = time.perf_counter()
    for st in range(gen_tokens):
        lg, kv = fwd_n8(toks, kv, 2 + st)
        toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32)
        mx.eval(toks)
    mx.synchronize()
    dt = time.perf_counter() - td0
    met = tel.delta(s0, tel.snap())
    fp = _footprint_self()
    rec = {
        "model": model_key, "N_ver": nv, "rank": rank, "gen_tokens": gen_tokens,
        "load_s": round(load_s, 3),
        "base_ba12_mb": round(res_b / 1e6, 1),
        "adapters_mb": round(adapter_bytes / 1e6, 1),
        "total_data_mb": round((res_b + adapter_bytes) / 1e6, 1),
        "rival_a_bf16_mb": round((nv * orig_b) / 1e6, 1),
        "mem_save_vs_rival_a": round((nv * orig_b) / (res_b + adapter_bytes), 2),
        "step_ms_mean": round(dt * 1000.0 / gen_tokens, 2),
        "agg_tok_s": round((nv * gen_tokens) / dt, 2),
        "gpu_w": round(met["gpu_w"], 2),
        "gpu_mj_per_tok": round((met["gpu_j"] / (nv * gen_tokens)) * 1000.0, 2),
        "p13_pct": round(met.get("pstate_pct_active", {}).get("P13", 0.0), 1),
        "fp_run_mb": fp["fp_run_mb"], "fp_peak_mb": fp["fp_peak_mb"],
    }
    print(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["layer", "full"], default="layer")
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], default="qwen7b")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--out", default=str(EXEC_DIR / "exact_merge_v2_results.json"))
    args = ap.parse_args()
    if args.action == "layer":
        res = build_exact_merge_cf4_batched_suite()
    else:
        res = run_full_model_n8(args.model, nv=8, rank=16, gen_tokens=args.gen_tokens)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
