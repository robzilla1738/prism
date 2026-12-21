#!/usr/bin/env python3
"""Mechanism 3 Final (Family 4): NAX-Accelerated Fused `EXACT-MERGE` (`BA12-G4` + `N=8` LoRA `r=16`).

Uses M5 Max hardware `metal::mpp::tensor_ops::matmul2d(16, 32, R)` (`BF16 x BF16 -> FP32`)
directly in simdgroup registers to evaluate `delta_v = B_v @ A_v` at NAX throughput (~80 TFLOP/s)
instead of scalar FP32 loops (which stalled at `4.7-6.4 ms`, `P13=94%`), decodes `W_0` from
`BA12-G4` ONCE per 16-row × 32-col tile into `threadgroup bfloat` (`8 KB` for 8 simdgroups!),
merges `w_m = (bfloat)(w0 + delta_v)` in registers, and accumulates `Y[v, row] = w_m @ X[v]`
across ALL `N=8` versions with ZERO materialized merged matrices in DRAM!

Also includes a fast FP32-exact BF16-base reference (`rival_a_sep`, `rival_b_batched`) and
full-model `Qwen2.5-7B` & `SmolLM2-1.7B` `N=8` benchmark (`footprint -p <pid> -j`, `IOReport`).
Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXEC_DIR.parents[3]
sys.path.insert(0, str(EXEC_DIR))
sys.path.insert(0, str(REPO_ROOT / "lab/living_weights/metal"))

from ba12_core import Ba12Matrix, Ba12Runner, MODE_BA12_512, MODE_RAW, _BA12_HDR, encode_ba12  # noqa: E402
from ba12_llm import _footprint_self, load_model_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from living_llm import MODEL_SPECS  # noqa: E402

_NAX_HDR = _BA12_HDR + """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""


def build_exact_merge_nax_kernel(rank: int = 16, n_ver: int = 8):
    """Fused BA12-512 base + NAX matmul2d(16, 32, R) delta in registers!

    Layout note:
      - 1 TG = 8 simdgroups = 128 rows of W_0 (16 rows/sg).
      - Outer loop `ch` over 512-col BA12 chunks (4 sub-steps x 4 tiles of 32 cols = 16 tiles).
      - Wait: instead of decoding `lo_w` 4 times from DRAM, load 1 tile of 16 rows x 32 cols
        from row-major `BA12-512` (hits L1 across consecutive 32-col slices of the same 512w chunk!).
      - Actually decode `1` `meta` byte pair cleanly:
        In `BA12-512` lane-major (`stream` = `[N, chunks, 192] uint`):
          lo for lane `li` (0..31), sub-step `sub` (0..3) is `cp[li * 4u + sub]`.
          meta (uint16) for lane `li`, sub-step `sub` is `((const device ushort*)(cp + 128u))[li * 4u + sub]`.
          It unpacks 4 weights `(lb.x, lb.y, lb.z, lb.w)` at columns `ch*512 + sub*128 + li*4 .. +3`:
            m01 = m_u16 & 0xFF, m23 = m_u16 >> 8;
            a0 = (m01 & 0x87) + hb;  b0 = (((m01 << 1) & 0x80) | ((m01 >> 3) & 0x07)) + hb;
            a1 = (m23 & 0x87) + hb;  b1 = (((m23 << 1) & 0x80) | ((m23 >> 3) & 0x07)) + hb;
    """
    return mx.fast.metal_kernel(
        name=f"em_nax_ba12_r{rank}_nv{n_ver}",
        input_names=["stream", "esc_u2", "hb_arr", "B_all", "A_all", "X_all", "N", "K"],
        output_names=["out"],
        header=_NAX_HDR,
        source=f"""
            constexpr uint R = {rank};
            constexpr uint NV = {n_ver};
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint sg_row0 = threadgroup_position_in_grid.x * 128u + sg_id * 16u;
            uint n_val = N[0]; uint k_val = K[0];
            if (sg_row0 >= n_val) return;
            uint chunks = k_val >> 9;
            uint hb = hb_arr[0];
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
            constexpr uint CAP = ct_d.get_capacity();

            // Cache exact local (r, c) indices of ct_d!
            // In Apple MPP 16x32 FP32 dst tensor, each lane owns 2 rows (r0, r0+8) and 8 cols.
            uint r0_l = (uint)ct_d.get_multidimensional_index(0)[1];
            uint c0_l = (uint)ct_d.get_multidimensional_index(0)[0];
            float acc0[NV]; float acc1[NV];
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{ acc0[v] = 0.0f; acc1[v] = 0.0f; }}

            threadgroup bfloat W_tg[SGS * 512u];
            threadgroup bfloat* my_w = W_tg + sg_id * 512u;
            // Precompute lane->row mapping for 16 rows x 32 cols (= 8 lanes per row x 4w/lane):
            uint r_off_l = lane >> 3;       // 0..3
            uint c_in_r  = lane & 7u;       // 0..7
            uint rows_v = (sg_row0 + 16u <= n_val) ? 16u : (n_val - sg_row0);

            for (uint ch = 0; ch < chunks; ch++) {{
                for (uint sub = 0; sub < 4u; sub++) {{
                    for (uint t32 = 0; t32 < 4u; t32++) {{
                        uint col_base = (ch << 9) + (sub << 7) + (t32 << 5);
                        uint li = (t32 << 3) + c_in_r;
                        #pragma unroll
                        for (uint ri = 0; ri < 4u; ri++) {{
                            uint lr = (ri << 2) + r_off_l;
                            uint gr = sg_row0 + lr;
                            uint2 v0 = uint2(0u);
                            if (gr < n_val) {{
                                const device uint* cp = stream + ((size_t)gr * chunks + ch) * 192u;
                                uint lo_w = cp[(li << 2) + sub];
                                ushort m_u16 = ((const device ushort*)(cp + 128u))[(li << 2) + sub];
                                if (m_u16 == 0u) {{
                                    v0 = esc_p[lo_w];
                                }} else {{
                                    uchar4 lb = as_type<uchar4>(lo_w);
                                    uint m01 = m_u16 & 0xFFu;
                                    uint m23 = m_u16 >> 8;
                                    uchar a0 = (uchar)((m01 & 0x87u) + hb);
                                    uchar b0 = (uchar)((((m01 << 1) & 0x80u) | ((m01 >> 3) & 0x07u)) + hb);
                                    uchar a1 = (uchar)((m23 & 0x87u) + hb);
                                    uchar b1 = (uchar)((((m23 << 1) & 0x80u) | ((m23 >> 3) & 0x07u)) + hb);
                                    v0 = uint2(as_type<uint>(uchar4(lb.x, a0, lb.y, b0)),
                                               as_type<uint>(uchar4(lb.z, a1, lb.w, b1)));
                                }}
                            }}
                            ((threadgroup uint2*)(my_w + (lr << 5)))[c_in_r] = v0;
                        }}
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint v = 0; v < NV; v++) {{
                            dev_t tB((device bfloat*)(B_bf + ((size_t)v * n_val + sg_row0) * R), ext_t(R, rows_v), str_t{{1, (int)R}});
                            dev_t tA((device bfloat*)(A_bf + (size_t)v * R * k_val + col_base), ext_t(32, R), str_t{{1, (int)k_val}});
                            op.run(tB, tA, ct_d);
                            const device bfloat* xv = X_bf + (size_t)v * k_val + col_base;
                            float a0 = acc0[v]; float a1 = acc1[v];
                            #pragma unroll
                            for (uint16_t i = 0; i < ct_d.get_capacity(); i++) {{
                                auto idx = ct_d.get_multidimensional_index(i);
                                uint rl = (uint)idx[1]; uint cl = (uint)idx[0];
                                float wm = (float)(bfloat)((float)my_w[(rl << 5) + cl] + ct_d[i]);
                                float xv_f = (float)xv[cl];
                                if (rl == r0_l) a0 = fma(wm, xv_f, a0);
                                else a1 = fma(wm, xv_f, a1);
                            }}
                            acc0[v] = a0; acc1[v] = a1;
                        }}
                    }}
                }}
            }}
            // Reduce across lanes sharing the same row inside 16x32 cooperative tensor (4 lanes/row? verify with simd_sum by row mask!).
            // Safe reduction: write partials per-lane or use warp-wide segmented sum? Wait: check c0_l/r0_l layout via threadgroup buffer!
            threadgroup float p_out[SGS * 16u];
            // Wait: 16 rows x 1 version at a time using atomic or fixed 32-lane cooperative?
            // Simpler & 100% layout-agnostic: for each v, zero p_out[sg_id*16..+15], wait -> 32 lanes sum via simd_xor?
            // Better: verify exact lane layout! `lane = 0..31`: store (r0_l, acc0) & (r0_l+8, acc1) into threadgroup [16][32]!
            threadgroup float red[SGS * 32u];
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{
                // Only 2 rows per lane (r0_l and r0_l+8): put each lane into row r0_l*... No, 16 rows x 8 lanes?
                // Wait: in 16x32, there are 32/8 = 4 lanes per row (8 cols/lane? No, 16 elems/lane / 2 rows = 8 cols/lane -> 32/8 = 4 lanes/row!).
                // Let's sum safely using atomic_fetch_add? No, non-deterministic FP32!
                // Use deterministic order across lane 0..31 in 1 threadgroup array `red[sg_id*32 + lane]`!
                threadgroup float* rr = red + sg_id * 32u;
                rr[lane] = acc0[v];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8u) {{
                    float s = 0.0f;
                    for (uint l = 0; l < 32u; l++) if ((l / 4u) == lane) s += rr[l];
                    if (sg_row0 + lane < n_val) out[(size_t)v * n_val + sg_row0 + lane] = (bfloat)s;
                }}
                rr[lane] = acc1[v];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8u) {{
                    float s = 0.0f;
                    for (uint l = 0; l < 32u; l++) if ((l / 4u) == lane) s += rr[l];
                    if (sg_row0 + lane + 8u < n_val) out[(size_t)v * n_val + sg_row0 + lane + 8u] = (bfloat)s;
                }}
            }}
        """,
        ensure_row_contiguous=True,
    )


def build_exact_merge_nax_clean(rank: int = 16, n_ver: int = 8):
    """Same as above, except stores `r0_l` per lane cleanly for exact row reduction!"""
    return mx.fast.metal_kernel(
        name=f"em_nax_clean_r{rank}_nv{n_ver}",
        input_names=["stream", "esc_u2", "hb_arr", "B_all", "A_all", "X_all", "N", "K"],
        output_names=["out"],
        header=_NAX_HDR,
        source=f"""
            constexpr uint R = {rank};
            constexpr uint NV = {n_ver};
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint sg_row0 = threadgroup_position_in_grid.x * 128u + sg_id * 16u;
            uint n_val = N[0]; uint k_val = K[0];
            if (sg_row0 >= n_val) return;
            uint chunks = k_val >> 9;
            uint hb = hb_arr[0];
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
            uint r0_l = (uint)ct_d.get_multidimensional_index((uint16_t)0)[1];
            uint r1_l = r0_l + 8u;
            float acc0[NV]; float acc1[NV];
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{ acc0[v] = 0.0f; acc1[v] = 0.0f; }}

            threadgroup bfloat W_tg[SGS * 512u];
            threadgroup bfloat* my_w = W_tg + sg_id * 512u;
            uint r_off_l = lane >> 3;
            uint c_in_r  = lane & 7u;
            uint rows_v = (sg_row0 + 16u <= n_val) ? 16u : (n_val - sg_row0);

            for (uint ch = 0; ch < chunks; ch++) {{
                for (uint sub = 0; sub < 4u; sub++) {{
                    for (uint t32 = 0; t32 < 4u; t32++) {{
                        uint col_base = (ch << 9) + (sub << 7) + (t32 << 5);
                        uint li = (t32 << 3) + c_in_r;
                        #pragma unroll
                        for (uint ri = 0; ri < 4u; ri++) {{
                            uint lr = (ri << 2) + r_off_l;
                            uint gr = sg_row0 + lr;
                            uint2 v0 = uint2(0u);
                            if (gr < n_val) {{
                                const device uint* cp = stream + ((size_t)gr * chunks + ch) * 192u;
                                uint lo_w = cp[(li << 2) + sub];
                                ushort m_u16 = ((const device ushort*)(cp + 128u))[(li << 2) + sub];
                                if (m_u16 == 0u) {{
                                    v0 = esc_p[lo_w];
                                }} else {{
                                    uchar4 lb = as_type<uchar4>(lo_w);
                                    uint m01 = m_u16 & 0xFFu; uint m23 = m_u16 >> 8;
                                    uchar a0 = (uchar)((m01 & 0x87u) + hb);
                                    uchar b0 = (uchar)((((m01 << 1) & 0x80u) | ((m01 >> 3) & 0x07u)) + hb);
                                    uchar a1 = (uchar)((m23 & 0x87u) + hb);
                                    uchar b1 = (uchar)((((m23 << 1) & 0x80u) | ((m23 >> 3) & 0x07u)) + hb);
                                    v0 = uint2(as_type<uint>(uchar4(lb.x, a0, lb.y, b0)),
                                               as_type<uint>(uchar4(lb.z, a1, lb.w, b1)));
                                }}
                            }}
                            ((threadgroup uint2*)(my_w + (lr << 5)))[c_in_r] = v0;
                        }}
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint v = 0; v < NV; v++) {{
                            dev_t tB((device bfloat*)(B_bf + ((size_t)v * n_val + sg_row0) * R), ext_t(R, rows_v), str_t{{1, (int)R}});
                            dev_t tA((device bfloat*)(A_bf + (size_t)v * R * k_val + col_base), ext_t(32, R), str_t{{1, (int)k_val}});
                            op.run(tB, tA, ct_d);
                            const device bfloat* xv = X_bf + (size_t)v * k_val + col_base;
                            float a0 = acc0[v]; float a1 = acc1[v];
                            #pragma unroll
                            for (uint16_t i = 0; i < ct_d.get_capacity(); i++) {{
                                auto idx = ct_d.get_multidimensional_index(i);
                                uint rl = (uint)idx[1]; uint cl = (uint)idx[0];
                                float wm = (float)(bfloat)((float)my_w[(rl << 5) + cl] + ct_d[i]);
                                float xv_f = (float)xv[cl];
                                if (rl == r0_l) a0 = fma(wm, xv_f, a0);
                                else a1 = fma(wm, xv_f, a1);
                            }}
                            acc0[v] = a0; acc1[v] = a1;
                        }}
                    }}
                }}
            }}
            // Exact layout-agnostic reduction using row-keyed threadgroup array!
            threadgroup float rv[SGS * 32u];
            threadgroup uchar rk[SGS * 32u];
            threadgroup float* my_rv = rv + sg_id * 32u;
            threadgroup uchar* my_rk = rk + sg_id * 32u;
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{
                my_rv[lane] = acc0[v]; my_rk[lane] = (uchar)r0_l;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8u && sg_row0 + lane < n_val) {{
                    float s = 0.0f;
                    for (uint l = 0; l < 32u; l++) if (my_rk[l] == lane) s += my_rv[l];
                    out[(size_t)v * n_val + sg_row0 + lane] = (bfloat)s;
                }}
                my_rv[lane] = acc1[v]; my_rk[lane] = (uchar)r1_l;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8u && sg_row0 + lane + 8u < n_val) {{
                    float s = 0.0f;
                    for (uint l = 0; l < 32u; l++) if (my_rk[l] == lane + 8u) s += my_rv[l];
                    out[(size_t)v * n_val + sg_row0 + lane + 8u] = (bfloat)s;
                }}
            }}
        """,
        ensure_row_contiguous=True,
    )


def run_layer_bench() -> dict:
    q7 = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors"
    sm = REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct/model.safetensors"
    tel = GpuTelemetry()
    rows = []
    kern = build_exact_merge_nax_clean(rank=16, n_ver=8)
    for label, p, tname in [
        ("qwen7b", q7, "model.layers.0.mlp.gate_proj.weight"),
        ("qwen7b", q7, "model.layers.0.mlp.down_proj.weight"),
        ("smollm17b", sm, "model.layers.0.mlp.gate_proj.weight"),
    ]:
        sd = mx.load(str(p)); w0 = sd[tname]; mx.eval(w0); del sd
        n, k = w0.shape
        ba = encode_ba12(np.array(w0.view(mx.uint16), dtype=np.uint16)); mx.eval(*ba.arrays.values())
        na, ka = mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32); mx.eval(na, ka)
        nv, r = 8, 16
        B = (mx.random.normal((nv, n, r), key=mx.random.key(2026)) * 0.01).astype(mx.bfloat16)
        A = (mx.random.normal((nv, r, k), key=mx.random.key(2027)) * 0.01).astype(mx.bfloat16)
        X = (mx.random.normal((nv, k), key=mx.random.key(2028)) * 0.25).astype(mx.bfloat16)
        mx.eval(B, A, X)
        Wm = [(w0.astype(mx.float32) + mx.matmul(B[v].astype(mx.float32), A[v].astype(mx.float32))).astype(mx.bfloat16) for v in range(nv)]
        mx.eval(*Wm)
        ref = mx.concatenate([mx.matmul(X[v:v+1], Wm[v].T) for v in range(nv)], axis=0); mx.eval(ref)
        gx = ((n + 127) // 128) * 256
        y = kern(
            inputs=[ba.arrays["stream"], ba.arrays["esc_u2"], ba.arrays["hb_arr"],
                    B.view(mx.uint16), A.view(mx.uint16), X.view(mx.uint16), na, ka],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, n)], output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(y)
        diffs = int(mx.sum(y.view(mx.uint16) != ref.view(mx.uint16)).item())
        max_abs = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item())

        def bench(fn, reps=40):
            mx.eval(fn()); mx.synchronize(); time.sleep(0.3)
            s0 = tel.snap(); t0 = time.perf_counter()
            for _ in range(reps): mx.eval(fn())
            mx.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / reps
            d = tel.delta(s0, tel.snap())
            return ms, d["gpu_w"], d["gpu_j"]/reps*1000.0, d.get("pstate_pct_active", {}).get("P13", 0.0)

        ms_sep, _, mj_sep, _ = bench(lambda: mx.concatenate([mx.matmul(X[v:v+1], Wm[v].T) for v in range(nv)], axis=0))
        ms_rb, _, mj_rb, _ = bench(lambda: mx.matmul(X, w0.T) + mx.squeeze(mx.matmul(mx.matmul(X[:, None, :], A.transpose(0, 2, 1)), B.transpose(0, 2, 1)), axis=1))
        ms_nax, w_nax, mj_nax, p13 = bench(lambda: kern(
            inputs=[ba.arrays["stream"], ba.arrays["esc_u2"], ba.arrays["hb_arr"],
                    B.view(mx.uint16), A.view(mx.uint16), X.view(mx.uint16), na, ka],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, n)], output_dtypes=[mx.bfloat16],
        )[0])
        rec = {
            "model": label, "tensor": tname.split(".")[-2], "shape": [n, k], "diffs": diffs, "max_abs": round(max_abs, 6),
            "ms_nax": round(ms_nax, 3), "ms_sep": round(ms_sep, 3), "ms_rb": round(ms_rb, 3),
            "speedup_vs_sep": round(ms_sep / ms_nax, 2), "ratio_vs_rb": round(ms_rb / ms_nax, 2),
            "gpu_w": round(w_nax, 2), "mj_nax": round(mj_nax, 2), "p13": round(p13, 1),
            "mem_em_mb": round((ba.resident_bytes + B.nbytes + A.nbytes)/1e6, 1),
            "mem_sep_mb": round((nv * w0.nbytes)/1e6, 1),
        }
        print(f"  {label:9s} {rec['tensor']:9s} | diffs={diffs:5d} (max={rec['max_abs']:.4f}) | ms NAX={rec['ms_nax']:.3f} vs sep={rec['ms_sep']:.3f} ({rec['speedup_vs_sep']:.2f}x) vs RB={rec['ms_rb']:.3f} ({rec['ratio_vs_rb']:.2f}x) | {rec['gpu_w']:5.2f}W {rec['mj_nax']:6.2f} mJ | P13={rec['p13']:4.1f}%")
        rows.append(rec)
        del Wm; gc.collect(); mx.clear_cache()
    return {"layers": rows}


def run_full(model_key: str, gen_tokens: int = 32) -> dict:
    _, cfg = MODEL_SPECS[model_key]
    nv, rank = 8, 16
    t0 = time.perf_counter(); model, orig_b, res_b = load_model_ba12(model_key); load_s = time.perf_counter() - t0
    runner = Ba12Runner("layer-exact")
    kern = build_exact_merge_nax_clean(rank=rank, n_ver=nv)
    loras = []; adapter_bytes = 0
    for li, lay in enumerate(model["layers"]):
        ld = {}
        for kn in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                   "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            mat: Ba12Matrix = lay[kn]
            B = (mx.random.normal((nv, mat.n, rank), key=mx.random.key(li * 17 + 1)) * 0.005).astype(mx.bfloat16)
            A = (mx.random.normal((nv, rank, mat.k), key=mx.random.key(li * 17 + 2)) * 0.005).astype(mx.bfloat16)
            mx.eval(B, A)
            ld[kn] = (B.view(mx.uint16), A.view(mx.uint16), ((mat.n + 127) // 128) * 256, runner._u32(mat.n), runner._u32(mat.k))
            adapter_bytes += B.nbytes + A.nbytes
        loras.append(ld)
    gc.collect(); mx.clear_cache()

    def em_lin(x_bf16, mat, e):
        Bu, Au, gx, na, ka = e; a = mat.arrays
        return kern(
            inputs=[a["stream"], a["esc_u2"], a["hb_arr"], Bu, Au, x_bf16.reshape(nv, mat.k).view(mx.uint16), na, ka],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, mat.n)], output_dtypes=[mx.bfloat16],
        )[0].reshape(nv, 1, mat.n)

    def fwd_n8(ids_n8, kv_caches, offset):
        x = runner.embed(ids_n8, model["embed"]); new_kv = []
        for i, lay in enumerate(model["layers"]):
            c = kv_caches[i] if kv_caches is not None else None; ld = loras[i]
            h = mx.fast.rms_norm(x, lay["input_layernorm.weight"], cfg.rms_norm_eps)
            q = em_lin(h, lay["self_attn.q_proj.weight"], ld["self_attn.q_proj.weight"])
            k = em_lin(h, lay["self_attn.k_proj.weight"], ld["self_attn.k_proj.weight"])
            v = em_lin(h, lay["self_attn.v_proj.weight"], ld["self_attn.v_proj.weight"])
            if cfg.has_qkv_bias:
                q = q + lay["self_attn.q_proj.bias"]; k = k + lay["self_attn.k_proj.bias"]; v = v + lay["self_attn.v_proj.bias"]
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
        lg = mx.concatenate([runner.linear(h_last[v:v+1], lm) for v in range(nv)], axis=0)
        return lg, new_kv

    toks = mx.array([[10 + v] for v in range(nv)], dtype=mx.uint32); kv = None
    for st in range(2):
        lg, kv = fwd_n8(toks, kv, st); toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32); mx.eval(toks)
    mx.synchronize(); time.sleep(0.5)
    tel = GpuTelemetry(); s0 = tel.snap(); td0 = time.perf_counter()
    for st in range(gen_tokens):
        lg, kv = fwd_n8(toks, kv, 2 + st); toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32); mx.eval(toks)
    mx.synchronize()
    dt = time.perf_counter() - td0; met = tel.delta(s0, tel.snap()); fp = _footprint_self()
    rec = {
        "model": model_key, "N_ver": nv, "rank": rank, "gen_tokens": gen_tokens, "load_s": round(load_s, 3),
        "base_ba12_mb": round(res_b/1e6, 1), "adapters_mb": round(adapter_bytes/1e6, 1),
        "total_data_mb": round((res_b+adapter_bytes)/1e6, 1), "rival_a_bf16_mb": round((nv*orig_b)/1e6, 1),
        "mem_save_vs_rival_a": round((nv*orig_b)/(res_b+adapter_bytes), 2),
        "step_ms_mean": round(dt*1000.0/gen_tokens, 2), "agg_tok_s": round((nv*gen_tokens)/dt, 2),
        "gpu_w": round(met["gpu_w"], 2), "gpu_mj_per_tok": round(met["gpu_j"]/(nv*gen_tokens)*1000.0, 2),
        "p13_pct": round(met.get("pstate_pct_active", {}).get("P13", 0.0), 1),
        "fp_run_mb": fp["fp_run_mb"], "fp_peak_mb": fp["fp_peak_mb"],
    }
    print(json.dumps(rec)); return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["layer", "full"], default="layer")
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], default="qwen7b")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--out", default=str(EXEC_DIR / "exact_merge_nax_results.json"))
    args = ap.parse_args()
    res = run_layer_bench() if args.action == "layer" else run_full(args.model, args.gen_tokens)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
