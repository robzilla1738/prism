#!/usr/bin/env python3
"""Mechanism 3 (Family 4): Fused `EXACT-MERGE` Multi-Version Metal Kernel.

Reads ONE physical `BA12-G4 + (float)bfloat` compressed base matrix `W_0 [N, K]`
plus `N_ver` independently updated rank-`r` LoRA adapters `(B_v [N, r], A_v [r, K])`
(with `scale = alpha / r` folded or explicit scalar), reconstructs the exact
post-merge weight

    w_merged[v, i, col] = (bfloat)(w0_f32[i, col] + sum_{p=0..r-1} B[v,i,p] * A[v,p,col])
    (or BF16-rounded delta matching MLX `(W_0 + (B @ A).astype(bf16))`!)

directly IN REGISTERS — ZERO merged BF16 matrices in DRAM — and computes
concurrent heterogeneous batched inference `Y[v, i] = exact_L32_e4_fma(w_merged[v, i], X[v])`
across ALL `N_ver` versions in ONE physical DRAM read of `W_0`!

Also compares against:
  - Rival A: N separate exact merged BF16 replicas (`N * 16 b/w` DRAM & RAM)
  - Rival B: Shared BF16 base + N unmerged LoRA (`W_0 x + B_v(A_v x)` -> NOT bit-identical!)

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
QWEN7B_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct"
SMOLLM17B_DIR = REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct"
sys.path.insert(0, str(EXEC_DIR))

from ba12_core import _BA12_HDR, encode_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402


def build_exact_merge_kernel(rank: int = 16, n_ver: int = 8, merge_mode: str = "f32_sum"):
    """Fused BA12-512 base + N_ver rank-r LoRA exact-merge kernel (1 DRAM read of W_0!).

    merge_mode:
      - "f32_sum":  w_m = (bfloat)(w0_f32 + sum_{p=0..R-1} b_p * a_p)  (matches FP32 merge_and_unload!)
      - "bf16_sum": w_m = (bfloat)(w0_f32 + (float)(bfloat)(sum_p b_p * a_p)) (matches MLX bf16 `(W0 + (B@A))`!)
    One simdgroup owns 1 output row `i` across ALL `N_ver` versions simultaneously:
      - `W_0` row `i` is decoded ONCE per 512w chunk in registers (`16` weights/lane).
      - Each thread caches `B[v, i, 0..R-1]` ONCE before the K-loop (tiny!).
      - For each version `v` in `0..N_ver-1`: computes exact `delta` in-register, merges `w_m`,
        accumulates `acc[v]` in exact `L32_e4_fma` order!
    """
    if merge_mode == "bf16_sum":
        merge_expr = "(float)(bfloat)(w0_f32 + (float)(bfloat)d)"
    else:
        merge_expr = "(float)(bfloat)(w0_f32 + d)"

    # Split into v_tile=4 or 8 if N_ver > 8 to keep register pressure low!
    return mx.fast.metal_kernel(
        name=f"exact_merge_ba12_r{rank}_nv{n_ver}_{merge_mode}",
        input_names=["stream", "esc_u2", "hb_arr", "B_all", "A_all", "X_all", "N", "K"],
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
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            const device bfloat* B_bf = (const device bfloat*)B_all;
            const device bfloat* A_bf = (const device bfloat*)A_all;
            const device uint2* X_u2 = (const device uint2*)X_all;

            // Preload B[v, row, 0..R-1] in FP32 (tiny: R=16 -> uniform across all 32 lanes, hits L1!)
            float acc[NV];
            #pragma unroll
            for (uint v = 0; v < NV; v++) acc[v] = 0.0f;

            uint k4 = k_val >> 2;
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
                    unpack_bf16x4_hw(v0),
                    unpack_bf16x4_hw(v1),
                    unpack_bf16x4_hw(v2),
                    unpack_bf16x4_hw(v3),
                }};
                uint xbase = (ch << 7) + lane;
                // Reuse decoded W_0[ch] across ALL NV versions in registers!
                for (uint v = 0; v < NV; v++) {{
                    const device bfloat* b_row = B_bf + ((size_t)v * n_val + row) * R;
                    const device bfloat* a_base = A_bf + (size_t)v * R * k_val;
                    float a_acc = acc[v];
                    #pragma unroll
                    for (uint sub = 0; sub < 4u; sub++) {{
                        uint col0 = (xbase + sub * 32u) << 2;
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        for (uint p = 0; p < R; p++) {{
                            float bp = (float)b_row[p];
                            const device bfloat* ap = a_base + (size_t)p * k_val + col0;
                            d0 = fma(bp, (float)ap[0], d0);
                            d1 = fma(bp, (float)ap[1], d1);
                            d2 = fma(bp, (float)ap[2], d2);
                            d3 = fma(bp, (float)ap[3], d3);
                        }}
                        float4 w0v = w_sub[sub];
                        float w0_f32; float d;
                        w0_f32 = w0v.x; d = d0; float wm0 = {merge_expr};
                        w0_f32 = w0v.y; d = d1; float wm1 = {merge_expr};
                        w0_f32 = w0v.z; d = d2; float wm2 = {merge_expr};
                        w0_f32 = w0v.w; d = d3; float wm3 = {merge_expr};
                        float4 fx = unpack_bf16x4_hw(X_u2[(size_t)v * k4 + xbase + sub * 32u]);
                        a_acc = fma(wm0, fx.x, a_acc);
                        a_acc = fma(wm1, fx.y, a_acc);
                        a_acc = fma(wm2, fx.z, a_acc);
                        a_acc = fma(wm3, fx.w, a_acc);
                    }}
                    acc[v] = a_acc;
                }}
            }}
            #pragma unroll
            for (uint v = 0; v < NV; v++) {{
                float s = simd_sum_ordered(acc[v]);
                if (lane == 0u) out[(size_t)v * n_val + row] = (bfloat)s;
            }}
        """,
        ensure_row_contiguous=True,
    )


def bench_model_layer(model_label: str, path: Path, tensor_name: str, rank: int = 16, versions: tuple[int, ...] = (1, 2, 4, 8, 16)) -> dict:
    sd = mx.load(str(path))
    w0 = sd[tensor_name]; mx.eval(w0); del sd
    n, k = w0.shape
    w0_np = np.array(w0.view(mx.uint16), dtype=np.uint16)
    ba = encode_ba12(w0_np)
    mx.eval(*ba.arrays.values())
    n_a, k_a = mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32)
    mx.eval(n_a, k_a)

    # Also build fast exact-merge ring across 1..N_max distinct LoRA adapters (r=16)
    max_nv = max(versions)
    key = mx.random.key(2026)
    B_all = (mx.random.normal((max_nv, n, rank), key=key) * 0.01).astype(mx.bfloat16)
    A_all = (mx.random.normal((max_nv, rank, k), key=mx.random.key(2027)) * 0.01).astype(mx.bfloat16)
    X_all = (mx.random.normal((max_nv, k), key=mx.random.key(2028)) * 0.25).astype(mx.bfloat16)
    mx.eval(B_all, A_all, X_all)

    # Pre-materialize merged BF16 replicas (Rival A) for exactness check & latency comparison (cap <= 8GB!)
    print(f"\n=== EXACT-MERGE: {model_label} {tensor_name} [{n}, {k}] (BA12={ba.bpw:.3f} b/w, r={rank}) ===")
    rows = []
    for nv in versions:
        Bv = B_all[:nv]; Av = A_all[:nv]; Xv = X_all[:nv]
        # Exact merged reference: W_m[v] = (W_0.f32 + (B_v.f32 @ A_v.f32)).bf16
        # (Matches standard FP32 merge_and_unload; also test MLX bf16 `(W_0 + B_v @ A_v)`!)
        W_merged_f32 = [(w0.astype(mx.float32) + mx.matmul(Bv[v].astype(mx.float32), Av[v].astype(mx.float32))).astype(mx.bfloat16) for v in range(nv)]
        mx.eval(*W_merged_f32)
        ref_merged = mx.concatenate([mx.matmul(Xv[v:v+1], W_merged_f32[v].T) for v in range(nv)], axis=0)
        # Unmerged LoRA (Rival B): W_0 x + B_v (A_v x)
        unmerged_y = mx.concatenate([mx.matmul(Xv[v:v+1], w0.T) + mx.matmul(mx.matmul(Xv[v:v+1], Av[v].T), Bv[v].T) for v in range(nv)], axis=0)
        mx.eval(ref_merged, unmerged_y)
        unmerged_diffs = int(mx.sum(ref_merged.view(mx.uint16) != unmerged_y.view(mx.uint16)).item())
        unmerged_abs = float(mx.max(mx.abs(ref_merged.astype(mx.float32) - unmerged_y.astype(mx.float32))).item())

        kern = build_exact_merge_kernel(rank=rank, n_ver=nv, merge_mode="f32_sum")
        gx = ((n + 7) // 8) * 256
        y_em = kern(
            inputs=[ba.arrays["stream"], ba.arrays["esc_u2"], ba.arrays["hb_arr"], Bv.view(mx.uint16), Av.view(mx.uint16), Xv.view(mx.uint16), n_a, k_a],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, n)], output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(y_em)
        em_diffs = int(mx.sum(ref_merged.view(mx.uint16) != y_em.view(mx.uint16)).item())
        em_abs = float(mx.max(mx.abs(ref_merged.astype(mx.float32) - y_em.astype(mx.float32))).item())

        def bench(fn, reps=20):
            mx.eval(fn()); mx.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps): mx.eval(fn())
            mx.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / reps

        ms_sep = bench(lambda: mx.concatenate([mx.matmul(Xv[v:v+1], W_merged_f32[v].T) for v in range(nv)], axis=0))
        ms_unm = bench(lambda: mx.concatenate([mx.matmul(Xv[v:v+1], w0.T) + mx.matmul(mx.matmul(Xv[v:v+1], Av[v].T), Bv[v].T) for v in range(nv)], axis=0))
        ms_em = bench(lambda: kern(
            inputs=[ba.arrays["stream"], ba.arrays["esc_u2"], ba.arrays["hb_arr"], Bv.view(mx.uint16), Av.view(mx.uint16), Xv.view(mx.uint16), n_a, k_a],
            grid=(gx, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nv, n)], output_dtypes=[mx.bfloat16],
        )[0])

        # Also test energy/P13 on nv=8!
        bytes_sep = nv * w0.nbytes
        bytes_unm = w0.nbytes + Bv.nbytes + Av.nbytes
        bytes_em = ba.resident_bytes + Bv.nbytes + Av.nbytes
        rec = {
            "N_ver": nv,
            "em_bit_diffs": em_diffs, "em_max_abs": round(em_abs, 6),
            "unmerged_bit_diffs": unmerged_diffs, "unmerged_max_abs": round(unmerged_abs, 6),
            "bytes_sep_mb": round(bytes_sep / 1e6, 2),
            "bytes_unmerged_mb": round(bytes_unm / 1e6, 2),
            "bytes_exact_merge_mb": round(bytes_em / 1e6, 2),
            "mem_save_vs_sep": round(bytes_sep / bytes_em, 2),
            "mem_save_vs_unmerged": round(bytes_unm / bytes_em, 2),
            "ms_sep_bf16": round(ms_sep, 3),
            "ms_unmerged": round(ms_unm, 3),
            "ms_exact_merge": round(ms_em, 3),
            "speedup_vs_sep": round(ms_sep / ms_em, 2),
            "speedup_vs_unmerged": round(ms_unm / ms_em, 2),
        }
        print(f"  N={nv:2d} | EM_diffs={em_diffs:4d} (UNM={unmerged_diffs:5d}/{nv*n}) | mem={rec['bytes_exact_merge_mb']:6.1f} vs sep={rec['bytes_sep_mb']:6.1f} ({rec['mem_save_vs_sep']:4.2f}x) vs unm={rec['bytes_unmerged_mb']:6.1f} ({rec['mem_save_vs_unmerged']:.2f}x) | ms EM={rec['ms_exact_merge']:.3f} vs sep={rec['ms_sep_bf16']:.3f} ({rec['speedup_vs_sep']:.2f}x) vs unm={rec['ms_unmerged']:.3f} ({rec['speedup_vs_unmerged']:.2f}x)")
        rows.append(rec)
        del W_merged_f32
        gc.collect()
    return {"model": model_label, "tensor": tensor_name, "shape": [n, k], "rank": rank, "ba12_bpw": round(ba.bpw, 3), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--versions", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--out", type=str, default=str(EXEC_DIR / "exact_merge_results.json"))
    args = ap.parse_args()

    res = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "benchmarks": []}
    for label, p, tname in [
        ("qwen7b", QWEN7B_DIR / "model-00001-of-00004.safetensors", "model.layers.0.mlp.gate_proj.weight"),
        ("qwen7b", QWEN7B_DIR / "model-00001-of-00004.safetensors", "model.layers.0.mlp.down_proj.weight"),
        ("smollm17b", SMOLLM17B_DIR / "model.safetensors", "model.layers.0.mlp.gate_proj.weight"),
    ]:
        res["benchmarks"].append(bench_model_layer(label, p, tname, rank=args.rank, versions=tuple(args.versions)))
        gc.collect(); mx.clear_cache()
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
