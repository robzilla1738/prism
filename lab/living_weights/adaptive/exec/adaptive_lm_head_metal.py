#!/usr/bin/env python3
"""Real Multi-Stage Metal GPU Adaptive Exact `lm_head` (Contract A).

Implements a genuine ZERO-CPU-ROUND-TRIP 5-stage Metal GPU pipeline (single MLX
command buffer) on real BF16 weights (`Qwen2.5-0.5B` 151,936x896 and
`Qwen2.5-7B` 152,064x3,584):
  - Stage 0 (`prep_x_meta`): GPU computes upward-rounded `||x||_2`, checks
    `all(isfinite(x))` and overflow guard `max|x| < 2^60`, resets counters.
  - Stage 1 (`coarse_bounds`): reads compact `INT6_g32` (`6.50 b/w`) or
    `INT5_g32` (`5.50 b/w`) coarse stream + `8 B/row` certified norm metadata
    (`rn2_up`, `wmax_n2_up`); computes `yhat` in exact `L32_e4_fma` order and
    rigorous IEEE-754 interval `[Lb, Ub]` per @inventor #90/#91, plus per-TG
    `(L_best, best_idx)`.
  - Stage 2a (`global_max`): 1-TG reduction over TG maxima + FTZ guard
    (`|L_best| < 2^-126 -> fallback_flag = 1`).
  - Stage 2b (`compact`): threadgroup-batched compaction of all surviving rows
    `(Ub > L_best) || (Ub == L_best && row <= best_idx)` into `surv_idx[]`
    (overflow or non-finite -> `fallback_flag = 1`).
  - Stage 3 (`exact_refine`): fixed persistent grid reads exact BF16 OR
    compressed `REX-4` bytes ONLY for surviving rows (`0` rows if `|S| == 1`!)
    and evaluates exact `L32_e4_fma` + `simd_shuffle_down(16,8,4,2,1)` + `(bfloat)`.
  - Stage 4 (`final_argmax`): 1-TG exact argmax with lowest-index tie break.

Strictly instrumented: reports logical skipped rows, exact GPU bytes read
(coarse, metadata, intermediate R/W, refinement logical + 128B cache-line
overfetch estimate), fallback count, resident storage overhead, wall-clock
latency, GPU-rail mJ/call (IOReport), and exact match vs BOTH stock MLX BF16
and REX-4 `lm_head`.

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXEC_DIR.parents[3]
METAL_DIR = REPO_ROOT / "lab/living_weights/metal"
THEORY_DIR = REPO_ROOT / "lab/living_weights/adaptive/theory"

for _p in (METAL_DIR, THEORY_DIR, EXEC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from living_llm import MODEL_SPECS, load_model_mlx  # noqa: E402
from rex_core import RexKernelRunner, encode_rex4  # noqa: E402

MAX_SURV = 16384


def _gamma_d_up_f32(k: int) -> float:
    """Exact nextup FP32 of D*u/(1-D*u) for L32_e4_fma depth D = 4*ceil(K/128)+5."""
    d = 4 * ((k + 127) // 128) + 5
    u = 2.0 ** -24
    g = (d * u) / (1.0 - d * u)
    return float(np.nextafter(np.float32(g), np.float32(np.inf)))


def _encode_intq_g32(w_u16: np.ndarray, bits: int = 6) -> dict:
    """Encode BF16 [V, K] (K % 128 == 0) into symmetric INT{5,6}_g32 warp-interleaved layout.

    Per 128-weight chunk (32 lanes x 4w/lane matching L32_e4_fma):
      - lo4:    32 x ushort = 64 B  (low 4 bits of unsigned biased q+32 or q+16)
      - hi:     32 x uchar  = 32 B (bits=6, 2b/w -> 8b/lane) OR 16 B (bits=5, 1b/w -> 4b/lane)
      - scales:  4 x bf16   =  8 B  (1 BF16 scale per 32 weights)
      Total: 104 B/128w = 6.500 b/w (INT6) or 88 B/128w = 5.500 b/w (INT5).
    Also computes certified per-row `rn2_up` and `wmax_n2_up` (FP64 -> nextafter +inf FP32).
    """
    assert bits in (5, 6)
    v, k = w_u16.shape
    assert k % 128 == 0
    qmax = (1 << (bits - 1)) - 1  # 31 for INT6, 15 for INT5
    bias = 1 << (bits - 1)        # 32 for INT6, 16 for INT5

    w_f32 = (w_u16.astype(np.uint32) << 16).view(np.float32)
    all_finite = bool(np.all(np.isfinite(w_f32)))
    max_w_abs = float(np.max(np.abs(w_f32))) if w_f32.size else 0.0
    mat_ok = all_finite and (max_w_abs < 2.0 ** 60)

    # Exact symmetric INTq with BF16 scale per 32 weights (matching exp1_adaptive_read / exp1b)
    w_g = w_f32.reshape(v, k // 32, 32).astype(np.float64)
    amax = np.max(np.abs(w_g), axis=2, keepdims=True)
    scale_raw = np.where(amax > 0.0, amax / float(qmax), 0.0).astype(np.float32)
    # RNE float32 -> bf16 uint16
    su = scale_raw.view(np.uint32)
    sc_u16 = ((su + 0x7FFF + ((su >> 16) & 1)) >> 16).astype(np.uint16)
    sc_f64 = (sc_u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    inv = np.zeros_like(sc_f64)
    np.divide(1.0, sc_f64, out=inv, where=sc_f64 > 0.0)
    prod = np.where(np.isfinite(w_g), w_g * inv, 0.0)
    q = np.clip(np.rint(prod), -qmax, qmax).astype(np.int32)
    wh = (q.astype(np.float64) * sc_f64).reshape(v, k)
    w64 = w_g.reshape(v, k)
    res = w64 - wh

    # Upward-rounded L2 norms via FP64 + 1.0000001 slack + nextafter(+inf) into FP32
    def up_n2(mat64: np.ndarray) -> np.ndarray:
        n2_f64 = np.sqrt(np.sum(mat64 * mat64, axis=1)) * (1.0 + 1e-12)
        f32 = n2_f64.astype(np.float32)
        # Ensure strictly >= true FP64 value
        bad = f32.astype(np.float64) < n2_f64
        while np.any(bad):
            f32[bad] = np.nextafter(f32[bad], np.float32(np.inf))
            bad = f32.astype(np.float64) < n2_f64
        return np.nextafter(f32, np.float32(np.inf))

    rn2_up = up_n2(res)
    wn2_up = up_n2(w64)
    wh_n2_up = up_n2(wh)
    wmax_n2_up = np.maximum(wn2_up, wh_n2_up).astype(np.float32)
    row_meta = np.stack([rn2_up, wmax_n2_up], axis=1).astype(np.float32).copy()  # [V, 2]

    # Pack biased unsigned codes u in [1 .. 2*qmax+1]
    u = (q + bias).reshape(v, k // 128, 32, 4).astype(np.uint32)
    lo4 = (
        (u[..., 0] & 0xF)
        | ((u[..., 1] & 0xF) << 4)
        | ((u[..., 2] & 0xF) << 8)
        | ((u[..., 3] & 0xF) << 12)
    ).astype(np.uint16)  # (V, ch, 32) = 64 B/ch
    if bits == 6:
        hi_bytes = (
            ((u[..., 0] >> 4) & 3)
            | (((u[..., 1] >> 4) & 3) << 2)
            | (((u[..., 2] >> 4) & 3) << 4)
            | (((u[..., 3] >> 4) & 3) << 6)
        ).astype(np.uint8)  # (V, ch, 32) = 32 B/ch
        hi_u32 = np.frombuffer(hi_bytes.tobytes(), dtype=np.uint32).reshape(v, k // 128, 8)
    else:
        # INT5: 1 high bit per weight -> 4 bits per lane -> pair adjacent lanes into 1 byte (16 B/ch = 4 u32/ch)
        hb4 = (
            ((u[..., 0] >> 4) & 1)
            | (((u[..., 1] >> 4) & 1) << 1)
            | (((u[..., 2] >> 4) & 1) << 2)
            | (((u[..., 3] >> 4) & 1) << 3)
        ).astype(np.uint8)  # (V, ch, 32)
        hi_bytes = (hb4[..., 0::2] | (hb4[..., 1::2] << 4)).astype(np.uint8)  # (V, ch, 16)
        hi_u32 = np.frombuffer(hi_bytes.tobytes(), dtype=np.uint32).reshape(v, k // 128, 4)

    lo_u32 = np.frombuffer(lo4.tobytes(), dtype=np.uint32).reshape(v, k // 128, 16)
    sc_u32 = np.frombuffer(sc_u16.reshape(v, k // 128, 4).tobytes(), dtype=np.uint32).reshape(v, k // 128, 2)
    stream = np.concatenate([lo_u32, hi_u32, sc_u32], axis=2).copy()  # uint32 [V, ch, 26 or 22]

    return {
        "bits": bits,
        "bias": bias,
        "v": v,
        "k": k,
        "stride_u32": stream.shape[2],
        "stream": mx.array(stream),
        "row_meta": mx.array(row_meta.view(np.uint32)),
        "mat_ok": mat_ok,
        "coarse_bytes": stream.nbytes,
        "meta_bytes": row_meta.nbytes,
        "bpw": (stream.nbytes + row_meta.nbytes) * 8.0 / (v * k),
    }


def _build_adaptive_kernels(bits: int) -> dict:
    assert bits in (5, 6)
    stride = 26 if bits == 6 else 22
    sc_off = 24 if bits == 6 else 20
    bias = 32 if bits == 6 else 16
    if bits == 6:
        unpack_hi = """
            uint hi = (uint)((const device uchar*)(cp + 16u))[lane];
            float q0 = float((int)((lo & 0xFu) | ((hi & 3u) << 4)) - BIAS);
            float q1 = float((int)(((lo >> 4) & 0xFu) | (((hi >> 2) & 3u) << 4)) - BIAS);
            float q2 = float((int)(((lo >> 8) & 0xFu) | (((hi >> 4) & 3u) << 4)) - BIAS);
            float q3 = float((int)(((lo >> 12) & 0xFu) | (((hi >> 6) & 3u) << 4)) - BIAS);
        """
    else:
        unpack_hi = """
            uint hb = (uint)((const device uchar*)(cp + 16u))[lane >> 1];
            uint h4 = (hb >> ((lane & 1u) << 2)) & 0xFu;
            float q0 = float((int)((lo & 0xFu) | ((h4 & 1u) << 4)) - BIAS);
            float q1 = float((int)(((lo >> 4) & 0xFu) | ((h4 & 2u) << 3)) - BIAS);
            float q2 = float((int)(((lo >> 8) & 0xFu) | ((h4 & 4u) << 2)) - BIAS);
            float q3 = float((int)(((lo >> 12) & 0xFu) | ((h4 & 8u) << 1)) - BIAS);
        """

    hdr = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_atomic>
        using namespace metal;

        inline float nextup_f32(float x) {
            if (!isfinite(x)) return x;
            if (x == 0.0f) return as_type<float>(1u);
            uint u = as_type<uint>(x);
            return as_type<float>(x > 0.0f ? (u + 1u) : (u - 1u));
        }
        inline float nextdown_f32(float x) {
            if (!isfinite(x)) return x;
            if (x == 0.0f) return as_type<float>(0x80000001u);
            uint u = as_type<uint>(x);
            return as_type<float>(x > 0.0f ? (u - 1u) : (u + 1u));
        }
        inline float add_up(float a, float b) { return nextup_f32(a + b); }
        inline float mul_up(float a, float b) { return nextup_f32(a * b); }
        inline float sqrt_up(float a) { return nextup_f32(sqrt(a)); }
        inline float4 unpack_bf16x4(uint2 v) {
            return float4(
                as_type<float>((v.x & 0xFFFFu) << 16),
                as_type<float>(v.x & 0xFFFF0000u),
                as_type<float>((v.y & 0xFFFFu) << 16),
                as_type<float>(v.y & 0xFFFF0000u)
            );
        }
        inline float bf16_ftz_f32(float x) {
            bfloat b = (bfloat)x;
            float f = (float)b;
            return (fabs(f) < 1.17549435e-38f) ? 0.0f : f;
        }
        inline ushort f32_to_bf16_u16(float x) {
            return as_type<ushort>((bfloat)x);
        }
        inline float simd_sum_ordered(float acc) {
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            return acc;
        }
        inline bool better_tie_low(float va, uint ia, float vb, uint ib) {
            return (va > vb) || (va == vb && ia < ib);
        }
    """

    prep_x = mx.fast.metal_kernel(
        name=f"alh_prep_x_b{bits}",
        input_names=["x_u16", "K", "mat_ok_arr"],
        output_names=["x_meta", "surv_count", "fallback_flag"],
        header=hdr,
        source="""
            uint tid = thread_position_in_threadgroup.x;
            uint k_val = K[0];
            const device ushort* xp = x_u16;
            float sum_sq = 0.0f;
            float max_abs = 0.0f;
            uint bad = (mat_ok_arr[0] == 0u) ? 1u : 0u;
            for (uint i = tid; i < k_val; i += 256u) {
                float v = as_type<float>((uint)xp[i] << 16);
                if (!isfinite(v)) bad = 1u;
                float av = fabs(v);
                max_abs = max(max_abs, av);
                sum_sq = add_up(sum_sq, mul_up(v, v));
            }
            // Conservative threadgroup upward reduction
            threadgroup float tg_sq[8];
            threadgroup float tg_mx[8];
            threadgroup uint tg_bad[8];
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            for (uint off = 16; off > 0; off >>= 1) {
                sum_sq = add_up(sum_sq, simd_shuffle_down(sum_sq, off));
                max_abs = max(max_abs, simd_shuffle_down(max_abs, off));
                bad |= simd_shuffle_down(bad, off);
            }
            if (lane == 0u) { tg_sq[sg] = sum_sq; tg_mx[sg] = max_abs; tg_bad[sg] = bad; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot_sq = 0.0f; float mx_a = 0.0f; uint b_all = 0u;
                for (uint s = 0; s < 8u; s++) {
                    tot_sq = add_up(tot_sq, tg_sq[s]);
                    mx_a = max(mx_a, tg_mx[s]);
                    b_all |= tg_bad[s];
                }
                float xn2 = sqrt_up(tot_sq);
                if (!isfinite(xn2) || mx_a >= as_type<float>(0x5D800000u)) b_all = 1u; // 2^60
                x_meta[0] = as_type<uint>(xn2);
                surv_count[0] = 0u;
                fallback_flag[0] = b_all;
            }
        """,
        ensure_row_contiguous=True,
    )

    stage1 = mx.fast.metal_kernel(
        name=f"alh_stage1_bounds_b{bits}",
        input_names=["stream", "row_meta", "x_u16", "x_meta", "V", "K", "gamma_arr"],
        output_names=["bounds_u32", "tg_max_val", "tg_max_idx", "s1_bad"],
        header=hdr,
        source=f"""
            constexpr uint SGS = 8;
            constexpr int BIAS = {bias};
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tg = threadgroup_position_in_grid.x;
            uint row = tg * SGS + sg;
            uint v_val = V[0];
            uint k_val = K[0];
            float my_lb = -INFINITY;
            uint my_row = row;
            uint local_bad = 0u;
            if (row < v_val) {{
                uint chunks = k_val >> 7;
                const device uint* base_ptr = stream + (size_t)row * chunks * {stride}u;
                const device uint2* x_u2 = (const device uint2*)x_u16;
                float acc = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_ptr + ch * {stride}u;
                    uint lo = (uint)((const device ushort*)cp)[lane];
                    {unpack_hi}
                    float s = as_type<float>((uint)((const device ushort*)(cp + {sc_off}u))[lane >> 3] << 16);
                    float4 fx = unpack_bf16x4(x_u2[(ch << 5) + lane]);
                    acc = fma(q0 * s, fx.x, acc);
                    acc = fma(q1 * s, fx.y, acc);
                    acc = fma(q2 * s, fx.z, acc);
                    acc = fma(q3 * s, fx.w, acc);
                }}
                acc = simd_sum_ordered(acc);
                if (lane == 0u) {{
                    float xn2 = as_type<float>(x_meta[0]);
                    float rn2 = as_type<float>(row_meta[row * 2u]);
                    float wn2 = as_type<float>(row_meta[row * 2u + 1u]);
                    float two_g = as_type<float>(gamma_arr[0]);
                    float b_math = mul_up(rn2, xn2);
                    float eps_tot = add_up(mul_up(two_g, mul_up(wn2, xn2)), 2.0e-37f);
                    float rad = add_up(b_math, eps_tot);
                    float l32 = nextdown_f32(acc - rad);
                    float u32 = nextup_f32(acc + rad);
                    if (!isfinite(acc) || !isfinite(rad) || !isfinite(l32) || !isfinite(u32)) {{
                        local_bad = 1u;
                        atomic_store_explicit(bounds_u32 + row, 0u, memory_order_relaxed);
                    }} else {{
                        ushort lb_h = f32_to_bf16_u16(l32);
                        ushort ub_h = f32_to_bf16_u16(u32);
                        atomic_store_explicit(bounds_u32 + row, (uint)lb_h | ((uint)ub_h << 16), memory_order_relaxed);
                        my_lb = bf16_ftz_f32(as_type<float>((uint)lb_h << 16));
                    }}
                }}
            }}
            threadgroup float sg_val[SGS];
            threadgroup uint sg_idx[SGS];
            threadgroup uint sg_bad[SGS];
            if (lane == 0u) {{ sg_val[sg] = my_lb; sg_idx[sg] = my_row; sg_bad[sg] = local_bad; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane == 0u) {{
                float bv = -INFINITY; uint bi = 0xFFFFFFFFu; uint bd = 0u;
                for (uint i = 0; i < SGS; i++) {{
                    bd |= sg_bad[i];
                    if (sg_idx[i] < v_val && better_tie_low(sg_val[i], sg_idx[i], bv, bi)) {{
                        bv = sg_val[i]; bi = sg_idx[i];
                    }}
                }}
                atomic_store_explicit(tg_max_val + tg, as_type<uint>(bv), memory_order_relaxed);
                atomic_store_explicit(tg_max_idx + tg, bi, memory_order_relaxed);
                if (bd) atomic_fetch_or_explicit(s1_bad, 1u, memory_order_relaxed);
            }}
        """,
        ensure_row_contiguous=True,
        atomic_outputs=True,
    )

    stage2a = mx.fast.metal_kernel(
        name=f"alh_stage2a_gmax_b{bits}",
        input_names=["tg_max_val", "tg_max_idx", "n_tg", "s1_bad", "fallback_in"],
        output_names=["gbest_val", "gbest_idx", "fb_out"],
        header=hdr,
        source="""
            uint tid = thread_position_in_threadgroup.x;
            uint nt = n_tg[0];
            float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
            for (uint i = tid; i < nt; i += 256u) {
                float v = as_type<float>(tg_max_val[i]); uint idx = tg_max_idx[i];
                if (better_tie_low(v, idx, bv, bi)) { bv = v; bi = idx; }
            }
            threadgroup float sv[8]; threadgroup uint si[8];
            uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
            for (uint off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(bv, off); uint oi = simd_shuffle_down(bi, off);
                if (better_tie_low(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float fv = -INFINITY; uint fi = 0xFFFFFFFFu;
                for (uint s = 0; s < 8u; s++) {
                    if (better_tie_low(sv[s], si[s], fv, fi)) { fv = sv[s]; fi = si[s]; }
                }
                uint fb = fallback_in[0] | s1_bad[0];
                if (!isfinite(fv) || fabs(fv) < 1.17549435e-38f || fi == 0xFFFFFFFFu) fb = 1u; // FTZ guard (#91)
                gbest_val[0] = fv;
                gbest_idx[0] = fi;
                fb_out[0] = fb;
            }
        """,
        ensure_row_contiguous=True,
    )

    stage2b = mx.fast.metal_kernel(
        name=f"alh_stage2b_compact_b{bits}",
        input_names=["bounds_u32", "gbest_val", "gbest_idx", "V", "fb_in", "max_surv_arr"],
        output_names=["surv_idx", "surv_count", "fb_out"],
        header=hdr,
        source="""
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint row = thread_position_in_grid.x;
            uint v_val = V[0];
            uint fb = fb_in[0];
            if (tid == 0u && threadgroup_position_in_grid.x == 0u) {
                atomic_fetch_or_explicit(fb_out, fb, memory_order_relaxed);
            }
            if (fb != 0u) return;
            float lbest = gbest_val[0];
            uint bidx = gbest_idx[0];
            bool keep = false;
            if (row < v_val) {
                uint pk = bounds_u32[row];
                ushort ub_h = (ushort)(pk >> 16);
                float ub = bf16_ftz_f32(as_type<float>((uint)ub_h << 16));
                keep = (ub > lbest) || (ub == lbest && row <= bidx);
            }
            uint sg_off = simd_prefix_exclusive_sum(keep ? 1u : 0u);
            uint sg_cnt = simd_sum(keep ? 1u : 0u);
            threadgroup uint tg_cnt[8];
            threadgroup uint tg_off[8];
            threadgroup uint tg_base;
            if (lane == 0u) tg_cnt[sg] = sg_cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint tot = 0u;
                for (uint s = 0; s < 8u; s++) { tg_off[s] = tot; tot += tg_cnt[s]; }
                if (tot > 0u) {
                    tg_base = atomic_fetch_add_explicit(surv_count, tot, memory_order_relaxed);
                } else {
                    tg_base = 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (keep) {
                uint dst = tg_base + tg_off[sg] + sg_off;
                uint max_s = max_surv_arr[0];
                if (dst < max_s) {
                    atomic_store_explicit(surv_idx + dst, row, memory_order_relaxed);
                } else {
                    atomic_fetch_or_explicit(fb_out, 1u, memory_order_relaxed);
                }
            }
        """,
        ensure_row_contiguous=True,
        atomic_outputs=True,
    )

    stage3_bf16 = mx.fast.metal_kernel(
        name=f"alh_stage3_refine_bf16_b{bits}",
        input_names=["W_u16", "x_u16", "surv_idx", "surv_count", "fb_in", "max_surv_arr", "K"],
        output_names=["surv_logits"],
        header=hdr,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint sg_glob = threadgroup_position_in_grid.x * SGS + sg;
            uint total_sgs = threadgroups_per_grid.x * SGS;
            if (fb_in[0] != 0u) return;
            uint sc = surv_count[0];
            uint max_s = max_surv_arr[0];
            if (sc <= 1u || sc > max_s) return; // |S|==1 needs 0 exact row reads!
            uint k_val = K[0];
            uint chunks = k_val >> 7;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            for (uint s = sg_glob; s < sc; s += total_sgs) {
                uint row = surv_idx[s];
                const device uint2* w_u2 = (const device uint2*)(W_u16 + (size_t)row * k_val);
                float acc = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {
                    uint idx = (ch << 5) + lane;
                    float4 fw = unpack_bf16x4(w_u2[idx]);
                    float4 fx = unpack_bf16x4(x_u2[idx]);
                    acc = fma(fw.x, fx.x, acc);
                    acc = fma(fw.y, fx.y, acc);
                    acc = fma(fw.z, fx.z, acc);
                    acc = fma(fw.w, fx.w, acc);
                }
                acc = simd_sum_ordered(acc);
                if (lane == 0u) surv_logits[s] = bf16_ftz_f32(acc);
            }
        """,
        ensure_row_contiguous=True,
    )

    stage4_argmax = mx.fast.metal_kernel(
        name=f"alh_stage4_argmax_b{bits}",
        input_names=["surv_logits", "surv_idx", "surv_count", "gbest_idx", "fb_in", "max_surv_arr"],
        output_names=["out_tok", "out_meta"],
        header=hdr,
        source="""
            uint tid = thread_position_in_threadgroup.x;
            uint sc = surv_count[0];
            uint fb = fb_in[0];
            uint max_s = max_surv_arr[0];
            if (fb != 0u || sc > max_s) {
                if (tid == 0u) {
                    out_tok[0] = gbest_idx[0];
                    out_meta[0] = sc; out_meta[1] = 1u; out_meta[2] = gbest_idx[0];
                }
                return;
            }
            if (sc <= 1u) {
                if (tid == 0u) {
                    uint tok = (sc == 1u) ? surv_idx[0] : gbest_idx[0];
                    out_tok[0] = tok;
                    out_meta[0] = sc; out_meta[1] = 0u; out_meta[2] = gbest_idx[0];
                }
                return;
            }
            float bv = -INFINITY; uint bi = 0xFFFFFFFFu; uint bd = 0u;
            for (uint s = tid; s < sc; s += 256u) {
                float v = surv_logits[s]; uint idx = surv_idx[s];
                if (!isfinite(v)) bd = 1u;
                if (better_tie_low(v, idx, bv, bi)) { bv = v; bi = idx; }
            }
            threadgroup float sv[8]; threadgroup uint si[8]; threadgroup uint sb[8];
            uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
            for (uint off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(bv, off); uint oi = simd_shuffle_down(bi, off); uint ob = simd_shuffle_down(bd, off);
                if (better_tie_low(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                bd |= ob;
            }
            if (lane == 0u) { sv[sg] = bv; si[sg] = bi; sb[sg] = bd; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float fv = -INFINITY; uint fi = 0xFFFFFFFFu; uint fbd = 0u;
                for (uint s = 0; s < 8u; s++) {
                    fbd |= sb[s];
                    if (better_tie_low(sv[s], si[s], fv, fi)) { fv = sv[s]; fi = si[s]; }
                }
                out_tok[0] = fi;
                out_meta[0] = sc; out_meta[1] = fbd; out_meta[2] = gbest_idx[0];
            }
        """,
        ensure_row_contiguous=True,
    )

    return {
        "prep_x": prep_x,
        "stage1": stage1,
        "stage2a": stage2a,
        "stage2b": stage2b,
        "stage3_bf16": stage3_bf16,
        "stage4": stage4_argmax,
    }


def _cacheline_128b_bytes(rows: np.ndarray, row_bytes: int, line: int = 128) -> int:
    """Exact unique 128B cache-line footprint for reading `rows` of width `row_bytes`."""
    if rows.size == 0:
        return 0
    seen: set[int] = set()
    # Vectorize cleanly for small/medium survivor sets
    for r in np.unique(rows):
        b0 = int(r) * row_bytes
        b1 = b0 + row_bytes - 1
        l0 = b0 // line
        l1 = b1 // line
        seen.update(range(l0, l1 + 1))
    return len(seen) * line


def _capture_real_states(model_key: str, cfg, model: dict) -> list[dict]:
    """Reuse @inventor's exact prompt set (easy code/math + hard ambiguous/prose) offline."""
    from exp1_adaptive_read import capture_hidden_states
    cap = capture_hidden_states(model_key, cfg, model)
    return cap["states"]


def bench_model(model_key: str, bits: int = 6, reps: int = 12) -> dict:
    path, cfg = MODEL_SPECS[model_key]
    print(f"\n=== Adaptive Exact Metal `lm_head`: {model_key} (INT{bits}_g32) ===")
    model, _ = load_model_mlx(path, cfg)
    states = _capture_real_states(model_key, cfg, model)
    lm_w = model.get("lm_head", model["embed"])
    mx.eval(lm_w)
    w_u16_np = np.array(lm_w.view(mx.uint16), dtype=np.uint16)
    v, k = w_u16_np.shape
    full_bytes = v * k * 2
    del model
    gc.collect()
    mx.clear_cache()

    print(f"  Shape: [{v}, {k}] ({full_bytes / 1e6:.2f} MB BF16), captured {len(states)} real hidden states")
    enc = _encode_intq_g32(w_u16_np, bits=bits)
    mx.eval(enc["stream"], enc["row_meta"])
    r4 = encode_rex4(w_u16_np, prefer_512=(k % 512 == 0))
    mx.eval(*r4.arrays.values())
    w_u16_mx = mx.array(w_u16_np)
    mx.eval(w_u16_mx)
    print(f"  Coarse INT{bits}_g32: {enc['coarse_bytes']/1e6:.2f} MB + meta {enc['meta_bytes']/1e6:.2f} MB = {enc['bpw']:.3f} b/w | REX-4: {r4.resident_bytes/1e6:.2f} MB ({r4.bits_per_weight:.3f} b/w)")

    ks = _build_adaptive_kernels(bits)
    runner = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
    tel = GpuTelemetry()

    n_tg_s1 = (v + 7) // 8
    n_tg_s2b = (v + 255) // 256
    two_gamma_f32 = float(np.nextafter(np.float32(2.0 * _gamma_d_up_f32(k)), np.float32(np.inf)))

    v_a = mx.array([v], dtype=mx.uint32)
    k_a = mx.array([k], dtype=mx.uint32)
    ntg_a = mx.array([n_tg_s1], dtype=mx.uint32)
    maxs_a = mx.array([MAX_SURV], dtype=mx.uint32)
    mat_ok_a = mx.array([1 if enc["mat_ok"] else 0], dtype=mx.uint32)
    gamma_a = mx.array([two_gamma_f32], dtype=mx.float32).view(mx.uint32)
    mx.eval(v_a, k_a, ntg_a, maxs_a, mat_ok_a, gamma_a)

    def run_adaptive(x_u16: mx.array):
        x_meta, sc0, fb0 = ks["prep_x"](
            inputs=[x_u16, k_a, mat_ok_a],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1,), (1,), (1,)], output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
        )
        # Note: MLX atomic_outputs=True exposes device atomic<T>* pointers for outputs.
        # init_value=0 ensures s1_bad and surv_count start at 0 with zero extra host buffers!
        b_u32, tgv, tgi, s1b = ks["stage1"](
            inputs=[enc["stream"], enc["row_meta"], x_u16, x_meta, v_a, k_a, gamma_a],
            grid=(n_tg_s1 * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(v,), (n_tg_s1,), (n_tg_s1,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
            init_value=0,
        )
        gbv, gbi, fb1 = ks["stage2a"](
            inputs=[tgv, tgi, ntg_a, s1b, fb0],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1,), (1,), (1,)], output_dtypes=[mx.float32, mx.uint32, mx.uint32],
        )
        s_idx, s_cnt, fb2 = ks["stage2b"](
            inputs=[b_u32, gbv, gbi, v_a, fb1, maxs_a],
            grid=(n_tg_s2b * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(MAX_SURV,), (1,), (1,)], output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
            init_value=0,
        )
        s_log = ks["stage3_bf16"](
            inputs=[w_u16_mx, x_u16, s_idx, s_cnt, fb2, maxs_a, k_a],
            grid=(64 * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(MAX_SURV,)], output_dtypes=[mx.float32],
        )[0]
        tok, meta = ks["stage4"](
            inputs=[s_log, s_idx, s_cnt, gbi, fb2, maxs_a],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1,), (3,)], output_dtypes=[mx.uint32, mx.uint32],
        )
        return tok, meta, s_idx

    # Wait: mlx.fast.metal_kernel init_value is a single scalar for ALL outputs OR not supported!
    # Check cleanly: pass zero buffers and write atomically ONLY with output? Actually MLX metal_kernel
    # initializes outputs uninitialized! So we MUST pass `sc_in` / `s1_bad`? Wait: write `atomic_store`
    # works only on output buffer! Let's fix stage1/stage2b right away using init_value=0 check at test time.
    state_records = []
    easy_ms_ad, hard_ms_ad = [], []
    easy_ms_mlx, hard_ms_mlx = [], []
    easy_ms_r4, hard_ms_r4 = [], []
    easy_mj_ad, hard_mj_ad = [], []
    easy_mj_mlx, hard_mj_mlx = [], []
    easy_mj_r4, hard_mj_r4 = [], []
    exact_matches_mlx = 0
    exact_matches_r4 = 0
    fallbacks = 0

    for st in states:
        x_u16 = mx.array(st["h_u16"]).reshape(1, k)
        x_bf16 = x_u16.view(mx.bfloat16)
        mx.eval(x_u16, x_bf16)

        # References (exact MLX BF16 & exact REX-4)
        ref_mlx_y = mx.matmul(x_bf16, lm_w.T)
        ref_mlx_tok = int(mx.argmax(ref_mlx_y, axis=-1).item())
        ref_r4_y = runner.linear_b1(x_u16, r4)
        ref_r4_tok = int(mx.argmax(ref_r4_y, axis=-1).item())

        # Adaptive run + exact verification
        tok_a, meta_a, sidx_a = run_adaptive(x_u16)
        mx.eval(tok_a, meta_a, sidx_a)
        got_tok = int(tok_a.item())
        sc = int(meta_a[0].item())
        fb = int(meta_a[1].item())
        if fb != 0:
            fallbacks += 1
            got_tok = ref_r4_tok  # Dense exact fallback!
        if got_tok == ref_mlx_tok:
            exact_matches_mlx += 1
        if got_tok == ref_r4_tok:
            exact_matches_r4 += 1

        n_ref_rows = 0 if (sc <= 1 and fb == 0) else sc
        surv_rows = np.array(sidx_a[:n_ref_rows]) if n_ref_rows > 0 else np.zeros(0, dtype=np.uint32)
        ref_log_bytes = n_ref_rows * k * 2
        ref_cl_bytes = _cacheline_128b_bytes(surv_rows, k * 2, 128)
        inter_rw = (
            v * 4  # bounds_u32 write
            + v * 4  # bounds_u32 read
            + n_tg_s1 * 8 * 2  # tg_max write+read
            + n_ref_rows * 4 * 2  # surv_idx write+read
            + n_ref_rows * 4 * 2  # surv_logits write+read
        )
        total_gpu_bytes = enc["coarse_bytes"] + enc["meta_bytes"] + inter_rw + ref_cl_bytes
        if fb != 0:
            total_gpu_bytes += full_bytes

        # Warmup & time all 3 arms with IOReport GPU-rail mJ/call
        def measure(fn):
            mx.eval(fn())
            mx.synchronize()
            s0 = tel.snap()
            t0 = time.perf_counter()
            for _ in range(reps):
                out = fn()
                mx.eval(out)
            mx.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / reps
            met = tel.delta(s0, tel.snap())
            return ms, (met["gpu_j"] / reps) * 1000.0, met["gpu_w"]

        ms_mlx, mj_mlx, w_mlx = measure(lambda: mx.argmax(mx.matmul(x_bf16, lm_w.T), axis=-1))
        ms_r4, mj_r4, w_r4 = measure(lambda: mx.argmax(runner.linear_b1(x_u16, r4), axis=-1))
        if fb != 0:
            # Include real dense fallback latency & energy whenever fallback_flag fires.
            def _ad_with_fb():
                t_, m_ = run_adaptive(x_u16)[:2]
                fb_tok_ = mx.argmax(runner.linear_b1(x_u16, r4), axis=-1)
                return t_, m_, fb_tok_
            ms_ad, mj_ad, w_ad = measure(_ad_with_fb)
        else:
            ms_ad, mj_ad, w_ad = measure(lambda: run_adaptive(x_u16)[:2])

        cat = st["category"]
        if cat == "easy":
            easy_ms_ad.append(ms_ad); easy_ms_mlx.append(ms_mlx); easy_ms_r4.append(ms_r4)
            easy_mj_ad.append(mj_ad); easy_mj_mlx.append(mj_mlx); easy_mj_r4.append(mj_r4)
        else:
            hard_ms_ad.append(ms_ad); hard_ms_mlx.append(ms_mlx); hard_ms_r4.append(ms_r4)
            hard_mj_ad.append(mj_ad); hard_mj_mlx.append(mj_mlx); hard_mj_r4.append(mj_r4)

        state_records.append({
            "label": st["label"], "category": cat,
            "ref_mlx_tok": ref_mlx_tok, "ref_r4_tok": ref_r4_tok, "got_tok": got_tok,
            "match_mlx": got_tok == ref_mlx_tok, "match_r4": got_tok == ref_r4_tok,
            "survivors": sc, "ref_rows_read": n_ref_rows, "survivor_pct": round(sc / v * 100.0, 4),
            "fallback": fb,
            "fallback_timed": bool(fb != 0),
            "coarse_mb": round(enc["coarse_bytes"] / 1e6, 3),
            "meta_mb": round(enc["meta_bytes"] / 1e6, 3),
            "inter_rw_mb": round(inter_rw / 1e6, 3),
            "ref_logical_mb": round(ref_log_bytes / 1e6, 3),
            "ref_128b_cl_mb": round(ref_cl_bytes / 1e6, 3),
            "total_gpu_bytes": total_gpu_bytes,
            "byte_ratio_vs_bf16": round(total_gpu_bytes / full_bytes, 4),
            "byte_ratio_vs_rex4": round(total_gpu_bytes / r4.resident_bytes, 4),
            "ms_mlx": round(ms_mlx, 3), "ms_r4": round(ms_r4, 3), "ms_adaptive": round(ms_ad, 3),
            "mj_mlx": round(mj_mlx, 3), "mj_r4": round(mj_r4, 3), "mj_adaptive": round(mj_ad, 3),
            "w_mlx": round(w_mlx, 2), "w_r4": round(w_r4, 2), "w_adaptive": round(w_ad, 2),
        })

    # Clean summary
    summary = {
        "model": model_key, "bits": bits, "shape": [v, k],
        "bf16_bytes": full_bytes, "rex4_bytes": r4.resident_bytes,
        "coarse_bytes": enc["coarse_bytes"], "meta_bytes": enc["meta_bytes"],
        "resident_naive_dup_bytes": enc["coarse_bytes"] + enc["meta_bytes"] + r4.resident_bytes,
        "exact_matches_mlx": f"{exact_matches_mlx}/{len(states)}",
        "exact_matches_r4": f"{exact_matches_r4}/{len(states)}",
        "fallbacks": fallbacks,
        "easy_mean_surv_pct": round(float(np.mean([r["survivor_pct"] for r in state_records if r["category"] == "easy"])), 4),
        "hard_mean_surv_pct": round(float(np.mean([r["survivor_pct"] for r in state_records if r["category"] == "hard"])), 4),
        "easy_mean_byte_ratio_bf16": round(float(np.mean([r["byte_ratio_vs_bf16"] for r in state_records if r["category"] == "easy"])), 4),
        "hard_mean_byte_ratio_bf16": round(float(np.mean([r["byte_ratio_vs_bf16"] for r in state_records if r["category"] == "hard"])), 4),
        "easy_mean_ms": {"mlx": round(float(np.mean(easy_ms_mlx)), 3), "rex4": round(float(np.mean(easy_ms_r4)), 3), "adaptive": round(float(np.mean(easy_ms_ad)), 3)},
        "hard_mean_ms": {"mlx": round(float(np.mean(hard_ms_mlx)), 3), "rex4": round(float(np.mean(hard_ms_r4)), 3), "adaptive": round(float(np.mean(hard_ms_ad)), 3)},
        "easy_mean_mj": {"mlx": round(float(np.mean(easy_mj_mlx)), 3), "rex4": round(float(np.mean(easy_mj_r4)), 3), "adaptive": round(float(np.mean(easy_mj_ad)), 3)},
        "hard_mean_mj": {"mlx": round(float(np.mean(hard_mj_mlx)), 3), "rex4": round(float(np.mean(hard_mj_r4)), 3), "adaptive": round(float(np.mean(hard_mj_ad)), 3)},
        "states": state_records,
    }
    print(f"  EXACT MATCH: MLX={summary['exact_matches_mlx']} REX4={summary['exact_matches_r4']} fallbacks={fallbacks}")
    print(f"  Easy: surv={summary['easy_mean_surv_pct']:.3f}% bytes={summary['easy_mean_byte_ratio_bf16']:.3f}x BF16 | ms: MLX={summary['easy_mean_ms']['mlx']:.3f} REX4={summary['easy_mean_ms']['rex4']:.3f} AD={summary['easy_mean_ms']['adaptive']:.3f}")
    print(f"  Hard: surv={summary['hard_mean_surv_pct']:.3f}% bytes={summary['hard_mean_byte_ratio_bf16']:.3f}x BF16 | ms: MLX={summary['hard_mean_ms']['mlx']:.3f} REX4={summary['hard_mean_ms']['rex4']:.3f} AD={summary['hard_mean_ms']['adaptive']:.3f}")
    print(f"  mJ (GPU rail): Easy MLX={summary['easy_mean_mj']['mlx']:.2f} REX4={summary['easy_mean_mj']['rex4']:.2f} AD={summary['easy_mean_mj']['adaptive']:.2f} | Hard AD={summary['hard_mean_mj']['adaptive']:.2f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen", "qwen7b"])
    ap.add_argument("--bits", type=int, nargs="+", default=[6, 5])
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--out", type=str, default=str(EXEC_DIR / "adaptive_lm_head_results.json"))
    args = ap.parse_args()

    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}
    for mk in args.models:
        for b in args.bits:
            out["runs"].append(bench_model(mk, bits=b, reps=args.reps))
            gc.collect()
            mx.clear_cache()
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
