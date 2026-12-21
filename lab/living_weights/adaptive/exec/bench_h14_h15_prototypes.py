#!/usr/bin/env python3
"""Cycle 1 H14 + H15 Silicon Prototypes (Cold-Isolated DVFS Energy & Fast Exact Prefill).

H14 (Energy-first low-ALU exact kernel, fresh OS subprocess per arm -> ZERO DVFS hysteresis!):
  Tests mlx_bf16, ctrl_bf16_u4, rex4_cur_512_exact, ba12_p16_simd, ba12_p16_fastesc,
  ba12_p16_bfloat, mxfp4_e1m7 (default vs u4), and nf12 (via .venv-comp-nf12) on the
  1.38 GB Qwen2.5-7B 3-layer cold-cache ring with IOReport GPU Energy + GPUPH P-states.

H15 (Fast Exact Prefill targeting <= 1.05x stock MLX BF16 TTFT with 0 bit diffs):
  - P-A: SLC-tiled BA12 (zero per-slab mx.eval syncs, sweeping 4/8/16/24 MiB N-aligned slabs)
  - P-B: Direct-to-NAX register-MMA BA12 (ZERO W_tg, ZERO K-loop barriers, 1-to-1 BA12-G4 -> ct_b!)
         matching Apple M5 Max steel_gemm_thin_nax BK=64 K-order on M=14!
  - P-C: Exactness check on M=128 down_proj (why did level-b-fused have 390 diffs on K=18944?)

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXEC_DIR.parents[3]
METAL_DIR = REPO_ROOT / "lab/living_weights/metal"
SPEC_DIR = REPO_ROOT / "lab/living_weights/prism_spec"
QWEN7B_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct"
PY_LW = str(Path(__file__).resolve().parents[5] / ".venv-lw/bin/python")
PY_NF12 = str(Path(__file__).resolve().parents[5] / ".venv-comp-nf12/bin/python")

for _p in (METAL_DIR, SPEC_DIR, EXEC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from diagnose_energy_prefill import GpuTelemetry, encode_ba12_g4, encode_ba12_g4_packed16  # noqa: E402


def _build_h14_kernels() -> dict:
    hdr = """
        #include <metal_stdlib>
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
        inline float4 unpack_bf16x4_hw(uint2 v) {
            return float4(
                (float)as_type<bfloat>((ushort)(v.x & 0xFFFFu)),
                (float)as_type<bfloat>((ushort)(v.x >> 16)),
                (float)as_type<bfloat>((ushort)(v.y & 0xFFFFu)),
                (float)as_type<bfloat>((ushort)(v.y >> 16))
            );
        }
        inline float simd_sum_ordered(float acc) {
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            return acc;
        }
    """

    ctrl_bf16_u4 = mx.fast.metal_kernel(
        name="h14_ctrl_bf16_u4",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=hdr,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            const device uint2* w_u2 = (const device uint2*)(W_u16 + (size_t)row * k_val);
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                uint b = (ch << 7) + lane;
                float4 w0 = unpack_bf16x4(w_u2[b]); float4 x0 = unpack_bf16x4(x_u2[b]);
                acc = fma(w0.x, x0.x, acc); acc = fma(w0.y, x0.y, acc); acc = fma(w0.z, x0.z, acc); acc = fma(w0.w, x0.w, acc);
                float4 w1 = unpack_bf16x4(w_u2[b + 32u]); float4 x1 = unpack_bf16x4(x_u2[b + 32u]);
                acc = fma(w1.x, x1.x, acc); acc = fma(w1.y, x1.y, acc); acc = fma(w1.z, x1.z, acc); acc = fma(w1.w, x1.w, acc);
                float4 w2 = unpack_bf16x4(w_u2[b + 64u]); float4 x2 = unpack_bf16x4(x_u2[b + 64u]);
                acc = fma(w2.x, x2.x, acc); acc = fma(w2.y, x2.y, acc); acc = fma(w2.z, x2.z, acc); acc = fma(w2.w, x2.w, acc);
                float4 w3 = unpack_bf16x4(w_u2[b + 96u]); float4 x3 = unpack_bf16x4(x_u2[b + 96u]);
                acc = fma(w3.x, x3.x, acc); acc = fma(w3.y, x3.y, acc); acc = fma(w3.z, x3.z, acc); acc = fma(w3.w, x3.w, acc);
            }
            acc = simd_sum_ordered(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    def make_ba12(variant: str):
        # variant: "simd", "fastesc", "bfloat"
        unp = "unpack_bf16x4_hw" if variant == "bfloat" else "unpack_bf16x4"
        if variant == "fastesc":
            dec_body = f"""
                bool ok0 = ((m_v.x & 0xFFFFu) != 0u) && ((m_v.x >> 16) != 0u);
                bool ok1 = ((m_v.y & 0xFFFFu) != 0u) && ((m_v.y >> 16) != 0u);
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if (ok0 && ok1) {{
                    uchar4 lb0 = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb0.x, a0.x, lb0.y, b0.x)), as_type<uint>(uchar4(lb0.z, a0.y, lb0.w, b0.y)));
                    uchar4 lb1 = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb1.x, a0.z, lb1.y, b0.z)), as_type<uint>(uchar4(lb1.z, a0.w, lb1.w, b0.w)));
                    uchar4 lb2 = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb2.x, a1.x, lb2.y, b1.x)), as_type<uint>(uchar4(lb2.z, a1.y, lb2.w, b1.y)));
                    uchar4 lb3 = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb3.x, a1.z, lb3.y, b1.z)), as_type<uint>(uchar4(lb3.z, a1.w, lb3.w, b1.w)));
                }} else {{
                    if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x]; else {{ uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }}
                    if ((m_v.x >> 16) == 0u)     v1 = esc_p[lo_v.y]; else {{ uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }}
                    if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z]; else {{ uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }}
                    if ((m_v.y >> 16) == 0u)     v3 = esc_p[lo_v.w]; else {{ uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }}
                }}
            """
        else:
            dec_body = """
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x]; else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                if ((m_v.x >> 16) == 0u)     v1 = esc_p[lo_v.y]; else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z]; else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                if ((m_v.y >> 16) == 0u)     v3 = esc_p[lo_v.w]; else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
            """
        return mx.fast.metal_kernel(
            name=f"h14_ba12_{variant}",
            input_names=["stream", "esc_u2", "hb_arr", "x_u16", "N", "K"],
            output_names=["out"],
            header=hdr,
            source=f"""
                constexpr uint SGS = 8;
                uint lane = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * SGS + sg_id;
                uint n_val = N[0]; uint k_val = K[0];
                if (row >= n_val) return;
                uint chunks = k_val >> 9;
                uint base_x4 = hb_arr[0] * 0x01010101u;
                const device uint2* esc_p = (const device uint2*)esc_u2;
                const device uint2* x_u2 = (const device uint2*)x_u16;
                const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
                float acc = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {{
                    const device uint* cp = base_ptr + ch * 192u;
                    uint4 lo_v = ((const device uint4*)cp)[lane];
                    uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                    {dec_body}
                    uint xbase = (ch << 7) + lane;
                    float4 fx0 = {unp}(x_u2[xbase]);       float4 w0 = {unp}(v0);
                    acc = fma(w0.x, fx0.x, acc); acc = fma(w0.y, fx0.y, acc); acc = fma(w0.z, fx0.z, acc); acc = fma(w0.w, fx0.w, acc);
                    float4 fx1 = {unp}(x_u2[xbase + 32u]); float4 w1 = {unp}(v1);
                    acc = fma(w1.x, fx1.x, acc); acc = fma(w1.y, fx1.y, acc); acc = fma(w1.z, fx1.z, acc); acc = fma(w1.w, fx1.w, acc);
                    float4 fx2 = {unp}(x_u2[xbase + 64u]); float4 w2 = {unp}(v2);
                    acc = fma(w2.x, fx2.x, acc); acc = fma(w2.y, fx2.y, acc); acc = fma(w2.z, fx2.z, acc); acc = fma(w2.w, fx2.w, acc);
                    float4 fx3 = {unp}(x_u2[xbase + 96u]); float4 w3 = {unp}(v3);
                    acc = fma(w3.x, fx3.x, acc); acc = fma(w3.y, fx3.y, acc); acc = fma(w3.z, fx3.z, acc); acc = fma(w3.w, fx3.w, acc);
                }}
                acc = simd_sum_ordered(acc);
                if (lane == 0u) out[row] = (bfloat)acc;
            """,
            ensure_row_contiguous=True,
        )

    return {
        "ctrl_bf16_u4": ctrl_bf16_u4,
        "ba12_simd": make_ba12("simd"),
        "ba12_fastesc": make_ba12("fastesc"),
        "ba12_bfloat": make_ba12("bfloat"),
    }


def _worker_h14(arm: str, layers: int = 3, reps: int = 40) -> dict:
    """Single isolated cold subprocess for ONE H14 arm (ZERO DVFS hysteresis!)."""
    if arm == "nf12":
        import nf12.mlx as nm
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    names = [
        f"model.layers.{li}.{sfx}"
        for li in range(layers)
        for sfx in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
    ]
    ws_bf16 = [sd[n] for n in names]
    mx.eval(*ws_bf16)
    del sd
    total_orig = sum(w.nbytes for w in ws_bf16)
    rng = mx.random.key(42)
    xs = {}
    for w in ws_bf16:
        k = w.shape[1]
        if k not in xs:
            xs[k] = (mx.random.normal((1, k), key=rng) * 0.25).astype(mx.bfloat16)
            mx.eval(xs[k])
    refs = [mx.matmul(xs[w.shape[1]], w.T) for w in ws_bf16]
    mx.eval(*refs)

    u32 = {}
    def get_u32(v):
        if v not in u32:
            a = mx.array([v], dtype=mx.uint32); mx.eval(a); u32[v] = a
        return u32[v]

    if arm == "mlx_bf16":
        fn = lambda: [mx.matmul(xs[w.shape[1]], w.T) for w in ws_bf16]
        res_bytes = total_orig
    elif arm == "ctrl_bf16_u4":
        dk = _build_h14_kernels()
        fn = lambda: [
            dk["ctrl_bf16_u4"](
                inputs=[w.view(mx.uint16), xs[w.shape[1]].view(mx.uint16), get_u32(w.shape[0]), get_u32(w.shape[1])],
                grid=(((w.shape[0] + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, w.shape[0])], output_dtypes=[mx.bfloat16],
            )[0] for w in ws_bf16
        ]
        res_bytes = total_orig
    elif arm == "rex4_cur":
        from rex_core import RexKernelRunner, encode_rex4
        mats = []
        for w in ws_bf16:
            m = encode_rex4(np.array(w.view(mx.uint16)), prefer_512=True)
            mx.eval(*m.arrays.values()); mats.append(m)
        del ws_bf16; gc.collect(); mx.clear_cache()
        runner = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
        res_bytes = sum(m.resident_bytes for m in mats)
        fn = lambda: [runner.linear_b1(xs[m.k].view(mx.uint16), m) for m in mats]
    elif arm.startswith("ba12_"):
        variant = arm[5:]
        mats = []
        for w in ws_bf16:
            m = encode_ba12_g4_packed16(np.array(w.view(mx.uint16)))
            mx.eval(m["stream"], m["esc_u2"], m["hb_arr"]); mats.append(m)
        del ws_bf16; gc.collect(); mx.clear_cache()
        dk = _build_h14_kernels()[arm]
        res_bytes = sum(m["res_bytes"] for m in mats)
        fn = lambda: [
            dk(
                inputs=[m["stream"], m["esc_u2"], m["hb_arr"], xs[m["k"]].view(mx.uint16), get_u32(m["n"]), get_u32(m["k"])],
                grid=(((m["n"] + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, m["n"])], output_dtypes=[mx.bfloat16],
            )[0] for m in mats
        ]
    elif arm in ("e1m7_def", "e1m7_u4"):
        from mxfp4_e1m7 import E1M7Runner, encode_mxfp4_e1m7
        mats = [encode_mxfp4_e1m7(w) for w in ws_bf16]
        del ws_bf16; gc.collect(); mx.clear_cache()
        runner = E1M7Runner(use_u4=(arm == "e1m7_u4"))
        res_bytes = sum(m.resident_bytes for m in mats)
        fn = lambda: [runner.linear_verify(xs[m.k], m) for m in mats]
    elif arm == "nf12":
        nws = [nm.encode(w) for w in ws_bf16]
        del ws_bf16; gc.collect(); mx.clear_cache()
        res_bytes = sum(nw.nbytes for nw in nws)
        fn = lambda: [nm.linear(xs[nw.shape[1]], nw) for nw in nws]
    else:
        raise ValueError(arm)

    # Warmup (compile kernels) + check exactness
    for _ in range(3):
        outs = fn()
        mx.eval(*outs)
    mx.synchronize()
    diffs = sum(int(mx.sum(r.view(mx.uint16) != o.view(mx.uint16)).item()) for r, o in zip(refs, outs))

    # Cool down 2.0s so DVFS resets cleanly to P1!
    time.sleep(2.0)
    tel = GpuTelemetry()
    i0 = tel.snap(); time.sleep(0.3); idle = tel.delta(i0, tel.snap())
    s0 = tel.snap()
    t0 = time.perf_counter()
    for _ in range(reps):
        outs = fn()
        mx.eval(*outs)
    mx.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
    met = tel.delta(s0, tel.snap())
    return {
        "arm": arm,
        "bpw": round(res_bytes * 16.0 / total_orig, 3),
        "ring_ms": round(dt_ms, 3),
        "eff_orig_gbs": round((total_orig / 1e9) / (dt_ms / 1e3), 1),
        "idle_w": round(idle["gpu_w"], 2),
        "gpu_w": round(met["gpu_w"], 2),
        "gpu_mj_per_ring": round((met["gpu_j"] / reps) * 1000.0, 2),
        "gpu_mj_above_idle": round(max(0.0, met["gpu_j"] - idle["gpu_w"] * met["dt_s"]) / reps * 1000.0, 2),
        "pstate_active": met["pstate_pct_active"],
        "bit_diffs": diffs,
    }


def run_h14_isolated(layers: int = 3, reps: int = 40) -> list[dict]:
    print("=== H14: Cold-Isolated Subprocess Energy + DVFS P-State Suite ===")
    arms = [
        ("mlx_bf16", PY_LW),
        ("ctrl_bf16_u4", PY_LW),
        ("rex4_cur", PY_LW),
        ("ba12_simd", PY_LW),
        ("ba12_fastesc", PY_LW),
        ("ba12_bfloat", PY_LW),
        ("e1m7_def", PY_LW),
        ("e1m7_u4", PY_LW),
        ("nf12", PY_NF12),
    ]
    rows = []
    for arm, py in arms:
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        out = subprocess.check_output(
            [py, __file__, "--worker-h14", arm, "--layers", str(layers), "--reps", str(reps)],
            env=env, text=True,
        ).strip().splitlines()[-1]
        rec = json.loads(out)
        print(f"  {rec['arm']:14s} | {rec['bpw']:6.3f} b/w | {rec['ring_ms']:6.3f} ms | {rec['eff_orig_gbs']:5.1f} GB/s | {rec['gpu_w']:5.2f} W (idle {rec['idle_w']:.2f}) | {rec['gpu_mj_per_ring']:6.2f} mJ | diffs={rec['bit_diffs']:3d} | {rec['pstate_active']}")
        rows.append(rec)
    return rows


def _build_h15_kernels() -> dict:
    # Direct-to-NAX register-MMA kernel for BA12-G4 (NO W_tg, NO K-loop barriers!)
    # Matches Apple M5 Max steel_gemm_thin_nax BK=64 K-order:
    #   KS=1 (or 2/4) groups of 16x32, lane l holds sc = nax_coord() -> 4 contiguous K elems = ONE BA12-G4 group!
    nax_hdr = """
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        #include <metal_simdgroup>
        using namespace metal;
        using namespace mpp::tensor_ops;

        inline short2 nax_coord() {
            const ushort lid = __metal_get_thread_index_in_simdgroup(ushort());
            const short qid = lid >> 2;
            const short fm = ((qid & 4) | ((lid >> 1) & 3));
            const short fn = ((qid & 2) | (lid & 1)) * 4;
            return short2{fn, fm};
        }
        inline uint2 ba12_dec_g4_u2(uint lo, uint m, uint base_x2, const device uint2* esc_p) {
            if (m == 0u) return esc_p[lo];
            uint a = (m & 0x8787u) + base_x2;
            uint b = (((m << 1) & 0x8080u) | ((m >> 3) & 0x0707u)) + base_x2;
            uchar4 lb = as_type<uchar4>(lo);
            uchar2 ab = as_type<uchar2>((ushort)a);
            uchar2 bb = as_type<uchar2>((ushort)b);
            return uint2(
                as_type<uint>(uchar4(lb.x, ab.x, lb.y, bb.x)),
                as_type<uint>(uchar4(lb.z, ab.y, lb.w, bb.y))
            );
        }
    """

    def make_direct_nax16(ks: int = 1):
        # 4 SGs per TG along N (ks==1) or splitting K (ks==2 or 4):
        # Note: in BA12-G4 (non-transposed chunk: 128 u32 lo + 64 u32 meta = 192 u32 / 512w),
        # group g = (ch<<7) + ((k_within)>>2) gives direct O(1) random access to 4 contiguous K weights!
        nsg = 4
        return mx.fast.metal_kernel(
            name=f"h15_ba12_direct_nax16_ks{ks}",
            input_names=["stream", "esc_u2", "hb_arr", "x_u16", "M", "N", "K"],
            output_names=["out"],
            header=nax_hdr,
            source=f"""
                constexpr uint KS = {ks};
                constexpr uint NSG = {nsg};
                constexpr uint SN = NSG / KS; // row-tiles of BN=32 per TG
                constexpr uint BK = 64;       // matches Apple steel_gemm_thin_nax BK=64!
                uint sg_id = simdgroup_index_in_threadgroup;
                uint k_grp = sg_id / SN;
                uint sn_id = sg_id % SN;
                uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
                uint n_base = (threadgroup_position_in_grid.x * SN + sn_id) * 32u;
                if (n_base >= n_val) return;
                uint base_x2 = hb_arr[0] * 0x0101u;
                uint chunks = k_val >> 9;
                uint row_stride = chunks * 192u;
                const device uint2* esc_p = (const device uint2*)esc_u2;
                short2 sc = nax_coord(); // sc.x in {{0,4,8,12}}, sc.y in {{0..7}}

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

                uint k_iters = (k_val + BK * KS - 1u) / (BK * KS);
                for (uint it = 0; it < k_iters; it++) {{
                    uint k_blk = (it * KS + k_grp) * BK;
                    if (k_blk >= k_val) continue;
                    #pragma unroll
                    for (uint kk = 0; kk < BK; kk += 16u) {{
                        uint col = k_blk + kk + (uint)sc.x;
                        uint ch = col >> 9;
                        uint g_in_ch = (col & 511u) >> 2; // 0..127!
                        // Load A (M <= 16) straight into ct_a registers
                        uint gm0 = (uint)sc.y;
                        uint gm1 = gm0 + 8u;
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

                        // Load B (4 rows x 4 cols per lane) straight from compressed BA12-G4 into ct_b! ZERO W_tg, ZERO barriers!
                        #pragma unroll
                        for (uint hf = 0; hf < 2u; hf++) {{
                            uint bo = hf * 8u;
                            uint gn0 = n_base + hf * 16u + (uint)sc.y;
                            uint gn1 = gn0 + 8u;
                            uint2 bv0 = uint2(0u, 0u);
                            uint2 bv1 = uint2(0u, 0u);
                            if (gn0 < n_val) {{
                                const device uint* cp = stream + (size_t)gn0 * row_stride + ch * 192u;
                                uint lo = cp[g_in_ch];
                                uint m = (uint)((const device ushort*)(cp + 128u))[g_in_ch];
                                bv0 = ba12_dec_g4_u2(lo, m, base_x2, esc_p);
                            }}
                            if (gn1 < n_val) {{
                                const device uint* cp = stream + (size_t)gn1 * row_stride + ch * 192u;
                                uint lo = cp[g_in_ch];
                                uint m = (uint)((const device ushort*)(cp + 128u))[g_in_ch];
                                bv1 = ba12_dec_g4_u2(lo, m, base_x2, esc_p);
                            }}
                            ct_b[bo + 0] = as_type<bfloat>((ushort)(bv0.x & 0xFFFFu)); ct_b[bo + 1] = as_type<bfloat>((ushort)(bv0.x >> 16));
                            ct_b[bo + 2] = as_type<bfloat>((ushort)(bv0.y & 0xFFFFu)); ct_b[bo + 3] = as_type<bfloat>((ushort)(bv0.y >> 16));
                            ct_b[bo + 4] = as_type<bfloat>((ushort)(bv1.x & 0xFFFFu)); ct_b[bo + 5] = as_type<bfloat>((ushort)(bv1.x >> 16));
                            ct_b[bo + 6] = as_type<bfloat>((ushort)(bv1.y & 0xFFFFu)); ct_b[bo + 7] = as_type<bfloat>((ushort)(bv1.y >> 16));
                        }}
                        op.run(ct_a, ct_b, ct_c);
                    }}
                }}

                if constexpr (KS > 1) {{
                    threadgroup float C_red[KS * SN * 16 * 32];
                    #pragma unroll
                    for (uint hf = 0; hf < 2u; hf++) {{
                        uint bo = hf * 8u; uint gn = hf * 16u + (uint)sc.x;
                        for (uint c = 0; c < 4u; c++) {{
                            C_red[((k_grp * SN + sn_id) * 16u + (uint)sc.y) * 32u + gn + c] = ct_c[bo + c];
                            C_red[((k_grp * SN + sn_id) * 16u + (uint)sc.y + 8u) * 32u + gn + c] = ct_c[bo + 4u + c];
                        }}
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (k_grp == 0u) {{
                        uint gm0 = (uint)sc.y; uint gm1 = gm0 + 8u;
                        #pragma unroll
                        for (uint hf = 0; hf < 2u; hf++) {{
                            uint bo = hf * 8u; uint gn = hf * 16u + (uint)sc.x;
                            for (uint c = 0; c < 4u; c++) {{
                                float s0 = ct_c[bo + c]; float s1 = ct_c[bo + 4u + c];
                                for (uint g = 1u; g < KS; g++) {{
                                    s0 += C_red[((g * SN + sn_id) * 16u + gm0) * 32u + gn + c];
                                    s1 += C_red[((g * SN + sn_id) * 16u + gm1) * 32u + gn + c];
                                }}
                                if (gm0 < m_val && n_base + gn + c < n_val) out[(size_t)gm0 * n_val + n_base + gn + c] = (bfloat)s0;
                                if (gm1 < m_val && n_base + gn + c < n_val) out[(size_t)gm1 * n_val + n_base + gn + c] = (bfloat)s1;
                            }}
                        }}
                    }}
                }} else {{
                    uint gm0 = (uint)sc.y; uint gm1 = gm0 + 8u;
                    #pragma unroll
                    for (uint hf = 0; hf < 2u; hf++) {{
                        uint bo = hf * 8u; uint gn = n_base + hf * 16u + (uint)sc.x;
                        for (uint c = 0; c < 4u; c++) {{
                            if (gm0 < m_val && gn + c < n_val) out[(size_t)gm0 * n_val + gn + c] = (bfloat)ct_c[bo + c];
                            if (gm1 < m_val && gn + c < n_val) out[(size_t)gm1 * n_val + gn + c] = (bfloat)ct_c[bo + 4u + c];
                        }}
                    }}
                }}
            """,
            ensure_row_contiguous=True,
        )

    ba12_dec_slab = mx.fast.metal_kernel(
        name="h15_ba12_dec_slab_str",
        input_names=["stream", "esc_u2", "hb_arr", "row_start", "n_slab", "K"],
        output_names=["out_u16"],
        header="""
            #include <metal_stdlib>
            using namespace metal;
        """,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * SGS + sg_id;
            uint ns = n_slab[0];
            if (lr >= ns) return;
            uint row = row_start[0] + lr;
            uint k_val = K[0];
            uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)lr * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x]; else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                if ((m_v.x >> 16) == 0u)     v1 = esc_p[lo_v.y]; else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z]; else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                if ((m_v.y >> 16) == 0u)     v3 = esc_p[lo_v.w]; else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
                uint db = (ch << 7) + lane;
                dst[db] = v0; dst[db + 32u] = v1; dst[db + 64u] = v2; dst[db + 96u] = v3;
            }
        """,
        ensure_row_contiguous=True,
    )

    return {
        "nax_ks1": make_direct_nax16(1),
        "nax_ks2": make_direct_nax16(2),
        "nax_ks4": make_direct_nax16(4),
        "ba12_dec_slab": ba12_dec_slab,
    }


def run_h15_prefill() -> list[dict]:
    print("\n=== H15: Direct-to-NAX (0 scratch, BK=64) & SLC-Tiled BA12 (0 sync) ===")
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    shapes = [
        ("q_proj", sd["model.layers.0.self_attn.q_proj.weight"]),
        ("gate_proj", sd["model.layers.0.mlp.gate_proj.weight"]),
        ("down_proj", sd["model.layers.0.mlp.down_proj.weight"]),
    ]
    for _, w in shapes:
        mx.eval(w)
    del sd

    hk = _build_h15_kernels()
    out = []
    for name, w in shapes:
        n, k = w.shape
        np_w = np.array(w.view(mx.uint16))
        ba_str = encode_ba12_g4(np_w)
        ba_p16 = encode_ba12_g4_packed16(np_w)
        mx.eval(ba_str["stream"], ba_str["esc_u2"], ba_str["hb_arr"], ba_p16["stream"], ba_p16["esc_u2"], ba_p16["hb_arr"])
        n_a = mx.array([n], dtype=mx.uint32); k_a = mx.array([k], dtype=mx.uint32)
        mx.eval(n_a, k_a)

        for m in (14, 128):
            x = (mx.random.normal((m, k), key=mx.random.key(55 + m)) * 0.25).astype(mx.bfloat16)
            m_a = mx.array([m], dtype=mx.uint32)
            mx.eval(x, m_a)
            ref = mx.matmul(x, w.T); mx.eval(ref)

            def bench(fn, reps=25):
                y = fn(); mx.eval(y); mx.synchronize()
                d = int(mx.sum(ref.view(mx.uint16) != y.view(mx.uint16)).item())
                ma = float(mx.max(mx.abs(ref.astype(mx.float32) - y.astype(mx.float32))).item())
                t0 = time.perf_counter()
                for _ in range(reps):
                    mx.eval(fn())
                mx.synchronize()
                return (time.perf_counter() - t0) * 1000.0 / reps, d, ma

            tm_mlx, _, _ = bench(lambda: mx.matmul(x, w.T))
            rec = {"layer": name, "m": m, "mlx_ms": round(tm_mlx, 3)}
            if m <= 16:
                for ks in (1, 2, 4):
                    sn = 4 // ks
                    gx = ((n + 32 * sn - 1) // (32 * sn)) * 128
                    tm, d, ma = bench(lambda k_=f"nax_ks{ks}", gx_=gx: hk[k_](
                        inputs=[ba_str["stream"], ba_str["esc_u2"], ba_str["hb_arr"], x.view(mx.uint16), m_a, n_a, k_a],
                        grid=(gx_, 1, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(m, n)], output_dtypes=[mx.bfloat16],
                    )[0])
                    rec[f"direct_nax_ks{ks}_ms"] = round(tm, 3)
                    rec[f"direct_nax_ks{ks}_diffs"] = d
                    rec[f"direct_nax_ks{ks}_abs"] = round(ma, 5)
            # SLC-tiled BA12 (no per-slab eval sync!)
            for mb in (8, 16, 32):
                cap = mb * 1024 * 1024
                ns_max = max(128, (cap // (k * 2)) & ~127)
                slabs = []
                for rs in range(0, n, ns_max):
                    ns = min(ns_max, n - rs)
                    slabs.append((mx.array([rs], dtype=mx.uint32), mx.array([ns], dtype=mx.uint32), ((ns + 7) // 8) * 256, ns))
                mx.eval(*[a for s in slabs for a in s[:2]])

                def run_slc(sl=slabs):
                    parts = []
                    for rs_a, ns_a, gxs, ns in sl:
                        ws = hk["ba12_dec_slab"](
                            inputs=[ba_p16["stream"], ba_p16["esc_u2"], ba_p16["hb_arr"], rs_a, ns_a, k_a],
                            grid=(gxs, 1, 1), threadgroup=(256, 1, 1),
                            output_shapes=[(ns, k)], output_dtypes=[mx.uint16],
                        )[0].view(mx.bfloat16)
                        parts.append(mx.matmul(x, ws.T))
                    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)

                tm, d, ma = bench(run_slc)
                rec[f"slc_{mb}mb_ms"] = round(tm, 3)
                rec[f"slc_{mb}mb_diffs"] = d
            print(f"  {name:10s} M={m:3d} | mlx={tm_mlx:.3f}ms | " + " ".join(
                f"{k}={v}" for k, v in rec.items() if k not in ("layer", "m", "mlx_ms") and not k.endswith("_abs")
            ))
            out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-h14", type=str, default="")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--out", type=str, default=str(EXEC_DIR / "h14_h15_results.json"))
    args = ap.parse_args()

    if args.worker_h14:
        print(json.dumps(_worker_h14(args.worker_h14, args.layers, args.reps)))
        return

    res = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "h14_isolated": run_h14_isolated(args.layers, args.reps),
        "h15_prefill": run_h15_prefill(),
    }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
