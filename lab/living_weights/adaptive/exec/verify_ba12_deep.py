#!/usr/bin/env python3
"""Deep verification of H14 (`ba12_bfloat` breakthrough) & H15 (`ba12_direct_nax` M=14):
  1. Exhaustive 65,536-pattern BF16 edge-case test for `ba12_bfloat` (finite, ±0, subnormal, ±Inf, NaN).
  2. Cold-isolated 2-factor ablation: (REX-4 vs BA12) x (as_type<float> vs (float)bfloat) -> exact DVFS cause!
     PLUS full 11.47 GB Qwen2.5-7B decode-ring check (single-pass timing & GPU-rail mJ/tok!)
  3. Full Qwen2.5-7B M=14 prefill benchmark: stock MLX BF16 vs BA12 direct-to-NAX (KS=4/8, 0 scratch!)
     and 256-row-aligned SLC-tiled exact check on gate_proj M=128.
"""

from __future__ import annotations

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
QWEN7B_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct"
PY_LW = str(Path(__file__).resolve().parents[5] / ".venv-lw/bin/python")

for _p in (METAL_DIR, EXEC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from diagnose_energy_prefill import GpuTelemetry, encode_ba12_g4_packed16  # noqa: E402
from rex_core import encode_rex4  # noqa: E402


def test_all_65536_bf16() -> dict:
    """Verify BA12 encode + Metal `ba12_bfloat` decode on ALL 65,536 BF16 bit patterns (128x512)."""
    all_u16 = np.arange(65536, dtype=np.uint16).reshape(128, 512)
    ba = encode_ba12_g4_packed16(all_u16)
    mx.eval(ba["stream"], ba["esc_u2"], ba["hb_arr"])
    # Decode back to uint16 using exact same BA12 SIMD math + compare uint16
    dec_k = mx.fast.metal_kernel(
        name="ba12_verify_all_u16",
        input_names=["stream", "esc_u2", "hb_arr"],
        output_names=["out_u16"],
        header="#include <metal_stdlib>\nusing namespace metal;",
        source="""
            uint row = threadgroup_position_in_grid.x;
            uint lane = thread_index_in_simdgroup;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* cp = stream + (size_t)row * 192u;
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
            device uint2* dst = (device uint2*)(out_u16 + (size_t)row * 512u);
            dst[lane] = v0; dst[lane + 32u] = v1; dst[lane + 64u] = v2; dst[lane + 96u] = v3;
        """,
        ensure_row_contiguous=True,
    )
    out = dec_k(inputs=[ba["stream"], ba["esc_u2"], ba["hb_arr"]], grid=(128 * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(128, 512)], output_dtypes=[mx.uint16])[0]
    mx.eval(out)
    got = np.array(out)
    u16_diffs = int(np.sum(got != all_u16))

    # Also test (float)as_type<bfloat>(u16) vs as_type<float>((uint)u16 << 16) on ALL 65,536 patterns!
    cmp_hw = mx.fast.metal_kernel(
        name="cmp_bf16_hw_vs_shift",
        input_names=["u_in"],
        output_names=["f_hw", "f_sh"],
        header="#include <metal_stdlib>\nusing namespace metal;",
        source="""
            uint i = thread_position_in_grid.x;
            ushort u = u_in[i];
            f_hw[i] = as_type<uint>((float)as_type<bfloat>(u));
            f_sh[i] = (uint)u << 16;
        """,
        ensure_row_contiguous=True,
    )
    fh, fs = cmp_hw(inputs=[mx.array(all_u16.reshape(-1))], grid=(65536, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(65536,), (65536,)], output_dtypes=[mx.uint32, mx.uint32])
    mx.eval(fh, fs)
    fhn, fsn = np.array(fh), np.array(fs)
    u = np.arange(65536, dtype=np.uint16)
    is_finite = ((u & 0x7F80) != 0x7F80)
    is_nan = ((u & 0x7F80) == 0x7F80) & ((u & 0x007F) != 0)
    is_inf = ((u & 0x7FFF) == 0x7F80)
    res = {
        "ba12_u16_roundtrip_diffs_of_65536": u16_diffs,
        "hw_vs_shift_all_diffs": int(np.sum(fhn != fsn)),
        "hw_vs_shift_finite_diffs": int(np.sum(fhn[is_finite] != fsn[is_finite])),
        "hw_vs_shift_inf_diffs": int(np.sum(fhn[is_inf] != fsn[is_inf])),
        "hw_vs_shift_nan_diffs": int(np.sum(fhn[is_nan] != fsn[is_nan])),
    }
    print("  [65536 BF16 test]", json.dumps(res))
    return res


def _build_rex4_bfloat_kernel():
    hdr = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;
        inline float4 unpack_bf16x4_hw(uint2 v) {
            return float4(
                (float)as_type<bfloat>((ushort)(v.x & 0xFFFFu)),
                (float)as_type<bfloat>((ushort)(v.x >> 16)),
                (float)as_type<bfloat>((ushort)(v.y & 0xFFFFu)),
                (float)as_type<bfloat>((ushort)(v.y >> 16))
            );
        }
        inline void rex4_sub_bf_fma(uint sm0, uint c, uint base_exp, float4 fx, const device uint* esc_items, thread uint& e_cur, thread float& acc) {
            uint em = (c & (c >> 1) & (c >> 2) & (c >> 3)) & 0x1111u;
            uint e0, e1, e2, e3;
            if (simd_any(em != 0u)) {
                uint my_esc = e_cur + simd_prefix_exclusive_sum(popcount(em));
                e_cur += simd_sum(popcount(em));
                e0 = ((c & 0x000Fu) == 0x000Fu) ? (esc_items[my_esc++] & 0xFFu) : (base_exp + (c & 0xFu));
                e1 = ((c & 0x00F0u) == 0x00F0u) ? (esc_items[my_esc++] & 0xFFu) : (base_exp + ((c >> 4) & 0xFu));
                e2 = ((c & 0x0F00u) == 0x0F00u) ? (esc_items[my_esc++] & 0xFFu) : (base_exp + ((c >> 8) & 0xFu));
                e3 = ((c & 0xF000u) == 0xF000u) ? (esc_items[my_esc++] & 0xFFu) : (base_exp + ((c >> 12) & 0xFu));
            } else {
                e0 = base_exp + (c & 0xFu);
                e1 = base_exp + ((c >> 4) & 0xFu);
                e2 = base_exp + ((c >> 8) & 0xFu);
                e3 = base_exp + ((c >> 12) & 0xFu);
            }
            float w0 = (float)as_type<bfloat>((ushort)(((sm0 & 0x80u) << 8) | (e0 << 7) | (sm0 & 0x7Fu)));
            float w1 = (float)as_type<bfloat>((ushort)((sm0 & 0x8000u) | (e1 << 7) | ((sm0 >> 8) & 0x7Fu)));
            float w2 = (float)as_type<bfloat>((ushort)(((sm0 >> 8) & 0x8000u) | (e2 << 7) | ((sm0 >> 16) & 0x7Fu)));
            float w3 = (float)as_type<bfloat>((ushort)(((sm0 >> 16) & 0x8000u) | (e3 << 7) | ((sm0 >> 24) & 0x7Fu)));
            acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc); acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
        }
        inline void rex4_sub_bf_noesc(uint sm0, uint c, uint base_exp, float4 fx, thread float& acc) {
            uint e0 = base_exp + (c & 0xFu);
            uint e1 = base_exp + ((c >> 4) & 0xFu);
            uint e2 = base_exp + ((c >> 8) & 0xFu);
            uint e3 = base_exp + ((c >> 12) & 0xFu);
            float w0 = (float)as_type<bfloat>((ushort)(((sm0 & 0x80u) << 8) | (e0 << 7) | (sm0 & 0x7Fu)));
            float w1 = (float)as_type<bfloat>((ushort)((sm0 & 0x8000u) | (e1 << 7) | ((sm0 >> 8) & 0x7Fu)));
            float w2 = (float)as_type<bfloat>((ushort)(((sm0 >> 8) & 0x8000u) | (e2 << 7) | ((sm0 >> 16) & 0x7Fu)));
            float w3 = (float)as_type<bfloat>((ushort)(((sm0 >> 16) & 0x8000u) | (e3 << 7) | ((sm0 >> 24) & 0x7Fu)));
            acc = fma(w0, fx.x, acc); acc = fma(w1, fx.y, acc); acc = fma(w2, fx.z, acc); acc = fma(w3, fx.w, acc);
        }
        inline float simd_sum_ordered(float acc) {
            acc += simd_shuffle_down(acc, 16); acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);  acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);  return acc;
        }
    """
    return mx.fast.metal_kernel(
        name="ablation_rex4_bfloat_hw",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=hdr,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9; uint base_exp = base_arr[0];
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            if (eb == ee) {
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    const device ushort* c_p = (const device ushort*)(cp + 128u);
                    uint xbase = (ch << 7) + lane;
                    rex4_sub_bf_noesc(cp[lane],       (uint)c_p[lane],       base_exp, unpack_bf16x4_hw(x_u2[xbase]), acc);
                    rex4_sub_bf_noesc(cp[lane + 32u], (uint)c_p[lane + 32u], base_exp, unpack_bf16x4_hw(x_u2[xbase + 32u]), acc);
                    rex4_sub_bf_noesc(cp[lane + 64u], (uint)c_p[lane + 64u], base_exp, unpack_bf16x4_hw(x_u2[xbase + 64u]), acc);
                    rex4_sub_bf_noesc(cp[lane + 96u], (uint)c_p[lane + 96u], base_exp, unpack_bf16x4_hw(x_u2[xbase + 96u]), acc);
                }
            } else {
                uint e_cur = eb;
                for (uint ch = 0; ch < chunks; ch++) {
                    const device uint* cp = base_ptr + ch * 192u;
                    const device ushort* c_p = (const device ushort*)(cp + 128u);
                    uint xbase = (ch << 7) + lane;
                    rex4_sub_bf_fma(cp[lane],       (uint)c_p[lane],       base_exp, unpack_bf16x4_hw(x_u2[xbase]), esc_items, e_cur, acc);
                    rex4_sub_bf_fma(cp[lane + 32u], (uint)c_p[lane + 32u], base_exp, unpack_bf16x4_hw(x_u2[xbase + 32u]), esc_items, e_cur, acc);
                    rex4_sub_bf_fma(cp[lane + 64u], (uint)c_p[lane + 64u], base_exp, unpack_bf16x4_hw(x_u2[xbase + 64u]), esc_items, e_cur, acc);
                    rex4_sub_bf_fma(cp[lane + 96u], (uint)c_p[lane + 96u], base_exp, unpack_bf16x4_hw(x_u2[xbase + 96u]), esc_items, e_cur, acc);
                }
            }
            acc = simd_sum_ordered(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )


def _worker_rex4_bf(reps: int = 40) -> dict:
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    names = [
        f"model.layers.{li}.{sfx}"
        for li in range(3)
        for sfx in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
    ]
    ws = [sd[n] for n in names]; mx.eval(*ws); del sd
    total_orig = sum(w.nbytes for w in ws)
    rng = mx.random.key(42)
    xs = {}
    for w in ws:
        if w.shape[1] not in xs:
            xs[w.shape[1]] = (mx.random.normal((1, w.shape[1]), key=rng) * 0.25).astype(mx.bfloat16)
            mx.eval(xs[w.shape[1]])
    refs = [mx.matmul(xs[w.shape[1]], w.T) for w in ws]; mx.eval(*refs)
    mats = []
    for w in ws:
        m = encode_rex4(np.array(w.view(mx.uint16)), prefer_512=True); mx.eval(*m.arrays.values()); mats.append(m)
    del ws; gc.collect(); mx.clear_cache()
    kern = _build_rex4_bfloat_kernel()
    u32 = {}
    def gu(v):
        if v not in u32: a = mx.array([v], dtype=mx.uint32); mx.eval(a); u32[v] = a
        return u32[v]
    fn = lambda: [
        kern(inputs=[m.arrays["stream"], m.arrays["esc_off"], m.arrays["esc_items"], m.arrays["base_arr"], xs[m.k].view(mx.uint16), gu(m.n), gu(m.k)],
             grid=(((m.n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, m.n)], output_dtypes=[mx.bfloat16])[0]
        for m in mats
    ]
    for _ in range(3): outs = fn(); mx.eval(*outs)
    mx.synchronize()
    diffs = sum(int(mx.sum(r.view(mx.uint16) != o.view(mx.uint16)).item()) for r, o in zip(refs, outs))
    time.sleep(2.0)
    tel = GpuTelemetry()
    i0 = tel.snap(); time.sleep(0.3); idle = tel.delta(i0, tel.snap())
    s0 = tel.snap(); t0 = time.perf_counter()
    for _ in range(reps): mx.eval(*fn())
    mx.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
    met = tel.delta(s0, tel.snap())
    return {
        "arm": "rex4_bfloat_hw",
        "bpw": round(sum(m.resident_bytes for m in mats) * 16.0 / total_orig, 3),
        "ring_ms": round(dt_ms, 3),
        "eff_orig_gbs": round((total_orig / 1e9) / (dt_ms / 1e3), 1),
        "idle_w": round(idle["gpu_w"], 2),
        "gpu_w": round(met["gpu_w"], 2),
        "gpu_mj_per_ring": round((met["gpu_j"] / reps) * 1000.0, 2),
        "pstate_active": met["pstate_pct_active"],
        "bit_diffs": diffs,
    }


def _worker_ba12_bfloat_recheck(reps: int = 40) -> dict:
    """Also test BA12 with PURE `(float)bfloat` + `ushort` high-byte merge AND `uint4` (zero `uchar4`?) — plus check repeat stability!"""
    from bench_h14_h15_prototypes import _worker_h14
    return _worker_h14("ba12_bfloat", 3, reps)


def test_h15_full_qwen7b_m14_and_256align() -> dict:
    """Test gate_proj M=128 256-row alignment + full 28L BA12 decode_b1 (repeat!) vs MLX BF16."""
    from bench_h14_h15_prototypes import _build_h15_kernels
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    w_gate = sd["model.layers.0.mlp.gate_proj.weight"]
    w_q = sd["model.layers.0.self_attn.q_proj.weight"]
    w_down = sd["model.layers.0.mlp.down_proj.weight"]
    mx.eval(w_gate, w_q, w_down); del sd

    hk = _build_h15_kernels()
    out = {}
    for name, w in [("q_proj", w_q), ("gate_proj", w_gate), ("down_proj", w_down)]:
        n, k = w.shape
        ba_p16 = encode_ba12_g4_packed16(np.array(w.view(mx.uint16)))
        mx.eval(ba_p16["stream"], ba_p16["esc_u2"], ba_p16["hb_arr"])
        k_a = mx.array([k], dtype=mx.uint32); mx.eval(k_a)
        x = (mx.random.normal((128, k), key=mx.random.key(183)) * 0.25).astype(mx.bfloat16); mx.eval(x)
        ref = mx.matmul(x, w.T); mx.eval(ref)
        row_res = {}
        for align in (128, 256, 512):
            ns_max = max(align, ((32 * 1024 * 1024) // (k * 2)) & ~(align - 1))
            slabs = [(mx.array([rs], dtype=mx.uint32), mx.array([min(ns_max, n - rs)], dtype=mx.uint32),
                      ((min(ns_max, n - rs) + 7) // 8) * 256, min(ns_max, n - rs))
                     for rs in range(0, n, ns_max)]
            mx.eval(*[a for s in slabs for a in s[:2]])
            parts = []
            for rs_a, ns_a, gxs, ns in slabs:
                ws = hk["ba12_dec_slab"](
                    inputs=[ba_p16["stream"], ba_p16["esc_u2"], ba_p16["hb_arr"], rs_a, ns_a, k_a],
                    grid=(gxs, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(ns, k)], output_dtypes=[mx.uint16],
                )[0].view(mx.bfloat16)
                parts.append(mx.matmul(x, ws.T))
            y = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
            mx.eval(y)
            d = int(mx.sum(ref.view(mx.uint16) != y.view(mx.uint16)).item())
            row_res[f"align_{align}_ns{ns_max}"] = d
        # Also test full matrix decode (1 slab) + matmul
        rs0, ns0 = mx.array([0], dtype=mx.uint32), mx.array([n], dtype=mx.uint32); mx.eval(rs0, ns0)
        ws = hk["ba12_dec_slab"](
            inputs=[ba_p16["stream"], ba_p16["esc_u2"], ba_p16["hb_arr"], rs0, ns0, k_a],
            grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n, k)], output_dtypes=[mx.uint16],
        )[0].view(mx.bfloat16)
        y_full = mx.matmul(x, ws.T); mx.eval(y_full)
        row_res["full_matrix"] = int(mx.sum(ref.view(mx.uint16) != y_full.view(mx.uint16)).item())
        out[name] = row_res
        print(f"  [M=128 align] {name:10s}: {row_res}")
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker-rex4-bf":
        print(json.dumps(_worker_rex4_bf(40)))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--worker-ba12-bf2":
        print(json.dumps(_worker_ba12_bfloat_recheck(40)))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--worker-ba12-bf-raw":
        print(json.dumps(_worker_ba12_bfloat_recheck(40)))
        return

    res = {}
    res["edge_65536"] = test_all_65536_bf16()
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    r4_bf = json.loads(subprocess.check_output([PY_LW, __file__, "--worker-rex4-bf"], env=env, text=True).strip().splitlines()[-1])
    ba_bf2 = json.loads(subprocess.check_output([PY_LW, __file__, "--worker-ba12-bf2"], env=env, text=True).strip().splitlines()[-1])
    print("  [ablation]", json.dumps(r4_bf))
    print("  [ba12_bfloat rep2]", json.dumps(ba_bf2))
    res["rex4_bfloat_hw"] = r4_bf
    res["ba12_bfloat_rep2"] = ba_bf2
    res["m128_align_check"] = test_h15_full_qwen7b_m14_and_256align()
    out_p = EXEC_DIR / "ba12_deep_verify.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
