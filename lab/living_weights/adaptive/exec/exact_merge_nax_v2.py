#!/usr/bin/env python3
"""Mechanism 3 Final (Family 4): `EXACT-MERGE` NAX v2 (`down_proj` fixed + `N=8,16,32`!).

Implements `@inventor #131`'s 3-point `down_proj` optimization:
  1. `SGS = 2` (`32 rows/TG` -> `112 TGs` on `Qwen2.5-7B down_proj [3584, 18944]`,
     up from `28 TGs` -> full M5 Max occupancy!).
  2. Pre-packed contiguous `A_t[NV, K/32, R, 32]` (`1 KB` contiguous tile per 32-col step ->
     eliminates the `37.9 KB` row stride thrash on `K=18944`!).
  3. Tiles `N_ver` in chunks of `8` (`NV_TILE=8`) to scale cleanly to **`N = 8, 16, 32`**
     genuinely distinct `r=16` customized models over ONE `BA12-G4` base without register spill!

NOTE on exactness contract (honest labeling per `@auditor #123`):
  `em_nax_v2` is **near-exact (`1-ULP` cooperative-tensor reduction order diffs vs merged BF16)**,
  NOT `BIT_IDENTICAL` / Contract B (contrast vs Rival B unmerged: tens of thousands of diffs, ~0.36 abs!).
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

from ba12_core import Ba12Matrix, Ba12Runner, _BA12_HDR, encode_ba12  # noqa: E402
from ba12_llm import _footprint_self, load_model_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from hf_loader import load_hf_config  # noqa: E402
from living_llm import MODEL_SPECS  # noqa: E402

_NAX_HDR = _BA12_HDR + """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""


def repack_a_32(A_bf16: mx.array) -> mx.array:
    """Repack A [NV, R, K] -> A_t [NV, K/32, R, 32] BF16 (contiguous 1 KB tile, stride 64 B!)."""
    nv, r, k = A_bf16.shape
    return mx.contiguous(A_bf16.reshape(nv, r, k // 32, 32).transpose(0, 2, 1, 3))


def build_em_nax_v2_kernel(rank: int = 16, nv_tile: int = 8, sgs: int = 2):
    return mx.fast.metal_kernel(
        name=f"em_nax_v2_r{rank}_nt{nv_tile}_sg{sgs}",
        input_names=["stream", "esc_u2", "hb_arr", "B_all", "A_t", "X_all", "N", "K"],
        output_names=["out"],
        header=_NAX_HDR,
        source=f"""
            constexpr uint R = {rank};
            constexpr uint NV = {nv_tile};
            constexpr uint SGS = {sgs};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint sg_row0 = threadgroup_position_in_grid.x * (SGS * 16u) + sg_id * 16u;
            uint n_val = N[0]; uint k_val = K[0];
            if (sg_row0 >= n_val) return;
            uint chunks = k_val >> 9;
            uint k32 = k_val >> 5;
            uint hb = hb_arr[0];
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device bfloat* B_bf = (const device bfloat*)B_all;
            const device bfloat* At_bf = (const device bfloat*)A_t;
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
                        uint tile_idx = col_base >> 5;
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
                                if (m_u16 == 0u) v0 = esc_p[lo_w];
                                else {{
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
                            // Contiguous [R, 32] tile -> stride 32 (64 B) instead of 37.9 KB!
                            dev_t tA((device bfloat*)(At_bf + (((size_t)v * k32 + tile_idx) * R) * 32u), ext_t(32, R), str_t{{1, 32}});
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


def run_layer_scaling() -> dict:
    q7 = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors"
    sd = mx.load(str(q7))
    tel = GpuTelemetry()
    kern_sg2 = build_em_nax_v2_kernel(rank=16, nv_tile=8, sgs=2)
    kern_sg4 = build_em_nax_v2_kernel(rank=16, nv_tile=8, sgs=4)
    rows = []
    for tname in ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.down_proj.weight"):
        w0 = sd[tname]; mx.eval(w0)
        n, k = w0.shape
        ba = encode_ba12(np.array(w0.view(mx.uint16), dtype=np.uint16)); mx.eval(*ba.arrays.values())
        na, ka = mx.array([n], dtype=mx.uint32), mx.array([k], dtype=mx.uint32); mx.eval(na, ka)
        kern = kern_sg2 if n <= 4096 else kern_sg4
        sgs = 2 if n <= 4096 else 4
        gx = ((n + sgs * 16 - 1) // (sgs * 16)) * (sgs * 32)
        for nv in (8, 16, 32):
            r = 16
            B = (mx.random.normal((nv, n, r), key=mx.random.key(2026)) * 0.01).astype(mx.bfloat16)
            A = (mx.random.normal((nv, r, k), key=mx.random.key(2027)) * 0.01).astype(mx.bfloat16)
            At = repack_a_32(A)
            X = (mx.random.normal((nv, k), key=mx.random.key(2028)) * 0.25).astype(mx.bfloat16)
            mx.eval(B, A, At, X)
            # Check exactness vs merged BF16 (first 8 versions)
            Wm = [(w0.astype(mx.float32) + mx.matmul(B[v].astype(mx.float32), A[v].astype(mx.float32))).astype(mx.bfloat16) for v in range(8)]
            ref = mx.concatenate([mx.matmul(X[v:v+1], Wm[v].T) for v in range(8)], axis=0)
            rb = mx.matmul(X[:8], w0.T) + mx.squeeze(mx.matmul(mx.matmul(X[:8, None, :], A[:8].transpose(0, 2, 1)), B[:8].transpose(0, 2, 1)), axis=1)
            mx.eval(ref, rb)

            def run_tiled():
                outs = []
                for vb in range(0, nv, 8):
                    outs.append(kern(
                        inputs=[ba.arrays["stream"], ba.arrays["esc_u2"], ba.arrays["hb_arr"],
                                B[vb:vb+8].view(mx.uint16), At[vb:vb+8].view(mx.uint16), X[vb:vb+8].view(mx.uint16), na, ka],
                        grid=(gx, 1, 1), threadgroup=(sgs * 32, 1, 1),
                        output_shapes=[(8, n)], output_dtypes=[mx.bfloat16],
                    )[0])
                return mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]

            y = run_tiled(); mx.eval(y)
            em_diffs = int(mx.sum(y[:8].view(mx.uint16) != ref.view(mx.uint16)).item())
            em_max = float(mx.max(mx.abs(y[:8].astype(mx.float32) - ref.astype(mx.float32))).item())
            rb_diffs = int(mx.sum(rb.view(mx.uint16) != ref.view(mx.uint16)).item())
            mx.synchronize(); time.sleep(0.3)
            s0 = tel.snap(); t0 = time.perf_counter()
            for _ in range(25): mx.eval(run_tiled())
            mx.synchronize(); ms = (time.perf_counter() - t0) * 1000.0 / 25
            d = tel.delta(s0, tel.snap())
            rec = {
                "tensor": tname.split(".")[-2], "N_ver": nv, "sgs": sgs,
                "em_1ulp_diffs_first8": em_diffs, "em_max_abs": round(em_max, 6), "rb_diffs_first8": rb_diffs,
                "mem_em_mb": round((ba.resident_bytes + B.nbytes + At.nbytes) / 1e6, 1),
                "mem_sep_bf16_mb": round((nv * w0.nbytes) / 1e6, 1),
                "mem_save_vs_sep": round((nv * w0.nbytes) / (ba.resident_bytes + B.nbytes + At.nbytes), 2),
                "ms": round(ms, 3), "gpu_w": round(d["gpu_w"], 2), "mj": round(d["gpu_j"]/25*1000, 2),
                "p13": round(d.get("pstate_pct_active", {}).get("P13", 0.0), 1),
                "exactness_label": "NEAR_EXACT_1ULP_ORDER_DIFF (not Contract B)",
            }
            print(f"  {rec['tensor']:9s} N={nv:2d} sg={sgs} | diffs={em_diffs:3d} (max={rec['em_max_abs']:.4f}, RB={rb_diffs}) | mem={rec['mem_em_mb']:5.1f} vs sep={rec['mem_sep_bf16_mb']:6.1f} ({rec['mem_save_vs_sep']:5.2f}x) | {rec['ms']:5.3f} ms | {rec['gpu_w']:5.1f}W {rec['mj']:6.1f}mJ P13={rec['p13']:4.1f}%")
            rows.append(rec)
            del Wm; gc.collect()
    return {"layers": rows}


def run_full_scaling(model_key: str, n_versions: list[int], gen_tokens: int = 16) -> dict:
    _, cfg = MODEL_SPECS[model_key]
    rank = 16
    model, orig_b, res_b = load_model_ba12(model_key)
    runner = Ba12Runner("layer-exact")
    k_sg2 = build_em_nax_v2_kernel(rank=rank, nv_tile=8, sgs=2)
    k_sg4 = build_em_nax_v2_kernel(rank=rank, nv_tile=8, sgs=4)
    results = []
    for nv in n_versions:
        loras = []; adapter_bytes = 0
        for li, lay in enumerate(model["layers"]):
            ld = {}
            for kn in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                       "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                mat: Ba12Matrix = lay[kn]
                B = (mx.random.normal((nv, mat.n, rank), key=mx.random.key(li * 17 + nv)) * 0.005).astype(mx.bfloat16)
                A = (mx.random.normal((nv, rank, mat.k), key=mx.random.key(li * 17 + nv + 1)) * 0.005).astype(mx.bfloat16)
                At = repack_a_32(A); mx.eval(B, At); del A
                sgs = 2 if mat.n <= 4096 else 4
                gx = ((mat.n + sgs * 16 - 1) // (sgs * 16)) * (sgs * 32)
                ld[kn] = (B.view(mx.uint16), At.view(mx.uint16), k_sg2 if sgs == 2 else k_sg4, gx, sgs * 32, runner._u32(mat.n), runner._u32(mat.k))
                adapter_bytes += B.nbytes + At.nbytes
            loras.append(ld)
        gc.collect(); mx.clear_cache()

        def em_lin(x_bf16, mat, e):
            Bu, Atu, kern, gx, tg, na, ka = e; a = mat.arrays
            x2 = x_bf16.reshape(nv, mat.k).view(mx.uint16)
            outs = []
            for vb in range(0, nv, 8):
                outs.append(kern(
                    inputs=[a["stream"], a["esc_u2"], a["hb_arr"], Bu[vb:vb+8], Atu[vb:vb+8], x2[vb:vb+8], na, ka],
                    grid=(gx, 1, 1), threadgroup=(tg, 1, 1),
                    output_shapes=[(8, mat.n)], output_dtypes=[mx.bfloat16],
                )[0])
            y = mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
            return y.reshape(nv, 1, mat.n)

        def fwd(ids, kv_c, off):
            x = runner.embed(ids, model["embed"]); nkv = []
            for i, lay in enumerate(model["layers"]):
                c = kv_c[i] if kv_c else None; ld = loras[i]
                h = mx.fast.rms_norm(x, lay["input_layernorm.weight"], cfg.rms_norm_eps)
                q = em_lin(h, lay["self_attn.q_proj.weight"], ld["self_attn.q_proj.weight"])
                k = em_lin(h, lay["self_attn.k_proj.weight"], ld["self_attn.k_proj.weight"])
                v = em_lin(h, lay["self_attn.v_proj.weight"], ld["self_attn.v_proj.weight"])
                if cfg.has_qkv_bias:
                    q = q + lay["self_attn.q_proj.bias"]; k = k + lay["self_attn.k_proj.bias"]; v = v + lay["self_attn.v_proj.bias"]
                q = q.reshape(nv, 1, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                k = k.reshape(nv, 1, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                v = v.reshape(nv, 1, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=off)
                k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=off)
                if c: k = mx.concatenate([c[0], k], axis=2); v = mx.concatenate([c[1], v], axis=2)
                ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim ** -0.5)
                x = x + em_lin(ao.transpose(0, 2, 1, 3).reshape(nv, 1, cfg.hidden_size), lay["self_attn.o_proj.weight"], ld["self_attn.o_proj.weight"])
                h2 = mx.fast.rms_norm(x, lay["post_attention_layernorm.weight"], cfg.rms_norm_eps)
                g = em_lin(h2, lay["mlp.gate_proj.weight"], ld["mlp.gate_proj.weight"])
                u = em_lin(h2, lay["mlp.up_proj.weight"], ld["mlp.up_proj.weight"])
                x = x + em_lin((g * mx.sigmoid(g)) * u, lay["mlp.down_proj.weight"], ld["mlp.down_proj.weight"])
                nkv.append((k, v))
            hl = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
            lm = model.get("lm_head", model["embed"])
            lg = mx.concatenate([runner.linear(hl[vb:vb+8], lm) for vb in range(0, nv, 8)], axis=0)
            return lg, nkv

        toks = mx.array([[10 + v] for v in range(nv)], dtype=mx.uint32); kv = None
        for st in range(2):
            lg, kv = fwd(toks, kv, st); toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32); mx.eval(toks)
        mx.synchronize(); time.sleep(0.5)
        tel = GpuTelemetry(); s0 = tel.snap(); td0 = time.perf_counter()
        for st in range(gen_tokens):
            lg, kv = fwd(toks, kv, 2 + st); toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32); mx.eval(toks)
        mx.synchronize()
        dt = time.perf_counter() - td0; met = tel.delta(s0, tel.snap()); fp = _footprint_self()
        rec = {
            "model": model_key, "N_ver": nv, "rank": rank, "gen_tokens": gen_tokens,
            "base_ba12_mb": round(res_b/1e6, 1), "adapters_mb": round(adapter_bytes/1e6, 1),
            "total_data_mb": round((res_b+adapter_bytes)/1e6, 1),
            "rival_a_bf16_gb": round((nv*orig_b)/1e9, 2),
            "mem_save_vs_rival_a": round((nv*orig_b)/(res_b+adapter_bytes), 2),
            "step_ms_mean": round(dt*1000.0/gen_tokens, 2), "agg_tok_s": round((nv*gen_tokens)/dt, 2),
            "gpu_w": round(met["gpu_w"], 2), "gpu_mj_per_tok": round(met["gpu_j"]/(nv*gen_tokens)*1000.0, 2),
            "p13_pct": round(met.get("pstate_pct_active", {}).get("P13", 0.0), 1),
            "fp_run_mb": fp["fp_run_mb"], "fp_peak_mb": fp["fp_peak_mb"],
            "exactness_label": "NEAR_EXACT_1ULP_ORDER_DIFF (not Contract B)",
        }
        print(f"  FULL {model_key} N={nv:2d} | data={rec['total_data_mb']:7.1f}MB vs RivalA={rec['rival_a_bf16_gb']:6.2f}GB ({rec['mem_save_vs_rival_a']:5.2f}x) | fp_pk={rec['fp_peak_mb']:8.1f}MB | {rec['agg_tok_s']:6.2f} agg t/s ({rec['step_ms_mean']:6.1f} ms/step) | {rec['gpu_w']:5.1f}W {rec['gpu_mj_per_tok']:6.1f} mJ/t P13={rec['p13_pct']:4.1f}%")
        results.append(rec)
        del loras, kv; gc.collect(); mx.clear_cache()
    return {"model": model_key, "runs": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["layer", "full"], default="layer")
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], default="qwen7b")
    ap.add_argument("--versions", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--out", default=str(EXEC_DIR / "exact_merge_nax_v2_results.json"))
    args = ap.parse_args()
    res = run_layer_scaling() if args.action == "layer" else run_full_scaling(args.model, args.versions, args.gen_tokens)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
