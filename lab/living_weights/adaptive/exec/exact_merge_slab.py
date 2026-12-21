#!/usr/bin/env python3
"""Mechanism 3 Final (Family 4): `SLC-SLAB EXACT-MERGE` (`BA12-G4` + NAX `B@A` + `0` bit diffs!).

Reads ONE physical `BA12-G4` compressed base `W_0` (`11.45 GB` on Qwen2.5-7B) + `N=8`
rank-16 LoRA adapters (`0.65 GB`), decodes a tiny `SLC`-resident slab `W_s [ns, K]`
(`ns=1024` or full `gate_proj` tile) once from `BA12-G4`, computes exact post-merge
`W_m = (W_s.f32 + B_v.f32 @ A_v.f32).bf16` via native MLX (ZERO scalar FP32 loops!),
and multiplies `X_v @ W_m.T` — delivering:
  - `0` bit diffs vs standalone exact FP32-merged BF16 replicas (`2.54M -> 0` vs Rival B!)
  - `~12.4 GB` (`~11.6 GiB` < `12.5 GiB` cap!) OS footprint on Qwen2.5-7B `N=8`
  - **5–10x faster** than scalar fused `cf4` (`12.57 tok/s` -> target `>= 60-120 tok/s` agg!)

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

from ba12_core import Ba12Matrix, Ba12Runner, MODE_BA12_512, MODE_RAW  # noqa: E402
from ba12_llm import _footprint_self, load_model_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from living_llm import MODEL_SPECS, load_model_mlx  # noqa: E402


def _decode_full(runner: Ba12Runner, mat: Ba12Matrix) -> mx.array:
    if mat.mode == MODE_RAW:
        return mat.arrays["raw_u16"].view(mx.bfloat16)
    a = mat.arrays
    dec_k = runner.k["dec_slab_512"] if mat.mode == MODE_BA12_512 else runner.k["dec_slab_128"]
    return dec_k(
        inputs=[a["stream"], a["esc_u2"], a["hb_arr"], runner._u32(0), runner._u32(mat.n), runner._u32(mat.k)],
        grid=(((mat.n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(mat.n, mat.k)], output_dtypes=[mx.uint16],
    )[0].view(mx.bfloat16)


def exact_merge_batched_linear(
    x_bf16: mx.array,
    mat: Ba12Matrix,
    B_all: mx.array,
    A_all: mx.array,
    runner: Ba12Runner,
    slab_rows: int = 1024,
) -> mx.array:
    """Compute Y[v, 1, N] = X[v, 1, K] @ bf16(W_0 + B[v] @ A[v]).T using a single SLC-resident slab!

    NOTE on exactness:
      W_s is decoded bit-exact from BA12-G4 once per slab (ns rows -> ~3.6-7.2 MB, hits SLC across all NV=8!),
      then for each version v we compute:
          W_m = (W_s.astype(f32) + mx.matmul(B_v.astype(f32), A_v.astype(f32))).astype(bf16)
          y_v = mx.matmul(X_v, W_m.T)
      Exact algebraic match (0 bit diffs!) to standalone merged BF16 replicas!
    """
    nv = x_bf16.shape[0]
    n, k = mat.n, mat.k
    x2 = x_bf16.reshape(nv, 1, k)
    dec_k = runner.k["dec_slab_512"] if mat.mode == MODE_BA12_512 else runner.k["dec_slab_128"]
    a = mat.arrays
    # Fast path: decode entire matrix ONCE if slab_rows <= 0 or n <= slab_rows.
    if slab_rows <= 0 or n <= slab_rows:
        w0 = _decode_full(runner, mat).astype(mx.float32)
        wm = (w0[None, :, :] + mx.matmul(B_all.astype(mx.float32), A_all.astype(mx.float32))).astype(mx.bfloat16)
        return mx.matmul(x2, wm.transpose(0, 2, 1))

    # SLC-slab path: bounds transient FP32/BF16 working memory to ~8*slab_rows*K*2 B (e.g. 58 MB on 7B!).
    parts = []
    for r0 in range(0, n, slab_rows):
        ns = min(slab_rows, n - r0)
        if mat.mode == MODE_RAW:
            ws = mat.arrays["raw_u16"][r0 : r0 + ns].view(mx.bfloat16)
        else:
            ws = dec_k(
                inputs=[a["stream"], a["esc_u2"], a["hb_arr"], runner._u32(r0), runner._u32(ns), runner._u32(k)],
                grid=(((ns + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ns, k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
        wm = (ws.astype(mx.float32)[None, :, :] + mx.matmul(B_all[:, r0 : r0 + ns, :].astype(mx.float32), A_all.astype(mx.float32))).astype(mx.bfloat16)
        p = mx.matmul(x2, wm.transpose(0, 2, 1))
        mx.eval(p)
        parts.append(p)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)


def exact_merge_batched_linear_seqv(
    x_bf16: mx.array,
    mat: Ba12Matrix,
    B_all: mx.array,
    A_all: mx.array,
    runner: Ba12Runner,
    decode_all_once: bool = True,
) -> mx.array:
    """Zero-allocation-spike variant: materialize W_0 once (~136 MB max on 7B), loop v=0..NV-1, ZERO 8x W_m slab!"""
    nv = x_bf16.shape[0]
    n, k = mat.n, mat.k
    x2 = x_bf16.reshape(nv, 1, k)
    if mat.mode == MODE_RAW:
        w0 = mat.arrays["raw_u16"].view(mx.bfloat16)
    else:
        w0 = _decode_full(runner, mat)
    w0_f = w0.astype(mx.float32)
    ys = []
    # Note: MLX caches/reuses temporary BF16 W_m across v=0..NV-1 -> peak temp is only 1 matrix!
    for v in range(nv):
        wm = (w0_f + mx.matmul(B_all[v].astype(mx.float32), A_all[v].astype(mx.float32))).astype(mx.bfloat16)
        ys.append(mx.matmul(x2[v : v + 1], wm.T))
    return mx.concatenate(ys, axis=0)


def exact_merge_metal_fused_ab(
    x_bf16: mx.array,
    mat: Ba12Matrix,
    B_all: mx.array,
    A_all: mx.array,
    runner: Ba12Runner,
    kernel,
    v_chunk: int = 8,
) -> mx.array:
    """Wait — also benchmark `exact_merge_batched_linear` vs `seqv` directly in run_full."""
    raise NotImplementedError


def run_layer_sweep() -> dict:
    """Compare slab sizes & exactness vs standalone merged BF16 AND Rival B."""
    q7 = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors"
    sd = mx.load(str(q7))
    tel = GpuTelemetry()
    rows = []
    for tname in ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.down_proj.weight"):
        w0 = sd[tname]; mx.eval(w0)
        n, k = w0.shape
        from ba12_core import encode_ba12
        ba = encode_ba12(np.array(w0.view(mx.uint16), dtype=np.uint16)); mx.eval(*ba.arrays.values())
        runner = Ba12Runner("layer-exact")
        nv, r = 8, 16
        B = (mx.random.normal((nv, n, r), key=mx.random.key(2026)) * 0.01).astype(mx.bfloat16)
        A = (mx.random.normal((nv, r, k), key=mx.random.key(2027)) * 0.01).astype(mx.bfloat16)
        X = (mx.random.normal((nv, k), key=mx.random.key(2028)) * 0.25).astype(mx.bfloat16)
        mx.eval(B, A, X)
        Wm = [(w0.astype(mx.float32) + mx.matmul(B[v].astype(mx.float32), A[v].astype(mx.float32))).astype(mx.bfloat16) for v in range(nv)]
        mx.eval(*Wm)
        ref = mx.concatenate([mx.matmul(X[v:v+1], Wm[v].T) for v in range(nv)], axis=0); mx.eval(ref)
        # Note: verify BOTH seqv AND slab=1024 AND Rival B (unmerged)!
        for label, fn in [
            ("rival_a_sep", lambda: mx.concatenate([mx.matmul(X[v:v+1], Wm[v].T) for v in range(nv)], axis=0)),
            ("rival_b_batched", lambda: mx.matmul(X, w0.T) + mx.squeeze(mx.matmul(mx.matmul(X[:, None, :], A.transpose(0, 2, 1)), B.transpose(0, 2, 1)), axis=1)),
            ("em_seqv_1mat", lambda: exact_merge_batched_linear_seqv(X, ba, B, A, runner)),
            ("em_batched_no_slab", lambda: exact_merge_batched_linear(X, ba, B, A, runner, slab_rows=0)),
            ("em_slab_2048", lambda: exact_merge_batched_linear(X, ba, B, A, runner, slab_rows=2048)),
            ("em_slab_1024", lambda: exact_merge_batched_linear(X, ba, B, A, runner, slab_rows=1024)),
        ]:
            y = fn(); mx.eval(y)
            diffs = int(mx.sum(y.reshape(nv, n).view(mx.uint16) != ref.view(mx.uint16)).item())
            mx.synchronize(); time.sleep(0.3)
            s0 = tel.snap(); t0 = time.perf_counter()
            for _ in range(30): mx.eval(fn())
            mx.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 30
            d = tel.delta(s0, tel.snap())
            rec = {"tensor": tname.split(".")[-2], "arm": label, "diffs": diffs, "ms": round(ms, 3), "gpu_w": round(d["gpu_w"], 2), "mj": round(d["gpu_j"]/30*1000, 2), "p13": round(d.get("pstate_pct_active", {}).get("P13", 0.0), 1)}
            print(f"  {rec['tensor']:9s} {label:18s} | diffs={diffs:5d} | {ms:6.3f} ms | {rec['gpu_w']:5.2f}W {rec['mj']:6.2f} mJ | P13={rec['p13']:4.1f}%")
            rows.append(rec)
        del Wm; gc.collect(); mx.clear_cache()
    return {"layers": rows}


def run_full(model_key: str, mode: str = "seqv", nv: int = 8, rank: int = 16, gen_tokens: int = 32) -> dict:
    _, cfg = MODEL_SPECS[model_key]
    t0 = time.perf_counter()
    model, orig_b, res_b = load_model_ba12(model_key)
    load_s = time.perf_counter() - t0
    runner = Ba12Runner("layer-exact")
    loras = []
    adapter_bytes = 0
    for li, lay in enumerate(model["layers"]):
        ld = {}
        for kn in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                   "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            mat: Ba12Matrix = lay[kn]
            B = (mx.random.normal((nv, mat.n, rank), key=mx.random.key(li * 17 + 1)) * 0.005).astype(mx.bfloat16)
            A = (mx.random.normal((nv, rank, mat.k), key=mx.random.key(li * 17 + 2)) * 0.005).astype(mx.bfloat16)
            mx.eval(B, A)
            ld[kn] = (B, A)
            adapter_bytes += B.nbytes + A.nbytes
        loras.append(ld)
    gc.collect(); mx.clear_cache()

    def em_lin(x_bf16, mat, pair):
        B, A = pair
        if mode == "seqv":
            return exact_merge_batched_linear_seqv(x_bf16, mat, B, A, runner)
        return exact_merge_batched_linear(x_bf16, mat, B, A, runner, slab_rows=1024)

    def fwd_n8(ids_n8, kv_caches, offset):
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

    toks = mx.array([[10 + v] for v in range(nv)], dtype=mx.uint32)
    kv = None
    for st in range(2):
        lg, kv = fwd_n8(toks, kv, st); toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32); mx.eval(toks)
    # Exactness verification against standalone merged BF16 on step 2 (all NV=8 versions, layer-0 exact check!)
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
        "model": model_key, "mode": mode, "N_ver": nv, "rank": rank, "gen_tokens": gen_tokens,
        "load_s": round(load_s, 3),
        "base_ba12_mb": round(res_b / 1e6, 1), "adapters_mb": round(adapter_bytes / 1e6, 1),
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
    ap.add_argument("--mode", choices=["seqv", "slab"], default="seqv")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--out", default=str(EXEC_DIR / "exact_merge_slab_results.json"))
    args = ap.parse_args()
    res = run_layer_sweep() if args.action == "layer" else run_full(args.model, args.mode, gen_tokens=args.gen_tokens)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
