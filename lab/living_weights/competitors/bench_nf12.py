#!/usr/bin/env python3
"""Track 2: dphnAI/nf12 (NyoomFloat12) benchmark on Apple M5 Max (applegpu_g17s).

Run in .venv-comp-nf12 (mlx==0.32.4, nanobind==3.1.0, torch==2.10.0, nf12==1.1.0):
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /Users/rcourson/Documents/Vibe/Prism/.venv-comp-nf12/bin/python bench_nf12.py
"""
from __future__ import annotations

import json
import os
import platform
import resource
import time
from pathlib import Path
from statistics import median
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import nf12
import nf12.mlx as nm
import numpy as np
import torch
from safetensors import safe_open

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
TARGET = REPO / "target"
OUT_DIR = REPO / "lab/living_weights/competitors"

QWEN_PATH = TARGET / "holdout-v4-data/hf_qwen25_05b.safetensors"
SMOLLM_PATH = TARGET / "holdout-v3-data/hf_smollm2_135m.safetensors"


def load_bf16_dict(path: Path) -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    with safe_open(str(path), framework="numpy") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            # safetensors numpy framework returns bfloat16 or ml_dtypes/uint16? Use raw torch or mlx.load!
            del t
    return mx.load(str(path))


def _bf16_ulp_ordered(u: np.ndarray) -> np.ndarray:
    """Monotonic signed-magnitude mapping for BF16 ULP distance (+0.0 and -0.0 both map to 0x8000)."""
    ui = u.astype(np.int32)
    return np.where((ui & 0x8000) != 0, 0x8000 - (ui & 0x7FFF), 0x8000 + ui)


def diff_stats(ref: mx.array, cand: mx.array) -> dict[str, Any]:
    r_u = np.asarray(ref.view(mx.uint16))
    c_u = np.asarray(cand.view(mx.uint16))
    r_f = np.asarray(ref.astype(mx.float32))
    c_f = np.asarray(cand.astype(mx.float32))
    bit_diffs = int(np.count_nonzero(r_u != c_u))
    # Compute finite-only monotonic ULP diff (and separately count non-finite mismatches)
    r_fin = np.isfinite(r_f)
    c_fin = np.isfinite(c_f)
    nonfin_mismatch = int(np.count_nonzero(r_fin != c_fin))
    both_fin = r_fin & c_fin
    ulp = np.abs(_bf16_ulp_ordered(r_u[both_fin]) - _bf16_ulp_ordered(c_u[both_fin]))
    abs_d = np.abs(r_f[both_fin] - c_f[both_fin])
    return {
        "total_elems": int(r_u.size),
        "bit_diffs": bit_diffs,
        "nonfinite_mismatches": nonfin_mismatch,
        "max_ulp_diff": int(ulp.max()) if ulp.size else 0,
        "max_abs_diff": float(abs_d.max()) if abs_d.size else 0.0,
        "mean_abs_diff": float(abs_d.mean()) if abs_d.size else 0.0,
        "bit_exact": bit_diffs == 0,
    }


def make_tiled_real_weight(weights: dict[str, mx.array], out_n: int = 14336, out_k: int = 4096) -> mx.array:
    # Construct [14336, 4096] strictly from real Qwen2.5-0.5B mlp.gate_proj tensors (cache-busting 117 MB BF16)
    mats = [weights[f"model.layers.{i}.mlp.gate_proj.weight"] for i in range(6)]
    big_row = mx.concatenate(mats, axis=0)[:out_n, :]  # [14336, 896]
    reps = (out_k + big_row.shape[1] - 1) // big_row.shape[1]
    tiled = mx.concatenate([big_row] * reps, axis=1)[:, :out_k]
    tiled = mx.contiguous(tiled)
    mx.eval(tiled)
    return tiled


def bench_op(fn, warmup: int = 5, reps: int = 15, inner: int = 1) -> float:
    for _ in range(warmup):
        y = fn()
        mx.eval(*y) if isinstance(y, (list, tuple)) else mx.eval(y)
    mx.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = None
        for _ in range(inner):
            y = fn()
            mx.eval(*y) if isinstance(y, (list, tuple)) else mx.eval(y)
        mx.synchronize()
        times.append(1e6 * (time.perf_counter() - t0) / inner)
    return median(times)


def bench_mps_op(fn, warmup: int = 5, reps: int = 15, inner: int = 1) -> float:
    for _ in range(warmup):
        _ = fn()
    torch.mps.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner):
            _ = fn()
        torch.mps.synchronize()
        times.append(1e6 * (time.perf_counter() - t0) / inner)
    return median(times)


def rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, w, eps)


def rope(x: mx.array, dims: int, base: float, offset: int) -> mx.array:
    return mx.fast.rope(x, dims, traditional=False, base=base, scale=1.0, offset=offset)


def run_model_bench(
    name: str,
    weights: dict[str, mx.array],
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_theta: float,
    has_qkv_bias: bool,
    prompt_ids: list[int],
    gen_tokens: int = 32,
) -> dict[str, Any]:
    # Encode all 2D linear + embed weights to NF12
    raw_bytes = sum(v.nbytes for v in weights.values())
    raw_2d_bytes = 0
    nf12_2d_bytes = 0
    nf12_w: dict[str, nm.NF12Weight] = {}
    other_w: dict[str, mx.array] = {}
    roundtrip_exact = True
    t_enc0 = time.perf_counter()
    for k, v in weights.items():
        if v.ndim == 2 and v.dtype == mx.bfloat16:
            raw_2d_bytes += v.nbytes
            nw = nm.encode(v)
            dw = nw.decode()
            mx.eval(dw)
            if not bool(mx.array_equal(v.view(mx.uint16), dw.view(mx.uint16)).item()):
                roundtrip_exact = False
            del dw
            nf12_2d_bytes += nw.nbytes
            nf12_w[k] = nw
        else:
            other_w[k] = v
    mx.synchronize()
    enc_s = time.perf_counter() - t_enc0
    total_nf12_bytes = nf12_2d_bytes + sum(v.nbytes for v in other_w.values())
    bpw_2d = 8 * nf12_2d_bytes / (raw_2d_bytes / 2)
    bpw_total = 8 * total_nf12_bytes / (raw_bytes / 2)
    esc_total = sum(nw.num_escapes for nw in nf12_w.values())
    elems_2d = raw_2d_bytes // 2

    def forward(ids_arr: mx.array, mode: str, kv_cache: list | None = None, offset: int = 0):
        # ids_arr: [1, T]
        B, T = ids_arr.shape
        if mode == "bf16":
            h = weights["model.embed_tokens.weight"][ids_arr]
        else:
            h = nm.embedding(ids_arr, nf12_w["model.embed_tokens.weight"])

        for i in range(n_layers):
            p = f"model.layers.{i}"
            xn = rms_norm(h, weights[f"{p}.input_layernorm.weight"], rms_eps)
            if mode == "bf16":
                q = mx.matmul(xn, weights[f"{p}.self_attn.q_proj.weight"].T)
                k = mx.matmul(xn, weights[f"{p}.self_attn.k_proj.weight"].T)
                v = mx.matmul(xn, weights[f"{p}.self_attn.v_proj.weight"].T)
            else:
                q = nm.linear(xn, nf12_w[f"{p}.self_attn.q_proj.weight"])
                k = nm.linear(xn, nf12_w[f"{p}.self_attn.k_proj.weight"])
                v = nm.linear(xn, nf12_w[f"{p}.self_attn.v_proj.weight"])
            if has_qkv_bias:
                q = q + weights[f"{p}.self_attn.q_proj.bias"]
                k = k + weights[f"{p}.self_attn.k_proj.bias"]
                v = v + weights[f"{p}.self_attn.v_proj.bias"]
            q = q.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            q = rope(q, head_dim, rope_theta, offset)
            k = rope(k, head_dim, rope_theta, offset)
            if kv_cache is not None:
                if kv_cache[i] is None:
                    kv_cache[i] = (k, v)
                else:
                    k = mx.concatenate([kv_cache[i][0], k], axis=2)
                    v = mx.concatenate([kv_cache[i][1], v], axis=2)
                    kv_cache[i] = (k, v)
            mask = "causal" if T > 1 else None
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask=mask)
            ao = ao.transpose(0, 2, 1, 3).reshape(B, T, n_heads * head_dim)
            if mode == "bf16":
                ao = mx.matmul(ao, weights[f"{p}.self_attn.o_proj.weight"].T)
            else:
                ao = nm.linear(ao, nf12_w[f"{p}.self_attn.o_proj.weight"])
            h = h + ao
            hn = rms_norm(h, weights[f"{p}.post_attention_layernorm.weight"], rms_eps)
            if mode == "bf16":
                g = mx.matmul(hn, weights[f"{p}.mlp.gate_proj.weight"].T)
                u = mx.matmul(hn, weights[f"{p}.mlp.up_proj.weight"].T)
                m = mx.matmul(g * mx.sigmoid(g) * u, weights[f"{p}.mlp.down_proj.weight"].T)
            else:
                g = nm.linear(hn, nf12_w[f"{p}.mlp.gate_proj.weight"])
                u = nm.linear(hn, nf12_w[f"{p}.mlp.up_proj.weight"])
                m = nm.linear(g * mx.sigmoid(g) * u, nf12_w[f"{p}.mlp.down_proj.weight"])
            h = h + m
        h = rms_norm(h, weights["model.norm.weight"], rms_eps)
        if mode == "bf16":
            logits = mx.matmul(h, weights["model.embed_tokens.weight"].T)
        else:
            logits = nm.linear(h, nf12_w["model.embed_tokens.weight"])
        return logits

    ids = mx.array([prompt_ids], dtype=mx.int32)
    # Warmup + full prompt logits check
    l_bf16 = forward(ids, "bf16", [None] * n_layers, 0)
    l_nf12 = forward(ids, "nf12", [None] * n_layers, 0)
    mx.eval(l_bf16, l_nf12)
    mx.synchronize()
    prompt_diff = diff_stats(l_bf16, l_nf12)
    top1_bf16 = np.asarray(mx.argmax(l_bf16[0], axis=-1))
    top1_nf12 = np.asarray(mx.argmax(l_nf12[0], axis=-1))
    prompt_diff["top1_agree"] = int(np.count_nonzero(top1_bf16 == top1_nf12))
    prompt_diff["top1_total"] = int(top1_bf16.size)

    def run_gen(mode: str, n_tok: int) -> tuple[list[int], float, float, int]:
        mx.reset_peak_memory()
        kv = [None] * n_layers
        t0 = time.perf_counter()
        logits = forward(ids, mode, kv, 0)
        tok = int(mx.argmax(logits[0, -1]).item())
        mx.synchronize()
        prefill_ms = 1e3 * (time.perf_counter() - t0)
        out_toks = [tok]
        t_dec0 = time.perf_counter()
        for step in range(1, n_tok):
            cur = mx.array([[tok]], dtype=mx.int32)
            logits = forward(cur, mode, kv, len(prompt_ids) + step - 1)
            tok = int(mx.argmax(logits[0, -1]).item())
            out_toks.append(tok)
        mx.synchronize()
        dec_s = time.perf_counter() - t_dec0
        tps = (n_tok - 1) / dec_s if dec_s > 0 else 0.0
        peak_mem = int(mx.get_peak_memory())
        return out_toks, prefill_ms, tps, peak_mem

    # Warmup decode once each
    run_gen("bf16", 4)
    run_gen("nf12", 4)
    toks_b, pf_b, tps_b, pk_b = run_gen("bf16", gen_tokens)
    toks_n, pf_n, tps_n, pk_n = run_gen("nf12", gen_tokens)
    tok_agree = sum(a == b for a, b in zip(toks_b, toks_n))

    return {
        "model": name,
        "raw_bytes": raw_bytes,
        "raw_2d_bytes": raw_2d_bytes,
        "nf12_2d_bytes": nf12_2d_bytes,
        "nf12_total_bytes": total_nf12_bytes,
        "saved_pct_2d": round(100 * (1 - nf12_2d_bytes / raw_2d_bytes), 4),
        "saved_pct_total": round(100 * (1 - total_nf12_bytes / raw_bytes), 4),
        "bpw_2d": round(bpw_2d, 4),
        "bpw_total": round(bpw_total, 4),
        "escape_count": esc_total,
        "escape_rate_pct": round(100 * esc_total / elems_2d, 5),
        "encode_s": round(enc_s, 3),
        "weight_roundtrip_bit_exact": roundtrip_exact,
        "prompt_logits_vs_mlx_bf16": prompt_diff,
        "bf16_prefill_ms": round(pf_b, 2),
        "nf12_prefill_ms": round(pf_n, 2),
        "bf16_decode_tps": round(tps_b, 2),
        "nf12_decode_tps": round(tps_n, 2),
        "decode_speedup_vs_bf16": round(tps_n / tps_b, 3) if tps_b > 0 else 0.0,
        "greedy_token_agree": f"{tok_agree}/{gen_tokens}",
        "bf16_peak_mlx_bytes": pk_b,
        "nf12_peak_mlx_bytes": pk_n,
    }


def main() -> None:
    load_before = list(os.getloadavg())
    print(f"NF12 bench: nf12={nf12.__version__}, mlx={mx.__version__}, torch={torch.__version__}, device={mx.device_info()}")
    print(f"loadavg before: {load_before}")

    results: dict[str, Any] = {
        "env": {
            "python": platform.python_version(),
            "macos": platform.mac_ver()[0],
            "mlx_version": mx.__version__,
            "torch_version": torch.__version__,
            "nf12_version": nf12.__version__,
            "nf12_repo_version": "1.1.0",
            "device": mx.device_info(),
            "loadavg_before": load_before,
            "note_contention": "exploratory run if loadavg > 4.0",
        },
        "shape_bench_mlx": [],
        "shape_bench_mps": [],
        "ring_buffer_mlx": {},
        "models": [],
    }

    qwen = mx.load(str(QWEN_PATH))
    smollm = mx.load(str(SMOLLM_PATH))

    # 1. Cache-busting [14336, 4096] tiled REAL Qwen weights (117 MB BF16) + CSPRNG control [4096, 4096]
    big_real = make_tiled_real_weight(qwen, 14336, 4096)
    rng = np.random.default_rng(12345)
    csprng_u16 = rng.integers(0, 65536, size=(4096, 4096), dtype=np.uint16)
    csprng_bf16 = mx.array(csprng_u16).view(mx.bfloat16)
    mx.eval(csprng_bf16)

    for label, w in [
        ("qwen_tiled_14336x4096", big_real),
        ("qwen_l0_gate_4864x896", qwen["model.layers.0.mlp.gate_proj.weight"]),
        ("qwen_l0_down_896x4864", qwen["model.layers.0.mlp.down_proj.weight"]),
        ("qwen_l0_q_896x896", qwen["model.layers.0.self_attn.q_proj.weight"]),
        ("qwen_embed_151936x896", qwen["model.embed_tokens.weight"]),
        ("csprng_control_4096x4096", csprng_bf16),
    ]:
        N, K = w.shape
        nw = nm.encode(w)
        dw = nw.decode()
        mx.eval(dw)
        rt_ok = bool(mx.array_equal(w.view(mx.uint16), dw.view(mx.uint16)).item())
        del dw
        wt = nm.pack_bf16t(w)
        mx.eval(wt)
        bpw = 8 * nw.nbytes / (N * K)
        print(f"\n[{label}] {N}x{K} bpw={bpw:.4f} esc={nw.num_escapes} exp_base={nw.exp_base} rt_exact={rt_ok}")

        for M in ([1, 4, 8, 16, 32, 128] if label == "qwen_tiled_14336x4096" else [1, 8, 32]):
            x = mx.random.normal((M, K), dtype=mx.bfloat16)
            mx.eval(x)
            y_ref = mx.matmul(x, w.T)
            y_nf = nm.linear(x, nw)
            y_t = nm.linear_bf16t(x, wt)
            mx.eval(y_ref, y_nf, y_t)
            exact_twin = bool(mx.array_equal(y_nf.view(mx.uint16), y_t.view(mx.uint16)).item())
            d_mlx = diff_stats(y_ref, y_nf)
            inner = 5 if label == "qwen_tiled_14336x4096" else 10
            us_bf16 = bench_op(lambda: mx.matmul(x, w.T), warmup=4, reps=11, inner=inner)
            us_nf = bench_op(lambda: nm.linear(x, nw), warmup=4, reps=11, inner=inner)
            us_twin = bench_op(lambda: nm.linear_bf16t(x, wt), warmup=4, reps=11, inner=inner)
            rec = {
                "shape_label": label,
                "N": N,
                "K": K,
                "M": M,
                "bpw": round(bpw, 4),
                "nbytes_nf12": nw.nbytes,
                "nbytes_bf16": w.nbytes,
                "escapes": nw.num_escapes,
                "exp_base": nw.exp_base,
                "roundtrip_bit_exact": rt_ok,
                "nf12_eq_bf16t_bit_exact": exact_twin,
                "vs_mlx_bf16": d_mlx,
                "mlx_bf16_us": round(us_bf16, 2),
                "nf12_us": round(us_nf, 2),
                "nf12_bf16t_us": round(us_twin, 2),
                "speedup_vs_mlx_bf16": round(us_bf16 / us_nf, 3) if us_nf > 0 else 0.0,
                "speedup_vs_bf16t": round(us_twin / us_nf, 3) if us_nf > 0 else 0.0,
            }
            results["shape_bench_mlx"].append(rec)
            print(
                f"  MLX M={M:3d}: bf16={us_bf16:7.1f}us nf12={us_nf:7.1f}us twin={us_twin:7.1f}us "
                f"x_mlx={rec['speedup_vs_mlx_bf16']:.2f}x twin_eq={exact_twin} "
                f"vs_mlx_diffs={d_mlx['bit_diffs']} max_ulp={d_mlx['max_ulp_diff']}"
            )
        del nw, wt

    # 2. PyTorch MPS [14336, 4096] tiled real Qwen weights
    w_t = torch.from_numpy(np.asarray(big_real.view(mx.uint16)).copy()).view(torch.bfloat16).to("mps")
    nw_t = nf12.encode(w_t)
    wt_t = nf12.pack_bf16t(w_t)
    for M in [1, 4, 8, 16, 32, 128]:
        x_t = torch.randn((M, 4096), dtype=torch.bfloat16, device="mps")
        y_ref = torch.nn.functional.linear(x_t, w_t)
        y_nf = nf12.linear(x_t, nw_t)
        y_tw = nf12.linear_bf16t(x_t, wt_t)
        eq_tw = torch.equal(y_nf.view(torch.uint16), y_tw.view(torch.uint16))
        us_pt = bench_mps_op(lambda: torch.nn.functional.linear(x_t, w_t), warmup=4, reps=11, inner=5)
        us_nf = bench_mps_op(lambda: nf12.linear(x_t, nw_t), warmup=4, reps=11, inner=5)
        results["shape_bench_mps"].append({
            "shape_label": "qwen_tiled_14336x4096",
            "M": M,
            "bpw": round(8 * (nw_t.packed.nbytes + nw_t.escapes.nbytes) / (14336 * 4096), 4),
            "nf12_eq_bf16t": eq_tw,
            "torch_bf16_us": round(us_pt, 2),
            "nf12_us": round(us_nf, 2),
            "speedup_vs_torch_bf16": round(us_pt / us_nf, 3) if us_nf > 0 else 0.0,
        })
        print(f"  MPS M={M:3d}: torch_bf16={us_pt:7.1f}us nf12={us_nf:7.1f}us ({us_pt/us_nf:.2f}x) twin_eq={eq_tw}")
    del w_t, nw_t, wt_t

    # 3. Ring-buffer across all 24 Qwen gate_proj + up_proj + down_proj (> 200 MB BF16, exceeds SLC!)
    ring_w = []
    ring_nf = []
    for i in range(24):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            ww = qwen[f"model.layers.{i}.mlp.{proj}.weight"]
            if ww.shape == (4864, 896):
                ring_w.append(ww)
                ring_nf.append(nm.encode(ww))
    mx.synchronize()
    total_ring_bytes = sum(ww.nbytes for ww in ring_w)  # 48 * 8.7 MB = 418 MB!
    x1 = mx.random.normal((1, 896), dtype=mx.bfloat16)
    mx.eval(x1)
    # Time one full sweep over 48 distinct matrices (418 MB >> SLC) — keep all 48 outputs live!
    ms_b = bench_op(lambda: [mx.matmul(x1, ww.T) for ww in ring_w], warmup=2, reps=7, inner=1) / 1e3
    ms_n = bench_op(lambda: [nm.linear(x1, nw) for nw in ring_nf], warmup=2, reps=7, inner=1) / 1e3
    results["ring_buffer_mlx"] = {
        "n_mats": len(ring_w),
        "raw_bytes": total_ring_bytes,
        "nf12_bytes": sum(nw.nbytes for nw in ring_nf),
        "bpw": round(8 * sum(nw.nbytes for nw in ring_nf) / (total_ring_bytes / 2), 4),
        "bf16_sweep_ms": round(ms_b, 3),
        "nf12_sweep_ms": round(ms_n, 3),
        "speedup": round(ms_b / ms_n, 3),
        "bf16_eff_gbps": round((total_ring_bytes / 1e9) / (ms_b / 1e3), 1),
        "nf12_eff_bf16_gbps": round((total_ring_bytes / 1e9) / (ms_n / 1e3), 1),
    }
    print(f"\n[Ring 48x(4864x896) = {total_ring_bytes/1e6:.1f} MB] bf16={ms_b:.3f}ms ({results['ring_buffer_mlx']['bf16_eff_gbps']} GB/s) nf12={ms_n:.3f}ms ({results['ring_buffer_mlx']['speedup']:.2f}x)")
    del ring_w, ring_nf

    # 4. Full End-to-End Models (synthetic deterministic token IDs; zero tokenizer downloads)
    prompt_ids = [151644, 872, 198, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300]
    results["models"].append(run_model_bench(
        "Qwen2.5-0.5B", qwen, 24, 14, 2, 64, 1e-6, 1e6, True, prompt_ids, gen_tokens=32
    ))
    print("Model Qwen2.5-0.5B:", json.dumps(results["models"][-1], indent=2))

    smol_ids = [1, 2, 3, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130]
    results["models"].append(run_model_bench(
        "SmolLM2-135M", smollm, 30, 9, 3, 64, 1e-5, 1e5, False, smol_ids, gen_tokens=32
    ))
    print("Model SmolLM2-135M:", json.dumps(results["models"][-1], indent=2))

    results["env"]["loadavg_after"] = list(os.getloadavg())
    results["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out_path = OUT_DIR / "nf12_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path} (loadavg after={results['env']['loadavg_after']})")


if __name__ == "__main__":
    main()
