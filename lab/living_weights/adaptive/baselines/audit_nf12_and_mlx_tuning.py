#!/usr/bin/env python3
"""Audit NF12 Contract A/B exactness + optimal stock MLX 0.33.0 BF16 tuning & lossy rivals.

Mode `--mode nf12` runs in `.venv-comp-nf12` (nf12==1.1.0, mlx==0.32.4).
Mode `--mode mlx_tuning` runs in `.venv-lw` (mlx==0.33.0).
Mode `--mode lossy` runs in `.venv-lw` (mlx_q8, mlx_q4, mlx_mxfp4 vs mlx_bf16).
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
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from baselines_runner import MODELS, compare_logits, get_prompts, list_shards, make_forward, make_static_kv_step

PY_LW = str(Path(__file__).resolve().parents[5] / ".venv-lw/bin/python")
PY_NF12 = str(Path(__file__).resolve().parents[5] / ".venv-comp-nf12/bin/python")


def audit_nf12_layer_routes() -> dict[str, Any]:
    import nf12
    import nf12.mlx as nm

    sd = mx.load(str(MODELS["qwen05b"].path))
    w = sd["model.layers.0.self_attn.q_proj.weight"]
    mx.eval(w)
    nw = nm.encode(w)
    wt = nm.pack_bf16t(w)
    mx.eval(wt)
    rows = []
    for m in (1, 2, 4, 5, 8, 16, 17, 32, 128):
        x = mx.random.normal((m, w.shape[1]), dtype=mx.bfloat16, key=mx.random.key(m))
        mx.eval(x)
        y_nf = nm.linear(x, nw)
        y_bt = nm.linear_bf16t(x, wt)
        y_mx = mx.matmul(x, w.T)
        mx.eval(y_nf, y_bt, y_mx)
        c_bt = compare_logits(np.asarray(y_bt.view(mx.uint16)), np.asarray(y_nf.view(mx.uint16)))
        c_mx = compare_logits(np.asarray(y_mx.view(mx.uint16)), np.asarray(y_nf.view(mx.uint16)))
        route = "small_scalar" if m <= 4 else ("register_mma" if m <= 16 else "decode_then_mx_matmul")
        rows.append({
            "M": m,
            "route": route,
            "bit_exact_vs_bf16t": c_bt["bit_exact"],
            "diffs_vs_bf16t": c_bt["bit_diffs"],
            "bit_exact_vs_mlx": c_mx["bit_exact"],
            "diffs_vs_mlx": c_mx["bit_diffs"],
            "max_abs_vs_mlx": c_mx["max_abs_diff"],
            "max_ulp_vs_mlx": c_mx["max_ulp_diff"],
        })
    return {
        "nf12_dunder_version": nf12.__version__,
        "mlx_version": mx.__version__,
        "shape": list(w.shape),
        "bpw": round(16.0 * nw.nbytes / w.nbytes, 4),
        "routes": rows,
    }


def audit_nf12_models(model_keys: list[str], gen_tokens: int) -> dict[str, Any]:
    out: dict[str, Any] = {"layer_routes": audit_nf12_layer_routes(), "models": {}}
    with tempfile.TemporaryDirectory(prefix="lw-nf12-ref-") as td:
        for mk in model_keys:
            env = {**os.environ, "HF_HUB_OFFLINE": "1"}
            subprocess.run(
                [PY_NF12, str(THIS_DIR / "baselines_runner.py"), "--model", mk, "--arm", "mlx_bf16", "--prompt-set", "6", "--gen-tokens", str(gen_tokens), "--prefill-lens", "14,128", "--save-ref-dir", td, "--out", f"{td}/{mk}_ref.json"],
                check=True,
                capture_output=True,
                env=env,
            )
            res = subprocess.run(
                [PY_NF12, str(THIS_DIR / "baselines_runner.py"), "--model", mk, "--arm", "nf12", "--prompt-set", "6", "--gen-tokens", str(gen_tokens), "--prefill-lens", "14,128", "--ref-dir", td, "--out", f"{td}/{mk}_nf12.json"],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            d_ref = json.loads(Path(f"{td}/{mk}_ref.json").read_text())
            d_nf = json.loads(Path(f"{td}/{mk}_nf12.json").read_text())
            out["models"][mk] = {
                "mlx_version": d_nf["mlx_version"],
                "bpw_total": d_nf["bpw_total"],
                "bf16_tok_per_s": d_ref["decode_tok_per_s"],
                "nf12_tok_per_s": d_nf["decode_tok_per_s"],
                "exact_audit": d_nf["exact_audit"],
                "bf16_fp_run_mb": round(d_ref["os_footprint_after_run"]["phys_footprint_bytes"] / 1e6, 2),
                "nf12_fp_run_mb": round(d_nf["os_footprint_after_run"]["phys_footprint_bytes"] / 1e6, 2),
                "nf12_fp_peak_mb": round(d_nf["os_footprint_after_run"]["phys_footprint_peak_bytes"] / 1e6, 2),
            }
    return out


def audit_mlx_tuning(model_keys: list[str], gen_tokens: int) -> dict[str, Any]:
    out: dict[str, Any] = {"mlx_version": mx.__version__, "arch": mx.device_info().get("architecture"), "models": {}}
    for mk in model_keys:
        spec = MODELS[mk]
        w: dict[str, Any] = {}
        for shard in list_shards(spec.path):
            sd = mx.load(str(shard))
            for k, v in sd.items():
                mx.eval(v)
                w[k] = v
            del sd
        fwd = make_forward(spec, w, "mlx_bf16")
        pids = list(spec.default_prompt)
        max_seq = len(pids) + gen_tokens + 2
        configs_out: dict[str, Any] = {}
        ref_ids_b1: list[int] | None = None

        for cfg_name, wire, cache_gb, static_kv, use_compile, bs in (
            ("eager_default_b1", False, None, False, False, 1),
            ("wired_cache2g_b1", True, 2.0, False, False, 1),
            ("static_kv_eager_b1", True, 2.0, True, False, 1),
            ("static_kv_compiled_b1", True, 2.0, True, True, 1),
            ("eager_wired_b4", True, 2.0, False, False, 4),
            ("static_kv_compiled_b4", True, 2.0, True, True, 4),
        ):
            if cache_gb is not None:
                mx.set_cache_limit(int(cache_gb * (1024**3)))
            if wire:
                mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
            else:
                mx.set_wired_limit(0)

            arr = mx.array([pids] * bs, dtype=mx.uint32)
            if not static_kv:
                # Warm
                lg, kv = fwd(arr, None, 0)
                t = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
                lg1, _ = fwd(t[:, None], kv, len(pids))
                mx.eval(lg1)
                mx.synchronize()
                # Timed
                lg, kv = fwd(arr, None, 0)
                tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
                mx.eval(tok)
                ids = [int(tok[0].item())]
                t0 = time.perf_counter()
                for s in range(1, gen_tokens):
                    lg, kv = fwd(tok[:, None], kv, len(pids) + s - 1)
                    tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
                    ids.append(int(tok[0].item()))
                mx.synchronize()
                dt = time.perf_counter() - t0
            else:
                step_fn = make_static_kv_step(spec, w, max_seq, use_compile=use_compile)
                dk = [mx.zeros((bs, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16) for _ in range(spec.n_layers)]
                dv = [mx.zeros((bs, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16) for _ in range(spec.n_layers)]
                dl, _, _ = step_fn(mx.zeros((bs, 1), dtype=mx.uint32), mx.array(0, dtype=mx.int32), dk, dv)
                mx.eval(dl)
                mx.synchronize()
                del dk, dv, dl
                lg, kv0 = fwd(arr, None, 0)
                ks, vs = [], []
                plen = len(pids)
                for ck, cv in kv0:
                    kb = mx.zeros((bs, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16)
                    vb = mx.zeros((bs, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16)
                    kb[:, :, :plen, :] = ck
                    vb[:, :, :plen, :] = cv
                    ks.append(kb)
                    vs.append(vb)
                mx.eval(lg, ks, vs)
                tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
                ids = [int(tok[0].item())]
                t0 = time.perf_counter()
                for s in range(1, gen_tokens):
                    lg, ks, vs = step_fn(tok[:, None], mx.array(plen + s - 1, dtype=mx.int32), ks, vs)
                    tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
                    ids.append(int(tok[0].item()))
                mx.synchronize()
                dt = time.perf_counter() - t0
            if ref_ids_b1 is None:
                ref_ids_b1 = ids
            agg_tps = (gen_tokens - 1) * bs / dt
            configs_out[cfg_name] = {
                "batch_size": bs,
                "agg_tok_per_s": round(agg_tps, 2),
                "per_stream_tok_per_s": round(agg_tps / bs, 2),
                "matches_eager_b1_greedy": ids == ref_ids_b1,
            }
            mx.clear_cache()

        out["models"][mk] = configs_out
        del w
        gc.collect()
        mx.clear_cache()
    return out


def audit_lossy(model_keys: list[str], gen_tokens: int) -> dict[str, Any]:
    out: dict[str, Any] = {"mlx_version": mx.__version__, "models": {}}
    with tempfile.TemporaryDirectory(prefix="lw-lossy-ref-") as td:
        for mk in model_keys:
            env = {**os.environ, "HF_HUB_OFFLINE": "1"}
            subprocess.run(
                [PY_LW, str(THIS_DIR / "baselines_runner.py"), "--model", mk, "--arm", "mlx_bf16", "--prompt-set", "6", "--gen-tokens", str(gen_tokens), "--prefill-lens", "14,128", "--measure-energy", "--save-ref-dir", td, "--out", f"{td}/{mk}_bf16.json"],
                check=True,
                capture_output=True,
                env=env,
            )
            m_res: dict[str, Any] = {}
            bf = json.loads(Path(f"{td}/{mk}_bf16.json").read_text())
            m_res["mlx_bf16"] = {
                "bpw": bf["bpw_total"],
                "fp_run_mb": round(bf["os_footprint_after_run"]["phys_footprint_bytes"] / 1e6, 2),
                "decode_tok_per_s": bf["decode_tok_per_s"],
                "prefill_sweep": bf["prefill_sweep"],
                "gpu_mj_per_tok": bf["energy"]["gpu_mj_per_tok"] if bf["energy"] else None,
            }
            for arm in ("mlx_q8", "mlx_q4", "mlx_mxfp4"):
                subprocess.run(
                    [PY_LW, str(THIS_DIR / "baselines_runner.py"), "--model", mk, "--arm", arm, "--prompt-set", "6", "--gen-tokens", str(gen_tokens), "--prefill-lens", "14,128", "--measure-energy", "--ref-dir", td, "--out", f"{td}/{mk}_{arm}.json"],
                    check=True,
                    capture_output=True,
                    env=env,
                )
                d = json.loads(Path(f"{td}/{mk}_{arm}.json").read_text())
                ea = d["exact_audit"]
                m_res[arm] = {
                    "bpw": d["bpw_total"],
                    "fp_run_mb": round(d["os_footprint_after_run"]["phys_footprint_bytes"] / 1e6, 2),
                    "decode_tok_per_s": d["decode_tok_per_s"],
                    "prefill_sweep": d["prefill_sweep"],
                    "gpu_mj_per_tok": d["energy"]["gpu_mj_per_tok"] if d["energy"] else None,
                    "prompt_top1_agree_pct": ea["prompt_logits_vs_ref"]["top1_agree_pct"],
                    "prompt_min_cosine": round(ea["prompt_logits_vs_ref"]["min_cosine"], 6),
                    "prompt_max_abs": round(ea["prompt_logits_vs_ref"]["max_abs_diff"], 4),
                    "greedy_exact_all_prompts": ea["greedy_exact_all_prompts"],
                    "greedy_token_agree_pct": ea["greedy_token_agree_pct"],
                }
            out["models"][mk] = m_res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("nf12", "mlx_tuning", "lossy"), required=True)
    ap.add_argument("--models", type=str, default="smollm135m,qwen05b,smollm17b,qwen7b")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    mkeys = [x.strip() for x in args.models.split(",") if x.strip()]
    if args.mode == "nf12":
        res = audit_nf12_models(mkeys, args.gen_tokens)
    elif args.mode == "mlx_tuning":
        res = audit_mlx_tuning(mkeys, args.gen_tokens)
    else:
        res = audit_lossy(mkeys, args.gen_tokens)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
