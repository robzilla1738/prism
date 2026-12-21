#!/usr/bin/env python3
"""Definitive Phase 3 paired fresh-process suite with live IOReport GPU-rail energy."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

VERIFIER_DIR = Path(__file__).resolve().parent
LAB_DIR = VERIFIER_DIR.parent
METAL_DIR = LAB_DIR / "metal"
RUST_STREAM_DIR = LAB_DIR / "rust_stream"
COMP_DIR = LAB_DIR / "competitors"
BOUNDS_DIR = LAB_DIR / "bounds"
SPEC_DIR = LAB_DIR / "prism_spec"
REPO_ROOT = LAB_DIR.parents[1]
OUT_DIR = VERIFIER_DIR / "paired_results"

PY_LW = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-lw/bin/python")
PY_COMP = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-comp/bin/python")
PY_NF12 = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-comp-nf12/bin/python")

QWEN_PROMPT = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]
SMOLLM_PROMPT = [1, 15043, 1116, 526, 366, 29973, 13, 1002, 338, 263, 1243, 29889, 13, 412]
PROMPTS_6 = ("code", "math", "prose", "chat", "rust", "explain")

for _p in (VERIFIER_DIR, BOUNDS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_paired_bench import (  # noqa: E402
    _git_metadata,
    _summary_stats,
    bootstrap_paired_ratio_ci,
    check_environment_clean,
)


def _footprint_self() -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(os.getpid()), "-j", str(jp)], check=True, capture_output=True)
        raw = json.loads(jp.read_text())
    finally:
        jp.unlink(missing_ok=True)
    bpu = int(raw.get("bytes per unit", 1))
    proc = raw["processes"][0]
    cats = proc.get("categories", {})
    aux = proc.get("auxiliary", {})
    return {
        "phys_footprint_bytes": int(proc["footprint"]) * bpu,
        "phys_footprint_peak_bytes": int(aux.get("phys_footprint_peak", proc["footprint"])) * bpu,
        "malloc_dirty_bytes": sum(int(v.get("dirty", 0)) * bpu for k, v in cats.items() if k.startswith("Malloc")),
        "graphics_dirty_bytes": sum(int(v.get("dirty", 0)) * bpu for k, v in cats.items() if "IOAccelerator" in k or "(graphics)" in k),
    }


def _vm_stat_self() -> dict[str, int]:
    out = subprocess.run(["vm_stat"], check=True, capture_output=True, text=True).stdout
    m_ps = re.search(r"page size of (\d+) bytes", out)
    ps = int(m_ps.group(1)) if m_ps else 16384

    def grab(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)", out)
        return int(m.group(1)) if m else 0

    return {
        "page_size": ps,
        "compressor_pages": grab("Pages occupied by compressor"),
        "swapins": grab("Swapins"),
        "swapouts": grab("Swapouts"),
        "pageouts": grab("Pageouts"),
    }


def _start_meter(baseline_gpu_w: float):
    if str(BOUNDS_DIR) not in sys.path:
        sys.path.insert(0, str(BOUNDS_DIR))
    from energy_meter import EnergyMeter

    return EnergyMeter(sample_interval_ms=25, baseline_gpu_watts=baseline_gpu_w)


def _forward_rival_last_logit(ids, cfg, w, mode: str):
    """Run rival forward slicing x[:, -1:, :] before lm_head to match Prism M=2048 last-logit eval."""
    import mlx.core as mx

    if mode == "nf12":
        import nf12.mlx as nm

    def lin(x, k):
        if mode == "bf16":
            return mx.matmul(x, w[k].T)
        if mode == "binade_r4":
            m = w[k]
            return m.as_linear(x) if hasattr(m, "as_linear") else m(x)
        return nm.linear(x, w[k])

    k_emb = "model.embed_tokens.weight"
    h = w[k_emb][ids] if mode == "bf16" else (w[k_emb](ids) if mode == "binade_r4" else nm.embedding(ids, w[k_emb]))
    b, t = ids.shape
    for i in range(cfg.n_layers):
        p = f"model.layers.{i}"
        xn = mx.fast.rms_norm(h, w[f"{p}.input_layernorm.weight"], cfg.rms_eps)
        q = lin(xn, f"{p}.self_attn.q_proj.weight")
        k = lin(xn, f"{p}.self_attn.k_proj.weight")
        v = lin(xn, f"{p}.self_attn.v_proj.weight")
        if cfg.has_qkv_bias:
            q = q + w[f"{p}.self_attn.q_proj.bias"]
            k = k + w[f"{p}.self_attn.k_proj.bias"]
            v = v + w[f"{p}.self_attn.v_proj.bias"]
        q = q.reshape(b, t, cfg.n_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, cfg.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, cfg.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
        ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim ** -0.5, mask="causal" if t > 1 else None)
        ao = ao.transpose(0, 2, 1, 3).reshape(b, t, cfg.n_heads * cfg.head_dim)
        h = h + lin(ao, f"{p}.self_attn.o_proj.weight")
        hn = mx.fast.rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_eps)
        g = lin(hn, f"{p}.mlp.gate_proj.weight")
        u = lin(hn, f"{p}.mlp.up_proj.weight")
        h = h + lin(g * mx.sigmoid(g) * u, f"{p}.mlp.down_proj.weight")
    h_last = mx.fast.rms_norm(h[:, -1:, :], w["model.norm.weight"], cfg.rms_eps)
    lm_key = "model.embed_tokens.weight" if cfg.tie_embeddings else "lm_head.weight"
    return lin(h_last, lm_key)


def _worker_main_llm(model_key: str, arm: str, gen_tokens: int, binade_cache_dir: str, baseline_gpu_w: float) -> dict:
    import mlx.core as mx

    vm0 = _vm_stat_self()
    mx.reset_peak_memory()
    is_rival = arm in ("bf16_0322_wired", "binade_r4_official", "bf16_0324", "nf12")

    with _start_meter(baseline_gpu_w) as meter:
        t_load0 = time.perf_counter()
        if not is_rival:
            for p in (METAL_DIR, RUST_STREAM_DIR):
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))
            from bench_long_context import forward_last_logit
            from gate4_capacity import forward_quant, load_model_quantized
            from living_llm import forward_mlx, forward_rex, load_model_mlx, load_model_plw
            import qwen_block
            from rex_core import RexKernelRunner

            specs = {
                "qwen7b": (qwen_block.QWEN25_7B_CFG, REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct", REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4", REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex3", QWEN_PROMPT),
                "smollm17b": (qwen_block.SMOLLM2_17B_CFG, REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct", REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex4", REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex3", SMOLLM_PROMPT),
            }
            cfg, mlx_p, rex4_p, rex3_p, prompt_ids = specs[model_key]
            vocab_size = cfg.vocab_size
            id_dtype = mx.uint32
            if arm == "mlx_bf16":
                model, orig_bytes = load_model_mlx(mlx_p, cfg)
                mx.clear_cache()
                res_bytes = orig_bytes
                runner = None
                step_fn = lambda ids, kv, off: forward_mlx(ids, model, cfg, kv, off)
                last_fn = lambda ids: forward_last_logit(ids, model, cfg, None, None, 0)[0]
            elif arm.startswith("prism_"):
                plw_p = rex3_p if "rex3" in arm else rex4_p
                prefill = "layer-exact" if arm.endswith("_lex") else "level-b-fused"
                runner = RexKernelRunner(prefill_mode=prefill, exact_m1=True)
                model, orig_bytes, res_bytes = load_model_plw(plw_p, cfg)
                step_fn = lambda ids, kv, off: forward_rex(ids, model, runner, cfg, kv, off)
                last_fn = lambda ids: forward_last_logit(ids, model, cfg, runner, None, 0)[0]
            else:
                bits = 8 if arm == "mlx_q8" else 4
                model, orig_bytes, res_bytes = load_model_quantized(mlx_p, cfg, bits=bits, group_size=64)
                step_fn = lambda ids, kv, off: forward_quant(ids, model, cfg, bits, 64, kv, off)

                def last_fn(ids):
                    ew, es, eb = model["embed"]
                    x = mx.dequantize(ew[ids], es[ids], eb[ids], group_size=64, bits=bits)
                    b, t, _ = x.shape
                    for layer in model["layers"]:
                        h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
                        ql = lambda a, wt: mx.quantized_matmul(a, wt[0], wt[1], wt[2], transpose=True, group_size=64, bits=bits)
                        q = ql(h, layer["self_attn.q_proj.weight"])
                        k = ql(h, layer["self_attn.k_proj.weight"])
                        v = ql(h, layer["self_attn.v_proj.weight"])
                        if cfg.has_qkv_bias:
                            q = q + layer["self_attn.q_proj.bias"]
                            k = k + layer["self_attn.k_proj.bias"]
                            v = v + layer["self_attn.v_proj.bias"]
                        q = q.reshape(b, t, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                        k = k.reshape(b, t, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                        v = v.reshape(b, t, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                        q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
                        k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
                        ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim ** -0.5, mask="causal" if t > 1 else None)
                        x = x + ql(ao.transpose(0, 2, 1, 3).reshape(b, t, cfg.hidden_size), layer["self_attn.o_proj.weight"])
                        h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
                        g = ql(h2, layer["mlp.gate_proj.weight"])
                        u = ql(h2, layer["mlp.up_proj.weight"])
                        x = x + ql((g * mx.sigmoid(g)) * u, layer["mlp.down_proj.weight"])
                    xl = mx.fast.rms_norm(x[:, -1:, :], model["norm"], cfg.rms_norm_eps)
                    wt = model.get("lm_head", model["embed"])
                    return mx.quantized_matmul(xl, wt[0], wt[1], wt[2], transpose=True, group_size=64, bits=bits)
        else:
            if str(COMP_DIR) not in sys.path:
                sys.path.insert(0, str(COMP_DIR))
            from bench_large_rivals import CONFIGS, list_shards, load_standalone, make_forward

            cfg = CONFIGS[model_key]
            prompt_ids = list(cfg.prompt_ids)
            vocab_size = cfg.vocab
            rival_mode = {"bf16_0322_wired": "bf16", "binade_r4_official": "binade_r4", "bf16_0324": "bf16", "nf12": "nf12"}[arm]
            id_dtype = mx.int32 if arm == "nf12" else mx.uint32
            if arm in ("bf16_0324", "nf12"):
                nm = None
                if arm == "nf12":
                    import nf12.mlx as nm
                w = {}
                orig_bytes = res_bytes = 0
                for shard in list_shards(cfg.path):
                    sd = mx.load(str(shard))
                    for k, v in sd.items():
                        orig_bytes += v.nbytes
                        if arm == "nf12" and v.ndim == 2 and v.dtype == mx.bfloat16:
                            nw = nm.encode(v)
                            res_bytes += nw.nbytes
                            w[k] = nw
                        else:
                            mx.eval(v)
                            res_bytes += v.nbytes
                            w[k] = v
                    del sd
                    gc.collect()
                    mx.clear_cache()
            else:
                w, meta = load_standalone(
                    cfg,
                    rival_mode,
                    binade_cache_dir=binade_cache_dir if arm == "binade_r4_official" else "",
                    wire=True,
                    cache_limit_gb=2.0,
                )
                if arm == "bf16_0322_wired":
                    mx.eval(*w.values())
                orig_bytes = int(meta["orig_bytes"])
                res_bytes = int(meta["resident_bytes"])
            step_fn = make_forward(cfg, w, rival_mode)
            last_fn = lambda ids: _forward_rival_last_logit(ids, cfg, w, rival_mode)

        mx.synchronize()
        load_s = time.perf_counter() - t_load0
        mx_active_load = int(mx.get_active_memory())
        fp_load = _footprint_self()
        meter.mark("load_done")

        p14 = mx.array([prompt_ids], dtype=id_dtype)
        p128 = mx.array([[(i * 131 + 17) % vocab_size for i in range(128)]], dtype=id_dtype)
        p2048 = mx.array([[(i * 131 + 17) % vocab_size for i in range(2048)]], dtype=id_dtype)

        # Warmup outside timed energy/latency window
        lg, kv = step_fn(p14, None, 0)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        lg1, kv = step_fn(mx.array([[tok]], dtype=id_dtype), kv, len(prompt_ids))
        mx.eval(lg1)
        mx.eval(step_fn(p128, None, 0)[0])
        mx.eval(last_fn(p2048[:1, :256]))
        mx.synchronize()
        del lg, kv, lg1
        mx.clear_cache()
        meter.mark("warmup_done")

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        lg, kv = step_fn(p14, None, 0)
        next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        mx.synchronize()
        pf14_ms = (time.perf_counter() - t0) * 1e3
        meter.mark("pf14_done")

        t_d0 = time.perf_counter()
        for step in range(gen_tokens - 1):
            lg, kv = step_fn(mx.array([[next_tok]], dtype=id_dtype), kv, len(prompt_ids) + step)
            next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        mx.synchronize()
        dec_ms = (time.perf_counter() - t_d0) * 1e3
        dec_tps = (gen_tokens - 1) / (dec_ms / 1e3)
        meter.mark("decode_done")
        del lg, kv

        t_128 = time.perf_counter()
        mx.eval(step_fn(p128, None, 0)[0])
        mx.synchronize()
        pf128_ms = (time.perf_counter() - t_128) * 1e3

        pf2048_ms = float("nan")
        if model_key == "qwen7b":
            mx.clear_cache()
            t_2k = time.perf_counter()
            mx.eval(last_fn(p2048))
            mx.synchronize()
            pf2048_ms = (time.perf_counter() - t_2k) * 1e3
        meter.mark("prefills_done")

        mx_peak_run = int(mx.get_peak_memory())
        fp_run = _footprint_self()
        vm1 = _vm_stat_self()

    e = meter.result
    phases = e["phases"]
    p_load = phases.get("start_to_load_done")
    p_pf14 = phases.get("warmup_done_to_pf14_done")
    p_dec = phases.get("pf14_done_to_decode_done")
    dec_j = p_dec["gpu_energy_j"] if p_dec else None
    dec_w = p_dec["gpu_watts_mean"] if p_dec else None
    dec_j_above = p_dec.get("gpu_energy_above_idle_j") if p_dec else None
    new_toks = gen_tokens - 1
    pf14_j = p_pf14["gpu_energy_j"] if p_pf14 else None
    load_j = p_load["gpu_energy_j"] if p_load else None
    return {
        "suite": f"{model_key}_main",
        "arm": arm,
        "mlx_version": mx.__version__,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "prefill_14_ms": pf14_ms,
        "decode_ms": dec_ms,
        "decode_tok_per_s": dec_tps,
        "prefill_128_ms": pf128_ms,
        "prefill_2048_ms": pf2048_ms,
        "mlx_active_load_bytes": mx_active_load,
        "mlx_peak_run_bytes": mx_peak_run,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "graphics_dirty_bytes": fp_run["graphics_dirty_bytes"],
        "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
        "energy_scope": e["measurement_scope"],
        "energy_samples": e["sample_count"],
        "gpu_mean_watts_decode": dec_w,
        "gpu_j_per_tok_raw": (dec_j / new_toks) if dec_j is not None else None,
        "gpu_j_per_tok_above_idle": (dec_j_above / new_toks) if dec_j_above is not None else None,
        "gpu_task_j_pf14_dec": (pf14_j + dec_j) if (pf14_j is not None and dec_j is not None) else None,
        "gpu_task_j_load_pf14_dec": (load_j + pf14_j + dec_j) if (load_j is not None and pf14_j is not None and dec_j is not None) else None,
    }


def _worker_prism_spec(model_key: str, arm: str, gen_tokens: int, baseline_gpu_w: float) -> dict:
    import mlx.core as mx

    for p in (METAL_DIR, SPEC_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from bench_e2e_prism_spec import PROMPTS_FILE, _assign_runner, forward_spec, generate_spec, load_spec_model
    from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx

    model_path, cfg = MODEL_SPECS[model_key]
    prompts_map = json.loads(PROMPTS_FILE.read_text())[model_key]
    vm0 = _vm_stat_self()
    mx.reset_peak_memory()

    spec_cfg = {
        "mlx_bf16": ("mlx", 0, 0.0),
        "mxfp4_e1m7_cg45": ("mxfp4-e1m7", 7, 0.45),
        "mxfp4_e1m7_cg70": ("mxfp4-e1m7", 7, 0.70),
        "bs8_cg70": ("bs8", 7, 0.70),
    }
    spec_arm, max_k, conf_theta = spec_cfg[arm]

    with _start_meter(baseline_gpu_w) as meter:
        t0 = time.perf_counter()
        if spec_arm == "mlx":
            model, orig_bytes = load_model_mlx(model_path, cfg)
            mx.clear_cache()
            res_bytes = orig_bytes
            runner = emb_kern = None
            load_s = time.perf_counter() - t0
        else:
            runner, emb_kern = _assign_runner(spec_arm, verify_mode="exact")
            model, orig_bytes, res_bytes, load_s = load_spec_model(model_path, cfg, spec_arm)
        mx.synchronize()
        mx_act_load = int(mx.get_active_memory())
        fp_load = _footprint_self()
        meter.mark("load_done")

        # Warmup outside timed energy window (compile draft + every verify M=1..max_k+1)
        w_pids = prompts_map["code"][:12]
        if spec_arm == "mlx":
            wl, _ = forward_mlx(mx.array([w_pids[:4]], dtype=mx.int32), model, cfg, None, 0)
            mx.eval(wl)
        else:
            wl, _ = forward_spec(mx.array([w_pids[:1]], dtype=mx.int32), model, runner, emb_kern, spec_arm, cfg, None, 0, draft_only=True)
            mx.eval(wl)
            for m in range(1, max_k + 2):
                wl, _ = forward_spec(mx.array([w_pids[:m]], dtype=mx.int32), model, runner, emb_kern, spec_arm, cfg, None, 0, draft_only=False, last_logit_only=True)
                mx.eval(wl)
        mx.synchronize()
        mx.clear_cache()
        meter.mark("warmup_done")

        mx.reset_peak_memory()
        per_prompt = {}
        tot_toks = 0
        tot_s = 0.0
        tot_rounds = tot_drafted = tot_accepted = 0
        for pname in PROMPTS_6:
            pids = prompts_map[pname]
            if spec_arm == "mlx":
                lg, kv = forward_mlx(mx.array([pids], dtype=mx.int32), model, cfg, None, 0)
                mx.eval(lg)
                tok = int(mx.argmax(lg[0, -1]).item())
                tg0 = time.perf_counter()
                for j in range(gen_tokens - 1):
                    lg, kv = forward_mlx(mx.array([[tok]], dtype=mx.int32), model, cfg, kv, len(pids) + j)
                    tok = int(mx.argmax(lg[0, -1]).item())
                mx.synchronize()
                dt = time.perf_counter() - tg0
                ntoks = gen_tokens - 1
                per_prompt[pname] = ntoks / max(dt, 1e-9)
                tot_toks += ntoks
                tot_s += dt
            else:
                _, st = generate_spec(model, runner, emb_kern, spec_arm, cfg, pids, gen_tokens, max_k, conf_theta)
                mx.synchronize()
                per_prompt[pname] = float(st["decode_tok_s"])
                tot_toks += int(st["tokens_all"])
                tot_s += float(st["tokens_all"]) / max(float(st["decode_tok_s"]), 1e-9)
                tot_rounds += int(st.get("rounds", 0))
                tot_drafted += int(st.get("drafted", 0))
                tot_accepted += int(st.get("accepted", 0))
        meter.mark("all_prompts_done")
        mx_peak_run = int(mx.get_peak_memory())
        fp_run = _footprint_self()
        vm1 = _vm_stat_self()

    e = meter.result
    p_all = e["phases"].get("warmup_done_to_all_prompts_done")
    gen_j = p_all["gpu_energy_j"] if p_all else None
    gen_j_above = p_all.get("gpu_energy_above_idle_j") if p_all else None
    return {
        "suite": f"prism_spec_{model_key}",
        "arm": arm,
        "mlx_version": mx.__version__,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "agg_tok_per_s": tot_toks / max(tot_s, 1e-9),
        "code_tok_per_s": per_prompt["code"],
        "math_tok_per_s": per_prompt["math"],
        "prose_tok_per_s": per_prompt["prose"],
        "chat_tok_per_s": per_prompt["chat"],
        "rust_tok_per_s": per_prompt["rust"],
        "explain_tok_per_s": per_prompt["explain"],
        "mean_tau": (tot_toks / tot_rounds) if tot_rounds else 1.0,
        "mean_k_eff": (tot_drafted / tot_rounds) if tot_rounds else 0.0,
        "acc_rate": (tot_accepted / tot_drafted) if tot_drafted else 0.0,
        "mlx_active_load_bytes": mx_act_load,
        "mlx_peak_run_bytes": mx_peak_run,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
        "energy_scope": e["measurement_scope"],
        "energy_samples": e["sample_count"],
        "gpu_mean_watts_gen": p_all["gpu_watts_mean"] if p_all else None,
        "gpu_j_per_tok_raw": (gen_j / tot_toks) if gen_j is not None else None,
        "gpu_j_per_tok_above_idle": (gen_j_above / tot_toks) if gen_j_above is not None else None,
        "gpu_total_6prompt_j": gen_j,
    }


def _worker_granite(arm: str) -> dict:
    import mlx.core as mx

    for p in (METAL_DIR, RUST_STREAM_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from granite_check import GRANITE_PLW, GRANITE_RAW, forward_granite
    from plw_loader import load_plw_rex_model
    from rex_core import RexKernelRunner

    mx.reset_peak_memory()
    if arm == "mlx_bf16":
        w = mx.load(str(GRANITE_RAW))
        mx.eval(*w.values())
        orig_bytes = res_bytes = sum(v.nbytes for v in w.values())
        runner = None
    else:
        w, stats = load_plw_rex_model(GRANITE_PLW, verify_crc=True)
        orig_bytes = int(stats["orig_tensor_bytes"])
        res_bytes = int(stats["resident_bytes"])
        runner = RexKernelRunner(prefill_mode="slab-exact" if arm == "prism_rex4_slab" else "level-b-fused", exact_m1=True)

    seqs = {s: mx.array([[(i * 97 + 5) % 50265 for i in range(s)]], dtype=mx.uint32) for s in (1, 16, 64, 128)}
    for arr in seqs.values():
        mx.eval(forward_granite(arr, w, runner))
    mx.synchronize()
    mx.reset_peak_memory()
    mx_act0 = int(mx.get_active_memory())
    timings = {}
    for s, arr in seqs.items():
        reps = []
        for _ in range(5):
            ts = time.perf_counter()
            mx.eval(forward_granite(arr, w, runner))
            mx.synchronize()
            reps.append((time.perf_counter() - ts) * 1e3)
        timings[f"seq{s}_ms"] = float(np.median(reps))
    mx_peak = int(mx.get_peak_memory())
    fp_run = _footprint_self()
    return {
        "suite": "granite125m_main",
        "arm": arm,
        "mlx_version": mx.__version__,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        **timings,
        "mx_active_bytes": mx_act0,
        "mx_peak_run_bytes": mx_peak,
        "mx_extra_peak_bytes": mx_peak - mx_act0,
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
    }


SUITE_DEFS = {
    "qwen7b_main": [
        ("mlx_bf16", PY_LW),
        ("prism_rex4_lbf", PY_LW),
        ("prism_rex3_lbf", PY_LW),
        ("prism_rex4_lex", PY_LW),
        ("prism_rex3_lex", PY_LW),
        ("bf16_0322_wired", PY_COMP),
        ("binade_r4_official", PY_COMP),
        ("bf16_0324", PY_NF12),
        ("nf12", PY_NF12),
        ("mlx_q8", PY_LW),
        ("mlx_q4", PY_LW),
    ],
    "smollm17b_main": [
        ("mlx_bf16", PY_LW),
        ("prism_rex4_lbf", PY_LW),
        ("prism_rex3_lbf", PY_LW),
        ("bf16_0322_wired", PY_COMP),
        ("binade_r4_official", PY_COMP),
        ("bf16_0324", PY_NF12),
        ("nf12", PY_NF12),
        ("mlx_q8", PY_LW),
        ("mlx_q4", PY_LW),
    ],
    "prism_spec_qwen7b": [
        ("mlx_bf16", PY_LW),
        ("mxfp4_e1m7_cg45", PY_LW),
        ("mxfp4_e1m7_cg70", PY_LW),
        ("bs8_cg70", PY_LW),
    ],
    "prism_spec_smollm17b": [
        ("mlx_bf16", PY_LW),
        ("mxfp4_e1m7_cg70", PY_LW),
        ("bs8_cg70", PY_LW),
    ],
    "granite125m_main": [
        ("mlx_bf16", PY_LW),
        ("prism_rex4_slab", PY_LW),
        ("prism_rex4_lbf", PY_LW),
    ],
}


def _run_child(py: Path, suite: str, arm: str, gen_tokens: int, binade_cache_dir: str, baseline_gpu_w: float, out_json: Path) -> dict:
    cmd = [
        str(py), str(Path(__file__).resolve()), "--worker",
        "--suite", suite, "--arm", arm,
        "--gen-tokens", str(gen_tokens),
        "--binade-cache-dir", binade_cache_dir,
        "--baseline-gpu-w", str(baseline_gpu_w),
        "--out", str(out_json),
    ]
    load_before = list(os.getloadavg())
    t0 = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+t") as err_f:
        proc = subprocess.Popen(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), stdout=subprocess.DEVNULL, stderr=err_f, text=True)
        while True:
            pid_done, status, _ = os.wait4(proc.pid, 0)
            if pid_done == proc.pid:
                break
        wall_s = time.perf_counter() - t0
        load_after = list(os.getloadavg())
        err_f.seek(0)
        stderr = err_f.read()
    if os.WIFSIGNALED(status) or os.WEXITSTATUS(status) != 0:
        raise RuntimeError(f"{suite}/{arm} failed (status={status}): {stderr[-900:]}")
    rec = json.loads(out_json.read_text())
    rec["subprocess_wall_s"] = wall_s
    rec["loadavg_before"] = load_before
    rec["loadavg_after"] = load_after
    return rec


def _prepare_binade_cache(model_key: str) -> tuple[Path, dict]:
    cache_dir = Path(tempfile.mkdtemp(prefix=f"p3_binade_{model_key}_"))
    out_j = cache_dir / "enc.json"
    cmd = [str(PY_COMP), str(VERIFIER_DIR / "bench_rivals_exact_and_cached.py"), "--encode-binade", "--model", model_key, "--cache-dir", str(cache_dir), "--out", str(out_j)]
    p = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True, capture_output=True)
    if p.returncode != 0:
        shutil.rmtree(cache_dir, ignore_errors=True)
        raise RuntimeError(f"binade cache encode failed: {p.stderr[-800:]}")
    meta = json.loads(out_j.read_text())
    return cache_dir, {k: v for k, v in meta.items() if k != "manifest"}


def run_suite(suite: str, pairs: int, seed: int, allow_contaminated: bool) -> dict:
    from energy_meter import measure_idle_baseline, probe_rail_status

    env_pre = check_environment_clean()
    if not env_pre["clean"] and not allow_contaminated:
        raise RuntimeError(f"Contaminated env: {env_pre}")

    rail_status = probe_rail_status(0.25)
    idle = measure_idle_baseline(0.6)
    base_gpu_w = float(idle["gpu_watts"] or 0.0)
    print(f"=== SUITE {suite} (pairs={pairs}, idle_gpu={base_gpu_w:.3f}W, rail={rail_status['gpu_energy']}) ===", flush=True)

    cache_dir = None
    enc_meta = None
    if suite in ("qwen7b_main", "smollm17b_main"):
        mk = "qwen7b" if suite.startswith("qwen7b") else "smollm17b"
        cache_dir, enc_meta = _prepare_binade_cache(mk)
        print(f"  binade_r4 cache encoded once in {enc_meta['encode_s']:.2f}s ({enc_meta['bpw']:.4f} bpw)", flush=True)

    gen_tokens = 64 if suite == "qwen7b_main" else (160 if suite == "smollm17b_main" else 96)
    arms = SUITE_DEFS[suite]
    rng = random.Random(seed)
    rows: list[dict] = []
    try:
        with tempfile.TemporaryDirectory(prefix=f"p3_{suite}_") as td:
            tmp = Path(td)
            for p_idx in range(pairs):
                order = list(arms)
                rng.shuffle(order)
                for s_idx, (arm, py) in enumerate(order):
                    time.sleep(0.6)  # GPU energy tail cooldown per bounds #59
                    rec = _run_child(py, suite, arm, gen_tokens, str(cache_dir) if cache_dir else "", base_gpu_w, tmp / f"p{p_idx}_{arm}.json")
                    rec["pair_idx"] = p_idx
                    rec["slot_idx"] = s_idx
                    rows.append(rec)
                    if suite == "granite125m_main":
                        print(f"  [p{p_idx} s{s_idx}] {arm:18s} s1={rec['seq1_ms']:.2f} s16={rec['seq16_ms']:.2f} s128={rec['seq128_ms']:.2f} mx_extra={rec['mx_extra_peak_bytes']/1e6:.1f}MB", flush=True)
                    elif suite.startswith("prism_spec_"):
                        jt = rec["gpu_j_per_tok_raw"]
                        jt_s = f"{jt*1e3:.1f}mJ/t" if jt is not None else "n/a"
                        print(f"  [p{p_idx} s{s_idx}] {arm:18s} agg={rec['agg_tok_per_s']:6.2f} code={rec['code_tok_per_s']:6.2f} math={rec['math_tok_per_s']:6.2f} tau={rec['mean_tau']:.2f} fp={rec['fp_run_bytes']/1e6:7.1f}MB pk={rec['fp_peak_bytes']/1e6:7.1f}MB gpu={jt_s} l1={rec['loadavg_before'][0]:.1f}", flush=True)
                    else:
                        jt = rec["gpu_j_per_tok_raw"]
                        jt_s = f"{jt*1e3:.1f}mJ/t" if jt is not None else "n/a"
                        print(f"  [p{p_idx} s{s_idx}] {arm:18s} dec={rec['decode_tok_per_s']:6.2f} pf14={rec['prefill_14_ms']:5.1f} pf128={rec['prefill_128_ms']:5.1f} pf2k={rec['prefill_2048_ms']:6.1f} fp={rec['fp_run_bytes']/1e6:7.1f}MB gpu={jt_s} l1={rec['loadavg_before'][0]:.1f}", flush=True)
    finally:
        if cache_dir is not None:
            shutil.rmtree(cache_dir, ignore_errors=True)

    env_post = check_environment_clean()
    by_arm = {a: sorted([r for r in rows if r["arm"] == a], key=lambda r: r["pair_idx"]) for a, _ in arms}
    if suite == "granite125m_main":
        metrics = ("seq1_ms", "seq16_ms", "seq64_ms", "seq128_ms", "mx_extra_peak_bytes", "fp_run_bytes")
    elif suite.startswith("prism_spec_"):
        metrics = ("agg_tok_per_s", "code_tok_per_s", "math_tok_per_s", "prose_tok_per_s", "chat_tok_per_s", "rust_tok_per_s", "explain_tok_per_s", "mean_tau", "fp_run_bytes", "fp_peak_bytes", "gpu_j_per_tok_raw", "gpu_j_per_tok_above_idle", "gpu_total_6prompt_j")
    else:
        metrics = ("decode_tok_per_s", "prefill_14_ms", "prefill_128_ms", "prefill_2048_ms", "load_s", "fp_load_bytes", "fp_run_bytes", "fp_peak_bytes", "gpu_mean_watts_decode", "gpu_j_per_tok_raw", "gpu_j_per_tok_above_idle", "gpu_task_j_pf14_dec")

    summary = {}
    for arm, _ in arms:
        lst = by_arm[arm]
        base_arm = "bf16_0322_wired" if arm == "binade_r4_official" else ("bf16_0324" if arm == "nf12" else "mlx_bf16")
        stats = {}
        vs_mlx = {}
        vs_match = {}
        for m in metrics:
            vals = [float(r[m]) for r in lst if r.get(m) is not None and not np.isnan(float(r[m]))]
            if not vals:
                continue
            stats[m] = _summary_stats(vals)
            if arm != "mlx_bf16":
                bvals = [float(r[m]) for r in by_arm["mlx_bf16"] if r.get(m) is not None and not np.isnan(float(r[m]))]
                if len(bvals) == len(vals) == pairs and all(v > 0 for v in bvals) and all(v > 0 for v in vals):
                    vs_mlx[m] = bootstrap_paired_ratio_ci(bvals, vals, seed=seed)
            if arm != base_arm and base_arm != "mlx_bf16":
                mvals = [float(r[m]) for r in by_arm[base_arm] if r.get(m) is not None and not np.isnan(float(r[m]))]
                if len(mvals) == len(vals) == pairs and all(v > 0 for v in mvals) and all(v > 0 for v in vals):
                    vs_match[m] = bootstrap_paired_ratio_ci(mvals, vals, seed=seed)
        summary[arm] = {
            "mlx_version": lst[0]["mlx_version"],
            "bits_per_weight": lst[0]["bits_per_weight"],
            "weight_saving_pct": lst[0].get("weight_saving_pct", 0.0),
            "matched_baseline": base_arm,
            "stats": stats,
            "vs_mlx_bf16": vs_mlx,
            "vs_matched_baseline": vs_match,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "suite": suite,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_metadata(),
        "platform": {"macos": platform.mac_ver()[0], "machine": platform.machine()},
        "pairs": pairs,
        "seed": seed,
        "idle_baseline": idle,
        "rail_status": rail_status,
        "binade_encode_once": enc_meta,
        "contaminated": not (env_pre["clean"] and env_post["clean"]),
        "env_pre": env_pre,
        "env_post": env_post,
        "summary": summary,
        "raw_samples": rows,
    }
    (OUT_DIR / f"phase3_{suite}.json").write_text(json.dumps(report, indent=2) + "\n")
    cols = list(rows[0].keys())
    with (OUT_DIR / f"phase3_{suite}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--suite", choices=list(SUITE_DEFS.keys()))
    ap.add_argument("--suites", type=str, default="granite125m_main,smollm17b_main,qwen7b_main,prism_spec_smollm17b,prism_spec_qwen7b")
    ap.add_argument("--arm", type=str, default="")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--binade-cache-dir", type=str, default="")
    ap.add_argument("--baseline-gpu-w", type=float, default=0.0)
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--allow-contaminated", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.worker:
        if args.suite == "granite125m_main":
            res = _worker_granite(args.arm)
        elif args.suite.startswith("prism_spec_"):
            mk = "qwen7b" if args.suite.endswith("qwen7b") else "smollm17b"
            res = _worker_prism_spec(mk, args.arm, args.gen_tokens, args.baseline_gpu_w)
        else:
            mk = "qwen7b" if args.suite.startswith("qwen7b") else "smollm17b"
            res = _worker_main_llm(mk, args.arm, args.gen_tokens, args.binade_cache_dir, args.baseline_gpu_w)
        Path(args.out).write_text(json.dumps(res))
        return

    for suite in [s.strip() for s in args.suites.split(",") if s.strip()]:
        run_suite(suite, args.pairs, args.seed, args.allow_contaminated)


if __name__ == "__main__":
    main()
