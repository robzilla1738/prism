#!/usr/bin/env python3
"""Cycle 3B & Sealed 3-Family 10-pair randomized fresh-process benchmark suite.

Measures ALL arms across identical tokenized prompts (`gen_tokens=64`) in fresh OS
subprocesses with isolated `footprint -p <pid> -j` peaks, `vm_stat` swapout deltas,
unprivileged `IOReport` GPU-rail energy (`raw` and `above_idle`, excluding `0.0` glitches
with valid `n`), `GPUPH` `P13%`, `TTFT`, `total_request_ms`, `batch=1` & `batch=4`,
`software_accounted_buffer_bytes` (+ `128 B` CL for `int6`), per-sample `loadavg` +
`offenders`, clean-subset (`load1 <= 4.0`) vs all-pairs summaries, and paired
`geomean_ratio` 10,000-resample bootstrap 95% CIs.

Mandatory honesty disclosures baked into every output JSON:
  - `hw_dram_bytes_status = "UNVERIFIED_UNPRIVILEGED"`
  - `byte_counter_label = "software_accounted_buffer_bytes"`
  - `energy_scope = "gpu_rail_only_ioreport_nj"`
  - `whole_system_power = "UNVERIFIED_UNPRIVILEGED"`
  - `physical_16gb_capacity = "UNVERIFIED"`

Offline only (`HF_HUB_OFFLINE=1`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

VER_DIR = Path(__file__).resolve().parent
LAB_DIR = VER_DIR.parents[1]
REPO_ROOT = LAB_DIR.parents[1]
EXEC_DIR = VER_DIR.parent / "exec"
BASE_DIR = VER_DIR.parent / "baselines"
METAL_DIR = LAB_DIR / "metal"
SPEC_DIR = LAB_DIR / "prism_spec"
PROMPTS_JSON = SPEC_DIR / "prompts_tokenized.json"
MODELS_ROOT = REPO_ROOT / "target/lw-models"

PY_LW = str(Path(__file__).resolve().parents[5] / ".venv-lw/bin/python")
PY_COMP = str(Path(__file__).resolve().parents[5] / ".venv-comp/bin/python")
PY_NF12 = str(Path(__file__).resolve().parents[5] / ".venv-comp-nf12/bin/python")

for _p in (LAB_DIR / "verifier", LAB_DIR / "bounds", VER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import energy_meter as em  # noqa: E402
import run_paired_bench as rpb  # noqa: E402


def _read_swapouts() -> int:
    out = subprocess.check_output(["vm_stat"], text=True)
    for line in out.splitlines():
        if line.startswith("Swapouts:"):
            return int(line.split(":")[1].strip().rstrip("."))
    return 0


def _footprint_bytes() -> tuple[int, int]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(os.getpid()), "-j", str(jp)], check=True, capture_output=True)
        d = json.loads(jp.read_text())
        assert d.get("bytes per unit", 1) == 1
        proc = d["processes"][0]
        aux = proc.get("auxiliary", {})
        return int(proc["footprint"]) , int(aux.get("phys_footprint_peak", proc["footprint"]))
    finally:
        jp.unlink(missing_ok=True)


def _worker_lw(
    model_key: str,
    model_dir: str,
    prompts_file: str,
    cache_dir: str,
    arm: str,
    gen_tokens: int,
    draft_k: int,
    conf_tau: float,
    idle_gpu_w: float,
    run_batch4: bool,
) -> dict[str, Any]:
    for p in (METAL_DIR, SPEC_DIR, EXEC_DIR, LAB_DIR / "rust_stream"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import mlx.core as mx
    from ba12_core import Ba12Runner
    from ba12_llm import forward_ba12, load_model_ba12
    from bench_e2e_prism_spec import _assign_runner, generate_spec, load_spec_model_cached
    from diagnose_energy_prefill import GpuTelemetry
    from e1m7_ba_core import PrismAdaptV2Runner
    from hf_loader import forward_hf_mlx, load_hf_model_mlx
    from living_llm import MODEL_SPECS, forward_mlx, forward_rex, load_model_mlx, load_model_plw
    from prism_adapt_v2 import bench_batch4, load_model_pav2, spec_generate as pav2_spec_generate
    from rex_core import RexKernelRunner

    use_hf = bool(model_dir)
    if use_hf:
        src_path = Path(model_dir).resolve()
        prompts: dict[str, list[int]] = json.loads(Path(prompts_file).read_text())
        tag = src_path.name.lower()
    else:
        src_path, legacy_cfg = MODEL_SPECS[model_key]
        prompts = (
            json.loads(Path(prompts_file).read_text())
            if prompts_file
            else json.loads(PROMPTS_JSON.read_text())[model_key]
        )
        tag = model_key

    load_before = list(os.getloadavg())
    sw0 = _read_swapouts()
    mx.reset_peak_memory()
    t_load0 = time.perf_counter()

    cfg: Any = None
    runner: Any = None
    embed_k: Any = None
    if arm == "mlx_bf16":
        if use_hf:
            model, cfg, orig_b = load_hf_model_mlx(src_path)
        else:
            model, orig_b = load_model_mlx(src_path, legacy_cfg)
            cfg = legacy_cfg
        res_b = orig_b
    elif arm == "ba12_g4_lex":
        model, orig_b, res_b = load_model_ba12(model_key)
        cfg = legacy_cfg
        runner = Ba12Runner(prefill_mode="layer-exact")
    elif arm == "prism_rex4_lex":
        plw_dir = MODELS_ROOT / (
            "Qwen2.5-7B-Instruct-plw-rex4" if model_key == "qwen7b" else "SmolLM2-1.7B-Instruct-plw-rex4"
        )
        model, orig_b, res_b = load_model_plw(plw_dir, legacy_cfg)
        cfg = legacy_cfg
        runner = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
    elif arm == "prism_spec_e1m7":
        spec_dir = MODELS_ROOT / (
            "Qwen2.5-7B-Instruct-spec-e1m7" if model_key == "qwen7b" else "SmolLM2-1.7B-Instruct-spec-e1m7"
        )
        model, orig_b, res_b, _ = load_spec_model_cached(spec_dir, legacy_cfg, "mxfp4-e1m7")
        cfg = legacy_cfg
        runner, embed_k = _assign_runner("mxfp4-e1m7", "exact")
    elif arm in ("pav2_ba12", "pav2_int6"):
        lmh_mode = "int6" if arm == "pav2_int6" else "ba12"
        cdir = Path(cache_dir) if cache_dir else None
        model, cfg, orig_b, res_b = load_model_pav2(tag, src_path, lmh_mode, cache_dir=cdir)
        runner = PrismAdaptV2Runner(track_bytes=True)
    else:
        raise ValueError(f"Unknown lw arm: {arm}")

    mx.synchronize()
    load_s = time.perf_counter() - t_load0

    def run_dense_prompt(ids: list[int], n_tok: int, step_fn) -> tuple[float, float, int]:
        tp = time.perf_counter()
        lg, kv = step_fn(mx.array([ids], dtype=mx.uint32), None, 0)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        mx.synchronize()
        ttft_ms = (time.perf_counter() - tp) * 1000.0
        td = time.perf_counter()
        for st in range(n_tok - 1):
            lg, kv = step_fn(mx.array([[tok]], dtype=mx.uint32), kv, len(ids) + st)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        mx.synchronize()
        dec_ms = (time.perf_counter() - td) * 1000.0
        return ttft_ms, dec_ms, n_tok - 1

    def run_e1m7_prompt(ids: list[int], n_tok: int) -> tuple[float, float, int, float]:
        _, st = generate_spec(
            model, runner, embed_k, "mxfp4-e1m7", cfg, ids, n_tok,
            max_k=7, conf_theta=0.70,
        )
        n_new = int(st["tokens_all"])
        dec_ms = (n_new / max(float(st["decode_tok_s"]), 1e-9)) * 1000.0
        return float(st["prefill_ms"]), dec_ms, n_new, float(st.get("mean_tau", 1.0))

    first_ids = next(iter(prompts.values()))
    if arm == "mlx_bf16":
        step_fn = (
            (lambda i, kv, off: forward_hf_mlx(i, model, cfg, kv, off))
            if use_hf
            else (lambda i, kv, off: forward_mlx(i, model, cfg, kv, off))
        )
        run_dense_prompt(first_ids, 8, step_fn)
    elif arm == "ba12_g4_lex":
        step_fn = lambda i, kv, off: forward_ba12(i, model, runner, cfg, kv, off)
        run_dense_prompt(first_ids, 8, step_fn)
    elif arm == "prism_rex4_lex":
        step_fn = lambda i, kv, off: forward_rex(i, model, runner, cfg, kv, off)
        run_dense_prompt(first_ids, 8, step_fn)
    elif arm == "prism_spec_e1m7":
        run_e1m7_prompt(first_ids, 12)
    elif arm in ("pav2_ba12", "pav2_int6"):
        pav2_spec_generate(first_ids, model, runner, cfg, 12, draft_k=draft_k, conf_tau=conf_tau)
    mx.synchronize()

    time.sleep(0.6)
    tel = GpuTelemetry()
    s0 = tel.snap()
    t_all0 = time.perf_counter()
    per_prompt: dict[str, dict[str, Any]] = {}
    tot_new = 0
    tot_dec_s = 0.0
    ttfts: list[float] = []
    req_ms_list: list[float] = []
    taus: list[float] = []
    sw_gb_toks: list[float] = []
    byte_ratios: list[float] = []
    lmh_fbs = 0
    lmh_survs: list[float] = []

    for pn, ids in prompts.items():
        if arm in ("mlx_bf16", "ba12_g4_lex", "prism_rex4_lex"):
            ttft_ms, dec_ms, n_new = run_dense_prompt(ids, gen_tokens, step_fn)
            per_prompt[pn] = {
                "ttft_ms": round(ttft_ms, 2),
                "dec_ms": round(dec_ms, 2),
                "total_request_ms": round(ttft_ms + dec_ms, 2),
                "tok_s": round(n_new / (dec_ms / 1e3), 2),
                "sw_gb_per_tok": round(res_b / 1e9, 3),
                "byte_ratio_vs_bf16": round(res_b / orig_b, 4),
            }
            tot_new += n_new
            tot_dec_s += dec_ms / 1e3
            ttfts.append(ttft_ms)
            req_ms_list.append(ttft_ms + dec_ms)
            sw_gb_toks.append(res_b / 1e9)
            byte_ratios.append(res_b / orig_b)
        elif arm == "prism_spec_e1m7":
            ttft_ms, dec_ms, n_new, tau = run_e1m7_prompt(ids, gen_tokens)
            per_prompt[pn] = {
                "ttft_ms": round(ttft_ms, 2),
                "dec_ms": round(dec_ms, 2),
                "total_request_ms": round(ttft_ms + dec_ms, 2),
                "tok_s": round(n_new / (dec_ms / 1e3), 2),
                "E_tau": round(tau, 3),
            }
            tot_new += n_new
            tot_dec_s += dec_ms / 1e3
            ttfts.append(ttft_ms)
            req_ms_list.append(ttft_ms + dec_ms)
            taus.append(tau)
        elif arm in ("pav2_ba12", "pav2_int6"):
            _, st = pav2_spec_generate(ids, model, runner, cfg, gen_tokens, draft_k=draft_k, conf_tau=conf_tau)
            n_new = int(st["gen_tokens"]) - 1
            dec_ms = float(st["dec_ms"])
            ttft_ms = float(st["ttft_ms"])
            per_prompt[pn] = {
                "ttft_ms": round(ttft_ms, 2),
                "dec_ms": round(dec_ms, 2),
                "total_request_ms": round(ttft_ms + dec_ms, 2),
                "tok_s": round(n_new / (dec_ms / 1e3), 2),
                "E_tau": st["E_tau"],
                "software_accounted_gb_per_tok": st["prism_gb_per_tok"],
                "byte_ratio_vs_bf16": st["byte_ratio_vs_bf16"],
                "lmh_fallbacks": st["lmh_fallbacks"],
                "lmh_mean_surv": st["lmh_mean_surv"],
            }
            tot_new += n_new
            tot_dec_s += dec_ms / 1e3
            ttfts.append(ttft_ms)
            req_ms_list.append(ttft_ms + dec_ms)
            taus.append(float(st["E_tau"]))
            sw_gb_toks.append(float(st["prism_gb_per_tok"]))
            byte_ratios.append(float(st["byte_ratio_vs_bf16"]))
            lmh_fbs += int(st["lmh_fallbacks"])
            lmh_survs.append(float(st["lmh_mean_surv"]))

    mx.synchronize()
    wall_s = time.perf_counter() - t_all0
    met = tel.delta(s0, tel.snap())
    fp_run_b, fp_peak_b = _footprint_bytes()

    b4: dict[str, Any] = {}
    if run_batch4 and arm in ("pav2_ba12", "pav2_int6"):
        b4 = bench_batch4(model, runner, cfg, first_ids, gen_tokens=24)

    sw1 = _read_swapouts()
    load_after = list(os.getloadavg())
    gpu_j = float(met["gpu_j"])
    gpu_ai_j = max(0.0, gpu_j - idle_gpu_w * wall_s)

    return {
        "arm": arm,
        "model": tag,
        "mlx_version": mx.__version__,
        "bpw": round(res_b * 16.0 / orig_b, 3),
        "orig_bytes": orig_b,
        "resident_bytes": res_b,
        "load_s": round(load_s, 3),
        "warm_ttft_ms": round(float(np.mean(ttfts)), 2),
        "total_request_ms": round(float(np.mean(req_ms_list)), 2),
        "agg_tok_per_s": round(tot_new / max(tot_dec_s, 1e-9), 3),
        "batch4_tok_s": b4.get("batch4_tok_s"),
        "batch4_mj_per_tok": b4.get("batch4_mj_per_tok"),
        "tot_new_tokens": tot_new,
        "tot_dec_s": round(tot_dec_s, 4),
        "wall_s": round(wall_s, 4),
        "fp_run_bytes": fp_run_b,
        "fp_peak_bytes": fp_peak_b,
        "mx_peak_bytes": int(mx.get_peak_memory()),
        "swapouts_delta": sw1 - sw0,
        "gpu_w": round(float(met["gpu_w"]), 2),
        "gpu_j_per_tok_raw": round(gpu_j / max(tot_new, 1), 6),
        "gpu_j_per_tok_above_idle": round(gpu_ai_j / max(tot_new, 1), 6),
        "pstate_p13_pct": met["pstate_pct_active"].get("P13", 0.0),
        "energy_scope": "gpu_rail_only_ioreport_nj",
        "whole_system_power": "UNVERIFIED_UNPRIVILEGED",
        "hw_dram_bytes_status": "UNVERIFIED_UNPRIVILEGED",
        "byte_counter_label": "software_accounted_buffer_bytes",
        "mean_tau": round(float(np.mean(taus)), 3) if taus else 1.0,
        "mean_sw_gb_per_tok": round(float(np.mean(sw_gb_toks)), 3) if sw_gb_toks else None,
        "mean_byte_ratio_vs_bf16": round(float(np.mean(byte_ratios)), 4) if byte_ratios else None,
        "total_lmh_fallbacks": lmh_fbs,
        "mean_lmh_surv": round(float(np.mean(lmh_survs)), 1) if lmh_survs else None,
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "per_prompt": per_prompt,
    }


def _run_baselines_runner_child(
    py_bin: str,
    model_key: str,
    model_dir: str,
    prompts_file: str,
    arm: str,
    gen_tokens: int,
    extra_args: list[str],
    out_json: Path,
) -> dict[str, Any]:
    target = ["--model-dir", model_dir] if model_dir else ["--model", model_key]
    pargs = ["--prompts-file", prompts_file] if prompts_file else ["--prompt-set", "6"]
    cmd = [
        py_bin, str(BASE_DIR / "baselines_runner.py"),
        *target, *pargs, "--arm", arm,
        "--gen-tokens", str(gen_tokens),
        "--prefill-lens", "", "--measure-energy",
        "--out", str(out_json),
        *extra_args,
    ]
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"baselines_runner failed ({arm}): {proc.stderr[-600:]}")
    d = json.loads(out_json.read_text())
    # Flat top-level telemetry fields verified in Cycle 3A (#144/#147).
    raw_mj = d.get("gpu_mj_per_tok_raw")
    ai_mj = d.get("gpu_mj_per_tok_above_idle")
    return {
        "arm": arm,
        "model": d.get("model"),
        "mlx_version": d.get("mlx_version"),
        "bpw": d.get("bpw"),
        "load_s": d.get("load_s"),
        "warm_ttft_ms": d.get("warm_ttft_ms"),
        "cold_ttft_ms": d.get("cold_ttft_ms"),
        "total_request_ms": d.get("total_request_ms"),
        "agg_tok_per_s": d.get("decode_tok_per_s"),
        "batch1_tok_s": d.get("batch1_tok_s"),
        "batch4_tok_s": d.get("batch4_tok_s"),
        "fp_run_bytes": d.get("fp_run_bytes"),
        "fp_peak_bytes": d.get("fp_peak_bytes"),
        "swapouts_delta": d.get("swapouts_delta", 0),
        "gpu_j_per_tok_raw": (raw_mj / 1000.0) if raw_mj is not None else None,
        "gpu_j_per_tok_above_idle": (ai_mj / 1000.0) if ai_mj is not None else None,
        "pstate_p13_pct": d.get("p13_pct"),
        "energy_scope": "gpu_rail_only_ioreport_nj",
        "whole_system_power": "UNVERIFIED_UNPRIVILEGED",
        "hw_dram_bytes_status": "UNVERIFIED_UNPRIVILEGED",
        "exactness_contract": d.get("exactness_contract"),
        "exactness_tag": d.get("exactness_tag"),
        "loadavg_before": d.get("loadavg_before"),
        "loadavg_after": d.get("loadavg_after"),
    }


def _top_offenders(limit: int = 8) -> list[str]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,pcpu,pmem,comm"], text=True)
        lines = out.splitlines()[1:]
        lines.sort(key=lambda ln: float(ln.split()[1]) if ln.split() else 0.0, reverse=True)
        return [ln.strip() for ln in lines[:limit]]
    except Exception:
        return []


def _stats_for_rows(rows: list[dict[str, Any]], baseline_arm: str, seed: int) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(r["arm"], []).append(r)
    for vals in grouped.values():
        vals.sort(key=lambda x: x["pair_idx"])
    # Paired intersection of pair_idx across all arms (matters for clean subsets!)
    common_pairs = sorted(set.intersection(*(set(r["pair_idx"] for r in v) for v in grouped.values()))) if grouped else []
    base_map = {r["pair_idx"]: r["agg_tok_per_s"] for r in grouped.get(baseline_arm, [])}
    e1m7_map = {r["pair_idx"]: r["agg_tok_per_s"] for r in grouped.get("prism_spec_e1m7", [])}
    rex4_mj_map = {
        r["pair_idx"]: r["gpu_j_per_tok_raw"] * 1000.0
        for r in grouped.get("prism_rex4_lex", [])
        if (r.get("gpu_j_per_tok_raw") or 0.0) > 0.0
    }
    arms_summary: dict[str, Any] = {}
    for arm, arows in grouped.items():
        tps = [r["agg_tok_per_s"] for r in arows]
        fp_mb = [r["fp_peak_bytes"] / 1e6 for r in arows if r.get("fp_peak_bytes") is not None]
        g_raw = [r["gpu_j_per_tok_raw"] * 1000.0 for r in arows if (r.get("gpu_j_per_tok_raw") or 0.0) > 0.0]
        g_ai = [r["gpu_j_per_tok_above_idle"] * 1000.0 for r in arows if (r.get("gpu_j_per_tok_above_idle") or 0.0) > 0.0]
        p13 = [r["pstate_p13_pct"] for r in arows if r.get("pstate_p13_pct") is not None]
        ttft = [r["warm_ttft_ms"] for r in arows if r.get("warm_ttft_ms") is not None]
        req_ms = [r["total_request_ms"] for r in arows if r.get("total_request_ms") is not None]
        b4 = [r["batch4_tok_s"] for r in arows if r.get("batch4_tok_s") is not None]
        entry: dict[str, Any] = {
            "n_samples": len(arows),
            "bpw": arows[0].get("bpw"),
            "mlx_version": arows[0].get("mlx_version"),
            "agg_tok_per_s": rpb._summary_stats(tps),
            "warm_ttft_ms": rpb._summary_stats(ttft) if ttft else None,
            "total_request_ms": rpb._summary_stats(req_ms) if req_ms else None,
            "batch4_tok_s": rpb._summary_stats(b4) if b4 else None,
            "fp_peak_mb": rpb._summary_stats(fp_mb) if fp_mb else None,
            "fp_peak_gib_median": round((float(np.median(fp_mb)) * 1e6) / (1024**3), 3) if fp_mb else None,
            "gpu_mj_raw": rpb._summary_stats(g_raw) if g_raw else None,
            "gpu_mj_raw_valid_n": len(g_raw),
            "gpu_mj_above_idle": rpb._summary_stats(g_ai) if g_ai else None,
            "pstate_p13_pct": rpb._summary_stats(p13) if p13 else None,
            "max_swapouts_delta": max((r.get("swapouts_delta") or 0) for r in arows),
        }
        if arm != baseline_arm and common_pairs:
            amap = {r["pair_idx"]: r["agg_tok_per_s"] for r in arows}
            b_vals = [base_map[i] for i in common_pairs if i in base_map and i in amap]
            a_vals = [amap[i] for i in common_pairs if i in base_map and i in amap]
            if len(a_vals) >= 2:
                ci = rpb.bootstrap_paired_ratio_ci(b_vals, a_vals, seed=seed)
                entry["vs_baseline_tps"] = ci
                entry["clears_1p0x_ci95_low"] = ci["ci95_low"] > 1.0
                entry["clears_1p516x_ci95_low"] = ci["ci95_low"] > 1.516
                entry["clears_2p0x_ci95_low"] = ci["ci95_low"] > 2.0
        if arm in ("pav2_ba12", "pav2_int6") and e1m7_map:
            amap = {r["pair_idx"]: r["agg_tok_per_s"] for r in arows}
            p_ids = [i for i in common_pairs if i in e1m7_map and i in amap]
            if len(p_ids) >= 2:
                entry["vs_frozen_e1m7_tps"] = rpb.bootstrap_paired_ratio_ci(
                    [e1m7_map[i] for i in p_ids], [amap[i] for i in p_ids], seed=seed + 17
                )
        if arm == "ba12_g4_lex" and rex4_mj_map:
            amap_mj = {
                r["pair_idx"]: r["gpu_j_per_tok_raw"] * 1000.0
                for r in arows
                if (r.get("gpu_j_per_tok_raw") or 0.0) > 0.0
            }
            p_ids = [i for i in common_pairs if i in rex4_mj_map and i in amap_mj]
            if len(p_ids) >= 2:
                # ratio = rex4 / ba12 (> 1.0 means ba12 saves energy!)
                entry["rex4_over_ba12_gpu_mj_raw"] = rpb.bootstrap_paired_ratio_ci(
                    [amap_mj[i] for i in p_ids], [rex4_mj_map[i] for i in p_ids], seed=seed + 31
                )
        if arows[0].get("mean_sw_gb_per_tok") is not None:
            entry["mean_sw_gb_per_tok"] = float(np.mean([r["mean_sw_gb_per_tok"] for r in arows]))
            entry["mean_byte_ratio_vs_bf16"] = float(np.mean([r["mean_byte_ratio_vs_bf16"] for r in arows]))
            entry["mean_tau"] = float(np.mean([r["mean_tau"] for r in arows]))
            entry["total_lmh_fallbacks_per_run"] = float(np.mean([r["total_lmh_fallbacks"] for r in arows]))
            if any(r.get("mean_lmh_surv") is not None for r in arows):
                entry["mean_lmh_surv"] = float(
                    np.mean([r["mean_lmh_surv"] for r in arows if r.get("mean_lmh_surv") is not None])
                )
        arms_summary[arm] = entry
    return {"n_common_pairs": len(common_pairs), "arms": arms_summary}


def _summarize_and_save(
    name: str,
    baseline_arm: str,
    rows: list[dict[str, Any]],
    pairs: int,
    seed: int,
    env_pre: dict,
    env_post: dict,
    idle_w: float,
    out_prefix: Path,
    max_load1: float = 4.0,
) -> dict[str, Any]:
    all_summary = _stats_for_rows(rows, baseline_arm, seed)
    clean_rows = [
        r for r in rows
        if max((r.get("loadavg_before") or [999])[0], (r.get("loadavg_after") or [999])[0]) <= max_load1
    ]
    clean_summary = _stats_for_rows(clean_rows, baseline_arm, seed) if clean_rows else None
    rep = {
        "suite": name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {"macos": platform.mac_ver()[0], "machine": platform.machine()},
        "pairs": pairs,
        "seed": seed,
        "baseline_arm": baseline_arm,
        "idle_gpu_watts": idle_w,
        "energy_scope": "gpu_rail_only_ioreport_nj",
        "whole_system_power": "UNVERIFIED_UNPRIVILEGED",
        "hw_dram_bytes_status": "UNVERIFIED_UNPRIVILEGED",
        "byte_counter_label": "software_accounted_buffer_bytes",
        "physical_16gb_capacity": "UNVERIFIED",
        "max_load1_clean": max_load1,
        "contaminated": not (env_pre["clean"] and env_post["clean"]),
        "env_pre": env_pre,
        "env_post": env_post,
        "offenders_snapshot": _top_offenders() if not (env_pre["clean"] and env_post["clean"]) else [],
        "arms": all_summary["arms"],
        "clean_subset": clean_summary,
        "raw_samples": rows,
    }
    out_prefix.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")
    cols = [
        "pair_idx", "slot_idx", "arm", "mlx_version", "bpw", "load_s",
        "warm_ttft_ms", "total_request_ms", "agg_tok_per_s", "batch4_tok_s",
        "fp_run_bytes", "fp_peak_bytes", "swapouts_delta", "gpu_w",
        "gpu_j_per_tok_raw", "gpu_j_per_tok_above_idle", "pstate_p13_pct",
        "mean_tau", "mean_sw_gb_per_tok", "mean_byte_ratio_vs_bf16",
        "total_lmh_fallbacks", "mean_lmh_surv", "exactness_contract",
        "loadavg_before", "loadavg_after",
    ]
    with out_prefix.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rep


def _wait_quiet(max_load1: float, wait_s: int) -> dict:
    deadline = time.time() + wait_s
    env = rpb.check_environment_clean(max_load1=max_load1)
    while not env["clean"] and time.time() < deadline:
        print(f"  [quiet-wait] load1={env['loadavg'][0]:.2f} > {max_load1}; waiting 15s...", flush=True)
        time.sleep(15)
        env = rpb.check_environment_clean(max_load1=max_load1)
    return env


def run_lw_suite(
    suite_name: str,
    model_key: str,
    model_dir: str,
    prompts_file: str,
    cache_dir_ba12: str,
    cache_dir_int6: str,
    arms: list[str],
    pairs: int,
    gen_tokens: int,
    draft_k: int,
    conf_tau: float,
    seed: int,
    out_prefix: Path,
    wait_quiet_s: int,
    run_batch4: bool,
) -> dict[str, Any]:
    env_pre = _wait_quiet(4.0, wait_quiet_s)
    idle_w = em.measure_idle_baseline(0.5)["gpu_watts"] or 0.0
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(pairs):
        order = list(arms)
        rng.shuffle(order)
        for s_idx, arm in enumerate(order):
            time.sleep(0.6)
            cdir = cache_dir_int6 if arm == "pav2_int6" else cache_dir_ba12
            cmd = [
                PY_LW, __file__, "--worker-lw",
                "--model", model_key, "--model-dir", model_dir,
                "--prompts-file", prompts_file, "--cache-dir", cdir,
                "--arm", arm, "--gen-tokens", str(gen_tokens),
                "--draft-k", str(draft_k), "--conf-tau", str(conf_tau),
                "--idle-w", str(idle_w),
            ]
            if run_batch4:
                cmd.append("--run-batch4")
            out = subprocess.check_output(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True)
            rec = json.loads(out.strip().splitlines()[-1])
            rec["pair_idx"] = p_idx
            rec["slot_idx"] = s_idx
            rows.append(rec)
            print(
                f"  [{suite_name} p{p_idx}.{s_idx}] {arm:18s}: {rec['agg_tok_per_s']:6.2f} t/s | "
                f"b4={str(rec.get('batch4_tok_s') or '-'):>6s} | fp={rec['fp_peak_bytes']/1e6:7.1f} MB | "
                f"raw={rec['gpu_j_per_tok_raw']*1e3:6.1f} mJ/t | P13={rec['pstate_p13_pct']:4.1f}% | "
                f"sw={rec['swapouts_delta']} | l1={rec['loadavg_after'][0]:.2f}",
                flush=True,
            )
    env_post = rpb.check_environment_clean(max_load1=4.0)
    return _summarize_and_save(suite_name, "mlx_bf16", rows, pairs, seed, env_pre, env_post, idle_w, out_prefix)


def run_rival_suite(
    suite_name: str,
    model_key: str,
    model_dir: str,
    prompts_file: str,
    arm_specs: list[tuple[str, str, str, list[str]]],
    baseline_arm: str,
    pairs: int,
    gen_tokens: int,
    seed: int,
    out_prefix: Path,
    wait_quiet_s: int,
) -> dict[str, Any]:
    env_pre = _wait_quiet(4.0, wait_quiet_s)
    idle_w = em.measure_idle_baseline(0.5)["gpu_watts"] or 0.0
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for p_idx in range(pairs):
            order = list(arm_specs)
            rng.shuffle(order)
            for s_idx, (label, py_bin, arm, extra) in enumerate(order):
                time.sleep(0.6)
                jp = Path(tmp) / f"p{p_idx}_{label}.json"
                rec = _run_baselines_runner_child(py_bin, model_key, model_dir, prompts_file, arm, gen_tokens, extra, jp)
                rec["arm"] = label
                rec["pair_idx"] = p_idx
                rec["slot_idx"] = s_idx
                rows.append(rec)
                gmj = (rec["gpu_j_per_tok_raw"] * 1e3) if rec["gpu_j_per_tok_raw"] is not None else float("nan")
                print(
                    f"  [{suite_name} p{p_idx}.{s_idx}] {label:20s}: {rec['agg_tok_per_s']:6.2f} t/s | "
                    f"fp={(rec['fp_peak_bytes'] or 0)/1e6:7.1f} MB | raw={gmj:6.1f} mJ/t | "
                    f"P13={str(rec.get('pstate_p13_pct')):>5s} | sw={rec['swapouts_delta']} | l1={rec['loadavg_after'][0]:.2f}",
                    flush=True,
                )
    env_post = rpb.check_environment_clean(max_load1=4.0)
    return _summarize_and_save(suite_name, baseline_arm, rows, pairs, seed, env_pre, env_post, idle_w, out_prefix)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-lw", action="store_true")
    ap.add_argument("--suite", choices=["qwen7b_core", "smollm17b_core", "qwen7b_binade", "qwen7b_nf12", "qwen7b_tuned", "em_nax_v2", "sealed_slot", "dev_all"], default="dev_all")
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--prompts-file", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--cache-dir-int6", default="")
    ap.add_argument("--arm", default="mlx_bf16")
    ap.add_argument("--arms", default="mlx_bf16,pav2_ba12,pav2_int6")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--conf-tau", type=float, default=0.0)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--idle-w", type=float, default=0.0)
    ap.add_argument("--wait-quiet-s", type=int, default=0)
    ap.add_argument("--run-batch4", action="store_true")
    ap.add_argument("--out-prefix", default="")
    ap.add_argument("--binade-cache-dir", default="/tmp/lw-binade-cache-c3b")
    args = ap.parse_args()

    if args.worker_lw:
        print(json.dumps(_worker_lw(
            args.model, args.model_dir, args.prompts_file, args.cache_dir,
            args.arm, args.gen_tokens, args.draft_k, args.conf_tau, args.idle_w, args.run_batch4,
        )))
        return 0

    if args.suite == "sealed_slot":
        assert args.out_prefix and args.model_dir and args.prompts_file
        run_lw_suite(
            Path(args.out_prefix).name, "", args.model_dir, args.prompts_file,
            args.cache_dir, args.cache_dir_int6,
            [x.strip() for x in args.arms.split(",") if x.strip()],
            args.pairs, args.gen_tokens, args.draft_k, args.conf_tau, args.seed,
            Path(args.out_prefix), args.wait_quiet_s, args.run_batch4,
        )
        return 0

    if args.suite in ("qwen7b_core", "dev_all"):
        print("\n=== C3B Suite 1: qwen7b_core_10pair ===", flush=True)
        run_lw_suite(
            "c3b_qwen7b_core", "qwen7b", "", "", "", "",
            ["mlx_bf16", "ba12_g4_lex", "prism_rex4_lex", "prism_spec_e1m7", "pav2_ba12", "pav2_int6"],
            args.pairs, args.gen_tokens, args.draft_k, args.conf_tau, args.seed,
            VER_DIR / "c3b_qwen7b_core_10pair", args.wait_quiet_s, True,
        )
    if args.suite in ("smollm17b_core", "dev_all"):
        print("\n=== C3B Suite 2: smollm17b_core_10pair ===", flush=True)
        run_lw_suite(
            "c3b_smollm17b_core", "smollm17b", "", "", "", "",
            ["mlx_bf16", "ba12_g4_lex", "prism_spec_e1m7", "pav2_ba12"],
            args.pairs, args.gen_tokens, args.draft_k, args.conf_tau, args.seed + 1,
            VER_DIR / "c3b_smollm17b_core_10pair", args.wait_quiet_s, True,
        )
    if args.suite in ("qwen7b_tuned", "dev_all"):
        print("\n=== C3B Suite 3: qwen7b_tuned_10pair (mlx_bf16 vs mlx_bf16_tuned) ===", flush=True)
        run_rival_suite(
            "c3b_qwen7b_tuned", "qwen7b", "", "",
            [
                ("mlx_0330_ref", PY_LW, "mlx_bf16", []),
                ("mlx_bf16_tuned", PY_LW, "mlx_bf16_tuned", ["--compile"]),
            ],
            "mlx_0330_ref", args.pairs, args.gen_tokens, args.seed + 2,
            VER_DIR / "c3b_qwen7b_tuned_10pair", args.wait_quiet_s,
        )
    if args.suite in ("qwen7b_binade", "dev_all"):
        print("\n=== C3B Suite 4: qwen7b_binade_10pair (matched mlx 0.32.2) ===", flush=True)
        bdir = Path(args.binade_cache_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.check_call(
                [
                    PY_COMP, "-c",
                    f"import sys; from pathlib import Path; sys.path.insert(0, {str(BASE_DIR)!r}); "
                    f"import audit_binade_self_draft as ab; ab._encode_binade_cache('qwen7b', Path({str(bdir)!r}))",
                ],
                env=dict(os.environ, HF_HUB_OFFLINE="1"),
            )
            run_rival_suite(
                "c3b_qwen7b_binade", "qwen7b", "", "",
                [
                    ("mlx_0322_wired", PY_COMP, "mlx_bf16", ["--wire", "--cache-limit-gb", "2.0"]),
                    ("binade_r4_official", PY_COMP, "binade_r4_official", ["--binade-cache-dir", str(bdir)]),
                    ("binade_sd4_official", PY_COMP, "binade_sd4_official", ["--binade-cache-dir", str(bdir), "--draft-k", "4"]),
                ],
                "mlx_0322_wired", args.pairs, args.gen_tokens, args.seed + 3,
                VER_DIR / "c3b_qwen7b_binade_10pair", args.wait_quiet_s,
            )
        finally:
            shutil.rmtree(bdir, ignore_errors=True)
    if args.suite in ("qwen7b_nf12", "dev_all"):
        print("\n=== C3B Suite 5: qwen7b_nf12_10pair (matched mlx 0.32.4) ===", flush=True)
        run_rival_suite(
            "c3b_qwen7b_nf12", "qwen7b", "", "",
            [
                ("mlx_0324", PY_NF12, "mlx_bf16", []),
                ("nf12_official", PY_NF12, "nf12_official", []),
            ],
            "mlx_0324", args.pairs, args.gen_tokens, args.seed + 4,
            VER_DIR / "c3b_qwen7b_nf12_10pair", args.wait_quiet_s,
        )
    if args.suite in ("em_nax_v2", "dev_all"):
        print("\n=== C3B Suite 6: exact_merge_nax_v2 N=8/16/32 (Qwen2.5-7B) ===", flush=True)
        l0 = list(os.getloadavg())
        sw0 = _read_swapouts()
        out_em = VER_DIR / "c3b_exact_merge_nax_v2_qwen7b.json"
        subprocess.check_call(
            [PY_LW, str(EXEC_DIR / "exact_merge_nax_v2.py"), "--action", "full", "--model", "qwen7b",
             "--versions", "8", "16", "32", "--gen-tokens", "16", "--out", str(out_em)],
            env=dict(os.environ, HF_HUB_OFFLINE="1"),
        )
        em_d = json.loads(out_em.read_text())
        em_d["loadavg_before"] = l0
        em_d["loadavg_after"] = list(os.getloadavg())
        em_d["swapouts_delta"] = _read_swapouts() - sw0
        em_d["hw_dram_bytes_status"] = "UNVERIFIED_UNPRIVILEGED"
        em_d["whole_system_power"] = "UNVERIFIED_UNPRIVILEGED"
        out_em.write_text(json.dumps(em_d, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
