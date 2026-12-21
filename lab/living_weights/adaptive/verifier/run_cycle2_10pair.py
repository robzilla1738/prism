"""Cycle 2 canonical quiet-machine 10-pair randomized fresh-process benchmark suite.

Runs ALL arms across the EXACT same 6 tokenized prompts (`prompts_tokenized.json`,
`gen_tokens=64`), recording:
  - agg_tok_per_s = sum(gen_tok - 1) / sum(dec_s) across all 6 prompts
  - per-prompt tok/s, cold load_s, warm_ttft_ms
  - footprint -p <pid> -j (exact bytes, bytes per unit = 1)
  - vm_stat swapouts delta (must == 0)
  - unprivileged IOReport GPU-rail energy (raw AND above_idle side-by-side)
  - GPUPH P13 residency where exposed (via GpuTelemetry)
  - whole_system_power = "UNVERIFIED_UNPRIVILEGED"
  - median, IQR, paired geomean_ratio (primary), paired median_ratio, 10k bootstrap 95% CI

Strict benchmark lock discipline: assumes caller posted BENCHMARK LOCK ON.
Offline only (HF_HUB_OFFLINE=1), 0 B downloaded.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import random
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

for p in (LAB_DIR / "verifier", LAB_DIR / "bounds", VER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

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
        fp = int(d["total footprint"])
        malloc_b = sum(
            int(v.get("dirty", 0)) + int(v.get("swapped", 0))
            for k, v in d.get("summary", {}).items()
            if k.startswith("Malloc")
        )
        return fp, malloc_b
    finally:
        jp.unlink(missing_ok=True)


def _worker_lw(model_key: str, arm: str, gen_tokens: int, idle_gpu_w: float) -> dict[str, Any]:
    """Fresh OS subprocess worker for all mlx==0.33.0 arms."""
    for p in (METAL_DIR, SPEC_DIR, EXEC_DIR, LAB_DIR / "rust_stream"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import mlx.core as mx
    from ba12_core import Ba12Runner
    from ba12_llm import forward_ba12, load_model_ba12
    from bench_e2e_prism_spec import _assign_runner, load_spec_model_cached
    from diagnose_energy_prefill import GpuTelemetry
    from dyad_spec_llm import load_model_int5spec, spec_generate
    from int5_core import Int5Runner
    from living_llm import MODEL_SPECS, forward_mlx, forward_rex, load_model_mlx, load_model_plw
    from rex_core import RexKernelRunner

    path, cfg = MODEL_SPECS[model_key]
    prompts: dict[str, list[int]] = json.loads(PROMPTS_JSON.read_text())[model_key]
    load_before = list(os.getloadavg())
    sw0 = _read_swapouts()
    mx.reset_peak_memory()
    t_load0 = time.perf_counter()

    if arm == "mlx_bf16":
        model, orig_b = load_model_mlx(path, cfg)
        res_b = orig_b
        runner = None
    elif arm == "ba12_g4_lex":
        model, orig_b, res_b = load_model_ba12(model_key)
        runner = Ba12Runner(prefill_mode="layer-exact")
    elif arm == "prism_rex4_lex":
        plw_dir = MODELS_ROOT / ("Qwen2.5-7B-Instruct-plw-rex4" if model_key == "qwen7b" else "SmolLM2-1.7B-Instruct-plw-rex4")
        model, orig_b, res_b = load_model_plw(plw_dir, cfg)
        runner = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
    elif arm == "prism_spec_e1m7":
        spec_dir = MODELS_ROOT / ("Qwen2.5-7B-Instruct-spec-e1m7" if model_key == "qwen7b" else "SmolLM2-1.7B-Instruct-spec-e1m7")
        model, orig_b, res_b, _ = load_spec_model_cached(spec_dir, cfg, "mxfp4-e1m7")
        runner, embed_k = _assign_runner("mxfp4-e1m7", "exact")
    elif arm == "dyad_int5spec_adapt":
        model, orig_b, res_b = load_model_int5spec(model_key)
        runner = Int5Runner(track_bytes=True)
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
        from bench_e2e_prism_spec import generate_spec
        _, st = generate_spec(
            model, runner, embed_k, "mxfp4-e1m7", cfg, ids, n_tok,
            max_k=7, conf_theta=0.70,
        )
        n_new = int(st["tokens_all"])
        dec_ms = (n_new / max(float(st["decode_tok_s"]), 1e-9)) * 1000.0
        return float(st["prefill_ms"]), dec_ms, n_new, float(st.get("mean_tau", 1.0))

    # Warmup compile on code (8 tokens).
    if arm == "mlx_bf16":
        step_fn = lambda i, kv, off: forward_mlx(i, model, cfg, kv, off)
        run_dense_prompt(prompts["code"], 8, step_fn)
    elif arm == "ba12_g4_lex":
        step_fn = lambda i, kv, off: forward_ba12(i, model, runner, cfg, kv, off)
        run_dense_prompt(prompts["code"], 8, step_fn)
    elif arm == "prism_rex4_lex":
        step_fn = lambda i, kv, off: forward_rex(i, model, runner, cfg, kv, off)
        run_dense_prompt(prompts["code"], 8, step_fn)
    elif arm == "prism_spec_e1m7":
        run_e1m7_prompt(prompts["code"], 12)
    elif arm == "dyad_int5spec_adapt":
        spec_generate(prompts["code"], model, runner, cfg, 12, draft_k=5, mode="adapt")
    mx.synchronize()

    time.sleep(0.6)
    tel = GpuTelemetry()
    s0 = tel.snap()
    t_all0 = time.perf_counter()
    per_prompt: dict[str, dict[str, Any]] = {}
    tot_new = 0
    tot_dec_s = 0.0
    taus: list[float] = []
    prism_gb_toks: list[float] = []
    lmh_fbs = 0
    lmh_survs: list[float] = []

    for pn, ids in prompts.items():
        if arm in ("mlx_bf16", "ba12_g4_lex", "prism_rex4_lex"):
            ttft_ms, dec_ms, n_new = run_dense_prompt(ids, gen_tokens, step_fn)
            per_prompt[pn] = {"ttft_ms": round(ttft_ms, 2), "dec_ms": round(dec_ms, 2), "tok_s": round(n_new / (dec_ms / 1e3), 2)}
            tot_new += n_new
            tot_dec_s += dec_ms / 1e3
        elif arm == "prism_spec_e1m7":
            ttft_ms, dec_ms, n_new, tau = run_e1m7_prompt(ids, gen_tokens)
            per_prompt[pn] = {"ttft_ms": round(ttft_ms, 2), "dec_ms": round(dec_ms, 2), "tok_s": round(n_new / (dec_ms / 1e3), 2), "E_tau": round(tau, 3)}
            tot_new += n_new
            tot_dec_s += dec_ms / 1e3
            taus.append(tau)
        elif arm == "dyad_int5spec_adapt":
            _, st = spec_generate(ids, model, runner, cfg, gen_tokens, draft_k=5, mode="adapt")
            n_new = int(st["gen_tokens"]) - 1
            dec_ms = float(st["dec_ms"])
            per_prompt[pn] = {
                "ttft_ms": st["ttft_ms"], "dec_ms": dec_ms, "tok_s": round(n_new / (dec_ms / 1e3), 2),
                "E_tau": st["E_tau"], "prism_gb_per_tok": st["prism_gb_per_tok"],
                "lmh_fallbacks": st["lmh_fallbacks"], "lmh_mean_surv": st["lmh_mean_surv"],
            }
            tot_new += n_new
            tot_dec_s += dec_ms / 1e3
            taus.append(float(st["E_tau"]))
            prism_gb_toks.append(float(st["prism_gb_per_tok"]))
            lmh_fbs += int(st["lmh_fallbacks"])
            lmh_survs.append(float(st["lmh_mean_surv"]))

    mx.synchronize()
    wall_s = time.perf_counter() - t_all0
    met = tel.delta(s0, tel.snap())
    fp_bytes, malloc_bytes = _footprint_bytes()
    sw1 = _read_swapouts()
    load_after = list(os.getloadavg())
    gpu_j = float(met["gpu_j"])
    gpu_ai_j = max(0.0, gpu_j - idle_gpu_w * wall_s)

    return {
        "arm": arm,
        "model": model_key,
        "mlx_version": mx.__version__,
        "bpw": round(res_b * 16.0 / orig_b, 3),
        "orig_bytes": orig_b,
        "resident_bytes": res_b,
        "load_s": round(load_s, 3),
        "agg_tok_per_s": round(tot_new / max(tot_dec_s, 1e-9), 3),
        "tot_new_tokens": tot_new,
        "tot_dec_s": round(tot_dec_s, 4),
        "wall_s": round(wall_s, 4),
        "fp_peak_bytes": fp_bytes,
        "malloc_bytes": malloc_bytes,
        "mx_peak_bytes": int(mx.get_peak_memory()),
        "swapouts_delta": sw1 - sw0,
        "gpu_w": round(float(met["gpu_w"]), 2),
        "gpu_j_per_tok_raw": round(gpu_j / max(tot_new, 1), 6),
        "gpu_j_per_tok_above_idle": round(gpu_ai_j / max(tot_new, 1), 6),
        "pstate_p13_pct": met["pstate_pct_active"].get("P13", 0.0),
        "energy_scope": "gpu_rail_only_ioreport_nj",
        "whole_system_power": "UNVERIFIED_UNPRIVILEGED",
        "mean_tau": round(float(np.mean(taus)), 3) if taus else 1.0,
        "mean_prism_gb_per_tok": round(float(np.mean(prism_gb_toks)), 3) if prism_gb_toks else None,
        "total_lmh_fallbacks": lmh_fbs if arm == "dyad_int5spec_adapt" else 0,
        "mean_lmh_surv": round(float(np.mean(lmh_survs)), 1) if lmh_survs else None,
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "per_prompt": per_prompt,
    }


def _run_baselines_runner_child(
    py_bin: str,
    model_key: str,
    arm: str,
    gen_tokens: int,
    extra_args: list[str],
    out_json: Path,
) -> dict[str, Any]:
    cmd = [
        py_bin, str(BASE_DIR / "baselines_runner.py"),
        "--model", model_key, "--arm", arm,
        "--prompt-set", "6", "--gen-tokens", str(gen_tokens),
        "--prefill-lens", "", "--measure-energy",
        "--out", str(out_json),
        *extra_args,
    ]
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"baselines_runner failed ({arm}): {proc.stderr[-600:]}")
    d = json.loads(out_json.read_text())
    en = d.get("energy") or {}
    return {
        "arm": arm,
        "model": model_key,
        "mlx_version": d.get("mlx_version"),
        "bpw": d.get("bpw"),
        "load_s": d.get("load_s"),
        "agg_tok_per_s": d.get("decode_tok_per_s"),
        "fp_peak_bytes": d.get("fp_peak_bytes") or d.get("fp_run_bytes"),
        "swapouts_delta": d.get("swapouts_delta", 0),
        "gpu_j_per_tok_raw": en.get("gpu_j_per_generated_token"),
        "gpu_j_per_tok_above_idle": en.get("gpu_j_above_idle_per_generated_token"),
        "gpu_w": en.get("gpu_watts_mean"),
        "energy_scope": en.get("measurement_scope"),
        "whole_system_power": "UNVERIFIED_UNPRIVILEGED",
        "loadavg_before": d.get("loadavg_before"),
        "loadavg_after": d.get("loadavg_after"),
        "exactness_tag": d.get("exactness_tag"),
    }


def _summarize_suite(name: str, baseline_arm: str, rows: list[dict[str, Any]], pairs: int, seed: int, env_pre: dict, env_post: dict, idle_w: float) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(r["arm"], []).append(r)
    for vals in grouped.values():
        vals.sort(key=lambda x: x["pair_idx"])

    base_tps = [r["agg_tok_per_s"] for r in grouped[baseline_arm]]
    arms_summary: dict[str, Any] = {}
    for arm, arows in grouped.items():
        tps = [r["agg_tok_per_s"] for r in arows]
        fp_mb = [r["fp_peak_bytes"] / 1e6 for r in arows if r.get("fp_peak_bytes") is not None]
        g_raw = [r["gpu_j_per_tok_raw"] * 1000.0 for r in arows if r.get("gpu_j_per_tok_raw") is not None]
        g_ai = [r["gpu_j_per_tok_above_idle"] * 1000.0 for r in arows if r.get("gpu_j_per_tok_above_idle") is not None]
        p13 = [r["pstate_p13_pct"] for r in arows if r.get("pstate_p13_pct") is not None]
        entry: dict[str, Any] = {
            "bpw": arows[0].get("bpw"),
            "mlx_version": arows[0].get("mlx_version"),
            "agg_tok_per_s": rpb._summary_stats(tps),
            "fp_peak_mb": rpb._summary_stats(fp_mb) if fp_mb else None,
            "gpu_mj_raw": rpb._summary_stats(g_raw) if g_raw else None,
            "gpu_mj_above_idle": rpb._summary_stats(g_ai) if g_ai else None,
            "pstate_p13_pct": rpb._summary_stats(p13) if p13 else None,
            "max_swapouts_delta": max((r.get("swapouts_delta") or 0) for r in arows),
        }
        if arm != baseline_arm:
            entry["vs_baseline_tps"] = rpb.bootstrap_paired_ratio_ci(base_tps, tps, seed=seed)
            entry["clears_1p0x_ci95_low"] = entry["vs_baseline_tps"]["ci95_low"] > 1.0
            entry["clears_1p516x_ci95_low"] = entry["vs_baseline_tps"]["ci95_low"] > 1.516
            entry["clears_2p0x_ci95_low"] = entry["vs_baseline_tps"]["ci95_low"] > 2.0
        if arows[0].get("mean_prism_gb_per_tok") is not None:
            entry["mean_prism_gb_per_tok"] = float(np.mean([r["mean_prism_gb_per_tok"] for r in arows]))
            entry["mean_tau"] = float(np.mean([r["mean_tau"] for r in arows]))
            entry["total_lmh_fallbacks_per_run"] = float(np.mean([r["total_lmh_fallbacks"] for r in arows]))
            entry["mean_lmh_surv"] = float(np.mean([r["mean_lmh_surv"] for r in arows]))
        arms_summary[arm] = entry

    return {
        "suite": name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {"macos": platform.mac_ver()[0], "machine": platform.machine()},
        "pairs": pairs,
        "seed": seed,
        "baseline_arm": baseline_arm,
        "idle_gpu_watts": idle_w,
        "energy_scope": "gpu_rail_only_ioreport_nj",
        "whole_system_power": "UNVERIFIED_UNPRIVILEGED",
        "contaminated": not (env_pre["clean"] and env_post["clean"]),
        "env_pre": env_pre,
        "env_post": env_post,
        "arms": arms_summary,
        "raw_samples": rows,
    }


def _save_suite(rep: dict[str, Any], prefix: Path) -> None:
    prefix.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")
    rows = rep["raw_samples"]
    cols = [
        "pair_idx", "slot_idx", "arm", "mlx_version", "bpw", "load_s",
        "agg_tok_per_s", "fp_peak_bytes", "swapouts_delta", "gpu_w",
        "gpu_j_per_tok_raw", "gpu_j_per_tok_above_idle", "pstate_p13_pct",
        "mean_tau", "mean_prism_gb_per_tok", "total_lmh_fallbacks", "mean_lmh_surv",
        "whole_system_power", "loadavg_before", "loadavg_after",
    ]
    with prefix.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def run_lw_suite(model_key: str, arms: list[str], pairs: int, gen_tokens: int, seed: int, out_prefix: Path) -> dict[str, Any]:
    env_pre = rpb.check_environment_clean(max_load1=4.0)
    idle_w = em.measure_idle_baseline(0.5)["gpu_watts"] or 0.0
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(pairs):
        order = list(arms)
        rng.shuffle(order)
        for s_idx, arm in enumerate(order):
            time.sleep(0.6)
            cmd = [
                PY_LW, __file__, "--worker-lw",
                "--model", model_key, "--arm", arm,
                "--gen-tokens", str(gen_tokens), "--idle-w", str(idle_w),
            ]
            out = subprocess.check_output(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True)
            rec = json.loads(out.strip().splitlines()[-1])
            rec["pair_idx"] = p_idx
            rec["slot_idx"] = s_idx
            rows.append(rec)
            print(
                f"  [{model_key} p{p_idx}.{s_idx}] {arm:20s}: {rec['agg_tok_per_s']:6.2f} t/s | "
                f"fp={rec['fp_peak_bytes']/1e6:7.1f} MB | raw={rec['gpu_j_per_tok_raw']*1e3:6.1f} mJ/t | "
                f"P13={rec['pstate_p13_pct']:4.1f}% | sw={rec['swapouts_delta']} | l1={rec['loadavg_after'][0]:.2f}",
                flush=True,
            )
    env_post = rpb.check_environment_clean(max_load1=4.0)
    rep = _summarize_suite(out_prefix.name, "mlx_bf16", rows, pairs, seed, env_pre, env_post, idle_w)
    _save_suite(rep, out_prefix)
    return rep


def run_rival_suite(suite_name: str, model_key: str, arm_specs: list[tuple[str, str, str, list[str]]], baseline_arm: str, pairs: int, gen_tokens: int, seed: int, out_prefix: Path) -> dict[str, Any]:
    env_pre = rpb.check_environment_clean(max_load1=4.0)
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
                rec = _run_baselines_runner_child(py_bin, model_key, arm, gen_tokens, extra, jp)
                rec["arm"] = label
                rec["pair_idx"] = p_idx
                rec["slot_idx"] = s_idx
                rows.append(rec)
                gmj = (rec["gpu_j_per_tok_raw"] * 1e3) if rec["gpu_j_per_tok_raw"] is not None else float("nan")
                print(
                    f"  [{suite_name} p{p_idx}.{s_idx}] {label:20s}: {rec['agg_tok_per_s']:6.2f} t/s | "
                    f"fp={(rec['fp_peak_bytes'] or 0)/1e6:7.1f} MB | raw={gmj:6.1f} mJ/t | "
                    f"sw={rec['swapouts_delta']} | l1={rec['loadavg_after'][0]:.2f}",
                    flush=True,
                )
    env_post = rpb.check_environment_clean(max_load1=4.0)
    rep = _summarize_suite(suite_name, baseline_arm, rows, pairs, seed, env_pre, env_post, idle_w)
    _save_suite(rep, out_prefix)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-lw", action="store_true")
    ap.add_argument("--suite", choices=["qwen7b_core", "smollm17b_core", "qwen7b_binade", "qwen7b_nf12", "all"], default="all")
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--arm", default="mlx_bf16")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--idle-w", type=float, default=0.0)
    ap.add_argument("--binade-cache-dir", default="/tmp/lw-binade-cache-qwen7b")
    args = ap.parse_args()

    if args.worker_lw:
        print(json.dumps(_worker_lw(args.model, args.arm, args.gen_tokens, args.idle_w)))
        return 0

    if args.suite in ("qwen7b_core", "all"):
        print("\n=== Suite 1: qwen7b_c2_core_10pair ===", flush=True)
        run_lw_suite(
            "qwen7b",
            ["mlx_bf16", "ba12_g4_lex", "prism_rex4_lex", "prism_spec_e1m7", "dyad_int5spec_adapt"],
            args.pairs, args.gen_tokens, args.seed,
            VER_DIR / "c2_qwen7b_core_10pair",
        )
    if args.suite in ("smollm17b_core", "all"):
        print("\n=== Suite 2: smollm17b_c2_core_10pair ===", flush=True)
        run_lw_suite(
            "smollm17b",
            ["mlx_bf16", "ba12_g4_lex", "prism_spec_e1m7", "dyad_int5spec_adapt"],
            args.pairs, args.gen_tokens, args.seed + 1,
            VER_DIR / "c2_smollm17b_core_10pair",
        )
    if args.suite in ("qwen7b_binade", "all"):
        print("\n=== Suite 3: qwen7b_c2_binade_10pair (matched mlx 0.32.2) ===", flush=True)
        bdir = Path(args.binade_cache_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            # Pre-populate binade cache once so 10-pair timings don't re-encode every pair.
            subprocess.check_call(
                [
                    PY_COMP, "-c",
                    f"import sys; from pathlib import Path; sys.path.insert(0, {str(BASE_DIR)!r}); "
                    f"import audit_binade_self_draft as ab; ab._encode_binade_cache('qwen7b', Path({str(bdir)!r}))",
                ],
                env=dict(os.environ, HF_HUB_OFFLINE="1"),
            )
            run_rival_suite(
                "qwen7b_binade", "qwen7b",
                [
                    ("mlx_0322_wired", PY_COMP, "mlx_bf16", ["--wire", "--cache-limit-gb", "2.0"]),
                    ("binade_r4_official", PY_COMP, "binade_r4", ["--binade-cache-dir", str(bdir)]),
                    ("binade_sd4_official", PY_COMP, "binade_r4_self_draft", ["--binade-cache-dir", str(bdir), "--draft-k", "4"]),
                ],
                "mlx_0322_wired", args.pairs, args.gen_tokens, args.seed + 2,
                VER_DIR / "c2_qwen7b_binade_10pair",
            )
        finally:
            import shutil
            shutil.rmtree(bdir, ignore_errors=True)
    if args.suite in ("qwen7b_nf12", "all"):
        print("\n=== Suite 4: qwen7b_c2_nf12_10pair (matched mlx 0.32.4) ===", flush=True)
        run_rival_suite(
            "qwen7b_nf12", "qwen7b",
            [
                ("mlx_0324", PY_NF12, "mlx_bf16", []),
                ("nf12_official", PY_NF12, "nf12", []),
            ],
            "mlx_0324", args.pairs, args.gen_tokens, args.seed + 3,
            VER_DIR / "c2_qwen7b_nf12_10pair",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
