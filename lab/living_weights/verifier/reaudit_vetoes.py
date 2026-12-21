#!/usr/bin/env python3
"""Independent re-audit of VETO #1 (rex_core.py:1643) and VETO #2 (PRISM-SPEC cached loader)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

VERIFIER_DIR = Path(__file__).resolve().parent
LAB_DIR = VERIFIER_DIR.parent
METAL_DIR = LAB_DIR / "metal"
RUST_STREAM_DIR = LAB_DIR / "rust_stream"
SPEC_DIR = LAB_DIR / "prism_spec"
BOUNDS_DIR = LAB_DIR / "bounds"
REPO_ROOT = LAB_DIR.parents[1]
OUT_DIR = VERIFIER_DIR / "paired_results"

CACHE_DIRS = {
    ("qwen7b", "mxfp4-e1m7"): REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-spec-e1m7",
    ("qwen7b", "bs8"): REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-spec-bs8",
    ("smollm17b", "mxfp4-e1m7"): REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-spec-e1m7",
    ("smollm17b", "bs8"): REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-spec-bs8",
}
PROMPTS_6 = ("code", "math", "prose", "chat", "rust", "explain")
CAP_BYTES = int(12.5 * (1024**3))

for _p in (VERIFIER_DIR, METAL_DIR, RUST_STREAM_DIR, SPEC_DIR, BOUNDS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_paired_bench import _summary_stats, bootstrap_paired_ratio_ci, check_environment_clean  # noqa: E402


def _footprint_exact(pid: int) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(pid), "-j", str(jp)], check=True, capture_output=True)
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


def _check_veto1() -> dict:
    import mlx.core as mx
    import numpy as np
    from granite_check import GRANITE_PLW, GRANITE_RAW, forward_granite
    from living_llm import MODEL_SPECS, forward_mlx, forward_rex, load_model_mlx, load_model_plw
    from plw_loader import load_plw_rex_model
    from rex_core import RexKernelRunner

    w_ref = mx.load(str(GRANITE_RAW))
    mx.eval(*w_ref.values())
    w_plw, st_g = load_plw_rex_model(GRANITE_PLW, verify_crc=False)
    r_slab = RexKernelRunner(prefill_mode="slab-exact", exact_m1=True)
    granite = {}
    for seq in (16, 64, 128):
        ids = mx.array([[(i * 97 + 5) % 50265 for i in range(seq)]], dtype=mx.uint32)
        yr = forward_granite(ids, w_ref, None)
        mx.eval(yr)
        mx.clear_cache()
        mx.reset_peak_memory()
        mx.synchronize()
        act0 = int(mx.get_active_memory())
        yc = forward_granite(ids, w_plw, r_slab)
        mx.eval(yc)
        mx.synchronize()
        pk = int(mx.get_peak_memory())
        diffs = int(np.sum(np.array(yr.view(mx.uint16)) != np.array(yc.view(mx.uint16))))
        granite[f"seq{seq}"] = {
            "mx_extra_bytes": pk - act0,
            "mx_extra_mb": round((pk - act0) / 1e6, 2),
            "bit_diffs": diffs,
            "total": int(yr.size),
        }
    del w_ref, w_plw
    mx.clear_cache()

    cfg_q = MODEL_SPECS["qwen"][1]
    q_ref, _ = load_model_mlx(MODEL_SPECS["qwen"][0], cfg_q)
    qm, _, _ = load_model_plw(METAL_DIR / "cache/qwen_rex4.plw", cfg_q)
    ids_q = mx.array([[(i * 131 + 17) % cfg_q.vocab_size for i in range(128)]], dtype=mx.uint32)
    # Warmup 14
    yr14, _ = forward_mlx(ids_q[:, :14], q_ref, cfg_q, None, 0)
    yc14, _ = forward_rex(ids_q[:, :14], qm, r_slab, cfg_q, None, 0)
    mx.eval(yr14, yc14)
    mx.clear_cache()
    mx.reset_peak_memory()
    mx.synchronize()
    act0 = int(mx.get_active_memory())
    yc128, _ = forward_rex(ids_q, qm, r_slab, cfg_q, None, 0)
    mx.eval(yc128)
    mx.synchronize()
    pk = int(mx.get_peak_memory())
    qwen_m128_extra = pk - act0
    diffs_q14 = int(np.sum(np.array(yr14.view(mx.uint16)) != np.array(yc14.view(mx.uint16))))
    return {
        "granite125m_orig_bytes": int(st_g["orig_tensor_bytes"]),
        "granite125m_slab_exact": granite,
        "qwen05b_slab_exact_m14_bit_diffs": diffs_q14,
        "qwen05b_slab_exact_m128_mx_extra_mb": round(qwen_m128_extra / 1e6, 2),
        "veto1_lifted": all(v["bit_diffs"] == 0 and v["mx_extra_bytes"] < 24 * 1024 * 1024 for v in granite.values()),
    }


def _worker_veto2(model_key: str, arm: str, gen_tokens: int, baseline_gpu_w: float, check_exact: bool) -> dict:
    import mlx.core as mx
    import numpy as np
    from audit_memory import read_vm_stat, scan_vmmap
    from bench_e2e_prism_spec import PROMPTS_FILE, _assign_runner, forward_spec, generate_spec, load_spec_model_cached
    from energy_meter import EnergyMeter
    from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx
    from verify_exactness import compare_logits

    model_path, cfg = MODEL_SPECS[model_key]
    prompts_map = json.loads(PROMPTS_FILE.read_text())[model_key]
    vm0 = read_vm_stat()

    if check_exact:
        # Compute sequential M=1 ref logits first, then free ref completely before loading cached spec.
        steps = 4 if model_key == "qwen7b" else 8
        pids8 = prompts_map["code"][:8]
        ref_m, _ = load_model_mlx(model_path, cfg)
        ref_logits = []
        ref_kv = None
        cur_toks = list(pids8[:1])
        for pos in range(len(pids8) - 1 + steps):
            inp = mx.array([[pids8[pos] if pos < len(pids8) else cur_toks[-1]]], dtype=mx.int32)
            rl, ref_kv = forward_mlx(inp, ref_m, cfg, ref_kv, offset=pos)
            mx.eval(rl, *[t for pair in ref_kv for t in pair])
            if pos >= len(pids8) - 1:
                ref_logits.append(np.array(rl[0, -1].view(mx.uint16), dtype=np.uint16).copy())
                cur_toks.append(int(mx.argmax(rl[0, -1]).item()))
        del ref_m, ref_kv, rl
        gc.collect()
        mx.clear_cache()

    mx.reset_peak_memory()
    with EnergyMeter(sample_interval_ms=25, baseline_gpu_watts=baseline_gpu_w) as meter:
        if arm == "mlx_bf16":
            t0 = time.perf_counter()
            model, orig_bytes = load_model_mlx(model_path, cfg)
            mx.clear_cache()
            res_bytes = orig_bytes
            load_s = time.perf_counter() - t0
            runner = emb_kern = None
        else:
            runner, emb_kern = _assign_runner(arm, verify_mode="exact")
            model, orig_bytes, res_bytes, load_s = load_spec_model_cached(CACHE_DIRS[(model_key, arm)], cfg, arm)
        mx.synchronize()
        fp_load = _footprint_exact(os.getpid())
        mx_act_load = int(mx.get_active_memory())
        vm_map = scan_vmmap(os.getpid()) if check_exact else {"mapped_weight_files": []}
        meter.mark("load_done")

        exact_res = None
        if check_exact and arm != "mlx_bf16":
            kv_e = None
            cand_logits = []
            for pos in range(len(pids8) - 1 + steps):
                inp = mx.array([[pids8[pos] if pos < len(pids8) else cur_toks[pos - (len(pids8) - 1)]]], dtype=mx.int32)
                sl, kv_e = forward_spec(inp, model, runner, emb_kern, arm, cfg, kv_e, offset=pos, draft_only=False)
                mx.eval(sl, *[t for pair in kv_e for t in pair])
                if pos >= len(pids8) - 1:
                    cand_logits.append(np.array(sl[0, -1].view(mx.uint16), dtype=np.uint16).copy())
            cmp = compare_logits(np.stack(ref_logits)[None, ...], np.stack(cand_logits)[None, ...], dtype_label="BF16", weights_bit_exact=True)
            exact_res = {k: cmp[k] for k in ("verdict", "n_bit_diffs", "max_abs_diff", "max_ulp_diff")}
            del kv_e, sl
            mx.clear_cache()

        # Warmup outside timed energy window
        w_pids = prompts_map["code"][:12]
        if arm == "mlx_bf16":
            wl, _ = forward_mlx(mx.array([w_pids[:4]], dtype=mx.int32), model, cfg, None, 0)
            mx.eval(wl)
        else:
            wl, _ = forward_spec(mx.array([w_pids[:1]], dtype=mx.int32), model, runner, emb_kern, arm, cfg, None, 0, draft_only=True)
            mx.eval(wl)
            for m in range(1, 9):
                wl, _ = forward_spec(mx.array([w_pids[:m]], dtype=mx.int32), model, runner, emb_kern, arm, cfg, None, 0, draft_only=False, last_logit_only=True)
                mx.eval(wl)
        mx.synchronize()
        mx.clear_cache()
        meter.mark("warmup_done")

        mx.reset_peak_memory()
        per_prompt = {}
        tot_toks = 0
        tot_s = 0.0
        tot_rounds = 0
        for pname in PROMPTS_6:
            pids = prompts_map[pname]
            if arm == "mlx_bf16":
                lg, kv = forward_mlx(mx.array([pids], dtype=mx.int32), model, cfg, None, 0)
                mx.eval(lg)
                tok = int(mx.argmax(lg[0, -1]).item())
                tg0 = time.perf_counter()
                for j in range(gen_tokens - 1):
                    lg, kv = forward_mlx(mx.array([[tok]], dtype=mx.int32), model, cfg, kv, len(pids) + j)
                    tok = int(mx.argmax(lg[0, -1]).item())
                mx.synchronize()
                dt = time.perf_counter() - tg0
                nt = gen_tokens - 1
                per_prompt[pname] = nt / max(dt, 1e-9)
                tot_toks += nt
                tot_s += dt
            else:
                _, st = generate_spec(model, runner, emb_kern, arm, cfg, pids, gen_tokens, max_k=7, conf_theta=0.70)
                mx.synchronize()
                per_prompt[pname] = float(st["decode_tok_s"])
                tot_toks += int(st["tokens_all"])
                tot_s += float(st["tokens_all"]) / max(float(st["decode_tok_s"]), 1e-9)
                tot_rounds += int(st["rounds"])
        meter.mark("all_prompts_done")
        mx_peak = int(mx.get_peak_memory())
        fp_run = _footprint_exact(os.getpid())
        vm1 = read_vm_stat()

    e = meter.result
    p_all = e["phases"].get("warmup_done_to_all_prompts_done")
    gen_j = p_all["gpu_energy_j"] if p_all else None
    gen_j_abv = p_all.get("gpu_energy_above_idle_j") if p_all else None
    peak_os = max(fp_load["phys_footprint_bytes"], fp_load["phys_footprint_peak_bytes"], fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"])
    return {
        "model": model_key,
        "arm": arm,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "load_s": load_s,
        "agg_tok_per_s": tot_toks / max(tot_s, 1e-9),
        **{f"{k}_tok_per_s": v for k, v in per_prompt.items()},
        "mean_tau": (tot_toks / tot_rounds) if tot_rounds else 1.0,
        "mx_active_load_bytes": mx_act_load,
        "mx_peak_run_bytes": mx_peak,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_load_malloc_bytes": fp_load["malloc_dirty_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_run_malloc_bytes": fp_run["malloc_dirty_bytes"],
        "fp_peak_bytes": peak_os,
        "fits_peak_under_12p5_gib": peak_os <= CAP_BYTES,
        "mapped_weight_file_count": len(vm_map["mapped_weight_files"]),
        "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
        "gpu_j_per_tok_raw": (gen_j / tot_toks) if gen_j is not None else None,
        "gpu_j_per_tok_above_idle": (gen_j_abv / tot_toks) if gen_j_abv is not None else None,
        "exactness": exact_res,
    }


def _run_child(args_list: list[str], out_json: Path) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args_list, "--out", str(out_json)]
    p = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"Child failed ({args_list}): {p.stderr[-800:]}")
    return json.loads(out_json.read_text())


def run_all() -> dict:
    from energy_meter import measure_idle_baseline

    env_pre = check_environment_clean()
    print("=== VETO #1 RE-AUDIT (rex_core.py:1643 slab-exact) ===", flush=True)
    v1 = _check_veto1()
    print(json.dumps(v1, indent=2), flush=True)

    idle = measure_idle_baseline(0.6)
    base_gpu_w = float(idle["gpu_watts"] or 0.0)
    print(f"=== VETO #2 RE-AUDIT (cached PRISM-SPEC exactness + mmaps + pairs=5, idle={base_gpu_w:.3f}W) ===", flush=True)
    exact_mem = {}
    paired_summaries = {}
    with tempfile.TemporaryDirectory(prefix="reaudit_v2_") as td:
        tmp = Path(td)
        for mk in ("smollm17b", "qwen7b"):
            for arm in ("mxfp4-e1m7", "bs8"):
                rec = _run_child(["--worker-v2", "--model", mk, "--arm", arm, "--gen-tokens", "32", "--check-exact"], tmp / f"ex_{mk}_{arm}.json")
                exact_mem[f"{mk}_{arm}"] = rec
                print(
                    f"  exact {mk}/{arm}: load={rec['load_s']:.2f}s fp_run={rec['fp_run_bytes']/1e6:.1f}MB "
                    f"pk={rec['fp_peak_bytes']/1e6:.1f}MB malloc={rec['fp_run_malloc_bytes']/1e6:.1f}MB "
                    f"mmaps={rec['mapped_weight_file_count']} fit12.5={rec['fits_peak_under_12p5_gib']} "
                    f"exact={rec['exactness']['verdict']} diffs={rec['exactness']['n_bit_diffs']}",
                    flush=True,
                )

            # Fast pairs=5 randomized cached PRISM-SPEC vs mlx_bf16
            rng = random.Random(20261221)
            rows = []
            arms = ("mlx_bf16", "mxfp4-e1m7", "bs8")
            for p_idx in range(5):
                order = list(arms)
                rng.shuffle(order)
                for s_idx, arm in enumerate(order):
                    time.sleep(0.6)
                    r = _run_child(["--worker-v2", "--model", mk, "--arm", arm, "--gen-tokens", "96", "--baseline-gpu-w", str(base_gpu_w)], tmp / f"p{p_idx}_{mk}_{arm}.json")
                    r["pair_idx"] = p_idx
                    r["slot_idx"] = s_idx
                    r["loadavg_after"] = list(os.getloadavg())
                    rows.append(r)
                    jt = f"{r['gpu_j_per_tok_raw']*1e3:.1f}mJ/t" if r["gpu_j_per_tok_raw"] is not None else "n/a"
                    print(f"  [{mk} p{p_idx} s{s_idx}] {arm:11s} agg={r['agg_tok_per_s']:6.2f} code={r['code_tok_per_s']:6.2f} math={r['math_tok_per_s']:6.2f} fp={r['fp_run_bytes']/1e6:7.1f}MB pk={r['fp_peak_bytes']/1e6:7.1f}MB load={r['load_s']:.2f}s gpu={jt} l1={r['loadavg_after'][0]:.1f}", flush=True)

            by_a = {a: sorted([x for x in rows if x["arm"] == a], key=lambda x: x["pair_idx"]) for a in arms}
            metrics = ("agg_tok_per_s", "code_tok_per_s", "math_tok_per_s", "prose_tok_per_s", "chat_tok_per_s", "rust_tok_per_s", "explain_tok_per_s", "load_s", "fp_run_bytes", "fp_peak_bytes", "gpu_j_per_tok_raw", "gpu_j_per_tok_above_idle")
            summary = {}
            for a in arms:
                stats = {}
                vs = {}
                for m in metrics:
                    vals = [float(x[m]) for x in by_a[a] if x.get(m) is not None]
                    if not vals:
                        continue
                    stats[m] = _summary_stats(vals)
                    if a != "mlx_bf16":
                        bvals = [float(x[m]) for x in by_a["mlx_bf16"] if x.get(m) is not None]
                        if len(bvals) == len(vals) == 5 and all(v > 0 for v in bvals) and all(v > 0 for v in vals):
                            vs[m] = bootstrap_paired_ratio_ci(bvals, vals, seed=20261221)
                summary[a] = {"stats": stats, "vs_mlx_bf16": vs}
            paired_summaries[mk] = summary
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            (OUT_DIR / f"phase3_prism_spec_cached_{mk}.json").write_text(json.dumps({"model": mk, "pairs": 5, "contaminated": not env_pre["clean"], "env_pre": env_pre, "summary": summary, "raw_samples": rows}, indent=2) + "\n")
            cols = [k for k in rows[0].keys() if k != "exactness"]
            with (OUT_DIR / f"phase3_prism_spec_cached_{mk}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for x in rows:
                    w.writerow({k: x[k] for k in cols})

    env_post = check_environment_clean()
    v2_lifted = all(
        r["exactness"]["n_bit_diffs"] == 0
        and r["mapped_weight_file_count"] == 0
        and r["fits_peak_under_12p5_gib"]
        and r["swapouts_delta"] == 0
        for r in exact_mem.values()
    )
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env_pre": env_pre,
        "env_post": env_post,
        "veto1": v1,
        "veto2_exact_and_mem": exact_mem,
        "veto2_lifted": v2_lifted,
        "cached_paired_summaries": paired_summaries,
    }
    dest = VERIFIER_DIR / "veto_reaudit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"VETO1_LIFTED={v1['veto1_lifted']} VETO2_LIFTED={v2_lifted} saved={dest}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-v2", action="store_true")
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"])
    ap.add_argument("--arm", choices=["mlx_bf16", "mxfp4-e1m7", "bs8"])
    ap.add_argument("--gen-tokens", type=int, default=96)
    ap.add_argument("--baseline-gpu-w", type=float, default=0.0)
    ap.add_argument("--check-exact", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.worker_v2:
        res = _worker_veto2(args.model, args.arm, args.gen_tokens, args.baseline_gpu_w, args.check_exact)
        Path(args.out).write_text(json.dumps(res))
        return
    run_all()


if __name__ == "__main__":
    main()
