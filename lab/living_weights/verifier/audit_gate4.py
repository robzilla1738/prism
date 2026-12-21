#!/usr/bin/env python3
"""Independent Gate 4 (12.5 GiB cap) & #53 exactness/mmap audit."""

from __future__ import annotations

import argparse
import json
import os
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
REPO_ROOT = LAB_DIR.parents[1]

for _p in (VERIFIER_DIR, METAL_DIR, RUST_STREAM_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CAP_GIB = 12.5
CAP_BYTES = int(CAP_GIB * (1024**3))  # 13,421,772,800 B
QWEN_PROMPT = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]
SMOLLM_PROMPT = [1, 15043, 1116, 526, 366, 29973, 13, 1002, 338, 263, 1243, 29889, 13, 412]

MODELS = {
    "qwen7b": {
        "cfg_name": "QWEN25_7B_CFG",
        "mlx_path": REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct",
        "rex4_path": REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4",
        "rex3_path": REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex3",
        "prompt": QWEN_PROMPT,
        "gen_tokens": 32,
        "long_prompt": 128,
        "cap_bytes": CAP_BYTES,
    },
    "smollm17b": {
        "cfg_name": "SMOLLM2_17B_CFG",
        "mlx_path": REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct",
        "rex4_path": REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex4",
        "rex3_path": REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex3",
        "prompt": SMOLLM_PROMPT,
        "gen_tokens": 32,
        "long_prompt": 128,
        "cap_bytes": None,
    },
    "qwen05b": {
        "cfg_name": "QWEN25_05B_CFG",
        "mlx_path": REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors",
        "rex4_path": METAL_DIR / "cache/qwen_rex4.plw",
        "rex3_path": METAL_DIR / "cache/qwen_rex3.plw",
        "prompt": QWEN_PROMPT,
        "gen_tokens": 32,
        "long_prompt": 128,
        "cap_bytes": None,
    },
}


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
    malloc_dirty = sum(int(v.get("dirty", 0)) * bpu for k, v in cats.items() if k.startswith("Malloc"))
    gfx_dirty = sum(int(v.get("dirty", 0)) * bpu for k, v in cats.items() if "IOAccelerator" in k or "(graphics)" in k)
    return {
        "bytes_per_unit": bpu,
        "phys_footprint_bytes": int(proc["footprint"]) * bpu,
        "phys_footprint_peak_bytes": int(aux.get("phys_footprint_peak", proc["footprint"])) * bpu,
        "malloc_dirty_bytes": malloc_dirty,
        "graphics_dirty_bytes": gfx_dirty,
    }


def _run_worker(model_key: str, arm: str, logits_out: Path) -> dict:
    import mlx.core as mx
    import numpy as np
    from audit_memory import read_vm_stat, scan_vmmap
    from gate4_capacity import forward_quant, load_model_quantized
    from living_llm import forward_mlx, forward_rex, load_model_mlx, load_model_plw
    import qwen_block
    from rex_core import RexKernelRunner

    spec = MODELS[model_key]
    cfg = getattr(qwen_block, spec["cfg_name"])
    cap_bytes = spec["cap_bytes"]
    if cap_bytes is not None:
        mx.set_memory_limit(cap_bytes)

    vm_before = read_vm_stat()
    mx.reset_peak_memory()
    load_before = list(os.getloadavg())
    t0 = time.perf_counter()

    if arm == "mlx_bf16":
        model, orig_bytes = load_model_mlx(spec["mlx_path"], cfg)
        mx.clear_cache()
        res_bytes = orig_bytes
        step_fn = lambda ids, kv, off: forward_mlx(ids, model, cfg, kv, off)
    elif arm in ("prism_rex4", "prism_rex3"):
        plw_path = spec["rex4_path"] if arm == "prism_rex4" else spec["rex3_path"]
        runner = RexKernelRunner(prefill_mode="slab-exact", exact_m1=True)
        model, orig_bytes, res_bytes = load_model_plw(plw_path, cfg)
        step_fn = lambda ids, kv, off: forward_rex(ids, model, runner, cfg, kv, off)
    elif arm in ("mlx_q8", "mlx_q4"):
        bits = 8 if arm == "mlx_q8" else 4
        model, orig_bytes, res_bytes = load_model_quantized(spec["mlx_path"], cfg, bits=bits, group_size=64)
        step_fn = lambda ids, kv, off: forward_quant(ids, model, cfg, bits, 64, kv, off)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    mx.synchronize()
    load_s = time.perf_counter() - t0
    fp_load = _footprint_exact(os.getpid())
    mx_active_load = int(mx.get_active_memory())
    vm_map = scan_vmmap(os.getpid())

    # Capture M=14 prompt logits, 31 decode logits, greedy, seeded (temp=0.8), and M=128 logits.
    mx.reset_peak_memory()
    prompt_ids = spec["prompt"]
    p_arr = mx.array([prompt_ids], dtype=mx.uint32)
    lg_p, kv = step_fn(p_arr, None, 0)
    mx.eval(lg_p)
    prompt_u16 = np.asarray(lg_p[0].view(mx.uint16), dtype=np.uint16).copy()

    tok = int(mx.argmax(lg_p[:, -1, :], axis=-1).item())
    gen_ids = [tok]
    dec_rows = []
    pos = len(prompt_ids)
    for _ in range(spec["gen_tokens"] - 1):
        lg, kv = step_fn(mx.array([[tok]], dtype=mx.uint32), kv, pos)
        mx.eval(lg)
        dec_rows.append(np.asarray(lg[0, 0].view(mx.uint16), dtype=np.uint16).copy())
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        gen_ids.append(tok)
        pos += 1
    dec_u16 = np.stack(dec_rows, axis=0)
    del lg_p, lg, kv

    # Seeded sampling (temp=0.8)
    lg_s, kv_s = step_fn(p_arr, None, 0)
    st = int(mx.random.categorical(lg_s[:, -1, :].astype(mx.float32) / 0.8, key=mx.random.key(0)).item())
    samp_ids = [st]
    for step in range(1, 8):
        lg_s, kv_s = step_fn(mx.array([[st]], dtype=mx.uint32), kv_s, len(prompt_ids) + step - 1)
        st = int(mx.random.categorical(lg_s[:, -1, :].astype(mx.float32) / 0.8, key=mx.random.key(step)).item())
        samp_ids.append(st)
    del lg_s, kv_s

    # Long prompt M=128 exactness check (keep memory footprint measured across M=128 too!)
    lp = [(i * 131 + 17) % cfg.vocab_size for i in range(spec["long_prompt"])]
    lg_l, _ = step_fn(mx.array([lp], dtype=mx.uint32), None, 0)
    mx.eval(lg_l)
    m128_u16 = np.asarray(lg_l[0].view(mx.uint16), dtype=np.uint16).copy()
    del lg_l
    mx.synchronize()

    mx_peak_run = int(mx.get_peak_memory())
    fp_run = _footprint_exact(os.getpid())
    vm_after = read_vm_stat()
    load_after = list(os.getloadavg())

    np.savez(
        logits_out,
        prompt=prompt_u16,
        decode=dec_u16,
        m128=m128_u16,
        greedy=np.array(gen_ids, dtype=np.int32),
        sample=np.array(samp_ids, dtype=np.int32),
    )

    peak_os = max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"])
    return {
        "model": model_key,
        "arm": arm,
        "mlx_version": mx.__version__,
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "cap_bytes": cap_bytes,
        "orig_weight_bytes": orig_bytes,
        "resident_weight_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "mlx_active_after_load_bytes": mx_active_load,
        "mlx_peak_during_run_bytes": mx_peak_run,
        "fp_after_load": fp_load,
        "fp_after_run": fp_run,
        "mapped_weight_files": vm_map["mapped_weight_files"],
        "mapped_weight_file_count": len(vm_map["mapped_weight_files"]),
        "vm_delta_total": {
            k: vm_after[k] - vm_before[k]
            for k in ("pages_occupied_compressor", "swapins", "swapouts", "pageouts")
        },
        "fits_after_run_under_cap": (fp_run["phys_footprint_bytes"] <= cap_bytes) if cap_bytes else None,
        "fits_peak_under_cap": (peak_os <= cap_bytes and mx_peak_run <= cap_bytes) if cap_bytes else None,
        "headroom_peak_gib": ((cap_bytes - peak_os) / (1024**3)) if cap_bytes else None,
    }


def _compare_saved(ref_npz: Path, cand_npz: Path, weights_bit_exact: bool) -> dict:
    import numpy as np
    from verify_exactness import compare_logits

    ref = np.load(ref_npz)
    cand = np.load(cand_npz)
    prompt_cmp = compare_logits(ref["prompt"][None, ...], cand["prompt"][None, ...], dtype_label="BF16", weights_bit_exact=weights_bit_exact)
    decode_cmp = compare_logits(ref["decode"][None, ...], cand["decode"][None, ...], dtype_label="BF16", weights_bit_exact=weights_bit_exact)
    m128_cmp = compare_logits(ref["m128"][None, ...], cand["m128"][None, ...], dtype_label="BF16", weights_bit_exact=weights_bit_exact)

    # Compact summary fields so JSON stays readable while preserving exact metrics.
    def slim(d: dict) -> dict:
        keys = (
            "verdict", "passed_bit_identical", "n_positions", "vocab_size",
            "n_bit_diffs", "max_abs_diff", "max_rel_diff", "max_ulp_diff",
            "min_cosine_sim", "top1_agree_rate", "top5_agree_rate", "reason",
        )
        return {k: d[k] for k in keys if k in d}

    return {
        "prompt_m14": slim(prompt_cmp),
        "decode_31": slim(decode_cmp),
        "m128": slim(m128_cmp),
        "m14_plus_decode31_bit_identical": bool(prompt_cmp.get("passed_bit_identical") and decode_cmp.get("passed_bit_identical")),
        "greedy_match": bool((ref["greedy"] == cand["greedy"]).all()),
        "seeded_sample_match": bool((ref["sample"] == cand["sample"]).all()),
        "greedy_ref": ref["greedy"].tolist(),
        "greedy_cand": cand["greedy"].tolist(),
        "seeded_ref": ref["sample"].tolist(),
        "seeded_cand": cand["sample"].tolist(),
    }


def _check_peer_report_consistency() -> dict:
    p = METAL_DIR / "gate4_qwen7b.json"
    if not p.exists():
        return {"present": False}
    data = json.loads(p.read_text())
    rows = {}
    for arm in data["arms"]:
        rows[arm["arm"]] = {
            "decode_tok_per_s": arm["decode_tok_per_s"],
            "long_decode_tok_per_s": arm["long_decode_tok_per_s"],
            "phys_footprint_after_run_bytes": arm["os_footprint_after_run"]["phys_footprint_bytes"],
            "peak_footprint_bytes": arm["os_footprint_after_run"]["peak_footprint_bytes"],
            "fits_strict_under_cap": arm["fits_strict_under_cap"],
            "loadavg1": arm["loadavg_1m_5m_15m"][0],
            "swapouts": arm["vm_delta_total"]["swapouts"],
            "swapins": arm["vm_delta_total"]["swapins"],
        }
    return {
        "present": True,
        "arms": rows,
        "note": "Board #53 table listed mlx_q8 as 59.61 (58.39) while gate4_qwen7b.json records 61.42 (59.97).",
    }


def run_audit() -> dict:
    plan = [
        ("qwen7b", ["mlx_bf16", "prism_rex4", "prism_rex3", "mlx_q8", "mlx_q4"]),
        ("smollm17b", ["mlx_bf16", "prism_rex4", "prism_rex3"]),
        ("qwen05b", ["mlx_bf16", "prism_rex3"]),
    ]
    out: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cap_gib": CAP_GIB,
        "cap_bytes": CAP_BYTES,
        "peer_gate4_qwen7b_check": _check_peer_report_consistency(),
        "models": {},
    }
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    with tempfile.TemporaryDirectory(prefix="audit_gate4_") as td:
        tmp = Path(td)
        for model_key, arms in plan:
            model_res: dict = {}
            ref_npz = tmp / f"{model_key}_mlx_bf16.npz"
            for arm in arms:
                logits_npz = tmp / f"{model_key}_{arm}.npz"
                meta_json = tmp / f"{model_key}_{arm}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--model", model_key,
                    "--arm", arm,
                    "--logits-out", str(logits_npz),
                    "--out", str(meta_json),
                ]
                proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
                if proc.returncode != 0:
                    raise RuntimeError(f"{model_key}/{arm} failed (rc={proc.returncode}): {proc.stderr[-800:]}")
                info = json.loads(meta_json.read_text())
                if arm != "mlx_bf16":
                    info["verify_exactness"] = _compare_saved(
                        ref_npz, logits_npz, weights_bit_exact=arm in ("prism_rex4", "prism_rex3")
                    )
                model_res[arm] = info
                print(
                    f"[{model_key}/{arm}] load={info['load_s']:.2f}s "
                    f"fp_run={info['fp_after_run']['phys_footprint_bytes']/1e6:.1f}MB "
                    f"peak={info['fp_after_run']['phys_footprint_peak_bytes']/1e6:.1f}MB "
                    f"mmaps={info['mapped_weight_file_count']} "
                    f"swapout={info['vm_delta_total']['swapouts']} "
                    + (
                        f"exact_m14_dec={info['verify_exactness']['m14_plus_decode31_bit_identical']} "
                        f"m128={info['verify_exactness']['m128']['verdict']} "
                        f"greedy={info['verify_exactness']['greedy_match']} "
                        f"seeded={info['verify_exactness']['seeded_sample_match']}"
                        if "verify_exactness" in info
                        else "REF"
                    ),
                    flush=True,
                )
            out["models"][model_key] = model_res

    dest = VERIFIER_DIR / "gate4_independent_audit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", choices=list(MODELS.keys()))
    ap.add_argument("--arm", type=str)
    ap.add_argument("--logits-out", type=str)
    ap.add_argument("--out", type=str)
    args = ap.parse_args()

    if args.worker:
        res = _run_worker(args.model, args.arm, Path(args.logits_out))
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        return
    run_audit()


if __name__ == "__main__":
    main()
