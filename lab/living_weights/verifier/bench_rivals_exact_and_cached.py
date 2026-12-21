#!/usr/bin/env python3
"""Fair pre-encoded Binade R4 paired bench + Binade/NF12 logit exactness vs matched MLX BF16."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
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
COMP_DIR = LAB_DIR / "competitors"
OUT_DIR = VERIFIER_DIR / "paired_results"

PY_LW = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-lw/bin/python")
PY_COMP = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-comp/bin/python")
PY_NF12 = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-comp-nf12/bin/python")

if str(VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFIER_DIR))
if str(COMP_DIR) not in sys.path:
    sys.path.insert(0, str(COMP_DIR))

from run_paired_bench import _summary_stats, bootstrap_paired_ratio_ci, check_environment_clean  # noqa: E402
from run_phase2a_paired import _footprint_self, _vm_stat_self  # noqa: E402


def _encode_binade_cache(model_key: str, cache_dir: Path) -> dict:
    """Encode raw BF16 shards once via binade R4 and save safetensors + manifest (no NumPy leak at load)."""
    import binade.format as bfmt
    import mlx.core as mx
    from bench_large_rivals import CONFIGS, list_shards

    cfg = CONFIGS[model_key]
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    orig_bytes = 0
    res_bytes = 0
    manifest: dict[str, dict] = {}
    shard_idx = 0
    for shard in list_shards(cfg.path):
        sd = mx.load(str(shard))
        out_tensors: dict[str, mx.array] = {}
        for k, v in sd.items():
            orig_bytes += v.nbytes
            if v.ndim == 2 and v.dtype == mx.bfloat16:
                u = np.asarray(v.view(mx.uint16))
                n, kk = u.shape
                raw = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
                exps = ((u >> 7) & 0xFF).astype(np.uint8)
                hist = np.bincount(exps.ravel(), minlength=256)
                table, rm = bfmt.rank_table(hist)
                ranks = rm[exps]
                tiles = -(-kk // bfmt.TILE)
                codes_p, flags_p, esc_p, pr_p = [], [], [], []
                for r0 in range(0, n, 256):
                    r1 = min(n, r0 + 256)
                    rt = ranks[r0:r1].reshape(-1, bfmt.TILE)
                    q = np.minimum(rt, 15).astype(np.uint16).reshape(-1, 32, 4)
                    codes_p.append((q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).reshape(-1))
                    hit = rt >= 15
                    pt = hit.sum(axis=1)
                    flags_p.append((pt > 0).astype(np.uint8))
                    pr_p.append(pt.reshape(r1 - r0, tiles).sum(axis=1))
                    if pt.any():
                        esc_p.append(table[rt[hit]])
                per_row = np.concatenate(pr_p)
                parts = {
                    "raw": mx.array(raw),
                    "table": mx.array(table),
                    "codes": mx.array(np.concatenate(codes_p)),
                    "flags": mx.array(np.concatenate(flags_p)),
                    "esc": mx.array(np.concatenate(esc_p + [np.zeros(1, np.uint8)])),
                    "row_esc": mx.array((np.cumsum(per_row) - per_row).astype(np.uint32)),
                }
                for ak, av in parts.items():
                    res_bytes += av.nbytes
                    out_tensors[f"{k}__{ak}"] = av
                manifest[k] = {"kind": "r4", "shape": [n, kk], "shard": shard_idx}
                del u, raw, exps, ranks, codes_p, flags_p, esc_p, pr_p, per_row, parts
            else:
                mx.eval(v)
                res_bytes += v.nbytes
                out_tensors[k] = v
                manifest[k] = {"kind": "raw", "shard": shard_idx}
        mx.save_safetensors(str(cache_dir / f"shard_{shard_idx}.safetensors"), out_tensors)
        shard_idx += 1
        del sd, out_tensors
        gc.collect()
        mx.clear_cache()

    encode_s = time.perf_counter() - t0
    meta = {
        "model": model_key,
        "encode_s": encode_s,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bpw": (res_bytes * 16.0) / orig_bytes,
        "saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "shards": shard_idx,
        "manifest": manifest,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(meta))
    return meta


def _load_binade_cache(cache_dir: Path) -> tuple[dict, dict]:
    import binade.mlx.r4 as br4
    import mlx.core as mx

    meta = json.loads((cache_dir / "manifest.json").read_text())
    manifest = meta["manifest"]
    weights: dict = {}
    eval_list = []
    for s_idx in range(meta["shards"]):
        sd = mx.load(str(cache_dir / f"shard_{s_idx}.safetensors"))
        for k, info in manifest.items():
            if info["shard"] != s_idx:
                continue
            if info["kind"] == "r4":
                a = {ak: sd[f"{k}__{ak}"] for ak in ("raw", "table", "codes", "flags", "esc", "row_esc")}
                a["shape"] = tuple(info["shape"])
                eval_list.extend(v for v in a.values() if isinstance(v, mx.array))
                weights[k] = br4.R4Embedding(a) if k == "model.embed_tokens.weight" else br4.R4Linear(a)
            else:
                arr = sd[k]
                eval_list.append(arr)
                weights[k] = arr
    mx.eval(*eval_list)
    return weights, meta


def _worker_run(model_key: str, mode: str, cache_dir: str, gen_tokens: int, long_prompt: int, logits_out: str) -> dict:
    import mlx.core as mx
    from bench_large_rivals import CONFIGS, list_shards, make_forward

    cfg = CONFIGS[model_key]
    prompt_ids = list(cfg.prompt_ids)
    vm0 = _vm_stat_self()
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    if mode == "bf16":
        w = {}
        orig_bytes = 0
        for shard in list_shards(cfg.path):
            sd = mx.load(str(shard))
            for k, v in sd.items():
                orig_bytes += v.nbytes
                w[k] = v
        mx.eval(*w.values())
        res_bytes = orig_bytes
        fwd = make_forward(cfg, w, "bf16")
    elif mode == "binade_r4_cached":
        w, meta = _load_binade_cache(Path(cache_dir))
        orig_bytes = int(meta["orig_bytes"])
        res_bytes = int(meta["resident_bytes"])
        fwd = make_forward(cfg, w, "binade_r4")
    elif mode == "nf12":
        import nf12.mlx as nm

        w = {}
        orig_bytes = 0
        res_bytes = 0
        for shard in list_shards(cfg.path):
            sd = mx.load(str(shard))
            for k, v in sd.items():
                orig_bytes += v.nbytes
                if v.ndim == 2 and v.dtype == mx.bfloat16:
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
        fwd = make_forward(cfg, w, "nf12")
    else:
        raise ValueError(mode)

    mx.synchronize()
    load_s = time.perf_counter() - t0
    fp_load = _footprint_self()
    mx_active_load = int(mx.get_active_memory())

    id_dtype = mx.int32 if mode == "nf12" else mx.uint32
    p_arr = mx.array([prompt_ids], dtype=id_dtype)
    lp_arr = mx.array([[(i * 131 + 17) % cfg.vocab for i in range(long_prompt)]], dtype=id_dtype)

    # Warmup
    lg, kv = fwd(p_arr, None, 0)
    tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    lg1, kv = fwd(mx.array([[tok]], dtype=id_dtype), kv, len(prompt_ids))
    mx.eval(lg1)
    lg_lw, _ = fwd(lp_arr, None, 0)
    mx.eval(lg_lw)
    mx.synchronize()
    del lg, kv, lg1, lg_lw
    mx.clear_cache()

    mx.reset_peak_memory()
    t_p0 = time.perf_counter()
    lg, kv = fwd(p_arr, None, 0)
    mx.eval(lg)
    mx.synchronize()
    prefill_short_ms = (time.perf_counter() - t_p0) * 1e3
    prompt_u16 = np.asarray(lg[0].view(mx.uint16), dtype=np.uint16).copy() if logits_out else None

    next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    gen_ids = [next_tok]
    dec_rows = []
    t_d0 = time.perf_counter()
    for step in range(gen_tokens - 1):
        lg, kv = fwd(mx.array([[next_tok]], dtype=id_dtype), kv, len(prompt_ids) + step)
        if logits_out:
            mx.eval(lg)
            dec_rows.append(np.asarray(lg[0, 0].view(mx.uint16), dtype=np.uint16).copy())
        next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        gen_ids.append(next_tok)
    mx.synchronize()
    decode_ms = (time.perf_counter() - t_d0) * 1e3
    decode_tps = (gen_tokens - 1) / (decode_ms / 1e3)
    del lg, kv

    t_lp0 = time.perf_counter()
    lg_l, kv_l = fwd(lp_arr, None, 0)
    mx.eval(lg_l)
    nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_prefill_ms = (time.perf_counter() - t_lp0) * 1e3
    m128_u16 = np.asarray(lg_l[0].view(mx.uint16), dtype=np.uint16).copy() if logits_out else None

    t_ld0 = time.perf_counter()
    for step in range(8):
        lg_l, kv_l = fwd(mx.array([[nt]], dtype=id_dtype), kv_l, long_prompt + step)
        nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_decode_tps = 8.0 / (time.perf_counter() - t_ld0)
    del lg_l, kv_l

    mx_peak_run = int(mx.get_peak_memory())
    fp_run = _footprint_self()
    vm1 = _vm_stat_self()

    if logits_out:
        np.savez(
            logits_out,
            prompt=prompt_u16,
            decode=np.stack(dec_rows, axis=0),
            m128=m128_u16,
            greedy=np.array(gen_ids, dtype=np.int32),
        )

    return {
        "model": model_key,
        "mode": mode,
        "mlx_version": mx.__version__,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "prefill_short_ms": prefill_short_ms,
        "decode_ms": decode_ms,
        "decode_tok_per_s": decode_tps,
        "long_prefill_ms": long_prefill_ms,
        "long_decode_tok_per_s": long_decode_tps,
        "mlx_active_load_bytes": mx_active_load,
        "mlx_peak_run_bytes": mx_peak_run,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "graphics_dirty_bytes": fp_run["graphics_dirty_bytes"],
        "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
    }


def _compare_npz(ref_npz: Path, cand_npz: Path, weights_bit_exact: bool) -> dict:
    from verify_exactness import compare_logits

    ref = np.load(ref_npz)
    cand = np.load(cand_npz)
    out = {}
    for key in ("prompt", "decode", "m128"):
        c = compare_logits(ref[key][None, ...], cand[key][None, ...], dtype_label="BF16", weights_bit_exact=weights_bit_exact)
        out[key] = {k: c[k] for k in ("verdict", "passed_bit_identical", "n_bit_diffs", "max_abs_diff", "max_ulp_diff", "min_cosine_sim", "top1_agree_rate", "top5_agree_rate") if k in c}
    out["greedy_match"] = bool((ref["greedy"] == cand["greedy"]).all())
    return out


def _run_child(py: Path, args_list: list[str], out_json: Path) -> dict:
    cmd = [str(py), str(Path(__file__).resolve()), *args_list, "--out", str(out_json)]
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    p = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"Child failed ({cmd}): {p.stderr[-800:]}")
    return json.loads(out_json.read_text())


def run_model(model_key: str, pairs: int, seed: int) -> dict:
    cache_dir = Path(tempfile.mkdtemp(prefix=f"binade_cache_{model_key}_"))
    env_pre = check_environment_clean()
    try:
        with tempfile.TemporaryDirectory(prefix=f"rivals_eval_{model_key}_") as td:
            tmp = Path(td)
            print(f"[{model_key}] Encoding binade_r4 cache once...", flush=True)
            enc_meta = _run_child(PY_COMP, ["--encode-binade", "--model", model_key, "--cache-dir", str(cache_dir)], tmp / "enc.json")
            enc_meta_summary = {k: v for k, v in enc_meta.items() if k != "manifest"}
            print(f"[{model_key}] binade_r4 encode_s={enc_meta['encode_s']:.2f}s bpw={enc_meta['bpw']:.4f} res={enc_meta['resident_bytes']/1e6:.1f}MB", flush=True)

            # 1. Exactness checks (vs matched MLX version BF16 ref, single eval pass)
            ref_0322 = tmp / "ref_0322.npz"
            cand_r4 = tmp / "cand_r4.npz"
            ref_0324 = tmp / "ref_0324.npz"
            cand_nf12 = tmp / "cand_nf12.npz"
            _run_child(PY_COMP, ["--worker", "--model", model_key, "--mode", "bf16", "--logits-out", str(ref_0322)], tmp / "ex_ref322.json")
            _run_child(PY_COMP, ["--worker", "--model", model_key, "--mode", "binade_r4_cached", "--cache-dir", str(cache_dir), "--logits-out", str(cand_r4)], tmp / "ex_r4.json")
            _run_child(PY_NF12, ["--worker", "--model", model_key, "--mode", "bf16", "--logits-out", str(ref_0324)], tmp / "ex_ref324.json")
            _run_child(PY_NF12, ["--worker", "--model", model_key, "--mode", "nf12", "--logits-out", str(cand_nf12)], tmp / "ex_nf12.json")

            exact_r4 = _compare_npz(ref_0322, cand_r4, weights_bit_exact=True)
            exact_nf12 = _compare_npz(ref_0324, cand_nf12, weights_bit_exact=True)
            print(f"[{model_key}] exactness binade_r4: p={exact_r4['prompt']['verdict']} d={exact_r4['decode']['verdict']} m128={exact_r4['m128']['verdict']} g={exact_r4['greedy_match']}", flush=True)
            print(f"[{model_key}] exactness nf12:      p={exact_nf12['prompt']['verdict']} d={exact_nf12['decode']['verdict']} m128={exact_nf12['m128']['verdict']} g={exact_nf12['greedy_match']}", flush=True)

            # 2. Fair pre-encoded paired fresh-process speed/OS-footprint check: bf16_0322 vs binade_r4_cached
            rng = random.Random(seed)
            rows = []
            for p_idx in range(pairs):
                order = [("bf16_0322", "bf16"), ("binade_r4_cached", "binade_r4_cached")]
                if rng.random() < 0.5:
                    order.reverse()
                for s_idx, (arm, mode) in enumerate(order):
                    extra = ["--cache-dir", str(cache_dir)] if mode == "binade_r4_cached" else []
                    rec = _run_child(PY_COMP, ["--worker", "--model", model_key, "--mode", mode, *extra], tmp / f"p{p_idx}_{arm}.json")
                    rec["pair_idx"] = p_idx
                    rec["slot_idx"] = s_idx
                    rec["arm"] = arm
                    rec["loadavg_after"] = list(os.getloadavg())
                    rows.append(rec)
                    print(f"[{model_key} p{p_idx} s{s_idx}] {arm:18s} dec={rec['decode_tok_per_s']:6.2f} fp={rec['fp_run_bytes']/1e6:8.1f}MB load={rec['load_s']:4.2f}s", flush=True)

        env_post = check_environment_clean()
        by_arm = {a: sorted([r for r in rows if r["arm"] == a], key=lambda r: r["pair_idx"]) for a in ("bf16_0322", "binade_r4_cached")}
        metrics = ("decode_tok_per_s", "long_decode_tok_per_s", "prefill_short_ms", "long_prefill_ms", "load_s", "fp_run_bytes", "fp_peak_bytes")
        summary = {
            arm: {
                "mlx_version": by_arm[arm][0]["mlx_version"],
                "bits_per_weight": by_arm[arm][0]["bits_per_weight"],
                "stats": {m: _summary_stats([float(r[m]) for r in by_arm[arm]]) for m in metrics},
            }
            for arm in ("bf16_0322", "binade_r4_cached")
        }
        ratios = {
            m: bootstrap_paired_ratio_ci([float(r[m]) for r in by_arm["bf16_0322"]], [float(r[m]) for r in by_arm["binade_r4_cached"]], seed=seed)
            for m in metrics
        }
        report = {
            "model": model_key,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pairs": pairs,
            "seed": seed,
            "contaminated": not (env_pre["clean"] and env_post["clean"]),
            "env_pre": env_pre,
            "env_post": env_post,
            "binade_encode": enc_meta_summary,
            "exactness_vs_matched_mlx": {"binade_r4": exact_r4, "nf12": exact_nf12},
            "summary": summary,
            "binade_r4_cached_vs_bf16_0322": ratios,
            "raw_samples": rows,
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{model_key}_binade_cached_and_exact.json").write_text(json.dumps(report, indent=2) + "\n")
        cols = list(rows[0].keys())
        with (OUT_DIR / f"{model_key}_binade_cached.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        return report
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encode-binade", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], required=True)
    ap.add_argument("--mode", choices=["bf16", "binade_r4_cached", "nf12"])
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--long-prompt", type=int, default=128)
    ap.add_argument("--logits-out", type=str, default="")
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.encode_binade:
        res = _encode_binade_cache(args.model, Path(args.cache_dir))
        Path(args.out).write_text(json.dumps(res))
        return
    if args.worker:
        res = _worker_run(args.model, args.mode, args.cache_dir, args.gen_tokens, args.long_prompt, args.logits_out)
        Path(args.out).write_text(json.dumps(res))
        return
    run_model(args.model, args.pairs, args.seed)


if __name__ == "__main__":
    main()
