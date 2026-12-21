#!/usr/bin/env python3
"""Deep empirical audit of Binade's official self-draft path on M5 Max (g17s).

Run with `.venv-comp/bin/python` (`binade==0.1.4`, `mlx==0.32.2`, `HF_HUB_OFFLINE=1`).
Tests:
  1. Synthetic adversarial exactness of R4 `_wide` (M=2..5) vs MLX 0.32.2 `gemv_wide`
     (2^25 cancellation, ties, subnormals, +-0, +-Inf, NaN, rare exponents, CSPRNG).
  2. Real offline models (`qwen05b`, `smollm17b`, `qwen7b`):
     - `binade_r4` alone vs `binade_r4 + Q4_G64 self_draft` memory (bytes & b/w vs 16.0 b/w BF16)
     - k=2,3,4 (wide kernel) vs k=5 (rebuild+matmul fallback on gen 17!)
     - Exactness vs `bf16 + same self_draft` (`gemv_wide`) AND vs sequential M=1 MLX BF16
     - Speed (tok/s), draft share, accepted/step, and `footprint -p <pid> -j` peak!
  3. Direct check that `binade.mlx.draft.build_draft` matches our wrapper API semantics.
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

import binade
import binade.format as bfmt
import binade.mlx.r4 as br4
import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from baselines_runner import MODELS, _binade_r4_encode_tensor, _build_q4_draft_from_weights, _run_spec_decode, get_prompts, list_shards, make_forward, sample_footprint

PY_COMP = str(Path(__file__).resolve().parents[5] / ".venv-comp/bin/python")


def run_synthetic_wide_audit() -> dict[str, Any]:
    rng = np.random.default_rng(20261221)
    cases: dict[str, np.ndarray] = {}
    # Order-sensitive cancellation: 2^25 + 1s - 2^25
    cancel = np.ones((16, 256), dtype=np.float32)
    cancel[:, 0] = 2.0**25
    cancel[:, -1] = -(2.0**25)
    cases["cancel_2p25_256"] = mx.array(cancel).astype(mx.bfloat16)
    # Near-tie + rare exponent escapes (>15 distinct exponents in a single row)
    rare = rng.standard_normal((32, 256)).astype(np.float32)
    rare[:, :20] = (2.0 ** np.arange(-10, 10, dtype=np.float32))[None, :]
    cases["rare_exps_escape"] = mx.array(rare).astype(mx.bfloat16)
    # Signed zero / subnormals / +-Inf / NaN
    special_u16 = np.array(
        [[0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x7F80, 0xFF80, 0x7FC0] * 16] * 16,
        dtype=np.uint16,
    )
    cases["special_bits_128"] = mx.array(special_u16).view(mx.bfloat16)
    # CSPRNG-like uniform u16
    cases["csprng_256"] = mx.array(rng.integers(0, 65536, size=(32, 256), dtype=np.uint16)).view(mx.bfloat16)

    results = {}
    for cname, w in cases.items():
        n, k = w.shape
        mod, nb = _binade_r4_encode_tensor(w, False, bfmt, br4)
        case_out = {"shape": [n, k], "bpw": round(16.0 * nb / w.nbytes, 4), "m_checks": {}}
        for m in (1, 2, 3, 4, 5, 6):
            x = mx.ones((m, k), dtype=mx.bfloat16) if "cancel" in cname else mx.random.normal((m, k), dtype=mx.bfloat16, key=mx.random.key(m))
            mx.eval(x)
            ref = mx.matmul(x, w.T)
            got = mod(x)
            mx.eval(ref, got)
            ru = np.asarray(ref.view(mx.uint16))
            gu = np.asarray(got.view(mx.uint16))
            diffs = int(np.count_nonzero(ru != gu))
            # Check M=1 vs M=m row 0 to demonstrate gemv_wide vs gemv summation-order difference
            ref_m1 = mx.matmul(x[:1], w.T)
            mx.eval(ref_m1)
            m1_diffs = int(np.count_nonzero(np.asarray(ref_m1.view(mx.uint16)) != gu[:1]))
            case_out["m_checks"][f"M={m}"] = {
                "route": "matvec" if m == 1 else ("wide" if br4.use_wide(x.shape, n, k) else "rebuild+matmul"),
                "diffs_vs_mlx_same_M": diffs,
                "row0_diffs_vs_mlx_M1": m1_diffs,
            }
        results[cname] = case_out
    return results


def _run_model_child(model_key: str, ks: list[int], gen_tokens: int, prompt_set: str) -> dict[str, Any]:
    mx.set_cache_limit(int(2 * (1024**3)))
    mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
    spec = MODELS[model_key]
    prompts = get_prompts(spec, prompt_set)

    # 1. Load BF16 reference once, compute sequential M=1 reference per prompt, then free!
    bf16_w: dict[str, Any] = {}
    orig_b = 0
    for shard in sorted([spec.path] if spec.path.is_file() else list(spec.path.glob("*.safetensors"))):
        sd = mx.load(str(shard))
        for k, v in sd.items():
            mx.eval(v)
            bf16_w[k] = v
            orig_b += v.nbytes
        del sd
    fwd_bf16 = make_forward(spec, bf16_w, "mlx_bf16")
    seq_ref_gen: dict[str, list[int]] = {}
    seq_ref_tps = []
    for pname, pids in prompts.items():
        arr = mx.array([pids], dtype=mx.uint32)
        lg, kv = fwd_bf16(arr, None, 0)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        seq = [tok]
        t0 = time.perf_counter()
        for s in range(1, gen_tokens):
            lg, kv = fwd_bf16(mx.array([[tok]], dtype=mx.uint32), kv, len(pids) + s - 1)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            seq.append(tok)
        mx.synchronize()
        seq_ref_tps.append((gen_tokens - 1) / (time.perf_counter() - t0))
        seq_ref_gen[pname] = seq

    # 2. Build binade R4 target (in a second pass from disk? Or encode from bf16_w, then free bf16_w before measuring!)
    r4_w: dict[str, Any] = {}
    r4_bytes = 0
    for k, v in bf16_w.items():
        if v.ndim == 2 and v.dtype == mx.bfloat16:
            mod, nb = _binade_r4_encode_tensor(v, k == "model.embed_tokens.weight", bfmt, br4)
            r4_w[k] = mod
            r4_bytes += nb
        else:
            r4_w[k] = v
            r4_bytes += v.nbytes

    # Build Q4_G64 self-draft exactly as binade.mlx.draft.build_draft does
    draft_w, draft_bytes = _build_q4_draft_from_weights(r4_w, "binade_r4_self_draft")
    fwd_r4 = make_forward(spec, r4_w, "binade_r4_self_draft")
    fwd_draft = make_forward(spec, draft_w, "mlx_q4")

    # Warmup k in ks
    first_ids = next(iter(prompts.values()))
    for k in ks:
        _ = _run_spec_decode(fwd_r4, fwd_draft, first_ids, k, 4)
        _ = _run_spec_decode(fwd_bf16, fwd_draft, first_ids, k, 4)
    mx.clear_cache()

    # Check R4 sequential vs BF16 sequential
    r4_seq_match = True
    for pname, pids in prompts.items():
        arr = mx.array([pids], dtype=mx.uint32)
        lg, kv = fwd_r4(arr, None, 0)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        seq = [tok]
        for s in range(1, gen_tokens):
            lg, kv = fwd_r4(mx.array([[tok]], dtype=mx.uint32), kv, len(pids) + s - 1)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            seq.append(tok)
        if seq != seq_ref_gen[pname]:
            r4_seq_match = False

    by_k: dict[str, Any] = {}
    for k in ks:
        r4_runs = {}
        bf_runs = {}
        tot_tok = 0
        tot_s = 0.0
        for pname, pids in prompts.items():
            r_res = _run_spec_decode(fwd_r4, fwd_draft, pids, k, gen_tokens)
            b_res = _run_spec_decode(fwd_bf16, fwd_draft, pids, k, gen_tokens)
            r_ids = r_res.pop("gen_ids")
            b_ids = b_res.pop("gen_ids")
            ref_ids = seq_ref_gen[pname]
            r4_runs[pname] = {
                **r_res,
                "exact_vs_bf16_same_k": r_ids == b_ids,
                "exact_vs_seq_m1": r_ids == ref_ids,
                "agree_vs_seq_m1": f"{sum(a == b for a, b in zip(r_ids, ref_ids))}/{len(ref_ids)}",
                "first_diff_vs_seq_m1": next((i for i, (a, b) in enumerate(zip(r_ids, ref_ids)) if a != b), None),
            }
            bf_runs[pname] = {"decode_tok_per_s": b_res["decode_tok_per_s"], "exact_vs_seq_m1": b_ids == ref_ids}
            tot_tok += len(r_ids)
            tot_s += r_res["decode_s"]
        by_k[f"k={k}"] = {
            "verify_rows_M": k + 1,
            "uses_wide_kernel": br4.use_wide((1, k + 1, spec.hidden), spec.hidden, spec.hidden),
            "r4_self_draft_agg_tok_per_s": round(tot_tok / max(tot_s, 1e-9), 2),
            "all_match_bf16_same_k": all(v["exact_vs_bf16_same_k"] for v in r4_runs.values()),
            "all_match_seq_m1": all(v["exact_vs_seq_m1"] for v in r4_runs.values()),
            "bf16_all_match_seq_m1": all(v["exact_vs_seq_m1"] for v in bf_runs.values()),
            "mean_draft_share": round(float(np.mean([v["draft_share"] for v in r4_runs.values()])), 4),
            "mean_accepted_per_step": round(float(np.mean([v["accepted_per_step"] for v in r4_runs.values()])), 4),
            "per_prompt": r4_runs,
        }

    del bf16_w, fwd_bf16
    gc.collect()
    mx.clear_cache()

    return {
        "model": model_key,
        "model_name": spec.name,
        "binade_version": binade.__version__,
        "mlx_version": mx.__version__,
        "orig_bytes": orig_b,
        "r4_only_bytes": r4_bytes,
        "r4_only_bpw": round(16.0 * r4_bytes / orig_b, 4),
        "draft_added_bytes": draft_bytes,
        "draft_added_bpw": round(16.0 * draft_bytes / orig_b, 4),
        "combined_bytes": r4_bytes + draft_bytes,
        "combined_bpw": round(16.0 * (r4_bytes + draft_bytes) / orig_b, 4),
        "exceeds_raw_bf16_bytes": (r4_bytes + draft_bytes) > orig_b,
        "bf16_seq_tok_per_s": round(float(np.mean(seq_ref_tps)), 2),
        "r4_seq_matches_bf16_seq": r4_seq_match,
        "by_k": by_k,
        "loadavg_after": list(os.getloadavg()),
    }


def _encode_binade_cache(model_key: str, cache_dir: Path) -> None:
    spec = MODELS[model_key]
    cache_dir.mkdir(parents=True, exist_ok=True)
    orig_b = res_b = 0
    manifest: dict[str, dict[str, Any]] = {}
    shards = list_shards(spec.path)
    for s_idx, sp in enumerate(shards):
        sd = mx.load(str(sp))
        out_tensors: dict[str, mx.array] = {}
        for k, v in sd.items():
            orig_b += v.nbytes
            if v.ndim == 2 and v.dtype == mx.bfloat16:
                mod, nb = _binade_r4_encode_tensor(v, k == "model.embed_tokens.weight", bfmt, br4)
                for ak in ("raw", "table", "codes", "flags", "esc", "row_esc"):
                    out_tensors[f"{k}__{ak}"] = mod._a[ak]
                res_b += nb
                manifest[k] = {"kind": "r4", "shape": list(mod._a["shape"]), "shard": s_idx}
                del mod
            else:
                mx.eval(v)
                out_tensors[k] = v
                res_b += v.nbytes
                manifest[k] = {"kind": "raw", "shard": s_idx}
        mx.save_safetensors(str(cache_dir / f"shard_{s_idx}.safetensors"), out_tensors)
        del sd, out_tensors
        gc.collect()
        mx.clear_cache()
    (cache_dir / "manifest.json").write_text(
        json.dumps({"shards": len(shards), "orig_bytes": orig_b, "resident_bytes": res_b, "manifest": manifest})
    )


def _measure_standalone_footprint(model_key: str, arm: str, k: int, cache_dir: Path) -> dict[str, Any]:
    """Fresh subprocess footprint for exact unconfounded pre-encoded R4 vs R4+self_draft RAM."""
    cmd = [
        PY_COMP,
        str(THIS_DIR / "baselines_runner.py"),
        "--model", model_key,
        "--arm", arm,
        "--binade-cache-dir", str(cache_dir),
        "--draft-k", str(k),
        "--gen-tokens", "16",
        "--prefill-lens", "14",
        "--wire",
        "--cache-limit-gb", "2.0",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    data = json.loads(res.stdout)
    return {
        "resident_bytes": data["resident_bytes"],
        "bpw_total": data["bpw_total"],
        "draft_added_bytes": data["draft_added_bytes"],
        "os_footprint_after_load": data["os_footprint_after_load"],
        "os_footprint_after_run": data["os_footprint_after_run"],
        "decode_tok_per_s": data["decode_tok_per_s"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="qwen05b,smollm17b,qwen7b")
    ap.add_argument("--ks", type=str, default="2,3,4,5")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--prompt-set", choices=("default", "6"), default="6")
    ap.add_argument("--out", type=str, default=str(THIS_DIR / "binade_self_draft_audit.json"))
    ap.add_argument("--child-model", type=str, default="")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    if args.child_model:
        print(json.dumps(_run_model_child(args.child_model, ks, args.gen_tokens, args.prompt_set)))
        return

    out: dict[str, Any] = {
        "binade_version": binade.__version__,
        "mlx_version": mx.__version__,
        "device": br4._device(),
        "synthetic_wide_audit": run_synthetic_wide_audit(),
        "models": {},
    }
    for mkey in [m.strip() for m in args.models.split(",") if m.strip()]:
        res = subprocess.run(
            [PY_COMP, __file__, "--child-model", mkey, "--ks", args.ks, "--gen-tokens", str(args.gen_tokens), "--prompt-set", args.prompt_set],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        mres = json.loads(res.stdout)
        with tempfile.TemporaryDirectory(prefix=f"lw-binade-cache-{mkey}-") as td:
            cdir = Path(td)
            _encode_binade_cache(mkey, cdir)
            mres["standalone_footprint"] = {
                "binade_r4": _measure_standalone_footprint(mkey, "binade_r4", 3, cdir),
                "binade_r4_self_draft_k3": _measure_standalone_footprint(mkey, "binade_r4_self_draft", 3, cdir),
            }
        out["models"][mkey] = mres
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
