#!/usr/bin/env python3
"""§8 Hardest Known Failure Reproducer (Deterministic Offline CLI, ~15s).

Reproduces 4 verified hard failures / hardware traps on Apple Silicon M5 Max
(`mlx==0.33.0`, `HF_HUB_OFFLINE=1`, `0 B` downloaded):
  1. Contract-B Ziv Early Certification (`0.00%` rows skipped, `sqrt(K)` wall)
     on real `Qwen2.5-0.5B` (or `7B` shard) `lm_head` BF16 weights.
  2. `direct-nax` / NAX `M`-dependent prefill reduction-order divergence
     (`pad16 != 0`, `m1 != 0`, `m2 != 0`, while `n256 == 0` in pure stock MLX!).
  3. Pure stock MLX `0.33.0` causal `SDPA(l=6) != SDPA(l=1)` greedy divergence
     on `Qwen2.5-7B-Instruct` `prose` (step 14 flip in pure BF16!).
  4. MLX `0.33.0` Metal `argmax` subnormal FTZ flush (`[0.0, +subnormal] -> 0`!).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

CLI_DIR = Path(__file__).resolve().parent
EXEC_DIR = CLI_DIR.parent / "exec"
REPO_ROOT = CLI_DIR.parents[3]
PROMPTS_JSON = REPO_ROOT / "lab/living_weights/prism_spec/prompts_tokenized.json"
for _p in (EXEC_DIR, REPO_ROOT / "lab/living_weights/metal"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hf_loader import forward_hf_mlx, load_hf_model_mlx  # noqa: E402
from living_llm import MODEL_SPECS  # noqa: E402


def repro_metal_ftz_argmax() -> dict:
    """Subnormal positive FP32/BF16 value flushes to zero inside MLX 0.33.0 Metal argmax!"""
    sub_u32 = mx.array([0x00000000, 0x0000007F], dtype=mx.uint32)
    x = sub_u32.view(mx.float32)
    gt_cpu = int(np.argmax(np.array(x)))
    got_gpu = int(mx.argmax(x).item())
    return {
        "name": "metal_ftz_argmax",
        "values_hex": ["0x00000000", "0x0000007f"],
        "cpu_argmax": gt_cpu,
        "mlx_metal_argmax": got_gpu,
        "reproduced": (gt_cpu == 1 and got_gpu == 0),
    }


def repro_ziv_contract_b_wall() -> dict:
    """On real `Qwen2.5-0.5B` lm_head + INT6_g32_e8m0 coarse, prove 0.00% rows certify exact BF16."""
    p05, _ = MODEL_SPECS["qwen"]
    sd = mx.load(str(p05))
    w = sd["model.embed_tokens.weight"]; mx.eval(w); del sd
    u = np.array(w.view(mx.uint16), dtype=np.uint16)
    v, k = u.shape
    ng = k // 32
    ug = u.reshape(v, ng, 32)
    exp = ((ug >> 7) & 0xFF).astype(np.int32)
    eb = np.clip(np.max(exp, axis=2, keepdims=True) - 4, 4, 249)
    sc = np.ldexp(np.ones(1, dtype=np.float64), eb - 127).astype(np.float32)
    wf = (ug.astype(np.uint32) << 16).view(np.float32)
    q = np.clip(np.floor(np.abs(wf) / sc + 0.5), 0, 31)
    wh = np.where((ug >> 15) != 0, -1.0, 1.0) * q * sc
    res = (wf - wh).reshape(v, k).astype(np.float64)
    rn2 = np.sqrt(np.sum(res * res, axis=1))
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=(k,)).astype(np.float64)
    yhat = (wh.reshape(v, k).astype(np.float64) @ x)
    # Ziv early BF16 rounding check requires: distance from |yhat| to nearest BF16 midpoint > rn2 * ||x||_2!
    xn2 = float(np.linalg.norm(x))
    rad = rn2 * xn2
    # Compute distance to nearest BF16 tie midpoint (0.5 ULP of yhat in BF16!)
    yf32 = np.abs(yhat).astype(np.float32)
    y_exp = ((yf32.view(np.uint32) >> 23) & 0xFF).astype(np.int32) - 127
    ulp = np.ldexp(1.0, np.maximum(y_exp, -126) - 7)
    y_bf = ((yf32.view(np.uint32) + 0x7FFF) & 0xFFFF0000).view(np.float32).astype(np.float64)
    dist_to_mid = np.maximum(0.0, 0.5 * ulp - np.abs(np.abs(yhat) - y_bf))
    certified = int(np.sum(dist_to_mid > rad))
    return {
        "name": "contract_b_ziv_wall",
        "model": "qwen2.5-0.5b_lm_head", "shape": [v, k],
        "rows_certified_exact_bf16": certified,
        "certified_pct": round(certified / v * 100.0, 4),
        "median_rad_over_half_ulp": round(float(np.median(rad / (0.5 * ulp + 1e-30))), 2),
        "reproduced": (certified == 0),
    }


def repro_mlx_m_dependent_nax() -> dict:
    """Pure stock MLX 0.33.0 BF16 matmul changes rounding between M=14, pad-to-16, M=2, M=1!"""
    q7 = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors"
    sd = mx.load(str(q7))
    wg = sd["model.layers.0.mlp.gate_proj.weight"]; mx.eval(wg); del sd
    x = (mx.random.normal((14, wg.shape[1]), key=mx.random.key(1)) * 0.25).astype(mx.bfloat16); mx.eval(x)
    ref = mx.matmul(x, wg.T); mx.eval(ref)
    xp = mx.concatenate([x, mx.zeros((2, wg.shape[1]), dtype=mx.bfloat16)], axis=0)
    d_pad16 = int(mx.sum(mx.matmul(xp, wg.T)[:14].view(mx.uint16) != ref.view(mx.uint16)).item())
    d_m1 = int(mx.sum(mx.matmul(x[:1], wg.T).view(mx.uint16) != ref[:1].view(mx.uint16)).item())
    d_m2 = int(mx.sum(mx.matmul(x[:2], wg.T).view(mx.uint16) != ref[:2].view(mx.uint16)).item())
    d_n256 = int(mx.sum(mx.matmul(x, wg[:256].T).view(mx.uint16) != ref[:, :256].view(mx.uint16)).item())
    return {
        "name": "mlx_nax_m_dependent_order",
        "tensor": "qwen7b.L0.gate_proj [18944,3584]",
        "diffs_pad16_vs_m14": d_pad16,
        "diffs_m1_vs_m14": d_m1,
        "diffs_m2_vs_m14": d_m2,
        "diffs_n256_vs_full": d_n256,
        "reproduced": (d_pad16 > 0 and d_m1 > 0 and d_n256 == 0),
    }


def repro_mlx_sdpa_l6_vs_l1() -> dict:
    """Pure stock MLX 0.33.0 BF16 causal SDPA(l=6) diverges from sequential SDPA(l=1) on prose!"""
    p7, _ = MODEL_SPECS["qwen7b"]
    m, cfg, _ = load_hf_model_mlx(p7)
    ids = json.loads(PROMPTS_JSON.read_text())["qwen7b"]["prose"]
    lg, kv0 = forward_hf_mlx(mx.array([ids], dtype=mx.uint32), m, cfg)
    tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq = [tok]; kv = kv0
    for st in range(16):
        lg, kv = forward_hf_mlx(mx.array([[tok]], dtype=mx.uint32), m, cfg, kv, len(ids) + st)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq.append(tok)
    kv_t = kv0
    for st in range(10):
        _, kv_t = forward_hf_mlx(mx.array([[seq[st]]], dtype=mx.uint32), m, cfg, kv_t, len(ids) + st)
    lg6, _ = forward_hf_mlx(mx.array([seq[10:16]], dtype=mx.uint32), m, cfg, kv_t, len(ids) + 10)
    t6 = [int(v) for v in mx.argmax(lg6[0], axis=-1).tolist()]
    t_seq = seq[11:17]
    return {
        "name": "mlx_causal_sdpa_l6_vs_l1",
        "model": "qwen7b", "prompt": "prose", "window": "steps_11_to_16",
        "seq_m1_tokens": t_seq,
        "batched_m6_tokens": t6,
        "reproduced": (t6 != t_seq),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce Prism's 4 hardest verified failure modes offline")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    t0 = time.perf_counter()
    print("=== REPRODUCE HARDEST FAILURES (HF_HUB_OFFLINE=1, mlx==0.33.0) ===")
    checks = [repro_metal_ftz_argmax(), repro_ziv_contract_b_wall(), repro_mlx_m_dependent_nax(), repro_mlx_sdpa_l6_vs_l1()]
    for c in checks:
        print(f"  [{'REPRO' if c['reproduced'] else 'MISS '}] {c['name']}: {json.dumps(c)}")
    res = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_reproduced": all(c["reproduced"] for c in checks),
        "checks": checks,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))
        print(f"Saved -> {args.out_json}")
    sys.exit(0 if res["all_reproduced"] else 1)


if __name__ == "__main__":
    main()
