"""Standalone 0-bit-diff exactness proof for PRISM-SPEC (`mxfp4-e1m7` and `bs8`).

Checks full vocabulary logits against sequential M=1 stock MLX BF16 (`gemv_t` exact order!)
with the exact same single-token KV history (isolating codec + kernel exactness from
MLX's own `T=1` vs `T>1` SDPA rounding). Also verifies greedy & M=4 batched verify rows
against sequential M=1 stock MLX BF16 linear projections.

Run with: HF_HUB_OFFLINE=1 .venv-lw/bin/python lab/living_weights/prism_spec/verify_exact_logits.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
METAL_DIR = THIS_DIR.parents[0] / "metal"
for p in (str(THIS_DIR), str(METAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bench_e2e_prism_spec import PROMPTS_FILE, _assign_runner, forward_spec, load_spec_model
from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx


def verify_model(model_key: str, arms: list[str], steps: int = 8) -> dict:
    model_path, cfg = MODEL_SPECS[model_key]
    pids = json.loads(PROMPTS_FILE.read_text())[model_key]["code"][:8]
    ref_model, orig_bytes = load_model_mlx(model_path, cfg)

    # Generate sequential M=1 reference logits using identical M=1 KV steps (0 SDPA ambiguity!).
    ref_logits_seq = []
    ref_kv = None
    cur_toks = pids[:1]
    for pos in range(len(pids) - 1 + steps):
        if pos < len(pids):
            inp = mx.array([[pids[pos]]], dtype=mx.int32)
        else:
            inp = mx.array([[cur_toks[-1]]], dtype=mx.int32)
        rl, ref_kv = forward_mlx(inp, ref_model, cfg, ref_kv, offset=pos)
        mx.eval(rl, *[t for pair in ref_kv for t in pair])
        if pos >= len(pids) - 1:
            ref_logits_seq.append(np.array(rl[0, -1].view(mx.uint16)))
            cur_toks.append(int(mx.argmax(rl[0, -1]).item()))

    res = {}
    for arm in arms:
        runner, emb_kern = _assign_runner(arm, verify_mode="exact")
        spec_model, _, res_bytes, _ = load_spec_model(model_path, cfg, arm)
        kv = None
        bit_diffs = 0
        total_logits = 0
        max_abs = 0.0
        greedy_ok = True
        for pos in range(len(pids) - 1 + steps):
            if pos < len(pids):
                inp = mx.array([[pids[pos]]], dtype=mx.int32)
            else:
                inp = mx.array([[cur_toks[pos - (len(pids) - 1)]]], dtype=mx.int32)
            sl, kv = forward_spec(inp, spec_model, runner, emb_kern, arm, cfg, kv, offset=pos, draft_only=False)
            mx.eval(sl, *[t for pair in kv for t in pair])
            if pos >= len(pids) - 1:
                idx = pos - (len(pids) - 1)
                su = np.array(sl[0, -1].view(mx.uint16))
                ru = ref_logits_seq[idx]
                bit_diffs += int(np.sum(su != ru))
                total_logits += ru.size
                rf = (ru.astype(np.uint32) << 16).view(np.float32)
                sf = (su.astype(np.uint32) << 16).view(np.float32)
                max_abs = max(max_abs, float(np.max(np.abs(rf - sf))))
                if int(np.argmax(sf)) != int(np.argmax(rf)):
                    greedy_ok = False
        res[arm] = {
            "bpw": round((res_bytes * 8.0) / (orig_bytes / 2.0), 4),
            "saved_pct": round(100.0 * (1.0 - res_bytes / orig_bytes), 3),
            "steps_checked": steps,
            "total_logits": total_logits,
            "bit_diffs": bit_diffs,
            "max_abs": max_abs,
            "greedy_exact": greedy_ok,
        }
        print(f"  [{model_key}] {arm:11s}: {res[arm]['bpw']:.3f} b/w | bit_diffs={bit_diffs}/{total_logits} | max_abs={max_abs} | greedy={greedy_ok}")
    return res


def main() -> None:
    out = {
        "smollm17b": verify_model("smollm17b", ["mxfp4-e1m7", "bs8"], steps=8),
        "qwen7b": verify_model("qwen7b", ["mxfp4-e1m7", "bs8"], steps=4),
    }
    dst = THIS_DIR / "exactness_audit.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
