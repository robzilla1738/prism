#!/usr/bin/env python3
"""Priority 5 — Long-context benchmark & OS memory audit (2K / 8K / 32K+ on 7B & 1.7B).

Slices `x[:, -1:, :]` before `lm_head` so long-context runs never materialize multi-GB
discarded prompt logits, and defaults to `--chunk-size 2048` so intermediate MLP activations
stay bounded (~232 MB on Qwen2.5-7B instead of ~3.7 GB at 32K).
Each `(arm, ctx_len)` runs in its own fresh OS subprocess with `footprint -j` and `vm_stat`.
"""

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

import mlx.core as mx
import numpy as np

METAL_DIR = Path(__file__).resolve().parent
if str(METAL_DIR) not in sys.path:
    sys.path.insert(0, str(METAL_DIR))

from gate4_capacity import compare_logits_np, read_footprint, read_vm_stat  # noqa: E402
from living_llm import MODEL_SPECS, load_model_mlx, load_model_plw  # noqa: E402
from qwen_block import ModelConfig, forward_block_mlx, forward_block_rex  # noqa: E402
from rex_core import RexKernelRunner  # noqa: E402

REPO_ROOT = METAL_DIR.parents[2]
DEFAULT_PLW = {
    ("qwen7b", "rex4"): REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4",
    ("qwen7b", "rex3"): REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex3",
    ("smollm17b", "rex4"): REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex4",
    ("smollm17b", "rex3"): REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex3",
}


def forward_last_logit(
    input_ids: mx.array,
    model: dict,
    cfg: ModelConfig,
    runner: RexKernelRunner | None,
    kv_caches: list | None = None,
    offset: int = 0,
) -> tuple[mx.array, list]:
    x = model["embed"][input_ids] if runner is None else runner.embed(input_ids, model["embed"])
    new_caches = []
    for i, layer in enumerate(model["layers"]):
        c = kv_caches[i] if kv_caches is not None else None
        if runner is None:
            x, nc = forward_block_mlx(x, layer, cfg, c, offset=offset)
        else:
            x, nc = forward_block_rex(x, layer, runner, cfg, c, offset=offset)
        new_caches.append(nc)
    x_last = mx.fast.rms_norm(x[:, -1:, :], model["norm"], cfg.rms_norm_eps)
    lm_head = model.get("lm_head", model["embed"])
    logits = mx.matmul(x_last, lm_head.T) if runner is None else runner.linear(x_last, lm_head)
    return logits, new_caches


def prefill_chunked(
    prompt_ids: list[int],
    chunk_size: int,
    model: dict,
    cfg: ModelConfig,
    runner: RexKernelRunner | None,
) -> tuple[mx.array, list]:
    """Prefill in bounded token chunks (0 = single unchunked pass), retiring each chunk's activations."""
    n = len(prompt_ids)
    if chunk_size <= 0 or n <= chunk_size:
        ids = mx.array([prompt_ids], dtype=mx.uint32)
        lg, kv = forward_last_logit(ids, model, cfg, runner, None, 0)
        mx.eval(lg, *[t for pair in kv for t in pair])
        return lg, kv
    kv = None
    lg = None
    for off in range(0, n, chunk_size):
        chunk = prompt_ids[off : min(off + chunk_size, n)]
        ids = mx.array([chunk], dtype=mx.uint32)
        x = model["embed"][ids] if runner is None else runner.embed(ids, model["embed"])
        new_kv = []
        for i, layer in enumerate(model["layers"]):
            c = kv[i] if kv is not None else None
            if runner is None:
                x, nc = forward_block_mlx(x, layer, cfg, c, offset=off)
            else:
                x, nc = forward_block_rex(x, layer, runner, cfg, c, offset=off)
            new_kv.append(nc)
        if off + len(chunk) >= n:
            x_last = mx.fast.rms_norm(x[:, -1:, :], model["norm"], cfg.rms_norm_eps)
            lm_head = model.get("lm_head", model["embed"])
            lg = mx.matmul(x_last, lm_head.T) if runner is None else runner.linear(x_last, lm_head)
            mx.eval(lg, *[t for pair in new_kv for t in pair])
        else:
            mx.eval(*[t for pair in new_kv for t in pair])
        kv = new_kv
        del x
    assert lg is not None and kv is not None
    return lg, kv


def run_one(args: argparse.Namespace) -> dict:
    mlx_dir, cfg = MODEL_SPECS[args.model]
    cap_bytes = int(args.cap_gib * (1024**3)) if args.cap_gib > 0 else None
    if cap_bytes is not None:
        mx.set_memory_limit(cap_bytes)
    vm0 = read_vm_stat()
    mx.reset_peak_memory()

    if args.arm == "mlx":
        model, orig_bytes = load_model_mlx(mlx_dir, cfg)
        mx.clear_cache()
        res_bytes = orig_bytes
        runner = None
    else:
        plw_dir = Path(args.plw_path) if args.plw_path else DEFAULT_PLW[(args.model, args.arm)]
        runner = RexKernelRunner(prefill_mode=args.prefill, exact_m1=True)
        model, orig_bytes, res_bytes = load_model_plw(plw_dir, cfg)
    mx.synchronize()
    fp_load = read_footprint()
    mx_active_load = int(mx.get_active_memory())

    # Warmup small prefill + 1 decode step to compile all kernels cleanly
    warm_ids = [(i * 131 + 17) % cfg.vocab_size for i in range(min(args.ctx, 128))]
    lg_w, kv_w = prefill_chunked(warm_ids, args.chunk_size, model, cfg, runner)
    tok_w = int(mx.argmax(lg_w[:, -1, :], axis=-1).item())
    lg_w1, _ = forward_last_logit(mx.array([[tok_w]], dtype=mx.uint32), model, cfg, runner, kv_w, len(warm_ids))
    mx.eval(lg_w1)
    del lg_w, kv_w, lg_w1
    mx.clear_cache()

    prompt_ids = [(i * 131 + 17) % cfg.vocab_size for i in range(args.ctx)]
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    lg, kv = prefill_chunked(prompt_ids, args.chunk_size, model, cfg, runner)
    mx.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    fp_prefill = read_footprint()
    mx_active_pf = int(mx.get_active_memory())
    first_u16 = np.array(lg[0, 0].view(mx.uint16), dtype=np.uint16)

    next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    gen_ids = [next_tok]
    t1 = time.perf_counter()
    for step in range(args.gen_tokens - 1):
        lg, kv = forward_last_logit(mx.array([[next_tok]], dtype=mx.uint32), model, cfg, runner, kv, args.ctx + step)
        next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        gen_ids.append(next_tok)
    mx.synchronize()
    decode_ms = (time.perf_counter() - t1) * 1000.0
    fp_decode = read_footprint()
    mx_peak_run = int(mx.get_peak_memory())
    vm1 = read_vm_stat()

    kv_analytical = 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * (args.ctx + args.gen_tokens - 1) * 2
    res = {
        "model": args.model,
        "arm": args.arm,
        "prefill_mode": args.prefill,
        "ctx_len": args.ctx,
        "chunk_size": args.chunk_size,
        "gen_tokens": args.gen_tokens,
        "mlx_version": mx.__version__,
        "loadavg_1m_5m_15m": list(os.getloadavg()),
        "cap_gib": args.cap_gib,
        "orig_weight_bytes": orig_bytes,
        "resident_weight_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "kv_analytical_bytes": kv_analytical,
        "mlx_active_load_bytes": mx_active_load,
        "mlx_active_after_prefill_bytes": mx_active_pf,
        "mlx_kv_delta_bytes": mx_active_pf - mx_active_load,
        "mlx_peak_run_bytes": mx_peak_run,
        "os_footprint_load_bytes": fp_load["phys_footprint_bytes"],
        "os_footprint_prefill_bytes": fp_prefill["phys_footprint_bytes"],
        "os_footprint_decode_bytes": fp_decode["phys_footprint_bytes"],
        "os_footprint_peak_bytes": fp_decode["peak_footprint_bytes"],
        "fits_under_cap": (fp_decode["peak_footprint_bytes"] <= cap_bytes) if cap_bytes and fp_decode["peak_footprint_bytes"] else None,
        "vm_delta_total": {k: vm1[k] - vm0[k] for k in ("compressor_pages", "swapins", "swapouts", "pageouts")},
        "prefill_ms": prefill_ms,
        "prefill_tok_per_s": args.ctx / (prefill_ms / 1000.0),
        "decode_ms": decode_ms,
        "decode_tok_per_s": (args.gen_tokens - 1) / (decode_ms / 1000.0) if args.gen_tokens > 1 else 0.0,
        "gen_ids": gen_ids,
    }
    if args.save_ref:
        np.savez(args.save_ref, first_logit=first_u16, gen_ids=np.array(gen_ids, dtype=np.int32))
    if args.ref:
        ref = np.load(args.ref)
        cmp = compare_logits_np(ref["first_logit"][None, :], first_u16[None, :])
        cmp["gen_ids_match"] = gen_ids == ref["gen_ids"].tolist()
        res["last_logit_compare"] = cmp
    return res


def run_suite(args: argparse.Namespace) -> dict:
    ctxs = [int(c) for c in args.ctxs.split(",") if c.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    rows = []
    with tempfile.TemporaryDirectory(prefix="lw_longctx_") as td:
        for ctx in ctxs:
            ref_path = Path(td) / f"ref_{args.model}_{ctx}.npz"
            for arm in arms:
                out_p = Path(td) / f"{args.model}_{arm}_{ctx}.json"
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--model", args.model, "--arm", arm, "--ctx", str(ctx),
                    "--chunk-size", str(args.chunk_size), "--gen-tokens", str(args.gen_tokens),
                    "--prefill", args.prefill, "--cap-gib", str(args.cap_gib),
                    "--out", str(out_p),
                ]
                if arm == "mlx":
                    cmd.extend(["--save-ref", str(ref_path)])
                elif ref_path.exists():
                    cmd.extend(["--ref", str(ref_path)])
                p = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True)
                if p.returncode != 0:
                    raise RuntimeError(f"{args.model} {arm} ctx={ctx} failed ({p.returncode})")
                rows.append(json.loads(out_p.read_text()))
    return {"model": args.model, "prefill_mode": args.prefill, "chunk_size": args.chunk_size, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen7b", "smollm17b"], default="qwen7b")
    ap.add_argument("--arm", choices=["", "mlx", "rex4", "rex3"], default="")
    ap.add_argument("--arms", type=str, default="mlx,rex4,rex3")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--ctxs", type=str, default="2048,8192,32768")
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--prefill", choices=["layer-exact", "level-b-fused", "slab-exact"], default="layer-exact")
    ap.add_argument("--cap-gib", type=float, default=0.0)
    ap.add_argument("--plw-path", type=str, default="")
    ap.add_argument("--save-ref", type=str, default="")
    ap.add_argument("--ref", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    res = run_one(args) if args.arm else run_suite(args)
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    if not args.arm:
        print(txt)


if __name__ == "__main__":
    main()
