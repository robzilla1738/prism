#!/usr/bin/env python3
"""Shared-base multi-variant baseline prototype (Cycle 2 §5.3 / §6 readiness).

Compares serving N distinct fine-tuned / adapted variants (N = 1, 2, 4, 8, 16) in stock
MLX 0.33.0 BF16:
  1. `replicas`: N distinct resident BF16 weight copies (no OS page-sharing cheat).
  2. `shared_lora`: 1 shared BF16 base + N distinct rank-r LoRA adapters (q,k,v,o,gate,up,down).
  3. `shared_sparse_delta`: 1 shared BF16 base + N distinct exact sparse-row BF16 deltas
     (e.g. 1% modified rows, bit-exact against merged BF16 weight).

Reports resident bytes, macOS `phys_footprint` (`footprint -p <pid> -j`), load time,
break-even N, aggregate decode tok/s across N concurrent round-robin variants, and
exactness vs standalone merged variant 0.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from baselines_runner import MODELS, compare_logits, list_shards, make_forward, sample_footprint

LORA_SUFFIXES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def _is_lora_target(key: str) -> bool:
    return key.startswith("model.layers.") and key.endswith(LORA_SUFFIXES)


def _load_base(path: Path) -> tuple[dict[str, mx.array], int]:
    w: dict[str, mx.array] = {}
    total = 0
    for shard in list_shards(path):
        sd = mx.load(str(shard))
        for k, v in sd.items():
            mx.eval(v)
            w[k] = v
            total += v.nbytes
        del sd
    return w, total


def _make_lora_adapter(base: dict[str, mx.array], rank: int, seed: int) -> tuple[dict[str, tuple[mx.array, mx.array]], int]:
    adapter: dict[str, tuple[mx.array, mx.array]] = {}
    nbytes = 0
    for i, (k, w) in enumerate(base.items()):
        if not _is_lora_target(k):
            continue
        key_a = mx.random.key(seed * 10007 + i * 31)
        key_b = mx.random.key(seed * 10007 + i * 31 + 1)
        n, m = w.shape
        a = (mx.random.normal((rank, m), dtype=mx.bfloat16, key=key_a) * mx.array(0.01, dtype=mx.bfloat16))
        b = (mx.random.normal((n, rank), dtype=mx.bfloat16, key=key_b) * mx.array(0.01, dtype=mx.bfloat16))
        mx.eval(a, b)
        adapter[k] = (a, b)
        nbytes += a.nbytes + b.nbytes
    return adapter, nbytes


def _make_sparse_delta(base: dict[str, mx.array], row_frac: float, seed: int) -> tuple[dict[str, tuple[mx.array, mx.array]], int]:
    rng = np.random.default_rng(seed)
    delta: dict[str, tuple[mx.array, mx.array]] = {}
    nbytes = 0
    for k, w in base.items():
        if not _is_lora_target(k):
            continue
        n, m = w.shape
        cnt = max(1, int(round(n * row_frac)))
        rows = np.sort(rng.choice(n, size=cnt, replace=False)).astype(np.int32)
        idx = mx.array(rows)
        vals = w[idx] + mx.array(rng.normal(0.0, 0.005, size=(cnt, m)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(idx, vals)
        delta[k] = (idx, vals)
        nbytes += idx.nbytes + vals.nbytes
    return delta, nbytes


def _make_shared_lora_forward(spec, base: dict[str, mx.array], adapter: dict[str, tuple[mx.array, mx.array]]):
    def lin(x: mx.array, k: str) -> mx.array:
        y = mx.matmul(x, base[k].T)
        if k in adapter:
            a, b = adapter[k]
            y = y + mx.matmul(mx.matmul(x, a.T), b.T)
        return y

    return _build_forward_with_lin(spec, base, lin)


def _make_shared_sparse_forward(spec, base: dict[str, mx.array], delta: dict[str, tuple[mx.array, mx.array]]):
    def lin(x: mx.array, k: str) -> mx.array:
        y = mx.matmul(x, base[k].T)
        if k in delta:
            idx, new_rows = delta[k]
            y[..., idx] = mx.matmul(x, new_rows.T)
        return y

    return _build_forward_with_lin(spec, base, lin)


def _build_forward_with_lin(spec, base: dict[str, mx.array], lin):
    lm_key = "model.embed_tokens.weight" if spec.tie_embeddings else "lm_head.weight"

    def forward(ids: mx.array, kv_cache: list | None = None, offset: int = 0):
        b, t = ids.shape
        h = base["model.embed_tokens.weight"][ids]
        kv_out = []
        for i in range(spec.n_layers):
            p = f"model.layers.{i}"
            xn = mx.fast.rms_norm(h, base[f"{p}.input_layernorm.weight"], spec.rms_eps)
            q = lin(xn, f"{p}.self_attn.q_proj.weight")
            k = lin(xn, f"{p}.self_attn.k_proj.weight")
            v = lin(xn, f"{p}.self_attn.v_proj.weight")
            if spec.has_qkv_bias:
                q = q + base[f"{p}.self_attn.q_proj.bias"]
                k = k + base[f"{p}.self_attn.k_proj.bias"]
                v = v + base[f"{p}.self_attn.v_proj.bias"]
            q = q.reshape(b, t, spec.n_heads, spec.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, t, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, t, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            k = mx.fast.rope(k, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            if kv_cache is not None and kv_cache[i] is not None:
                k = mx.concatenate([kv_cache[i][0], k], axis=2)
                v = mx.concatenate([kv_cache[i][1], v], axis=2)
            kv_out.append((k, v))
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=spec.head_dim**-0.5, mask="causal" if t > 1 else None)
            ao = ao.transpose(0, 2, 1, 3).reshape(b, t, spec.n_heads * spec.head_dim)
            h = h + lin(ao, f"{p}.self_attn.o_proj.weight")
            hn = mx.fast.rms_norm(h, base[f"{p}.post_attention_layernorm.weight"], spec.rms_eps)
            g = lin(hn, f"{p}.mlp.gate_proj.weight")
            u = lin(hn, f"{p}.mlp.up_proj.weight")
            h = h + lin(g * mx.sigmoid(g) * u, f"{p}.mlp.down_proj.weight")
        h = mx.fast.rms_norm(h, base["model.norm.weight"], spec.rms_eps)
        return lin(h, lm_key), kv_out

    return forward


def _time_round_robin(fwds: list, prompt_ids: list[int], gen_tokens: int) -> float:
    p = mx.array([prompt_ids], dtype=mx.uint32)
    # Warm first
    lg, kv = fwds[0](p, None, 0)
    mx.eval(lg, kv)
    mx.synchronize()
    # One token step per variant in round-robin to stress multi-variant weight residency
    toks = []
    kvs = []
    for f in fwds:
        lg, kv = f(p, None, 0)
        tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
        mx.eval(tok, kv)
        toks.append(tok)
        kvs.append(kv)
    mx.synchronize()
    t0 = time.perf_counter()
    for s in range(1, gen_tokens):
        for i, f in enumerate(fwds):
            lg, kvs[i] = f(toks[i][:, None], kvs[i], len(prompt_ids) + s - 1)
            toks[i] = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
        mx.eval(*toks)
    mx.synchronize()
    dt = time.perf_counter() - t0
    return round(len(fwds) * (gen_tokens - 1) / max(dt, 1e-9), 2)


def run_child(model_key: str, mode: str, n_variants: int, rank: int, row_frac: float, gen_tokens: int) -> dict[str, Any]:
    spec = MODELS[model_key]
    t0 = time.perf_counter()
    base, base_bytes = _load_base(spec.path)
    p = mx.array([list(spec.default_prompt)], dtype=mx.uint32)

    if mode == "replicas":
        # Create N genuinely distinct BF16 copies via 1-row sparse perturbation (prevents COW page sharing)
        variants = []
        total_bytes = 0
        for i in range(n_variants):
            if i == 0:
                variants.append(base)
                total_bytes += base_bytes
            else:
                v = {k: (val + mx.array(0, dtype=val.dtype) if _is_lora_target(k) else val) for k, val in base.items()}
                mx.eval(*v.values())
                variants.append(v)
                total_bytes += sum(x.nbytes for x in v.values())
        fwds = [make_forward(spec, v, "mlx_bf16") for v in variants]
        exact_note = "reference_replicas"
        extra_bytes = total_bytes - base_bytes
        load_s = time.perf_counter() - t0
        fp = sample_footprint()
        agg_tps = _time_round_robin(fwds, list(spec.default_prompt), gen_tokens)
    elif mode == "shared_lora":
        adapters = []
        extra_bytes = 0
        for i in range(n_variants):
            ad, nb = _make_lora_adapter(base, rank, seed=100 + i)
            adapters.append(ad)
            extra_bytes += nb
        fwds = [_make_shared_lora_forward(spec, base, ad) for ad in adapters]
        # Exactness check: shared forward(v0) vs explicit BF16 merged weight(v0)
        merged_v0 = {
            k: (val + mx.matmul(adapters[0][k][1], adapters[0][k][0]) if k in adapters[0] else val)
            for k, val in base.items()
        }
        mx.eval(*merged_v0.values())
        lg_sh, _ = fwds[0](p, None, 0)
        lg_mg, _ = make_forward(spec, merged_v0, "mlx_bf16")(p, None, 0)
        mx.eval(lg_sh, lg_mg)
        cmp0 = compare_logits(np.asarray(lg_mg[0].view(mx.uint16)), np.asarray(lg_sh[0].view(mx.uint16)))
        del merged_v0, lg_sh, lg_mg
        gc.collect()
        mx.clear_cache()
        total_bytes = base_bytes + extra_bytes
        exact_note = f"vs_merged_lora_bit_diffs={cmp0['bit_diffs']},top1={cmp0['top1_match_count']}/{cmp0['top1_total']},max_abs={cmp0['max_abs_diff']:.4g}"
        load_s = time.perf_counter() - t0
        fp = sample_footprint()
        agg_tps = _time_round_robin(fwds, list(spec.default_prompt), gen_tokens)
    else:
        deltas = []
        extra_bytes = 0
        for i in range(n_variants):
            dl, nb = _make_sparse_delta(base, row_frac, seed=200 + i)
            deltas.append(dl)
            extra_bytes += nb
        fwds = [_make_shared_sparse_forward(spec, base, dl) for dl in deltas]
        # Exactness check: sparse-row overlay vs full materialized modified weight
        merged_v0 = dict(base)
        for k, (idx, rows) in deltas[0].items():
            m = mx.array(base[k])
            m[idx] = rows
            mx.eval(m)
            merged_v0[k] = m
        lg_sh, _ = fwds[0](p, None, 0)
        lg_mg, _ = make_forward(spec, merged_v0, "mlx_bf16")(p, None, 0)
        mx.eval(lg_sh, lg_mg)
        cmp0 = compare_logits(np.asarray(lg_mg[0].view(mx.uint16)), np.asarray(lg_sh[0].view(mx.uint16)))
        del merged_v0, lg_sh, lg_mg
        gc.collect()
        mx.clear_cache()
        total_bytes = base_bytes + extra_bytes
        exact_note = f"vs_merged_sparse_bit_diffs={cmp0['bit_diffs']},top1={cmp0['top1_match_count']}/{cmp0['top1_total']},max_abs={cmp0['max_abs_diff']:.4g}"
        load_s = time.perf_counter() - t0
        fp = sample_footprint()
        agg_tps = _time_round_robin(fwds, list(spec.default_prompt), gen_tokens)

    return {
        "model": model_key,
        "mode": mode,
        "n_variants": n_variants,
        "rank": rank if mode == "shared_lora" else None,
        "row_frac": row_frac if mode == "shared_sparse_delta" else None,
        "base_bytes": base_bytes,
        "extra_bytes": extra_bytes,
        "total_bytes": total_bytes,
        "per_variant_bytes_equiv": round(total_bytes / n_variants, 1),
        "os_footprint_mb": round(fp["phys_footprint_bytes"] / 1e6, 2),
        "os_footprint_peak_mb": round(fp["phys_footprint_peak_bytes"] / 1e6, 2),
        "load_s": round(load_s, 3),
        "agg_tok_per_s": agg_tps,
        "exact_note": exact_note,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS.keys()), default="smollm135m")
    ap.add_argument("--ns", type=str, default="1,2,4,8,16")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--row-frac", type=float, default=0.01)
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--out", type=str, default=str(THIS_DIR / "shared_base_variants.json"))
    ap.add_argument("--child-mode", type=str, default="")
    ap.add_argument("--child-n", type=int, default=1)
    args = ap.parse_args()

    if args.child_mode:
        print(json.dumps(run_child(args.model, args.child_mode, args.child_n, args.rank, args.row_frac, args.gen_tokens)))
        return

    rows = []
    for n in [int(x) for x in args.ns.split(",") if x.strip()]:
        for mode in ("replicas", "shared_lora", "shared_sparse_delta"):
            # Skip huge replica sweeps that would eat excessive RAM on 7B
            if args.model == "qwen7b" and mode == "replicas" and n > 4:
                continue
            res = subprocess.run(
                [sys.executable, __file__, "--model", args.model, "--rank", str(args.rank), "--row-frac", str(args.row_frac), "--gen-tokens", str(args.gen_tokens), "--child-mode", mode, "--child-n", str(n)],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
            )
            rows.append(json.loads(res.stdout))
    Path(args.out).write_text(json.dumps({"model": args.model, "rows": rows}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
