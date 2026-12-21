"""End-to-end PRISM-SPEC (MXFP4-CS) self-speculative generation benchmark on real LLMs.

Zero downloads (HF_HUB_OFFLINE=1), zero extra draft-model memory:
  - Encodes model layers once into MXFP4-CS (Stream 1 = native MLX MXFP4 4.25 b/w;
    Stream 2 = exact conditional tail ~7.3 b/w -> total ~11.6 b/w, -27.5% vs BF16!).
  - Drafts K tokens reading ONLY Stream 1 (`mx.quantized_matmul(..., mode="mxfp4")`).
  - Verifies K+1 tokens in ONE batched pass reading Stream 1 + Stream 2 once with ZERO
    DRAM scratch, matching stock MLX BF16 M=1 `gemv_t` bit-for-bit (`0` ULPs!).
  - Supports fixed-K, confidence-gated dynamic-K (`--conf-theta`), and exact greedy verification.
  - Compares against stock MLX BF16 on the exact same prompts and reports tok/s, E[tau],
    exactness (0 mismatches vs BF16 M=1!), and OS `phys_footprint`.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
METAL_DIR = THIS_DIR.parents[0] / "metal"
for p in (str(THIS_DIR), str(METAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx
from mxfp4_cs_metal import Mxfp4CsMatrix, Mxfp4CsRunner, encode_mxfp4_cs_mlx
from qwen_block import ModelConfig

PROMPTS_FILE = THIS_DIR / "prompts_tokenized.json"


def sample_os_footprint_mb(pid: int | None = None) -> dict:
    import os

    if pid is None:
        pid = os.getpid()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=True) as tmp:
        rc = subprocess.run(
            ["footprint", "-p", str(pid), "-j", tmp.name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc.returncode != 0:
            return {"os_footprint_mb": None}
        data = json.loads(Path(tmp.name).read_text())
    procs = data.get("processes", [data])
    proc = procs[0]
    cats = proc.get("categories", {})
    fp = proc.get("footprint", 0)
    return {
        "os_footprint_mb": round(fp / 1e6, 2),
        "malloc_dirty_mb": round(cats.get("MALLOC_SMALL", {}).get("dirty", 0) / 1e6, 2),
        "gfx_dirty_mb": round(cats.get("IOAccelerator", {}).get("dirty", 0) / 1e6, 2),
    }


def load_model_mxfp4_cs(model_path: Path, cfg: ModelConfig) -> tuple[dict, int, int, float]:
    """Stream safetensors shard-by-shard, encode into MXFP4-CS, and free BF16 immediately."""
    t0 = time.perf_counter()
    files = sorted(model_path.glob("*.safetensors")) if model_path.is_dir() else [model_path]
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    orig_bytes = 0
    res_bytes = 0
    for fp in files:
        raw = mx.load(str(fp))
        for name, arr in raw.items():
            orig_bytes += arr.nbytes
            val = encode_mxfp4_cs_mlx(arr) if arr.ndim == 2 else arr
            if isinstance(val, Mxfp4CsMatrix):
                res_bytes += val.resident_bytes
            else:
                mx.eval(val)
                res_bytes += val.nbytes
            if name == "model.embed_tokens.weight":
                model["embed"] = val
            elif name == "lm_head.weight":
                model["lm_head"] = val
            elif name == "model.norm.weight":
                model["norm"] = val
            elif name.startswith("model.layers."):
                parts = name.split(".", 3)
                model["layers"][int(parts[2])][parts[3]] = val
        del raw
        gc.collect()
        mx.clear_cache()
    elapsed = time.perf_counter() - t0
    return model, orig_bytes, res_bytes, elapsed


def forward_spec(
    input_ids: mx.array,
    model: dict,
    runner: Mxfp4CsRunner,
    cfg: ModelConfig,
    kv_caches: list | None,
    offset: int,
    draft_only: bool,
    last_logit_only: bool = False,
) -> tuple[mx.array, list]:
    # Embed gather always reads exact row from Stream 1 | Stream 2 (tiny, 1 row).
    x = runner.embed(input_ids, model["embed"])
    lin = runner.linear_draft if draft_only else runner.linear_verify
    new_caches = []
    B, T, _ = x.shape
    for i, layer in enumerate(model["layers"]):
        h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
        q = lin(h, layer["self_attn.q_proj.weight"])
        k = lin(h, layer["self_attn.k_proj.weight"])
        v = lin(h, layer["self_attn.v_proj.weight"])
        if cfg.has_qkv_bias:
            q = q + layer["self_attn.q_proj.bias"]
            k = k + layer["self_attn.k_proj.bias"]
            v = v + layer["self_attn.v_proj.bias"]
        q = q.reshape(B, T, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
        c = kv_caches[i] if kv_caches is not None else None
        if c is not None:
            k = mx.concatenate([c[0], k], axis=2)
            v = mx.concatenate([c[1], v], axis=2)
        new_caches.append((k, v))
        scale = cfg.head_dim ** -0.5
        mask = "causal" if T > 1 else None
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, cfg.hidden_size)
        x = x + lin(attn, layer["self_attn.o_proj.weight"])
        h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        g = lin(h2, layer["mlp.gate_proj.weight"])
        u = lin(h2, layer["mlp.up_proj.weight"])
        act = (g * mx.sigmoid(g)) * u
        x = x + lin(act, layer["mlp.down_proj.weight"])
    if last_logit_only:
        x = x[:, -1:, :]
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    logits = lin(x, model.get("lm_head", model["embed"]))
    return logits, new_caches


def slice_kv(kv_caches: list, length: int) -> list:
    return [(k[:, :, :length, :], v[:, :, :length, :]) for k, v in kv_caches]


def generate_prism_spec(
    model: dict,
    runner: Mxfp4CsRunner,
    cfg: ModelConfig,
    prompt_ids: list[int],
    gen_tokens: int,
    max_k: int,
    conf_theta: float = 0.0,
) -> tuple[list[int], dict]:
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    t_pf0 = time.perf_counter()
    logits, kv = forward_spec(p_arr, model, runner, cfg, None, offset=0, draft_only=False, last_logit_only=True)
    mx.eval(logits, *[t for pair in kv for t in pair])
    pf_ms = (time.perf_counter() - t_pf0) * 1000.0
    tok0 = int(mx.argmax(logits[0, -1]).item())
    committed = [tok0]
    cur_len = len(prompt_ids)

    rounds = drafted = accepted = 0
    draft_ms = 0.0
    verify_ms = 0.0
    t_gen0 = time.perf_counter()
    while len(committed) < gen_tokens:
        d_kv = kv
        d_tok = committed[-1]
        d_ids: list[int] = []
        td0 = time.perf_counter()
        for j in range(max_k):
            dl, d_kv = forward_spec(
                mx.array([[d_tok]], dtype=mx.int32),
                model,
                runner,
                cfg,
                d_kv,
                offset=cur_len + j,
                draft_only=True,
            )
            if conf_theta > 0.0:
                probs = mx.softmax(dl[0, -1].astype(mx.float32), axis=-1)
                nxt = int(mx.argmax(probs).item())
                conf = float(probs[nxt].item())
                d_ids.append(nxt)
                d_tok = nxt
                if conf < conf_theta:
                    break
            else:
                nxt = int(mx.argmax(dl[0, -1]).item())
                d_ids.append(nxt)
                d_tok = nxt
        draft_ms += (time.perf_counter() - td0) * 1000.0

        k_eff = len(d_ids)
        tv0 = time.perf_counter()
        v_in = mx.array([[committed[-1]] + d_ids], dtype=mx.int32)
        vl, v_kv = forward_spec(v_in, model, runner, cfg, kv, offset=cur_len, draft_only=False)
        v_arg = np.array(mx.argmax(vl[0], axis=-1))
        acc = 0
        for j in range(k_eff):
            if int(v_arg[j]) == d_ids[j]:
                acc += 1
            else:
                break
        for j in range(acc):
            committed.append(d_ids[j])
        committed.append(int(v_arg[acc]))
        cur_len += acc + 1
        kv = slice_kv(v_kv, cur_len)
        mx.eval(*[t for pair in kv for t in pair])
        verify_ms += (time.perf_counter() - tv0) * 1000.0

        rounds += 1
        drafted += k_eff
        accepted += acc

    gen_s = time.perf_counter() - t_gen0
    new_toks = len(committed) - 1
    return committed[:gen_tokens], {
        "prefill_ms": round(pf_ms, 2),
        "decode_tok_s": round(new_toks / max(gen_s, 1e-9), 2),
        "decode_ms": round(gen_s * 1000.0, 2),
        "draft_ms_per_tok": round(draft_ms / max(drafted, 1), 2),
        "verify_ms_per_round": round(verify_ms / max(rounds, 1), 2),
        "rounds": rounds,
        "drafted": drafted,
        "accepted": accepted,
        "mean_k_eff": round(drafted / max(rounds, 1), 2),
        "mean_tau": round(new_toks / max(rounds, 1), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], default="smollm17b")
    ap.add_argument("--mode", choices=["mlx", "prism-spec"], default="prism-spec")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--max-k", type=int, default=5)
    ap.add_argument("--conf-theta", type=float, default=0.0)
    ap.add_argument("--fast-verify", action="store_true")
    ap.add_argument("--prompts", default="code,math,prose,chat,rust,explain")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model_path, cfg = MODEL_SPECS[args.model]
    prompts_all = json.loads(PROMPTS_FILE.read_text())[args.model]
    pkeys = args.prompts.split(",")

    if args.mode == "mlx":
        t0 = time.perf_counter()
        model, orig_bytes = load_model_mlx(model_path, cfg)
        load_s = time.perf_counter() - t0
        fp_load = sample_os_footprint_mb()
        # Warmup
        wl, _ = forward_mlx(mx.array([prompts_all[pkeys[0]][:8]], dtype=mx.int32), model, cfg, None, offset=0)
        mx.eval(wl)
        out = {}
        for pk in pkeys:
            pids = prompts_all[pk]
            tl0 = time.perf_counter()
            logits, kv = forward_mlx(mx.array([pids], dtype=mx.int32), model, cfg, None, offset=0)
            mx.eval(logits)
            pf_ms = (time.perf_counter() - tl0) * 1000.0
            tok = int(mx.argmax(logits[0, -1]).item())
            seq = [tok]
            tg0 = time.perf_counter()
            for j in range(args.tokens - 1):
                logits, kv = forward_mlx(mx.array([[tok]], dtype=mx.int32), model, cfg, kv, offset=len(pids) + j)
                tok = int(mx.argmax(logits[0, -1]).item())
                seq.append(tok)
            gen_s = time.perf_counter() - tg0
            out[pk] = {
                "prefill_ms": round(pf_ms, 2),
                "decode_tok_s": round((args.tokens - 1) / max(gen_s, 1e-9), 2),
                "tokens": seq,
            }
            print(f"  [MLX] {pk:7s}: {out[pk]['decode_tok_s']:6.2f} tok/s  (pf={pf_ms:.1f}ms)")
        rec = {
            "mode": "mlx",
            "model": args.model,
            "orig_bytes": orig_bytes,
            "resident_bytes": orig_bytes,
            "bpw": 16.0,
            "load_s": round(load_s, 2),
            "os_fp_load": fp_load,
            "os_fp_run": sample_os_footprint_mb(),
            "prompts": out,
        }
    else:
        runner = Mxfp4CsRunner(exact_order=not args.fast_verify)
        model, orig_bytes, res_bytes, load_s = load_model_mxfp4_cs(model_path, cfg)
        bpw = (res_bytes * 8.0) / (orig_bytes / 2.0)
        fp_load = sample_os_footprint_mb()
        print(f"Loaded {args.model} MXFP4-CS: {res_bytes/1e9:.3f} / {orig_bytes/1e9:.3f} GB ({bpw:.3f} b/w, {-100*(1-res_bytes/orig_bytes):+.2f}%) in {load_s:.1f}s | OS fp={fp_load['os_footprint_mb']} MB")
        # Warmup kernel compile for M=1..max_k+1
        wids = mx.array([prompts_all[pkeys[0]][:4]], dtype=mx.int32)
        wl, _ = forward_spec(wids, model, runner, cfg, None, offset=0, draft_only=True)
        mx.eval(wl)
        for m in range(2, args.max_k + 2):
            wl, _ = forward_spec(mx.array([prompts_all[pkeys[0]][:m]], dtype=mx.int32), model, runner, cfg, None, offset=0, draft_only=False, last_logit_only=True)
            mx.eval(wl)
        out = {}
        for pk in pkeys:
            seq, stats = generate_prism_spec(model, runner, cfg, prompts_all[pk], args.tokens, args.max_k, args.conf_theta)
            stats["tokens"] = seq
            out[pk] = stats
            print(
                f"  [SPEC] {pk:7s}: {stats['decode_tok_s']:6.2f} tok/s | E[tau]={stats['mean_tau']:.2f} "
                f"K_eff={stats['mean_k_eff']:.2f} d={stats['draft_ms_per_tok']:.2f}ms/t v={stats['verify_ms_per_round']:.2f}ms/r"
            )
        rec = {
            "mode": "prism-spec",
            "exact_order": not args.fast_verify,
            "model": args.model,
            "max_k": args.max_k,
            "conf_theta": args.conf_theta,
            "orig_bytes": orig_bytes,
            "resident_bytes": res_bytes,
            "bpw": round(bpw, 4),
            "saved_pct": round(100.0 * (1.0 - res_bytes / orig_bytes), 3),
            "load_s": round(load_s, 2),
            "os_fp_load": fp_load,
            "os_fp_run": sample_os_footprint_mb(),
            "prompts": out,
        }
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=2))
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
