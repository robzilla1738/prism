"""Complete end-to-end request profiler for Prism Living Weights adaptive execution.

Measures exact theoretical DRAM bytes read/written AND cold-streaming MLX GPU wall time
per component across:
  - SmolLM2-135M (269 MB, 30L, tied vocab=49152, h=576)
  - Qwen2.5-0.5B (988 MB, 24L, tied vocab=151936, h=896)
  - SmolLM2-1.7B (3.42 GB, 24L, tied vocab=49152, h=2048)
  - Qwen2.5-7B   (15.23 GB, 28L, untied vocab=152064, h=3584)

Workloads:
  - prefill: M=14, M=128, M=2048 (batch=1)
  - decode:  batch=1 (ctx=128), batch=4 (ctx=128)

Computes Amdahl fraction f and 1/(1-f) theoretical upper bound for every stage
by both bytes AND measured GPU wall time. Reconciles component sums against
actual end-to-end forward_mlx timing.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

METAL_DIR = Path(__file__).resolve().parents[2] / "metal"
sys.path.insert(0, str(METAL_DIR))

from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx  # noqa: E402
from qwen_block import ModelConfig  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "request_profile.json"
SUMMARY_PATH = Path(__file__).resolve().parent / "request_profile_summary.md"


def bf16_bytes(shape: tuple[int, ...] | list[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n * 2


def analytic_bytes(cfg: ModelConfig, batch: int, seq_len: int, kv_ctx: int) -> dict[str, int]:
    """Exact minimum logical DRAM bytes (read + write) per component for 1 forward call."""
    b, m, h, ff, v, L = batch, seq_len, cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size, cfg.num_layers
    nh, nkv, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    q_dim, kv_dim = nh * hd, nkv * hd
    tot_kv = kv_ctx + m

    # Weight bytes + activation read/write bytes (BF16 = 2 bytes)
    embed_b = b * m * h * 2 * 2  # gathered rows (read) + output (write); deduped if repeated in practice
    q_w = L * q_dim * h * 2 + (L * q_dim * 2 if cfg.has_qkv_bias else 0)
    k_w = L * kv_dim * h * 2 + (L * kv_dim * 2 if cfg.has_qkv_bias else 0)
    v_w = L * kv_dim * h * 2 + (L * kv_dim * 2 if cfg.has_qkv_bias else 0)
    o_w = L * h * q_dim * 2
    gate_w = L * ff * h * 2
    up_w = L * ff * h * 2
    down_w = L * h * ff * 2
    lm_w = v * h * 2  # decode typically scores last token (or all m tokens in prefill)

    # Activation traffic (minimum logical read+write)
    q_act = L * (b * m * h + b * m * q_dim) * 2
    k_act = L * (b * m * h + b * m * kv_dim) * 2
    v_act = L * (b * m * h + b * m * kv_dim) * 2
    o_act = L * (b * m * q_dim + b * m * h) * 2
    gate_act = L * (b * m * h + b * m * ff) * 2
    up_act = L * (b * m * h + b * m * ff) * 2
    down_act = L * (b * m * ff + b * m * h) * 2
    lm_m = m  # forward_mlx computes logits for all m positions; decode has m=1
    lm_act = (b * lm_m * h + b * lm_m * v) * 2

    # KV cache read/write + SDPA IO
    kv_rw = L * 2 * b * tot_kv * kv_dim * 2 + L * 2 * b * m * kv_dim * 2
    sdpa_io = L * (b * m * q_dim + b * m * q_dim) * 2
    sdpa_kv = kv_rw + sdpa_io

    # Norms (2 per layer + final norm), RoPE (q+k), SiLU*up, residual adds
    norm_b = (2 * L + 1) * (2 * b * m * h + h) * 2
    rope_b = L * 2 * b * m * (q_dim + kv_dim) * 2
    silu_b = L * 3 * b * m * ff * 2
    resid_b = L * 2 * 3 * b * m * h * 2
    argmax_b = b * v * 2  # last-position argmax

    # Weight-only bytes (for clear comparison against total traffic)
    weight_only = {
        "embed": b * m * h * 2,
        "q_proj": q_w,
        "k_proj": k_w,
        "v_proj": v_w,
        "o_proj": o_w,
        "sdpa_kv": 0,
        "gate_proj": gate_w,
        "up_proj": up_w,
        "down_proj": down_w,
        "rmsnorm": (2 * L + 1) * h * 2,
        "rope": 0,
        "silu_mul": 0,
        "residual_add": 0,
        "lm_head": lm_w,
        "argmax": 0,
    }
    total_rw = {
        "embed": embed_b,
        "q_proj": q_w + q_act,
        "k_proj": k_w + k_act,
        "v_proj": v_w + v_act,
        "o_proj": o_w + o_act,
        "sdpa_kv": sdpa_kv,
        "gate_proj": gate_w + gate_act,
        "up_proj": up_w + up_act,
        "down_proj": down_w + down_act,
        "rmsnorm": norm_b,
        "rope": rope_b,
        "silu_mul": silu_b,
        "residual_add": resid_b,
        "lm_head": lm_w + lm_act,
        "argmax": argmax_b,
    }
    return {"weight_bytes": weight_only, "total_rw_bytes": total_rw}


def timed_op_ms(fn, reps: int, warmup: int = 2) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / reps


def timed_chain_ms(fn, reps: int, warmup: int = 2) -> float:
    """Evaluates all L layers in one command buffer per rep (minimal host sync overhead)."""
    for _ in range(warmup):
        outs = fn()
        mx.eval(*outs)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        outs = fn()
        mx.eval(*outs)
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / reps


def profile_model(model_key: str) -> dict:
    path, cfg = MODEL_SPECS[model_key]
    print(f"[profile] Loading {model_key} from {path} ...", flush=True)
    model, orig_bytes = load_model_mlx(path, cfg)
    layers = model["layers"]
    L = cfg.num_layers
    lm_w = model.get("lm_head", model["embed"])
    embed_w = model["embed"]
    final_norm = model["norm"]
    mx.eval(lm_w, embed_w, final_norm)
    mx.synchronize()

    # Workloads: (name, batch, seq_len, kv_ctx, reps, e2e_reps)
    workloads = [
        ("prefill_m14", 1, 14, 0, 5 if "7b" in model_key else 12, 5 if "7b" in model_key else 10),
        ("prefill_m128", 1, 128, 0, 4 if "7b" in model_key else 10, 4 if "7b" in model_key else 8),
        ("prefill_m2048", 1, 2048, 0, 2 if "7b" in model_key else 4, 2 if "7b" in model_key else 4),
        ("decode_b1_c128", 1, 1, 128, 6 if "7b" in model_key else 12, 6 if "7b" in model_key else 12),
        ("decode_b4_c128", 4, 1, 128, 5 if "7b" in model_key else 10, 5 if "7b" in model_key else 10),
    ]

    results = {
        "model_key": model_key,
        "name": cfg.name,
        "orig_weight_bytes": orig_bytes,
        "config": {
            "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers,
            "num_heads": cfg.num_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "intermediate_size": cfg.intermediate_size,
            "vocab_size": cfg.vocab_size,
            "tied_embeddings": cfg.tied_embeddings,
            "has_qkv_bias": cfg.has_qkv_bias,
        },
        "workloads": {},
    }

    for wname, b, m, kv_ctx, reps, e2e_reps in workloads:
        print(f"  -> {model_key} / {wname} (b={b}, m={m}, kv={kv_ctx})", flush=True)
        # Deterministic realistic BF16 inputs
        ids = mx.array([[(i * 131 + 17 + r * 7) % cfg.vocab_size for i in range(m)] for r in range(b)], dtype=mx.uint32)
        h = (mx.random.normal((b, m, cfg.hidden_size), key=mx.random.key(10)) * 0.5).astype(mx.bfloat16)
        attn_out = (mx.random.normal((b, m, cfg.num_heads * cfg.head_dim), key=mx.random.key(11)) * 0.5).astype(mx.bfloat16)
        mid = (mx.random.normal((b, m, cfg.intermediate_size), key=mx.random.key(12)) * 0.5).astype(mx.bfloat16)
        gate_x = (mx.random.normal((b, m, cfg.intermediate_size), key=mx.random.key(13)) * 0.5).astype(mx.bfloat16)
        up_x = (mx.random.normal((b, m, cfg.intermediate_size), key=mx.random.key(14)) * 0.5).astype(mx.bfloat16)
        q_raw = (mx.random.normal((b, cfg.num_heads, m, cfg.head_dim), key=mx.random.key(15)) * 0.5).astype(mx.bfloat16)
        k_new = (mx.random.normal((b, cfg.num_kv_heads, m, cfg.head_dim), key=mx.random.key(16)) * 0.5).astype(mx.bfloat16)
        v_new = (mx.random.normal((b, cfg.num_kv_heads, m, cfg.head_dim), key=mx.random.key(17)) * 0.5).astype(mx.bfloat16)
        h_last = h[:, -1:, :]
        logits_dummy = (mx.random.normal((b, cfg.vocab_size), key=mx.random.key(18))).astype(mx.bfloat16)
        mx.eval(ids, h, attn_out, mid, gate_x, up_x, q_raw, k_new, v_new, h_last, logits_dummy)

        # Build KV caches if decode
        kv_caches = None
        if kv_ctx > 0:
            kv_caches = []
            for li in range(L):
                kc = (mx.random.normal((b, cfg.num_kv_heads, kv_ctx, cfg.head_dim), key=mx.random.key(100 + li)) * 0.2).astype(mx.bfloat16)
                vc = (mx.random.normal((b, cfg.num_kv_heads, kv_ctx, cfg.head_dim), key=mx.random.key(200 + li)) * 0.2).astype(mx.bfloat16)
                kv_caches.append((kc, vc))
            mx.eval(*[x for kv in kv_caches for x in kv])

        # Actual end-to-end forward_mlx timing (+ argmax on last token)
        def e2e_fn():
            lg, _ = forward_mlx(ids, model, cfg, kv_caches=kv_caches, offset=kv_ctx)
            tok = mx.argmax(lg[:, -1, :], axis=-1)
            return lg, tok

        e2e_ms = timed_chain_ms(e2e_fn, reps=e2e_reps, warmup=2)

        # Decode-only last-token lm_head check for prefill too (realistic serving!)
        t_embed = timed_op_ms(lambda: embed_w[ids], reps=max(reps, 10))
        t_q = timed_chain_ms(
            lambda: [
                mx.matmul(h, l["self_attn.q_proj.weight"].T) + (l["self_attn.q_proj.bias"] if cfg.has_qkv_bias else 0)
                if cfg.has_qkv_bias
                else mx.matmul(h, l["self_attn.q_proj.weight"].T)
                for l in layers
            ],
            reps=reps,
        )
        t_k = timed_chain_ms(
            lambda: [
                mx.matmul(h, l["self_attn.k_proj.weight"].T) + l["self_attn.k_proj.bias"]
                if cfg.has_qkv_bias
                else mx.matmul(h, l["self_attn.k_proj.weight"].T)
                for l in layers
            ],
            reps=reps,
        )
        t_v = timed_chain_ms(
            lambda: [
                mx.matmul(h, l["self_attn.v_proj.weight"].T) + l["self_attn.v_proj.bias"]
                if cfg.has_qkv_bias
                else mx.matmul(h, l["self_attn.v_proj.weight"].T)
                for l in layers
            ],
            reps=reps,
        )
        t_o = timed_chain_ms(
            lambda: [mx.matmul(attn_out, l["self_attn.o_proj.weight"].T) for l in layers],
            reps=reps,
        )
        mask = "causal" if m > 1 else None
        scale = cfg.head_dim**-0.5

        def sdpa_fn():
            outs = []
            for li in range(L):
                if kv_caches is not None:
                    kk = mx.concatenate([kv_caches[li][0], k_new], axis=2)
                    vv = mx.concatenate([kv_caches[li][1], v_new], axis=2)
                else:
                    kk, vv = k_new, v_new
                outs.append(mx.fast.scaled_dot_product_attention(q_raw, kk, vv, scale=scale, mask=mask))
            return outs

        t_sdpa = timed_chain_ms(sdpa_fn, reps=reps)
        t_gate = timed_chain_ms(
            lambda: [mx.matmul(h, l["mlp.gate_proj.weight"].T) for l in layers],
            reps=reps,
        )
        t_up = timed_chain_ms(
            lambda: [mx.matmul(h, l["mlp.up_proj.weight"].T) for l in layers],
            reps=reps,
        )
        t_down = timed_chain_ms(
            lambda: [mx.matmul(mid, l["mlp.down_proj.weight"].T) for l in layers],
            reps=reps,
        )
        t_norm = timed_chain_ms(
            lambda: [
                mx.fast.rms_norm(h, l["input_layernorm.weight"], cfg.rms_norm_eps) for l in layers
            ]
            + [mx.fast.rms_norm(h, l["post_attention_layernorm.weight"], cfg.rms_norm_eps) for l in layers]
            + [mx.fast.rms_norm(h, final_norm, cfg.rms_norm_eps)],
            reps=reps,
        )
        t_rope = timed_chain_ms(
            lambda: [
                mx.fast.rope(q_raw, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=kv_ctx)
                for _ in range(L)
            ]
            + [
                mx.fast.rope(k_new, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=kv_ctx)
                for _ in range(L)
            ],
            reps=reps,
        )
        t_silu = timed_chain_ms(
            lambda: [(gate_x * mx.sigmoid(gate_x)) * up_x for _ in range(L)],
            reps=reps,
        )
        t_resid = timed_chain_ms(
            lambda: [h + h for _ in range(2 * L)],
            reps=reps,
        )
        # Note: forward_mlx computes lm_head on ALL m positions; real serving only needs last token on prefill!
        t_lm_all = timed_op_ms(lambda: mx.matmul(h, lm_w.T), reps=reps)
        t_lm_last = timed_op_ms(lambda: mx.matmul(h_last, lm_w.T), reps=reps)
        t_argmax = timed_op_ms(lambda: mx.argmax(logits_dummy, axis=-1), reps=max(reps, 20))

        # Byte analysis
        by_b = analytic_bytes(cfg, b, m, kv_ctx)
        comp_ms = {
            "embed": t_embed,
            "q_proj": t_q,
            "k_proj": t_k,
            "v_proj": t_v,
            "o_proj": t_o,
            "sdpa_kv": t_sdpa,
            "gate_proj": t_gate,
            "up_proj": t_up,
            "down_proj": t_down,
            "rmsnorm": t_norm,
            "rope": t_rope,
            "silu_mul": t_silu,
            "residual_add": t_resid,
            "lm_head": t_lm_all,
            "argmax": t_argmax,
        }
        sum_ms = sum(comp_ms.values())
        sum_bytes_w = sum(by_b["weight_bytes"].values())
        sum_bytes_rw = sum(by_b["total_rw_bytes"].values())

        # Effective Amdahl for each component + grouped stages
        groups = {
            "embed": ["embed"],
            "qkv_o": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "sdpa_kv": ["sdpa_kv"],
            "mlp_gate_up_down": ["gate_proj", "up_proj", "down_proj"],
            "elem_norm_rope_silu_add": ["rmsnorm", "rope", "silu_mul", "residual_add"],
            "lm_head": ["lm_head"],
            "argmax": ["argmax"],
        }
        per_comp = {}
        for k in comp_ms:
            ft = comp_ms[k] / sum_ms if sum_ms > 0 else 0.0
            fb_w = by_b["weight_bytes"][k] / sum_bytes_w if sum_bytes_w > 0 else 0.0
            fb_rw = by_b["total_rw_bytes"][k] / sum_bytes_rw if sum_bytes_rw > 0 else 0.0
            per_comp[k] = {
                "ms": comp_ms[k],
                "f_time": ft,
                "amdahl_max_speedup_time": 1.0 / (1.0 - ft) if ft < 1.0 else float("inf"),
                "weight_bytes": by_b["weight_bytes"][k],
                "f_weight_bytes": fb_w,
                "amdahl_max_speedup_wbytes": 1.0 / (1.0 - fb_w) if fb_w < 1.0 else float("inf"),
                "total_rw_bytes": by_b["total_rw_bytes"][k],
                "f_total_rw_bytes": fb_rw,
                "amdahl_max_speedup_rwbytes": 1.0 / (1.0 - fb_rw) if fb_rw < 1.0 else float("inf"),
                "eff_bw_gbps": (by_b["total_rw_bytes"][k] / 1e9) / (comp_ms[k] / 1e3) if comp_ms[k] > 0 else 0.0,
            }

        grouped = {}
        for gname, keys in groups.items():
            gm = sum(comp_ms[k] for k in keys)
            gbw = sum(by_b["weight_bytes"][k] for k in keys)
            gbrw = sum(by_b["total_rw_bytes"][k] for k in keys)
            ft = gm / sum_ms if sum_ms > 0 else 0.0
            fbw = gbw / sum_bytes_w if sum_bytes_w > 0 else 0.0
            fbrw = gbrw / sum_bytes_rw if sum_bytes_rw > 0 else 0.0
            grouped[gname] = {
                "ms": gm,
                "f_time": ft,
                "amdahl_max_speedup_time": 1.0 / (1.0 - ft) if ft < 1.0 else float("inf"),
                "weight_bytes": gbw,
                "f_weight_bytes": fbw,
                "total_rw_bytes": gbrw,
                "f_total_rw_bytes": fbrw,
            }

        # Also compute last-token-only lm_head e2e sensitivity (real serving prefill avoids scoring all M tokens!)
        sum_ms_last_lm = sum_ms - t_lm_all + t_lm_last
        lm_last_ft = t_lm_last / sum_ms_last_lm if sum_ms_last_lm > 0 else 0.0
        results["workloads"][wname] = {
            "batch": b,
            "seq_len": m,
            "kv_ctx": kv_ctx,
            "e2e_forward_mlx_ms": e2e_ms,
            "sum_components_ms": sum_ms,
            "reconcile_ratio_sum_over_e2e": sum_ms / e2e_ms if e2e_ms > 0 else 0.0,
            "e2e_eff_bw_gbps": (sum_bytes_rw / 1e9) / (e2e_ms / 1e3) if e2e_ms > 0 else 0.0,
            "sum_weight_bytes": sum_bytes_w,
            "sum_total_rw_bytes": sum_bytes_rw,
            "lm_head_last_token_ms": t_lm_last,
            "lm_head_last_token_f_time_adjusted": lm_last_ft,
            "lm_head_last_token_amdahl_cap": 1.0 / (1.0 - lm_last_ft) if lm_last_ft < 1.0 else float("inf"),
            "components": per_comp,
            "groups": grouped,
        }
        del kv_caches, ids, h, attn_out, mid, gate_x, up_x, q_raw, k_new, v_new, h_last, logits_dummy
        mx.clear_cache()

    del model, layers, lm_w, embed_w, final_norm
    gc.collect()
    mx.clear_cache()
    return results


def write_summary(data: dict) -> None:
    lines = [
        "# Complete Request Profile Summary (`profile_request.py`)",
        "",
        f"**Timestamp (UTC):** `{data['timestamp_utc']}`  ",
        f"**Device:** `{data['device_info']['device_name']}` (`{data['device_info']['architecture']}`, "
        f"`{data['device_info']['memory_size'] / 1e9:.1f} GB` unified RAM, `mlx=={data['mlx_version']}`)  ",
        "",
        "> Note: `forward_mlx` computes `lm_head` across all `M` tokens during prefill; `lm_head_last_token_f_time_adjusted` reports the realistic serving fraction where only the final prompt token passes through `lm_head`.",
        "",
    ]
    for mk, mdata in data["models"].items():
        lines.append(f"## {mdata['name']} (`{mk}`, `{mdata['orig_weight_bytes']/1e9:.3f} GB` BF16, `vocab={mdata['config']['vocab_size']}`, `h={mdata['config']['hidden_size']}`, `L={mdata['config']['num_layers']}`, tied={mdata['config']['tied_embeddings']})")
        lines.append("")
        for wn, wd in mdata["workloads"].items():
            lines.append(f"### `{wn}` (e2e=`{wd['e2e_forward_mlx_ms']:.2f} ms`, sum_comp=`{wd['sum_components_ms']:.2f} ms`, ratio=`{wd['reconcile_ratio_sum_over_e2e']:.2f}x`, eff_BW=`{wd['e2e_eff_bw_gbps']:.0f} GB/s`)")
            lines.append("")
            lines.append("| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for gname, g in wd["groups"].items():
                lines.append(
                    f"| `{gname}` | {g['ms']:.3f} | {g['f_time']*100:.1f}% | {g['amdahl_max_speedup_time']:.3f}x | "
                    f"{g['weight_bytes']/1e6:.1f} MB | {g['f_weight_bytes']*100:.1f}% | "
                    f"{g['total_rw_bytes']/1e6:.1f} MB | {g['f_total_rw_bytes']*100:.1f}% |"
                )
            lines.append(
                f"| *(serving last-tok `lm_head`)* | {wd['lm_head_last_token_ms']:.3f} | {wd['lm_head_last_token_f_time_adjusted']*100:.1f}% | "
                f"{wd['lm_head_last_token_amdahl_cap']:.3f}x | — | — | — | — |"
            )
            lines.append("")
    SUMMARY_PATH.write_text("\n".join(lines))


def main() -> None:
    t0 = time.perf_counter()
    dev = mx.device_info()
    out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mlx_version": mx.__version__,
        "device_info": dev,
        "models": {},
    }
    for mk in ("smollm", "qwen", "smollm17b", "qwen7b"):
        out["models"][mk] = profile_model(mk)
    out["total_profile_seconds"] = time.perf_counter() - t0
    OUT_PATH.write_text(json.dumps(out, indent=2))
    write_summary(out)
    print(f"[profile] Done in {out['total_profile_seconds']:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
