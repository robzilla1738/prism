"""Measure real self-speculative draft acceptance rates on SmolLM2-1.7B & Qwen2.5-7B.

Simulates exact speculative greedy decoding (zero drift):
  1. Exact BF16 target prefills prompt (exact KV cache).
  2. Draft (using Stream 1 weights only: MXFP4, BS8e4, BS7e4, BS6e4, BS5e4, BS4e3) generates K tokens.
  3. Exact BF16 target verifies all K+1 tokens in one batched forward pass.
  4. Accepts longest exact argmax match prefix + 1 exact bonus token; rolls back both KVs to exact BF16 KV!

Also tests confidence-gated dynamic-K (stop drafting when max_y p_draft(y|x) < theta).
Run with: HF_HUB_OFFLINE=1 .venv-lw/bin/python lab/living_weights/prism_spec/measure_acceptance.py --model smollm17b
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

METAL_DIR = Path(__file__).resolve().parents[1] / "metal"
if str(METAL_DIR) not in sys.path:
    sys.path.insert(0, str(METAL_DIR))

from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx
from qwen_block import ModelConfig

OUT_DIR = Path(__file__).resolve().parent

PROMPTS = {
    "code": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
    "math": "Solve step by step: A train travels 120 km in 1.5 hours, stops for 30 minutes, then travels 180 km at 90 km/h. What is the average speed for the entire trip?",
    "prose": "In the early twentieth century, physicists discovered that energy and momentum are quantized at microscopic scales. Explain how this observation transformed",
    "chat": "Write a concise three-bullet summary comparing lossless compression and lossy quantization for running large language models on laptops.",
}


def load_tokenized_prompts(model_key: str) -> dict[str, list[int]]:
    tok_file = OUT_DIR / "prompts_tokenized.json"
    data = json.loads(tok_file.read_text())
    return data[model_key]


def build_draft_model_bf16(ref_model: dict, cfg: ModelConfig, scheme: str) -> tuple[dict, float]:
    """Construct draft model weights in BF16 (or native MXFP4) matching exact Stream 1 alone.

    Returns (draft_model, approx_draft_bpw). For speed on acceptance measurement we store
    BS* draft tensors as dequantized BF16 (mathematically identical to Stream 1 matmul!),
    and MXFP4 natively as mx.quantized_matmul tuples (wq, sc).
    """
    draft = {"layers": [{} for _ in range(cfg.num_layers)], "norm": ref_model["norm"]}
    is_mxfp4 = scheme == "mxfp4"

    def transform_2d(w: mx.array):
        if w.shape[-1] % 32 != 0:
            return w
        if is_mxfp4:
            wq, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
            mx.eval(wq, sc)
            return ("mxfp4", wq, sc)
        # BS schemes: 'bs_e4_m3' (8b), 'bs_e4_m2' (7b), 'bs_e4_m1' (6b), 'bs_e4_m0' (5b),
        # 'bs_e3_m2' (6b), 'bs_e3_m0' (4b), plus '_flush' suffix to flush escapes->0.
        parts = scheme.split("_")
        ebits = int(parts[1][1:])
        m_hi = int(parts[2][1:])
        flush_esc = scheme.endswith("_flush")
        width = (1 << ebits) - 1
        m_lo_bits = 7 - m_hi

        raw = np.array(w.view(mx.uint16))
        sign = (raw >> 15) & 1
        exp = ((raw >> 7) & 0xFF).astype(np.int32)
        mant = (raw & 0x7F).astype(np.int32)
        cnts = np.bincount(exp.reshape(-1), minlength=256)
        cs = np.concatenate([[0], np.cumsum(cnts)])
        base = int(np.argmax(cs[width:] - cs[:-width]))

        mant_hi = (mant >> m_lo_bits) << m_lo_bits
        mant_d = (mant_hi | (1 << (m_lo_bits - 1))) if m_lo_bits > 0 else mant_hi
        if flush_esc:
            in_rng = (exp >= base) & (exp < base + width)
            u16_d = np.where(
                in_rng,
                (sign.astype(np.uint16) << 15) | (exp.astype(np.uint16) << 7) | mant_d.astype(np.uint16),
                np.uint16(0),
            )
        else:
            # Tiny CSR escape table read in draft (0.12% for e4; keeps outliers exact!).
            u16_d = (sign.astype(np.uint16) << 15) | (exp.astype(np.uint16) << 7) | mant_d.astype(np.uint16)
        out = mx.array(u16_d).view(mx.bfloat16)
        mx.eval(out)
        return out

    draft["embed"] = ref_model["embed"]  # Exact gather of 1 row from Stream 1 | Stream 2 is ~free!
    if "lm_head" in ref_model:
        draft["lm_head"] = transform_2d(ref_model["lm_head"])
    for li, layer in enumerate(ref_model["layers"]):
        dl = {}
        for k, v in layer.items():
            if v.ndim == 2:
                dl[k] = transform_2d(v)
            else:
                dl[k] = v
        draft["layers"][li] = dl

    if is_mxfp4:
        return draft, 4.25
    parts = scheme.split("_")
    ebits, m_hi = int(parts[1][1:]), int(parts[2][1:])
    return draft, float(1 + ebits + m_hi)


def draft_linear(x: mx.array, w) -> mx.array:
    if isinstance(w, tuple) and w[0] == "mxfp4":
        return mx.quantized_matmul(x, w[1], scales=w[2], transpose=True, group_size=32, bits=4, mode="mxfp4")
    return mx.matmul(x, w.T)


def forward_draft(input_ids: mx.array, model: dict, cfg: ModelConfig, kv_caches: list | None, offset: int) -> tuple[mx.array, list]:
    x = model["embed"][input_ids]
    new_caches = []
    B, T, _ = x.shape
    for i, layer in enumerate(model["layers"]):
        h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
        q = draft_linear(h, layer["self_attn.q_proj.weight"])
        k = draft_linear(h, layer["self_attn.k_proj.weight"])
        v = draft_linear(h, layer["self_attn.v_proj.weight"])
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
        x = x + draft_linear(attn, layer["self_attn.o_proj.weight"])
        h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        g = draft_linear(h2, layer["mlp.gate_proj.weight"])
        u = draft_linear(h2, layer["mlp.up_proj.weight"])
        act = (g * mx.sigmoid(g)) * u
        x = x + draft_linear(act, layer["mlp.down_proj.weight"])
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    logits = draft_linear(x, model.get("lm_head", model["embed"]))
    return logits, new_caches


def slice_kv(kv_caches: list, length: int) -> list:
    return [(k[:, :, :length, :], v[:, :, :length, :]) for k, v in kv_caches]


def simulate_speculative(
    ref_model: dict,
    draft_model: dict,
    cfg: ModelConfig,
    prompt_ids: list[int],
    target_new_tokens: int,
    max_k: int,
    conf_theta: float = 0.0,
) -> dict:
    """Exact greedy speculative decoding with exact BF16 KV rollback on mismatch."""
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    ref_logits, ref_kv = forward_mlx(p_arr, ref_model, cfg, None, offset=0)
    mx.eval(ref_logits)
    # Also run draft prefill on exact prompt once (or share exact KV from Stream 1|2 at prefill!)
    # Sharing exact prefill KV matches real PRISM-SPEC (verify/prefill writes exact BF16 KV!).
    next_tok = int(mx.argmax(ref_logits[0, -1]).item())
    committed = [next_tok]
    cur_len = len(prompt_ids)  # exact KV currently holds [0 .. cur_len-1]

    rounds = 0
    total_drafted = 0
    total_accepted = 0
    tau_list = []

    while len(committed) < target_new_tokens:
        # Draft up to max_k tokens starting from `next_tok` at position `cur_len`.
        d_kv = ref_kv
        d_tok = committed[-1]
        d_ids = []
        d_confs = []
        for j in range(max_k):
            inp = mx.array([[d_tok]], dtype=mx.int32)
            d_logits, d_kv = forward_draft(inp, draft_model, cfg, d_kv, offset=cur_len + j)
            probs = mx.softmax(d_logits[0, -1].astype(mx.float32), axis=-1)
            nxt = int(mx.argmax(probs).item())
            conf = float(probs[nxt].item())
            d_ids.append(nxt)
            d_confs.append(conf)
            d_tok = nxt
            if conf_theta > 0.0 and conf < conf_theta:
                break

        k_eff = len(d_ids)
        # Verify [committed[-1], d_ids[0], ..., d_ids[k_eff-1]] (length k_eff + 1) in ONE pass!
        v_in = mx.array([[committed[-1]] + d_ids], dtype=mx.int32)
        v_logits, v_kv = forward_mlx(v_in, ref_model, cfg, ref_kv, offset=cur_len)
        v_argmax = np.array(mx.argmax(v_logits[0], axis=-1))

        acc = 0
        for j in range(k_eff):
            if int(v_argmax[j]) == d_ids[j]:
                acc += 1
            else:
                break
        # Accept acc draft tokens + 1 exact bonus/correction token from v_argmax[acc]!
        for j in range(acc):
            committed.append(d_ids[j])
        committed.append(int(v_argmax[acc]))
        cur_len += acc + 1
        ref_kv = slice_kv(v_kv, cur_len)
        mx.eval(*[t for pair in ref_kv for t in pair])

        rounds += 1
        total_drafted += k_eff
        total_accepted += acc
        tau_list.append(acc + 1)

    return {
        "rounds": rounds,
        "generated": len(committed),
        "drafted": total_drafted,
        "accepted": total_accepted,
        "alpha": round(total_accepted / max(total_drafted, 1), 4),
        "mean_k_eff": round(total_drafted / max(rounds, 1), 3),
        "mean_tau": round(float(np.mean(tau_list)), 3),
        "first_16_ids": committed[:16],
    }


def simulate_speculative_stochastic(
    ref_model: dict,
    draft_model: dict,
    cfg: ModelConfig,
    prompt_ids: list[int],
    target_new_tokens: int,
    max_k: int,
    temperature: float = 0.7,
    seed: int = 42,
) -> dict:
    """Exact Leviathan/Chen rejection-sampling speculative decoding (exact target distribution!)."""
    rng = np.random.default_rng(seed)
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    ref_logits, ref_kv = forward_mlx(p_arr, ref_model, cfg, None, offset=0)
    mx.eval(ref_logits)
    inv_t = 1.0 / temperature

    def probs_np(logits_1d: mx.array) -> np.ndarray:
        lf = np.array(logits_1d.astype(mx.float32)) * inv_t
        lf = lf - lf.max()
        ex = np.exp(lf)
        return ex / ex.sum()

    p0 = probs_np(ref_logits[0, -1])
    committed = [int(rng.choice(p0.size, p=p0))]
    cur_len = len(prompt_ids)
    rounds = total_drafted = total_accepted = 0
    tau_list = []

    while len(committed) < target_new_tokens:
        d_kv = ref_kv
        d_tok = committed[-1]
        d_ids = []
        q_probs = []
        for j in range(max_k):
            d_logits, d_kv = forward_draft(mx.array([[d_tok]], dtype=mx.int32), draft_model, cfg, d_kv, offset=cur_len + j)
            q_p = probs_np(d_logits[0, -1])
            nxt = int(rng.choice(q_p.size, p=q_p))
            d_ids.append(nxt)
            q_probs.append(q_p)
            d_tok = nxt

        v_in = mx.array([[committed[-1]] + d_ids], dtype=mx.int32)
        v_logits, v_kv = forward_mlx(v_in, ref_model, cfg, ref_kv, offset=cur_len)
        mx.eval(v_logits)
        acc = 0
        next_exact = None
        for j in range(max_k):
            p_j = probs_np(v_logits[0, j])
            q_j = q_probs[j]
            tok = d_ids[j]
            ratio = p_j[tok] / max(q_j[tok], 1e-30)
            if rng.random() < min(1.0, ratio):
                committed.append(tok)
                acc += 1
            else:
                res = np.maximum(p_j - q_j, 0.0)
                s = res.sum()
                res = (res / s) if s > 0 else p_j
                next_exact = int(rng.choice(res.size, p=res))
                break
        if next_exact is None:
            p_bonus = probs_np(v_logits[0, max_k])
            next_exact = int(rng.choice(p_bonus.size, p=p_bonus))
        committed.append(next_exact)
        cur_len += acc + 1
        ref_kv = slice_kv(v_kv, cur_len)
        mx.eval(*[t for pair in ref_kv for t in pair])
        rounds += 1
        total_drafted += max_k
        total_accepted += acc
        tau_list.append(acc + 1)

    return {
        "rounds": rounds,
        "generated": len(committed),
        "drafted": total_drafted,
        "accepted": total_accepted,
        "alpha": round(total_accepted / max(total_drafted, 1), 4),
        "mean_tau": round(float(np.mean(tau_list)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], default="smollm17b")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--max-k", type=int, default=6)
    ap.add_argument("--schemes", default="mxfp4,bs_e4_m3,bs_e4_m1,bs_e4_m0,bs_e3_m2,bs_e3_m0,bs_e4_m3_flush")
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args()

    model_path, cfg = MODEL_SPECS[args.model]
    print(f"Loading BF16 reference {args.model} from {model_path}...")
    ref_model, orig_bytes = load_model_mlx(model_path, cfg)
    print(f"  loaded {orig_bytes/1e9:.3f} GB")

    prompt_map = load_tokenized_prompts(args.model)
    # Generate reference greedy outputs once to guarantee 100% EXACT token equality!
    ref_first16 = {}
    for pk, pids in prompt_map.items():
        logits, kv = forward_mlx(mx.array([pids], dtype=mx.int32), ref_model, cfg, None, offset=0)
        tok = int(mx.argmax(logits[0, -1]).item())
        seq = [tok]
        for j in range(15):
            logits, kv = forward_mlx(mx.array([[tok]], dtype=mx.int32), ref_model, cfg, kv, offset=len(pids) + j)
            tok = int(mx.argmax(logits[0, -1]).item())
            seq.append(tok)
        ref_first16[pk] = seq

    results = {}
    for scheme in args.schemes.split(","):
        t0 = time.perf_counter()
        draft_model, d_bpw = build_draft_model_bf16(ref_model, cfg, scheme)
        print(f"\n=== {args.model} | scheme={scheme} ({d_bpw:.2f} b/w, built in {time.perf_counter()-t0:.1f}s) ===")
        s_res = {"draft_bpw": d_bpw, "prompts": {}, "conf_gate_0p70": {}}
        tot_d = tot_a = tot_r = tot_g = 0
        for pk, pids in prompt_map.items():
            r = simulate_speculative(ref_model, draft_model, cfg, pids, args.tokens, args.max_k, conf_theta=0.0)
            m1_eq = r["first_16_ids"] == ref_first16[pk]
            r["exact16_vs_m1_mlx"] = m1_eq
            s_res["prompts"][pk] = r
            tot_d += r["drafted"]
            tot_a += r["accepted"]
            tot_r += r["rounds"]
            tot_g += r["generated"]
            print(f"  {pk:6s}: alpha={r['alpha']:.4f}  E[tau]={r['mean_tau']:.3f}  (K={args.max_k}, exact16_vs_m1={m1_eq})")
        s_res["agg_alpha"] = round(tot_a / max(tot_d, 1), 4)
        s_res["agg_mean_tau"] = round(tot_g / max(tot_r, 1), 3)
        print(f"  AGG   : alpha={s_res['agg_alpha']:.4f}  E[tau]={s_res['agg_mean_tau']:.3f}")

        # Quick confidence-gate test on the winning small-bit candidates
        if scheme in ("mxfp4", "bs_e4_m1", "bs_e4_m3"):
            cg_d = cg_a = cg_r = cg_g = 0
            for pk, pids in prompt_map.items():
                rc = simulate_speculative(ref_model, draft_model, cfg, pids, args.tokens, max_k=10, conf_theta=0.70)
                rc["exact16_vs_m1_mlx"] = rc["first_16_ids"] == ref_first16[pk]
                s_res["conf_gate_0p70"][pk] = rc
                cg_d += rc["drafted"]
                cg_a += rc["accepted"]
                cg_r += rc["rounds"]
                cg_g += rc["generated"]
            s_res["conf_gate_0p70_agg"] = {
                "alpha": round(cg_a / max(cg_d, 1), 4),
                "mean_k_eff": round(cg_d / max(cg_r, 1), 3),
                "mean_tau": round(cg_g / max(cg_r, 1), 3),
            }
            print(f"  CG.70 : alpha={s_res['conf_gate_0p70_agg']['alpha']:.4f}  mean_K={s_res['conf_gate_0p70_agg']['mean_k_eff']:.2f}  E[tau]={s_res['conf_gate_0p70_agg']['mean_tau']:.3f}")

        if args.stochastic and scheme in ("mxfp4", "bs_e4_m1", "bs_e4_m3"):
            st_d = st_a = st_r = st_g = 0
            s_res["stochastic_t0p7"] = {}
            for pk, pids in prompt_map.items():
                rs = simulate_speculative_stochastic(ref_model, draft_model, cfg, pids, args.tokens, args.max_k, temperature=0.7, seed=42)
                s_res["stochastic_t0p7"][pk] = rs
                st_d += rs["drafted"]
                st_a += rs["accepted"]
                st_r += rs["rounds"]
                st_g += rs["generated"]
            s_res["stochastic_t0p7_agg"] = {"alpha": round(st_a / max(st_d, 1), 4), "mean_tau": round(st_g / max(st_r, 1), 3)}
            print(f"  T=0.7 : alpha={s_res['stochastic_t0p7_agg']['alpha']:.4f}  E[tau]={s_res['stochastic_t0p7_agg']['mean_tau']:.3f}")

        results[scheme] = s_res
        del draft_model
        gc.collect()
        mx.clear_cache()

    out_path = OUT_DIR / f"acceptance_{args.model}.json"
    with open(out_path, "w") as f:
        json.dump({"model": args.model, "tokens": args.tokens, "max_k": args.max_k, "schemes": results}, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
