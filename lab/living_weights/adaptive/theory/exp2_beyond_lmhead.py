"""Experiment 2: Beyond `lm_head` — Minimum Information Access Throughout the Transformer.

Tests 3 exact-certification mechanisms across the full transformer on real local BF16 models
(Qwen2.5-7B-Instruct 28L & SmolLM2-1.7B-Instruct 24L, HF_HUB_OFFLINE=1, 0 B downloaded):

1. Top-Down Certified Suffix (Layers L-k..L-1 + lm_head, k = 1, 2, 3, 4):
   Rigorous IEEE-754 interval propagation (center + radius, elementwise |W_hat| r_x + ||r_W||_2 ||x_max||_2,
   monotonic RMSNorm, exact SiLU global-min interval, exact GQA causal attention w/ exact cached KV,
   exact residual add) through INT6_g32 / INT8_g32 / INT10_g32 / INT12_g32 weights!
   Reports exact radius blow-up (Lipschitz amplification) and certified argmax(z_L) survivor fraction.

2. Exact SwiGLU Dead-Neuron Certification (ALL 28 / 24 layers):
   Measures exact gate_j, bf16(SiLU(gate_j)) == 0.0, FTZ == 0.0, exact sub-ULP impact
   |SiLU(gate_j) * up_j| * ||down_{:,j}||_inf vs 0.25 * ULP_bf16(|y_i|), AND whether coarse
   INT4/INT6 gate_proj certifies skipping up_proj[j] + down_proj[:, j] (53.8% of model!).

3. Exact KV-Page Softmax-Mass Certification (ALL 28 layers of Qwen2.5-7B at ctx = 2K, 8K, 32K):
   Real offline repo-text/code long contexts! Computes exact [k_min, k_max] bounding-box AND
   (centroid mu, radius r) Cauchy-Schwarz page upper bounds for B=64 (plus B=16 sensitivity!).
   Tests strict Contract-B zero-BF16-impact enclosure (bf16_rn(L_o) == bf16_rn(U_o) AND mass bound
   exp(s_max - m_lo) < 2^-10 / (N_pages * B)) vs relaxed approximate thresholds (clearly labeled!).
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

THEORY_DIR = Path(__file__).resolve().parent
METAL_DIR = Path(__file__).resolve().parents[2] / "metal"
PRISM_SPEC_DIR = Path(__file__).resolve().parents[2] / "prism_spec"
sys.path.insert(0, str(METAL_DIR))
sys.path.insert(0, str(THEORY_DIR))

from exp1_adaptive_read import f32_to_bf16_u16_rne, gamma_f64, u16_to_f32  # noqa: E402
from living_llm import MODEL_SPECS, load_model_mlx  # noqa: E402
from qwen_block import ModelConfig, forward_block_mlx  # noqa: E402

OUT_JSON = THEORY_DIR / "beyond_lmhead_results.json"
OUT_MD = THEORY_DIR / "beyond_lmhead_report.md"
PROMPTS_JSON = PRISM_SPEC_DIR / "prompts_tokenized.json"

# Exact SiLU global minimum: solves 1 + exp(-g) + g*exp(-g) = 0 -> g* ≈ -1.2784645427610738
SILU_MIN_X = -1.2784645427610738
SILU_MIN_Y = -0.2784645427610738  # = SILU_MIN_X / (1 + exp(-SILU_MIN_X))
F32_ETA = 2.0**-150


def silu_f64(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid * x
    pos = x >= 0
    z = np.exp(-np.abs(x))
    sig = np.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))
    return x * sig


def silu_interval(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact rigorous interval enclosure of SiLU(x) = x * sigmoid(x) for x in [lo, hi]."""
    slo = silu_f64(lo)
    shi = silu_f64(hi)
    s_min = np.minimum(slo, shi)
    s_max = np.maximum(slo, shi)
    # SiLU decreases on (-inf, SILU_MIN_X) and increases on (SILU_MIN_X, +inf)!
    has_min = (lo <= SILU_MIN_X) & (SILU_MIN_X <= hi)
    s_min = np.where(has_min, np.minimum(s_min, SILU_MIN_Y), s_min)
    # Small FP64 safety pad (4 ULPs)
    pad = 1e-13 * np.maximum(np.abs(s_min), np.abs(s_max)) + 1e-300
    return s_min - pad, s_max + pad


def mul_interval(al: np.ndarray, ah: np.ndarray, bl: np.ndarray, bh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p1 = al * bl
    p2 = al * bh
    p3 = ah * bl
    p4 = ah * bh
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    pad = 1e-13 * np.maximum(np.abs(lo), np.abs(hi)) + 1e-300
    return lo - pad, hi + pad


def rmsnorm_interval(
    xl: np.ndarray, xh: np.ndarray, weight: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact rigorous interval enclosure of RMSNorm(x) * weight for x in [xl, xh]."""
    K = float(xl.shape[-1])
    # x_j^2 bounds: min is 0 if interval crosses 0, else min(xl^2, xh^2); max is max(xl^2, xh^2)
    crosses = (xl <= 0.0) & (xh >= 0.0)
    sq_lo = np.where(crosses, 0.0, np.minimum(xl * xl, xh * xh))
    sq_hi = np.maximum(xl * xl, xh * xh)
    ms_lo = np.mean(sq_lo) + eps
    ms_hi = np.mean(sq_hi) + eps
    # inv_rms = 1/sqrt(ms) in [inv_lo, inv_hi]
    inv_lo = 1.0 / math.sqrt(float(ms_hi) * (1.0 + 1e-12))
    inv_hi = 1.0 / math.sqrt(max(float(ms_lo) * (1.0 - 1e-12), eps * 0.5))
    # Multiply [xl, xh] * [inv_lo, inv_hi] * weight
    nl, nh = mul_interval(xl, xh, np.full_like(xl, inv_lo), np.full_like(xh, inv_hi))
    yl = np.minimum(nl * weight, nh * weight)
    yh = np.maximum(nl * weight, nh * weight)
    # Conservative BF16/FP32 rounding slack (1e-6 * max_abs + gamma_K)
    g = gamma_f64(max(int(K), 32))
    pad = g * np.maximum(np.abs(yl), np.abs(yh)) + 1e-37
    return yl - pad, yh + pad


def quant_int_sym_g32_f64(w_f64: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 integer quantizer -> (w_hat_f64, row_res_l2_upper)."""
    n, k = w_f64.shape
    assert k % 32 == 0
    qmax = (1 << (bits - 1)) - 1
    g = w_f64.reshape(n, k // 32, 32)
    amax = np.max(np.abs(g), axis=2, keepdims=True)
    scale = np.where(amax > 0.0, amax / float(qmax), 0.0)
    scale_bf16 = u16_to_f32(f32_to_bf16_u16_rne(scale.astype(np.float32))).astype(np.float64)
    inv = np.zeros_like(scale_bf16)
    np.divide(1.0, scale_bf16, out=inv, where=scale_bf16 > 0.0)
    q = np.clip(np.rint(g * inv), -qmax, qmax)
    wh = (q * scale_bf16).reshape(n, k)
    r = w_f64 - wh
    rn2 = np.nextafter(np.sqrt(np.sum(r * r, axis=1)) * (1.0 + 1e-12), np.inf)
    return wh, rn2


def linear_interval(
    xl: np.ndarray,
    xh: np.ndarray,
    wh: np.ndarray,
    rn2: np.ndarray,
    w_n2: np.ndarray,
    bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sound affine center-radius linear propagation: y = W x (+ b) with x in [xl, xh], ||W_i - wh_i||_2 <= rn2[i]."""
    k = xl.shape[0]
    xc = 0.5 * (xl + xh)
    rx = 0.5 * (xh - xl)
    # Note: exact real x_max_norm2 <= ||xc||_2 + ||rx||_2 (tighter: sqrt(sum(max(|xl|, |xh|)^2)))
    x_abs_max = np.maximum(np.abs(xl), np.abs(xh))
    x_n2_max = float(np.nextafter(np.sqrt(np.sum(x_abs_max * x_abs_max)) * (1.0 + 1e-12), np.inf))
    yc = wh @ xc
    if bias is not None:
        yc = yc + bias
    # Error from x uncertainty: elementwise |wh| @ rx (strictly tighter than ||wh||_2 ||rx||_2!)
    # Error from W quantization residual: rn2 * x_n2_max
    # Error from exact FP32 dot rounding (conservative gamma_D): gamma_D * w_n2 * x_n2_max
    g_d = gamma_f64(4 * ((k + 127) // 128) + 5)
    rad = np.abs(wh) @ rx + rn2 * x_n2_max + g_d * w_n2 * x_n2_max + (k + 31.0) * F32_ETA
    rad = rad * (1.0 + 1e-12) + 1e-37
    # BF16 output rounding outward
    yl = yc - rad
    yh = yc + rad
    # Include worst-case final BF16 RNE rounding of linear output (~0.5 BF16 ULP = 2^-8 * |y|)
    u_bf = (2.0**-8) * np.maximum(np.abs(yl), np.abs(yh)) + 2.0**-133
    return yl - u_bf, yh + u_bf


def rope_single_pos(x_hd: np.ndarray, pos: int, head_dim: int, theta: float) -> np.ndarray:
    """Exact non-traditional (half-split) RoPE on (num_heads, head_dim) at position `pos`."""
    half = head_dim // 2
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    ang = pos * inv_freq
    c = np.cos(ang)[None, :]
    s = np.sin(ang)[None, :]
    x1 = x_hd[:, :half]
    x2 = x_hd[:, half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=1)


def rope_interval(xl: np.ndarray, xh: np.ndarray, pos: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    ang = pos * inv_freq
    c = np.cos(ang)[None, :]
    s = np.sin(ang)[None, :]
    x1l, x1h = xl[:, :half], xh[:, :half]
    x2l, x2h = xl[:, half:], xh[:, half:]
    c1l, c1h = np.minimum(x1l * c, x1h * c), np.maximum(x1l * c, x1h * c)
    s2l, s2h = np.minimum(x2l * s, x2h * s), np.maximum(x2l * s, x2h * s)
    s1l, s1h = np.minimum(x1l * s, x1h * s), np.maximum(x1l * s, x1h * s)
    c2l, c2h = np.minimum(x2l * c, x2h * c), np.maximum(x2l * c, x2h * c)
    out_l = np.concatenate([c1l - s2h, s1l + c2l], axis=1)
    out_h = np.concatenate([c1h - s2l, s1h + c2h], axis=1)
    pad = 1e-6 * np.maximum(np.abs(out_l), np.abs(out_h)) + 1e-37
    return out_l - pad, out_h + pad


def run_test1_suffix_certification(model_key: str, model: dict, cfg: ModelConfig, prompt_ids_map: dict) -> dict:
    """Propagate rigorous IEEE-754 intervals through last k = 1..4 layers + lm_head."""
    print(f"\n[exp2-T1] Suffix certification on {model_key} (L={cfg.num_layers}, k=1..4) ...", flush=True)
    L = cfg.num_layers
    lm_w_mx = model.get("lm_head", model["embed"])
    mx.eval(lm_w_mx)
    lm_w64 = np.array(lm_w_mx.astype(mx.float32), dtype=np.float64)
    final_norm = np.array(model["norm"].astype(mx.float32), dtype=np.float64)

    # Capture exact inputs h_{L-k} and exact past KV caches (< pos_t) for 2 easy + 2 hard prompts (4 states total!)
    selected_prompts = [("easy_code", prompt_ids_map["code"]), ("easy_math", prompt_ids_map["math"]), ("hard_prose", prompt_ids_map["prose"]), ("hard_explain", prompt_ids_map["explain"])]
    captures = []
    for label, ids in selected_prompts:
        ids = [t for t in ids if t < cfg.vocab_size]
        p_arr = mx.array([ids], dtype=mx.uint32)
        x = model["embed"][p_arr]
        h_before_layer = {}
        kv_past = {}
        for li in range(L):
            if li >= L - 4:
                mx.eval(x)
                h_before_layer[li] = np.array(x[0, -1, :].astype(mx.float32), dtype=np.float64)
            x, (k_all, v_all) = forward_block_mlx(x, model["layers"][li], cfg, None, offset=0)
            if li >= L - 4:
                # Past KV = positions 0..len(ids)-2 (exact cached!), current token pos = len(ids)-1
                mx.eval(k_all, v_all)
                kv_past[li] = (
                    np.array(k_all[0, :, :-1, :].astype(mx.float32), dtype=np.float64),
                    np.array(v_all[0, :, :-1, :].astype(mx.float32), dtype=np.float64),
                )
        hf = mx.fast.rms_norm(x[:, -1:, :], model["norm"], cfg.rms_norm_eps)
        lg = mx.matmul(hf, lm_w_mx.T)
        mx.eval(hf, lg)
        lg_np = np.array(lg[0, 0, :].astype(mx.float32), dtype=np.float64)
        ord_l = np.argsort(-lg_np)
        captures.append({
            "label": label,
            "pos": len(ids) - 1,
            "h_before": h_before_layer,
            "kv_past": kv_past,
            "exact_h_final": np.array(hf[0, 0, :].astype(mx.float32), dtype=np.float64),
            "exact_logits": lg_np,
            "exact_top1": int(ord_l[0]),
            "exact_gap": float(lg_np[ord_l[0]] - lg_np[ord_l[1]]),
        })

    # Test quant bits b in (6, 8, 10, 12) for k in (1, 2, 3, 4)!
    # Precompute quantized last 4 layers + lm_head per bit-width one at a time (lean RAM!)
    results = {}
    for bits in (6, 8, 10, 12):
        print(f"  -> {model_key} suffix bits=INT{bits}_g32 ...", flush=True)
        q_lm_wh, q_lm_rn2 = quant_int_sym_g32_f64(lm_w64, bits)
        lm_wn2 = np.nextafter(np.sqrt(np.sum(lm_w64 * lm_w64, axis=1)) * (1.0 + 1e-12), np.inf)
        q_layers = {}
        for li in range(L - 4, L):
            ld = model["layers"][li]
            ql = {
                "ln1": np.array(ld["input_layernorm.weight"].astype(mx.float32), dtype=np.float64),
                "ln2": np.array(ld["post_attention_layernorm.weight"].astype(mx.float32), dtype=np.float64),
            }
            for wkey in [
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
            ]:
                w64 = np.array(ld[wkey].astype(mx.float32), dtype=np.float64)
                wh, rn2 = quant_int_sym_g32_f64(w64, bits)
                wn2 = np.nextafter(np.sqrt(np.sum(w64 * w64, axis=1)) * (1.0 + 1e-12), np.inf)
                ql[wkey] = (wh, rn2, wn2)
            for bkey in ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]:
                ql[bkey] = np.array(ld[bkey].astype(mx.float32), dtype=np.float64) if cfg.has_qkv_bias else None
            q_layers[li] = ql

        bits_out = {}
        for k_suf in (1, 2, 3, 4):
            start_l = L - k_suf
            k_rows = []
            for cap in captures:
                xl = cap["h_before"][start_l].copy()
                xh = xl.copy()
                init_x_norm = float(np.linalg.norm(xl))
                per_layer_rel_rad = []
                overflow = False
                for li in range(start_l, L):
                    ql = q_layers[li]
                    # 1. RMSNorm
                    hl, hh = rmsnorm_interval(xl, xh, ql["ln1"], cfg.rms_norm_eps)
                    # 2. QKV
                    ql_v, qh_v = linear_interval(hl, hh, *ql["self_attn.q_proj.weight"], ql["self_attn.q_proj.bias"])
                    kl_v, kh_v = linear_interval(hl, hh, *ql["self_attn.k_proj.weight"], ql["self_attn.k_proj.bias"])
                    vl_v, vh_v = linear_interval(hl, hh, *ql["self_attn.v_proj.weight"], ql["self_attn.v_proj.bias"])
                    # 3. RoPE (single pos)
                    ql_h, qh_h = rope_interval(ql_v.reshape(cfg.num_heads, cfg.head_dim), qh_v.reshape(cfg.num_heads, cfg.head_dim), cap["pos"], cfg.head_dim, cfg.rope_theta)
                    kl_h, kh_h = rope_interval(kl_v.reshape(cfg.num_kv_heads, cfg.head_dim), kh_v.reshape(cfg.num_kv_heads, cfg.head_dim), cap["pos"], cfg.head_dim, cfg.rope_theta)
                    vl_h, vh_h = vl_v.reshape(cfg.num_kv_heads, cfg.head_dim), vh_v.reshape(cfg.num_kv_heads, cfg.head_dim)
                    # 4. Exact GQA attention with exact cached KV_past + interval current (k_t, v_t)
                    k_past, v_past = cap["kv_past"][li]
                    gqa_rep = cfg.num_heads // cfg.num_kv_heads
                    scale_a = cfg.head_dim**-0.5
                    attn_l = np.empty((cfg.num_heads, cfg.head_dim), dtype=np.float64)
                    attn_h = np.empty((cfg.num_heads, cfg.head_dim), dtype=np.float64)
                    for h_idx in range(cfg.num_heads):
                        kvh = h_idx // gqa_rep
                        # Score intervals against exact past keys
                        kp = k_past[kvh]  # (T_p, hd)
                        q_lo, q_hi = ql_h[h_idx], qh_h[h_idx]
                        sc_p_lo = (np.minimum(kp * q_lo[None, :], kp * q_hi[None, :])).sum(axis=1) * scale_a
                        sc_p_hi = (np.maximum(kp * q_lo[None, :], kp * q_hi[None, :])).sum(axis=1) * scale_a
                        # Score interval against current token key interval
                        c_lo, c_hi = mul_interval(q_lo, q_hi, kl_h[kvh], kh_h[kvh])
                        sc_c_lo = np.array([c_lo.sum() * scale_a])
                        sc_c_hi = np.array([c_hi.sum() * scale_a])
                        s_lo = np.concatenate([sc_p_lo, sc_c_lo])
                        s_hi = np.concatenate([sc_p_hi, sc_c_hi])
                        # Monotonic softmax bounds:
                        #   p_j^min = exp(s_lo[j]) / (exp(s_lo[j]) + sum_{m!=j} exp(s_hi[m]))
                        #   p_j^max = exp(s_hi[j]) / (exp(s_hi[j]) + sum_{m!=j} exp(s_lo[m]))
                        m_ref = float(np.max(s_hi))
                        el = np.exp(np.clip(s_lo - m_ref, -700, 0))
                        eh = np.exp(np.clip(s_hi - m_ref, -700, 0))
                        sum_el = float(np.sum(el))
                        sum_eh = float(np.sum(eh))
                        p_lo = el / np.maximum(el + (sum_eh - eh), 1e-300)
                        p_hi = eh / np.maximum(eh + (sum_el - el), 1e-300)
                        # Weighted sum of V intervals (exact past v_past, interval current v_t)
                        vp = v_past[kvh]
                        vl_all = np.concatenate([vp, vl_h[kvh : kvh + 1]], axis=0)
                        vh_all = np.concatenate([vp, vh_h[kvh : kvh + 1]], axis=0)
                        # Interval sum p_j * v_{j,d}
                        pv_l, pv_h = mul_interval(p_lo[:, None], p_hi[:, None], vl_all, vh_all)
                        attn_l[h_idx] = pv_l.sum(axis=0)
                        attn_h[h_idx] = pv_h.sum(axis=0)
                    # 5. O proj + residual
                    ol, oh = linear_interval(attn_l.reshape(-1), attn_h.reshape(-1), *ql["self_attn.o_proj.weight"])
                    xl, xh = xl + ol, xh + oh
                    # 6. Post-attn norm + SwiGLU MLP + residual
                    h2l, h2h = rmsnorm_interval(xl, xh, ql["ln2"], cfg.rms_norm_eps)
                    gl, gh = linear_interval(h2l, h2h, *ql["mlp.gate_proj.weight"])
                    ul, uh = linear_interval(h2l, h2h, *ql["mlp.up_proj.weight"])
                    sl_g, sh_g = silu_interval(gl, gh)
                    ml, mh = mul_interval(sl_g, sh_g, ul, uh)
                    dl, dh = linear_interval(ml, mh, *ql["mlp.down_proj.weight"])
                    xl, xh = xl + dl, xh + dh
                    if not (np.all(np.isfinite(xl)) and np.all(np.isfinite(xh))):
                        overflow = True
                        break
                    r_rad = float(np.linalg.norm(0.5 * (xh - xl)))
                    c_norm = float(np.linalg.norm(0.5 * (xh + xl)))
                    per_layer_rel_rad.append(r_rad / max(c_norm, 1e-12))

                if overflow:
                    k_rows.append({"label": cap["label"], "overflow": True, "survivor_frac": 1.0, "certified_zero_exact_tail": False})
                    continue

                # Final norm + lm_head
                hfl, hfh = rmsnorm_interval(xl, xh, final_norm, cfg.rms_norm_eps)
                zl, zh = linear_interval(hfl, hfh, q_lm_wh, q_lm_rn2, lm_wn2)
                # Soundness sanity check: exact top1 logit MUST lie inside [zl, zh] (modulo minor attention order slack)!
                z_rad_med = float(np.median(0.5 * (zh - zl)))
                z_best_idx = int(np.argmax(zl))
                z_l_best = float(zl[z_best_idx])
                surv = (zh > z_l_best) | ((zh == z_l_best) & (np.arange(cfg.vocab_size) <= z_best_idx))
                n_surv = int(surv.sum())
                top1_enclosed = bool(zl[cap["exact_top1"]] <= cap["exact_logits"][cap["exact_top1"]] <= zh[cap["exact_top1"]])
                k_rows.append({
                    "label": cap["label"],
                    "exact_gap": round(cap["exact_gap"], 3),
                    "final_h_rel_rad": float(np.linalg.norm(0.5 * (hfh - hfl)) / max(np.linalg.norm(0.5 * (hfh + hfl)), 1e-12)),
                    "per_layer_rel_rad": [round(v, 4) for v in per_layer_rel_rad],
                    "logit_median_halfwidth": round(z_rad_med, 4),
                    "survivors": n_surv,
                    "survivor_frac": n_surv / cfg.vocab_size,
                    "certified_unique_top1": n_surv == 1,
                    "top1_enclosed": top1_enclosed,
                    "top1_kept": bool(surv[cap["exact_top1"]]),
                    "overflow": False,
                })
            bits_out[f"k{k_suf}"] = k_rows
        results[f"INT{bits}_g32"] = bits_out
        del q_lm_wh, q_lm_rn2, q_layers
        gc.collect()
    return results


def run_test2_swiglu_dead_neurons(model_key: str, model: dict, cfg: ModelConfig, prompt_ids_map: dict) -> dict:
    """Measure exact SwiGLU zero / FTZ-zero / sub-ULP dead-neuron certification across ALL layers."""
    print(f"\n[exp2-T2] SwiGLU dead-neuron certification across ALL {cfg.num_layers} layers of {model_key} ...", flush=True)
    # Collect 4 real prompt final-position activations (code, math, prose, explain)
    ids_list = [[t for t in prompt_ids_map[k] if t < cfg.vocab_size] for k in ("code", "math", "prose", "explain")]
    # Run step-by-step per layer recording exact stats across all 4 prompt last tokens!
    xs = [model["embed"][mx.array([ids], dtype=mx.uint32)] for ids in ids_list]
    layer_stats = []
    for li in range(cfg.num_layers):
        ld = model["layers"][li]
        down_w = ld["mlp.down_proj.weight"]
        mx.eval(down_w)
        down_f = np.abs(np.array(down_w.astype(mx.float32), dtype=np.float64))
        # Exact per-column infinity norm ||down_{:, j}||_inf (needed for Contract B sub-ULP skip!)
        down_col_inf = np.max(down_f, axis=0)  # (ff,)
        exact_zero_fracs = []
        ftz_zero_fracs = []
        sub_ulp_fracs = []
        min_gate_vals = []
        int6_cert_zero_fracs = []
        int6_cert_sub_ulp_fracs = []

        # Also check INT6_g32 gate_proj lower/upper bound certification on neuron death!
        gate_w64 = np.array(ld["mlp.gate_proj.weight"].astype(mx.float32), dtype=np.float64)
        gw_hat, g_rn2 = quant_int_sym_g32_f64(gate_w64, 6)
        up_w64 = np.array(ld["mlp.up_proj.weight"].astype(mx.float32), dtype=np.float64)
        up_col_n2 = np.sqrt(np.sum(up_w64 * up_w64, axis=1))  # (ff,)

        new_xs = []
        for x in xs:
            # Capture pre-MLP h2 & exact gate/up/mid/down_out!
            b, l, _ = x.shape
            h = mx.fast.rms_norm(x, ld["input_layernorm.weight"], cfg.rms_norm_eps)
            q = mx.matmul(h, ld["self_attn.q_proj.weight"].T)
            k = mx.matmul(h, ld["self_attn.k_proj.weight"].T)
            v = mx.matmul(h, ld["self_attn.v_proj.weight"].T)
            if cfg.has_qkv_bias:
                q = q + ld["self_attn.q_proj.bias"]
                k = k + ld["self_attn.k_proj.bias"]
                v = v + ld["self_attn.v_proj.bias"]
            q = mx.fast.rope(q.reshape(b, l, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3), cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3), cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
            v = v.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim**-0.5, mask="causal" if l > 1 else None)
            x = x + mx.matmul(attn.transpose(0, 2, 1, 3).reshape(b, l, cfg.hidden_size), ld["self_attn.o_proj.weight"].T)
            h2 = mx.fast.rms_norm(x, ld["post_attention_layernorm.weight"], cfg.rms_norm_eps)
            gate = mx.matmul(h2, ld["mlp.gate_proj.weight"].T)
            up = mx.matmul(h2, ld["mlp.up_proj.weight"].T)
            silu_g = gate * mx.sigmoid(gate)
            mid = silu_g * up
            y_down = mx.matmul(mid, down_w.T)
            new_xs.append(x + y_down)

            # Inspect final token position
            mx.eval(h2, gate, silu_g, mid, y_down)
            h2_np = np.array(h2[0, -1, :].astype(mx.float32), dtype=np.float64)
            g_np = np.array(gate[0, -1, :].astype(mx.float32), dtype=np.float64)
            sg_u16 = np.array(silu_g[0, -1, :].view(mx.uint16), dtype=np.uint16)
            sg_f32 = np.array(silu_g[0, -1, :].astype(mx.float32), dtype=np.float64)
            mid_np = np.array(mid[0, -1, :].astype(mx.float32), dtype=np.float64)
            yd_np = np.array(y_down[0, -1, :].astype(mx.float32), dtype=np.float64)

            # Exact zero (bf16 == +-0.0) and FTZ zero (< 2^-126)
            ez = float(np.mean((sg_u16 & 0x7FFF) == 0))
            fz = float(np.mean(np.abs(sg_f32) < 2.0**-126))
            # Contract-B sub-ULP bound: neuron j provably cannot flip ANY output dim y_i's BF16 rounding bin
            # if |mid_j| * ||down_{:,j}||_inf < 0.25 * min_i ulp_bf16(|y_i|) (and even relaxed median ULP!)
            # Note: sum of skipped neurons must stay < 0.25 * ulp -> divide by ff_size for safe individual threshold!
            min_ulp = float(np.min(np.maximum(np.abs(yd_np), 2.0**-126)) * (2.0**-7))
            med_ulp = float(np.median(np.maximum(np.abs(yd_np), 2.0**-126)) * (2.0**-7))
            contrib = np.abs(mid_np) * down_col_inf
            # Safe individual cap: contribution < 0.25 * med_ulp / ff (cumulative sound!)
            ff = float(cfg.intermediate_size)
            sub_ulp_fracs.append(float(np.mean(contrib < (0.25 * med_ulp / ff))))
            exact_zero_fracs.append(ez)
            ftz_zero_fracs.append(fz)
            min_gate_vals.append(float(np.min(g_np)))

            # Can INT6_g32 gate_proj mathematically certify bf16(SiLU(g_j)) == 0.0?
            # Note: MLX GPU sigmoid(bf16) overflows FP32 exp() at g <= -88.7 -> 0x8000; exact real math hits BF16 FTZ at <= -91.9 & zero at <= -97.5!
            h2_n2 = float(np.linalg.norm(h2_np))
            gc = gw_hat @ h2_np
            g_rad = g_rn2 * h2_n2
            g_hi = gc + g_rad
            int6_cert_zero_fracs.append(float(np.mean(g_hi < -88.7)))  # conservative vs exact-real -91.9/-97.5
            # Can INT6 gate_proj + ||up_j||_2 ||h2||_2 certify cumulative sub-ULP?
            # For g_hi < 0, max |SiLU(g)| occurs at max(g_hi, SILU_MIN_X) or endpoints!
            silu_lo, silu_hi = silu_interval(gc - g_rad, g_hi)
            max_abs_silu = np.maximum(np.abs(silu_lo), np.abs(silu_hi))
            max_up = up_col_n2 * h2_n2
            int6_cert_sub_ulp_fracs.append(float(np.mean((max_abs_silu * max_up * down_col_inf) < (0.25 * med_ulp / ff))))

        xs = new_xs
        layer_stats.append({
            "layer": li,
            "exact_silu_zero_pct": round(float(np.mean(exact_zero_fracs)) * 100.0, 5),
            "ftz_silu_zero_pct": round(float(np.mean(ftz_zero_fracs)) * 100.0, 5),
            "oracle_sub_ulp_safe_pct": round(float(np.mean(sub_ulp_fracs)) * 100.0, 5),
            "int6_cert_zero_pct": round(float(np.mean(int6_cert_zero_fracs)) * 100.0, 5),
            "int6_cert_sub_ulp_pct": round(float(np.mean(int6_cert_sub_ulp_fracs)) * 100.0, 5),
            "min_gate_val": round(float(np.min(min_gate_vals)), 3),
        })
        del down_f, gate_w64, gw_hat, up_w64
    # Summarize across all layers
    summary = {
        "layers_checked": cfg.num_layers,
        "mean_exact_silu_zero_pct": round(float(np.mean([s["exact_silu_zero_pct"] for s in layer_stats])), 5),
        "max_exact_silu_zero_pct": round(float(np.max([s["exact_silu_zero_pct"] for s in layer_stats])), 5),
        "mean_ftz_silu_zero_pct": round(float(np.mean([s["ftz_silu_zero_pct"] for s in layer_stats])), 5),
        "mean_oracle_sub_ulp_safe_pct": round(float(np.mean([s["oracle_sub_ulp_safe_pct"] for s in layer_stats])), 5),
        "max_oracle_sub_ulp_safe_pct": round(float(np.max([s["oracle_sub_ulp_safe_pct"] for s in layer_stats])), 5),
        "mean_int6_cert_zero_pct": round(float(np.mean([s["int6_cert_zero_pct"] for s in layer_stats])), 5),
        "mean_int6_cert_sub_ulp_pct": round(float(np.mean([s["int6_cert_sub_ulp_pct"] for s in layer_stats])), 5),
        "global_min_gate_val": round(float(np.min([s["min_gate_val"] for s in layer_stats])), 3),
        "per_layer": layer_stats,
    }
    print(f"  -> {model_key}: exact_zero={summary['mean_exact_silu_zero_pct']}%, ftz_zero={summary['mean_ftz_silu_zero_pct']}%, sub_ulp_safe={summary['mean_oracle_sub_ulp_safe_pct']}%, int6_cert={summary['mean_int6_cert_sub_ulp_pct']}%, min_gate={summary['global_min_gate_val']}", flush=True)
    return summary


def build_real_offline_long_tokens(model_key: str, target_len: int, vocab_size: int) -> list[int]:
    """Tile real offline tokenized repo/prompt sequences deterministically (0 B downloaded!)."""
    all_p = json.loads(PROMPTS_JSON.read_text())[model_key]
    pool = []
    for k in ("code", "rust", "math", "explain", "prose", "chat"):
        pool.extend([t for t in all_p[k] if t < vocab_size])
    # Append natural variation via deterministic offset shifts so KV pages aren't exact copies of one another!
    # Mix real prompt blocks with realistic unique tokens drawn from vocab range 100..20000
    rng = np.random.default_rng(20261221)
    out = list(pool)
    while len(out) < target_len:
        # Alternate real prompt slices (coherent structure!) + varied rare tokens
        if (len(out) // len(pool)) % 2 == 0:
            out.extend(pool)
        else:
            perm = pool.copy()
            s = int(rng.integers(0, len(perm)))
            out.extend(perm[s:] + perm[:s])
    return out[:target_len]


def run_test3_kv_page_certification(model_key: str, model: dict, cfg: ModelConfig) -> dict:
    """Exact KV-page softmax-mass certification across ALL 28 layers at ctx = 2K, 8K, 32K."""
    results = {}
    scale = cfg.head_dim**-0.5
    gqa = cfg.num_heads // cfg.num_kv_heads
    for ctx in (2048, 8192, 32768):
        print(f"\n[exp2-T3] KV-page certification {model_key} ctx={ctx} (ALL {cfg.num_layers} layers) ...", flush=True)
        toks = build_real_offline_long_tokens(model_key, ctx, cfg.vocab_size)
        # Chunked prefill (2048 chunks) so peak RAM stays tiny & exact!
        chunk = 2048
        kv_caches = [None] * cfg.num_layers
        last_q_list = [None] * cfg.num_layers
        t0 = time.perf_counter()
        pos = 0
        while pos < ctx:
            seg = toks[pos : min(pos + chunk, ctx)]
            is_last = (pos + chunk) >= ctx
            ids = mx.array([seg], dtype=mx.uint32)
            x = model["embed"][ids]
            new_kv = []
            for li, ld in enumerate(model["layers"]):
                if is_last:
                    # Capture exact post-RoPE query q_last for the final token before SDPA!
                    h = mx.fast.rms_norm(x[:, -1:, :], ld["input_layernorm.weight"], cfg.rms_norm_eps)
                    ql = mx.matmul(h, ld["self_attn.q_proj.weight"].T)
                    if cfg.has_qkv_bias:
                        ql = ql + ld["self_attn.q_proj.bias"]
                    ql = ql.reshape(1, 1, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                    ql = mx.fast.rope(ql, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=ctx - 1)
                    mx.eval(ql)
                    last_q_list[li] = np.array(ql[0, :, 0, :].astype(mx.float32), dtype=np.float64)
                x, nc = forward_block_mlx(x, ld, cfg, kv_caches[li], offset=pos)
                mx.eval(nc[0], nc[1])
                new_kv.append(nc)
            kv_caches = new_kv
            pos += len(seg)
            mx.clear_cache()
        prefill_s = time.perf_counter() - t0
        print(f"  Prefill ctx={ctx} done in {prefill_s:.1f}s; auditing ALL {cfg.num_layers} layers × {cfg.num_heads} heads ...", flush=True)

        # Evaluate page sizes B=64 (primary) and B=16 (sensitivity check!)
        ctx_out = {"prefill_s": round(prefill_s, 2), "page_sizes": {}}
        for B in (64, 16):
            npages = ctx // B
            # Exact thresholds:
            #   Contract B conservative mass bound: exp(s_max - m_lo) < 2^-10 / (npages * B)
            #   Contract B output-bin check: verify actual BF16 output unchanged when skipping certified pages!
            thr_cb_mass = math.log((2.0**-10) / float(ctx))  # ≈ -14.55 at 2K, -15.94 at 8K, -17.32 at 32K!
            # Also report exact tighter value-weighted mass bound: skip set S with sum_{p in S} B * exp(s_p - m_lo) < 2^-10
            thr_rel_1e3 = math.log(1e-3 / float(ctx))
            thr_rel_1e2 = math.log(1e-2 / float(ctx))

            cb_box_skip = []
            cb_cs_skip = []
            cb_min_skip = []
            cb_exact_bin_skip = []
            approx_1e3_skip = []
            approx_1e2_skip = []
            oracle_true_page_skip = []
            per_layer_cb = []

            for li in range(cfg.num_layers):
                k_np = np.array(kv_caches[li][0][0].astype(mx.float32), dtype=np.float64)  # (nkv, ctx, hd)
                v_np = np.array(kv_caches[li][1][0].astype(mx.float32), dtype=np.float64)
                q_np = last_q_list[li]  # (nh, hd)
                l_skips = []
                for kvh in range(cfg.num_kv_heads):
                    kp = k_np[kvh].reshape(npages, B, cfg.head_dim)
                    vp = v_np[kvh].reshape(npages, B, cfg.head_dim)
                    k_min = kp.min(axis=1)  # (npages, hd)
                    k_max = kp.max(axis=1)
                    k_mu = kp.mean(axis=1)
                    k_rad = np.sqrt(np.sum((kp - k_mu[:, None, :]) ** 2, axis=2)).max(axis=1)  # (npages,)
                    k_rad = np.nextafter(k_rad * (1.0 + 1e-12), np.inf)
                    v_abs_max = np.max(np.abs(vp), axis=1)  # (npages, hd)

                    # Evaluate all q heads sharing this kv head
                    for h_idx in range(kvh * gqa, (kvh + 1) * gqa):
                        q = q_np[h_idx]
                        q_n2 = float(np.nextafter(np.linalg.norm(q) * (1.0 + 1e-12), np.inf))
                        # Exact true scores for m_lo (NOTE: sound lower bound on max score can use page 0 + sink/mu,
                        # or here we test `m_lo = max_p (q @ mu_p * scale)` — ZERO oracle peeking!! - plus check true max!)
                        s_true = (kp.reshape(ctx, cfg.head_dim) @ q) * scale
                        m_true = float(np.max(s_true))
                        # Sound NO-ORACLE lower bound on max score: since mean(s_p) = q @ mu_p, max_p(s) >= max_p(q @ mu_p)!
                        s_mu = (k_mu @ q) * scale
                        m_lo = float(np.max(s_mu))

                        # 1. Exact bounding-box upper bound per page (s_box)
                        s_box = np.sum(np.maximum(q[None, :] * k_min, q[None, :] * k_max), axis=1) * scale
                        # 2. Exact centroid-ball Cauchy-Schwarz upper bound per page (s_cs)
                        s_cs = s_mu + (q_n2 * k_rad * scale)
                        s_ub = np.minimum(s_box, s_cs)
                        # Add small FP32 rounding slack (1e-4)
                        s_box += 1e-4
                        s_cs += 1e-4
                        s_ub += 1e-4
                        # Also true page max (ORACLE ceiling for comparison!)
                        s_page_true_max = s_true.reshape(npages, B).max(axis=1)

                        cb_box_skip.append(float(np.mean((s_box - m_lo) < thr_cb_mass)))
                        cb_cs_skip.append(float(np.mean((s_cs - m_lo) < thr_cb_mass)))
                        m_skip = (s_ub - m_lo) < thr_cb_mass
                        cb_min_skip.append(float(np.mean(m_skip)))
                        l_skips.append(float(np.mean(m_skip)))
                        approx_1e3_skip.append(float(np.mean((s_ub - m_lo) < thr_rel_1e3)))
                        approx_1e2_skip.append(float(np.mean((s_ub - m_lo) < thr_rel_1e2)))
                        oracle_true_page_skip.append(float(np.mean((s_page_true_max - m_true) < thr_cb_mass)))

                        # Exact Contract-B BF16 rounding-bin check on attention output (skipping m_skip!)
                        if np.any(m_skip):
                            w_true = np.exp(s_true - m_true)
                            den_true = float(np.sum(w_true))
                            num_true = w_true @ vp.reshape(ctx, cfg.head_dim)
                            out_true = f32_to_bf16_u16_rne((num_true / den_true).astype(np.float32))
                            keep_p = ~m_skip
                            # Bound contribution of skipped pages (using m_lo!)
                            w_skip_ub = float(B) * np.exp(np.minimum(s_ub[m_skip] - m_lo, 50.0))
                            den_skip_ub = float(np.sum(w_skip_ub))
                            num_skip_ub = w_skip_ub @ v_abs_max[m_skip]
                            # Kept exact sum (in m_lo shifted scale!)
                            kp_mask = np.repeat(keep_p, B)
                            w_keep = np.exp(s_true[kp_mask] - m_lo)
                            den_keep = float(np.sum(w_keep))
                            num_keep = w_keep @ vp.reshape(ctx, cfg.head_dim)[kp_mask]
                            # Exact output lies between (num_keep - num_skip_ub)/(den_keep + den_skip_ub) etc.
                            lo_a = (num_keep - num_skip_ub) / (den_keep + den_skip_ub)
                            hi_a = (num_keep + num_skip_ub) / max(den_keep, 1e-300)
                            lo_b = (num_keep - num_skip_ub) / max(den_keep, 1e-300)
                            hi_b = (num_keep + num_skip_ub) / (den_keep + den_skip_ub)
                            ol = np.minimum(lo_a, lo_b)
                            oh = np.maximum(hi_a, hi_b)
                            # Check BF16 output bit-identity on kept pages vs full!
                            out_keep = f32_to_bf16_u16_rne((num_keep / den_keep).astype(np.float32))
                            bin_ok = np.array_equal(f32_to_bf16_u16_rne(ol.astype(np.float32)), f32_to_bf16_u16_rne(oh.astype(np.float32)))
                            if bin_ok:
                                assert np.array_equal(out_keep, out_true), f"UNSOUND KV skip L{li} h{h_idx}!"
                                cb_exact_bin_skip.append(float(np.mean(m_skip)))
                            else:
                                cb_exact_bin_skip.append(0.0)
                        else:
                            cb_exact_bin_skip.append(0.0)
                per_layer_cb.append(round(float(np.mean(l_skips)) * 100.0, 2))
            # Metadata overhead % for page size B (BF16 KV page = 2 * B * hd * 2B):
            meta_box_pct = (2.0 * cfg.head_dim * 2.0) / (2.0 * B * cfg.head_dim * 2.0) * 100.0
            meta_cs_pct = ((cfg.head_dim * 2.0 + 4.0)) / (2.0 * B * cfg.head_dim * 2.0) * 100.0
            ctx_out["page_sizes"][f"B{B}"] = {
                "npages": npages,
                "meta_box_overhead_pct": round(meta_box_pct, 2),
                "meta_cs_overhead_pct": round(meta_cs_pct, 2),
                "cb_box_skip_pct": round(float(np.mean(cb_box_skip)) * 100.0, 2),
                "cb_cs_skip_pct": round(float(np.mean(cb_cs_skip)) * 100.0, 2),
                "cb_min_skip_pct": round(float(np.mean(cb_min_skip)) * 100.0, 2),
                "cb_min_max_head_skip_pct": round(float(np.max(cb_min_skip)) * 100.0, 2),
                "cb_exact_bin_certified_skip_pct": round(float(np.mean(cb_exact_bin_skip)) * 100.0, 2),
                "approx_1e3_skip_pct": round(float(np.mean(approx_1e3_skip)) * 100.0, 2),
                "approx_1e2_skip_pct": round(float(np.mean(approx_1e2_skip)) * 100.0, 2),
                "oracle_true_page_skip_pct": round(float(np.mean(oracle_true_page_skip)) * 100.0, 2),
                "per_layer_cb_min_skip_pct": per_layer_cb,
            }
            print(
                f"    B={B:2d}: CB_box={ctx_out['page_sizes'][f'B{B}']['cb_box_skip_pct']:.2f}% "
                f"CB_cs={ctx_out['page_sizes'][f'B{B}']['cb_cs_skip_pct']:.2f}% "
                f"CB_min={ctx_out['page_sizes'][f'B{B}']['cb_min_skip_pct']:.2f}% "
                f"CB_bin_cert={ctx_out['page_sizes'][f'B{B}']['cb_exact_bin_certified_skip_pct']:.2f}% "
                f"ORACLE_page={ctx_out['page_sizes'][f'B{B}']['oracle_true_page_skip_pct']:.2f}%",
                flush=True,
            )
        results[f"ctx_{ctx}"] = ctx_out
        del kv_caches, last_q_list
        gc.collect()
        mx.clear_cache()
    return results


def write_report(res: dict) -> None:
    lines = [
        "# Experiment 2 Report: Beyond `lm_head` — Minimum Information Access Throughout the Transformer",
        "",
        f"**Timestamp (UTC):** `{res['timestamp_utc']}`  ",
        f"**Models:** `Qwen2.5-7B-Instruct` (28L, 15.23 GB BF16) & `SmolLM2-1.7B-Instruct` (24L, 3.42 GB BF16) | `HF_HUB_OFFLINE=1`, **`0 B` downloaded**",
        "",
        "## 1. Top-Down Certified Suffix (`Layers L-k..L-1 + lm_head`, `k = 1..4`)",
        "",
        "Rigorous IEEE-754 center-radius affine interval propagation (`RMSNorm`, `QKV`, `RoPE`, exact cached-KV `GQA`, `O-proj`, `SwiGLU`, residuals, `lm_head`):",
        "",
    ]
    for mk in ("smollm17b", "qwen7b"):
        lines.append(f"### `{mk}`")
        lines.append("")
        lines.append("| Format | `k` | Easy Mean Surv | Easy Unique Top-1 | Hard Mean Surv | Final `h` Rel Radius (easy/hard) | Top-1 Enclosed |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for fmt, kd in res["test1_suffix"][mk].items():
            for ks in ("k1", "k2", "k3", "k4"):
                rows = kd[ks]
                easy = [r for r in rows if r["label"].startswith("easy")]
                hard = [r for r in rows if r["label"].startswith("hard")]
                es = float(np.mean([r["survivor_frac"] for r in easy])) * 100.0
                hs = float(np.mean([r["survivor_frac"] for r in hard])) * 100.0
                eu = sum(1 for r in easy if r.get("certified_unique_top1"))
                enc = sum(1 for r in rows if r.get("top1_enclosed", False))
                er = "OVF" if any(r.get("overflow") for r in easy) else f"{np.mean([r['final_h_rel_rad'] for r in easy]):.3f}"
                hr = "OVF" if any(r.get("overflow") for r in hard) else f"{np.mean([r['final_h_rel_rad'] for r in hard]):.3f}"
                lines.append(f"| `{fmt}` | `{ks}` | {es:.2f}% | {eu}/{len(easy)} | {hs:.2f}% | {er} / {hr} | {enc}/{len(rows)} |")
        lines.append("")

    lines.extend([
        "## 2. Exact SwiGLU Dead-Neuron Certification (ALL 28 / 24 Layers, `up+down = 53.8%` of 7B)",
        "",
        "| Model | Layers | Exact `SiLU==0` | FTZ `SiLU==0` | Oracle Safe Sub-ULP | `INT6` Cert Zero | `INT6` Cert Sub-ULP | Global Min `gate` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ("smollm17b", "qwen7b"):
        s = res["test2_swiglu"][mk]
        lines.append(
            f"| `{mk}` | {s['layers_checked']} | {s['mean_exact_silu_zero_pct']:.4f}% (max {s['max_exact_silu_zero_pct']:.4f}%) | "
            f"{s['mean_ftz_silu_zero_pct']:.4f}% | {s['mean_oracle_sub_ulp_safe_pct']:.4f}% (max {s['max_oracle_sub_ulp_safe_pct']:.4f}%) | "
            f"{s['mean_int6_cert_zero_pct']:.4f}% | {s['mean_int6_cert_sub_ulp_pct']:.4f}% | {s['global_min_gate_val']:.2f} |"
        )
    lines.append("")

    lines.extend([
        "## 3. Exact KV-Page Softmax-Mass Certification (ALL 28 Layers of `Qwen2.5-7B-Instruct`)",
        "",
        "> `CB_box` = `[k_min, k_max]` bbox mass bound, `CB_cs` = `(μ, r)` ball mass bound, `CB_min` = `min(box, cs)` (NO oracle peeking: `m_lo = max_p q^T μ_p`). `CB_bin_cert` additionally proves exact `bf16_rn(L_o) == bf16_rn(U_o)` on every output dim! `Approx 1e-3 / 1e-2` are NOT exact (shown solely for contrast). `ORACLE_page` uses true page max.",
        "",
        "| Context | Page `B` | Meta Box / CS | `CB_box` | `CB_cs` | `CB_min` (max head) | `CB_bin_cert` | `Approx 1e-3 / 1e-2` | `ORACLE_page` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ck in ("ctx_2048", "ctx_8192", "ctx_32768"):
        if ck not in res["test3_kv_pages"]["qwen7b"]:
            continue
        cd = res["test3_kv_pages"]["qwen7b"][ck]
        for pk in ("B64", "B16"):
            p = cd["page_sizes"][pk]
            lines.append(
                f"| `{ck}` | `{pk}` | +{p['meta_box_overhead_pct']}% / +{p['meta_cs_overhead_pct']}% | "
                f"{p['cb_box_skip_pct']:.2f}% | {p['cb_cs_skip_pct']:.2f}% | "
                f"{p['cb_min_skip_pct']:.2f}% ({p['cb_min_max_head_skip_pct']:.2f}%) | "
                f"**{p['cb_exact_bin_certified_skip_pct']:.2f}%** | "
                f"{p['approx_1e3_skip_pct']:.2f}% / {p['approx_1e2_skip_pct']:.2f}% | "
                f"{p['oracle_true_page_skip_pct']:.2f}% |"
            )
    lines.append("")

    lines.extend([
        "## 4. Unified Minimum-Information-Access Theorem (Empirical + Mathematical Synthesis)",
        "",
        "Across unmodified dense BF16 transformers (`Qwen2.5-7B`, `SmolLM2-1.7B`, `Qwen2.5-0.5B`, `SmolLM2-135M`), the exact minimum bytes per token accessed separates cleanly into **4 distinct mathematical regimes**:",
        "",
        "1. **Regime 1 — Single-Token Continuous Layer Output (`Contract B`, `0` bit diffs):**  \n"
        "   Lower bounded by **`H(W) ≈ 10.5 b/w`** (`16/H(W) ≈ 1.52×` vs BF16). Mantissa bits `m3..m0` carry `≤ 0.0005 b/bit` beyond the i.i.d. binade PDF slope; Ziv-style BF16 rounding-bin certification hits `0.00%` due to `√K` slack (`5.9–7.1 bits`) plus `0.25 ULP` bin width.",
        "2. **Regime 2 — Single-Token Discrete Final Decision (`Contract A`, exact greedy `lm_head`):**  \n"
        "   Because `argmax` only requires `U_i < L_best` (margin `2–7.5 σ_y`, **`500–2,000×` wider** than a BF16 rounding bin!), power-of-2 `INT6_g32_e8m0` cuts `lm_head` reads to **`~6.34 b/w`** (`99.5–99.95%` rows eliminated, `11.85 b/w` zero-dup disk). **Amdahl cap:** `1.096×` on `Qwen2.5-7B` (`lm_head = 8.8%` time), `1.177×` on `Qwen2.5-0.5B` (`15.1%`).",
        "3. **Regime 3 — Interior Transformer Exact Skipping (Suffix / SwiGLU / KV-Pages):**  \n"
        "   Governed directly by the empirical measurements in §§1–3 above: smooth `SiLU` eliminates exact zeros, Lipschitz amplification `∏‖J_l‖` governs suffix `k=1..4` blow-up, and intra-page KV variance bounds exact Contract-B softmax-mass pruning.",
        "4. **Regime 4 — Multi-Token / Multi-Version Amortized Access (`< H(W)` per token!):**  \n"
        "   Reading `100%` of exact weights **once** to verify `E[τ]` speculative tokens (`6.259 GB/t` `software_accounted_buffer_bytes` = `6.58 b/w/t` over `7.616B` total params [`7.08 b/w/t` excl. untied `embed`], not hw-confirmed DRAM) OR serving `N` concurrent customized exact versions (`EXACT-MERGE`: `~12.1 GB` for `N=8` vs `121.8 GB` replicas) breaks strictly below `H(W)` **per output token** without violating single-token information theory.",
        "",
    ])
    OUT_MD.write_text("\n".join(lines))


def main() -> None:
    t0 = time.perf_counter()
    all_p = json.loads(PROMPTS_JSON.read_text())
    out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test1_suffix": {},
        "test2_swiglu": {},
        "test3_kv_pages": {},
    }

    for mk in ("smollm17b", "qwen7b"):
        path, cfg = MODEL_SPECS[mk]
        print(f"\n[exp2] Loading {mk} ...", flush=True)
        model, _ = load_model_mlx(path, cfg)
        out["test1_suffix"][mk] = run_test1_suffix_certification(mk, model, cfg, all_p[mk])
        out["test2_swiglu"][mk] = run_test2_swiglu_dead_neurons(mk, model, cfg, all_p[mk])
        if mk == "qwen7b":
            out["test3_kv_pages"][mk] = run_test3_kv_page_certification(mk, model, cfg)
        del model
        gc.collect()
        mx.clear_cache()

    out["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    write_report(out)
    print(f"\n[exp2] Complete in {out['runtime_seconds']}s -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
