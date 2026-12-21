"""Generalized Offline HF `safetensors` BF16 Causal LM Loader & Forward Reference.

Supports standard Hugging Face decoder architectures (Qwen2, Llama, Mistral,
SmolLM2, OLMo2, Gemma2/3, Phi3-split, etc.) purely from `config.json` + local
`*.safetensors` shards (HF_HUB_OFFLINE=1, zero downloads):
  - `q/k/v/o` + `gate/up/down` projections (optional linear biases)
  - optional `self_attn.{q_norm,k_norm}.weight` (OLMo2 / Gemma3)
  - optional `pre_feedforward_layernorm` / `post_feedforward_layernorm` (Gemma2/3)
  - Gemma `+1.0` RMSNorm offset, `silu` / `gelu_pytorch_tanh` / `gelu` MLP act
  - `final_logit_softcapping` / `attn_logit_softcapping`
  - tied or untied `embed_tokens` / `lm_head`
  - `rope_theta` + `rope_scaling` (`linear`, `llama3`, and `yarn`)

Zero-regression on existing `MODEL_SPECS` (`qwen`, `smollm`, `smollm17b`, `qwen7b`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx


@dataclass
class GenericLMConfig:
    model_type: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    rope_scale: float
    tied_embeddings: bool
    has_qkv_bias: bool
    has_o_bias: bool
    hidden_act: str
    gemma_rmsnorm: bool
    final_logit_softcap: float | None
    attn_logit_softcap: float | None
    rope_freqs: mx.array | None = None
    rope_mscale: float = 1.0


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    return 1.0 if scale <= 1.0 else (0.1 * mscale * math.log(scale) + 1.0)


def _build_rope_scaling(d: dict[str, Any], head_dim: int, theta: float) -> tuple[float, mx.array | None, float]:
    """Return `(rope_scale, rope_freqs_periods, rope_mscale)` for `linear`, `llama3`, or `yarn`."""
    rs = d.get("rope_scaling") or {}
    if not isinstance(rs, dict) or not rs:
        return 1.0, None, 1.0
    rtype = str(rs.get("rope_type", rs.get("type", "default"))).lower()
    if rtype == "linear":
        return 1.0 / float(rs.get("factor", 1.0)), None, 1.0
    if rtype == "llama3":
        factor = float(rs["factor"])
        low_f = float(rs["low_freq_factor"])
        high_f = float(rs["high_freq_factor"])
        orig_max = float(rs["original_max_position_embeddings"])
        idx = [float(i) for i in range(0, head_dim, 2)]
        inv_f = [1.0 / (theta ** (i / head_dim)) for i in idx]
        low_wl = orig_max / low_f
        high_wl = orig_max / high_f
        out_inv = []
        for f in inv_f:
            wl = (2.0 * math.pi) / f
            if wl < high_wl:
                out_inv.append(f)
            elif wl > low_wl:
                out_inv.append(f / factor)
            else:
                smooth = (orig_max / wl - low_f) / (high_f - low_f)
                out_inv.append((1.0 - smooth) * (f / factor) + smooth * f)
        freqs = mx.array([1.0 / f for f in out_inv], dtype=mx.float32)
        mx.eval(freqs)
        return 1.0, freqs, 1.0
    if rtype == "yarn":
        factor = float(rs["factor"])
        orig_max = float(rs.get("original_max_position_embeddings", d.get("max_position_embeddings", 2048)))
        beta_fast = float(rs.get("beta_fast", 32.0))
        beta_slow = float(rs.get("beta_slow", 1.0))
        if "mscale" in rs and "mscale_all_dim" in rs:
            mscale = _yarn_mscale(factor, float(rs["mscale"])) / _yarn_mscale(factor, float(rs["mscale_all_dim"]))
        elif "attention_factor" in rs:
            mscale = float(rs["attention_factor"])
        else:
            mscale = _yarn_mscale(factor, float(rs.get("mscale", 1.0)))

        def _corr(n_rot: float) -> float:
            return (head_dim * math.log(orig_max / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(theta))

        low = max(0.0, float(math.floor(_corr(beta_fast))))
        high = min(float(head_dim - 1), float(math.ceil(_corr(beta_slow))))
        if low == high:
            high += 0.001
        out_inv = []
        for j in range(head_dim // 2):
            inv_f = 1.0 / (theta ** ((2.0 * j) / head_dim))
            ramp = min(1.0, max(0.0, (j - low) / (high - low)))
            extrap = 1.0 - ramp
            out_inv.append((inv_f / factor) * (1.0 - extrap) + inv_f * extrap)
        freqs = mx.array([1.0 / f for f in out_inv], dtype=mx.float32)
        mx.eval(freqs)
        return 1.0, freqs, mscale
    return 1.0, None, 1.0


def apply_rope(q: mx.array, k: mx.array, cfg: GenericLMConfig, offset: int) -> tuple[mx.array, mx.array]:
    if cfg.rope_freqs is not None:
        q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=None, scale=1.0, offset=offset, freqs=cfg.rope_freqs)
        k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=None, scale=1.0, offset=offset, freqs=cfg.rope_freqs)
        if cfg.rope_mscale != 1.0:
            s = mx.array(cfg.rope_mscale, dtype=q.dtype)
            q = q * s
            k = k * s
        return q, k
    q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=cfg.rope_scale, offset=offset)
    k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=cfg.rope_scale, offset=offset)
    return q, k


def load_hf_config(model_dir: Path) -> GenericLMConfig:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    raw = json.loads(cfg_path.read_text())
    # Handle multimodal/text_config wrappers (e.g. Gemma3).
    d = raw.get("text_config", raw)
    mtype = str(d.get("model_type", raw.get("model_type", "unknown"))).lower()
    hidden = int(d["hidden_size"])
    n_heads = int(d["num_attention_heads"])
    n_kv = int(d.get("num_key_value_heads", n_heads))
    head_dim = int(d.get("head_dim", hidden // n_heads))
    rope_theta = float(d.get("rope_theta", 10000.0))
    rope_scale, rope_freqs, rope_mscale = _build_rope_scaling(d, head_dim, rope_theta)
    act = str(d.get("hidden_activation", d.get("hidden_act", "silu"))).lower()
    gemma_norm = mtype in ("gemma", "gemma2", "gemma3", "gemma3_text")
    has_qkv_bias = bool(d.get("attention_bias", mtype in ("qwen2", "qwen2_moe")))
    has_o_bias = bool(d.get("attention_bias", False))
    tie = bool(d.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)))
    return GenericLMConfig(
        model_type=mtype,
        num_layers=int(d["num_hidden_layers"]),
        hidden_size=hidden,
        intermediate_size=int(d["intermediate_size"]),
        num_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        vocab_size=int(d["vocab_size"]),
        rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        rope_scale=rope_scale,
        tied_embeddings=tie,
        has_qkv_bias=has_qkv_bias,
        has_o_bias=has_o_bias,
        hidden_act=act,
        gemma_rmsnorm=gemma_norm,
        final_logit_softcap=(float(d["final_logit_softcapping"]) if d.get("final_logit_softcapping") else None),
        attn_logit_softcap=(float(d["attn_logit_softcapping"]) if d.get("attn_logit_softcapping") else None),
        rope_freqs=rope_freqs,
        rope_mscale=rope_mscale,
    )


def strip_key_prefix(name: str) -> str:
    for pref in ("language_model.",):
        if name.startswith(pref):
            name = name[len(pref):]
    return name


def assign_generic_tensor(model: dict[str, Any], name: str, value: Any) -> bool:
    name = strip_key_prefix(name)
    if name == "model.embed_tokens.weight":
        model["embed"] = value
        return True
    if name == "model.norm.weight":
        model["norm"] = value
        return True
    if name == "lm_head.weight":
        model["lm_head"] = value
        return True
    if name.startswith("model.layers."):
        parts = name.split(".", 3)
        li = int(parts[2])
        if li < len(model["layers"]):
            model["layers"][li][parts[3]] = value
            return True
    return False


def rms_norm_cfg(x: mx.array, weight: mx.array, cfg: GenericLMConfig) -> mx.array:
    w = (1.0 + weight.astype(mx.float32)).astype(weight.dtype) if cfg.gemma_rmsnorm else weight
    return mx.fast.rms_norm(x, w, cfg.rms_norm_eps)


def mlp_act(g: mx.array, act: str) -> mx.array:
    if act in ("silu", "swish"):
        return g * mx.sigmoid(g)
    if act in ("gelu_pytorch_tanh", "gelu_new"):
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * g * (1.0 + mx.tanh(c * (g + 0.044715 * g * g * g)))
    if act == "gelu":
        return 0.5 * g * (1.0 + mx.erf(g / math.sqrt(2.0)))
    raise ValueError(f"Unsupported activation: {act}")


def load_hf_model_mlx(model_dir: Path) -> tuple[dict[str, Any], GenericLMConfig, int]:
    cfg = load_hf_config(model_dir)
    model: dict[str, Any] = {"layers": [{} for _ in range(cfg.num_layers)]}
    shards = sorted(model_dir.glob("*.safetensors")) if model_dir.is_dir() else [model_dir]
    orig_bytes = 0
    for sp in shards:
        raw = mx.load(str(sp))
        for k, v in raw.items():
            mx.eval(v)
            if assign_generic_tensor(model, k, v):
                orig_bytes += v.nbytes
        del raw
    return model, cfg, orig_bytes


def apply_sdpa(q: mx.array, k: mx.array, v: mx.array, cfg: GenericLMConfig, l: int, exact_seq: bool = False) -> mx.array:
    scale = cfg.head_dim ** -0.5
    if cfg.attn_logit_softcap is not None:
        # Repeat KV heads for GQA explicit attention when softcapping is requested.
        rep = cfg.num_heads // cfg.num_kv_heads
        if rep > 1:
            k_e = mx.repeat(k, rep, axis=1)
            v_e = mx.repeat(v, rep, axis=1)
        else:
            k_e, v_e = k, v
        sc = (mx.matmul(q.astype(mx.float32), k_e.transpose(0, 1, 3, 2).astype(mx.float32)) * scale)
        sc = cfg.attn_logit_softcap * mx.tanh(sc / cfg.attn_logit_softcap)
        if l > 1:
            tq = l
            tk = k_e.shape[2]
            qi = mx.arange(tk - tq, tk)[:, None]
            ki = mx.arange(tk)[None, :]
            mask = mx.where(ki <= qi, 0.0, -1e9)
            sc = sc + mask[None, None, :, :]
        p = mx.softmax(sc, axis=-1).astype(v_e.dtype)
        return mx.matmul(p, v_e)
    if exact_seq and 1 < l <= 8:
        p_base = k.shape[2] - l
        return mx.concatenate(
            [
                mx.fast.scaled_dot_product_attention(
                    q[:, :, j : j + 1, :],
                    k[:, :, : p_base + j + 1, :],
                    v[:, :, : p_base + j + 1, :],
                    scale=scale,
                    mask=None,
                )
                for j in range(l)
            ],
            axis=2,
        )
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if l > 1 else None)


def forward_hf_mlx(
    input_ids: mx.array,
    model: dict[str, Any],
    cfg: GenericLMConfig,
    kv_caches=None,
    offset: int = 0,
    exact_seq_sdpa: bool = False,
):
    x = model["embed"][input_ids]
    if cfg.gemma_rmsnorm:
        x = x * math.sqrt(float(cfg.hidden_size))
    b, l, _ = x.shape
    new_caches = []
    for i, lay in enumerate(model["layers"]):
        c = kv_caches[i] if kv_caches is not None else None
        h = rms_norm_cfg(x, lay["input_layernorm.weight"], cfg)
        q = mx.matmul(h, lay["self_attn.q_proj.weight"].T)
        k = mx.matmul(h, lay["self_attn.k_proj.weight"].T)
        v = mx.matmul(h, lay["self_attn.v_proj.weight"].T)
        if "self_attn.q_proj.bias" in lay:
            q = q + lay["self_attn.q_proj.bias"]
        if "self_attn.k_proj.bias" in lay:
            k = k + lay["self_attn.k_proj.bias"]
        if "self_attn.v_proj.bias" in lay:
            v = v + lay["self_attn.v_proj.bias"]
        q = q.reshape(b, l, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        if "self_attn.q_norm.weight" in lay:
            q = rms_norm_cfg(q, lay["self_attn.q_norm.weight"], cfg)
        if "self_attn.k_norm.weight" in lay:
            k = rms_norm_cfg(k, lay["self_attn.k_norm.weight"], cfg)
        q, k = apply_rope(q, k, cfg, offset)
        if c is not None:
            k = mx.concatenate([c[0], k], axis=2)
            v = mx.concatenate([c[1], v], axis=2)
        ao = apply_sdpa(q, k, v, cfg, l, exact_seq=exact_seq_sdpa)
        o = mx.matmul(ao.transpose(0, 2, 1, 3).reshape(b, l, cfg.num_heads * cfg.head_dim), lay["self_attn.o_proj.weight"].T)
        if "self_attn.o_proj.bias" in lay:
            o = o + lay["self_attn.o_proj.bias"]
        if "post_attention_layernorm.weight" in lay and "pre_feedforward_layernorm.weight" in lay:
            # Gemma2/3 style post-attention residual norm.
            o = rms_norm_cfg(o, lay["post_attention_layernorm.weight"], cfg)
            x = x + o
            h2 = rms_norm_cfg(x, lay["pre_feedforward_layernorm.weight"], cfg)
        else:
            x = x + o
            h2 = rms_norm_cfg(x, lay["post_attention_layernorm.weight"], cfg)
        g = mx.matmul(h2, lay["mlp.gate_proj.weight"].T)
        u = mx.matmul(h2, lay["mlp.up_proj.weight"].T)
        d = mx.matmul(mlp_act(g, cfg.hidden_act) * u, lay["mlp.down_proj.weight"].T)
        if "post_feedforward_layernorm.weight" in lay:
            d = rms_norm_cfg(d, lay["post_feedforward_layernorm.weight"], cfg)
        x = x + d
        new_caches.append((k, v))
    h_last = rms_norm_cfg(x, model["norm"], cfg)
    logits = mx.matmul(h_last, model.get("lm_head", model["embed"]).T)
    if cfg.final_logit_softcap is not None:
        logits = cfg.final_logit_softcap * mx.tanh(logits / cfg.final_logit_softcap)
    return logits, new_caches
