#!/usr/bin/env python3
"""Unified official baseline harness for Prism Living Weights (Cycle 1+).

Runs standalone in fresh OS processes across all three venvs:
  - .venv-lw        (mlx==0.33.0): mlx_bf16, mlx_bf16_tuned, mlx_q8, mlx_q4,
                                   mlx_mxfp4, prism_rex4_lex, prism_spec_e1m7
  - .venv-comp      (mlx==0.32.2): binade_r4, binade_r4_self_draft, bf16_self_draft,
                                   mlx_bf16 (matched 0.32.2 ref)
  - .venv-comp-nf12 (mlx==0.32.4): nf12, mlx_bf16 (matched 0.32.4 ref)

Zero downloads enforced (`HF_HUB_OFFLINE=1`). Captures exact `footprint -p <pid> -j`
(`bytes per unit`-aware), `vm_stat` swapouts delta, optional `IOReport` GPU-rail
energy (`gpu_rail_only_ioreport_nj`), full prompt logits, and Contract B / Contract A
verification verdicts against a saved sequential M=1 BF16 reference.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LW_DIR = THIS_DIR.parents[1]
REPO_ROOT = LW_DIR.parents[1]
LW_MODELS = REPO_ROOT / "target/lw-models"
PROMPTS_JSON = LW_DIR / "prism_spec/prompts_tokenized.json"
BOUNDS_DIR = LW_DIR / "bounds"
METAL_DIR = LW_DIR / "metal"
SPEC_DIR = LW_DIR / "prism_spec"
EXEC_DIR = THIS_DIR.parent / "exec"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    path: Path
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    rms_eps: float
    rope_theta: float
    tie_embeddings: bool
    has_qkv_bias: bool
    default_prompt: tuple[int, ...]
    rex4_plw_path: Path | None = None
    spec_e1m7_dir: Path | None = None
    model_type: str = "qwen2"
    hidden_act: str = "silu"
    gemma_rmsnorm: bool = False
    has_qk_norm: bool = False
    rope_dims: int = 0
    attn_softcap: float | None = None
    final_softcap: float | None = None
    embed_scale: float = 1.0


MODELS: dict[str, ModelSpec] = {
    "smollm135m": ModelSpec(
        key="smollm135m",
        name="SmolLM2-135M",
        path=REPO_ROOT / "target/holdout-v3-data/hf_smollm2_135m.safetensors",
        n_layers=30,
        hidden=576,
        n_heads=9,
        n_kv_heads=3,
        head_dim=64,
        intermediate=1536,
        vocab=49152,
        rms_eps=1e-5,
        rope_theta=100_000.0,
        tie_embeddings=True,
        has_qkv_bias=False,
        default_prompt=(1, 15043, 1116, 526, 366, 29973, 13, 1002, 338, 263, 1243, 29889, 13, 412),
    ),
    "qwen05b": ModelSpec(
        key="qwen05b",
        name="Qwen2.5-0.5B",
        path=REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors",
        n_layers=24,
        hidden=896,
        n_heads=14,
        n_kv_heads=2,
        head_dim=64,
        intermediate=4864,
        vocab=151936,
        rms_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_embeddings=True,
        has_qkv_bias=True,
        default_prompt=(151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198),
    ),
    "smollm17b": ModelSpec(
        key="smollm17b",
        name="SmolLM2-1.7B-Instruct",
        path=LW_MODELS / "SmolLM2-1.7B-Instruct",
        n_layers=24,
        hidden=2048,
        n_heads=32,
        n_kv_heads=32,
        head_dim=64,
        intermediate=8192,
        vocab=49152,
        rms_eps=1e-5,
        rope_theta=130_000.0,
        tie_embeddings=True,
        has_qkv_bias=False,
        default_prompt=(1, 15043, 1116, 526, 366, 29973, 13, 1002, 338, 263, 1243, 29889, 13, 412),
        rex4_plw_path=LW_MODELS / "SmolLM2-1.7B-Instruct-plw-rex4",
        spec_e1m7_dir=LW_MODELS / "SmolLM2-1.7B-Instruct-spec-e1m7",
    ),
    "qwen7b": ModelSpec(
        key="qwen7b",
        name="Qwen2.5-7B-Instruct",
        path=LW_MODELS / "Qwen2.5-7B-Instruct",
        n_layers=28,
        hidden=3584,
        n_heads=28,
        n_kv_heads=4,
        head_dim=128,
        intermediate=18944,
        vocab=152064,
        rms_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_embeddings=False,
        has_qkv_bias=True,
        default_prompt=(151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198),
        rex4_plw_path=LW_MODELS / "Qwen2.5-7B-Instruct-plw-rex4",
        spec_e1m7_dir=LW_MODELS / "Qwen2.5-7B-Instruct-spec-e1m7",
    ),
}

ARMS = (
    "mlx_bf16",
    "mlx_bf16_tuned",
    "binade_r4",
    "binade_r4_official",
    "binade_r4_self_draft",
    "binade_sd4_official",
    "bf16_self_draft",
    "nf12",
    "nf12_official",
    "prism_rex4_lex",
    "prism_spec_e1m7",
    "mlx_q8",
    "mlx_q4",
    "mlx_mxfp4",
)

ARM_ALIASES: dict[str, str] = {
    "binade_r4_official": "binade_r4",
    "binade_sd4_official": "binade_r4_self_draft",
    "nf12_official": "nf12",
}

LOSSY_ARMS = {"mlx_q8", "mlx_q4", "mlx_mxfp4"}

EXACTNESS_CONTRACTS: dict[str, str] = {
    "mlx_bf16": "contract_b_ref",
    "mlx_bf16_tuned": "contract_b_exact",
    "binade_r4": "contract_b_exact",
    "binade_r4_self_draft": "contract_b_gemv_wide_only",
    "bf16_self_draft": "contract_b_gemv_wide_only",
    "nf12": "non_identical",
    "prism_rex4_lex": "contract_b_exact",
    "prism_spec_e1m7": "contract_b_exact_decode",
    "mlx_q8": "lossy",
    "mlx_q4": "lossy",
    "mlx_mxfp4": "lossy",
}


def load_model_spec_from_dir(model_dir: Path) -> ModelSpec:
    """Build a ModelSpec from any standard HF causal-LM directory (Llama/Mistral/Qwen/OLMo2/Gemma2-3)."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    cfg = json.loads(cfg_path.read_text())
    mtype = str(cfg.get("model_type", "llama")).lower()
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim") or (hidden // n_heads))
    rope_params = cfg.get("rope_parameters") or {}
    rope_theta = float(cfg.get("rope_theta") or rope_params.get("rope_theta") or 10_000.0)
    partial = float(cfg.get("partial_rotary_factor", 1.0))
    rope_dims = int(head_dim * partial) if partial < 1.0 else head_dim
    gemma_norm = mtype in ("gemma2", "gemma3", "gemma3_text")
    act = str(cfg.get("hidden_activation") or cfg.get("hidden_act") or "silu").lower()
    embed_scale = float(hidden**0.5) if gemma_norm else 1.0
    # Collect all tensor keys via index JSON (preferred) or all shard headers
    import struct

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        all_keys = set(json.loads(index_path.read_text()).get("weight_map", {}).keys())
    else:
        all_keys = set()
        for shard in list_shards(model_dir):
            with shard.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                all_keys.update(json.loads(f.read(hlen)).keys())
    has_bias = bool(cfg.get("attention_bias", False)) or "model.layers.0.self_attn.q_proj.bias" in all_keys
    has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in all_keys
    tie = bool(cfg.get("tie_word_embeddings", "lm_head.weight" not in all_keys))
    vocab = int(cfg["vocab_size"])
    default_p = tuple((i * 131 + 17) % vocab for i in range(1, 15))
    return ModelSpec(
        key=model_dir.name.lower().replace(" ", "_"),
        name=model_dir.name,
        path=model_dir,
        n_layers=int(cfg["num_hidden_layers"]),
        hidden=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        intermediate=int(cfg["intermediate_size"]),
        vocab=vocab,
        rms_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        tie_embeddings=tie,
        has_qkv_bias=has_bias,
        default_prompt=default_p,
        model_type=mtype,
        hidden_act=act,
        gemma_rmsnorm=gemma_norm,
        has_qk_norm=has_qk_norm,
        rope_dims=rope_dims,
        attn_softcap=float(cfg["attn_logit_softcapping"]) if cfg.get("attn_logit_softcapping") else None,
        final_softcap=float(cfg["final_logit_softcapping"]) if cfg.get("final_logit_softcapping") else None,
        embed_scale=embed_scale,
    )

EXACTNESS_TAGS: dict[str, str] = {
    "mlx_bf16": "REFERENCE_SEQ_M1_BF16",
    "mlx_bf16_tuned": "EXACT_VS_SEQ_M1_BF16_B1 (b=4 may tie-flip via gemv_wide)",
    "binade_r4": "EXACT_VS_SEQ_M1_BF16_CONTRACT_B",
    "binade_r4_self_draft": "NONEXACT_VS_SEQ_M1 (gemv_wide_only; 16.57-16.59 b/w > BF16)",
    "bf16_self_draft": "NONEXACT_VS_SEQ_M1 (gemv_wide_only)",
    "nf12": "NON_IDENTICAL_FAILS_CONTRACT_A_B",
    "prism_rex4_lex": "EXACT_VS_SEQ_M1_BF16_CONTRACT_B",
    "prism_spec_e1m7": "EXACT_VS_SEQ_M1_BF16_DECODE (M>1 prefill uses L32_e4_fma)",
    "mlx_q8": "LOSSY_EXCLUDED_FROM_EXACT_LEADERBOARDS",
    "mlx_q4": "LOSSY_EXCLUDED_FROM_EXACT_LEADERBOARDS",
    "mlx_mxfp4": "LOSSY_EXCLUDED_FROM_EXACT_LEADERBOARDS",
}


def list_shards(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors found at {path}")
    return shards


def get_prompts(spec: ModelSpec, prompt_set: str) -> dict[str, list[int]]:
    if prompt_set == "default":
        return {"default": list(spec.default_prompt)}
    data = json.loads(PROMPTS_JSON.read_text())
    src_key = "smollm17b" if "smollm" in spec.key else "qwen7b"
    prompts: dict[str, list[int]] = {}
    for name, ids in data[src_key].items():
        if any(tok >= spec.vocab for tok in ids):
            raise ValueError(f"Prompt {name} contains token >= vocab {spec.vocab}")
        prompts[name] = list(ids)
    return prompts


def sample_footprint() -> dict[str, int]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(os.getpid()), "-j", str(jp)], check=True, capture_output=True)
        payload = json.loads(jp.read_text())
    finally:
        jp.unlink(missing_ok=True)
    bpu = int(payload.get("bytes per unit", 1))
    proc = payload["processes"][0]
    cats = proc.get("categories", {})
    aux = proc.get("auxiliary", {})
    return {
        "phys_footprint_bytes": int(proc["footprint"]) * bpu,
        "phys_footprint_peak_bytes": int(aux.get("phys_footprint_peak", proc["footprint"])) * bpu,
        "malloc_dirty_bytes": sum(int(v.get("dirty", 0)) * bpu for k, v in cats.items() if k.startswith("Malloc")),
        "graphics_dirty_bytes": sum(
            int(v.get("dirty", 0)) * bpu for k, v in cats.items() if "IOAccelerator" in k or "(graphics)" in k
        ),
    }


def sample_vm_stat() -> dict[str, int]:
    out = subprocess.run(["vm_stat"], check=True, capture_output=True, text=True).stdout
    m_ps = re.search(r"page size of (\d+) bytes", out)
    ps = int(m_ps.group(1)) if m_ps else 16384

    def grab(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)", out)
        return int(m.group(1)) if m else 0

    return {
        "page_size": ps,
        "compressor_pages": grab("Pages occupied by compressor"),
        "swapins": grab("Swapins"),
        "swapouts": grab("Swapouts"),
        "pageouts": grab("Pageouts"),
    }


def bf16_ulp_ordered(u: np.ndarray) -> np.ndarray:
    ui = u.astype(np.int32)
    return np.where((ui & 0x8000) != 0, 0x8000 - (ui & 0x7FFF), 0x8000 + ui)


def compare_logits(ref_u16: np.ndarray, cand_u16: np.ndarray) -> dict[str, Any]:
    bit_diffs = int(np.count_nonzero(ref_u16 != cand_u16))
    r_f = (ref_u16.astype(np.uint32) << 16).view(np.float32)
    c_f = (cand_u16.astype(np.uint32) << 16).view(np.float32)
    both_fin = np.isfinite(r_f) & np.isfinite(c_f)
    ulp = np.abs(bf16_ulp_ordered(ref_u16[both_fin]) - bf16_ulp_ordered(cand_u16[both_fin]))
    abs_diff = np.abs(r_f[both_fin] - c_f[both_fin])
    r2 = r_f.reshape(-1, r_f.shape[-1])
    c2 = c_f.reshape(-1, c_f.shape[-1])
    ftz_thresh = np.float32(2.0**-126)
    t1_r = np.argmax(np.where(np.abs(r2) < ftz_thresh, np.float32(0.0), r2), axis=-1)
    t1_c = np.argmax(np.where(np.abs(c2) < ftz_thresh, np.float32(0.0), c2), axis=-1)
    cosines = []
    for rv, cv in zip(r2, c2):
        rn = float(np.linalg.norm(rv))
        cn = float(np.linalg.norm(cv))
        cosines.append(float(np.dot(rv, cv) / max(rn * cn, 1e-12)))
    return {
        "total_elems": int(ref_u16.size),
        "bit_diffs": bit_diffs,
        "nonfinite_mismatches": int(np.count_nonzero(np.isfinite(r_f) != np.isfinite(c_f))),
        "max_ulp_diff": int(ulp.max()) if ulp.size else 0,
        "max_abs_diff": float(abs_diff.max()) if abs_diff.size else 0.0,
        "mean_abs_diff": float(abs_diff.mean()) if abs_diff.size else 0.0,
        "min_cosine": min(cosines) if cosines else 1.0,
        "mean_cosine": float(np.mean(cosines)) if cosines else 1.0,
        "top1_match_count": int(np.count_nonzero(t1_r == t1_c)),
        "top1_total": int(t1_r.size),
        "top1_agree_pct": round(100.0 * float(np.mean(t1_r == t1_c)), 4),
        "bit_exact": bit_diffs == 0,
    }


def _binade_r4_encode_tensor(v: mx.array, is_embed: bool, bfmt: Any, br4: Any) -> tuple[Any, int]:
    u = np.asarray(v.view(mx.uint16))
    n, k = u.shape
    raw = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
    exps = ((u >> 7) & 0xFF).astype(np.uint8)
    table, rank_map = bfmt.rank_table(np.bincount(exps.ravel(), minlength=256))
    ranks = rank_map[exps]
    tiles = -(-k // bfmt.TILE)
    pad = -k % bfmt.TILE
    c_rows = max(1, (1 << 20) // k)
    codes_p, flags_p, esc_p, pr_p = [], [], [], []
    for r0 in range(0, n, c_rows):
        r1 = min(n, r0 + c_rows)
        rk = ranks[r0:r1]
        if pad:
            rk = np.concatenate([rk, np.zeros((r1 - r0, pad), np.uint8)], axis=1)
        rt = rk.reshape(-1, bfmt.TILE)
        q = np.minimum(rt, 15).astype(np.uint16).reshape(-1, 32, 4)
        codes_p.append((q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).reshape(-1))
        hit = rt >= 15
        pt = hit.sum(axis=1)
        flags_p.append((pt > 0).astype(np.uint8))
        pr_p.append(pt.reshape(r1 - r0, tiles).sum(axis=1))
        if pt.any():
            esc_p.append(table[rt[hit]])
    per_row = np.concatenate(pr_p)
    arrs = {
        "raw": mx.array(raw),
        "table": mx.array(table),
        "codes": mx.array(np.concatenate(codes_p)),
        "flags": mx.array(np.concatenate(flags_p)),
        "esc": mx.array(np.concatenate(esc_p + [np.zeros(1, np.uint8)])),
        "row_esc": mx.array((np.cumsum(per_row) - per_row).astype(np.uint32)),
        "shape": (n, k),
    }
    mx.eval(*[x for x in arrs.values() if isinstance(x, mx.array)])
    nbytes = sum(x.nbytes for x in arrs.values() if isinstance(x, mx.array))
    mod = br4.R4Embedding(arrs) if is_embed else br4.R4Linear(arrs)
    return mod, nbytes


def _load_binade_cache(cache_dir: Path, br4: Any) -> tuple[dict[str, Any], int, int]:
    meta = json.loads((cache_dir / "manifest.json").read_text())
    manifest = meta["manifest"]
    weights: dict[str, Any] = {}
    eval_list = []
    for s_idx in range(meta["shards"]):
        sd = mx.load(str(cache_dir / f"shard_{s_idx}.safetensors"))
        for k, info in manifest.items():
            if info["shard"] != s_idx:
                continue
            if info["kind"] == "r4":
                a = {ak: sd[f"{k}__{ak}"] for ak in ("raw", "table", "codes", "flags", "esc", "row_esc")}
                a["shape"] = tuple(info["shape"])
                eval_list.extend(v for v in a.values() if isinstance(v, mx.array))
                weights[k] = br4.R4Embedding(a) if k == "model.embed_tokens.weight" else br4.R4Linear(a)
            else:
                arr = sd[k]
                eval_list.append(arr)
                weights[k] = arr
        del sd
    mx.eval(*eval_list)
    return weights, int(meta["orig_bytes"]), int(meta["resident_bytes"])


def _build_q4_draft_from_weights(weights: dict[str, Any], arm: str) -> tuple[dict[str, Any], int]:
    """Match binade.mlx.draft.build_draft(): Q4_G64 affine copy of every 2D matrix, norms shared."""
    draft: dict[str, Any] = {}
    draft_only_bytes = 0
    for k, val in weights.items():
        if hasattr(val, "dense"):
            w = val.dense()
            q, s, b = mx.quantize(w, group_size=64, bits=4)
            mx.eval(q, s, b)
            draft_only_bytes += q.nbytes + s.nbytes + b.nbytes
            draft[k] = (q, s, b)
            del w
            mx.clear_cache()
        elif isinstance(val, mx.array) and val.ndim == 2 and val.dtype == mx.bfloat16:
            q, s, b = mx.quantize(val, group_size=64, bits=4)
            mx.eval(q, s, b)
            draft_only_bytes += q.nbytes + s.nbytes + b.nbytes
            draft[k] = (q, s, b)
            mx.clear_cache()
        else:
            draft[k] = val
    return draft, draft_only_bytes


def load_weights_for_arm(
    spec: ModelSpec,
    arm: str,
    binade_cache_dir: str,
    wire: bool,
    cache_limit_gb: float | None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    if cache_limit_gb is not None:
        mx.set_cache_limit(int(cache_limit_gb * (1024**3)))
    if wire and mx.metal.is_available():
        mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))

    t0 = time.perf_counter()
    convert_s = 0.0
    draft: dict[str, Any] | None = None
    draft_bytes = 0
    hw_notes: dict[str, Any] = {}

    if arm == "prism_rex4_lex":
        sys.path.insert(0, str(METAL_DIR))
        from living_llm import MODEL_SPECS, load_model_plw, load_model_rex

        _, p_cfg = MODEL_SPECS[spec.key.replace("smollm135m", "smollm").replace("qwen05b", "qwen")]
        if spec.rex4_plw_path and spec.rex4_plw_path.exists():
            w, orig_b, res_b = load_model_plw(spec.rex4_plw_path, p_cfg)
            src = str(spec.rex4_plw_path)
        else:
            w, orig_b, res_b = load_model_rex(spec.path, p_cfg, "rex4")
            src = f"in-process:{spec.path}"
        mx.synchronize()
        return w, None, {
            "source": src,
            "orig_bytes": orig_b,
            "resident_bytes": res_b,
            "draft_added_bytes": 0,
            "bpw_total": round(16.0 * res_b / orig_b, 4),
            "saved_pct": round(100.0 * (1.0 - res_b / orig_b), 4),
            "load_s": round(time.perf_counter() - t0, 3),
            "hw_notes": hw_notes,
        }

    if arm == "prism_spec_e1m7":
        if not spec.spec_e1m7_dir or not spec.spec_e1m7_dir.exists():
            raise FileNotFoundError(f"No prepacked PRISM-SPEC e1m7 dir for {spec.key}")
        sys.path.insert(0, str(SPEC_DIR))
        sys.path.insert(0, str(METAL_DIR))
        from bench_e2e_prism_spec import load_spec_model_cached
        from living_llm import MODEL_SPECS

        _, p_cfg = MODEL_SPECS[spec.key.replace("smollm135m", "smollm").replace("qwen05b", "qwen")]
        w, orig_b, res_b, _ = load_spec_model_cached(spec.spec_e1m7_dir, p_cfg, "mxfp4-e1m7")
        mx.synchronize()
        return w, None, {
            "source": str(spec.spec_e1m7_dir),
            "orig_bytes": orig_b,
            "resident_bytes": res_b,
            "draft_added_bytes": 0,
            "bpw_total": round(16.0 * res_b / orig_b, 4),
            "saved_pct": round(100.0 * (1.0 - res_b / orig_b), 4),
            "load_s": round(time.perf_counter() - t0, 3),
            "hw_notes": hw_notes,
        }

    bfmt = br4 = nm = None
    if arm in ("binade_r4", "binade_r4_self_draft"):
        import binade.format as bfmt
        import binade.mlx.r4 as br4

        hw_notes["binade_device"] = list(br4._device())
        hw_notes["binade_use_matvec"] = br4.use_matvec(spec.hidden, spec.hidden)
        hw_notes["binade_use_wide_m4"] = br4.use_wide((1, 4, spec.hidden), spec.hidden, spec.hidden)
        hw_notes["binade_use_mma_m16"] = br4.use_mma(16, spec.hidden, spec.hidden)
    elif arm == "nf12":
        import nf12
        import nf12.mlx as nm

        hw_notes["nf12_dunder_version"] = nf12.__version__

    if arm in ("binade_r4", "binade_r4_self_draft") and binade_cache_dir:
        w, orig_b, res_b = _load_binade_cache(Path(binade_cache_dir), br4)
        src = f"binade_cache:{binade_cache_dir}"
    else:
        w = {}
        orig_b = res_b = 0
        src = str(spec.path)
        for shard in list_shards(spec.path):
            sd = mx.load(str(shard))
            for k, v in sd.items():
                orig_b += v.nbytes
                if v.ndim == 2 and v.dtype == mx.bfloat16:
                    if arm in ("mlx_bf16", "mlx_bf16_tuned", "bf16_self_draft"):
                        mx.eval(v)
                        w[k] = v
                        res_b += v.nbytes
                    elif arm in ("binade_r4", "binade_r4_self_draft"):
                        tc0 = time.perf_counter()
                        mod, nb = _binade_r4_encode_tensor(v, k == "model.embed_tokens.weight", bfmt, br4)
                        convert_s += time.perf_counter() - tc0
                        w[k] = mod
                        res_b += nb
                    elif arm == "nf12":
                        tc0 = time.perf_counter()
                        nw = nm.encode(v)
                        convert_s += time.perf_counter() - tc0
                        w[k] = nw
                        res_b += nw.nbytes
                    elif arm in ("mlx_q8", "mlx_q4"):
                        bits = 8 if arm == "mlx_q8" else 4
                        tc0 = time.perf_counter()
                        wq, s, b = mx.quantize(v, group_size=64, bits=bits)
                        mx.eval(wq, s, b)
                        convert_s += time.perf_counter() - tc0
                        w[k] = (wq, s, b)
                        res_b += wq.nbytes + s.nbytes + b.nbytes
                    elif arm == "mlx_mxfp4":
                        tc0 = time.perf_counter()
                        wq, s = mx.quantize(v, mode="mxfp4")
                        mx.eval(wq, s)
                        convert_s += time.perf_counter() - tc0
                        w[k] = (wq, s)
                        res_b += wq.nbytes + s.nbytes
                    else:
                        raise ValueError(f"Unknown arm: {arm}")
                else:
                    mx.eval(v)
                    w[k] = v
                    res_b += v.nbytes
            del sd
            gc.collect()
            mx.clear_cache()

    if arm in ("binade_r4_self_draft", "bf16_self_draft"):
        tc0 = time.perf_counter()
        draft, draft_bytes = _build_q4_draft_from_weights(w, arm)
        convert_s += time.perf_counter() - tc0
        res_b += draft_bytes

    mx.synchronize()
    return w, draft, {
        "source": src,
        "orig_bytes": orig_b,
        "resident_bytes": res_b,
        "draft_added_bytes": draft_bytes,
        "bpw_total": round(16.0 * res_b / orig_b, 4),
        "saved_pct": round(100.0 * (1.0 - res_b / orig_b), 4),
        "load_s": round(time.perf_counter() - t0, 3),
        "convert_s": round(convert_s, 3),
        "hw_notes": hw_notes,
    }


def make_forward(spec: ModelSpec, w: dict[str, Any], arm: str):
    nm = None
    if arm == "nf12":
        import nf12.mlx as nm

    def lin(x: mx.array, k: str) -> mx.array:
        if arm in ("mlx_bf16", "mlx_bf16_tuned", "bf16_self_draft"):
            return mx.matmul(x, w[k].T)
        if arm in ("binade_r4", "binade_r4_self_draft"):
            m = w[k]
            return m.as_linear(x) if hasattr(m, "as_linear") else m(x)
        if arm == "nf12":
            return nm.linear(x, w[k])
        if arm in ("mlx_q8", "mlx_q4"):
            bits = 8 if arm == "mlx_q8" else 4
            wq, s, b = w[k]
            return mx.quantized_matmul(x, wq, scales=s, biases=b, transpose=True, group_size=64, bits=bits)
        if arm == "mlx_mxfp4":
            wq, s = w[k]
            return mx.quantized_matmul(x, wq, scales=s, transpose=True, mode="mxfp4")
        raise ValueError(f"Unsupported linear arm: {arm}")

    def emb(ids: mx.array) -> mx.array:
        k = "model.embed_tokens.weight"
        if arm in ("mlx_bf16", "mlx_bf16_tuned", "bf16_self_draft"):
            return w[k][ids]
        if arm in ("binade_r4", "binade_r4_self_draft"):
            return w[k](ids)
        if arm == "nf12":
            return nm.embedding(ids, w[k])
        if arm in ("mlx_q8", "mlx_q4"):
            bits = 8 if arm == "mlx_q8" else 4
            wq, s, b = w[k]
            return mx.dequantize(wq[ids], scales=s[ids], biases=b[ids], group_size=64, bits=bits)
        if arm == "mlx_mxfp4":
            wq, s = w[k]
            return mx.dequantize(wq[ids], scales=s[ids], mode="mxfp4")
        raise ValueError(f"Unsupported embed arm: {arm}")

    lm_key = "model.embed_tokens.weight" if spec.tie_embeddings else "lm_head.weight"
    rope_dims = spec.rope_dims or spec.head_dim

    def rms_norm(x: mx.array, weight: mx.array) -> mx.array:
        nw = (mx.array(1.0, dtype=weight.dtype) + weight) if spec.gemma_rmsnorm else weight
        return mx.fast.rms_norm(x, nw, spec.rms_eps)

    def forward(ids: mx.array, kv_cache: list | None = None, offset: int = 0):
        b, t = ids.shape
        h = emb(ids)
        if spec.embed_scale != 1.0:
            h = h * mx.array(spec.embed_scale, dtype=h.dtype)
        kv_out = []
        for i in range(spec.n_layers):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"])
            q = lin(xn, f"{p}.self_attn.q_proj.weight")
            k = lin(xn, f"{p}.self_attn.k_proj.weight")
            v = lin(xn, f"{p}.self_attn.v_proj.weight")
            if spec.has_qkv_bias:
                q = q + w[f"{p}.self_attn.q_proj.bias"]
                k = k + w[f"{p}.self_attn.k_proj.bias"]
                v = v + w[f"{p}.self_attn.v_proj.bias"]
            q = q.reshape(b, t, spec.n_heads, spec.head_dim)
            k = k.reshape(b, t, spec.n_kv_heads, spec.head_dim)
            v = v.reshape(b, t, spec.n_kv_heads, spec.head_dim)
            if spec.has_qk_norm:
                q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"])
                k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"])
            q = q.transpose(0, 2, 1, 3)
            k = k.transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, rope_dims, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            k = mx.fast.rope(k, rope_dims, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            if kv_cache is not None and kv_cache[i] is not None:
                k = mx.concatenate([kv_cache[i][0], k], axis=2)
                v = mx.concatenate([kv_cache[i][1], v], axis=2)
            kv_out.append((k, v))
            ao = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=spec.head_dim**-0.5, mask="causal" if t > 1 else None
            )
            ao = ao.transpose(0, 2, 1, 3).reshape(b, t, spec.n_heads * spec.head_dim)
            attn_out = lin(ao, f"{p}.self_attn.o_proj.weight")
            if f"{p}.post_attention_layernorm.weight" in w and f"{p}.pre_feedforward_layernorm.weight" in w:
                h = h + rms_norm(attn_out, w[f"{p}.post_attention_layernorm.weight"])
                hn = rms_norm(h, w[f"{p}.pre_feedforward_layernorm.weight"])
            else:
                h = h + attn_out
                hn = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"])
            g = lin(hn, f"{p}.mlp.gate_proj.weight")
            u = lin(hn, f"{p}.mlp.up_proj.weight")
            if "gelu" in spec.hidden_act:
                act = 0.5 * g * (1.0 + mx.tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
            else:
                act = g * mx.sigmoid(g)
            mlp_out = lin(act * u, f"{p}.mlp.down_proj.weight")
            if f"{p}.post_feedforward_layernorm.weight" in w:
                mlp_out = rms_norm(mlp_out, w[f"{p}.post_feedforward_layernorm.weight"])
            h = h + mlp_out
        h = rms_norm(h, w["model.norm.weight"])
        logits = lin(h, lm_key)
        if spec.final_softcap:
            sc = mx.array(spec.final_softcap, dtype=logits.dtype)
            logits = mx.tanh(logits / sc) * sc
        return logits, kv_out

    return forward


def make_static_kv_step(spec: ModelSpec, w: dict[str, Any], max_seq: int, use_compile: bool):
    """Exact BF16 decode step using preallocated static KV cache + optional mx.compile."""
    lm_key = "model.embed_tokens.weight" if spec.tie_embeddings else "lm_head.weight"
    positions = mx.arange(max_seq, dtype=mx.int32)[None, None, :, None]

    def step(tok: mx.array, pos: mx.array, ks: list[mx.array], vs: list[mx.array]):
        b = tok.shape[0]
        h = w["model.embed_tokens.weight"][tok]
        offset = int(pos.item()) if not use_compile else pos
        new_ks, new_vs = [], []
        mask = mx.where(positions <= pos, mx.zeros((1, 1, max_seq, 1), dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16))
        attn_mask = mask.transpose(0, 1, 3, 2)  # (1, 1, 1, max_seq)
        for i in range(spec.n_layers):
            p = f"model.layers.{i}"
            xn = mx.fast.rms_norm(h, w[f"{p}.input_layernorm.weight"], spec.rms_eps)
            q = mx.matmul(xn, w[f"{p}.self_attn.q_proj.weight"].T)
            k = mx.matmul(xn, w[f"{p}.self_attn.k_proj.weight"].T)
            v = mx.matmul(xn, w[f"{p}.self_attn.v_proj.weight"].T)
            if spec.has_qkv_bias:
                q = q + w[f"{p}.self_attn.q_proj.bias"]
                k = k + w[f"{p}.self_attn.k_proj.bias"]
                v = v + w[f"{p}.self_attn.v_proj.bias"]
            q = q.reshape(b, 1, spec.n_heads, spec.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, 1, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, 1, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            k = mx.fast.rope(k, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            slot = positions == pos
            kb = mx.where(slot, k, ks[i])
            vb = mx.where(slot, v, vs[i])
            new_ks.append(kb)
            new_vs.append(vb)
            ao = mx.fast.scaled_dot_product_attention(q, kb, vb, scale=spec.head_dim**-0.5, mask=attn_mask)
            ao = ao.transpose(0, 2, 1, 3).reshape(b, 1, spec.n_heads * spec.head_dim)
            h = h + mx.matmul(ao, w[f"{p}.self_attn.o_proj.weight"].T)
            hn = mx.fast.rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], spec.rms_eps)
            g = mx.matmul(hn, w[f"{p}.mlp.gate_proj.weight"].T)
            u = mx.matmul(hn, w[f"{p}.mlp.up_proj.weight"].T)
            h = h + mx.matmul(g * mx.sigmoid(g) * u, w[f"{p}.mlp.down_proj.weight"].T)
        h = mx.fast.rms_norm(h, w["model.norm.weight"], spec.rms_eps)
        return mx.matmul(h, w[lm_key].T), new_ks, new_vs

    return mx.compile(step) if use_compile else step


def _run_spec_decode(
    target_fwd,
    draft_fwd,
    prompt_ids: list[int],
    k_draft: int,
    max_new: int,
) -> dict[str, Any]:
    """Exact replica of binade.mlx.draft.speculative_greedy()."""
    p_arr = mx.array([prompt_ids], dtype=mx.uint32)
    if len(prompt_ids) > 1:
        _, mc = target_fwd(p_arr[:, :-1], None, 0)
        _, dc = draft_fwd(p_arr[:, :-1], None, 0)
        mx.eval([x for pair in mc for x in pair], [x for pair in dc for x in pair])
    else:
        mc = dc = None
    y = p_arr[0, -1:]
    pending = [y]
    out_ids: list[int] = []
    draft_accepted = 0
    steps = 0
    t_draft = 0.0
    t_verify = 0.0
    mx.synchronize()
    t_start = time.perf_counter()
    pos_m = len(prompt_ids) - 1
    pos_d = len(prompt_ids) - 1
    while len(out_ids) < max_new:
        k = min(k_draft, max_new - len(out_ids))
        td0 = time.perf_counter()
        for tok in pending[:-1]:
            _, dc = draft_fwd(tok[None], dc, pos_d)
            pos_d += 1
        d_tok = pending[-1]
        drafts = []
        for _ in range(k):
            dlg, dc = draft_fwd(d_tok[None], dc, pos_d)
            pos_d += 1
            d_tok = mx.argmax(dlg[0, -1:], axis=-1).astype(mx.uint32)
            mx.async_eval(d_tok)
            drafts.append(d_tok)
        dt = mx.concatenate(drafts) if drafts else mx.array([], dtype=mx.uint32)
        mx.eval(dt)
        t_draft += time.perf_counter() - td0

        tv0 = time.perf_counter()
        verify_in = mx.concatenate([y, dt])[None]
        tlg, mc = target_fwd(verify_in, mc, pos_m)
        tokens = mx.argmax(tlg[0], axis=-1).astype(mx.uint32)
        mx.eval(tokens)
        t_verify += time.perf_counter() - tv0

        want = tokens.tolist()
        got = dt.tolist()
        n = 0
        while n < k and want[n] == got[n]:
            n += 1
        for i in range(n):
            out_ids.append(want[i])
            draft_accepted += 1
        if len(out_ids) < max_new:
            out_ids.append(want[n])
        steps += 1
        trim = k - n
        if trim > 0:
            mc = [(ck[:, :, :-trim, :], cv[:, :, :-trim, :]) for ck, cv in mc]
        pos_m += 1 + n
        d_trim = max(k - n - 1, 0)
        if d_trim > 0:
            dc = [(ck[:, :, :-d_trim, :], cv[:, :, :-d_trim, :]) for ck, cv in dc]
            pos_d -= d_trim
        y = mx.array([want[n]], dtype=mx.uint32)
        pending = [dt[-1:], y] if n == k and k > 0 else [y]
    mx.synchronize()
    total_s = time.perf_counter() - t_start
    return {
        "gen_ids": out_ids,
        "decode_s": total_s,
        "decode_tok_per_s": round(len(out_ids) / total_s, 2) if total_s > 0 else 0.0,
        "steps": steps,
        "draft_accepted": draft_accepted,
        "draft_share": round(draft_accepted / max(len(out_ids), 1), 4),
        "accepted_per_step": round(draft_accepted / max(steps, 1), 4),
        "draft_s": round(t_draft, 4),
        "verify_s": round(t_verify, 4),
    }


def _maybe_energy_start(enabled: bool, idle_probe_sec: float = 0.25):
    if not enabled:
        return None
    if str(EXEC_DIR) not in sys.path:
        sys.path.insert(0, str(EXEC_DIR))
    from diagnose_energy_prefill import GpuTelemetry

    tel = GpuTelemetry()
    idle_w = None
    if idle_probe_sec > 0:
        s_i0 = tel.snap()
        time.sleep(idle_probe_sec)
        idle_d = tel.delta(s_i0, tel.snap())
        idle_w = float(idle_d.get("gpu_w", 0.0))
    return (tel, tel.snap(), idle_w)


def _maybe_energy_stop(state: Any, n_tokens: int) -> dict[str, Any] | None:
    if state is None:
        return None
    tel, s0, idle_w = state
    d = tel.delta(s0, tel.snap())
    gpu_j = float(d.get("gpu_j", 0.0))
    dt = float(d.get("dt_s", 0.0))
    above_idle_j = max(0.0, gpu_j - idle_w * dt) if idle_w is not None else None
    p13 = d.get("pstate_pct_active", {}).get("P13")
    return {
        "measurement_scope": "gpu_rail_only_ioreport_nj",
        "gpu_energy_j": round(gpu_j, 6),
        "gpu_watts_mean": round(float(d.get("gpu_w", 0.0)), 3),
        "idle_gpu_watts": round(idle_w, 3) if idle_w is not None else None,
        "gpu_mj_per_tok": round(1000.0 * gpu_j / max(n_tokens, 1), 2),
        "gpu_mj_per_tok_above_idle": round(1000.0 * above_idle_j / max(n_tokens, 1), 2) if above_idle_j is not None else None,
        "p13_pct": round(float(p13), 2) if p13 is not None else None,
        "duration_sec": round(dt, 4),
    }


def _run_prism_arm(
    spec: ModelSpec,
    arm: str,
    w: dict[str, Any],
    prompts: dict[str, list[int]],
    gen_tokens: int,
    prefill_lens: list[int],
    measure_energy: bool,
) -> dict[str, Any]:
    if arm == "prism_rex4_lex":
        sys.path.insert(0, str(METAL_DIR))
        from living_llm import MODEL_SPECS, forward_rex
        from rex_core import RexKernelRunner

        _, p_cfg = MODEL_SPECS[spec.key.replace("smollm135m", "smollm").replace("qwen05b", "qwen")]
        runner = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
        fwd = lambda ids, kv, off: forward_rex(ids, w, runner, p_cfg, kv, off)
        first_name, first_ids = next(iter(prompts.items()))
        p_arr = mx.array([first_ids], dtype=mx.uint32)
        tc = time.perf_counter()
        lg_c, kv_c = fwd(p_arr, None, 0)
        mx.eval(lg_c)
        mx.synchronize()
        cold_ttft_ms = round(1e3 * (time.perf_counter() - tc), 2)
        tok = int(mx.argmax(lg_c[:, -1, :], axis=-1).item())
        lg1, _ = fwd(mx.array([[tok]], dtype=mx.uint32), kv_c, len(first_ids))
        mx.eval(lg1)
        mx.synchronize()
        del lg_c, kv_c, lg1
        mx.clear_cache()

        tw0 = time.perf_counter()
        lg_p, kv_p = fwd(p_arr, None, 0)
        mx.eval(lg_p)
        mx.synchronize()
        warm_ttft_ms = round(1e3 * (time.perf_counter() - tw0), 2)
        prompt_u16 = np.asarray(lg_p[0].view(mx.uint16)).copy()
        del lg_p, kv_p
        gen_by_prompt: dict[str, list[int]] = {}
        tot_tok = 0
        tot_s = 0.0
        meter = _maybe_energy_start(measure_energy)
        for pname, pids in prompts.items():
            pa = mx.array([pids], dtype=mx.uint32)
            lg_0, kv = fwd(pa, None, 0)
            tok = int(mx.argmax(lg_0[:, -1, :], axis=-1).item())
            mx.eval(tok)
            seq_ids = [tok]
            t0 = time.perf_counter()
            for step in range(1, gen_tokens):
                lg_s, kv = fwd(mx.array([[tok]], dtype=mx.uint32), kv, len(pids) + step - 1)
                tok = int(mx.argmax(lg_s[:, -1, :], axis=-1).item())
                seq_ids.append(tok)
            mx.synchronize()
            tot_s += time.perf_counter() - t0
            tot_tok += gen_tokens - 1
            gen_by_prompt[pname] = seq_ids
        energy = _maybe_energy_stop(meter, tot_tok)

        pf_sweep = []
        for plen in prefill_lens:
            arr = mx.array([[(i * 131 + 17) % spec.vocab for i in range(plen)]], dtype=mx.uint32)
            lg_x, _ = fwd(arr, None, 0)
            mx.eval(lg_x)
            mx.synchronize()
            ts = time.perf_counter()
            lg_x, _ = fwd(arr, None, 0)
            mx.eval(lg_x)
            mx.synchronize()
            ms = 1e3 * (time.perf_counter() - ts)
            pf_sweep.append({"seq_len": plen, "prefill_ms": round(ms, 2)})
            del lg_x
            mx.clear_cache()
        return {
            "prompt_name": first_name,
            "prompt_u16": prompt_u16,
            "gen_by_prompt": gen_by_prompt,
            "decode_tok_per_s": round(tot_tok / max(tot_s, 1e-9), 2),
            "cold_ttft_ms": cold_ttft_ms,
            "warm_ttft_ms": warm_ttft_ms,
            "decode_ms": round(1e3 * tot_s, 2),
            "total_request_ms": round(warm_ttft_ms + 1e3 * tot_s / max(len(prompts), 1), 2),
            "prefill_sweep": pf_sweep,
            "energy": energy,
        }

    # prism_spec_e1m7
    sys.path.insert(0, str(SPEC_DIR))
    sys.path.insert(0, str(METAL_DIR))
    from bench_e2e_prism_spec import E1M7Runner, forward_spec, generate_spec
    from living_llm import MODEL_SPECS

    _, p_cfg = MODEL_SPECS[spec.key.replace("smollm135m", "smollm").replace("qwen05b", "qwen")]
    runner = E1M7Runner()
    emb_kern = runner._embed
    first_name, first_ids = next(iter(prompts.items()))
    p_arr = mx.array([first_ids], dtype=mx.uint32)
    tc = time.perf_counter()
    lg_c, _ = forward_spec(p_arr, w, runner, emb_kern, "mxfp4-e1m7", p_cfg, None, 0, draft_only=False)
    mx.eval(lg_c)
    mx.synchronize()
    cold_ttft_ms = round(1e3 * (time.perf_counter() - tc), 2)
    del lg_c
    tw0 = time.perf_counter()
    lg_p, _ = forward_spec(p_arr, w, runner, emb_kern, "mxfp4-e1m7", p_cfg, None, 0, draft_only=False)
    mx.eval(lg_p)
    mx.synchronize()
    warm_ttft_ms = round(1e3 * (time.perf_counter() - tw0), 2)
    prompt_u16 = np.asarray(lg_p[0].view(mx.uint16)).copy()
    del lg_p
    gen_by_prompt: dict[str, list[int]] = {}
    tot_tok = 0
    tot_s = 0.0
    meter = _maybe_energy_start(measure_energy)
    for pname, pids in prompts.items():
        seq, st = generate_spec(w, runner, emb_kern, "mxfp4-e1m7", p_cfg, pids, gen_tokens, max_k=7, conf_theta=0.70)
        gen_by_prompt[pname] = list(seq)
        n_new = int(st["tokens_all"])
        tot_tok += n_new
        tot_s += n_new / max(float(st["decode_tok_s"]), 1e-9)
    energy = _maybe_energy_stop(meter, tot_tok)
    return {
        "prompt_name": first_name,
        "prompt_u16": prompt_u16,
        "gen_by_prompt": gen_by_prompt,
        "decode_tok_per_s": round(tot_tok / max(tot_s, 1e-9), 2),
        "cold_ttft_ms": cold_ttft_ms,
        "warm_ttft_ms": warm_ttft_ms,
        "decode_ms": round(1e3 * tot_s, 2),
        "total_request_ms": round(warm_ttft_ms + 1e3 * tot_s / max(len(prompts), 1), 2),
        "prefill_sweep": [],
        "energy": energy,
    }


def _parse_ints(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS.keys()), default="")
    ap.add_argument("--model-dir", type=str, default="", help="Arbitrary local HF safetensors model directory (for sealed unseen families)")
    ap.add_argument("--prompts-file", type=str, default="", help="Optional JSON mapping prompt_name -> list[int]")
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--prompt-set", choices=("default", "6"), default="default")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--batch-size", type=int, choices=(1, 4), default=1)
    ap.add_argument("--draft-k", type=int, default=None)
    ap.add_argument("--prefill-lens", type=str, default="14,128,2048")
    ap.add_argument("--binade-cache-dir", type=str, default="")
    ap.add_argument("--wire", action="store_true")
    ap.add_argument("--cache-limit-gb", type=float, default=None)
    ap.add_argument("--compile", action="store_true", help="Use static KV + mx.compile (mlx_bf16_tuned)")
    ap.add_argument("--measure-energy", action="store_true")
    ap.add_argument("--save-ref-dir", type=str, default="")
    ap.add_argument("--ref-dir", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    raw_arm = args.arm
    args.arm = ARM_ALIASES.get(raw_arm, raw_arm)
    if args.draft_k is None:
        args.draft_k = 4 if raw_arm == "binade_sd4_official" else 3

    if args.model_dir:
        spec = load_model_spec_from_dir(Path(args.model_dir))
    elif args.model:
        spec = MODELS[args.model]
    else:
        raise SystemExit("Provide either --model or --model-dir")

    if args.prompts_file:
        raw_prompts = json.loads(Path(args.prompts_file).read_text())
        prompts = {}
        for k, v in raw_prompts.items():
            ids = [int(t) for t in v]
            oov = [t for t in ids if not (0 <= t < spec.vocab)]
            if oov:
                raise ValueError(f"Prompt '{k}' has out-of-vocab token ID(s) for vocab_size={spec.vocab}: {oov[:5]}")
            prompts[k] = ids
    elif args.model_dir:
        prompts = {"default": list(spec.default_prompt)}
    else:
        prompts = get_prompts(spec, args.prompt_set)
    load_before = list(os.getloadavg())
    vm_before = sample_vm_stat()
    wire = args.wire or args.arm in ("mlx_bf16_tuned", "binade_r4", "binade_r4_self_draft")
    cache_limit_gb = args.cache_limit_gb
    if cache_limit_gb is None and args.arm in ("mlx_bf16_tuned", "binade_r4", "binade_r4_self_draft"):
        cache_limit_gb = 2.0

    mx.reset_peak_memory()
    w, draft, meta = load_weights_for_arm(spec, args.arm, args.binade_cache_dir, wire, cache_limit_gb)
    fp_load = sample_footprint()

    if args.arm in ("prism_rex4_lex", "prism_spec_e1m7"):
        run = _run_prism_arm(spec, args.arm, w, prompts, args.gen_tokens, _parse_ints(args.prefill_lens), args.measure_energy)
        prompt_u16 = run["prompt_u16"]
        gen_by_prompt = run["gen_by_prompt"]
        dec_tps = run["decode_tok_per_s"]
        per_stream_tps = dec_tps
        cold_ttft_ms = run["cold_ttft_ms"]
        warm_ttft_ms = run["warm_ttft_ms"]
        decode_ms = run["decode_ms"]
        total_request_ms = run["total_request_ms"]
        pf_sweep = run["prefill_sweep"]
        energy = run["energy"]
        spec_stats = None
        warmup_ms = 0.0
    else:
        fwd = make_forward(spec, w, args.arm)
        draft_fwd = make_forward(spec, draft, "mlx_q4") if draft is not None else None
        id_dtype = mx.int32 if args.arm == "nf12" else mx.uint32
        first_name, first_ids = next(iter(prompts.items()))
        p_arr = mx.array([first_ids] * args.batch_size, dtype=id_dtype)

        # Cold TTFT (first prefill immediately after load, includes shader compile) + warmup
        tw = time.perf_counter()
        lg_w, kv_w = fwd(p_arr, None, 0)
        mx.eval(lg_w)
        mx.synchronize()
        cold_ttft_ms = round(1e3 * (time.perf_counter() - tw), 2)
        t_w = mx.argmax(lg_w[:, -1, :], axis=-1).astype(id_dtype)
        lg1_w, _ = fwd(t_w[:, None], kv_w, len(first_ids))
        mx.eval(lg1_w)
        if draft_fwd is not None:
            _ = _run_spec_decode(fwd, draft_fwd, first_ids, args.draft_k, 4)
        mx.synchronize()
        warmup_ms = round(1e3 * (time.perf_counter() - tw), 2)
        del lg_w, kv_w, lg1_w
        mx.clear_cache()

        # Warm TTFT + prompt logits (always batch=1 for clean reference matching)
        p1 = mx.array([first_ids], dtype=id_dtype)
        tw0 = time.perf_counter()
        lg_p, kv_p = fwd(p1, None, 0)
        mx.eval(lg_p)
        mx.synchronize()
        warm_ttft_ms = round(1e3 * (time.perf_counter() - tw0), 2)
        prompt_u16 = np.asarray(lg_p[0].view(mx.uint16)).copy()
        del lg_p, kv_p

        spec_stats = None
        gen_by_prompt = {}
        tot_s = 0.0
        if args.arm in ("binade_r4_self_draft", "bf16_self_draft"):
            assert draft_fwd is not None
            meter = _maybe_energy_start(args.measure_energy)
            spec_runs = {}
            tot_tok = 0
            for pname, pids in prompts.items():
                sr = _run_spec_decode(fwd, draft_fwd, pids, args.draft_k, args.gen_tokens)
                gen_by_prompt[pname] = sr.pop("gen_ids")
                spec_runs[pname] = sr
                tot_tok += len(gen_by_prompt[pname])
                tot_s += sr["decode_s"]
            energy = _maybe_energy_stop(meter, tot_tok)
            dec_tps = round(tot_tok / max(tot_s, 1e-9), 2)
            per_stream_tps = dec_tps
            spec_stats = {
                "draft_k": args.draft_k,
                "mean_draft_share": round(float(np.mean([r["draft_share"] for r in spec_runs.values()])), 4),
                "mean_accepted_per_step": round(float(np.mean([r["accepted_per_step"] for r in spec_runs.values()])), 4),
                "per_prompt": spec_runs,
            }
        elif args.compile and args.arm == "mlx_bf16_tuned":
            max_seq = max(len(v) for v in prompts.values()) + args.gen_tokens + 2
            step_fn = make_static_kv_step(spec, w, max_seq, use_compile=True)
            # Compile warmup on dummy step
            d_k = [mx.zeros((args.batch_size, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16) for _ in range(spec.n_layers)]
            d_v = [mx.zeros((args.batch_size, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16) for _ in range(spec.n_layers)]
            dl, _, _ = step_fn(mx.zeros((args.batch_size, 1), dtype=id_dtype), mx.array(0, dtype=mx.int32), d_k, d_v)
            mx.eval(dl)
            mx.synchronize()
            del d_k, d_v, dl
            meter = _maybe_energy_start(args.measure_energy)
            tot_tok = 0
            for pname, pids in prompts.items():
                arr = mx.array([pids] * args.batch_size, dtype=id_dtype)
                lg0, kv0 = fwd(arr, None, 0)
                ks, vs = [], []
                plen = len(pids)
                for ck, cv in kv0:
                    kb = mx.zeros((args.batch_size, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16)
                    vb = mx.zeros((args.batch_size, spec.n_kv_heads, max_seq, spec.head_dim), dtype=mx.bfloat16)
                    kb[:, :, :plen, :] = ck
                    vb[:, :, :plen, :] = cv
                    ks.append(kb)
                    vs.append(vb)
                mx.eval(lg0, ks, vs)
                tok = mx.argmax(lg0[:, -1, :], axis=-1).astype(id_dtype)
                seq_ids = [int(tok[0].item())]
                t0 = time.perf_counter()
                for s_idx in range(1, args.gen_tokens):
                    lg_s, ks, vs = step_fn(tok[:, None], mx.array(plen + s_idx - 1, dtype=mx.int32), ks, vs)
                    tok = mx.argmax(lg_s[:, -1, :], axis=-1).astype(id_dtype)
                    seq_ids.append(int(tok[0].item()))
                mx.synchronize()
                tot_s += time.perf_counter() - t0
                tot_tok += (args.gen_tokens - 1) * args.batch_size
                gen_by_prompt[pname] = seq_ids
            energy = _maybe_energy_stop(meter, tot_tok)
            dec_tps = round(tot_tok / max(tot_s, 1e-9), 2)
            per_stream_tps = round(dec_tps / args.batch_size, 2)
        else:
            meter = _maybe_energy_start(args.measure_energy)
            tot_tok = 0
            for pname, pids in prompts.items():
                arr = mx.array([pids] * args.batch_size, dtype=id_dtype)
                lg0, kv = fwd(arr, None, 0)
                tok = mx.argmax(lg0[:, -1, :], axis=-1).astype(id_dtype)
                mx.eval(tok)
                seq_ids = [int(tok[0].item())]
                t0 = time.perf_counter()
                for s_idx in range(1, args.gen_tokens):
                    lg_s, kv = fwd(tok[:, None], kv, len(pids) + s_idx - 1)
                    tok = mx.argmax(lg_s[:, -1, :], axis=-1).astype(id_dtype)
                    seq_ids.append(int(tok[0].item()))
                mx.synchronize()
                tot_s += time.perf_counter() - t0
                tot_tok += (args.gen_tokens - 1) * args.batch_size
                gen_by_prompt[pname] = seq_ids
            energy = _maybe_energy_stop(meter, tot_tok)
            dec_tps = round(tot_tok / max(tot_s, 1e-9), 2)
            per_stream_tps = round(dec_tps / args.batch_size, 2)

        decode_ms = round(1e3 * tot_s, 2)
        total_request_ms = round(warm_ttft_ms + 1e3 * tot_s / max(len(prompts), 1), 2)

        pf_sweep = []
        for plen in _parse_ints(args.prefill_lens):
            arr = mx.array([[(i * 131 + 17) % spec.vocab for i in range(plen)]], dtype=id_dtype)
            lg_x, _ = fwd(arr, None, 0)
            mx.eval(lg_x)
            mx.synchronize()
            del lg_x
            ts = time.perf_counter()
            lg_x, _ = fwd(arr, None, 0)
            mx.eval(lg_x)
            mx.synchronize()
            ms = 1e3 * (time.perf_counter() - ts)
            pf_sweep.append({"seq_len": plen, "prefill_ms": round(ms, 2)})
            del lg_x
            mx.clear_cache()

    fp_run = sample_footprint()
    vm_after = sample_vm_stat()

    if args.save_ref_dir:
        rdir = Path(args.save_ref_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        np.save(rdir / f"{spec.key}_logits.npy", prompt_u16)
        (rdir / f"{spec.key}_gen_{args.prompt_set}.json").write_text(json.dumps(gen_by_prompt))

    exact_audit = None
    if args.ref_dir:
        rdir = Path(args.ref_dir)
        ref_u16 = np.load(rdir / f"{spec.key}_logits.npy")
        ref_gen = json.loads((rdir / f"{spec.key}_gen_{args.prompt_set}.json").read_text())
        lcmp = compare_logits(ref_u16, prompt_u16)
        prompt_matches = {}
        total_tok = 0
        matched_tok = 0
        all_exact = True
        for pname, g_ids in gen_by_prompt.items():
            r_ids = ref_gen[pname][: len(g_ids)]
            n_match = sum(int(a == b) for a, b in zip(r_ids, g_ids))
            first_diff = next((i for i, (a, b) in enumerate(zip(r_ids, g_ids)) if a != b), None)
            prompt_matches[pname] = {
                "exact": first_diff is None,
                "token_agree": f"{n_match}/{len(r_ids)}",
                "first_diff_step": first_diff,
            }
            total_tok += len(r_ids)
            matched_tok += n_match
            if first_diff is not None:
                all_exact = False
        exact_audit = {
            "prompt_logits_vs_ref": lcmp,
            "greedy_exact_all_prompts": all_exact,
            "greedy_token_agree_pct": round(100.0 * matched_tok / max(total_tok, 1), 4),
            "per_prompt_greedy": prompt_matches,
            "contract_b_exact_logits": lcmp["bit_exact"] and all_exact,
            "contract_a_exact_greedy": (lcmp["top1_match_count"] == lcmp["top1_total"]) and all_exact,
        }

    pf_map = {int(r["seq_len"]): r["prefill_ms"] for r in pf_sweep}
    result: dict[str, Any] = {
        "model": spec.key,
        "model_name": spec.name,
        "arm": raw_arm,
        "arm_canonical": args.arm,
        "exactness_contract": EXACTNESS_CONTRACTS[args.arm],
        "exactness_tag": EXACTNESS_TAGS[args.arm],
        "category": "lossy" if args.arm in LOSSY_ARMS else "exact_candidate",
        "mlx_version": mx.__version__,
        "python": platform.python_version(),
        "arch": mx.device_info().get("architecture"),
        "batch_size": args.batch_size,
        "wire": wire,
        "cache_limit_gb": cache_limit_gb,
        "compiled_static_kv": bool(args.compile and args.arm == "mlx_bf16_tuned"),
        **meta,
        # Flat top-level telemetry fields (Cycle 3A @auditor parser contract)
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": fp_run["phys_footprint_peak_bytes"],
        "gpu_mj_per_tok_raw": energy["gpu_mj_per_tok"] if energy else None,
        "gpu_mj_per_tok_above_idle": energy["gpu_mj_per_tok_above_idle"] if energy else None,
        "p13_pct": energy["p13_pct"] if energy else None,
        "prefill_14_ms": pf_map.get(14),
        "prefill_128_ms": pf_map.get(128),
        "prefill_2048_ms": pf_map.get(2048),
        "batch1_tok_s": dec_tps if args.batch_size == 1 else None,
        "batch4_tok_s": dec_tps if args.batch_size == 4 else None,
        "os_footprint_after_load": fp_load,
        "os_footprint_after_run": fp_run,
        "mlx_peak_bytes": int(mx.get_peak_memory()),
        "ru_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "swapouts_delta": vm_after["swapouts"] - vm_before["swapouts"],
        "loadavg_before": load_before,
        "loadavg_after": list(os.getloadavg()),
        "warmup_ms": warmup_ms,
        "cold_ttft_ms": cold_ttft_ms,
        "warm_ttft_ms": warm_ttft_ms,
        "decode_ms": decode_ms,
        "total_request_ms": total_request_ms,
        "decode_tok_per_s": dec_tps,
        "per_stream_tok_per_s": per_stream_tps,
        "prefill_sweep": pf_sweep,
        "spec_stats": spec_stats,
        "energy": energy,
        "exact_audit": exact_audit,
        "gen_by_prompt": gen_by_prompt,
    }
    txt = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
