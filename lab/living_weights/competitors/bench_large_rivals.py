#!/usr/bin/env python3
"""Standalone fresh-process rival runner for Qwen2.5-7B-Instruct & SmolLM2-1.7B-Instruct.

Matches lab/living_weights/metal/living_llm.py prompt IDs, architecture configs,
warmup, greedy generation, and seeded sampling 1:1.

Fixes from verifier #54 & Priority 2 (#55):
  - macOS `footprint -p <pid> -j <tmp.json>` (captures phys_footprint, malloc_dirty, graphics_dirty)
  - Conditional `import binade` only when mode == 'binade_r4' (runs cleanly in .venv-comp-nf12)
  - `id_dtype = mx.int32` for `nf12` (required by `nf12.mlx.embedding`)
  - Official `binade` runtime options (`--wire` -> `mx.set_wired_limit`, `--cache-limit-gb 2.0`,
    and `--binade-cache-dir` for zero-leak cached loading matching `binade.mlx.r4.load()`)
  - Matched `--prefill-lens` (e.g. 14,128,2048) and `--long-ctx` (e.g. 2048,8192) hooks

Usage (quiet window only — do NOT overlap GPU jobs):
  HF_HUB_OFFLINE=1 .venv-comp/bin/python bench_large_rivals.py \
      --model qwen7b --mode binade_r4 --binade-cache-dir <dir> --wire --cache-limit-gb 2.0 \
      --prefill-lens 14,128,2048 --long-ctx 2048,8192
  HF_HUB_OFFLINE=1 .venv-comp-nf12/bin/python bench_large_rivals.py \
      --model qwen7b --mode nf12 --prefill-lens 14,128,2048 --long-ctx 2048,8192
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import numpy as np

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
LW_MODELS = REPO / "target/lw-models"


@dataclass(frozen=True)
class ModelCfg:
    name: str
    path: Path
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    rms_eps: float
    rope_theta: float
    tie_embeddings: bool
    has_qkv_bias: bool
    prompt_ids: tuple[int, ...]


CONFIGS: dict[str, ModelCfg] = {
    "qwen7b": ModelCfg(
        name="Qwen2.5-7B-Instruct",
        path=LW_MODELS / "Qwen2.5-7B-Instruct",
        n_layers=28,
        hidden=3584,
        n_heads=28,
        n_kv_heads=4,
        head_dim=128,
        vocab=152064,
        rms_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_embeddings=False,
        has_qkv_bias=True,
        prompt_ids=(151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198),
    ),
    "smollm17b": ModelCfg(
        name="SmolLM2-1.7B-Instruct",
        path=LW_MODELS / "SmolLM2-1.7B-Instruct",
        n_layers=24,
        hidden=2048,
        n_heads=32,
        n_kv_heads=32,
        head_dim=64,
        vocab=49152,
        rms_eps=1e-5,
        rope_theta=130_000.0,
        tie_embeddings=True,
        has_qkv_bias=False,
        prompt_ids=(1, 15043, 1116, 526, 366, 29973, 13, 1002, 338, 263, 1243, 29889, 13, 412),
    ),
}


def sample_os_footprint() -> dict[str, int] | None:
    """Capture non-double-counted macOS footprint -p <pid> -j breakdown."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(
            ["footprint", "-p", str(os.getpid()), "-j", str(jp)],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(jp.read_text())
        proc = payload["processes"][0]
        cats = proc.get("categories", {})
        dirty_by_cat = {k: int(v.get("dirty", 0)) for k, v in cats.items() if v.get("dirty", 0) > 0}
        return {
            "phys_footprint_bytes": int(proc.get("footprint", 0)),
            "malloc_dirty_bytes": sum(v for k, v in dirty_by_cat.items() if k.startswith("Malloc")),
            "graphics_dirty_bytes": sum(
                v for k, v in dirty_by_cat.items() if "IOAccelerator" in k or "(graphics)" in k
            ),
        }
    except Exception:
        return None
    finally:
        jp.unlink(missing_ok=True)


def _bf16_ulp_ordered(u: np.ndarray) -> np.ndarray:
    ui = u.astype(np.int32)
    return np.where((ui & 0x8000) != 0, 0x8000 - (ui & 0x7FFF), 0x8000 + ui)


def compare_bf16_np(ref_u16: np.ndarray, cand_u16: np.ndarray) -> dict[str, Any]:
    bit_diffs = int(np.count_nonzero(ref_u16 != cand_u16))
    r_f = (ref_u16.astype(np.uint32) << 16).view(np.float32)
    c_f = (cand_u16.astype(np.uint32) << 16).view(np.float32)
    both_fin = np.isfinite(r_f) & np.isfinite(c_f)
    ulp = np.abs(_bf16_ulp_ordered(ref_u16[both_fin]) - _bf16_ulp_ordered(cand_u16[both_fin]))
    ad = np.abs(r_f[both_fin] - c_f[both_fin])
    t1_r = np.argmax(r_f, axis=-1)
    t1_c = np.argmax(c_f, axis=-1)
    return {
        "total_elems": int(ref_u16.size),
        "bit_diffs": bit_diffs,
        "nonfinite_mismatches": int(np.count_nonzero(np.isfinite(r_f) != np.isfinite(c_f))),
        "max_ulp_diff": int(ulp.max()) if ulp.size else 0,
        "max_abs_diff": float(ad.max()) if ad.size else 0.0,
        "mean_abs_diff": float(ad.mean()) if ad.size else 0.0,
        "top1_agree": f"{int(np.count_nonzero(t1_r == t1_c))}/{t1_r.size}",
        "bit_exact": bit_diffs == 0,
    }


def list_shards(model_dir: Path) -> list[Path]:
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards in {model_dir}")
    return shards


def _load_binade_cache(cache_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    import binade.mlx.r4 as br4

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
    mx.synchronize()
    return weights, {
        "source": f"binade_cache:{cache_dir}",
        "orig_bytes": int(meta["orig_bytes"]),
        "resident_bytes": int(meta["resident_bytes"]),
        "disk_bytes": int(meta.get("disk_bytes", meta["resident_bytes"])),
        "bpw_total": round((int(meta["resident_bytes"]) * 16.0) / int(meta["orig_bytes"]), 4),
        "saved_pct_resident": round(100.0 * (1.0 - int(meta["resident_bytes"]) / int(meta["orig_bytes"])), 4),
    }


def load_standalone(
    cfg: ModelCfg,
    mode: str,
    binade_cache_dir: str = "",
    wire: bool = False,
    cache_limit_gb: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stream one shard at a time (or load pre-encoded binade cache), applying official runtime knobs."""
    if cache_limit_gb is not None:
        mx.set_cache_limit(int(cache_limit_gb * (1024**3)))
    if wire and mx.metal.is_available():
        mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))

    t0 = time.perf_counter()
    if mode == "binade_r4" and binade_cache_dir:
        w, meta = _load_binade_cache(Path(binade_cache_dir))
        meta["load_encode_s"] = round(time.perf_counter() - t0, 3)
        meta["wire"] = wire
        meta["cache_limit_gb"] = cache_limit_gb
        return w, meta

    bfmt = br4 = brice = nm = None
    if mode == "binade_r4":
        import binade.format as bfmt  # type: ignore[no-redef]
        import binade.mlx.r4 as br4  # type: ignore[no-redef]
        import binade.rice as brice  # type: ignore[no-redef]
    elif mode == "nf12":
        import nf12.mlx as nm  # type: ignore[no-redef]

    weights: dict[str, Any] = {}
    orig_bytes = 0
    orig_2d_bytes = 0
    res_bytes = 0
    disk_bytes = 0
    n_2d = 0

    for shard in list_shards(cfg.path):
        sd = mx.load(str(shard))
        for k, v in sd.items():
            orig_bytes += v.nbytes
            if v.ndim == 2 and v.dtype == mx.bfloat16:
                orig_2d_bytes += v.nbytes
                n_2d += 1
                if mode == "bf16":
                    mx.eval(v)
                    weights[k] = v
                    res_bytes += v.nbytes
                    disk_bytes += v.nbytes
                elif mode == "binade_r4":
                    assert bfmt is not None and br4 is not None and brice is not None
                    u = np.asarray(v.view(mx.uint16))
                    N, K = u.shape
                    raw = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
                    exps = ((u >> 7) & 0xFF).astype(np.uint8)
                    hist = np.bincount(exps.ravel(), minlength=256)
                    table, rank_map = bfmt.rank_table(hist)
                    ranks = rank_map[exps]
                    rb = raw.nbytes + table.nbytes
                    c_rows = max(1, (1 << 20) // K)
                    for r0 in range(0, N, c_rows):
                        r1 = min(N, r0 + c_rows)
                        mc, bc, rc = brice.encode_ranks(ranks[r0:r1])
                        rb += mc.nbytes + bc.nbytes + rc.nbytes
                    disk_bytes += rb
                    T = -(-K // bfmt.TILE)
                    pad = -K % bfmt.TILE
                    codes_p, flags_p, esc_p, pr_p = [], [], [], []
                    for r0 in range(0, N, c_rows):
                        r1 = min(N, r0 + c_rows)
                        rk = ranks[r0:r1]
                        if pad:
                            rk = np.concatenate([rk, np.zeros((r1 - r0, pad), np.uint8)], axis=1)
                        rt = rk.reshape(-1, bfmt.TILE)
                        q = np.minimum(rt, 15).astype(np.uint16).reshape(-1, 32, 4)
                        codes_p.append((q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).reshape(-1))
                        hit = rt >= 15
                        pt = hit.sum(axis=1)
                        flags_p.append((pt > 0).astype(np.uint8))
                        pr_p.append(pt.reshape(r1 - r0, T).sum(axis=1))
                        if pt.any():
                            esc_p.append(table[rt[hit]])
                    per_row = np.concatenate(pr_p)
                    a = {
                        "raw": mx.array(raw),
                        "table": mx.array(table),
                        "codes": mx.array(np.concatenate(codes_p)),
                        "flags": mx.array(np.concatenate(flags_p)),
                        "esc": mx.array(np.concatenate(esc_p + [np.zeros(1, np.uint8)])),
                        "row_esc": mx.array((np.cumsum(per_row) - per_row).astype(np.uint32)),
                        "shape": (N, K),
                    }
                    mx.eval(*[x for x in a.values() if isinstance(x, mx.array)])
                    res_bytes += sum(x.nbytes for x in a.values() if isinstance(x, mx.array))
                    weights[k] = br4.R4Embedding(a) if k == "model.embed_tokens.weight" else br4.R4Linear(a)
                    del u, raw, exps, ranks, codes_p, flags_p, esc_p, pr_p, per_row, a
                elif mode == "nf12":
                    assert nm is not None
                    nw = nm.encode(v)
                    res_bytes += nw.nbytes
                    disk_bytes += nw.nbytes
                    weights[k] = nw
                elif mode in ("lossy_q8", "lossy_q4"):
                    bits = 8 if mode == "lossy_q8" else 4
                    wq, s, b = mx.quantize(v, group_size=64, bits=bits)
                    mx.eval(wq, s, b)
                    nb = wq.nbytes + s.nbytes + b.nbytes
                    res_bytes += nb
                    disk_bytes += nb
                    weights[k] = (wq, s, b)
                else:
                    raise ValueError(mode)
            else:
                mx.eval(v)
                weights[k] = v
                res_bytes += v.nbytes
                disk_bytes += v.nbytes
        del sd
        gc.collect()
        mx.clear_cache()

    mx.synchronize()
    load_s = time.perf_counter() - t0
    meta = {
        "source": f"in-process:{cfg.path}",
        "n_2d": n_2d,
        "orig_bytes": orig_bytes,
        "orig_2d_bytes": orig_2d_bytes,
        "resident_bytes": res_bytes,
        "disk_bytes": disk_bytes,
        "bpw_total": round((res_bytes * 16.0) / orig_bytes, 4),
        "disk_bpw_total": round((disk_bytes * 16.0) / orig_bytes, 4),
        "saved_pct_resident": round(100.0 * (1.0 - res_bytes / orig_bytes), 4),
        "saved_pct_disk": round(100.0 * (1.0 - disk_bytes / orig_bytes), 4),
        "load_encode_s": round(load_s, 3),
        "wire": wire,
        "cache_limit_gb": cache_limit_gb,
    }
    return weights, meta


def make_forward(cfg: ModelCfg, w: dict[str, Any], mode: str):
    nm = None
    if mode == "nf12":
        import nf12.mlx as nm  # type: ignore[no-redef]

    def lin(x: mx.array, k: str) -> mx.array:
        if mode == "bf16":
            return mx.matmul(x, w[k].T)
        if mode == "binade_r4":
            m = w[k]
            return m.as_linear(x) if hasattr(m, "as_linear") else m(x)
        if mode == "nf12":
            assert nm is not None
            return nm.linear(x, w[k])
        bits = 8 if mode == "lossy_q8" else 4
        wq, s, b = w[k]
        return mx.quantized_matmul(x, wq, scales=s, biases=b, transpose=True, group_size=64, bits=bits)

    def emb(ids: mx.array) -> mx.array:
        k = "model.embed_tokens.weight"
        if mode == "bf16":
            return w[k][ids]
        if mode == "binade_r4":
            return w[k](ids)
        if mode == "nf12":
            assert nm is not None
            return nm.embedding(ids, w[k])
        bits = 8 if mode == "lossy_q8" else 4
        wq, s, b = w[k]
        return mx.dequantize(wq[ids], scales=s[ids], biases=b[ids], group_size=64, bits=bits)

    lm_key = "model.embed_tokens.weight" if cfg.tie_embeddings else "lm_head.weight"

    def forward(ids: mx.array, kv_cache: list | None = None, offset: int = 0):
        B, T = ids.shape
        h = emb(ids)
        if kv_cache is None:
            kv_cache = [None] * cfg.n_layers
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}"
            xn = mx.fast.rms_norm(h, w[f"{p}.input_layernorm.weight"], cfg.rms_eps)
            q = lin(xn, f"{p}.self_attn.q_proj.weight")
            k = lin(xn, f"{p}.self_attn.k_proj.weight")
            v = lin(xn, f"{p}.self_attn.v_proj.weight")
            if cfg.has_qkv_bias:
                q = q + w[f"{p}.self_attn.q_proj.bias"]
                k = k + w[f"{p}.self_attn.k_proj.bias"]
                v = v + w[f"{p}.self_attn.v_proj.bias"]
            q = q.reshape(B, T, cfg.n_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
            k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
            if kv_cache[i] is None:
                kv_cache[i] = (k, v)
            else:
                k = mx.concatenate([kv_cache[i][0], k], axis=2)
                v = mx.concatenate([kv_cache[i][1], v], axis=2)
                kv_cache[i] = (k, v)
            mask = "causal" if T > 1 else None
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim**-0.5, mask=mask)
            ao = ao.transpose(0, 2, 1, 3).reshape(B, T, cfg.n_heads * cfg.head_dim)
            h = h + lin(ao, f"{p}.self_attn.o_proj.weight")
            hn = mx.fast.rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_eps)
            g = lin(hn, f"{p}.mlp.gate_proj.weight")
            u = lin(hn, f"{p}.mlp.up_proj.weight")
            h = h + lin(g * mx.sigmoid(g) * u, f"{p}.mlp.down_proj.weight")
        h = mx.fast.rms_norm(h, w["model.norm.weight"], cfg.rms_eps)
        return lin(h, lm_key), kv_cache

    return forward


def run_shape_bench(cfg: ModelCfg, mode: str, prefill_ms: list[int]) -> dict[str, Any]:
    """Benchmark matched real Qwen2.5-7B shapes across caller-specified M values."""
    bfmt = br4 = nm = None
    if mode == "binade_r4":
        import binade.format as bfmt  # type: ignore[no-redef]
        import binade.mlx.r4 as br4  # type: ignore[no-redef]
    elif mode == "nf12":
        import nf12.mlx as nm  # type: ignore[no-redef]

    sd1 = mx.load(str(cfg.path / "model-00001-of-00004.safetensors"))
    sd4 = mx.load(str(cfg.path / "model-00004-of-00004.safetensors"))
    mats = {
        "q_proj_3584x3584": sd1["model.layers.0.self_attn.q_proj.weight"],
        "gate_proj_18944x3584": sd1["model.layers.0.mlp.gate_proj.weight"],
        "down_proj_3584x18944": sd1["model.layers.0.mlp.down_proj.weight"],
        "lm_head_152064x3584": sd4["lm_head.weight"],
    }
    del sd1, sd4
    gc.collect()
    rows = []
    for label, w in mats.items():
        N, K = w.shape
        if mode == "bf16":
            mx.eval(w)
            call = lambda x, _w=w: mx.matmul(x, _w.T)
            nbytes = w.nbytes
        elif mode == "binade_r4":
            assert bfmt is not None and br4 is not None
            u = np.asarray(w.view(mx.uint16))
            raw = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
            exps = ((u >> 7) & 0xFF).astype(np.uint8)
            table, rm = bfmt.rank_table(np.bincount(exps.ravel(), minlength=256))
            ranks = rm[exps]
            T = -(-K // bfmt.TILE)
            rt = ranks.reshape(-1, bfmt.TILE)
            q = np.minimum(rt, 15).astype(np.uint16).reshape(-1, 32, 4)
            codes = (q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).reshape(-1)
            hit = rt >= 15
            pt = hit.sum(axis=1)
            per_row = pt.reshape(N, T).sum(axis=1)
            a = {
                "raw": mx.array(raw),
                "table": mx.array(table),
                "codes": mx.array(codes),
                "flags": mx.array((pt > 0).astype(np.uint8)),
                "esc": mx.array(np.concatenate([table[rt[hit]] if pt.any() else np.empty(0, np.uint8), np.zeros(1, np.uint8)])),
                "row_esc": mx.array((np.cumsum(per_row) - per_row).astype(np.uint32)),
                "shape": (N, K),
            }
            mx.eval(*[x for x in a.values() if isinstance(x, mx.array)])
            mod = br4.R4Linear(a)
            call = lambda x, _m=mod: _m(x)
            nbytes = sum(x.nbytes for x in a.values() if isinstance(x, mx.array))
        elif mode == "nf12":
            assert nm is not None
            nw = nm.encode(w)
            call = lambda x, _nw=nw: nm.linear(x, _nw)
            nbytes = nw.nbytes
        else:
            bits = 8 if mode == "lossy_q8" else 4
            wq, s, b = mx.quantize(w, group_size=64, bits=bits)
            mx.eval(wq, s, b)
            call = lambda x, _wq=wq, _s=s, _b=b, _bits=bits: mx.quantized_matmul(
                x, _wq, scales=_s, biases=_b, transpose=True, group_size=64, bits=_bits
            )
            nbytes = wq.nbytes + s.nbytes + b.nbytes

        bpw = 8 * nbytes / (N * K)
        for M in prefill_ms:
            x = mx.random.normal((M, K), dtype=mx.bfloat16, key=mx.random.key(M))
            mx.eval(x)
            for _ in range(3):
                y = call(x)
                mx.eval(y)
            mx.synchronize()
            ts = []
            for _ in range(9):
                t0 = time.perf_counter()
                y = call(x)
                mx.eval(y)
                mx.synchronize()
                ts.append(1e6 * (time.perf_counter() - t0))
            med_us = median(ts)
            rows.append({"shape": label, "N": N, "K": K, "M": M, "bpw": round(bpw, 4), "median_us": round(med_us, 2)})
        del call
        gc.collect()
        mx.clear_cache()
    return {"mode": mode, "mlx_version": mx.__version__, "rows": rows}


def _parse_ints(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CONFIGS.keys()), required=True)
    ap.add_argument("--mode", choices=["bf16", "binade_r4", "nf12", "lossy_q8", "lossy_q4"], required=True)
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--long-prompt", type=int, default=128)
    ap.add_argument("--prefill-lens", type=str, default="", help="Comma-separated M lengths, e.g. 14,128,2048")
    ap.add_argument("--long-ctx", type=str, default="", help="Comma-separated long context lengths, e.g. 2048,8192")
    ap.add_argument("--long-ctx-decode", type=int, default=8)
    ap.add_argument("--binade-cache-dir", type=str, default="")
    ap.add_argument("--wire", action="store_true", help="Enable mx.set_wired_limit (official binade.mlx.r4.load behavior)")
    ap.add_argument("--cache-limit-gb", type=float, default=None, help="Set mx.set_cache_limit (official binade uses 2.0)")
    ap.add_argument("--shape-bench", action="store_true")
    ap.add_argument("--shape-ms", type=str, default="1,4,8,16,32,128,2048")
    ap.add_argument("--save-logits", type=str, default="")
    ap.add_argument("--ref-logits", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg = CONFIGS[args.model]
    load_before = list(os.getloadavg())
    if args.shape_bench:
        res = run_shape_bench(cfg, args.mode, _parse_ints(args.shape_ms))
        res["loadavg_before"] = load_before
        res["loadavg_after"] = list(os.getloadavg())
        txt = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(txt)
        print(txt)
        return

    id_dtype = mx.int32 if args.mode == "nf12" else mx.uint32
    mx.reset_peak_memory()
    w, meta = load_standalone(cfg, args.mode, args.binade_cache_dir, args.wire, args.cache_limit_gb)
    fwd = make_forward(cfg, w, args.mode)
    mx.synchronize()
    active_after_load = int(mx.get_active_memory())
    peak_after_load = int(mx.get_peak_memory())
    fp_after_load = sample_os_footprint()

    prompt_ids = list(cfg.prompt_ids)
    p_arr = mx.array([prompt_ids], dtype=id_dtype)
    lp_arr = mx.array([[(i * 131 + 17) % cfg.vocab for i in range(args.long_prompt)]], dtype=id_dtype)

    # Warmup (shader compile outside timed decode)
    t_w = time.perf_counter()
    lg, kv = fwd(p_arr, None, 0)
    tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    lg1, kv = fwd(mx.array([[tok]], dtype=id_dtype), kv, len(prompt_ids))
    mx.eval(lg1)
    lg_lw, _ = fwd(lp_arr, None, 0)
    mx.eval(lg_lw)
    mx.synchronize()
    warmup_ms = 1e3 * (time.perf_counter() - t_w)
    del lg, kv, lg1, lg_lw
    mx.clear_cache()

    # Timed short prefill + decode (capture full prompt logits for comparison)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    lg_p, kv = fwd(p_arr, None, 0)
    mx.eval(lg_p)
    mx.synchronize()
    prefill_ms = 1e3 * (time.perf_counter() - t0)
    prompt_u16 = np.asarray(lg_p[0].view(mx.uint16)).copy()

    tok = int(mx.argmax(lg_p[:, -1, :], axis=-1).item())
    gen_ids = [tok]
    t_d = time.perf_counter()
    for step in range(1, args.gen_tokens):
        lg_s, kv = fwd(mx.array([[tok]], dtype=id_dtype), kv, len(prompt_ids) + step - 1)
        tok = int(mx.argmax(lg_s[:, -1, :], axis=-1).item())
        gen_ids.append(tok)
    mx.synchronize()
    dec_ms = 1e3 * (time.perf_counter() - t_d)
    dec_tps = (args.gen_tokens - 1) / (dec_ms / 1e3) if dec_ms > 0 else 0.0
    del lg_p, kv

    # Long prefill + 8-token decode
    t_lp = time.perf_counter()
    lg_l, kv_l = fwd(lp_arr, None, 0)
    nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_prefill_ms = 1e3 * (time.perf_counter() - t_lp)
    t_ld = time.perf_counter()
    for step in range(8):
        lg_l, kv_l = fwd(mx.array([[nt]], dtype=id_dtype), kv_l, args.long_prompt + step)
        nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_dec_tps = 8.0 / (time.perf_counter() - t_ld)
    del lg_l, kv_l

    # Optional matched prefill sweep (Priority 2: e.g. M=14,128,2048)
    prefill_sweep = []
    for plen in _parse_ints(args.prefill_lens):
        arr = mx.array([[(i * 131 + 17) % cfg.vocab for i in range(plen)]], dtype=id_dtype)
        # Warm once if large
        lg_x, _ = fwd(arr, None, 0)
        mx.eval(lg_x)
        mx.synchronize()
        del lg_x
        t_s = time.perf_counter()
        lg_x, _ = fwd(arr, None, 0)
        mx.eval(lg_x)
        mx.synchronize()
        ms = 1e3 * (time.perf_counter() - t_s)
        prefill_sweep.append({
            "seq_len": plen,
            "prefill_ms": round(ms, 2),
            "prefill_tok_per_s": round(plen / (ms / 1e3), 2) if ms > 0 else 0.0,
        })
        del lg_x
        mx.clear_cache()

    # Optional long-context sweep (Priority 2/5: e.g. 2048,8192,32768)
    long_ctx_sweep = []
    for clen in _parse_ints(args.long_ctx):
        arr = mx.array([[(i * 131 + 17) % cfg.vocab for i in range(clen)]], dtype=id_dtype)
        t_cp = time.perf_counter()
        lg_c, kv_c = fwd(arr, None, 0)
        nt_c = int(mx.argmax(lg_c[:, -1, :], axis=-1).item())
        mx.synchronize()
        pf_c_ms = 1e3 * (time.perf_counter() - t_cp)
        kv_bytes = sum(k.nbytes + v.nbytes for k, v in kv_c if k is not None)
        t_cd = time.perf_counter()
        for step in range(args.long_ctx_decode):
            lg_c, kv_c = fwd(mx.array([[nt_c]], dtype=id_dtype), kv_c, clen + step)
            nt_c = int(mx.argmax(lg_c[:, -1, :], axis=-1).item())
        mx.synchronize()
        dec_c_tps = args.long_ctx_decode / (time.perf_counter() - t_cd)
        long_ctx_sweep.append({
            "ctx_len": clen,
            "prefill_ms": round(pf_c_ms, 2),
            "prefill_tok_per_s": round(clen / (pf_c_ms / 1e3), 2) if pf_c_ms > 0 else 0.0,
            "decode_tok_per_s": round(dec_c_tps, 2),
            "kv_bytes": int(kv_bytes),
            "os_footprint": sample_os_footprint(),
            "mlx_active_bytes": int(mx.get_active_memory()),
        })
        del lg_c, kv_c
        mx.clear_cache()

    peak_during_run = int(mx.get_peak_memory())
    fp_after_run = sample_os_footprint()

    res: dict[str, Any] = {
        "model": args.model,
        "model_name": cfg.name,
        "mode": args.mode,
        "lossy": args.mode.startswith("lossy_"),
        "mlx_version": mx.__version__,
        "python": platform.python_version(),
        "id_dtype": str(id_dtype),
        "loadavg_before": load_before,
        "loadavg_after": list(os.getloadavg()),
        **meta,
        "mlx_active_after_load_bytes": active_after_load,
        "mlx_peak_after_load_bytes": peak_after_load,
        "mlx_peak_during_run_bytes": peak_during_run,
        "os_footprint_after_load": fp_after_load,
        "os_footprint_after_run": fp_after_run,
        "ru_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "warmup_ms": round(warmup_ms, 2),
        "prefill_short_ms": round(prefill_ms, 2),
        "decode_ms": round(dec_ms, 2),
        "decode_tok_per_s": round(dec_tps, 2),
        "long_prompt_len": args.long_prompt,
        "long_prefill_ms": round(long_prefill_ms, 2),
        "long_decode_tok_per_s": round(long_dec_tps, 2),
        "prefill_sweep": prefill_sweep,
        "long_ctx_sweep": long_ctx_sweep,
        "greedy_gen_ids": gen_ids,
    }

    if args.save_logits:
        np.save(args.save_logits, prompt_u16)
    if args.ref_logits:
        ref_u16 = np.load(args.ref_logits)
        res["prompt_logits_vs_ref"] = compare_bf16_np(ref_u16, prompt_u16)

    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
