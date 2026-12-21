"""3rd-architecture offline check: Granite-Embed-125M (12L RoBERTa BF16 encoder) loaded from PLW\\x01 rex4."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

METAL_DIR = Path(__file__).resolve().parent
RUST_STREAM_DIR = METAL_DIR.parent / "rust_stream"
REPO_ROOT = METAL_DIR.parents[2]
GRANITE_RAW = REPO_ROOT / "target/holdout-v5-data/hf_granite_embed_125m.safetensors"
GRANITE_PLW = METAL_DIR / "cache/granite_rex4.plw"
OUT_PATH = METAL_DIR / "granite_check.json"

sys.path.insert(0, str(RUST_STREAM_DIR))
from plw_loader import load_plw_rex_model  # noqa: E402
from qwen_block import compare_bf16  # noqa: E402
from rex_core import RexKernelRunner, RexMatrix  # noqa: E402


def _layer_norm(x: mx.array, w: mx.array, b: mx.array, eps: float = 1e-5) -> mx.array:
    return mx.fast.layer_norm(x, w, b, eps)


def _gelu(x: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    return (0.5 * xf * (1.0 + mx.erf(xf * (0.5**0.5)))).astype(x.dtype)


def _linear(x: mx.array, w, runner: RexKernelRunner | None) -> mx.array:
    if isinstance(w, RexMatrix):
        return runner.linear(x, w)
    return mx.matmul(x, w.T)


def _embed(ids: mx.array, w, runner: RexKernelRunner | None) -> mx.array:
    if isinstance(w, RexMatrix):
        return runner.embed(ids, w)
    return w[ids]


def forward_granite(
    input_ids: mx.array,
    weights: dict,
    runner: RexKernelRunner | None,
    num_layers: int = 12,
    num_heads: int = 12,
    head_dim: int = 64,
) -> mx.array:
    b, l = input_ids.shape
    # RoBERTa padding_idx=1 -> position ids start at 2
    pos_ids = mx.broadcast_to(mx.arange(2, 2 + l, dtype=mx.uint32)[None, :], (b, l))
    tok_type = mx.zeros((b, l), dtype=mx.uint32)
    x = (
        _embed(input_ids, weights["embeddings.word_embeddings.weight"], runner)
        + _embed(pos_ids, weights["embeddings.position_embeddings.weight"], runner)
        + _embed(tok_type, weights["embeddings.token_type_embeddings.weight"], runner)
    )
    x = _layer_norm(x, weights["embeddings.LayerNorm.weight"], weights["embeddings.LayerNorm.bias"])

    for i in range(num_layers):
        p = f"encoder.layer.{i}."
        q = _linear(x, weights[p + "attention.self.query.weight"], runner) + weights[p + "attention.self.query.bias"]
        k = _linear(x, weights[p + "attention.self.key.weight"], runner) + weights[p + "attention.self.key.bias"]
        v = _linear(x, weights[p + "attention.self.value.weight"], runner) + weights[p + "attention.self.value.bias"]
        q = q.reshape(b, l, num_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, l, num_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, l, num_heads, head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask=None)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, l, num_heads * head_dim)
        proj = _linear(attn, weights[p + "attention.output.dense.weight"], runner) + weights[p + "attention.output.dense.bias"]
        x = _layer_norm(x + proj, weights[p + "attention.output.LayerNorm.weight"], weights[p + "attention.output.LayerNorm.bias"])
        inter = _gelu(_linear(x, weights[p + "intermediate.dense.weight"], runner) + weights[p + "intermediate.dense.bias"])
        out = _linear(inter, weights[p + "output.dense.weight"], runner) + weights[p + "output.dense.bias"]
        x = _layer_norm(x + out, weights[p + "output.LayerNorm.weight"], weights[p + "output.LayerNorm.bias"])
    return x


def measure_footprint_mb(mode: str) -> float:
    code = f"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "{METAL_DIR}")
sys.path.insert(0, "{RUST_STREAM_DIR}")
import mlx.core as mx
if "{mode}" == "mlx":
    w = mx.load("{GRANITE_RAW}")
    mx.eval(*w.values())
else:
    from plw_loader import load_plw_rex_model
    w, _ = load_plw_rex_model("{GRANITE_PLW}")
mx.synchronize()
with tempfile.NamedTemporaryFile(suffix=".json") as tf:
    subprocess.check_call(["footprint", "-p", str(os.getpid()), "-j", tf.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fp = json.loads(Path(tf.name).read_text())["processes"][0]["footprint"]
print(fp / 1e6)
"""
    return float(subprocess.check_output([sys.executable, "-c", code], text=True).strip())


def main():
    fp_mlx = measure_footprint_mb("mlx")
    fp_plw = measure_footprint_mb("plw")

    w_mlx = mx.load(str(GRANITE_RAW))
    mx.eval(*w_mlx.values())
    w_plw, stats = load_plw_rex_model(GRANITE_PLW)

    results = {
        "model": "granite-embed-125m",
        "plw_path": str(GRANITE_PLW),
        "orig_bytes": int(stats["orig_tensor_bytes"]),
        "resident_bytes": int(stats["resident_bytes"]),
        "bits_per_weight": (stats["resident_bytes"] * 16.0) / stats["orig_tensor_bytes"],
        "saving_pct": (1.0 - stats["resident_bytes"] / stats["orig_tensor_bytes"]) * 100.0,
        "os_footprint_mlx_mb": fp_mlx,
        "os_footprint_plw_rex4_mb": fp_plw,
        "os_footprint_saving_pct": (1.0 - fp_plw / fp_mlx) * 100.0,
        "cases": {},
    }
    print(f"Granite-Embed-125M: {stats['orig_tensor_bytes']/1e6:.2f} -> {stats['resident_bytes']/1e6:.2f} MB ({results['bits_per_weight']:.2f} b/w, -{results['saving_pct']:.2f}%)")
    print(f"  OS phys_footprint: MLX={fp_mlx:.1f} MB  PLW rex4={fp_plw:.1f} MB (-{results['os_footprint_saving_pct']:.1f}%)")

    for pmode in ("slab-exact", "layer-exact", "level-b-fused"):
        runner = RexKernelRunner(prefill_mode=pmode)
        for seq_len in (1, 16, 64, 128):
            if pmode != "slab-exact" and seq_len == 1:
                continue
            ids = mx.array([[(i * 97 + 5) % 50265 for i in range(seq_len)]], dtype=mx.uint32)
            y_ref = forward_granite(ids, w_mlx, None)
            y_cand = forward_granite(ids, w_plw, runner)
            d = compare_bf16(y_ref, y_cand)
            rf = np.array(y_ref[0, 0].astype(mx.float32))
            cf = np.array(y_cand[0, 0].astype(mx.float32))
            cls_cos = float(np.dot(rf, cf) / max(np.linalg.norm(rf) * np.linalg.norm(cf), 1e-12))
            # Time warm
            for _ in range(2):
                mx.eval(forward_granite(ids, w_mlx, None))
                mx.eval(forward_granite(ids, w_plw, runner))
            mx.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                mx.eval(forward_granite(ids, w_mlx, None))
            mx.synchronize()
            t_mlx = (time.perf_counter() - t0) / 5 * 1000.0
            t0 = time.perf_counter()
            for _ in range(5):
                mx.eval(forward_granite(ids, w_plw, runner))
            mx.synchronize()
            t_cand = (time.perf_counter() - t0) / 5 * 1000.0
            key = f"{pmode}_seq{seq_len}"
            results["cases"][key] = {**d, "cls_cosine": cls_cos, "mlx_ms": t_mlx, "rex4_ms": t_cand, "speedup": t_mlx / t_cand}
            print(f"  {key:20s}: bits={d['bit_mismatches']:5d}/{d['total']:5d} max_abs={d['max_abs_diff']:.5f} cls_cos={cls_cos:.6f} MLX={t_mlx:.2f}ms rex4={t_cand:.2f}ms ({t_mlx/t_cand:.3f}x)")

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
