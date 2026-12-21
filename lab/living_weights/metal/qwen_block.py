"""Step 3a: Full Qwen 2.5 Transformer block using Level-B REX-4 / REX-3 vs Stock MLX BF16."""

from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from rex_core import RexKernelRunner, RexMatrix, decode_rex_cpu, encode_rex3, encode_rex4

QWEN_PATH = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target/holdout-v4-data/hf_qwen25_05b.safetensors")


@dataclass(frozen=True)
class ModelConfig:
    name: str
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    has_qkv_bias: bool
    tied_embeddings: bool = True


QWEN25_05B_CFG = ModelConfig(
    name="qwen2.5-0.5b",
    hidden_size=896,
    num_layers=24,
    num_heads=14,
    num_kv_heads=2,
    head_dim=64,
    intermediate_size=4864,
    vocab_size=151936,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    has_qkv_bias=True,
)

SMOLLM2_135M_CFG = ModelConfig(
    name="smollm2-135m",
    hidden_size=576,
    num_layers=30,
    num_heads=9,
    num_kv_heads=3,
    head_dim=64,
    intermediate_size=1536,
    vocab_size=49152,
    rms_norm_eps=1e-5,
    rope_theta=100_000.0,
    has_qkv_bias=False,
)

QWEN25_7B_CFG = ModelConfig(
    name="qwen2.5-7b",
    hidden_size=3584,
    num_layers=28,
    num_heads=28,
    num_kv_heads=4,
    head_dim=128,
    intermediate_size=18944,
    vocab_size=152064,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    has_qkv_bias=True,
    tied_embeddings=False,
)

SMOLLM2_17B_CFG = ModelConfig(
    name="smollm2-1.7b",
    hidden_size=2048,
    num_layers=24,
    num_heads=32,
    num_kv_heads=32,
    head_dim=64,
    intermediate_size=8192,
    vocab_size=49152,
    rms_norm_eps=1e-5,
    rope_theta=130_000.0,
    has_qkv_bias=False,
    tied_embeddings=True,
)


def load_safetensors_raw(path: Path, prefix: str | None = None) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        out: dict[str, np.ndarray] = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if prefix is not None and not name.startswith(prefix):
                continue
            start, end = info["data_offsets"]
            f.seek(data_offset + start)
            out[name] = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(info["shape"]).copy()
        return out


def bf16_ulp_diff(ref_u16: np.ndarray, cand_u16: np.ndarray) -> int:
    def to_ord(u: np.ndarray) -> np.ndarray:
        ui = u.astype(np.int32)
        return np.where((ui & 0x8000) != 0, 0x8000 - (ui & 0x7FFF), 0x8000 + (ui & 0x7FFF))

    return int(np.max(np.abs(to_ord(ref_u16) - to_ord(cand_u16))))


def compare_bf16(ref: mx.array, cand: mx.array) -> dict:
    mx.eval(ref, cand)
    ru = np.array(ref.view(mx.uint16), dtype=np.uint16)
    cu = np.array(cand.view(mx.uint16), dtype=np.uint16)
    rf = np.array(ref.astype(mx.float32))
    cf = np.array(cand.astype(mx.float32))
    bit_diff = int(np.sum(ru != cu))
    max_abs = float(np.max(np.abs(rf - cf)))
    max_ulp = bf16_ulp_diff(ru, cu) if bit_diff else 0
    return {
        "total": int(ru.size),
        "bit_mismatches": bit_diff,
        "max_abs_diff": max_abs,
        "max_ulp_diff": max_ulp,
    }


def forward_block_mlx(
    x: mx.array,
    layer: dict[str, mx.array],
    cfg: ModelConfig,
    kv_cache: tuple[mx.array, mx.array] | None = None,
    offset: int = 0,
) -> tuple[mx.array, tuple[mx.array, mx.array]]:
    b, l, _ = x.shape
    h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
    q = mx.matmul(h, layer["self_attn.q_proj.weight"].T)
    k = mx.matmul(h, layer["self_attn.k_proj.weight"].T)
    v = mx.matmul(h, layer["self_attn.v_proj.weight"].T)
    if cfg.has_qkv_bias:
        q = q + layer["self_attn.q_proj.bias"]
        k = k + layer["self_attn.k_proj.bias"]
        v = v + layer["self_attn.v_proj.bias"]

    q = q.reshape(b, l, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    k = k.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    v = v.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
    k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
    if kv_cache is not None:
        k = mx.concatenate([kv_cache[0], k], axis=2)
        v = mx.concatenate([kv_cache[1], v], axis=2)
    mask = "causal" if l > 1 else None
    attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim**-0.5, mask=mask)
    attn = attn.transpose(0, 2, 1, 3).reshape(b, l, cfg.hidden_size)
    x = x + mx.matmul(attn, layer["self_attn.o_proj.weight"].T)

    h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
    gate = mx.matmul(h2, layer["mlp.gate_proj.weight"].T)
    up = mx.matmul(h2, layer["mlp.up_proj.weight"].T)
    mid = (gate * mx.sigmoid(gate)) * up
    x = x + mx.matmul(mid, layer["mlp.down_proj.weight"].T)
    return x, (k, v)


def forward_block_rex(
    x: mx.array,
    layer: dict,
    runner: RexKernelRunner,
    cfg: ModelConfig,
    kv_cache: tuple[mx.array, mx.array] | None = None,
    offset: int = 0,
) -> tuple[mx.array, tuple[mx.array, mx.array]]:
    b, l, _ = x.shape
    h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
    q = runner.linear(h, layer["self_attn.q_proj.weight"])
    k = runner.linear(h, layer["self_attn.k_proj.weight"])
    v = runner.linear(h, layer["self_attn.v_proj.weight"])
    if cfg.has_qkv_bias:
        q = q + layer["self_attn.q_proj.bias"]
        k = k + layer["self_attn.k_proj.bias"]
        v = v + layer["self_attn.v_proj.bias"]

    q = q.reshape(b, l, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    k = k.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    v = v.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
    q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
    k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
    if kv_cache is not None:
        k = mx.concatenate([kv_cache[0], k], axis=2)
        v = mx.concatenate([kv_cache[1], v], axis=2)
    mask = "causal" if l > 1 else None
    attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim**-0.5, mask=mask)
    attn = attn.transpose(0, 2, 1, 3).reshape(b, l, cfg.hidden_size)
    x = x + runner.linear(attn, layer["self_attn.o_proj.weight"])

    h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
    gate = runner.linear(h2, layer["mlp.gate_proj.weight"])
    up = runner.linear(h2, layer["mlp.up_proj.weight"])
    mid = (gate * mx.sigmoid(gate)) * up
    x = x + runner.linear(mid, layer["mlp.down_proj.weight"])
    return x, (k, v)


def main():
    cfg = QWEN25_05B_CFG
    raw = load_safetensors_raw(QWEN_PATH, prefix="model.layers.0.")
    prefix = "model.layers.0."
    mlx_layer = {k[len(prefix):]: mx.array(v).view(mx.bfloat16) for k, v in raw.items()}
    mx.eval(*mlx_layer.values())

    runner = RexKernelRunner()
    orig_bytes = sum(v.nbytes for v in raw.values())

    for cname, encoder in [("rex4", lambda a: encode_rex4(a, prefer_512=False)), ("rex3", encode_rex3)]:
        rex_layer = {}
        comp_bytes = 0
        for k, v in raw.items():
            short = k[len(prefix):]
            if v.ndim == 2:
                mat = encoder(v)
                mx.eval(*mat.arrays.values())
                dec = decode_rex_cpu(mat)
                assert np.array_equal(v, dec), f"{cname} bit-exact failed on {short}"
                rex_layer[short] = mat
                comp_bytes += mat.resident_bytes
            else:
                arr = mx.array(v).view(mx.bfloat16)
                mx.eval(arr)
                rex_layer[short] = arr
                comp_bytes += v.nbytes

        print(f"=== Qwen2.5-0.5B Layer 0 [{cname}]  {orig_bytes/1e6:.2f} MB -> {comp_bytes/1e6:.2f} MB ({comp_bytes*16/orig_bytes:.2f} b/w, -{(1-comp_bytes/orig_bytes)*100:.2f}%) ===")
        print("  Weight roundtrip: BIT-EXACT across all 12 tensors!")
        for seq_len in (1, 16, 32):
            x = (mx.random.normal((1, seq_len, cfg.hidden_size), key=mx.random.key(123)) * 0.1).astype(mx.bfloat16)
            mx.eval(x)
            y_ref, _ = forward_block_mlx(x, mlx_layer, cfg)
            y_rex, _ = forward_block_rex(x, rex_layer, runner, cfg)
            diff = compare_bf16(y_ref, y_rex)
            # Warm timing
            for _ in range(3):
                mx.eval(forward_block_mlx(x, mlx_layer, cfg)[0])
                mx.eval(forward_block_rex(x, rex_layer, runner, cfg)[0])
            mx.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                mx.eval(forward_block_mlx(x, mlx_layer, cfg)[0])
            mx.synchronize()
            t_mlx = (time.perf_counter() - t0) / 10 * 1000.0
            t0 = time.perf_counter()
            for _ in range(10):
                mx.eval(forward_block_rex(x, rex_layer, runner, cfg)[0])
            mx.synchronize()
            t_rex = (time.perf_counter() - t0) / 10 * 1000.0
            print(f"  seq={seq_len:2d}: bits_diff={diff['bit_mismatches']}/{diff['total']} max_abs={diff['max_abs_diff']:.6f} max_ulp={diff['max_ulp_diff']} | MLX={t_mlx:.3f}ms {cname}={t_rex:.3f}ms ({t_mlx/t_rex:.3f}x)")


if __name__ == "__main__":
    main()
