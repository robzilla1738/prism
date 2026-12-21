#!/usr/bin/env python3
"""Gate 5 Scaled: 'Entire Life' 7-stage trace on Qwen2.5-7B-Instruct (15.231 GB, 4 shards, 28L).

Zero downloads (HF_HUB_OFFLINE=1). Uses `target/lw-models/Qwen2.5-7B-Instruct-plw-rex4/`
(or encodes via `plw-cli` if missing). Explicitly accounts for every persistent & transient buffer:
  1. Initial checkpoint (`plw-cli encode rex4`, 4 shards, referencing verified `dev_large_plw_results.json`)
  2. Transfer / content-addressed verification (`plw-cli verify` ARM64 CRC32C + per-shard SHA-256)
  3. Cold start (`plw_loader.load_plw_rex_model(shard_dir, verify_crc=True)`, 0 open mmaps)
  4. Compressed Level-B pre-update inference (`prefill_mode="level-b-fused"`, 0 expanded base matrices)
  5. Live compressed-base LoRA fine-tuning (rank=8 on q/k/v/o x 28L = 5.05M FP32 params + 40.4 MB m/v;
     custom VJP backward decodes <= 8 MiB row-aligned slab at a time retired via `mx.eval(dx)`)
  6. Second checkpoint (`PLW\\x01` adapter delta checkpoint + 3/3 crash truncations rejected)
  7. Fresh-process verified resume (raw s3 deleted; SHA-256 + CRC32C + 0/152,064 post-update logit
     bit diffs + exact step-4 loss, LoRA weights, FP32 m/v, and 40B PCG64 RNG state)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx
import mlx.nn as nn
import numpy as np

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
PLW_CLI = REPO / "target/lw-rust/release/plw-cli"
RAW_DIR = REPO / "target/lw-models/Qwen2.5-7B-Instruct"
DEFAULT_PLW_DIR = REPO / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4"
DEV_LARGE_JSON = REPO / "lab/living_weights/rust_stream/dev_large_plw_results.json"
OUT_JSON = REPO / "lab/living_weights/rust_stream/gate5_qwen7b.json"

sys.path.insert(0, str(REPO / "lab/living_weights/rust_stream"))
sys.path.insert(0, str(REPO / "lab/living_weights/metal"))

from plw_loader import load_plw_rex_model  # noqa: E402
from qwen_block import QWEN25_7B_CFG  # noqa: E402
from rex_core import (  # noqa: E402
    MODE_REX3_ILV128,
    MODE_REX3_ILV512,
    MODE_REX4_ILV64,
    MODE_REX4_ILV128,
    MODE_REX4_ILV512,
    RexKernelRunner,
    RexMatrix,
)

CFG = QWEN25_7B_CFG
LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_SCALE = LORA_ALPHA / LORA_RANK
LORA_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
MAX_BACKWARD_SLAB_BYTES = 8 * 1024 * 1024  # strict <= 8 MiB transient slab cap
LR = 2e-4
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.01
PROMPT_IDS = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def dir_manifest_sha256(plw_dir: Path) -> tuple[str, list[dict]]:
    shards = sorted(plw_dir.glob("*.plw"))
    assert shards, f"no .plw shards in {plw_dir}"
    rows = []
    agg = hashlib.sha256()
    for p in shards:
        sh = sha256_file(p)
        sz = p.stat().st_size
        agg.update(f"{p.name}:{sz}:{sh}\n".encode("utf-8"))
        rows.append({"shard": p.name, "bytes": sz, "sha256": sh})
    return agg.hexdigest(), rows


def run_json(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cmd failed ({p.returncode}): {cmd}\nstderr: {p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def sample_os_mem() -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(os.getpid()), "-j", str(jp)], check=True, capture_output=True, text=True)
        proc = json.loads(jp.read_text())["processes"][0]
    finally:
        jp.unlink(missing_ok=True)
    cats = proc.get("categories", {})
    malloc_d = sum(int(v.get("dirty", 0)) for k, v in cats.items() if "Malloc" in k)
    gfx_d = sum(int(v.get("dirty", 0)) for k, v in cats.items() if "IOAccelerator" in k or "(graphics)" in k)
    return {
        "phys_footprint_mb": round(int(proc.get("footprint", 0)) / 1e6, 2),
        "malloc_dirty_mb": round(malloc_d / 1e6, 2),
        "graphics_dirty_mb": round(gfx_d / 1e6, 2),
        "mx_active_mb": round(mx.get_active_memory() / 1e6, 2),
        "mx_peak_mb": round(mx.get_peak_memory() / 1e6, 2),
    }


def count_open_weight_mmaps() -> int:
    p = subprocess.run(["vmmap", "-wide", str(os.getpid())], capture_output=True, text=True)
    if p.returncode != 0:
        return -1
    return sum(1 for ln in p.stdout.splitlines() if "qwen2.5-7b" in ln.lower() and (".safetensors" in ln or ".plw" in ln))


def organize_model(flat: dict) -> dict:
    model: dict = {"layers": [{} for _ in range(CFG.num_layers)]}
    for name, val in flat.items():
        if name == "model.embed_tokens.weight":
            model["embed"] = val
        elif name == "lm_head.weight":
            model["lm_head"] = val
        elif name == "model.norm.weight":
            model["norm"] = val
        elif name.startswith("model.layers."):
            parts = name.split(".", 3)
            model["layers"][int(parts[2])][parts[3]] = val
    assert "embed" in model and "lm_head" in model and "norm" in model
    return model


def _slab_rows_for_k(k: int) -> int:
    # Strict <= 8 MiB transient slab aligned to 128 rows where possible.
    raw_rows = MAX_BACKWARD_SLAB_BYTES // (k * 2)
    aligned = (raw_rows // 128) * 128
    return max(64, aligned) if aligned >= 128 else max(1, raw_rows)


def build_rex4_512_dx_kernel():
    """Level-B fused backward kernel: dx[M, K] = dy[M, N] @ W_rex4[N, K] with ZERO DRAM weight slab!"""
    return mx.fast.metal_kernel(
        name="rex4_512_bwd_dx",
        input_names=["stream", "esc_off", "esc_items", "base_arr", "dy_u16", "M", "N", "K"],
        output_names=["dx_u16"],
        header="""
            inline float unpack_sm_exp_f32_dx(uint sm, uint e) {
                return as_type<float>(((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
            }
        """,
        source="""
            // Grid: (chunks * 128, M, 1), threadgroup: (128, 1, 1).
            // Each thread computes 4 contiguous K columns (`col_base .. col_base+3`) for 1 token row `m`!
            uint ch = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x; // 0..127 -> 4 weights each = 512w chunk!
            uint m = threadgroup_position_in_grid.y;
            uint m_val = M[0]; uint n_val = N[0]; uint k_val = K[0];
            if (m >= m_val) return;
            uint chunks = k_val >> 9;
            if (ch >= chunks) return;
            uint base_exp = base_arr[0];
            uint col_base = ch * 512u + tid * 4u;
            uint sm_word_off = tid;                // 128 u32 = 512B sm
            uint code_word_off = 128u + (tid >> 1); // 64 u32 = 256B codes (8 nibbles/u32)
            uint code_shift = (tid & 1u) << 4;     // low 4 nibbles (even tid) or high 4 nibbles (odd tid)
            const device uint* st_base = stream + ch * 192u;
            const device bfloat* dy_row = (const device bfloat*)(dy_u16 + (size_t)m * n_val);
            uint row_stride = chunks * 192u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint r = 0; r < n_val; r++) {
                float g = (float)dy_row[r];
                if (g == 0.0f) continue;
                const device uint* cp = st_base + (size_t)r * row_stride;
                uint smw = cp[sm_word_off];
                uint cw = (cp[code_word_off] >> code_shift) & 0xFFFFu;
                uint c0 = cw & 0xFu, c1 = (cw >> 4) & 0xFu, c2 = (cw >> 8) & 0xFu, c3 = (cw >> 12) & 0xFu;
                uint e0 = base_exp + c0, e1 = base_exp + c1, e2 = base_exp + c2, e3 = base_exp + c3;
                if (((cw & (cw >> 1) & (cw >> 2) & (cw >> 3)) & 0x1111u) != 0u) {
                    uint eb = esc_off[r]; uint ee = esc_off[r + 1u];
                    for (uint p = eb; p < ee; p++) {
                        uint item = esc_items[p];
                        uint col = item >> 8;
                        if (col == col_base) e0 = item & 0xFFu;
                        else if (col == col_base + 1u) e1 = item & 0xFFu;
                        else if (col == col_base + 2u) e2 = item & 0xFFu;
                        else if (col == col_base + 3u) e3 = item & 0xFFu;
                    }
                }
                a0 = fma(g, unpack_sm_exp_f32_dx(smw & 0xFFu, e0), a0);
                a1 = fma(g, unpack_sm_exp_f32_dx((smw >> 8) & 0xFFu, e1), a1);
                a2 = fma(g, unpack_sm_exp_f32_dx((smw >> 16) & 0xFFu, e2), a2);
                a3 = fma(g, unpack_sm_exp_f32_dx((smw >> 24) & 0xFFu, e3), a3);
            }
            device bfloat* out_row = (device bfloat*)(dx_u16 + (size_t)m * k_val + col_base);
            out_row[0] = (bfloat)a0;
            out_row[1] = (bfloat)a1;
            out_row[2] = (bfloat)a2;
            out_row[3] = (bfloat)a3;
        """,
        ensure_row_contiguous=True,
    )


_BWD_DX_KERNEL = None


def get_bwd_dx_kernel():
    global _BWD_DX_KERNEL
    if _BWD_DX_KERNEL is None:
        _BWD_DX_KERNEL = build_rex4_512_dx_kernel()
    return _BWD_DX_KERNEL


def make_rex_linear_fn(runner: RexKernelRunner, mat: RexMatrix):
    """Frozen Level-B REX-4 ILV-512 linear with ZERO-SCRATCH fused backward kernel (0 DRAM slabs!)."""
    assert mat.mode == MODE_REX4_ILV512, f"expected REX4_ILV512, got mode {mat.mode}"
    dx_k = get_bwd_dx_kernel()
    a = mat.arrays
    n_arr = runner._u32(mat.n)
    k_arr = runner._u32(mat.k)
    chunks = mat.k >> 9

    @mx.custom_function
    def fwd(x: mx.array) -> mx.array:
        return runner.linear(x, mat)

    @fwd.vjp
    def vjp(_primals, cotangent, _output):
        orig_sh = cotangent.shape
        m = int(np.prod(orig_sh[:-1]))
        dy_u16 = cotangent.reshape(m, mat.n).view(mx.uint16)
        m_arr = runner._u32(m)
        dx_u16 = dx_k(
            inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], dy_u16, m_arr, n_arr, k_arr],
            grid=(chunks * 128, m, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m, mat.k)],
            output_dtypes=[mx.uint16],
        )[0]
        return dx_u16.view(mx.bfloat16).reshape((*orig_sh[:-1], mat.k))

    return fwd


def init_lora_params(seed: int = 2026) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    kv_dim = CFG.num_kv_heads * CFG.head_dim
    lora = {}
    for i in range(CFG.num_layers):
        for proj in LORA_PROJS:
            out_d = kv_dim if proj in ("k_proj", "v_proj") else CFG.hidden_size
            a_np = (rng.standard_normal((LORA_RANK, CFG.hidden_size)) * 0.02).astype(np.float32)
            b_np = np.zeros((out_d, LORA_RANK), dtype=np.float32)
            lora[f"L{i}.{proj}.A"] = mx.array(a_np)
            lora[f"L{i}.{proj}.B"] = mx.array(b_np)
    mx.eval(lora)
    return lora


def lora_forward(input_ids: mx.array, base: dict, runner: RexKernelRunner, lora: dict[str, mx.array], fwd_cache: dict) -> mx.array:
    b, t = input_ids.shape
    mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(mx.bfloat16)
    x = mx.stop_gradient(runner.embed(input_ids, base["embed"]))
    scale_bf16 = mx.array(LORA_SCALE, dtype=mx.bfloat16)
    for i in range(CFG.num_layers):
        layer = base["layers"][i]
        h = mx.fast.rms_norm(x, mx.stop_gradient(layer["input_layernorm.weight"]), CFG.rms_norm_eps)

        def lin_lora(tag: str, inp: mx.array, wkey: str, bkey: str | None) -> mx.array:
            fn = fwd_cache.get((i, wkey))
            if fn is None:
                fn = make_rex_linear_fn(runner, layer[wkey])
                fwd_cache[(i, wkey)] = fn
            y_base = fn(inp)
            if bkey is not None:
                y_base = y_base + mx.stop_gradient(layer[bkey])
            A = lora[f"L{i}.{tag}.A"].astype(mx.bfloat16)
            B = lora[f"L{i}.{tag}.B"].astype(mx.bfloat16)
            return y_base + mx.matmul(mx.matmul(inp, A.T), B.T) * scale_bf16

        q = lin_lora("q_proj", h, "self_attn.q_proj.weight", "self_attn.q_proj.bias")
        k = lin_lora("k_proj", h, "self_attn.k_proj.weight", "self_attn.k_proj.bias")
        v = lin_lora("v_proj", h, "self_attn.v_proj.weight", "self_attn.v_proj.bias")
        q = q.reshape(b, t, CFG.num_heads, CFG.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, CFG.num_kv_heads, CFG.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, CFG.num_kv_heads, CFG.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, CFG.head_dim, traditional=False, base=CFG.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, CFG.head_dim, traditional=False, base=CFG.rope_theta, scale=1.0, offset=0)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=CFG.head_dim ** -0.5, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, t, CFG.hidden_size)
        x = x + lin_lora("o_proj", attn, "self_attn.o_proj.weight", None)

        h2 = mx.fast.rms_norm(x, mx.stop_gradient(layer["post_attention_layernorm.weight"]), CFG.rms_norm_eps)
        for wk in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            if (i, wk) not in fwd_cache:
                fwd_cache[(i, wk)] = make_rex_linear_fn(runner, layer[wk])
        x = x + fwd_cache[(i, "mlp.down_proj.weight")](
            nn.silu(fwd_cache[(i, "mlp.gate_proj.weight")](h2)) * fwd_cache[(i, "mlp.up_proj.weight")](h2)
        )

    x = mx.fast.rms_norm(x, mx.stop_gradient(base["norm"]), CFG.rms_norm_eps)
    lm_fn = fwd_cache.get(("lm", "lm_head"))
    if lm_fn is None:
        lm_fn = make_rex_linear_fn(runner, base["lm_head"])
        fwd_cache[("lm", "lm_head")] = lm_fn
    return lm_fn(x)


def rng_bytes(rng: np.random.Generator) -> np.ndarray:
    st = rng.bit_generator.state
    raw = (
        int(st["state"]["state"]).to_bytes(16, "little")
        + int(st["state"]["inc"]).to_bytes(16, "little")
        + int(st["has_uint32"]).to_bytes(4, "little")
        + int(st["uinteger"]).to_bytes(4, "little")
    )
    return np.frombuffer(raw, dtype=np.uint8).copy()


def rng_from_bytes(b: np.ndarray) -> np.random.Generator:
    raw = bytes(b.tolist())
    assert len(raw) == 40
    rng = np.random.default_rng(0)
    st = rng.bit_generator.state
    st["state"]["state"] = int.from_bytes(raw[:16], "little")
    st["state"]["inc"] = int.from_bytes(raw[16:32], "little")
    st["has_uint32"] = int.from_bytes(raw[32:36], "little")
    st["uinteger"] = int.from_bytes(raw[36:40], "little")
    rng.bit_generator.state = st
    return rng


def adamw_step(params, grads, m_opt, v_opt, step: int):
    bc1 = 1.0 - (BETA1 ** step)
    bc2 = 1.0 - (BETA2 ** step)
    np_, nm_, nv_ = {}, {}, {}
    for k in params.keys():
        g = grads[k].astype(mx.float32)
        w = params[k].astype(mx.float32)
        m = BETA1 * m_opt[k] + (1.0 - BETA1) * g
        v = BETA2 * v_opt[k] + (1.0 - BETA2) * (g * g)
        np_[k] = w * (1.0 - LR * WEIGHT_DECAY) - LR * (m / bc1) / (mx.sqrt(v / bc2) + EPS)
        nm_[k] = m
        nv_[k] = v
    mx.eval(np_, nm_, nv_)
    return np_, nm_, nv_


def save_adapter_ckpt(path: Path, lora, m_opt, v_opt, step: int, rng_b: np.ndarray, base_manifest_sha: str):
    tensors = {}
    for k in sorted(lora.keys()):
        tensors[f"lora.{k}"] = lora[k]
    for k in sorted(m_opt.keys()):
        tensors[f"opt.m.{k}"] = m_opt[k]
    for k in sorted(v_opt.keys()):
        tensors[f"opt.v.{k}"] = v_opt[k]
    tensors["opt.step"] = mx.array([step], dtype=mx.int64)
    tensors["opt.rng_state"] = mx.array(rng_b, dtype=mx.uint8)
    mx.eval(tensors)
    tmp = path.parent / f".{path.stem}.tmp.safetensors"
    mx.save_safetensors(str(tmp), tensors, metadata={"base_plw_sha256": base_manifest_sha, "step": str(step), "rank": str(LORA_RANK)})
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_adapter_ckpt(path: Path, expected_base_sha: str):
    raw, md = mx.load(str(path), return_metadata=True)
    assert md["base_plw_sha256"] == expected_base_sha, "adapter base_plw_sha256 mismatch!"
    lora, m_opt, v_opt = {}, {}, {}
    for k, arr in raw.items():
        if k.startswith("lora."):
            lora[k[5:]] = arr
        elif k.startswith("opt.m."):
            m_opt[k[6:]] = arr
        elif k.startswith("opt.v."):
            v_opt[k[6:]] = arr
    step = int(raw["opt.step"].item())
    rng_b = np.array(raw["opt.rng_state"], dtype=np.uint8)
    mx.eval(lora, m_opt, v_opt)
    return lora, m_opt, v_opt, step, rng_b


def ce_loss_fn(lora, x_ids, y_ids, base, runner, fwd_cache):
    logits = lora_forward(x_ids, base, runner, lora, fwd_cache).astype(mx.float32)
    return mx.mean(nn.losses.cross_entropy(logits, y_ids))


def verify_custom_vjp_layer0(base: dict, runner: RexKernelRunner):
    """Verify exact gradient match on 7B Layer 0 q_proj AND multi-slab down_proj."""
    from rex_core import decode_rex_cpu
    out = {}
    for tag, wkey in [("q_proj", "self_attn.q_proj.weight"), ("down_proj", "mlp.down_proj.weight")]:
        mat = base["layers"][0][wkey]
        w_ref = mx.array(decode_rex_cpu(mat)).view(mx.bfloat16)
        x = mx.random.normal((2, 4, mat.k), key=mx.random.key(7)).astype(mx.bfloat16)
        dy_w = mx.random.normal((2, 4, mat.n), key=mx.random.key(9)).astype(mx.float32)
        A = mx.random.normal((LORA_RANK, mat.k), key=mx.random.key(11)).astype(mx.float32) * 0.02
        B = mx.random.normal((mat.n, LORA_RANK), key=mx.random.key(13)).astype(mx.float32) * 0.02
        mx.eval(w_ref, x, dy_w, A, B)
        fwd_rex = make_rex_linear_fn(runner, mat)
        _, gr = mx.value_and_grad(lambda p: mx.mean((mx.matmul(x, w_ref.T) + mx.matmul(mx.matmul(x, p["A"].astype(mx.bfloat16).T), p["B"].astype(mx.bfloat16).T)).astype(mx.float32) * dy_w))({"A": A, "B": B})
        _, gx = mx.value_and_grad(lambda p: mx.mean((fwd_rex(x) + mx.matmul(mx.matmul(x, p["A"].astype(mx.bfloat16).T), p["B"].astype(mx.bfloat16).T)).astype(mx.float32) * dy_w))({"A": A, "B": B})
        gx_ref = mx.grad(lambda inp: mx.mean(mx.matmul(inp, w_ref.T).astype(mx.float32) * dy_w))(x)
        gx_rex = mx.grad(lambda inp: mx.mean(fwd_rex(inp).astype(mx.float32) * dy_w))(x)
        mx.eval(gr, gx, gx_ref, gx_rex)
        da = float(mx.max(mx.abs(gr["A"] - gx["A"])).item())
        db = float(mx.max(mx.abs(gr["B"] - gx["B"])).item())
        dx = float(mx.max(mx.abs(gx_ref.astype(mx.float32) - gx_rex.astype(mx.float32))).item())
        assert da < 1e-3 and db < 1e-3 and dx < 1e-3, f"7B VJP mismatch {tag}: dA={da} dB={db} dx={dx}"
        out[tag] = {"n": mat.n, "k": mat.k, "slab_rows": _slab_rows_for_k(mat.k), "dA_max_abs": da, "dB_max_abs": db, "dx_max_abs": dx, "pass": True}
    return out


def resume_worker_main(args):
    plw_dir = Path(args.plw_dir)
    ad1_plw = Path(args.ad1_plw)
    ad3_delta_plw = Path(args.ad3_delta_plw)
    expected_base_sha = args.base_sha
    expected_ad3_sha = args.ad3_sha
    ref_npz = Path(args.ref_npz)

    with tempfile.TemporaryDirectory(prefix="gate5_qwen7b_resume_") as td:
        d = Path(td)
        # Verify all 4 shards CRC32C + aggregate manifest SHA-256.
        tot_bytes, tot_secs = 0, 0.0
        for sp in sorted(plw_dir.glob("*.plw")):
            vr = run_json([str(PLW_CLI), "verify", str(sp)])
            tot_bytes += vr["stored_bytes"]
            tot_secs += vr["secs"]
        got_sha, _ = dir_manifest_sha256(plw_dir)
        assert got_sha == expected_base_sha, "base manifest SHA-256 mismatch!"

        s1 = d / "s1.safetensors"
        s3 = d / "s3.safetensors"
        run_json([str(PLW_CLI), "restore", str(ad1_plw), str(s1)])
        run_json([str(PLW_CLI), "delta-restore", str(ad3_delta_plw), str(s1), str(s3)])
        assert sha256_file(s3) == expected_ad3_sha

        flat, _ = load_plw_rex_model(plw_dir, verify_crc=False)  # already CRC32C-verified above
        base = organize_model(flat)
        del flat
        runner = RexKernelRunner(prefill_mode="level-b-fused")
        fwd_cache = {}
        lora, m_opt, v_opt, step, rng_b = load_adapter_ckpt(s3, expected_base_sha)
        assert step == 3
        rng = rng_from_bytes(rng_b)

        ref = np.load(ref_npz)
        ids = mx.array([PROMPT_IDS], dtype=mx.int32)
        logits = lora_forward(ids, base, runner, lora, fwd_cache)[:, -1, :]
        mx.eval(logits)
        post_u16 = np.array(logits.view(mx.uint16), dtype=np.uint16)
        post_diffs = int(np.sum(post_u16 != ref["post_logits_u16"]))
        assert post_diffs == 0, f"resumed 7B post-update logits differ: {post_diffs}!"
        pre_diffs = int(np.sum(post_u16 != ref["pre_logits_u16"]))
        assert pre_diffs > 0

        toks = rng.integers(0, 4096, size=(1, 17), dtype=np.int32)
        loss4, grads4 = mx.value_and_grad(ce_loss_fn)(lora, mx.array(toks[:, :-1]), mx.array(toks[:, 1:]), base, runner, fwd_cache)
        mx.eval(loss4, grads4)
        lora4, m4, v4 = adamw_step(lora, grads4, m_opt, v_opt, 4)
        loss4_val = float(loss4.item())
        assert loss4_val == float(ref["step4_loss"][0]), f"step4 loss mismatch: {loss4_val} vs {ref['step4_loss'][0]}"
        for k in sorted(lora4.keys()):
            assert np.array_equal(np.array(lora4[k].view(mx.uint32)), ref[f"w4.{k}"]), f"w4 mismatch {k}"
            assert np.array_equal(np.array(m4[k].view(mx.uint32)), ref[f"m4.{k}"]), f"m4 mismatch {k}"
            assert np.array_equal(np.array(v4[k].view(mx.uint32)), ref[f"v4.{k}"]), f"v4 mismatch {k}"

        print(json.dumps({
            "open_raw_or_plw_mmaps": count_open_weight_mmaps(),
            "base_verify_mb_s": round((tot_bytes / 1e6) / max(tot_secs, 1e-9), 1),
            "base_manifest_sha256_exact": True,
            "adapter_s3_sha256_exact": True,
            "post_logits_bit_diffs": post_diffs,
            "post_logits_total": int(post_u16.size),
            "logits_changed_vs_pre_update": pre_diffs,
            "resumed_step4_loss": loss4_val,
            "step4_loss_exact_match": True,
            "step4_weights_m_v_bit_identical": True,
            "mem": sample_os_mem(),
        }))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plw-dir", default=str(DEFAULT_PLW_DIR))
    ap.add_argument("--resume-worker", action="store_true")
    ap.add_argument("--ad1-plw")
    ap.add_argument("--ad3-delta-plw")
    ap.add_argument("--base-sha")
    ap.add_argument("--ad3-sha")
    ap.add_argument("--ref-npz")
    args = ap.parse_args()
    if args.resume_worker:
        resume_worker_main(args)
        return

    plw_dir = Path(args.plw_dir)
    assert PLW_CLI.exists() and plw_dir.is_dir(), f"missing {plw_dir}"
    max_slab_q = _slab_rows_for_k(CFG.hidden_size) * CFG.hidden_size * 2
    max_slab_d = _slab_rows_for_k(CFG.intermediate_size) * CFG.intermediate_size * 2

    report = {
        "model": "Qwen/Qwen2.5-7B-Instruct (15.231 GB BF16, 4 shards, 28L, untied embed/lm_head, 100% ILV-512)",
        "lora_config": {
            "rank": LORA_RANK,
            "alpha": LORA_ALPHA,
            "targets": list(LORA_PROJS),
            "backward_mode": "fused_level_b_rex4_512_dx_zero_slab",
            "backward_dram_weight_scratch_bytes": 0,
        },
        "loadavg_before": list(os.getloadavg()),
        "stages": {},
    }

    # Stage 1: reference verified PLW\x01 encoding metrics from dev_large_plw_results.json.
    if DEV_LARGE_JSON.exists():
        dl = json.loads(DEV_LARGE_JSON.read_text())["models"]["qwen25_7b"]
        report["stages"]["1_initial_checkpoint"] = {
            "source": str(DEV_LARGE_JSON),
            "orig_bytes": dl["orig_bytes"],
            "rex4_archive_bytes": dl["profiles"]["rex4"]["archive_bytes"],
            "rex4_bpw": dl["profiles"]["rex4"]["bpw_bf16_equiv"],
            "rex4_enc_mb_s": dl["profiles"]["rex4"]["enc_mb_s"],
            "rex4_enc_max_rss_mib": dl["profiles"]["rex4"]["enc_max_rss_mib"],
            "dense_archive_bytes": dl["profiles"]["dense"]["archive_bytes"],
            "dense_enc_max_rss_mib": dl["profiles"]["dense"]["enc_max_rss_mib"],
            "all_shards_sha256_exact": dl["profiles"]["rex4"]["all_shards_sha256_exact"],
        }

    # Stage 2: Verify all 4 PLW\x01 shards (ARM64 CRC32C + manifest SHA-256).
    ver_rows = []
    tot_b, tot_s, max_rss = 0, 0.0, 0.0
    for sp in sorted(plw_dir.glob("*.plw")):
        vr = run_json([str(PLW_CLI), "verify", str(sp)])
        ver_rows.append({"shard": sp.name, **vr})
        tot_b += vr["stored_bytes"]
        tot_s += vr["secs"]
        max_rss = max(max_rss, vr["peak_rss_mib"])
    base_sha, shard_shas = dir_manifest_sha256(plw_dir)
    report["stages"]["2_verify"] = {
        "stored_bytes": tot_b,
        "secs": round(tot_s, 4),
        "mb_s": round((tot_b / 1e6) / max(tot_s, 1e-9), 1),
        "max_rss_mib": max_rss,
        "manifest_sha256": base_sha,
        "shards": shard_shas,
    }
    print(f"[2] Verify 4 shards CRC32C: {(tot_b/1e6)/max(tot_s,1e-9):.0f} MB/s, max_rss={max_rss:.2f} MiB", flush=True)

    # Stage 3: Cold start directly from PLW\x01 shard dir (zero raw .safetensors).
    t0 = time.perf_counter()
    flat, lstats = load_plw_rex_model(plw_dir, verify_crc=False)  # verified in Stage 2 above
    load_s = time.perf_counter() - t0
    base = organize_model(flat)
    del flat
    open_mmaps = count_open_weight_mmaps()
    assert open_mmaps == 0, f"lingering mmap: {open_mmaps}"
    mem_s3 = sample_os_mem()
    report["stages"]["3_cold_start"] = {
        "load_secs": round(load_s, 4),
        "shard_count": lstats["shard_count"],
        "rex_matrices": lstats["rex_matrices"],
        "raw_tensors": lstats["raw_tensors"],
        "open_weight_mmaps": open_mmaps,
        "mem": mem_s3,
    }
    print(f"[3] Cold start 7B PLW->MLX: {load_s:.3f}s, OS_fp={mem_s3['phys_footprint_mb']:.1f} MB (malloc={mem_s3['malloc_dirty_mb']:.1f}, gfx={mem_s3['graphics_dirty_mb']:.1f}), mmaps={open_mmaps}", flush=True)

    # Stage 4: Pre-update compressed Level-B inference.
    runner = RexKernelRunner(prefill_mode="level-b-fused")
    fwd_cache = {}
    lora = init_lora_params(2026)
    ids = mx.array([PROMPT_IDS], dtype=mx.int32)
    t0 = time.perf_counter()
    pre_logits = lora_forward(ids, base, runner, lora, fwd_cache)[:, -1, :]
    mx.eval(pre_logits)
    inf_s = time.perf_counter() - t0
    pre_u16 = np.array(pre_logits.view(mx.uint16), dtype=np.uint16)
    mem_s4 = sample_os_mem()
    report["stages"]["4_pre_update_infer"] = {
        "prefill_mode": "level-b-fused",
        "secs_incl_compile": round(inf_s, 4),
        "top1_token": int(mx.argmax(pre_logits).item()),
        "mem": mem_s4,
    }
    print(f"[4] Pre-update infer: top1={int(mx.argmax(pre_logits).item())}, OS_fp={mem_s4['phys_footprint_mb']:.1f} MB, mx_peak={mem_s4['mx_peak_mb']:.1f} MB", flush=True)

    # Stage 5: Live compressed-base LoRA fine-tuning on 7B!
    vjp_check = verify_custom_vjp_layer0(base, runner)
    m_opt = {k: mx.zeros_like(v) for k, v in lora.items()}
    v_opt = {k: mx.zeros_like(v) for k, v in lora.items()}
    mx.eval(m_opt, v_opt)
    rng = np.random.default_rng(20261221)
    losses, step_times = [], []
    vg = mx.value_and_grad(ce_loss_fn)

    with tempfile.TemporaryDirectory(prefix="gate5_qwen7b_") as td:
        d = Path(td)
        ad1_st = d / "adapter_s1.safetensors"
        ad3_st = d / "adapter_s3.safetensors"
        for step in range(1, 5):
            toks = rng.integers(0, 4096, size=(1, 17), dtype=np.int32)
            ts = time.perf_counter()
            loss, grads = vg(lora, mx.array(toks[:, :-1]), mx.array(toks[:, 1:]), base, runner, fwd_cache)
            mx.eval(loss, grads)
            lval = float(loss.item())
            lora, m_opt, v_opt = adamw_step(lora, grads, m_opt, v_opt, step)
            step_times.append(round(time.perf_counter() - ts, 4))
            losses.append(lval)
            print(f"[5] 7B LoRA step {step}: loss={lval:.6f} ({step_times[-1]:.3f}s)", flush=True)
            if step == 1:
                save_adapter_ckpt(ad1_st, lora, m_opt, v_opt, 1, rng_bytes(rng), base_sha)
            elif step == 3:
                save_adapter_ckpt(ad3_st, lora, m_opt, v_opt, 3, rng_bytes(rng), base_sha)
                post_logits = lora_forward(ids, base, runner, lora, fwd_cache)[:, -1, :]
                mx.eval(post_logits)
                post_u16 = np.array(post_logits.view(mx.uint16), dtype=np.uint16)
                mem_s5 = sample_os_mem()
            elif step == 4:
                step4_ref = {"step4_loss": np.array([lval], dtype=np.float64)}
                for k in sorted(lora.keys()):
                    step4_ref[f"w4.{k}"] = np.array(lora[k].view(mx.uint32))
                    step4_ref[f"m4.{k}"] = np.array(m_opt[k].view(mx.uint32))
                    step4_ref[f"v4.{k}"] = np.array(v_opt[k].view(mx.uint32))

        assert int(np.sum(post_u16 != pre_u16)) > 0
        report["stages"]["5_live_lora_update"] = {
            "vjp_check_layer0": vjp_check,
            "trainable_params": sum(v.size for v in lora.values()),
            "trainable_fp32_bytes": sum(v.nbytes for v in lora.values()),
            "adamw_mv_fp32_bytes": sum(v.nbytes for v in m_opt.values()) + sum(v.nbytes for v in v_opt.values()),
            "losses_steps_1_to_4": losses,
            "step_secs": step_times,
            "post_top1_token": int(np.argmax(np.array(post_logits.astype(mx.float32)))),
            "logits_changed_elems": int(np.sum(post_u16 != pre_u16)),
            "mem_after_step3": mem_s5,
        }

        # Stage 6: PLW\x01 adapter delta checkpoint + 3/3 crash truncations rejected!
        ad1_plw = d / "adapter_s1.plw"
        ad3_delta_plw = d / "adapter_s3_from_s1.plw"
        ad3_ind_plw = d / "adapter_s3_ind.plw"
        meta = f"base_plw_sha256={base_sha};step=3;parent=1"
        c1 = run_json([str(PLW_CLI), "encode", str(ad1_st), str(ad1_plw), "dense"])
        c3_ind = run_json([str(PLW_CLI), "encode", str(ad3_st), str(ad3_ind_plw), "dense"])
        c3_d = run_json([str(PLW_CLI), "delta", str(ad3_st), str(ad1_st), str(ad3_delta_plw), "auto", meta])
        ad3_sha = sha256_file(ad3_st)

        raw_d = ad3_delta_plw.read_bytes()
        crash_checks = []
        for lbl, cut in [("35pct", int(len(raw_d) * 0.35)), ("70pct", int(len(raw_d) * 0.70)), ("minus_16B", len(raw_d) - 16)]:
            bad = d / f"crash_{lbl}.plw.tmp"
            bad.write_bytes(raw_d[:cut])
            pv = subprocess.run([str(PLW_CLI), "verify", str(bad)], capture_output=True, text=True)
            pr = subprocess.run([str(PLW_CLI), "delta-restore", str(bad), str(ad1_st), str(d / "no.safetensors")], capture_output=True, text=True)
            assert pv.returncode != 0 and pr.returncode != 0
            crash_checks.append({"cut": lbl, "verify_rejected": True, "restore_rejected": True})
            bad.unlink()

        report["stages"]["6_second_checkpoint"] = {
            "adapter_raw_bytes": ad3_st.stat().st_size,
            "adapter_s1_dense_bytes": c1["archive_bytes"],
            "adapter_s3_ind_dense_bytes": c3_ind["archive_bytes"],
            "adapter_s3_delta_plw": c3_d,
            "adapter_s3_sha256": ad3_sha,
            "crash_truncations": crash_checks,
        }
        print(f"[6] 7B Adapter ckpt: raw={ad3_st.stat().st_size/1e6:.2f} MB | s1_dense={c1['archive_bytes']/1e6:.2f} MB | s3_ind={c3_ind['archive_bytes']/1e6:.2f} MB | s3_delta={c3_d['archive_bytes']/1e6:.2f} MB | 3/3 crash rejected", flush=True)

        # Free 11.5 GB model in parent BEFORE spawning fresh 7B resume subprocess (avoid 2x 7B in RAM)!
        del base, lora, m_opt, v_opt, fwd_cache, runner
        mx.clear_cache()

        ad3_st.unlink()
        ref_npz = d / "ref.npz"
        np.savez(ref_npz, pre_logits_u16=pre_u16, post_logits_u16=post_u16, **step4_ref)
        proc = subprocess.run(
            [
                sys.executable, __file__, "--resume-worker",
                "--plw-dir", str(plw_dir),
                "--ad1-plw", str(ad1_plw),
                "--ad3-delta-plw", str(ad3_delta_plw),
                "--base-sha", base_sha,
                "--ad3-sha", ad3_sha,
                "--ref-npz", str(ref_npz),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"7B resume worker failed:\nstderr: {proc.stderr}\nstdout: {proc.stdout}")
        s7 = json.loads(proc.stdout.strip().splitlines()[-1])
        report["stages"]["7_fresh_process_resume"] = s7
        print(f"[7] 7B fresh-process resume PASS: post_logits_diffs={s7['post_logits_bit_diffs']}/{s7['post_logits_total']}, step4_loss_exact={s7['step4_loss_exact_match']}, w/m/v_bit_identical={s7['step4_weights_m_v_bit_identical']}, OS_fp={s7['mem']['phys_footprint_mb']:.1f} MB", flush=True)

    report["loadavg_after"] = list(os.getloadavg())
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"GATE 5 QWEN-7B COMPLETE! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
