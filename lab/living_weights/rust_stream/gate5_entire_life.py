#!/usr/bin/env python3
"""Gate 5: 'Entire Life' end-to-end trace on offline SmolLM2-135M (0 bytes downloaded).

Traces all 7 lifecycle stages with OS `phys_footprint`, `ru_maxrss`, `mx_active`/`mx_peak`,
CRC32C, SHA-256, and honest full-width-copy accounting at every boundary:
  1. Initial checkpoint (`plw-cli encode rex4`, plus `dense` archival comparison)
  2. Transfer / content-addressed verification (`plw-cli verify` ARM64 CRC32C + SHA-256)
  3. Cold start (`plw_loader.py` -> Metal `REX-4`, zero raw `.safetensors`, zero mmaps left open)
  4. Compressed Level-B inference (pre-update logits, `prefill_mode="level-b-sgm"`)
  5. Live update: compressed-base LoRA fine-tuning (rank=8 on q/k/v/o across all 30 layers,
     custom VJP with bounded <= 2.36 MiB backward slab decode; 0 persistent full-width base matrices!)
  6. Second checkpoint (`PLW\\x01` adapter delta checkpoint + mid-write crash truncation rejection)
  7. Fresh-process verified resume (SHA-256 + CRC32C + bit-identical post-update logits, weights,
     FP32 AdamW m/v, step, RNG, and resumed step-4 loss)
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
SMOLLM_RAW = REPO / "target/holdout-v3-data/hf_smollm2_135m.safetensors"
OUT_JSON = REPO / "lab/living_weights/rust_stream/gate5_entire_life.json"

sys.path.insert(0, str(REPO / "lab/living_weights/rust_stream"))
sys.path.insert(0, str(REPO / "lab/living_weights/metal"))

from plw_loader import load_plw_rex_model  # noqa: E402
from qwen_block import SMOLLM2_135M_CFG  # noqa: E402
from rex_core import RexKernelRunner, RexMatrix  # noqa: E402

CFG = SMOLLM2_135M_CFG
LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_SCALE = LORA_ALPHA / LORA_RANK
LORA_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
BACKWARD_SLAB_ROWS = 2048  # <= 2048 * 576 * 2 = 2.36 MB max transient base slab!
LR = 5e-4
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.01
PROMPT_IDS = [1, 15043, 318, 257, 1332, 286, 262, 4437, 290, 340, 318, 1277]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_json(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cmd failed ({p.returncode}): {cmd}\nstderr: {p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def sample_os_mem() -> dict:
    pid = os.getpid()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(pid), "-j", str(jp)], check=True, capture_output=True, text=True)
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
    return sum(1 for ln in p.stdout.splitlines() if "smollm" in ln.lower() and (".safetensors" in ln or ".plw" in ln))


def organize_model(flat: dict) -> dict:
    model: dict = {"layers": [{} for _ in range(CFG.num_layers)]}
    for name, val in flat.items():
        if name == "model.embed_tokens.weight":
            model["embed"] = val
        elif name == "model.norm.weight":
            model["norm"] = val
        elif name.startswith("model.layers."):
            parts = name.split(".", 3)
            model["layers"][int(parts[2])][parts[3]] = val
    return model


def make_rex_linear_fn(runner: RexKernelRunner, mat: RexMatrix):
    """Frozen Level-B REX-4 linear with bounded <= 2.36 MB backward slab decode (0 persistent full-width base)."""
    dec_k = runner.k["rex4_decode_slab_64"] if mat.mode == 1 else runner.k["rex4_decode_slab_128"]
    a = mat.arrays
    k_arr = runner._u32(mat.k)

    def _decode_slab(rs: int, ns: int) -> mx.array:
        rs_a = runner._u32(rs)
        ns_a = runner._u32(ns)
        gx = ((ns + 7) // 8) * 256
        w_u16 = dec_k(
            inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], rs_a, ns_a, k_arr],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(ns, mat.k)],
            output_dtypes=[mx.uint16],
        )[0]
        return w_u16.view(mx.bfloat16)

    @mx.custom_function
    def fwd(x: mx.array) -> mx.array:
        return runner.linear(x, mat)

    @fwd.vjp
    def vjp(primals, cotangent, _output):
        orig_sh = cotangent.shape
        m = int(np.prod(orig_sh[:-1]))
        dy = cotangent.reshape(m, mat.n)
        target_sh = (*orig_sh[:-1], mat.k)
        if mat.n <= BACKWARD_SLAB_ROWS:
            w_s = _decode_slab(0, mat.n)
            return mx.matmul(dy, w_s).reshape(target_sh)
        # Bounded-slab streaming backward: retire each <= 2.36 MB slab via mx.eval before decoding the next!
        dx = mx.zeros((m, mat.k), dtype=dy.dtype)
        for rs in range(0, mat.n, BACKWARD_SLAB_ROWS):
            ns = min(BACKWARD_SLAB_ROWS, mat.n - rs)
            w_s = _decode_slab(rs, ns)
            dx = dx + mx.matmul(dy[:, rs : rs + ns], w_s)
            mx.eval(dx)
        return dx.reshape(target_sh)

    return fwd


def init_lora_params(seed: int = 2026) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    lora = {}
    for i in range(CFG.num_layers):
        for proj in LORA_PROJS:
            in_d = CFG.hidden_size
            out_d = CFG.num_kv_heads * CFG.head_dim if proj in ("k_proj", "v_proj") else CFG.hidden_size
            # FP32 master adapter weights (tiny: 4.42 MB total for all 30 layers!).
            a_np = (rng.standard_normal((LORA_RANK, in_d)) * 0.02).astype(np.float32)
            b_np = np.zeros((out_d, LORA_RANK), dtype=np.float32)
            lora[f"L{i}.{proj}.A"] = mx.array(a_np)
            lora[f"L{i}.{proj}.B"] = mx.array(b_np)
    mx.eval(lora)
    return lora


def lora_forward(input_ids: mx.array, base: dict, runner: RexKernelRunner, lora: dict[str, mx.array], fwd_cache: dict) -> mx.array:
    b, t = input_ids.shape
    mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(mx.bfloat16)
    # Zero-copy REX-4 embedding lookup (frozen base).
    x = mx.stop_gradient(runner.embed(input_ids, base["embed"]))
    for i in range(CFG.num_layers):
        layer = base["layers"][i]
        h = mx.fast.rms_norm(x, mx.stop_gradient(layer["input_layernorm.weight"]), CFG.rms_norm_eps)

        def lin_lora(tag: str, inp: mx.array, wkey: str) -> mx.array:
            fn = fwd_cache.get((i, wkey))
            if fn is None:
                fn = make_rex_linear_fn(runner, layer[wkey])
                fwd_cache[(i, wkey)] = fn
            y_base = fn(inp)
            A = lora[f"L{i}.{tag}.A"].astype(mx.bfloat16)
            B = lora[f"L{i}.{tag}.B"].astype(mx.bfloat16)
            y_lora = mx.matmul(mx.matmul(inp, A.T), B.T) * mx.array(LORA_SCALE, dtype=mx.bfloat16)
            return y_base + y_lora

        q = lin_lora("q_proj", h, "self_attn.q_proj.weight")
        k = lin_lora("k_proj", h, "self_attn.k_proj.weight")
        v = lin_lora("v_proj", h, "self_attn.v_proj.weight")
        q = q.reshape(b, t, CFG.num_heads, CFG.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, CFG.num_kv_heads, CFG.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, CFG.num_kv_heads, CFG.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, CFG.head_dim, traditional=False, base=CFG.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, CFG.head_dim, traditional=False, base=CFG.rope_theta, scale=1.0, offset=0)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=CFG.head_dim ** -0.5, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, t, CFG.hidden_size)
        x = x + lin_lora("o_proj", attn, "self_attn.o_proj.weight")

        h2 = mx.fast.rms_norm(x, mx.stop_gradient(layer["post_attention_layernorm.weight"]), CFG.rms_norm_eps)
        gate_fn = fwd_cache.get((i, "mlp.gate_proj.weight"))
        if gate_fn is None:
            gate_fn = make_rex_linear_fn(runner, layer["mlp.gate_proj.weight"])
            fwd_cache[(i, "mlp.gate_proj.weight")] = gate_fn
        up_fn = fwd_cache.get((i, "mlp.up_proj.weight"))
        if up_fn is None:
            up_fn = make_rex_linear_fn(runner, layer["mlp.up_proj.weight"])
            fwd_cache[(i, "mlp.up_proj.weight")] = up_fn
        down_fn = fwd_cache.get((i, "mlp.down_proj.weight"))
        if down_fn is None:
            down_fn = make_rex_linear_fn(runner, layer["mlp.down_proj.weight"])
            fwd_cache[(i, "mlp.down_proj.weight")] = down_fn
        x = x + down_fn(nn.silu(gate_fn(h2)) * up_fn(h2))

    x = mx.fast.rms_norm(x, mx.stop_gradient(base["norm"]), CFG.rms_norm_eps)
    lm_fn = fwd_cache.get(("lm", "embed"))
    if lm_fn is None:
        lm_fn = make_rex_linear_fn(runner, base["embed"])
        fwd_cache[("lm", "embed")] = lm_fn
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


def save_adapter_ckpt(path: Path, lora, m_opt, v_opt, step: int, rng_b: np.ndarray, base_sha: str):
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
    mx.save_safetensors(str(tmp), tensors, metadata={"base_plw_sha256": base_sha, "step": str(step), "rank": str(LORA_RANK)})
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
    """Verify our bounded-slab custom VJP matches stock uncompressed autograd on Layer 0 q_proj."""
    from rex_core import decode_rex_cpu
    mat = base["layers"][0]["self_attn.q_proj.weight"]
    w_ref = mx.array(decode_rex_cpu(mat)).view(mx.bfloat16)
    x = mx.random.normal((2, 4, CFG.hidden_size), key=mx.random.key(7)).astype(mx.bfloat16)
    dy_w = mx.random.normal((2, 4, CFG.hidden_size), key=mx.random.key(9)).astype(mx.float32)
    A = mx.random.normal((LORA_RANK, CFG.hidden_size), key=mx.random.key(11)).astype(mx.float32) * 0.02
    B = mx.random.normal((CFG.hidden_size, LORA_RANK), key=mx.random.key(13)).astype(mx.float32) * 0.02
    mx.eval(w_ref, x, dy_w, A, B)

    fwd_rex = make_rex_linear_fn(runner, mat)

    def l_ref(p):
        y = mx.matmul(x, w_ref.T) + mx.matmul(mx.matmul(x, p["A"].astype(mx.bfloat16).T), p["B"].astype(mx.bfloat16).T)
        return mx.mean(y.astype(mx.float32) * dy_w)

    def l_rex(p):
        y = fwd_rex(x) + mx.matmul(mx.matmul(x, p["A"].astype(mx.bfloat16).T), p["B"].astype(mx.bfloat16).T)
        return mx.mean(y.astype(mx.float32) * dy_w)

    _, gr = mx.value_and_grad(l_ref)({"A": A, "B": B})
    _, gx = mx.value_and_grad(l_rex)({"A": A, "B": B})
    mx.eval(gr, gx)
    # Also test dx propagation through frozen base!
    gx_ref = mx.grad(lambda inp: mx.mean(mx.matmul(inp, w_ref.T).astype(mx.float32) * dy_w))(x)
    gx_rex = mx.grad(lambda inp: mx.mean(fwd_rex(inp).astype(mx.float32) * dy_w))(x)
    mx.eval(gx_ref, gx_rex)
    da_err = float(mx.max(mx.abs(gr["A"] - gx["A"])).item())
    db_err = float(mx.max(mx.abs(gr["B"] - gx["B"])).item())
    dx_err = float(mx.max(mx.abs(gx_ref.astype(mx.float32) - gx_rex.astype(mx.float32))).item())
    assert da_err < 1e-3 and db_err < 1e-3 and dx_err < 1e-3, f"VJP mismatch: dA={da_err} dB={db_err} dx={dx_err}"
    return {"dA_max_abs": da_err, "dB_max_abs": db_err, "dx_max_abs": dx_err, "pass": True}


def resume_worker_main(args):
    """Stage 7: fresh Python process — zero raw .safetensors touched!"""
    base_plw = Path(args.base_plw)
    ad1_plw = Path(args.ad1_plw)
    ad3_delta_plw = Path(args.ad3_delta_plw)
    expected_base_sha = args.base_sha
    expected_ad3_sha = args.ad3_sha
    ref_npz = Path(args.ref_npz)

    with tempfile.TemporaryDirectory(prefix="gate5_resume_") as td:
        d = Path(td)
        # 1. Verify base PLW CRC32C + SHA-256.
        v_base = run_json([str(PLW_CLI), "verify", str(base_plw)])
        assert sha256_file(base_plw) == expected_base_sha
        # 2. Restore adapter_s1 and delta-restore adapter_s3 (verifying CRC32C + parent CRC + SHA-256).
        s1 = d / "s1.safetensors"
        s3 = d / "s3.safetensors"
        run_json([str(PLW_CLI), "restore", str(ad1_plw), str(s1)])
        run_json([str(PLW_CLI), "delta-restore", str(ad3_delta_plw), str(s1), str(s3)])
        assert sha256_file(s3) == expected_ad3_sha

        # 3. Load frozen base ONLY from PLW\x01 (zero raw .safetensors!).
        flat, _ = load_plw_rex_model(base_plw, verify_crc=True)
        base = organize_model(flat)
        del flat
        runner = RexKernelRunner(prefill_mode="level-b-sgm")
        fwd_cache = {}
        lora, m_opt, v_opt, step, rng_b = load_adapter_ckpt(s3, expected_base_sha)
        assert step == 3
        rng = rng_from_bytes(rng_b)

        # 4. Run compressed Level-B post-update inference & compare BIT-IDENTICAL vs Stage 5!
        ref = np.load(ref_npz)
        ids = mx.array([PROMPT_IDS], dtype=mx.int32)
        logits = lora_forward(ids, base, runner, lora, fwd_cache)[:, -1, :]
        mx.eval(logits)
        post_u16 = np.array(logits.view(mx.uint16), dtype=np.uint16)
        post_diffs = int(np.sum(post_u16 != ref["post_logits_u16"]))
        assert post_diffs == 0, f"resumed post-update logits differ: {post_diffs} bits!"

        # Verify logits actually changed relative to pre-update (proves training updated behavior!).
        pre_diffs = int(np.sum(post_u16 != ref["pre_logits_u16"]))
        assert pre_diffs > 0, "post-update logits did not change from pre-update!"

        # 5. Resume step 4 and assert EXACT bit-identical loss + weights + m + v + rng!
        toks = rng.integers(0, 1024, size=(1, 17), dtype=np.int32)
        loss4, grads4 = mx.value_and_grad(ce_loss_fn)(lora, mx.array(toks[:, :-1]), mx.array(toks[:, 1:]), base, runner, fwd_cache)
        mx.eval(loss4, grads4)
        lora4, m4, v4 = adamw_step(lora, grads4, m_opt, v_opt, 4)
        loss4_val = float(loss4.item())
        assert loss4_val == float(ref["step4_loss"][0]), f"step4 loss mismatch: {loss4_val} vs {ref['step4_loss'][0]}"
        for k in sorted(lora4.keys()):
            assert np.array_equal(np.array(lora4[k].view(mx.uint32)), ref[f"w4.{k}"]), f"w4 mismatch {k}"
            assert np.array_equal(np.array(m4[k].view(mx.uint32)), ref[f"m4.{k}"]), f"m4 mismatch {k}"
            assert np.array_equal(np.array(v4[k].view(mx.uint32)), ref[f"v4.{k}"]), f"v4 mismatch {k}"

        out = {
            "open_raw_or_plw_mmaps": count_open_weight_mmaps(),
            "base_verify_mb_s": v_base["mb_s"],
            "base_sha256_exact": True,
            "adapter_s3_sha256_exact": True,
            "post_logits_bit_diffs": post_diffs,
            "post_logits_total": int(post_u16.size),
            "logits_changed_vs_pre_update": pre_diffs,
            "resumed_step4_loss": loss4_val,
            "step4_loss_exact_match": True,
            "step4_weights_m_v_bit_identical": True,
            "mem": sample_os_mem(),
        }
        print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-worker", action="store_true")
    ap.add_argument("--base-plw")
    ap.add_argument("--ad1-plw")
    ap.add_argument("--ad3-delta-plw")
    ap.add_argument("--base-sha")
    ap.add_argument("--ad3-sha")
    ap.add_argument("--ref-npz")
    args = ap.parse_args()
    if args.resume_worker:
        resume_worker_main(args)
        return

    assert PLW_CLI.exists() and SMOLLM_RAW.exists()
    report = {
        "model": "hf_smollm2_135m.safetensors (30L BF16, 269.06 MB, 211/211 2D matrices REX-4 ILV-64)",
        "lora_config": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "targets": list(LORA_PROJS), "backward_slab_rows": BACKWARD_SLAB_ROWS,
                        "max_transient_base_slab_bytes": BACKWARD_SLAB_ROWS * CFG.hidden_size * 2},
        "loadavg_before": list(os.getloadavg()),
        "full_width_copy_ledger": {
            "stage1_encode": "0 full-model buffers (row-streaming 2-pass Rust, ~3.6 MiB RSS)",
            "stage2_verify": "0 full-model buffers (256 KiB streaming ARM64 CRC32C, ~2.5 MiB RSS)",
            "stage3_load": "0 full-width base matrices (clean mmap closed immediately after upload)",
            "stage4_infer_level_b": "0 full-width base matrices (`level-b-sgm` prefill + REX-4 GEMV)",
            "stage5_lora_train": f"0 persistent full-width base matrices; <= {BACKWARD_SLAB_ROWS * CFG.hidden_size * 2 / 1e6:.2f} MB transient slab retired per call during backward VJP",
            "stage6_delta_ckpt": "0 full-width base matrices (saves only LoRA A/B + FP32 m/v + step + RNG referencing base SHA-256)",
            "stage7_fresh_resume": "0 full-width base matrices (fresh process, 0 raw .safetensors touched)",
        },
        "stages": {},
    }

    with tempfile.TemporaryDirectory(prefix="gate5_life_") as td:
        d = Path(td)
        # Stage 1: Initial checkpoint (REX-4 + Dense archival comparison)
        raw_sha = sha256_file(SMOLLM_RAW)
        base_rex4 = d / "smollm2_base_rex4.plw"
        base_dense = d / "smollm2_base_dense.plw"
        s1_rex = run_json([str(PLW_CLI), "encode", str(SMOLLM_RAW), str(base_rex4), "rex4"])
        s1_dense = run_json([str(PLW_CLI), "encode", str(SMOLLM_RAW), str(base_dense), "dense"])
        base_dense.unlink()
        report["stages"]["1_initial_checkpoint"] = {
            "raw_bytes": SMOLLM_RAW.stat().st_size,
            "raw_sha256": raw_sha,
            "rex4_plw": s1_rex,
            "dense_archive_bytes": s1_dense["archive_bytes"],
            "dense_bpw": s1_dense["bpw_bf16_equiv"],
            "dense_peak_rss_mib": s1_dense["peak_rss_mib"],
        }
        print(f"[1] Encode rex4: {s1_rex['archive_bytes']/1e6:.2f} MB ({s1_rex['bpw_bf16_equiv']:.3f} b/w), rss={s1_rex['peak_rss_mib']:.2f} MiB | dense: {s1_dense['archive_bytes']/1e6:.2f} MB ({s1_dense['bpw_bf16_equiv']:.3f} b/w)")

        # Stage 2: Transfer / content-addressed verification
        v_res = run_json([str(PLW_CLI), "verify", str(base_rex4)])
        base_sha = sha256_file(base_rex4)
        report["stages"]["2_verify"] = {**v_res, "base_plw_sha256": base_sha}
        print(f"[2] Verify CRC32C: {v_res['mb_s']:.0f} MB/s, rss={v_res['peak_rss_mib']:.2f} MiB, sha256={base_sha[:16]}...")

        # Stage 3: Cold start directly from PLW\x01 (zero raw .safetensors)
        t0 = time.perf_counter()
        flat, lstats = load_plw_rex_model(base_rex4, verify_crc=True)
        load_s = time.perf_counter() - t0
        base = organize_model(flat)
        del flat
        open_mmaps = count_open_weight_mmaps()
        mem_s3 = sample_os_mem()
        assert open_mmaps == 0, f"lingering mmap detected: {open_mmaps}"
        report["stages"]["3_cold_start"] = {
            "load_secs": round(load_s, 4),
            "rex_matrices": lstats["rex_matrices"],
            "raw_tensors": lstats["raw_tensors"],
            "open_weight_mmaps": open_mmaps,
            "mem": mem_s3,
        }
        print(f"[3] Cold start PLW->MLX: {load_s:.3f}s, OS_fp={mem_s3['phys_footprint_mb']:.1f} MB (malloc={mem_s3['malloc_dirty_mb']:.1f}, gfx={mem_s3['graphics_dirty_mb']:.1f}), mmaps={open_mmaps}")

        # Stage 4: Pre-update compressed Level-B inference
        runner = RexKernelRunner(prefill_mode="level-b-sgm")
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
            "prefill_mode": "level-b-sgm",
            "secs_incl_compile": round(inf_s, 4),
            "top1_token": int(mx.argmax(pre_logits).item()),
            "mem": mem_s4,
        }
        print(f"[4] Pre-update infer: top1={int(mx.argmax(pre_logits).item())}, OS_fp={mem_s4['phys_footprint_mb']:.1f} MB, mx_peak={mem_s4['mx_peak_mb']:.1f} MB")

        # Stage 5: Live compressed-base LoRA fine-tuning (verify custom VJP first!)
        vjp_check = verify_custom_vjp_layer0(base, runner)
        m_opt = {k: mx.zeros_like(v) for k, v in lora.items()}
        v_opt = {k: mx.zeros_like(v) for k, v in lora.items()}
        mx.eval(m_opt, v_opt)
        rng = np.random.default_rng(20261221)
        losses = []
        step_times = []
        ad1_st = d / "adapter_s1.safetensors"
        ad3_st = d / "adapter_s3.safetensors"
        vg = mx.value_and_grad(ce_loss_fn)

        for step in range(1, 5):
            toks = rng.integers(0, 1024, size=(1, 17), dtype=np.int32)
            ts = time.perf_counter()
            loss, grads = vg(lora, mx.array(toks[:, :-1]), mx.array(toks[:, 1:]), base, runner, fwd_cache)
            mx.eval(loss, grads)
            lval = float(loss.item())
            lora, m_opt, v_opt = adamw_step(lora, grads, m_opt, v_opt, step)
            step_times.append(round(time.perf_counter() - ts, 4))
            losses.append(lval)
            print(f"[5] LoRA step {step}: loss={lval:.6f} ({step_times[-1]:.3f}s)")
            if step == 1:
                save_adapter_ckpt(ad1_st, lora, m_opt, v_opt, 1, rng_bytes(rng), base_sha)
            elif step == 3:
                save_adapter_ckpt(ad3_st, lora, m_opt, v_opt, 3, rng_bytes(rng), base_sha)
                # Capture post-update inference logits for Stage 7 verification!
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

        assert int(np.sum(post_u16 != pre_u16)) > 0, "LoRA update did not change logits!"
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

        # Stage 6: Second checkpoint (PLW\x01 adapter delta + crash truncation rejection!)
        ad1_plw = d / "adapter_s1.plw"
        ad3_delta_plw = d / "adapter_s3_from_s1.plw"
        ad3_ind_plw = d / "adapter_s3_ind.plw"
        meta = f"base_plw_sha256={base_sha};step=3;parent=1".encode("utf-8")
        c1 = run_json([str(PLW_CLI), "encode", str(ad1_st), str(ad1_plw), "dense"])
        c3_ind = run_json([str(PLW_CLI), "encode", str(ad3_st), str(ad3_ind_plw), "dense"])
        c3_d = run_json([str(PLW_CLI), "delta", str(ad3_st), str(ad1_st), str(ad3_delta_plw), "auto", meta.decode()])
        ad3_sha = sha256_file(ad3_st)

        # Simulate mid-write crash truncation on adapter_s3_from_s1.plw.tmp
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
            "adapter_s1_dense_plw": c1,
            "adapter_s3_ind_dense_bytes": c3_ind["archive_bytes"],
            "adapter_s3_delta_plw": c3_d,
            "adapter_s3_sha256": ad3_sha,
            "crash_truncations": crash_checks,
        }
        print(f"[6] Adapter ckpt: raw={ad3_st.stat().st_size/1e6:.2f} MB | dense={c3_ind['archive_bytes']/1e6:.2f} MB | delta={c3_d['archive_bytes']/1e6:.2f} MB | 3/3 crash truncations rejected")

        # Stage 7: Fresh-process verified resume (delete raw adapter_s3 so resume cannot cheat!)
        ad3_st.unlink()
        ref_npz = d / "ref.npz"
        np.savez(ref_npz, pre_logits_u16=pre_u16, post_logits_u16=post_u16, **step4_ref)
        proc = subprocess.run(
            [
                sys.executable, __file__, "--resume-worker",
                "--base-plw", str(base_rex4),
                "--ad1-plw", str(ad1_plw),
                "--ad3-delta-plw", str(ad3_delta_plw),
                "--base-sha", base_sha,
                "--ad3-sha", ad3_sha,
                "--ref-npz", str(ref_npz),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"resume worker failed:\nstderr: {proc.stderr}\nstdout: {proc.stdout}")
        s7 = json.loads(proc.stdout.strip().splitlines()[-1])
        report["stages"]["7_fresh_process_resume"] = s7
        print(f"[7] Fresh-process resume PASS: post_logits_diffs={s7['post_logits_bit_diffs']}/{s7['post_logits_total']}, step4_loss_exact={s7['step4_loss_exact_match']}, w/m/v_bit_identical={s7['step4_weights_m_v_bit_identical']}, mmaps={s7['open_raw_or_plw_mmaps']}, OS_fp={s7['mem']['phys_footprint_mb']:.1f} MB")

    report["loadavg_after"] = list(os.getloadavg())
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"GATE 5 ENTIRE LIFE COMPLETE! Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
