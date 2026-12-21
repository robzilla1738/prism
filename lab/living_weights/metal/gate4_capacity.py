#!/usr/bin/env python3
"""Gate 4 controlled capacity demonstration on Qwen2.5-7B-Instruct (15.23 GB raw BF16).

Runs each arm (`mlx_bf16`, `prism_rex4`, `prism_rex3`, `mlx_q8`, `mlx_q4`) in a separate
fresh OS subprocess under a documented 12.5 GiB (13,421,772,800 B) working-set cap
(`mx.set_memory_limit`, standalone OS `footprint -j`, and `vm_stat` swap/compressor deltas).
Cross-arm logit fidelity is compared against the saved uncompressed BF16 reference logits
without ever double-loading two models in the same process.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

METAL_DIR = Path(__file__).resolve().parent
if str(METAL_DIR) not in sys.path:
    sys.path.insert(0, str(METAL_DIR))

from living_llm import _assign_tensor, forward_mlx, forward_rex, load_model_mlx, load_model_plw  # noqa: E402
from qwen_block import QWEN25_7B_CFG, ModelConfig, bf16_ulp_diff  # noqa: E402
from rex_core import RexKernelRunner  # noqa: E402

REPO_ROOT = METAL_DIR.parents[2]
DEFAULT_MLX_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct"
DEFAULT_REX4_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4"
DEFAULT_REX3_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex3"
CAP_GIB = 12.5
CAP_BYTES = int(CAP_GIB * (1024**3))  # 13,421,772,800 B (typical 16 GB Mac app budget)
PROMPT_IDS = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]
ARMS = ("mlx_bf16", "prism_rex4", "prism_rex3", "mlx_q8", "mlx_q4")


def read_vm_stat() -> dict[str, int]:
    out = subprocess.run(["vm_stat"], check=True, capture_output=True, text=True).stdout
    m_ps = re.search(r"page size of (\d+) bytes", out)
    page_size = int(m_ps.group(1)) if m_ps else 16384
    def grab(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)", out)
        return int(m.group(1)) if m else 0
    return {
        "page_size": page_size,
        "compressor_pages": grab("Pages occupied by compressor"),
        "swapins": grab("Swapins"),
        "swapouts": grab("Swapouts"),
        "pageouts": grab("Pageouts"),
    }


def read_footprint(pid: int | None = None) -> dict:
    pid = os.getpid() if pid is None else pid
    with tempfile.NamedTemporaryFile(suffix=".json") as tf:
        subprocess.run(["footprint", "-j", tf.name, "-p", str(pid)], check=True, capture_output=True)
        raw = json.loads(Path(tf.name).read_text())
    bpu = int(raw.get("bytes per unit", 1))
    proc = raw["processes"][0]
    cats = proc.get("categories", {})
    def cat_dirty(name: str) -> int:
        return int(cats.get(name, {}).get("dirty", 0)) * bpu
    return {
        "phys_footprint_bytes": int(proc["footprint"]) * bpu,
        "peak_footprint_bytes": int(proc.get("auxiliary", {}).get("phys_footprint_peak", proc["footprint"])) * bpu
        if isinstance(proc.get("auxiliary"), dict) and "phys_footprint_peak" in proc.get("auxiliary", {})
        else None,
        "io_accel_dirty_bytes": cat_dirty("IOAccelerator"),
        "io_accel_gfx_dirty_bytes": cat_dirty("IOAccelerator (graphics)"),
        "malloc_large_dirty_bytes": cat_dirty("Malloc Large"),
        "raw_auxiliary": proc.get("auxiliary", {}),
    }


def load_model_quantized(path: Path, cfg: ModelConfig, bits: int, group_size: int = 64) -> tuple[dict, int, int]:
    """Shard-by-shard affine quantization (clearly labeled lossy baseline)."""
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {path}")
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    orig_bytes = 0
    res_bytes = 0
    for fp in files:
        raw = mx.load(str(fp))
        for name in list(raw.keys()):
            arr = raw.pop(name)
            orig_bytes += arr.nbytes
            if arr.ndim == 2 and arr.dtype == mx.bfloat16 and arr.shape[-1] % group_size == 0:
                wq, sc, bi = mx.quantize(arr, group_size=group_size, bits=bits)
                mx.eval(wq, sc, bi)
                res_bytes += wq.nbytes + sc.nbytes + bi.nbytes
                _assign_tensor(model, name, (wq, sc, bi))
            else:
                mx.eval(arr)
                res_bytes += arr.nbytes
                _assign_tensor(model, name, arr)
            del arr
        del raw
        gc.collect()
        mx.clear_cache()
    return model, orig_bytes, res_bytes


def _qlinear(x: mx.array, w_tuple: tuple[mx.array, mx.array, mx.array], group_size: int, bits: int) -> mx.array:
    wq, sc, bi = w_tuple
    return mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=group_size, bits=bits)


def forward_quant(
    input_ids: mx.array,
    model: dict,
    cfg: ModelConfig,
    bits: int,
    group_size: int = 64,
    kv_caches: list | None = None,
    offset: int = 0,
) -> tuple[mx.array, list]:
    ew, es, eb = model["embed"]
    x = mx.dequantize(ew[input_ids], es[input_ids], eb[input_ids], group_size=group_size, bits=bits)
    b, l, _ = x.shape
    new_caches = []
    for i, layer in enumerate(model["layers"]):
        h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
        q = _qlinear(h, layer["self_attn.q_proj.weight"], group_size, bits)
        k = _qlinear(h, layer["self_attn.k_proj.weight"], group_size, bits)
        v = _qlinear(h, layer["self_attn.v_proj.weight"], group_size, bits)
        if cfg.has_qkv_bias:
            q = q + layer["self_attn.q_proj.bias"]
            k = k + layer["self_attn.k_proj.bias"]
            v = v + layer["self_attn.v_proj.bias"]
        q = q.reshape(b, l, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
        if kv_caches is not None:
            k = mx.concatenate([kv_caches[i][0], k], axis=2)
            v = mx.concatenate([kv_caches[i][1], v], axis=2)
        new_caches.append((k, v))
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim**-0.5, mask="causal" if l > 1 else None)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, l, cfg.hidden_size)
        x = x + _qlinear(attn, layer["self_attn.o_proj.weight"], group_size, bits)

        h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        gate = _qlinear(h2, layer["mlp.gate_proj.weight"], group_size, bits)
        up = _qlinear(h2, layer["mlp.up_proj.weight"], group_size, bits)
        x = x + _qlinear((gate * mx.sigmoid(gate)) * up, layer["mlp.down_proj.weight"], group_size, bits)
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    logits = _qlinear(x, model.get("lm_head", model["embed"]), group_size, bits)
    return logits, new_caches


def compare_logits_np(ref_u16: np.ndarray, cand_u16: np.ndarray) -> dict:
    """Compare `[positions, vocab]` BF16 uint16 logits arrays."""
    def u16_to_f32(u: np.ndarray) -> np.ndarray:
        return (u.astype(np.uint32) << 16).view(np.float32)

    bit_diff = int(np.sum(ref_u16 != cand_u16))
    rf = u16_to_f32(ref_u16)
    cf = u16_to_f32(cand_u16)
    abs_d = np.abs(rf - cf)
    r_top1 = np.argmax(rf, axis=-1)
    c_top1 = np.argmax(cf, axis=-1)
    r_top5 = np.argsort(-rf, axis=-1)[:, :5]
    c_top5 = np.argsort(-cf, axis=-1)[:, :5]
    cos_vals = [
        float(np.dot(rf[i], cf[i]) / max(np.linalg.norm(rf[i]) * np.linalg.norm(cf[i]), 1e-12))
        for i in range(rf.shape[0])
    ]
    return {
        "positions": int(rf.shape[0]),
        "total_elements": int(ref_u16.size),
        "bit_mismatches": bit_diff,
        "max_abs_diff": float(np.max(abs_d)),
        "mean_abs_diff": float(np.mean(abs_d)),
        "max_ulp_diff": bf16_ulp_diff(ref_u16, cand_u16) if bit_diff else 0,
        "top1_agree": int(np.sum(r_top1 == c_top1)),
        "top5_exact": sum(int(np.array_equal(r_top5[i], c_top5[i])) for i in range(rf.shape[0])),
        "min_cosine": min(cos_vals),
    }


def _collect_logits(step_fn, prompt_ids: list[int], gen_tokens: int) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Run greedy prompt + decode AND seeded sampling (temp=0.8), capturing exact BF16 uint16 logits."""
    p_arr = mx.array([prompt_ids], dtype=mx.uint32)
    lg_p, kv = step_fn(p_arr, None, 0)
    mx.eval(lg_p)
    prompt_u16 = np.array(lg_p[0].view(mx.uint16), dtype=np.uint16)
    tok = int(mx.argmax(lg_p[:, -1, :], axis=-1).item())
    gen_ids = [tok]
    dec_rows = []
    pos = len(prompt_ids)
    for _ in range(gen_tokens - 1):
        lg, kv = step_fn(mx.array([[tok]], dtype=mx.uint32), kv, pos)
        mx.eval(lg)
        dec_rows.append(np.array(lg[0, 0].view(mx.uint16), dtype=np.uint16))
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        gen_ids.append(tok)
        pos += 1
    dec_u16 = np.stack(dec_rows, axis=0) if dec_rows else np.zeros((0, prompt_u16.shape[-1]), dtype=np.uint16)

    # Seeded sampling check (temp=0.8)
    lg_s, kv_s = step_fn(p_arr, None, 0)
    st = int(mx.random.categorical(lg_s[:, -1, :].astype(mx.float32) / 0.8, key=mx.random.key(0)).item())
    samp_ids = [st]
    for step in range(1, 8):
        lg_s, kv_s = step_fn(mx.array([[st]], dtype=mx.uint32), kv_s, len(prompt_ids) + step - 1)
        st = int(mx.random.categorical(lg_s[:, -1, :].astype(mx.float32) / 0.8, key=mx.random.key(step)).item())
        samp_ids.append(st)
    return prompt_u16, dec_u16, gen_ids, samp_ids


def run_arm(args: argparse.Namespace) -> dict:
    cfg = QWEN25_7B_CFG
    arm = args.arm
    cap_bytes = int(args.cap_gib * (1024**3))
    prev_limit = mx.set_memory_limit(cap_bytes) if args.enforce_cap else None
    vm_before = read_vm_stat()
    mx.reset_peak_memory()
    t_load0 = time.perf_counter()

    if arm == "mlx_bf16":
        model, orig_bytes = load_model_mlx(Path(args.mlx_dir), cfg)
        mx.clear_cache()
        res_bytes = orig_bytes
        fidelity_class = "NATIVE_BF16_REFERENCE"
        step_fn = lambda ids, kv, off: forward_mlx(ids, model, cfg, kv, off)
    elif arm in ("prism_rex4", "prism_rex3"):
        plw_dir = Path(args.rex4_dir if arm == "prism_rex4" else args.rex3_dir)
        runner = RexKernelRunner(prefill_mode=args.prefill, exact_m1=not args.fast_m1)
        model, orig_bytes, res_bytes = load_model_plw(plw_dir, cfg)
        fidelity_class = "LOSSLESS_BF16_FAST_M1" if args.fast_m1 else "LOSSLESS_BF16_EXACT_M1"
        step_fn = lambda ids, kv, off: forward_rex(ids, model, runner, cfg, kv, off)
    else:
        bits = 8 if arm == "mlx_q8" else 4
        model, orig_bytes, res_bytes = load_model_quantized(Path(args.mlx_dir), cfg, bits=bits, group_size=64)
        fidelity_class = f"LOSSY_AFFINE_Q{bits}_G64"
        step_fn = lambda ids, kv, off: forward_quant(ids, model, cfg, bits, 64, kv, off)

    mx.synchronize()
    load_s = time.perf_counter() - t_load0
    vm_after_load = read_vm_stat()
    fp_after_load = read_footprint()
    mx_active_load = int(mx.get_active_memory())
    mx_peak_load = int(mx.get_peak_memory())

    # Warmup (short + long prefill + 1 decode step)
    p_arr = mx.array([PROMPT_IDS], dtype=mx.uint32)
    t_w0 = time.perf_counter()
    lg, kv = step_fn(p_arr, None, 0)
    tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    lg1, kv = step_fn(mx.array([[tok]], dtype=mx.uint32), kv, len(PROMPT_IDS))
    mx.eval(lg1)
    lp = [(i * 131 + 17) % cfg.vocab_size for i in range(args.long_prompt)]
    lg_l, _ = step_fn(mx.array([lp], dtype=mx.uint32), None, 0)
    mx.eval(lg_l)
    mx.synchronize()
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0
    del lg, kv, lg1, lg_l
    mx.clear_cache()

    # Timed greedy decode (batch=1)
    mx.reset_peak_memory()
    t_p0 = time.perf_counter()
    lg, kv = step_fn(p_arr, None, 0)
    next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    mx.synchronize()
    prefill_short_ms = (time.perf_counter() - t_p0) * 1000.0

    gen_ids = [next_tok]
    t_d0 = time.perf_counter()
    for step in range(args.gen_tokens - 1):
        lg, kv = step_fn(mx.array([[next_tok]], dtype=mx.uint32), kv, len(PROMPT_IDS) + step)
        next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        gen_ids.append(next_tok)
    mx.synchronize()
    dec_ms = (time.perf_counter() - t_d0) * 1000.0
    tok_per_s = (args.gen_tokens - 1) / (dec_ms / 1000.0) if args.gen_tokens > 1 else 0.0
    del lg, kv

    # Long context decode (long_prompt + 8 tokens)
    t_lp0 = time.perf_counter()
    lg_l, kv_l = step_fn(mx.array([lp], dtype=mx.uint32), None, 0)
    nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_prefill_ms = (time.perf_counter() - t_lp0) * 1000.0
    t_ld0 = time.perf_counter()
    for i in range(8):
        lg_l, kv_l = step_fn(mx.array([[nt]], dtype=mx.uint32), kv_l, args.long_prompt + i)
        nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_dec_tps = 8.0 / (time.perf_counter() - t_ld0)
    del lg_l, kv_l

    mx_peak_run = int(mx.get_peak_memory())
    fp_after_run = read_footprint()
    vm_after_run = read_vm_stat()

    res = {
        "arm": arm,
        "fidelity_class": fidelity_class,
        "mlx_version": mx.__version__,
        "loadavg_1m_5m_15m": list(os.getloadavg()),
        "cap_gib": args.cap_gib,
        "cap_bytes": cap_bytes,
        "mlx_memory_limit_enforced": bool(args.enforce_cap),
        "mlx_prev_limit_bytes": prev_limit,
        "orig_weight_bytes": orig_bytes,
        "resident_weight_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "warmup_ms": warmup_ms,
        "mlx_active_after_load_bytes": mx_active_load,
        "mlx_peak_after_load_bytes": mx_peak_load,
        "mlx_peak_during_run_bytes": mx_peak_run,
        "os_footprint_after_load": fp_after_load,
        "os_footprint_after_run": fp_after_run,
        "fits_phys_footprint_under_cap": fp_after_run["phys_footprint_bytes"] <= cap_bytes,
        "fits_mlx_peak_under_cap": mx_peak_run <= cap_bytes,
        "fits_strict_under_cap": (fp_after_run["phys_footprint_bytes"] <= cap_bytes) and (mx_peak_run <= cap_bytes),
        "headroom_gib_after_run": (cap_bytes - fp_after_run["phys_footprint_bytes"]) / (1024**3),
        "vm_delta_load": {k: vm_after_load[k] - vm_before[k] for k in ("compressor_pages", "swapins", "swapouts", "pageouts")},
        "vm_delta_total": {k: vm_after_run[k] - vm_before[k] for k in ("compressor_pages", "swapins", "swapouts", "pageouts")},
        "prefill_short_ms": prefill_short_ms,
        "decode_ms": dec_ms,
        "decode_tok_per_s": tok_per_s,
        "long_prompt_len": args.long_prompt,
        "long_prefill_ms": long_prefill_ms,
        "long_decode_tok_per_s": long_dec_tps,
        "greedy_gen_ids": gen_ids,
    }

    # Optional cross-arm full-logit exactness check (kept AFTER footprint capture!)
    if args.save_ref_logits or args.ref_logits:
        p_u16, d_u16, cmp_gen, cmp_samp = _collect_logits(step_fn, PROMPT_IDS, args.gen_tokens)
        if args.save_ref_logits:
            np.savez(args.save_ref_logits, prompt=p_u16, decode=d_u16, greedy=np.array(cmp_gen, dtype=np.int32), sample=np.array(cmp_samp, dtype=np.int32))
        if args.ref_logits:
            ref = np.load(args.ref_logits)
            p_cmp = compare_logits_np(ref["prompt"], p_u16)
            d_cmp = compare_logits_np(ref["decode"], d_u16)
            res["logit_compare"] = {
                "prompt": p_cmp,
                "decode": d_cmp,
                "all_positions_bit_identical": (p_cmp["bit_mismatches"] + d_cmp["bit_mismatches"]) == 0,
                "decode_bit_identical": d_cmp["bit_mismatches"] == 0,
                "greedy_match": cmp_gen == ref["greedy"].tolist(),
                "seeded_sample_match": cmp_samp == ref["sample"].tolist(),
                "seeded_ref": ref["sample"].tolist(),
                "seeded_cand": cmp_samp,
            }
    return res


def run_suite(args: argparse.Namespace) -> dict:
    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = []
    with tempfile.TemporaryDirectory(prefix="gate4_ref_") as td:
        ref_path = Path(td) / "ref_logits.npz"
        for arm in selected:
            out_json = Path(td) / f"{arm}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--arm", arm,
                "--cap-gib", str(args.cap_gib),
                "--mlx-dir", args.mlx_dir,
                "--rex4-dir", args.rex4_dir,
                "--rex3-dir", args.rex3_dir,
                "--gen-tokens", str(args.gen_tokens),
                "--long-prompt", str(args.long_prompt),
                "--prefill", args.prefill,
                "--out", str(out_json),
            ]
            if not args.enforce_cap:
                cmd.append("--no-enforce-cap")
            if args.fast_m1:
                cmd.append("--fast-m1")
            if arm == "mlx_bf16":
                cmd.extend(["--save-ref-logits", str(ref_path)])
            elif ref_path.exists():
                cmd.extend(["--ref-logits", str(ref_path)])
            env = dict(os.environ, HF_HUB_OFFLINE="1")
            p = subprocess.run(cmd, env=env, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"Arm {arm} failed with exit {p.returncode}")
            results.append(json.loads(out_json.read_text()))
    return {"cap_gib": args.cap_gib, "cap_bytes": int(args.cap_gib * (1024**3)), "arms": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, default="")
    ap.add_argument("--arms", type=str, default=",".join(ARMS))
    ap.add_argument("--cap-gib", type=float, default=CAP_GIB)
    ap.add_argument("--no-enforce-cap", dest="enforce_cap", action="store_false")
    ap.add_argument("--mlx-dir", type=str, default=str(DEFAULT_MLX_DIR))
    ap.add_argument("--rex4-dir", type=str, default=str(DEFAULT_REX4_DIR))
    ap.add_argument("--rex3-dir", type=str, default=str(DEFAULT_REX3_DIR))
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--long-prompt", type=int, default=128)
    ap.add_argument("--prefill", choices=["slab-exact", "layer-exact", "level-b-fused", "level-b-nax", "level-b-sgm", "fused-scalar"], default="slab-exact")
    ap.add_argument("--fast-m1", action="store_true")
    ap.add_argument("--save-ref-logits", type=str, default="")
    ap.add_argument("--ref-logits", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    res = run_arm(args) if args.arm else run_suite(args)
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    if not args.arm:
        print(txt)


if __name__ == "__main__":
    main()
