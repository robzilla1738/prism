#!/usr/bin/env python3
"""Single-owner paired fresh-process Phase 2A benchmark suite (pairs >= 5, randomized order)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

VERIFIER_DIR = Path(__file__).resolve().parent
LAB_DIR = VERIFIER_DIR.parent
METAL_DIR = LAB_DIR / "metal"
RUST_STREAM_DIR = LAB_DIR / "rust_stream"
COMP_DIR = LAB_DIR / "competitors"
REPO_ROOT = LAB_DIR.parents[1]
OUT_DIR = VERIFIER_DIR / "paired_results"

PY_LW = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-lw/bin/python")
PY_COMP = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-comp/bin/python")
PY_NF12 = Path("/Users/rcourson/Documents/Vibe/Prism/.venv-comp-nf12/bin/python")

QWEN_PROMPT = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]
SMOLLM_PROMPT = [1, 15043, 1116, 526, 366, 29973, 13, 1002, 338, 263, 1243, 29889, 13, 412]

if str(VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFIER_DIR))

from run_paired_bench import (  # noqa: E402
    _git_metadata,
    _summary_stats,
    bootstrap_paired_ratio_ci,
    check_environment_clean,
)


def _footprint_self() -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(os.getpid()), "-j", str(jp)], check=True, capture_output=True)
        raw = json.loads(jp.read_text())
    finally:
        jp.unlink(missing_ok=True)
    bpu = int(raw.get("bytes per unit", 1))
    proc = raw["processes"][0]
    cats = proc.get("categories", {})
    aux = proc.get("auxiliary", {})
    return {
        "phys_footprint_bytes": int(proc["footprint"]) * bpu,
        "phys_footprint_peak_bytes": int(aux.get("phys_footprint_peak", proc["footprint"])) * bpu,
        "malloc_dirty_bytes": sum(int(v.get("dirty", 0)) * bpu for k, v in cats.items() if k.startswith("Malloc")),
        "graphics_dirty_bytes": sum(int(v.get("dirty", 0)) * bpu for k, v in cats.items() if "IOAccelerator" in k or "(graphics)" in k),
    }


def _vm_stat_self() -> dict[str, int]:
    import re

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


def _worker_llm(model_key: str, arm: str, gen_tokens: int, long_prompt: int) -> dict:
    """Uniform fresh-process LLM worker across .venv-lw, .venv-comp, and .venv-comp-nf12."""
    import mlx.core as mx

    vm0 = _vm_stat_self()
    mx.reset_peak_memory()
    t_load0 = time.perf_counter()

    if arm in ("mlx_bf16", "prism_rex4_exact", "prism_rex4_fast", "prism_rex4_sgm", "prism_rex3_exact", "mlx_q8", "mlx_q4"):
        for p in (METAL_DIR, RUST_STREAM_DIR):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from gate4_capacity import forward_quant, load_model_quantized
        from living_llm import forward_mlx, forward_rex, load_model_mlx, load_model_plw
        import qwen_block
        from rex_core import RexKernelRunner

        specs = {
            "qwen7b": (qwen_block.QWEN25_7B_CFG, REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct", REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4", REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex3", QWEN_PROMPT),
            "smollm17b": (qwen_block.SMOLLM2_17B_CFG, REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct", REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex4", REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct-plw-rex3", SMOLLM_PROMPT),
            "qwen05b": (qwen_block.QWEN25_05B_CFG, REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors", METAL_DIR / "cache/qwen_rex4.plw", METAL_DIR / "cache/qwen_rex3.plw", QWEN_PROMPT),
        }
        cfg, mlx_p, rex4_p, rex3_p, prompt_ids = specs[model_key]
        vocab_size = cfg.vocab_size
        if arm == "mlx_bf16":
            model, orig_bytes = load_model_mlx(mlx_p, cfg)
            mx.clear_cache()
            res_bytes = orig_bytes
            step_fn = lambda ids, kv, off: forward_mlx(ids, model, cfg, kv, off)
            source = "native_bf16"
        elif arm.startswith("prism_"):
            plw_p = rex3_p if "rex3" in arm else rex4_p
            prefill = "level-b-sgm" if arm.endswith("_sgm") else "slab-exact"
            exact_m1 = not arm.endswith("_fast")
            runner = RexKernelRunner(prefill_mode=prefill, exact_m1=exact_m1)
            model, orig_bytes, res_bytes = load_model_plw(plw_p, cfg)
            step_fn = lambda ids, kv, off: forward_rex(ids, model, runner, cfg, kv, off)
            source = f"plw_preencoded({prefill},exact_m1={exact_m1})"
        else:
            bits = 8 if arm == "mlx_q8" else 4
            model, orig_bytes, res_bytes = load_model_quantized(mlx_p, cfg, bits=bits, group_size=64)
            step_fn = lambda ids, kv, off: forward_quant(ids, model, cfg, bits, 64, kv, off)
            source = f"in_process_lossy_q{bits}_g64"
    elif arm in ("bf16_0322", "binade_r4", "bf16_0324", "nf12"):
        if str(COMP_DIR) not in sys.path:
            sys.path.insert(0, str(COMP_DIR))
        from bench_large_rivals import CONFIGS, list_shards, load_standalone, make_forward

        rival_mode = {"bf16_0322": "bf16", "binade_r4": "binade_r4", "bf16_0324": "bf16", "nf12": "nf12"}[arm]
        cfg = CONFIGS[model_key]
        prompt_ids = list(cfg.prompt_ids)
        vocab_size = cfg.vocab
        if arm in ("bf16_0324", "nf12"):
            # Load without bench_large_rivals.load_standalone (which imports binade unconditionally).
            import gc

            nm = None
            if arm == "nf12":
                import nf12.mlx as nm
            w = {}
            orig_bytes = 0
            res_bytes = 0
            for shard in list_shards(cfg.path):
                sd = mx.load(str(shard))
                for k, v in sd.items():
                    orig_bytes += v.nbytes
                    if arm == "nf12" and v.ndim == 2 and v.dtype == mx.bfloat16:
                        nw = nm.encode(v)
                        res_bytes += nw.nbytes
                        w[k] = nw
                    else:
                        mx.eval(v)
                        res_bytes += v.nbytes
                        w[k] = v
                del sd
                gc.collect()
                mx.clear_cache()
        else:
            w, meta = load_standalone(cfg, rival_mode)
            orig_bytes = int(meta["orig_bytes"])
            res_bytes = int(meta["resident_bytes"])
        step_fn = make_forward(cfg, w, rival_mode)
        source = "in_process_rival_encode" if rival_mode in ("binade_r4", "nf12") else "native_bf16"
    else:
        raise ValueError(f"Unknown LLM arm: {arm}")

    mx.synchronize()
    load_s = time.perf_counter() - t_load0
    mx_active_load = int(mx.get_active_memory())
    fp_load = _footprint_self()

    id_dtype = mx.int32 if arm == "nf12" else mx.uint32
    p_arr = mx.array([prompt_ids], dtype=id_dtype)
    lp_arr = mx.array([[(i * 131 + 17) % vocab_size for i in range(long_prompt)]], dtype=id_dtype)

    # Warmup (short, 1 decode, long prefill compiled outside timed loop)
    t_w0 = time.perf_counter()
    lg, kv = step_fn(p_arr, None, 0)
    tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    lg1, kv = step_fn(mx.array([[tok]], dtype=id_dtype), kv, len(prompt_ids))
    mx.eval(lg1)
    lg_lw, _ = step_fn(lp_arr, None, 0)
    mx.eval(lg_lw)
    mx.synchronize()
    warmup_ms = (time.perf_counter() - t_w0) * 1e3
    del lg, kv, lg1, lg_lw
    mx.clear_cache()

    mx.reset_peak_memory()
    t_p0 = time.perf_counter()
    lg, kv = step_fn(p_arr, None, 0)
    next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    mx.synchronize()
    prefill_short_ms = (time.perf_counter() - t_p0) * 1e3

    t_d0 = time.perf_counter()
    for step in range(gen_tokens - 1):
        lg, kv = step_fn(mx.array([[next_tok]], dtype=id_dtype), kv, len(prompt_ids) + step)
        next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    mx.synchronize()
    decode_ms = (time.perf_counter() - t_d0) * 1e3
    decode_tps = (gen_tokens - 1) / (decode_ms / 1e3)
    del lg, kv

    t_lp0 = time.perf_counter()
    lg_l, kv_l = step_fn(lp_arr, None, 0)
    nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_prefill_ms = (time.perf_counter() - t_lp0) * 1e3

    t_ld0 = time.perf_counter()
    for step in range(8):
        lg_l, kv_l = step_fn(mx.array([[nt]], dtype=id_dtype), kv_l, long_prompt + step)
        nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_decode_ms = (time.perf_counter() - t_ld0) * 1e3
    long_decode_tps = 8.0 / (long_decode_ms / 1e3)
    del lg_l, kv_l

    mx_peak_run = int(mx.get_peak_memory())
    fp_run = _footprint_self()
    vm1 = _vm_stat_self()
    return {
        "suite": model_key,
        "arm": arm,
        "source": source,
        "mlx_version": mx.__version__,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "warmup_ms": warmup_ms,
        "prefill_short_ms": prefill_short_ms,
        "decode_ms": decode_ms,
        "decode_tok_per_s": decode_tps,
        "long_prefill_ms": long_prefill_ms,
        "long_decode_ms": long_decode_ms,
        "long_decode_tok_per_s": long_decode_tps,
        "mlx_active_load_bytes": mx_active_load,
        "mlx_peak_run_bytes": mx_peak_run,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "graphics_dirty_bytes": fp_run["graphics_dirty_bytes"],
        "compressor_delta_bytes": (vm1["compressor_pages"] - vm0["compressor_pages"]) * vm1["page_size"],
        "swapins_delta": vm1["swapins"] - vm0["swapins"],
        "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
        "pageouts_delta": vm1["pageouts"] - vm0["pageouts"],
    }


def _worker_granite(arm: str) -> dict:
    import mlx.core as mx

    for p in (METAL_DIR, RUST_STREAM_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from granite_check import GRANITE_PLW, GRANITE_RAW, forward_granite
    from plw_loader import load_plw_rex_model
    from rex_core import RexKernelRunner

    vm0 = _vm_stat_self()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    if arm == "mlx_bf16":
        w = mx.load(str(GRANITE_RAW))
        mx.eval(*w.values())
        orig_bytes = sum(v.nbytes for v in w.values())
        res_bytes = orig_bytes
        runner = None
    else:
        w, stats = load_plw_rex_model(GRANITE_PLW, verify_crc=True)
        orig_bytes = int(stats["orig_tensor_bytes"])
        res_bytes = int(stats["resident_bytes"])
        runner = RexKernelRunner(prefill_mode="slab-exact", exact_m1=True)
    mx.synchronize()
    load_s = time.perf_counter() - t0
    fp_load = _footprint_self()
    mx_active_load = int(mx.get_active_memory())

    seqs = {
        s: mx.array([[(i * 97 + 5) % 50265 for i in range(s)]], dtype=mx.uint32)
        for s in (1, 16, 128)
    }
    t_w0 = time.perf_counter()
    for arr in seqs.values():
        y = forward_granite(arr, w, runner)
        mx.eval(y)
    mx.synchronize()
    warmup_ms = (time.perf_counter() - t_w0) * 1e3

    mx.reset_peak_memory()
    timings = {}
    for s, arr in seqs.items():
        reps = []
        for _ in range(5):
            ts = time.perf_counter()
            y = forward_granite(arr, w, runner)
            mx.eval(y)
            mx.synchronize()
            reps.append((time.perf_counter() - ts) * 1e3)
        timings[f"seq{s}_ms"] = float(np.median(reps))

    mx_peak_run = int(mx.get_peak_memory())
    fp_run = _footprint_self()
    vm1 = _vm_stat_self()
    return {
        "suite": "granite125m",
        "arm": arm,
        "source": "native_bf16" if arm == "mlx_bf16" else "plw_preencoded(slab-exact,exact_m1=True)",
        "mlx_version": mx.__version__,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "warmup_ms": warmup_ms,
        **timings,
        "mlx_active_load_bytes": mx_active_load,
        "mlx_peak_run_bytes": mx_peak_run,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "graphics_dirty_bytes": fp_run["graphics_dirty_bytes"],
        "compressor_delta_bytes": (vm1["compressor_pages"] - vm0["compressor_pages"]) * vm1["page_size"],
        "swapins_delta": vm1["swapins"] - vm0["swapins"],
        "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
        "pageouts_delta": vm1["pageouts"] - vm0["pageouts"],
    }


def _build_ring_raws(n: int = 4096, k: int = 4096, ring_n: int = 16) -> list[np.ndarray]:
    """Deterministic 512 MiB ring from real Qwen2.5-0.5B L0.mlp.gate_proj BF16 tile."""
    import struct

    qwen_path = REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors"
    with qwen_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr["model.layers.0.mlp.gate_proj.weight"]
        s, e = info["data_offsets"]
        f.seek(8 + hlen + s)
        src = np.frombuffer(f.read(e - s), dtype=np.uint16).copy()
    raws = []
    for i in range(ring_n):
        rolled = np.roll(src, -((i * 262144) % src.size))
        reps = (n * k + rolled.size - 1) // rolled.size
        raws.append(np.tile(rolled, reps)[: n * k].reshape(n, k).copy())
    return raws


def _worker_ring512(arm: str) -> dict:
    import mlx.core as mx

    n, k, ring_n = 4096, 4096, 16
    raws = _build_ring_raws(n, k, ring_n)
    orig_bytes = ring_n * n * k * 2
    total_elems = ring_n * n * k
    x_bf16 = (mx.random.normal((1, k), key=mx.random.key(99)) * 0.1).astype(mx.bfloat16)
    x_u16 = x_bf16.view(mx.uint16)
    mx.eval(x_bf16)

    vm0 = _vm_stat_self()
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    if arm in ("mlx_bf16", "bf16_0322", "bf16_0324"):
        mats = [mx.array(r).view(mx.bfloat16) for r in raws]
        mx.eval(*mats)
        res_bytes = orig_bytes
        call_ring = lambda: [mx.matmul(x_bf16, w.T) for w in mats]
    elif arm == "ctrl_u16":
        mats = [mx.array(r) for r in raws]
        mx.eval(*mats)
        res_bytes = orig_bytes
        n_arr = mx.array([n], dtype=mx.uint32)
        k_arr = mx.array([k], dtype=mx.uint32)
        ctrl_kern = mx.fast.metal_kernel(
            name="ctrl_u16_ring_gemv",
            input_names=["w_u16", "x_u16", "N", "K"],
            output_names=["out"],
            source="""
                uint lane = thread_index_in_simdgroup;
                uint sg = simdgroup_index_in_threadgroup;
                uint row = threadgroup_position_in_grid.x * 8u + sg;
                if (row >= N[0]) return;
                uint k_u4 = K[0] >> 2;
                const device ushort4* wp = (const device ushort4*)w_u16 + (size_t)row * k_u4;
                const device ushort4* xp = (const device ushort4*)x_u16;
                float acc = 0.0f;
                for (uint i = lane; i < k_u4; i += 32u) {
                    ushort4 wv = wp[i];
                    ushort4 xv = xp[i];
                    acc = fma(as_type<float>((uint)wv.x << 16), as_type<float>((uint)xv.x << 16), acc);
                    acc = fma(as_type<float>((uint)wv.y << 16), as_type<float>((uint)xv.y << 16), acc);
                    acc = fma(as_type<float>((uint)wv.z << 16), as_type<float>((uint)xv.z << 16), acc);
                    acc = fma(as_type<float>((uint)wv.w << 16), as_type<float>((uint)xv.w << 16), acc);
                }
                acc = simd_sum(acc);
                if (lane == 0u) out[row] = (bfloat)acc;
            """,
            ensure_row_contiguous=True,
        )
        gx = ((n + 7) // 8) * 256
        call_ring = lambda: [
            ctrl_kern(inputs=[w, x_u16, n_arr, k_arr], grid=(gx, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.bfloat16])[0]
            for w in mats
        ]
    elif arm in ("rex4_ilv512_exact", "rex4_ilv512_fast", "rex3_ilv512_exact", "rex3_ilv512_fast"):
        if str(METAL_DIR) not in sys.path:
            sys.path.insert(0, str(METAL_DIR))
        from rex_core import RexKernelRunner, encode_rex3, encode_rex4

        exact_m1 = arm.endswith("_exact")
        enc_fn = encode_rex4 if arm.startswith("rex4") else encode_rex3
        runner = RexKernelRunner(prefill_mode="slab-exact", exact_m1=exact_m1)
        mats = [enc_fn(r) for r in raws]
        for m in mats:
            mx.eval(*m.arrays.values())
        res_bytes = sum(int(x.nbytes) for m in mats for x in m.arrays.values())
        call_ring = lambda: [runner.linear_b1(x_u16, m) for m in mats]
    elif arm == "binade_r4":
        import binade.format as bfmt
        import binade.mlx.r4 as br4

        mats = []
        res_bytes = 0
        for u in raws:
            raw = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
            exps = ((u >> 7) & 0xFF).astype(np.uint8)
            table, rm = bfmt.rank_table(np.bincount(exps.ravel(), minlength=256))
            ranks = rm[exps]
            T = -(-k // bfmt.TILE)
            rt = ranks.reshape(-1, bfmt.TILE)
            q = np.minimum(rt, 15).astype(np.uint16).reshape(-1, 32, 4)
            codes = (q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).reshape(-1)
            hit = rt >= 15
            pt = hit.sum(axis=1)
            per_row = pt.reshape(n, T).sum(axis=1)
            a = {
                "raw": mx.array(raw),
                "table": mx.array(table),
                "codes": mx.array(codes),
                "flags": mx.array((pt > 0).astype(np.uint8)),
                "esc": mx.array(np.concatenate([table[rt[hit]] if pt.any() else np.empty(0, np.uint8), np.zeros(1, np.uint8)])),
                "row_esc": mx.array((np.cumsum(per_row) - per_row).astype(np.uint32)),
                "shape": (n, k),
            }
            mx.eval(*[x for x in a.values() if isinstance(x, mx.array)])
            res_bytes += sum(x.nbytes for x in a.values() if isinstance(x, mx.array))
            mats.append(br4.R4Linear(a))
        call_ring = lambda: [m(x_bf16) for m in mats]
    elif arm == "nf12":
        import nf12.mlx as nm

        mats = [nm.encode(mx.array(r).view(mx.bfloat16)) for r in raws]
        res_bytes = sum(int(m.nbytes) for m in mats)
        call_ring = lambda: [nm.linear(x_bf16, m) for m in mats]
    else:
        raise ValueError(f"Unknown ring512 arm: {arm}")

    mx.synchronize()
    load_s = time.perf_counter() - t0
    fp_load = _footprint_self()
    mx_active_load = int(mx.get_active_memory())

    # Warmup (2 full sweeps through 512 MiB ring)
    t_w0 = time.perf_counter()
    for _ in range(2):
        outs = call_ring()
        mx.eval(*outs)
    mx.synchronize()
    warmup_ms = (time.perf_counter() - t_w0) * 1e3

    mx.reset_peak_memory()
    iters_ms = []
    for _ in range(9):
        ts = time.perf_counter()
        outs = call_ring()
        mx.eval(*outs)
        mx.synchronize()
        iters_ms.append((time.perf_counter() - ts) * 1e3)
    med_ms = float(np.median(iters_ms))

    mx_peak_run = int(mx.get_peak_memory())
    fp_run = _footprint_self()
    vm1 = _vm_stat_self()
    return {
        "suite": "ring512",
        "arm": arm,
        "mlx_version": mx.__version__,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 8.0) / total_elems,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "load_s": load_s,
        "warmup_ms": warmup_ms,
        "ring_ms": med_ms,
        "ring_iters_ms": iters_ms,
        "orig_gbps": orig_bytes / (med_ms * 1e6),
        "comp_gbps": res_bytes / (med_ms * 1e6),
        "mlx_active_load_bytes": mx_active_load,
        "mlx_peak_run_bytes": mx_peak_run,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "graphics_dirty_bytes": fp_run["graphics_dirty_bytes"],
        "compressor_delta_bytes": (vm1["compressor_pages"] - vm0["compressor_pages"]) * vm1["page_size"],
        "swapins_delta": vm1["swapins"] - vm0["swapins"],
        "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
        "pageouts_delta": vm1["pageouts"] - vm0["pageouts"],
    }


SUITE_ARMS: dict[str, list[tuple[str, Path]]] = {
    "qwen7b": [
        ("mlx_bf16", PY_LW),
        ("prism_rex4_exact", PY_LW),
        ("prism_rex4_fast", PY_LW),
        ("prism_rex3_exact", PY_LW),
        ("mlx_q8", PY_LW),
        ("mlx_q4", PY_LW),
        ("bf16_0322", PY_COMP),
        ("binade_r4", PY_COMP),
        ("bf16_0324", PY_NF12),
        ("nf12", PY_NF12),
    ],
    "smollm17b": [
        ("mlx_bf16", PY_LW),
        ("prism_rex4_exact", PY_LW),
        ("prism_rex4_fast", PY_LW),
        ("prism_rex3_exact", PY_LW),
        ("mlx_q8", PY_LW),
        ("mlx_q4", PY_LW),
        ("bf16_0322", PY_COMP),
        ("binade_r4", PY_COMP),
        ("bf16_0324", PY_NF12),
        ("nf12", PY_NF12),
    ],
    "qwen05b": [
        ("mlx_bf16", PY_LW),
        ("prism_rex4_exact", PY_LW),
        ("prism_rex4_sgm", PY_LW),
        ("prism_rex3_exact", PY_LW),
    ],
    "granite125m": [
        ("mlx_bf16", PY_LW),
        ("prism_rex4_exact", PY_LW),
    ],
    "ring512": [
        ("mlx_bf16", PY_LW),
        ("ctrl_u16", PY_LW),
        ("rex4_ilv512_exact", PY_LW),
        ("rex4_ilv512_fast", PY_LW),
        ("rex3_ilv512_exact", PY_LW),
        ("rex3_ilv512_fast", PY_LW),
        ("bf16_0322", PY_COMP),
        ("binade_r4", PY_COMP),
        ("bf16_0324", PY_NF12),
        ("nf12", PY_NF12),
    ],
}

SUITE_PRIMARY_METRICS = {
    "qwen7b": ("decode_tok_per_s", "long_decode_tok_per_s", "prefill_short_ms", "long_prefill_ms", "load_s", "fp_run_bytes"),
    "smollm17b": ("decode_tok_per_s", "long_decode_tok_per_s", "prefill_short_ms", "long_prefill_ms", "load_s", "fp_run_bytes"),
    "qwen05b": ("decode_tok_per_s", "long_decode_tok_per_s", "prefill_short_ms", "long_prefill_ms", "load_s", "fp_run_bytes"),
    "granite125m": ("seq1_ms", "seq16_ms", "seq128_ms", "load_s", "fp_run_bytes"),
    "ring512": ("ring_ms", "orig_gbps", "comp_gbps", "fp_run_bytes"),
}


def _run_suite_child(py: Path, suite: str, arm: str, gen_tokens: int, long_prompt: int, out_json: Path) -> dict:
    cmd = [
        str(py),
        str(Path(__file__).resolve()),
        "--worker",
        "--suite", suite,
        "--arm", arm,
        "--gen-tokens", str(gen_tokens),
        "--long-prompt", str(long_prompt),
        "--out", str(out_json),
    ]
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    load_before = list(os.getloadavg())
    t0 = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+t") as err_f:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=err_f, text=True)
        # Wait via wait4 to get exact child maxrss & inblock even for fast children.
        while True:
            pid_done, status, ru = os.wait4(proc.pid, 0)
            if pid_done == proc.pid:
                break
        wall_s = time.perf_counter() - t0
        load_after = list(os.getloadavg())
        err_f.seek(0)
        stderr = err_f.read()
    if os.WIFSIGNALED(status) or os.WEXITSTATUS(status) != 0:
        raise RuntimeError(f"{suite}/{arm} failed (status={status}): {stderr[-800:]}")
    rec = json.loads(out_json.read_text())
    rec["subprocess_wall_s"] = wall_s
    rec["child_ru_maxrss_bytes"] = int(ru.ru_maxrss)
    rec["child_ru_inblock"] = int(ru.ru_inblock)
    rec["loadavg_before"] = load_before
    rec["loadavg_after"] = load_after
    return rec


def run_suite(
    suite: str,
    pairs: int,
    seed: int,
    gen_tokens: int,
    long_prompt: int,
    allow_contaminated: bool,
    exclude_arms: set[str] | None = None,
) -> dict:
    if pairs < 5:
        raise ValueError(f"Headline paired benchmark requires pairs >= 5 (got {pairs})")
    env_pre = check_environment_clean()
    if not env_pre["clean"] and not allow_contaminated:
        raise RuntimeError(f"Environment contaminated: {env_pre}")

    exclude = exclude_arms or set()
    arms = [(a, py) for a, py in SUITE_ARMS[suite] if a not in exclude]
    rng = random.Random(seed)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix=f"paired_{suite}_") as td:
        tmp = Path(td)
        for pair_idx in range(pairs):
            order = list(arms)
            rng.shuffle(order)
            for slot_idx, (arm, py) in enumerate(order):
                out_j = tmp / f"p{pair_idx}_{arm}.json"
                rec = _run_suite_child(py, suite, arm, gen_tokens, long_prompt, out_j)
                rec["pair_idx"] = pair_idx
                rec["slot_idx"] = slot_idx
                rows.append(rec)
                key_metric = "ring_ms" if suite == "ring512" else ("seq16_ms" if suite == "granite125m" else "decode_tok_per_s")
                print(
                    f"[{suite} p{pair_idx} s{slot_idx}] {arm:18s} {key_metric}={rec[key_metric]:8.2f} "
                    f"fp={rec['fp_run_bytes']/1e6:8.1f}MB load={rec['load_s']:5.2f}s "
                    f"l1={rec['loadavg_before'][0]:.1f}->{rec['loadavg_after'][0]:.1f}",
                    flush=True,
                )

    env_post = check_environment_clean()
    by_arm: dict[str, list[dict]] = {a: [] for a, _ in arms}
    for r in rows:
        by_arm[r["arm"]].append(r)
    for lst in by_arm.values():
        lst.sort(key=lambda r: r["pair_idx"])

    metrics = SUITE_PRIMARY_METRICS[suite]
    summary: dict[str, dict] = {}
    for arm, _ in arms:
        lst = by_arm[arm]
        base_arm = "bf16_0322" if arm == "binade_r4" else ("bf16_0324" if arm == "nf12" else "mlx_bf16")
        base_lst = by_arm[base_arm]
        arm_sum: dict = {
            "mlx_version": lst[0]["mlx_version"],
            "bits_per_weight": lst[0]["bits_per_weight"],
            "weight_saving_pct": lst[0]["weight_saving_pct"],
            "resident_bytes": lst[0]["resident_bytes"],
            "matched_baseline": base_arm,
            "stats": {m: _summary_stats([float(r[m]) for r in lst]) for m in metrics},
            "vs_mlx_bf16": {},
            "vs_matched_baseline": {},
        }
        if arm != "mlx_bf16":
            for m in metrics:
                arm_sum["vs_mlx_bf16"][m] = bootstrap_paired_ratio_ci(
                    [float(r[m]) for r in by_arm["mlx_bf16"]],
                    [float(r[m]) for r in lst],
                    seed=seed,
                )
        if arm != base_arm and base_arm != "mlx_bf16":
            for m in metrics:
                arm_sum["vs_matched_baseline"][m] = bootstrap_paired_ratio_ci(
                    [float(r[m]) for r in base_lst],
                    [float(r[m]) for r in lst],
                    seed=seed,
                )
        summary[arm] = arm_sum

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "suite": suite,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_metadata(),
        "platform": {"macos": platform.mac_ver()[0], "machine": platform.machine()},
        "pairs": pairs,
        "seed": seed,
        "contaminated": not (env_pre["clean"] and env_post["clean"]),
        "env_pre": env_pre,
        "env_post": env_post,
        "summary": summary,
        "raw_samples": rows,
    }
    json_path = OUT_DIR / f"{suite}_paired.json"
    csv_path = OUT_DIR / f"{suite}_paired.csv"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    cols = [k for k in rows[0].keys() if k != "ring_iters_ms"]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--suite", choices=list(SUITE_ARMS.keys()))
    ap.add_argument("--arm", type=str)
    ap.add_argument("--suites", type=str, default="qwen7b,smollm17b,qwen05b,granite125m,ring512")
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--long-prompt", type=int, default=128)
    ap.add_argument("--allow-contaminated", action="store_true")
    ap.add_argument("--exclude-arms", type=str, default="")
    ap.add_argument("--out", type=str)
    args = ap.parse_args()

    if args.worker:
        if args.suite == "granite125m":
            res = _worker_granite(args.arm)
        elif args.suite == "ring512":
            res = _worker_ring512(args.arm)
        else:
            res = _worker_llm(args.suite, args.arm, args.gen_tokens, args.long_prompt)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        return

    excluded = {a.strip() for a in args.exclude_arms.split(",") if a.strip()}
    for suite in [s.strip() for s in args.suites.split(",") if s.strip()]:
        print(f"=== SUITE {suite} (pairs={args.pairs}, excluded={sorted(excluded)}) ===", flush=True)
        run_suite(suite, args.pairs, args.seed, args.gen_tokens, args.long_prompt, args.allow_contaminated, excluded)


if __name__ == "__main__":
    main()
