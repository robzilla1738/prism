"""Step 3b: Full 24-layer Qwen2.5-0.5B & 30-layer SmolLM2-135M Level-B compressed LLM inference.

Strictly Level-B: zero expanded linear or embedding weight matrices live in DRAM!
Supports separate fresh-process modes (`mlx`, `rex4`, `rex3`, `compare`) so standalone
OS/MLX memory audits never double-count baseline + compressed weights.
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen_block import (
    QWEN25_05B_CFG,
    QWEN25_7B_CFG,
    SMOLLM2_17B_CFG,
    SMOLLM2_135M_CFG,
    ModelConfig,
    compare_bf16,
    forward_block_mlx,
    forward_block_rex,
)
from rex_core import RexKernelRunner, RexMatrix, encode_rex3, encode_rex4

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_SPECS: dict[str, tuple[Path, ModelConfig]] = {
    "qwen": (REPO_ROOT / "target/holdout-v4-data/hf_qwen25_05b.safetensors", QWEN25_05B_CFG),
    "smollm": (REPO_ROOT / "target/holdout-v3-data/hf_smollm2_135m.safetensors", SMOLLM2_135M_CFG),
    "qwen7b": (REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct", QWEN25_7B_CFG),
    "smollm17b": (REPO_ROOT / "target/lw-models/SmolLM2-1.7B-Instruct", SMOLLM2_17B_CFG),
}


def _assign_tensor(model: dict, name: str, val) -> None:
    if name == "model.embed_tokens.weight":
        model["embed"] = val
    elif name == "lm_head.weight":
        model["lm_head"] = val
    elif name == "model.norm.weight":
        model["norm"] = val
    elif name.startswith("model.layers."):
        parts = name.split(".", 3)
        model["layers"][int(parts[2])][parts[3]] = val


def load_model_mlx(path: Path, cfg: ModelConfig) -> tuple[dict, int]:
    """Load single-file or multi-shard Safetensors directory purely via native mx.load."""
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {path}")
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    total_bytes = 0
    to_eval = []
    for fp in files:
        raw = mx.load(str(fp))
        for name, arr in raw.items():
            total_bytes += arr.nbytes
            _assign_tensor(model, name, arr)
            to_eval.append(arr)
    mx.eval(*to_eval)
    return model, total_bytes


def load_model_rex_cached(cache_path: Path, cfg: ModelConfig) -> tuple[dict, int, int]:
    """Load pre-encoded REX-4/REX-3 tensors directly via mx.load (ZERO NumPy, ZERO encode buffers!)."""
    tensors, md = mx.load(str(cache_path), return_metadata=True)
    manifest = json.loads(md["manifest"])
    orig_bytes = int(md["orig_bytes"])
    res_bytes = int(md["resident_bytes"])
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    eval_list = []
    for name, info in manifest.items():
        if info["kind"] == "rex":
            arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
            eval_list.extend(arrs.values())
            mat = RexMatrix(
                mode=info["mode"],
                n=info["n"],
                k=info["k"],
                base_exp=info["base_exp"],
                arrays=arrs,
                resident_bytes=info["resident_bytes"],
                orig_bytes=info["orig_bytes"],
                esc_count=info["esc_count"],
            )
            if name == "model.embed_tokens.weight":
                model["embed"] = mat
            elif name.startswith("model.layers."):
                parts = name.split(".", 3)
                model["layers"][int(parts[2])][parts[3]] = mat
        else:
            arr = tensors[name]
            eval_list.append(arr)
            if name == "model.norm.weight":
                model["norm"] = arr
            elif name.startswith("model.layers."):
                parts = name.split(".", 3)
                model["layers"][int(parts[2])][parts[3]] = arr
    mx.eval(*eval_list)
    return model, orig_bytes, res_bytes


def load_model_rex(path: Path, cfg: ModelConfig, codec: str) -> tuple[dict, int, int]:
    """Stream tensors one-by-one from disk and compress directly into Level-B REX-4/REX-3 (never holds full BF16 model!)."""
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    orig_bytes = 0
    res_bytes = 0
    encoder = (lambda a: encode_rex4(a, prefer_512=False)) if codec == "rex4" else encode_rex3
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            f.seek(data_offset + start)
            arr_np = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(info["shape"]).copy()
            orig_bytes += arr_np.nbytes
            if arr_np.ndim == 2:
                # For REX-3, keep embed as REX-4? Or allow REX-4 for embed if rex3 embed kernel not built yet
                if codec == "rex3" and name == "model.embed_tokens.weight":
                    mat = encode_rex4(arr_np, prefer_512=False)
                else:
                    mat = encoder(arr_np)
                mx.eval(*mat.arrays.values())
                res_bytes += mat.resident_bytes
                if name == "model.embed_tokens.weight":
                    model["embed"] = mat
                elif name.startswith("model.layers."):
                    parts = name.split(".", 3)
                    model["layers"][int(parts[2])][parts[3]] = mat
            else:
                arr = mx.array(arr_np).view(mx.bfloat16)
                mx.eval(arr)
                res_bytes += arr_np.nbytes
                if name == "model.norm.weight":
                    model["norm"] = arr
                elif name.startswith("model.layers."):
                    parts = name.split(".", 3)
                    model["layers"][int(parts[2])][parts[3]] = arr
            del arr_np
    gc.collect()
    return model, orig_bytes, res_bytes


def forward_mlx(
    input_ids: mx.array,
    model: dict,
    cfg: ModelConfig,
    kv_caches: list | None = None,
    offset: int = 0,
) -> tuple[mx.array, list]:
    x = model["embed"][input_ids]
    new_caches = []
    for i, layer in enumerate(model["layers"]):
        c = kv_caches[i] if kv_caches is not None else None
        x, nc = forward_block_mlx(x, layer, cfg, c, offset=offset)
        new_caches.append(nc)
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    logits = mx.matmul(x, model.get("lm_head", model["embed"]).T)
    return logits, new_caches


def forward_rex(
    input_ids: mx.array,
    model: dict,
    runner: RexKernelRunner,
    cfg: ModelConfig,
    kv_caches: list | None = None,
    offset: int = 0,
) -> tuple[mx.array, list]:
    x = runner.embed(input_ids, model["embed"])
    new_caches = []
    for i, layer in enumerate(model["layers"]):
        c = kv_caches[i] if kv_caches is not None else None
        x, nc = forward_block_rex(x, layer, runner, cfg, c, offset=offset)
        new_caches.append(nc)
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    logits = runner.linear(x, model.get("lm_head", model["embed"]))
    return logits, new_caches


def compare_logits(ref: mx.array, cand: mx.array) -> dict:
    d = compare_bf16(ref, cand)
    rf = np.array(ref.astype(mx.float32)).reshape(-1, ref.shape[-1])
    cf = np.array(cand.astype(mx.float32)).reshape(-1, cand.shape[-1])
    r_top1 = np.argmax(rf, axis=-1)
    c_top1 = np.argmax(cf, axis=-1)
    r_top5 = np.argsort(-rf, axis=-1)[:, :5]
    c_top5 = np.argsort(-cf, axis=-1)[:, :5]
    top5_hit = sum(int(r_top1[i] in c_top5[i]) for i in range(rf.shape[0]))
    top5_exact = sum(int(np.array_equal(r_top5[i], c_top5[i])) for i in range(rf.shape[0]))
    # Cosine similarity per position (min)
    cos_vals = []
    for i in range(rf.shape[0]):
        rn = np.linalg.norm(rf[i])
        cn = np.linalg.norm(cf[i])
        cos_vals.append(float(np.dot(rf[i], cf[i]) / max(rn * cn, 1e-12)))
    d["positions"] = int(rf.shape[0])
    d["top1_agree"] = int(np.sum(r_top1 == c_top1))
    d["r_top1_in_c_top5"] = top5_hit
    d["top5_exact"] = top5_exact
    d["min_cosine"] = min(cos_vals)
    return d


def load_model_plw(plw_path: Path, cfg: ModelConfig) -> tuple[dict, int, int]:
    """Load single-file or multi-shard directory of `PLW\\x01` REX-4/REX-3 archives sequentially."""
    import sys

    rust_stream_dir = str(Path(__file__).resolve().parents[1] / "rust_stream")
    if rust_stream_dir not in sys.path:
        sys.path.insert(0, rust_stream_dir)
    from plw_loader import load_plw_rex_model

    shards = sorted(plw_path.glob("*.plw")) if plw_path.is_dir() else [plw_path]
    if not shards:
        raise FileNotFoundError(f"No .plw files in {plw_path}")
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    orig_total = 0
    res_total = 0
    for sp in shards:
        flat, stats = load_plw_rex_model(sp, verify_crc=True)
        orig_total += int(stats["orig_tensor_bytes"])
        res_total += int(stats["resident_bytes"])
        for name, val in flat.items():
            _assign_tensor(model, name, val)
    return model, orig_total, res_total


def bench_generation(
    mode: str,
    model_key: str,
    prompt_ids: list[int],
    gen_tokens: int,
    long_prompt_len: int = 128,
    rex_cache: str = "",
    plw_path: str = "",
    prefill_mode: str = "slab-exact",
    exact_m1: bool = True,
) -> dict:
    path, cfg = MODEL_SPECS[model_key]
    mx.reset_peak_memory()
    if mode == "mlx":
        model, orig_bytes = load_model_mlx(path, cfg)
        res_bytes = orig_bytes
        runner = None
        step_fn = lambda ids, kv, off: forward_mlx(ids, model, cfg, kv, off)
        source_used = str(path)
    else:
        runner = RexKernelRunner(prefill_mode=prefill_mode, exact_m1=exact_m1)
        cache_dir = Path(__file__).resolve().parent / "cache"
        default_plw = cache_dir / f"{model_key}_{mode}.plw"
        default_cache = cache_dir / f"{model_key}_{mode}.safetensors"
        if plw_path:
            model, orig_bytes, res_bytes = load_model_plw(Path(plw_path), cfg)
            source_used = plw_path
        elif default_plw.exists():
            model, orig_bytes, res_bytes = load_model_plw(default_plw, cfg)
            source_used = str(default_plw)
        elif rex_cache:
            model, orig_bytes, res_bytes = load_model_rex_cached(Path(rex_cache), cfg)
            source_used = rex_cache
        elif default_cache.exists():
            model, orig_bytes, res_bytes = load_model_rex_cached(default_cache, cfg)
            source_used = str(default_cache)
        else:
            model, orig_bytes, res_bytes = load_model_rex(path, cfg, mode)
            source_used = f"in-process:{path}"
        step_fn = lambda ids, kv, off: forward_rex(ids, model, runner, cfg, kv, off)

    mx.synchronize()
    active_after_load = int(mx.get_active_memory())
    peak_after_load = int(mx.get_peak_memory())

    # Warmup (compile kernels separately from timed decode, warming BOTH short and long prefill!)
    p_arr = mx.array([prompt_ids], dtype=mx.uint32)
    t_warm = time.perf_counter()
    lg, kv = step_fn(p_arr, None, 0)
    tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    lg1, kv = step_fn(mx.array([[tok]], dtype=mx.uint32), kv, len(prompt_ids))
    mx.eval(lg1)
    lp = [(i * 131 + 17) % cfg.vocab_size for i in range(long_prompt_len)]
    lg_w, _ = step_fn(mx.array([lp], dtype=mx.uint32), None, 0)
    mx.eval(lg_w)
    mx.synchronize()
    warmup_ms = (time.perf_counter() - t_warm) * 1000.0

    # Timed greedy decode (batch=1, gen_tokens steps)
    mx.reset_peak_memory()
    lg, kv = step_fn(p_arr, None, 0)
    mx.eval(lg)
    mx.synchronize()
    t_prefill_start = time.perf_counter()
    lg, kv = step_fn(p_arr, None, 0)
    next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    mx.synchronize()
    prefill_ms = (time.perf_counter() - t_prefill_start) * 1000.0

    gen_ids = [next_tok]
    t_dec_start = time.perf_counter()
    cur_pos = len(prompt_ids)
    for _ in range(gen_tokens - 1):
        lg, kv = step_fn(mx.array([[next_tok]], dtype=mx.uint32), kv, cur_pos)
        next_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        gen_ids.append(next_tok)
        cur_pos += 1
    mx.synchronize()
    dec_ms = (time.perf_counter() - t_dec_start) * 1000.0
    tok_per_s = (gen_tokens - 1) / (dec_ms / 1000.0) if gen_tokens > 1 else 0.0

    # Long context decode (prompt_len = long_prompt_len, 8 decode tokens)
    lp = [(i * 131 + 17) % cfg.vocab_size for i in range(long_prompt_len)]
    t_lp = time.perf_counter()
    lg_l, kv_l = step_fn(mx.array([lp], dtype=mx.uint32), None, 0)
    nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_prefill_ms = (time.perf_counter() - t_lp) * 1000.0
    t_ld = time.perf_counter()
    for i in range(8):
        lg_l, kv_l = step_fn(mx.array([[nt]], dtype=mx.uint32), kv_l, long_prompt_len + i)
        nt = int(mx.argmax(lg_l[:, -1, :], axis=-1).item())
    mx.synchronize()
    long_dec_tps = 8.0 / ((time.perf_counter() - t_ld))

    peak_during_run = int(mx.get_peak_memory())
    return {
        "model": model_key,
        "mode": mode,
        "source": source_used,
        "prefill_mode": prefill_mode,
        "exact_m1": exact_m1,
        "orig_weight_bytes": orig_bytes,
        "resident_weight_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "weight_saving_pct": (1.0 - res_bytes / orig_bytes) * 100.0,
        "mlx_active_after_load_bytes": active_after_load,
        "mlx_peak_after_load_bytes": peak_after_load,
        "mlx_peak_during_run_bytes": peak_during_run,
        "warmup_ms": warmup_ms,
        "prefill_short_ms": prefill_ms,
        "decode_ms": dec_ms,
        "decode_tok_per_s": tok_per_s,
        "long_prefill_len": long_prompt_len,
        "long_prefill_ms": long_prefill_ms,
        "long_decode_tok_per_s": long_dec_tps,
        "greedy_gen_ids": gen_ids,
    }


def run_compare(model_key: str, codec: str, prompt_ids: list[int], gen_tokens: int, prefill_mode: str = "slab-exact", plw_path: str = "", exact_m1: bool = True) -> dict:
    """Compare FULL next-token logit vector at every prompt + generated position (plus seeded sampling)."""
    path, cfg = MODEL_SPECS[model_key]
    mlx_model, orig_bytes = load_model_mlx(path, cfg)
    runner = RexKernelRunner(prefill_mode=prefill_mode, exact_m1=exact_m1)
    cache_dir = Path(__file__).resolve().parent / "cache"
    default_plw = cache_dir / f"{model_key}_{codec}.plw"
    default_cache = cache_dir / f"{model_key}_{codec}.safetensors"
    if plw_path:
        rex_model, _, res_bytes = load_model_plw(Path(plw_path), cfg)
    elif default_plw.exists():
        rex_model, _, res_bytes = load_model_plw(default_plw, cfg)
    elif default_cache.exists():
        rex_model, _, res_bytes = load_model_rex_cached(default_cache, cfg)
    else:
        rex_model, _, res_bytes = load_model_rex(path, cfg, codec)

    # 1. Full prompt logit comparison (batch=1, seq=len(prompt_ids))
    p_arr = mx.array([prompt_ids], dtype=mx.uint32)
    ref_p, kv_ref = forward_mlx(p_arr, mlx_model, cfg)
    cand_p, kv_cand = forward_rex(p_arr, rex_model, runner, cfg)
    prompt_diff = compare_logits(ref_p, cand_p)

    # 2. Step-by-step greedy decode comparison (compare full logit vector at every step!)
    ref_tok = int(mx.argmax(ref_p[:, -1, :], axis=-1).item())
    cand_tok = int(mx.argmax(cand_p[:, -1, :], axis=-1).item())
    step_diffs = []
    ref_ids = [ref_tok]
    cand_ids = [cand_tok]
    pos = len(prompt_ids)
    for _ in range(gen_tokens - 1):
        rl, kv_ref = forward_mlx(mx.array([[ref_tok]], dtype=mx.uint32), mlx_model, cfg, kv_ref, pos)
        cl, kv_cand = forward_rex(mx.array([[cand_tok]], dtype=mx.uint32), rex_model, runner, cfg, kv_cand, pos)
        step_diffs.append(compare_logits(rl, cl))
        ref_tok = int(mx.argmax(rl[:, -1, :], axis=-1).item())
        cand_tok = int(mx.argmax(cl[:, -1, :], axis=-1).item())
        ref_ids.append(ref_tok)
        cand_ids.append(cand_tok)
        pos += 1

    # 3. Seeded sampling check (temperature=0.8, exact same key per step)
    _, kv_r2 = forward_mlx(p_arr, mlx_model, cfg)
    _, kv_c2 = forward_rex(p_arr, rex_model, runner, cfg, None, 0)
    rt = int(mx.random.categorical(ref_p[:, -1, :].astype(mx.float32) / 0.8, key=mx.random.key(0)).item())
    ct = int(mx.random.categorical(cand_p[:, -1, :].astype(mx.float32) / 0.8, key=mx.random.key(0)).item())
    samp_ref = [rt]
    samp_cand = [ct]
    for step in range(1, 8):
        rl, kv_r2 = forward_mlx(mx.array([[rt]], dtype=mx.uint32), mlx_model, cfg, kv_r2, len(prompt_ids) + step - 1)
        cl, kv_c2 = forward_rex(mx.array([[ct]], dtype=mx.uint32), rex_model, runner, cfg, kv_c2, len(prompt_ids) + step - 1)
        key = mx.random.key(step)
        rt = int(mx.random.categorical(rl[:, -1, :].astype(mx.float32) / 0.8, key=key).item())
        ct = int(mx.random.categorical(cl[:, -1, :].astype(mx.float32) / 0.8, key=key).item())
        samp_ref.append(rt)
        samp_cand.append(ct)

    total_bit_mismatches = prompt_diff["bit_mismatches"] + sum(s["bit_mismatches"] for s in step_diffs)
    max_abs = max([prompt_diff["max_abs_diff"], *[s["max_abs_diff"] for s in step_diffs]])
    max_ulp = max([prompt_diff["max_ulp_diff"], *[s["max_ulp_diff"] for s in step_diffs]])
    return {
        "model": model_key,
        "codec": codec,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "prompt_logits": prompt_diff,
        "decode_steps": len(step_diffs),
        "decode_total_bit_mismatches": sum(s["bit_mismatches"] for s in step_diffs),
        "decode_max_abs_diff": max(s["max_abs_diff"] for s in step_diffs) if step_diffs else 0.0,
        "decode_max_ulp_diff": max(s["max_ulp_diff"] for s in step_diffs) if step_diffs else 0,
        "decode_top1_agree": sum(s["top1_agree"] for s in step_diffs),
        "decode_min_cosine": min(s["min_cosine"] for s in step_diffs) if step_diffs else 1.0,
        "all_positions_bit_identical": total_bit_mismatches == 0,
        "max_abs_overall": max_abs,
        "max_ulp_overall": max_ulp,
        "greedy_match": ref_ids == cand_ids,
        "greedy_ref": ref_ids,
        "greedy_cand": cand_ids,
        "seeded_sample_match": samp_ref == samp_cand,
        "seeded_ref": samp_ref,
        "seeded_cand": samp_cand,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen", "smollm", "qwen7b", "smollm17b"], default="qwen")
    parser.add_argument("--mlx-path", type=str, default="")
    parser.add_argument("--mode", choices=["mlx", "rex4", "rex3", "compare"], default="compare")
    parser.add_argument("--codec", choices=["rex4", "rex3"], default="rex4")
    parser.add_argument("--gen-tokens", type=int, default=32)
    parser.add_argument("--long-prompt", type=int, default=128)
    parser.add_argument("--rex-cache", type=str, default="")
    parser.add_argument("--plw-path", type=str, default="")
    parser.add_argument("--prefill", choices=["slab-exact", "layer-exact", "level-b-fused", "level-b-nax", "level-b-sgm", "fused-scalar"], default="slab-exact")
    parser.add_argument("--fast-m1", action="store_true", help="Use faster non-MLX-ordered r2_sg8 M=1 reduction (1-ULP drift)")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    exact_m1 = not args.fast_m1
    if args.mlx_path:
        MODEL_SPECS[args.model] = (Path(args.mlx_path), MODEL_SPECS[args.model][1])

    prompt_ids = (
        [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]
        if args.model in ("qwen", "qwen7b")
        else [1, 15043, 1116, 526, 366, 29973, 13, 1002, 338, 263, 1243, 29889, 13, 412]
    )
    if args.mode == "compare":
        res = run_compare(args.model, args.codec, prompt_ids, args.gen_tokens, args.prefill, args.plw_path, exact_m1)
    else:
        res = bench_generation(args.mode, args.model, prompt_ids, args.gen_tokens, args.long_prompt, args.rex_cache, args.plw_path, args.prefill, exact_m1)
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
