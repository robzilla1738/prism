#!/usr/bin/env python3
"""Mechanism 1: Full End-to-End BA12-G4 + `(float)bfloat` + Direct-to-NAX LLM Engine.

Zero-NumPy prepacked safetensors cache loader (`mx.load()`), zero extra memory
copies, CSPRNG MODE_RAW fallback, Contract B exact `layer-exact` (0 bit diffs
vs stock MLX BF16) + zero-scratch `direct-nax` prefill mode (M=2..16 KS=8 BK=64,
M>=17 nax64_p8), IOReport GPU Energy + GPUPH P13 residency + `footprint -p <pid> -j`.

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXEC_DIR.parents[3]
METAL_DIR = REPO_ROOT / "lab/living_weights/metal"
PROMPTS_JSON = REPO_ROOT / "lab/living_weights/prism_spec/prompts_tokenized.json"
CACHE_ROOT = REPO_ROOT / "target/lw-models"

for _p in (METAL_DIR, EXEC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ba12_core import Ba12Matrix, Ba12Runner, decode_ba12_cpu, encode_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from living_llm import MODEL_SPECS, _assign_tensor, forward_mlx, load_model_mlx  # noqa: E402
from qwen_block import compare_bf16  # noqa: E402


def cache_dir_for(model_key: str) -> Path:
    return CACHE_ROOT / f"{model_key}-ba12-cache"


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
    aux = proc.get("auxiliary", {})
    return {
        "fp_run_mb": round(int(proc["footprint"]) * bpu / 1e6, 2),
        "fp_peak_mb": round(int(aux.get("phys_footprint_peak", proc["footprint"])) * bpu / 1e6, 2),
    }


def pack_model_ba12(model_key: str) -> dict:
    """Stream safetensors shard-by-shard into zero-NumPy BA12-G4 .safetensors caches."""
    src_path, cfg = MODEL_SPECS[model_key]
    out_dir = cache_dir_for(model_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_path.glob("*.safetensors")) if src_path.is_dir() else [src_path]
    t0 = time.perf_counter()
    manifest: dict = {"model": model_key, "shards": [], "tensors": {}}
    orig_total = 0
    res_total = 0
    esc_total = 0
    for si, fp in enumerate(files):
        raw = mx.load(str(fp))
        save_dict: dict[str, mx.array] = {}
        shard_orig = 0
        shard_res = 0
        for name, arr in raw.items():
            mx.eval(arr)
            orig_total += arr.nbytes
            shard_orig += arr.nbytes
            if arr.ndim == 2 and arr.dtype == mx.bfloat16:
                np_u16 = np.array(arr.view(mx.uint16), dtype=np.uint16)
                mat = encode_ba12(np_u16)
                mx.eval(*mat.arrays.values())
                # Spot-check roundtrip on first 2 matrices + lm_head
                if len(manifest["tensors"]) < 2 or name == "lm_head.weight":
                    dec = decode_ba12_cpu(mat)
                    assert np.array_equal(np_u16, dec), f"BA12 roundtrip failed on {name}"
                for ak, av in mat.arrays.items():
                    save_dict[f"{name}__{ak}"] = av
                manifest["tensors"][name] = {
                    "kind": "ba12", "shard": si, "mode": mat.mode,
                    "n": mat.n, "k": mat.k, "hb": mat.hb,
                    "keys": list(mat.arrays.keys()),
                    "resident_bytes": mat.resident_bytes, "orig_bytes": mat.orig_bytes,
                    "esc_count": mat.esc_count,
                }
                res_total += mat.resident_bytes
                shard_res += mat.resident_bytes
                esc_total += mat.esc_count
            else:
                save_dict[name] = arr
                manifest["tensors"][name] = {"kind": "raw", "shard": si, "bytes": arr.nbytes}
                res_total += arr.nbytes
                shard_res += arr.nbytes
        sp = out_dir / f"shard-{si:02d}.safetensors"
        mx.save_safetensors(str(sp), save_dict)
        manifest["shards"].append(sp.name)
        del raw, save_dict
        gc.collect()
        mx.clear_cache()
        print(f"  packed {fp.name} -> {sp.name} ({shard_orig/1e6:.1f} -> {shard_res/1e6:.1f} MB, {shard_res*16/shard_orig:.3f} b/w)")

    manifest["orig_bytes"] = orig_total
    manifest["resident_bytes"] = res_total
    manifest["bpw"] = res_total * 16.0 / orig_total
    manifest["esc_total"] = esc_total
    manifest["pack_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / "ba12_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[pack {model_key}] {orig_total/1e6:.1f} -> {res_total/1e6:.1f} MB ({manifest['bpw']:.3f} b/w, {manifest['pack_s']}s)")
    return manifest


def load_model_ba12(model_key: str) -> tuple[dict, int, int]:
    """Load prepacked BA12-G4 model purely via mx.load() (ZERO NumPy, ZERO leaks!)."""
    _, cfg = MODEL_SPECS[model_key]
    cdir = cache_dir_for(model_key)
    manifest = json.loads((cdir / "ba12_manifest.json").read_text())
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    by_shard: dict[int, list[tuple[str, dict]]] = {}
    for name, info in manifest["tensors"].items():
        by_shard.setdefault(info["shard"], []).append((name, info))
    eval_list = []
    for si, sname in enumerate(manifest["shards"]):
        tensors = mx.load(str(cdir / sname))
        for name, info in by_shard[si]:
            if info["kind"] == "ba12":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                eval_list.extend(arrs.values())
                mat = Ba12Matrix(info["mode"], info["n"], info["k"], info["hb"], arrs, info["resident_bytes"], info["orig_bytes"], info["esc_count"])
                _assign_tensor(model, name, mat)
            else:
                arr = tensors[name]
                eval_list.append(arr)
                _assign_tensor(model, name, arr)
        del tensors
    mx.eval(*eval_list)
    return model, int(manifest["orig_bytes"]), int(manifest["resident_bytes"])


def forward_ba12(input_ids: mx.array, model: dict, runner: Ba12Runner, cfg, kv_caches=None, offset: int = 0):
    x = runner.embed(input_ids, model["embed"])
    b, l, _ = x.shape
    new_caches = []
    for i, layer in enumerate(model["layers"]):
        c = kv_caches[i] if kv_caches is not None else None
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
        if c is not None:
            k = mx.concatenate([c[0], k], axis=2)
            v = mx.concatenate([c[1], v], axis=2)
        ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim ** -0.5, mask="causal" if l > 1 else None)
        x = x + runner.linear(ao.transpose(0, 2, 1, 3).reshape(b, l, cfg.hidden_size), layer["self_attn.o_proj.weight"])
        h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        g = runner.linear(h2, layer["mlp.gate_proj.weight"])
        u = runner.linear(h2, layer["mlp.up_proj.weight"])
        x = x + runner.linear((g * mx.sigmoid(g)) * u, layer["mlp.down_proj.weight"])
        new_caches.append((k, v))
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    logits = runner.linear(x, model.get("lm_head", model["embed"]))
    return logits, new_caches


def _load_prompts(model_key: str) -> dict[str, list[int]]:
    data = json.loads(PROMPTS_JSON.read_text())
    grp = "qwen7b" if model_key in ("qwen", "qwen7b") else "smollm17b"
    if grp in data:
        return {k: list(v) for k, v in data[grp].items()}
    return {k: list(v) for k, v in data["prompts"][grp].items()}


def run_exact_check(model_key: str, prefill_mode: str = "layer-exact", gen_tokens: int = 32) -> dict:
    path, cfg = MODEL_SPECS[model_key]
    ref_m, orig = load_model_mlx(path, cfg)
    ba_m, _, res = load_model_ba12(model_key)
    runner = Ba12Runner(prefill_mode=prefill_mode)
    prompts = _load_prompts(model_key)
    p0 = next(iter(prompts.values()))[:14]

    # 1. M=14 prompt + 31 decode bit-exact check
    pa = mx.array([p0], dtype=mx.uint32)
    rl, rkv = forward_mlx(pa, ref_m, cfg)
    cl, ckv = forward_ba12(pa, ba_m, runner, cfg)
    mx.eval(rl, cl)
    pd = compare_bf16(rl, cl)
    rt = int(mx.argmax(rl[:, -1, :], axis=-1).item())
    ct = int(mx.argmax(cl[:, -1, :], axis=-1).item())
    dec_diffs = 0
    dec_top1 = 1 if rt == ct else 0
    ref_ids, cand_ids = [rt], [ct]
    for s in range(gen_tokens - 1):
        rl, rkv = forward_mlx(mx.array([[rt]], dtype=mx.uint32), ref_m, cfg, rkv, len(p0) + s)
        cl, ckv = forward_ba12(mx.array([[ct]], dtype=mx.uint32), ba_m, runner, cfg, ckv, len(p0) + s)
        mx.eval(rl, cl)
        sd = compare_bf16(rl, cl)
        dec_diffs += sd["bit_mismatches"]
        rt = int(mx.argmax(rl[:, -1, :], axis=-1).item())
        ct = int(mx.argmax(cl[:, -1, :], axis=-1).item())
        if rt == ct:
            dec_top1 += 1
        ref_ids.append(rt); cand_ids.append(ct)

    # 2. M=128 exactness check
    p128 = mx.array([[(i * 131 + 17) % cfg.vocab_size for i in range(128)]], dtype=mx.uint32)
    r128, _ = forward_mlx(p128, ref_m, cfg)
    c128, _ = forward_ba12(p128, ba_m, runner, cfg)
    mx.eval(r128, c128)
    m128_d = compare_bf16(r128, c128)

    # 3. 6-prompt greedy Contract A check
    six_match = {}
    for pname, pids in prompts.items():
        arr = mx.array([pids], dtype=mx.uint32)
        rp, rkv2 = forward_mlx(arr, ref_m, cfg)
        cp, ckv2 = forward_ba12(arr, ba_m, runner, cfg)
        rt2 = int(mx.argmax(rp[:, -1, :], axis=-1).item())
        ct2 = int(mx.argmax(cp[:, -1, :], axis=-1).item())
        ok = (rt2 == ct2)
        for s in range(31):
            rp, rkv2 = forward_mlx(mx.array([[rt2]], dtype=mx.uint32), ref_m, cfg, rkv2, len(pids) + s)
            cp, ckv2 = forward_ba12(mx.array([[ct2]], dtype=mx.uint32), ba_m, runner, cfg, ckv2, len(pids) + s)
            rt2 = int(mx.argmax(rp[:, -1, :], axis=-1).item())
            ct2 = int(mx.argmax(cp[:, -1, :], axis=-1).item())
            if rt2 != ct2:
                ok = False
                break
        six_match[pname] = ok

    out = {
        "model": model_key, "prefill_mode": prefill_mode,
        "bpw": round(res * 16.0 / orig, 3),
        "m14_bit_diffs": pd["bit_mismatches"], "m14_max_abs": pd["max_abs_diff"],
        "dec31_bit_diffs": dec_diffs, "dec32_top1_exact": dec_top1,
        "greedy_match_p0": ref_ids == cand_ids,
        "m128_bit_diffs": m128_d["bit_mismatches"], "m128_max_abs": m128_d["max_abs_diff"],
        "six_prompt_greedy": six_match,
        "all_6_greedy_exact": all(six_match.values()),
    }
    print(json.dumps(out, indent=2))
    return out


def run_bench_standalone(model_key: str, arm: str, prefill_mode: str = "direct-nax", gen_tokens: int = 64) -> dict:
    """Standalone fresh-process benchmark (load, pf14/pf128, decode tok/s, GPU mJ/t, GPUPH P13, OS fp)."""
    path, cfg = MODEL_SPECS[model_key]
    mx.reset_peak_memory()
    t_load0 = time.perf_counter()
    if arm == "mlx":
        model, orig = load_model_mlx(path, cfg)
        res = orig
        step_fn = lambda ids, kv, off: forward_mlx(ids, model, cfg, kv, off)
    else:
        model, orig, res = load_model_ba12(model_key)
        runner = Ba12Runner(prefill_mode=prefill_mode)
        step_fn = lambda ids, kv, off: forward_ba12(ids, model, runner, cfg, kv, off)
    mx.synchronize()
    load_s = time.perf_counter() - t_load0

    p14 = next(iter(_load_prompts(model_key).values()))[:14]
    p14_a = mx.array([p14], dtype=mx.uint32)
    p128_a = mx.array([[(i * 131 + 17) % cfg.vocab_size for i in range(128)]], dtype=mx.uint32)

    # Warmup
    lg, kv = step_fn(p14_a, None, 0)
    nt = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    lg1, kv = step_fn(mx.array([[nt]], dtype=mx.uint32), kv, 14)
    mx.eval(lg1)
    lgw, _ = step_fn(p128_a, None, 0)
    mx.eval(lgw)
    mx.synchronize()

    # Cooldown so DVFS starts clean!
    time.sleep(1.5)
    tel = GpuTelemetry()
    i0 = tel.snap(); time.sleep(0.3); idle = tel.delta(i0, tel.snap())

    # Prefill M=14 (median of 3)
    pf14_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        lg, kv = step_fn(p14_a, None, 0)
        nt = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        mx.synchronize()
        pf14_runs.append((time.perf_counter() - t0) * 1000.0)
    pf14_ms = float(np.median(pf14_runs))

    # Prefill M=128 (median of 3)
    pf128_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        lg128, _ = step_fn(p128_a, None, 0)
        mx.eval(lg128[:, -1, :])
        mx.synchronize()
        pf128_runs.append((time.perf_counter() - t0) * 1000.0)
    pf128_ms = float(np.median(pf128_runs))

    # Timed decode (gen_tokens) with IOReport GPU Energy + GPUPH P-states
    lg, kv = step_fn(p14_a, None, 0)
    nt = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    mx.synchronize()
    time.sleep(1.0)
    s0 = tel.snap()
    t0 = time.perf_counter()
    for i in range(gen_tokens):
        lg, kv = step_fn(mx.array([[nt]], dtype=mx.uint32), kv, 14 + i)
        nt = int(mx.argmax(lg[:, -1, :], axis=-1).item())
    mx.synchronize()
    dec_s = time.perf_counter() - t0
    met = tel.delta(s0, tel.snap())
    fp = _footprint_self()

    rec = {
        "model": model_key, "arm": arm, "prefill_mode": prefill_mode,
        "bpw": round(res * 16.0 / orig, 3),
        "load_s": round(load_s, 3),
        "pf14_ms": round(pf14_ms, 2),
        "pf128_ms": round(pf128_ms, 2),
        "decode_tok_s": round(gen_tokens / dec_s, 2),
        "gpu_w": round(met["gpu_w"], 2),
        "idle_w": round(idle["gpu_w"], 2),
        "gpu_mj_per_tok": round((met["gpu_j"] / gen_tokens) * 1000.0, 2),
        "pstate_p13_pct": met["pstate_pct_active"].get("P13", 0.0),
        "pstate_active": met["pstate_pct_active"],
        "fp_run_mb": fp["fp_run_mb"],
        "fp_peak_mb": fp["fp_peak_mb"],
        "mx_peak_mb": round(mx.get_peak_memory() / 1e6, 2),
    }
    print(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["pack", "exact", "bench", "suite"], required=True)
    ap.add_argument("--model", choices=["qwen", "smollm17b", "qwen7b"], default="qwen7b")
    ap.add_argument("--arm", choices=["mlx", "ba12"], default="ba12")
    ap.add_argument("--prefill", choices=["native", "direct-nax", "slc-exact", "layer-exact"], default="direct-nax")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.action == "pack":
        pack_model_ba12(args.model)
    elif args.action == "exact":
        res = run_exact_check(args.model, args.prefill, min(32, args.gen_tokens))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2))
    elif args.action == "bench":
        run_bench_standalone(args.model, args.arm, args.prefill, args.gen_tokens)
    elif args.action == "suite":
        out = {"model": args.model, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        for idx_r, (arm, pf) in enumerate([("mlx", "native"), ("ba12", "layer-exact"), ("ba12", "slc-exact"), ("ba12", "direct-nax")]):
            if idx_r > 0:
                time.sleep(2.0)
            txt = subprocess.check_output(
                [sys.executable, __file__, "--action", "bench", "--model", args.model, "--arm", arm, "--prefill", pf, "--gen-tokens", str(args.gen_tokens)],
                env=env, text=True,
            ).strip().splitlines()[-1]
            rec = json.loads(txt)
            print(f"  {arm:4s} {pf:11s} | {rec['decode_tok_s']:6.2f} t/s | pf14={rec['pf14_ms']:6.2f} pf128={rec['pf128_ms']:6.2f} | {rec['gpu_w']:5.2f}W {rec['gpu_mj_per_tok']:6.1f} mJ/t P13={rec['pstate_p13_pct']:4.1f}% | fp_pk={rec['fp_peak_mb']:8.1f}MB | load={rec['load_s']:.2f}s")
            out["runs"].append(rec)
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
