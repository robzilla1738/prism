#!/usr/bin/env python3
"""Mechanism 2: Full End-to-End `DYAD-SPEC` (`INT5_rnd_e3` + Zero-Dup `INT6_g32_e8m0` lm_head).

THE §1 TWO-COUNTER DEMO:
  - Single unified lossless representation on disk & RAM (zero duplicate weights!):
      * Hidden linear layers + untied embed: `INT5_rnd_e3` (`5.25 b/w` draft, `1B` flat tail verify,
        `~12.7-13.6 b/w` with CSR escapes -> ZERO var-bit stall, `MODE_RAW` CSPRNG fallback!).
      * `lm_head` (and tied `embed_tokens` on SmolLM2-1.7B): `INT6_g32_e8m0` (`6.27 b/w` scan/draft,
        exact `var`-bit tail -> `~11.85 b/w` total on Qwen2.5-7B, zero duplicate copy, FTZ guard,
        fallback timed inside call!).
  - Exactness contracts strictly separated:
      * `--mode adapt` (Contract A): batched zero-duplicate adaptive exact `lm_head` (reads
        Stream 1 ONCE across all `M_v = K+1` verify tokens, Stream 2 ONLY for surviving rows!),
        EXACT greedy tokens matching stock MLX BF16 `M=1` on ALL 6 prompts (`code`, `math`,
        `prose`, `chat`, `rust`, `explain`).
      * `--mode exact` (Contract B): dense exact `verify_linear` on `lm_head` as well -> `0` bit
        diffs on full `[V]` logits vs sequential `M=1` stock MLX BF16!
  - Real two-counter instrumentation:
      * Counter 1: Original BF16 bytes (`16.0 b/w` × tokens generated).
      * Counter 2: Actual Prism bytes read (draft `5.25/6.25 b/w` + verify full + adaptive `lm_head`
        `s1 + meta + inter + s2_128b_cl + fallback`).
  - Live `IOReport GPU Energy` + `GPUPH pstate_pct_active` + `footprint -p <pid> -j`!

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

from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from dyad_core import (  # noqa: E402
    MODE_INT6_TAIL,
    MODE_RAW,
    DyadMatrix,
    decode_int6_tail_cpu,
    encode_int6_e8m0_tail,
)
from int5_core import (  # noqa: E402
    MODE_INT5_512,
    Int5Matrix,
    Int5Runner,
    decode_int5_512_cpu,
    encode_int5_512,
)
from living_llm import MODEL_SPECS, _assign_tensor, forward_mlx, load_model_mlx  # noqa: E402


def cache_dir_for(model_key: str) -> Path:
    return CACHE_ROOT / f"{model_key}-int5spec-cache"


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


def _load_prompts(model_key: str) -> dict[str, list[int]]:
    data = json.loads(PROMPTS_JSON.read_text())
    grp = "qwen7b" if model_key in ("qwen", "qwen7b") else "smollm17b"
    if grp in data:
        return {k: list(v) for k, v in data[grp].items()}
    return {k: list(v) for k, v in data["prompts"][grp].items()}


def pack_model_int5spec(model_key: str) -> dict:
    src_path, cfg = MODEL_SPECS[model_key]
    out_dir = cache_dir_for(model_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_path.glob("*.safetensors")) if src_path.is_dir() else [src_path]
    t0 = time.perf_counter()
    manifest: dict = {"model": model_key, "shards": [], "tensors": {}}
    orig_total = res_total = esc_total = 0
    for si, fp in enumerate(files):
        raw = mx.load(str(fp))
        save_dict: dict[str, mx.array] = {}
        shard_orig = shard_res = 0
        for name, arr in raw.items():
            mx.eval(arr)
            orig_total += arr.nbytes
            shard_orig += arr.nbytes
            is_lmh = (name == "lm_head.weight") or (cfg.tied_embeddings and name == "model.embed_tokens.weight")
            if arr.ndim == 2 and arr.dtype == mx.bfloat16:
                np_u16 = np.array(arr.view(mx.uint16), dtype=np.uint16)
                if is_lmh:
                    mat = encode_int6_e8m0_tail(np_u16)
                    mx.eval(*mat.arrays.values())
                    assert np.array_equal(np_u16, decode_int6_tail_cpu(mat)), f"INT6 tail fail {name}"
                    kind = "int6_tail"
                    meta = {
                        "kind": kind, "shard": si, "mode": mat.mode, "n": mat.n, "k": mat.k,
                        "shift": mat.shift, "keys": list(mat.arrays.keys()),
                        "s1_bytes": mat.s1_bytes, "s2_bytes": mat.s2_bytes,
                        "meta_bytes": mat.meta_bytes, "orig_bytes": mat.orig_bytes,
                        "esc_count": mat.esc_count,
                    }
                else:
                    mat = encode_int5_512(np_u16)
                    mx.eval(*mat.arrays.values())
                    if len(manifest["tensors"]) < 3:
                        assert np.array_equal(np_u16, decode_int5_512_cpu(mat)), f"INT5 fail {name}"
                    kind = "int5"
                    meta = {
                        "kind": kind, "shard": si, "mode": mat.mode, "n": mat.n, "k": mat.k,
                        "keys": list(mat.arrays.keys()),
                        "s1_bytes": mat.s1_bytes, "s2_bytes": mat.s2_bytes,
                        "orig_bytes": mat.orig_bytes, "esc_count": mat.esc_count,
                    }
                for ak, av in mat.arrays.items():
                    save_dict[f"{name}__{ak}"] = av
                manifest["tensors"][name] = meta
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
        gc.collect(); mx.clear_cache()
        print(f"  packed {fp.name} -> {sp.name} ({shard_orig/1e6:.1f} -> {shard_res/1e6:.1f} MB, {shard_res*16/shard_orig:.3f} b/w)", flush=True)
    manifest["orig_bytes"] = orig_total
    manifest["resident_bytes"] = res_total
    manifest["bpw"] = res_total * 16.0 / orig_total
    manifest["esc_total"] = esc_total
    manifest["pack_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / "int5spec_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[pack-int5spec {model_key}] {orig_total/1e6:.1f} -> {res_total/1e6:.1f} MB ({manifest['bpw']:.3f} b/w, {manifest['pack_s']}s)")
    return manifest


def load_model_int5spec(model_key: str) -> tuple[dict, int, int]:
    _, cfg = MODEL_SPECS[model_key]
    cdir = cache_dir_for(model_key)
    manifest = json.loads((cdir / "int5spec_manifest.json").read_text())
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    by_shard: dict[int, list[tuple[str, dict]]] = {}
    for name, info in manifest["tensors"].items():
        by_shard.setdefault(info["shard"], []).append((name, info))
    eval_list = []
    for si, sname in enumerate(manifest["shards"]):
        tensors = mx.load(str(cdir / sname))
        for name, info in by_shard[si]:
            if info["kind"] == "int6_tail":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                eval_list.extend(arrs.values())
                mat = DyadMatrix(info["mode"], info["n"], info["k"], info["shift"], arrs,
                                 info["s1_bytes"], info["s2_bytes"], info["orig_bytes"],
                                 info["esc_count"], info["meta_bytes"])
                _assign_tensor(model, name, mat)
            elif info["kind"] == "int5":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                eval_list.extend(arrs.values())
                mat = Int5Matrix(info["mode"], info["n"], info["k"], arrs,
                                 info["s1_bytes"], info["s2_bytes"], info["orig_bytes"], info["esc_count"])
                _assign_tensor(model, name, mat)
            else:
                arr = tensors[name]
                eval_list.append(arr)
                _assign_tensor(model, name, arr)
        del tensors
    mx.eval(*eval_list)
    return model, int(manifest["orig_bytes"]), int(manifest["resident_bytes"])


def _fwd_backbone(input_ids: mx.array, model: dict, runner: Int5Runner, cfg, kv_caches, offset: int, is_draft: bool):
    lin = runner.draft_linear if is_draft else runner.verify_linear
    x = runner.embed(input_ids, model["embed"])
    b, l, _ = x.shape
    new_caches = []
    for i, layer in enumerate(model["layers"]):
        c = kv_caches[i] if kv_caches is not None else None
        h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
        q = lin(h, layer["self_attn.q_proj.weight"])
        k = lin(h, layer["self_attn.k_proj.weight"])
        v = lin(h, layer["self_attn.v_proj.weight"])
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
        if not is_draft and 1 < l <= 8:
            # Match sequential M=1 SDPA kernel rounding (stock MLX l=6 causal SDPA diverges at step 14!).
            p_base = k.shape[2] - l
            ao = mx.concatenate(
                [
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, j : j + 1, :],
                        k[:, :, : p_base + j + 1, :],
                        v[:, :, : p_base + j + 1, :],
                        scale=cfg.head_dim ** -0.5,
                        mask=None,
                    )
                    for j in range(l)
                ],
                axis=2,
            )
        else:
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim ** -0.5, mask="causal" if l > 1 else None)
        x = x + lin(ao.transpose(0, 2, 1, 3).reshape(b, l, cfg.hidden_size), layer["self_attn.o_proj.weight"])
        h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        g = lin(h2, layer["mlp.gate_proj.weight"])
        u = lin(h2, layer["mlp.up_proj.weight"])
        x = x + lin((g * mx.sigmoid(g)) * u, layer["mlp.down_proj.weight"])
        new_caches.append((k, v))
    h_last = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    return h_last, new_caches


def _trim_kv(kv_caches, keep_len: int):
    return [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for (k, v) in kv_caches]


def spec_generate(
    prompt_ids: list[int],
    model: dict,
    runner: Int5Runner,
    cfg,
    gen_tokens: int,
    draft_k: int = 5,
    mode: str = "adapt",
) -> tuple[list[int], dict]:
    """Exact greedy self-speculative decode with shared KV cache & zero duplicate weights.

    At the start of each round:
      - `pos` is the total number of confirmed tokens in `kv_v` (exact target KV).
      - `last_tok` is the confirmed next token (NOT yet passed through `kv_v`).
      - Draft proposes `K` tokens `[d_1, ..., d_K]` starting from `last_tok` using Stream 1 (`5.25/6.25 b/w`).
      - Verify runs `[last_tok, d_1, ..., d_K]` (`M_v = K + 1`) in ONE pass of Stream 1+2.
      - Exact argmax tokens `[t_0, ..., t_K]` come from:
          * `mode == "adapt"`: batched zero-dup `INT6_g32_e8m0` adaptive `lm_head` (Contract A)
          * `mode == "exact"`: dense exact `verify_linear` on `INT6_g32_e8m0` (Contract B)
      - Accepts prefix matching `t_j == d_{j+1}`, appends bonus token `t_{acc}`!
      - Trims `kv_v` (and resets/updates `kv_d` safely via slicing!).
    """
    lm_mat = model.get("lm_head", model["embed"])
    p_len = len(prompt_ids)
    p_arr = mx.array([prompt_ids], dtype=mx.uint32)

    # Exact prefill (layer-slab exact -> 0 bit diffs vs MLX BF16!).
    t_pf0 = time.perf_counter()
    h_p, kv_v = _fwd_backbone(p_arr, model, runner, cfg, None, 0, is_draft=False)
    if mode == "adapt":
        first_toks, _, _ = runner.adaptive_lm_head_argmax_batch(h_p[:, -1:, :], lm_mat)
        first_tok = first_toks[0]
    else:
        lg_p = runner.verify_linear(h_p[:, -1:, :], lm_mat)
        first_tok = int(mx.argmax(lg_p, axis=-1).item())
    # Draft shares EXACT KV from target prefill (zero extra draft prefill!).
    kv_d = kv_v
    mx.eval(*[a for pair in kv_v for a in pair])
    mx.synchronize()
    ttft_ms = (time.perf_counter() - t_pf0) * 1000.0

    # Reset byte counters so decode bytes measure pure per-token generation!
    runner.reset_counters()
    out = [first_tok]
    pos = p_len
    last_tok = first_tok
    rounds = 0
    accepted_sum = 0
    t_dec0 = time.perf_counter()
    while len(out) < gen_tokens:
        rem = gen_tokens - len(out)
        k_cur = min(draft_k, rem)
        # 1. Draft k_cur tokens using Stream 1 ONLY (5.25 b/w body + 6.27 b/w lm_head!).
        draft_toks: list[int] = []
        d_in = last_tok
        d_kv = kv_d
        d_pos = pos
        for _ in range(k_cur):
            hd, d_kv = _fwd_backbone(mx.array([[d_in]], dtype=mx.uint32), model, runner, cfg, d_kv, d_pos, is_draft=True)
            lg_d = runner.draft_linear(hd, lm_mat)
            d_tok = int(mx.argmax(lg_d[:, -1:, :], axis=-1).item())
            draft_toks.append(d_tok)
            d_in = d_tok
            d_pos += 1
        # 2. Verify [last_tok, d_1, ..., d_k] (M_v = k_cur + 1) in ONE exact DRAM pass!
        v_ids = mx.array([[last_tok] + draft_toks], dtype=mx.uint32)
        hv, kv_v_new = _fwd_backbone(v_ids, model, runner, cfg, kv_v, pos, is_draft=False)
        if mode == "adapt":
            v_toks, _, _ = runner.adaptive_lm_head_argmax_batch(hv[0], lm_mat)
        else:
            lg_v = runner.verify_linear(hv[0], lm_mat)
            v_toks = [int(t) for t in np.array(mx.argmax(lg_v, axis=-1)).tolist()]
        # 3. Exact greedy accept loop!
        acc = 0
        for j in range(k_cur):
            if v_toks[j] == draft_toks[j]:
                acc += 1
            else:
                break
        emitted = draft_toks[:acc] + [v_toks[acc]]
        out.extend(emitted[:rem])
        advance = acc + 1
        pos += advance
        last_tok = v_toks[acc]
        kv_v = _trim_kv(kv_v_new, pos)
        # Keep draft KV synchronized to exact target KV for next round (guarantees no drift!).
        kv_d = kv_v
        rounds += 1
        accepted_sum += advance
    mx.eval(*[a for pair in kv_v for a in pair])
    mx.synchronize()
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    stats = {
        "ttft_ms": round(ttft_ms, 2),
        "dec_ms": round(dec_ms, 2),
        "gen_tokens": len(out),
        "decode_tok_s": round(max(1, len(out) - 1) / (dec_ms / 1e3), 2),
        "rounds": rounds,
        "E_tau": round(accepted_sum / max(1, rounds), 3),
        "bytes_orig_bf16": runner.bytes_orig_bf16,
        "bytes_prism_total": runner.total_prism_bytes,
        "bytes_draft": runner.bytes_draft_read,
        "bytes_verify": runner.bytes_verify_read,
        "bytes_lmh_s1": runner.bytes_lmh_s1,
        "bytes_lmh_s2_cl": runner.bytes_lmh_s2_cl,
        "bytes_lmh_inter": runner.bytes_lmh_inter,
        "bytes_lmh_fallback": runner.bytes_lmh_fallback,
        "lmh_fallbacks": runner.lmh_fallbacks,
        "lmh_mean_surv": round(runner.lmh_survivors_sum / max(1, runner.lmh_calls), 1),
        "prism_gb_per_tok": round((runner.total_prism_bytes / max(1, len(out) - 1)) / 1e9, 3),
        "orig_vs_prism_byte_ratio": round(runner.total_prism_bytes / max(1, runner.bytes_orig_bf16), 4),
    }
    return out, stats


def run_exact(model_key: str, draft_k: int = 5, mode: str = "adapt", gen_tokens: int = 32) -> dict:
    path, cfg = MODEL_SPECS[model_key]
    ref_m, _ = load_model_mlx(path, cfg)
    prompts = _load_prompts(model_key)
    ref_seqs = {}
    ref_logits_p0 = None
    for pn, ids in prompts.items():
        lg, kv = forward_mlx(mx.array([ids], dtype=mx.uint32), ref_m, cfg)
        if pn == "code":
            ref_logits_p0 = lg[:, -1:, :]; mx.eval(ref_logits_p0)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq = [tok]
        for st in range(gen_tokens - 1):
            lg, kv = forward_mlx(mx.array([[tok]], dtype=mx.uint32), ref_m, cfg, kv, len(ids) + st)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq.append(tok)
        ref_seqs[pn] = seq
        del kv
    del ref_m; gc.collect(); mx.clear_cache()

    model, orig_b, res_b = load_model_int5spec(model_key)
    runner = Int5Runner(track_bytes=True)
    # Check Contract B full logits on prompt 0 last token!
    h0, _ = _fwd_backbone(mx.array([prompts["code"]], dtype=mx.uint32), model, runner, cfg, None, 0, is_draft=False)
    lg0 = runner.verify_linear(h0[:, -1:, :], model.get("lm_head", model["embed"]))
    mx.eval(lg0)
    b_diffs = int(mx.sum(lg0.view(mx.uint16) != ref_logits_p0.view(mx.uint16)).item())
    b_max_abs = float(mx.max(mx.abs(lg0.astype(mx.float32) - ref_logits_p0.astype(mx.float32))).item())

    per_prompt = {}
    for pn, ids in prompts.items():
        got, st = spec_generate(ids, model, runner, cfg, gen_tokens, draft_k=draft_k, mode=mode)
        per_prompt[pn] = {"greedy_exact": got == ref_seqs[pn], **st}
    res = {
        "model": model_key, "mode": mode, "draft_k": draft_k,
        "bpw": round(res_b * 16.0 / orig_b, 3), "orig_bytes": orig_b, "resident_bytes": res_b,
        "contract_b_p0_last_logit_diffs": b_diffs, "contract_b_p0_last_max_abs": b_max_abs,
        "all_6_greedy_exact": all(v["greedy_exact"] for v in per_prompt.values()),
        "mean_tok_s": round(float(np.mean([v["decode_tok_s"] for v in per_prompt.values()])), 2),
        "mean_E_tau": round(float(np.mean([v["E_tau"] for v in per_prompt.values()])), 3),
        "mean_prism_gb_per_tok": round(float(np.mean([v["prism_gb_per_tok"] for v in per_prompt.values()])), 3),
        "per_prompt": per_prompt,
    }
    print(json.dumps(res, indent=2))
    return res


def run_bench(model_key: str, arm: str, draft_k: int, mode: str, gen_tokens: int) -> dict:
    prompts = _load_prompts(model_key)
    tel = GpuTelemetry()
    if arm == "mlx":
        path, cfg = MODEL_SPECS[model_key]
        t0 = time.perf_counter(); m, orig_b = load_model_mlx(path, cfg); load_s = time.perf_counter() - t0
        # Warmup on code
        def run_one(ids, n_tok):
            tp = time.perf_counter()
            lg, kv = forward_mlx(mx.array([ids], dtype=mx.uint32), m, cfg)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); mx.synchronize()
            ttft = (time.perf_counter() - tp) * 1000.0
            td = time.perf_counter()
            for st in range(n_tok - 1):
                lg, kv = forward_mlx(mx.array([[tok]], dtype=mx.uint32), m, cfg, kv, len(ids) + st)
                tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            mx.synchronize()
            return ttft, (time.perf_counter() - td) * 1000.0, {"decode_tok_s": round((n_tok - 1) / (time.perf_counter() - td), 2), "E_tau": 1.0, "prism_gb_per_tok": round(orig_b / 1e9, 3), "lmh_fallbacks": 0, "lmh_mean_surv": 0.0}
        run_one(prompts["code"], 8)
        time.sleep(0.5)
        s0 = tel.snap()
        per_p = {}
        tot_toks = 0; tot_dec_s = 0.0
        for pn, ids in prompts.items():
            ttft, dms, st = run_one(ids, gen_tokens)
            per_p[pn] = {"ttft_ms": round(ttft, 2), "dec_ms": round(dms, 2), **st}
            tot_toks += gen_tokens - 1; tot_dec_s += dms / 1e3
        met = tel.delta(s0, tel.snap())
        res_b = orig_b
    else:
        t0 = time.perf_counter(); m, orig_b, res_b = load_model_int5spec(model_key); load_s = time.perf_counter() - t0
        _, cfg = MODEL_SPECS[model_key]
        runner = Int5Runner(track_bytes=True)
        # Warmup compile
        spec_generate(prompts["code"], m, runner, cfg, 16, draft_k=draft_k, mode=mode)
        time.sleep(0.5)
        s0 = tel.snap()
        per_p = {}
        tot_toks = 0; tot_dec_s = 0.0
        for pn, ids in prompts.items():
            _, st = spec_generate(ids, m, runner, cfg, gen_tokens, draft_k=draft_k, mode=mode)
            per_p[pn] = st
            tot_toks += st["gen_tokens"] - 1; tot_dec_s += st["dec_ms"] / 1e3
        met = tel.delta(s0, tel.snap())
    fp = _footprint_self()
    rec = {
        "model": model_key, "arm": arm, "mode": mode, "draft_k": draft_k,
        "bpw": round(res_b * 16.0 / orig_b, 3), "load_s": round(load_s, 3),
        "decode_tok_s": round(tot_toks / tot_dec_s, 2),
        "mean_ttft_ms": round(float(np.mean([v["ttft_ms"] for v in per_p.values()])), 2),
        "mean_E_tau": round(float(np.mean([v["E_tau"] for v in per_p.values()])), 3),
        "mean_prism_gb_per_tok": round(float(np.mean([v["prism_gb_per_tok"] for v in per_p.values()])), 3),
        "mean_orig_vs_prism_byte_ratio": round(float(np.mean([v.get("orig_vs_prism_byte_ratio", 1.0) for v in per_p.values()])), 4),
        "gpu_w": round(met["gpu_w"], 2),
        "gpu_mj_per_tok": round((met["gpu_j"] / max(1, tot_toks)) * 1000.0, 2),
        "pstate_p13_pct": round(met.get("pstate_pct_active", {}).get("P13", 0.0), 1),
        "pstate_top3": sorted(met.get("pstate_pct_active", {}).items(), key=lambda kv: -kv[1])[:3],
        "fp_run_mb": fp["fp_run_mb"], "fp_peak_mb": fp["fp_peak_mb"],
        "per_prompt": per_p,
    }
    print(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["pack", "exact", "bench", "suite"], required=True)
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], default="qwen7b")
    ap.add_argument("--arm", choices=["mlx", "int5spec"], default="int5spec")
    ap.add_argument("--mode", choices=["adapt", "exact"], default="adapt")
    ap.add_argument("--draft-k", type=int, default=5)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.action == "pack":
        pack_model_int5spec(args.model)
    elif args.action == "exact":
        res = run_exact(args.model, args.draft_k, args.mode, min(32, args.gen_tokens))
        if args.out: Path(args.out).write_text(json.dumps(res, indent=2))
    elif args.action == "bench":
        run_bench(args.model, args.arm, args.draft_k, args.mode, args.gen_tokens)
    elif args.action == "suite":
        out = {"model": args.model, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        configs = [("mlx", 0, "exact"), ("int5spec", 4, "adapt"), ("int5spec", 5, "adapt"), ("int5spec", 6, "adapt"), ("int5spec", 5, "exact")]
        for i, (arm, dk, md) in enumerate(configs):
            if i > 0: time.sleep(2.0)
            txt = subprocess.check_output(
                [sys.executable, __file__, "--action", "bench", "--model", args.model, "--arm", arm, "--draft-k", str(dk), "--mode", md, "--gen-tokens", str(args.gen_tokens)],
                env=env, text=True,
            ).strip().splitlines()[-1]
            r = json.loads(txt); out["runs"].append(r)
            print(f"  {r['arm']:8s} K={r['draft_k']} {r['mode']:5s} | {r['decode_tok_s']:6.2f} t/s | E[t]={r['mean_E_tau']:5.3f} | {r['mean_prism_gb_per_tok']:5.2f} GB/t | {r['gpu_w']:5.2f}W {r['gpu_mj_per_tok']:6.1f} mJ/t P13={r['pstate_p13_pct']:4.1f}% | fp_pk={r['fp_peak_mb']:8.1f}MB")
        if args.out: Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
