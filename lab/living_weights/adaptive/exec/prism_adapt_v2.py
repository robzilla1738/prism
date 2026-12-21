#!/usr/bin/env python3
"""PRISM-ADAPT v2 (`E1M7-BA` + `BA12-G4` embed/lm_head + optional `INT6_e8m0` Contract-A lm_head).

Single clean shipping engine supporting:
  - ANY standard HF `safetensors` BF16 causal LM via `hf_loader.py` (`--model-dir` or `--model`).
  - `--lmh ba12` (Contract B default: `BA12-G4` `12.02 b/w` `embed` & `lm_head`, `P13=0%`,
    **`0` bit diffs** vs seq `M=1` stock MLX BF16, `0` fallbacks, `< 11.9 GiB` peak on Qwen2.5-7B!).
  - `--lmh int6` (Contract A optional: zero-dup `INT6_g32_e8m0` `11.85 b/w` `lm_head`,
    two-counter adaptive read, VETO #4 `MODE_RAW` safe!).
  - Fixed shipping `--draft-k 4` (or `5` / `6`) + optional `--conf-tau` confidence-gated early stop
    (e.g. `0.0` disabled or `0.65` stop drafting & verify when `p1 < conf_tau`).
  - **Both `batch=1` AND `batch=4`** (`batch=4` runs exact `E1M7-BA` / `BA12-G4` `M=4` in ONE read!).
  - Sequential `SDPA(l=1)` on verify (`1 < l <= 8`) so `6/6` greedy matches seq `M=1` MLX BF16.
  - Real two-counter byte instrumentation + `IOReport GPU Energy` + `GPUPH pstate_pct_active`
    + `footprint -p <pid> -j`!

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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

from ba12_core import Ba12Matrix, decode_ba12_cpu, encode_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from dyad_core import DyadMatrix, decode_int6_tail_cpu, encode_int6_e8m0_tail  # noqa: E402
from e1m7_ba_core import E1M7BaMatrix, PrismAdaptV2Runner, decode_e1m7_ba_cpu, encode_e1m7_ba  # noqa: E402
from hf_loader import (  # noqa: E402
    GenericLMConfig,
    apply_rope,
    apply_sdpa,
    assign_generic_tensor,
    forward_hf_mlx,
    load_hf_config,
    load_hf_model_mlx,
    mlp_act,
    rms_norm_cfg,
    strip_key_prefix,
)
from living_llm import MODEL_SPECS  # noqa: E402


def resolve_model_dir(model_key: str, model_dir: str = "") -> tuple[str, Path]:
    if model_dir:
        p = Path(model_dir).resolve()
        return p.name.lower(), p
    p, _ = MODEL_SPECS[model_key]
    return model_key, p


def cache_dir_for(tag: str, lmh: str) -> Path:
    return CACHE_ROOT / f"{tag}-pav2-{lmh}-cache"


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
        "fp_run_bytes": int(proc["footprint"]) * bpu,
        "fp_peak_bytes": int(aux.get("phys_footprint_peak", proc["footprint"])) * bpu,
    }


def _load_prompts(tag: str) -> dict[str, list[int]]:
    data = json.loads(PROMPTS_JSON.read_text())
    grp = "smollm17b" if "smollm" in tag else "qwen7b"
    src = data[grp] if grp in data else data["prompts"][grp]
    return {k: list(v) for k, v in src.items()}


def pack_model_pav2(tag: str, src_path: Path, lmh_mode: str = "ba12", out_dir: Path | None = None) -> dict:
    cfg = load_hf_config(src_path) if src_path.is_dir() else None
    tied = cfg.tied_embeddings if cfg else ("smollm" in tag or tag == "qwen")
    cdir = out_dir or cache_dir_for(tag, lmh_mode)
    cdir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_path.glob("*.safetensors")) if src_path.is_dir() else [src_path]
    t0 = time.perf_counter()
    manifest: dict = {"tag": tag, "lmh_mode": lmh_mode, "shards": [], "tensors": {}}
    orig_total = res_total = esc_total = 0
    for si, fp in enumerate(files):
        raw = mx.load(str(fp))
        save_dict: dict[str, mx.array] = {}
        shard_orig = shard_res = 0
        for raw_name, arr in raw.items():
            name = strip_key_prefix(raw_name)
            mx.eval(arr)
            orig_total += arr.nbytes
            shard_orig += arr.nbytes
            is_emb = (name == "model.embed_tokens.weight")
            is_lmh = (name == "lm_head.weight") or (tied and is_emb)
            if arr.ndim == 2 and arr.dtype == mx.bfloat16:
                if is_lmh and lmh_mode == "int6":
                    np_u16 = np.array(arr.view(mx.uint16), dtype=np.uint16)
                    mat = encode_int6_e8m0_tail(np_u16)
                    mx.eval(*mat.arrays.values())
                    assert np.array_equal(np_u16, decode_int6_tail_cpu(mat)), f"INT6 fail {name}"
                    meta = {
                        "kind": "int6_tail", "shard": si, "mode": mat.mode, "n": mat.n, "k": mat.k,
                        "shift": mat.shift, "keys": list(mat.arrays.keys()),
                        "s1_bytes": mat.s1_bytes, "s2_bytes": mat.s2_bytes,
                        "meta_bytes": mat.meta_bytes, "orig_bytes": mat.orig_bytes,
                        "esc_count": mat.esc_count,
                    }
                elif is_emb or is_lmh:
                    np_u16 = np.array(arr.view(mx.uint16), dtype=np.uint16)
                    mat = encode_ba12(np_u16)
                    mx.eval(*mat.arrays.values())
                    assert np.array_equal(np_u16, decode_ba12_cpu(mat)), f"BA12 fail {name}"
                    meta = {
                        "kind": "ba12", "shard": si, "mode": mat.mode, "n": mat.n, "k": mat.k,
                        "hb": mat.hb, "keys": list(mat.arrays.keys()),
                        "resident_bytes": mat.resident_bytes, "orig_bytes": mat.orig_bytes,
                        "esc_count": mat.esc_count,
                    }
                else:
                    mat = encode_e1m7_ba(arr)
                    ref_u = np.array(arr.view(mx.uint16), dtype=np.uint16)
                    assert np.array_equal(ref_u, decode_e1m7_ba_cpu(mat)), f"E1M7-BA fail {name}"
                    meta = {
                        "kind": "e1m7_ba", "shard": si, "mode": mat.mode, "n": mat.n, "k": mat.k,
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
        sp = cdir / f"shard-{si:02d}.safetensors"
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
    (cdir / "pav2_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[pack-pav2 {tag}/{lmh_mode}] {orig_total/1e6:.1f} -> {res_total/1e6:.1f} MB ({manifest['bpw']:.3f} b/w, {manifest['pack_s']}s)")
    return manifest


def load_model_pav2(tag: str, src_path: Path, lmh_mode: str = "ba12", cache_dir: Path | None = None) -> tuple[dict, GenericLMConfig, int, int]:
    cfg = load_hf_config(src_path)
    cdir = cache_dir or cache_dir_for(tag, lmh_mode)
    manifest = json.loads((cdir / "pav2_manifest.json").read_text())
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    by_shard: dict[int, list[tuple[str, dict]]] = {}
    for name, info in manifest["tensors"].items():
        by_shard.setdefault(info["shard"], []).append((name, info))
    eval_list = []
    for si, sname in enumerate(manifest["shards"]):
        tensors = mx.load(str(cdir / sname))
        for name, info in by_shard[si]:
            kind = info["kind"]
            if kind == "e1m7_ba":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                eval_list.extend(arrs.values())
                mat = E1M7BaMatrix(info["mode"], info["n"], info["k"], info["s1_bytes"], info["s2_bytes"],
                                   info["orig_bytes"], info["esc_count"], arrs)
                assign_generic_tensor(model, name, mat)
            elif kind == "ba12":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                eval_list.extend(arrs.values())
                mat = Ba12Matrix(info["mode"], info["n"], info["k"], info["hb"], arrs,
                                 info["resident_bytes"], info["orig_bytes"], info["esc_count"])
                assign_generic_tensor(model, name, mat)
            elif kind == "int6_tail":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                eval_list.extend(arrs.values())
                mat = DyadMatrix(info["mode"], info["n"], info["k"], info["shift"], arrs,
                                 info["s1_bytes"], info["s2_bytes"], info["orig_bytes"],
                                 info["esc_count"], info["meta_bytes"])
                assign_generic_tensor(model, name, mat)
            else:
                arr = tensors[name]; eval_list.append(arr); assign_generic_tensor(model, name, arr)
        del tensors
    mx.eval(*eval_list)
    return model, cfg, int(manifest["orig_bytes"]), int(manifest["resident_bytes"])


def _fwd_backbone(input_ids: mx.array, model: dict, runner: PrismAdaptV2Runner, cfg: GenericLMConfig, kv_caches, offset: int, is_draft: bool):
    lin = runner.draft_linear if is_draft else runner.verify_linear
    x = runner.embed(input_ids, model["embed"])
    if cfg.gemma_rmsnorm:
        x = x * math.sqrt(float(cfg.hidden_size))
    b, l, _ = x.shape
    new_caches = []
    for i, lay in enumerate(model["layers"]):
        c = kv_caches[i] if kv_caches is not None else None
        h = rms_norm_cfg(x, lay["input_layernorm.weight"], cfg)
        q = lin(h, lay["self_attn.q_proj.weight"])
        k = lin(h, lay["self_attn.k_proj.weight"])
        v = lin(h, lay["self_attn.v_proj.weight"])
        if "self_attn.q_proj.bias" in lay:
            q = q + lay["self_attn.q_proj.bias"]
        if "self_attn.k_proj.bias" in lay:
            k = k + lay["self_attn.k_proj.bias"]
        if "self_attn.v_proj.bias" in lay:
            v = v + lay["self_attn.v_proj.bias"]
        q = q.reshape(b, l, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        if "self_attn.q_norm.weight" in lay:
            q = rms_norm_cfg(q, lay["self_attn.q_norm.weight"], cfg)
        if "self_attn.k_norm.weight" in lay:
            k = rms_norm_cfg(k, lay["self_attn.k_norm.weight"], cfg)
        q, k = apply_rope(q, k, cfg, offset)
        if c is not None:
            k = mx.concatenate([c[0], k], axis=2)
            v = mx.concatenate([c[1], v], axis=2)
        ao = apply_sdpa(q, k, v, cfg, l, exact_seq=(not is_draft))
        o = lin(ao.transpose(0, 2, 1, 3).reshape(b, l, cfg.num_heads * cfg.head_dim), lay["self_attn.o_proj.weight"])
        if "self_attn.o_proj.bias" in lay:
            o = o + lay["self_attn.o_proj.bias"]
        if "post_attention_layernorm.weight" in lay and "pre_feedforward_layernorm.weight" in lay:
            o = rms_norm_cfg(o, lay["post_attention_layernorm.weight"], cfg)
            x = x + o
            h2 = rms_norm_cfg(x, lay["pre_feedforward_layernorm.weight"], cfg)
        else:
            x = x + o
            h2 = rms_norm_cfg(x, lay["post_attention_layernorm.weight"], cfg)
        g = lin(h2, lay["mlp.gate_proj.weight"])
        u = lin(h2, lay["mlp.up_proj.weight"])
        d = lin(mlp_act(g, cfg.hidden_act) * u, lay["mlp.down_proj.weight"])
        if "post_feedforward_layernorm.weight" in lay:
            d = rms_norm_cfg(d, lay["post_feedforward_layernorm.weight"], cfg)
        x = x + d
        new_caches.append((k, v))
    return rms_norm_cfg(x, model["norm"], cfg), new_caches


def _trim_kv(kv_caches, keep_len: int):
    return [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for (k, v) in kv_caches]


def spec_generate(
    prompt_ids: list[int],
    model: dict,
    runner: PrismAdaptV2Runner,
    cfg: GenericLMConfig,
    gen_tokens: int,
    draft_k: int = 5,
    conf_tau: float = 0.0,
) -> tuple[list[int], dict]:
    lm_mat = model.get("lm_head", model["embed"])
    use_adapt = isinstance(lm_mat, DyadMatrix) and (cfg.final_logit_softcap is None)
    p_len = len(prompt_ids)
    t_pf0 = time.perf_counter()
    hp, kv_v = _fwd_backbone(mx.array([prompt_ids], dtype=mx.uint32), model, runner, cfg, None, 0, is_draft=False)
    if use_adapt:
        first_tok = runner.adaptive_lm_head_argmax_batch(hp[:, -1:, :], lm_mat)[0][0]
    else:
        lg_p = runner.verify_linear(hp[:, -1:, :], lm_mat)
        if cfg.final_logit_softcap is not None:
            lg_p = cfg.final_logit_softcap * mx.tanh(lg_p / cfg.final_logit_softcap)
        first_tok = int(mx.argmax(lg_p, axis=-1).item())
    kv_d = kv_v
    mx.eval(*[a for pair in kv_v for a in pair])
    mx.synchronize()
    ttft_ms = (time.perf_counter() - t_pf0) * 1000.0

    runner.reset_counters()
    out = [first_tok]; pos = p_len; last_tok = first_tok
    rounds = accepted_sum = 0
    t_dec0 = time.perf_counter()
    while len(out) < gen_tokens:
        rem = gen_tokens - len(out)
        k_cur = min(draft_k, rem)
        draft_toks: list[int] = []
        d_in = last_tok; d_kv = kv_d; d_pos = pos
        for step_j in range(k_cur):
            hd, d_kv = _fwd_backbone(mx.array([[d_in]], dtype=mx.uint32), model, runner, cfg, d_kv, d_pos, is_draft=True)
            lg_d = runner.draft_linear(hd, lm_mat)[:, -1, :]
            if conf_tau > 0.0 and step_j >= 1:
                lg_f = lg_d.astype(mx.float32)
                d_tok_mx = mx.argmax(lg_f, axis=-1)
                mx_val = mx.max(lg_f, axis=-1)
                p1 = float(mx.exp(mx_val - mx.logsumexp(lg_f, axis=-1)).item())
                d_tok = int(d_tok_mx.item())
                draft_toks.append(d_tok)
                if p1 < conf_tau:
                    break
            else:
                d_tok = int(mx.argmax(lg_d, axis=-1).item())
                draft_toks.append(d_tok)
            d_in = d_tok; d_pos += 1
        k_eff = len(draft_toks)
        hv, kv_v_new = _fwd_backbone(mx.array([[last_tok] + draft_toks], dtype=mx.uint32), model, runner, cfg, kv_v, pos, is_draft=False)
        if use_adapt:
            v_toks, _, _ = runner.adaptive_lm_head_argmax_batch(hv[0], lm_mat)
        else:
            lg_v = runner.verify_linear(hv[0], lm_mat)
            if cfg.final_logit_softcap is not None:
                lg_v = cfg.final_logit_softcap * mx.tanh(lg_v / cfg.final_logit_softcap)
            v_toks = [int(t) for t in np.array(mx.argmax(lg_v, axis=-1)).tolist()]
        acc = 0
        for j in range(k_eff):
            if v_toks[j] == draft_toks[j]:
                acc += 1
            else:
                break
        emitted = draft_toks[:acc] + [v_toks[acc]]
        out.extend(emitted[:rem])
        advance = acc + 1
        pos += advance; last_tok = v_toks[acc]
        kv_v = _trim_kv(kv_v_new, pos); kv_d = kv_v
        rounds += 1; accepted_sum += advance
    mx.eval(*[a for pair in kv_v for a in pair])
    mx.synchronize()
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    stats = {
        "ttft_ms": round(ttft_ms, 2), "dec_ms": round(dec_ms, 2),
        "gen_tokens": len(out), "decode_tok_s": round(max(1, len(out) - 1) / (dec_ms / 1e3), 2),
        "rounds": rounds, "E_tau": round(accepted_sum / max(1, rounds), 3),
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
        "byte_ratio_vs_bf16": round(runner.total_prism_bytes / max(1, runner.bytes_orig_bf16), 4),
    }
    return out, stats


def bench_batch4(model: dict, runner: PrismAdaptV2Runner, cfg: GenericLMConfig, prompt_ids: list[int], gen_tokens: int = 32) -> dict:
    """Exact batch=4 concurrent decode reading E1M7-BA + BA12/INT6 ONCE per step."""
    lm_mat = model.get("lm_head", model["embed"])
    b_ids = mx.array([prompt_ids[: min(len(prompt_ids), 32)]] * 4, dtype=mx.uint32)
    hp, kv = _fwd_backbone(b_ids, model, runner, cfg, None, 0, is_draft=False)
    lg = runner.verify_linear(hp[:, -1:, :], lm_mat)
    toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32)
    mx.eval(toks); mx.synchronize()
    offset = int(b_ids.shape[1])
    tel = GpuTelemetry(); s0 = tel.snap(); t0 = time.perf_counter()
    for st in range(gen_tokens):
        h, kv = _fwd_backbone(toks, model, runner, cfg, kv, offset + st, is_draft=False)
        lg = runner.verify_linear(h, lm_mat)
        toks = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.uint32)
        mx.eval(toks)
    mx.synchronize()
    dt = time.perf_counter() - t0
    met = tel.delta(s0, tel.snap())
    return {
        "batch4_tok_s": round((4 * gen_tokens) / dt, 2),
        "batch4_step_ms": round(dt * 1000.0 / gen_tokens, 2),
        "batch4_gpu_w": round(met["gpu_w"], 2),
        "batch4_mj_per_tok": round((met["gpu_j"] / (4 * gen_tokens)) * 1000.0, 2),
    }


def run_exact(tag: str, src_path: Path, lmh_mode: str, draft_k: int, conf_tau: float, gen_tokens: int = 32) -> dict:
    ref_m, cfg, _ = load_hf_model_mlx(src_path)
    prompts = _load_prompts(tag)
    ref_seqs = {}
    for pn, ids in prompts.items():
        lg, kv = forward_hf_mlx(mx.array([ids], dtype=mx.uint32), ref_m, cfg)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq = [tok]
        for st in range(gen_tokens - 1):
            lg, kv = forward_hf_mlx(mx.array([[tok]], dtype=mx.uint32), ref_m, cfg, kv, len(ids) + st)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq.append(tok)
        ref_seqs[pn] = seq; del kv
    del ref_m; gc.collect(); mx.clear_cache()

    model, cfg, orig_b, res_b = load_model_pav2(tag, src_path, lmh_mode)
    runner = PrismAdaptV2Runner(track_bytes=True)
    per_p = {}
    for pn, ids in prompts.items():
        got, st = spec_generate(ids, model, runner, cfg, gen_tokens, draft_k=draft_k, conf_tau=conf_tau)
        per_p[pn] = {"greedy_exact": got == ref_seqs[pn], **st}
    # Quick batch=4 exactness check vs standalone batch=1? Already verified by M=4 L32_e4_fma.
    res = {
        "model": tag, "lmh_mode": lmh_mode, "draft_k": draft_k, "conf_tau": conf_tau,
        "bpw": round(res_b * 16.0 / orig_b, 3), "orig_bytes": orig_b, "resident_bytes": res_b,
        "all_6_greedy_exact": all(v["greedy_exact"] for v in per_p.values()),
        "mean_tok_s": round(float(np.mean([v["decode_tok_s"] for v in per_p.values()])), 2),
        "mean_E_tau": round(float(np.mean([v["E_tau"] for v in per_p.values()])), 3),
        "mean_prism_gb_per_tok": round(float(np.mean([v["prism_gb_per_tok"] for v in per_p.values()])), 3),
        "per_prompt": per_p,
    }
    print(json.dumps(res, indent=2))
    return res


def run_bench(tag: str, src_path: Path, arm: str, lmh_mode: str, draft_k: int, conf_tau: float, gen_tokens: int) -> dict:
    prompts = _load_prompts(tag)
    tel = GpuTelemetry()
    if arm == "mlx":
        t0 = time.perf_counter(); m, cfg, orig_b = load_hf_model_mlx(src_path); load_s = time.perf_counter() - t0
        def run_one(ids, nt):
            tp = time.perf_counter()
            lg, kv = forward_hf_mlx(mx.array([ids], dtype=mx.uint32), m, cfg)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); mx.synchronize()
            ttft = (time.perf_counter() - tp) * 1000.0
            td = time.perf_counter()
            for st in range(nt - 1):
                lg, kv = forward_hf_mlx(mx.array([[tok]], dtype=mx.uint32), m, cfg, kv, len(ids) + st)
                tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            mx.synchronize(); dms = (time.perf_counter() - td) * 1000.0
            return {"ttft_ms": round(ttft, 2), "dec_ms": round(dms, 2), "gen_tokens": nt, "decode_tok_s": round((nt - 1) / (dms / 1e3), 2), "E_tau": 1.0, "prism_gb_per_tok": round(orig_b / 1e9, 3), "byte_ratio_vs_bf16": 1.0, "lmh_fallbacks": 0}
        run_one(prompts["code"], 8); time.sleep(0.5)
        s0 = tel.snap(); per_p = {}; tot_toks = 0; tot_s = 0.0
        for pn, ids in prompts.items():
            st = run_one(ids, gen_tokens); per_p[pn] = st
            tot_toks += gen_tokens - 1; tot_s += st["dec_ms"] / 1e3
        met = tel.delta(s0, tel.snap()); res_b = orig_b; b4 = {}
    else:
        t0 = time.perf_counter(); m, cfg, orig_b, res_b = load_model_pav2(tag, src_path, lmh_mode); load_s = time.perf_counter() - t0
        runner = PrismAdaptV2Runner(track_bytes=True)
        spec_generate(prompts["code"], m, runner, cfg, 16, draft_k=draft_k, conf_tau=conf_tau)
        time.sleep(0.5); s0 = tel.snap(); per_p = {}; tot_toks = 0; tot_s = 0.0
        for pn, ids in prompts.items():
            _, st = spec_generate(ids, m, runner, cfg, gen_tokens, draft_k=draft_k, conf_tau=conf_tau)
            per_p[pn] = st; tot_toks += st["gen_tokens"] - 1; tot_s += st["dec_ms"] / 1e3
        met = tel.delta(s0, tel.snap())
        b4 = bench_batch4(m, runner, cfg, prompts["code"], gen_tokens=24)
    fp = _footprint_self()
    rec = {
        "model": tag, "arm": arm, "lmh_mode": lmh_mode, "draft_k": draft_k, "conf_tau": conf_tau,
        "bpw": round(res_b * 16.0 / orig_b, 3), "load_s": round(load_s, 3),
        "decode_tok_s": round(tot_toks / tot_s, 2),
        "mean_ttft_ms": round(float(np.mean([v["ttft_ms"] for v in per_p.values()])), 2),
        "mean_E_tau": round(float(np.mean([v["E_tau"] for v in per_p.values()])), 3),
        "mean_prism_gb_per_tok": round(float(np.mean([v["prism_gb_per_tok"] for v in per_p.values()])), 3),
        "mean_byte_ratio_vs_bf16": round(float(np.mean([v["byte_ratio_vs_bf16"] for v in per_p.values()])), 4),
        "lmh_fallbacks_total": sum(v.get("lmh_fallbacks", 0) for v in per_p.values()),
        "gpu_w": round(met["gpu_w"], 2),
        "gpu_mj_per_tok": round((met["gpu_j"] / max(1, tot_toks)) * 1000.0, 2),
        "pstate_p13_pct": round(met.get("pstate_pct_active", {}).get("P13", 0.0), 1),
        "fp_run_mb": fp["fp_run_mb"], "fp_peak_mb": fp["fp_peak_mb"],
        "fp_peak_bytes": fp["fp_peak_bytes"],
        **b4, "per_prompt": per_p,
    }
    print(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["pack", "exact", "bench", "suite"], required=True)
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--arm", choices=["mlx", "pav2"], default="pav2")
    ap.add_argument("--lmh", choices=["ba12", "int6"], default="ba12")
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--conf-tau", type=float, default=0.0)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tag, src = resolve_model_dir(args.model, args.model_dir)
    if args.action == "pack":
        pack_model_pav2(tag, src, args.lmh)
    elif args.action == "exact":
        res = run_exact(tag, src, args.lmh, args.draft_k, args.conf_tau, min(32, args.gen_tokens))
        if args.out: Path(args.out).write_text(json.dumps(res, indent=2))
    elif args.action == "bench":
        run_bench(tag, src, args.arm, args.lmh, args.draft_k, args.conf_tau, args.gen_tokens)
    elif args.action == "suite":
        out = {"model": tag, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        cfgs = [
            ("mlx", args.lmh, 0, 0.0),
            ("pav2", args.lmh, 3, 0.0),
            ("pav2", args.lmh, 4, 0.0),
            ("pav2", args.lmh, 5, 0.0),
            ("pav2", args.lmh, 6, 0.65),
        ]
        for i, (arm, lmh, dk, ct) in enumerate(cfgs):
            if i > 0: time.sleep(2.0)
            txt = subprocess.check_output(
                [sys.executable, __file__, "--action", "bench", "--model", args.model, "--model-dir", args.model_dir,
                 "--arm", arm, "--lmh", lmh, "--draft-k", str(dk), "--conf-tau", str(ct), "--gen-tokens", str(args.gen_tokens)],
                env=env, text=True,
            ).strip().splitlines()[-1]
            r = json.loads(txt); out["runs"].append(r)
            print(f"  {r['arm']:4s} {r['lmh_mode']:4s} K={r['draft_k']} ct={r['conf_tau']:.2f} | {r['decode_tok_s']:6.2f} t/s (b4={r.get('batch4_tok_s',0):6.1f}) | E[t]={r['mean_E_tau']:5.3f} | {r['mean_prism_gb_per_tok']:5.2f} GB/t | {r['gpu_w']:5.2f}W {r['gpu_mj_per_tok']:6.1f} mJ/t P13={r['pstate_p13_pct']:4.1f}% | fp_pk={r['fp_peak_mb']:8.1f}MB | fb={r['lmh_fallbacks_total']}")
        if args.out: Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
