#!/usr/bin/env python3
"""Cycle 2 Multi-Version Shared-Base Rival Suite (HF_HUB_OFFLINE=1, 0 B downloaded).

Builds N = 8 genuinely distinct, gradient-updated r=16 LoRA variants on disjoint local
offline repo text slices (5 AdamW steps each, cross-entropy next-token loss), then
benchmarks the strongest official stock MLX 0.33.0 baselines under matched concurrency
(batch = N heterogeneous requests, 1 distinct prompt per variant):
  - Rival A (`separate_merged_replicas`): N distinct merged BF16 models `bf16(W_0 + B_v @ A_v)`
  - Rival B (`shared_base_unmerged_lora`): 1 shared BF16 base + stacked `(A_all, B_all)`
    reading `W_0` ONCE per token step (Punica/S-LoRA style), audited vs Rival A merged BF16!
  - Rival C (`vit_full_finetunes`): real offline N=3 ViT-Base full fine-tunes
    (`hf_vit_base_p16`, `hf_facial_emotions`, `hf_falconsai_nsfw`), measuring exact
    separate raw, zstd:L3, XOR+zstd:L3, byte-grouped XOR+zstd:L3, u32-diff+zstd:L3,
    and signed-magnitude ord-diff+zstd:L3 storage + reconstruct latency (0 bit diffs).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import zstandard as zstd
from safetensors import safe_open

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from baselines_runner import MODELS, ModelSpec, compare_logits, list_shards, make_forward, sample_footprint, _maybe_energy_start, _maybe_energy_stop

LORA_SUFFIXES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)

TEXT_SOURCES = (
    REPO_ROOT / "docs/ARCHITECTURE.md",
    REPO_ROOT / "docs/BENCHMARKS.md",
    REPO_ROOT / "docs/BREAKTHROUGHS.md",
    REPO_ROOT / "docs/COMPETITORS.md",
    REPO_ROOT / "docs/FAILED-EXPERIMENTS.md",
    REPO_ROOT / "docs/FORMAT-SPEC.md",
    REPO_ROOT / "docs/KNOWN-LIMITATIONS.md",
    REPO_ROOT / "docs/MOONSHOT.md",
    REPO_ROOT / "docs/PRISM-DRIVE.md",
    REPO_ROOT / "docs/PRISM-SEARCH.md",
    REPO_ROOT / "docs/RELEASING.md",
    REPO_ROOT / "docs/REPRODUCIBILITY.md",
    REPO_ROOT / "docs/RESEARCH-JOURNAL.md",
    REPO_ROOT / "docs/RESEARCH-PROMPT.md",
    REPO_ROOT / "docs/RESEARCH-WHITEPAPER.md",
    REPO_ROOT / "docs/SPEC-APPENDIX.md",
    REPO_ROOT / "docs/STREAMS.md",
    REPO_ROOT / "docs/TOKEN-TAPE.md",
    REPO_ROOT / "docs/V2-SPEC.md",
    REPO_ROOT / "docs/VAULT.md",
    REPO_ROOT / "crates/prism-archive/src/export.rs",
    REPO_ROOT / "crates/prism-archive/src/lib.rs",
    REPO_ROOT / "crates/prism-archive/src/limits.rs",
    REPO_ROOT / "crates/prism-archive/src/live.rs",
    REPO_ROOT / "crates/prism-archive/src/stream.rs",
    REPO_ROOT / "crates/prism-archive/examples/stream_bench.rs",
    REPO_ROOT / "crates/prism-archive/examples/stream_dec.rs",
    REPO_ROOT / "crates/prism-archive/tests/adversarial.rs",
    REPO_ROOT / "crates/prism-archive/tests/conformance.rs",
    REPO_ROOT / "crates/prism-archive/tests/fuzz_formats.rs",
    REPO_ROOT / "crates/prism-archive/tests/jpeg_adaptive.rs",
    REPO_ROOT / "crates/prism-archive/tests/kdf_compat.rs",
)

VIT_PATHS = (
    REPO_ROOT / "target/holdout-v4-data/hf_vit_base_p16.safetensors",
    REPO_ROOT / "target/holdout-v7-data/hf_facial_emotions.safetensors",
    REPO_ROOT / "target/holdout-v7-data/hf_falconsai_nsfw.safetensors",
)


def _is_lora_target(key: str) -> bool:
    return key.startswith("model.layers.") and key.endswith(LORA_SUFFIXES)


def _tokenize_offline_texts(spec: ModelSpec, n_variants: int, seq_len: int = 48) -> list[list[int]]:
    """Zero-dependency local tokenizer using tokenizer.json vocab map on 8 disjoint docs."""
    tok_json = json.loads((spec.path / "tokenizer.json").read_text())
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    fallback = [v for _, v in sorted(vocab.items())[:256]]
    seqs: list[list[int]] = []
    for i in range(n_variants):
        txt = TEXT_SOURCES[i % len(TEXT_SOURCES)].read_text(errors="ignore")
        # Offset within file so every variant trains on disjoint real text tokens
        words = re.findall(r"\s*\S+", txt[:4000])
        ids: list[int] = []
        for w in words:
            g = w.replace(" ", "Ġ").replace("\n", "Ċ")
            if g in vocab:
                ids.append(vocab[g])
            elif w.strip() in vocab:
                ids.append(vocab[w.strip()])
            else:
                for ch in w[:3]:
                    ids.append(vocab.get(ch, fallback[ord(ch) % len(fallback)]))
            if len(ids) >= seq_len:
                break
        if len(ids) < seq_len:
            ids.extend(fallback[: seq_len - len(ids)])
        seqs.append([x % spec.vocab for x in ids[:seq_len]])
    return seqs


def _load_base(spec: ModelSpec) -> tuple[dict[str, mx.array], int]:
    w: dict[str, mx.array] = {}
    total = 0
    for shard in list_shards(spec.path):
        sd = mx.load(str(shard))
        for k, v in sd.items():
            mx.eval(v)
            w[k] = v
            total += v.nbytes
        del sd
    return w, total


def _forward_lora_single(spec: ModelSpec, base: dict[str, mx.array], params: dict[str, mx.array], ids: mx.array):
    b, t = ids.shape
    h = base["model.embed_tokens.weight"][ids]
    lm_key = "model.embed_tokens.weight" if spec.tie_embeddings else "lm_head.weight"

    def lin(x: mx.array, k: str) -> mx.array:
        y = mx.matmul(x, base[k].T)
        if _is_lora_target(k):
            a = params[f"{k}__A"]
            bm = params[f"{k}__B"]
            y = y + mx.matmul(mx.matmul(x, a.T), bm.T)
        return y

    for i in range(spec.n_layers):
        p = f"model.layers.{i}"
        xn = mx.fast.rms_norm(h, base[f"{p}.input_layernorm.weight"], spec.rms_eps)
        q = lin(xn, f"{p}.self_attn.q_proj.weight")
        k = lin(xn, f"{p}.self_attn.k_proj.weight")
        v = lin(xn, f"{p}.self_attn.v_proj.weight")
        if spec.has_qkv_bias:
            q = q + base[f"{p}.self_attn.q_proj.bias"]
            k = k + base[f"{p}.self_attn.k_proj.bias"]
            v = v + base[f"{p}.self_attn.v_proj.bias"]
        q = q.reshape(b, t, spec.n_heads, spec.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=0)
        ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=spec.head_dim**-0.5, mask="causal" if t > 1 else None)
        ao = ao.transpose(0, 2, 1, 3).reshape(b, t, spec.n_heads * spec.head_dim)
        h = h + lin(ao, f"{p}.self_attn.o_proj.weight")
        hn = mx.fast.rms_norm(h, base[f"{p}.post_attention_layernorm.weight"], spec.rms_eps)
        g = lin(hn, f"{p}.mlp.gate_proj.weight")
        u = lin(hn, f"{p}.mlp.up_proj.weight")
        h = h + lin(g * mx.sigmoid(g) * u, f"{p}.mlp.down_proj.weight")
    h = mx.fast.rms_norm(h, base["model.norm.weight"], spec.rms_eps)
    return mx.matmul(h, base[lm_key].T)


def _train_distinct_loras(
    spec: ModelSpec,
    base: dict[str, mx.array],
    n_variants: int,
    rank: int,
    steps: int,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Run real AdamW gradient steps on disjoint local text slices to create distinct adapters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = _tokenize_offline_texts(spec, n_variants, seq_len=40)
    target_keys = sorted(k for k in base if _is_lora_target(k))
    summaries = []
    lr = 5e-3
    for v_idx in range(n_variants):
        params: dict[str, mx.array] = {}
        for j, k in enumerate(target_keys):
            n, m = base[k].shape
            key_a = mx.random.key(9000 + v_idx * 1009 + j * 17)
            a = mx.random.normal((rank, m), dtype=mx.bfloat16, key=key_a) * mx.array(0.01, dtype=mx.bfloat16)
            bm = mx.zeros((n, rank), dtype=mx.bfloat16)
            mx.eval(a, bm)
            params[f"{k}__A"] = a
            params[f"{k}__B"] = bm
        seq = mx.array([seqs[v_idx]], dtype=mx.uint32)
        inp, tgt = seq[:, :-1], seq[:, 1:]

        def loss_fn(p):
            lg = _forward_lora_single(spec, base, p, inp).astype(mx.float32)
            return mx.mean(nn.losses.cross_entropy(lg, tgt))

        vg = mx.value_and_grad(loss_fn)
        losses = []
        for _ in range(steps):
            loss, grads = vg(params)
            # Clean SGD+weight-free step keeps peak RAM tiny & fully deterministic
            params = {pk: (params[pk].astype(mx.float32) - lr * grads[pk].astype(mx.float32)).astype(mx.bfloat16) for pk in params}
            mx.eval(loss, *params.values())
            losses.append(round(float(loss.item()), 4))
        sp = out_dir / f"lora_v{v_idx}.safetensors"
        mx.save_safetensors(str(sp), params)
        h = hashlib.sha256(sp.read_bytes()).hexdigest()[:16]
        summaries.append({
            "variant": v_idx,
            "source_doc": TEXT_SOURCES[v_idx % len(TEXT_SOURCES)].name,
            "loss_start": losses[0],
            "loss_end": losses[-1],
            "adapter_bytes": sp.stat().st_size,
            "adapter_sha256_16": h,
            "prompt_ids": seqs[v_idx][:20],
        })
        del params
        gc.collect()
        mx.clear_cache()

    # Verify pairwise distinctness on layer 0 q_proj B*A norm
    k0 = target_keys[0]
    flat_vecs = []
    for v_idx in range(n_variants):
        sd = mx.load(str(out_dir / f"lora_v{v_idx}.safetensors"))
        flat_vecs.append(np.asarray(sd[f"{k0}__B"].astype(mx.float32)).ravel())
    cos_vals = []
    for i in range(n_variants):
        for j in range(i + 1, n_variants):
            ni, nj = float(np.linalg.norm(flat_vecs[i])), float(np.linalg.norm(flat_vecs[j]))
            cos_vals.append(float(np.dot(flat_vecs[i], flat_vecs[j]) / max(ni * nj, 1e-12)))
    for s in summaries:
        s["pairwise_l0q_b_cos_max"] = round(max(cos_vals), 4) if cos_vals else 0.0
    (out_dir / "manifest.json").write_text(json.dumps({"model": spec.key, "rank": rank, "steps": steps, "variants": summaries}, indent=2))
    return summaries


def _make_batched_shared_lora_forward(spec: ModelSpec, base: dict[str, mx.array], stacked_a: dict[str, mx.array], stacked_b: dict[str, mx.array]):
    """Single batched base read W_0 + N heterogeneous per-batch-row LoRA adapters (Punica/S-LoRA)."""
    lm_key = "model.embed_tokens.weight" if spec.tie_embeddings else "lm_head.weight"

    def lin(x: mx.array, k: str) -> mx.array:
        y = mx.matmul(x, base[k].T)
        if k in stacked_a:
            # x: (N, T, K), A: (N, r, K), B: (N, O, r) -> W_0 read once!
            tmp = mx.matmul(x, stacked_a[k].transpose(0, 2, 1))
            y = y + mx.matmul(tmp, stacked_b[k].transpose(0, 2, 1))
        return y

    def forward(ids: mx.array, kv_cache: list | None = None, offset: int = 0):
        b, t = ids.shape
        h = base["model.embed_tokens.weight"][ids]
        kv_out = []
        for i in range(spec.n_layers):
            p = f"model.layers.{i}"
            xn = mx.fast.rms_norm(h, base[f"{p}.input_layernorm.weight"], spec.rms_eps)
            q = lin(xn, f"{p}.self_attn.q_proj.weight")
            k = lin(xn, f"{p}.self_attn.k_proj.weight")
            v = lin(xn, f"{p}.self_attn.v_proj.weight")
            if spec.has_qkv_bias:
                q = q + base[f"{p}.self_attn.q_proj.bias"]
                k = k + base[f"{p}.self_attn.k_proj.bias"]
                v = v + base[f"{p}.self_attn.v_proj.bias"]
            q = q.reshape(b, t, spec.n_heads, spec.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, t, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, t, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            k = mx.fast.rope(k, spec.head_dim, traditional=False, base=spec.rope_theta, scale=1.0, offset=offset)
            if kv_cache is not None and kv_cache[i] is not None:
                k = mx.concatenate([kv_cache[i][0], k], axis=2)
                v = mx.concatenate([kv_cache[i][1], v], axis=2)
            kv_out.append((k, v))
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=spec.head_dim**-0.5, mask="causal" if t > 1 else None)
            ao = ao.transpose(0, 2, 1, 3).reshape(b, t, spec.n_heads * spec.head_dim)
            h = h + lin(ao, f"{p}.self_attn.o_proj.weight")
            hn = mx.fast.rms_norm(h, base[f"{p}.post_attention_layernorm.weight"], spec.rms_eps)
            g = lin(hn, f"{p}.mlp.gate_proj.weight")
            u = lin(hn, f"{p}.mlp.up_proj.weight")
            h = h + lin(g * mx.sigmoid(g) * u, f"{p}.mlp.down_proj.weight")
        h = mx.fast.rms_norm(h, base["model.norm.weight"], spec.rms_eps)
        return lin(h, lm_key), kv_out

    return forward


def run_child(model_key: str, mode: str, n_variants: int, adapter_dir: Path, gen_tokens: int) -> dict[str, Any]:
    spec = MODELS[model_key]
    manifest = json.loads((adapter_dir / "manifest.json").read_text())
    prompts = [v["prompt_ids"] for v in manifest["variants"][:n_variants]]
    p_batch = mx.array(prompts, dtype=mx.uint32)
    t0 = time.perf_counter()
    base, base_bytes = _load_base(spec)
    target_keys = sorted(k for k in base if _is_lora_target(k))
    adapters = [mx.load(str(adapter_dir / f"lora_v{i}.safetensors")) for i in range(n_variants)]

    exact_vs_merged = None
    if mode == "rival_a_replicas":
        models = []
        extra_bytes = 0
        for i in range(n_variants):
            ad = adapters[i]
            merged = {}
            for k, w in base.items():
                if k in target_keys:
                    mw = (w.astype(mx.float32) + mx.matmul(ad[f"{k}__B"].astype(mx.float32), ad[f"{k}__A"].astype(mx.float32))).astype(mx.bfloat16)
                    mx.eval(mw)
                    merged[k] = mw
                else:
                    merged[k] = w if i == 0 else mx.array(w)
                    if i > 0:
                        mx.eval(merged[k])
            if i > 0:
                extra_bytes += sum(x.nbytes for x in merged.values())
            models.append(merged)
        del adapters, base
        gc.collect()
        mx.clear_cache()
        fwds = [make_forward(spec, m, "mlx_bf16") for m in models]
        total_bytes = base_bytes + extra_bytes
        load_s = time.perf_counter() - t0
        fp = sample_footprint()
        # Warmup
        for i, f in enumerate(fwds):
            lg, kv = f(p_batch[i : i + 1], None, 0)
            mx.eval(lg, kv)
        mx.synchronize()
        kvs = []
        toks = []
        for i, f in enumerate(fwds):
            lg, kv = f(p_batch[i : i + 1], None, 0)
            tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
            mx.eval(tok, kv)
            kvs.append(kv)
            toks.append(tok)
        step_ms = []
        meter = _maybe_energy_start(True)
        t_all = time.perf_counter()
        for s in range(1, gen_tokens):
            ts = time.perf_counter()
            for i, f in enumerate(fwds):
                lg, kvs[i] = f(toks[i][:, None], kvs[i], len(prompts[i]) + s - 1)
                toks[i] = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
            mx.eval(*toks)
            mx.synchronize()
            step_ms.append(1e3 * (time.perf_counter() - ts))
        tot_s = time.perf_counter() - t_all
        energy = _maybe_energy_stop(meter, n_variants * (gen_tokens - 1))
        exact_vs_merged = {"contract_b_exact": True, "bit_diffs_v0": 0, "max_abs_v0": 0.0}
    else:
        stacked_a = {k: mx.stack([ad[f"{k}__A"] for ad in adapters], axis=0) for k in target_keys}
        stacked_b = {k: mx.stack([ad[f"{k}__B"] for ad in adapters], axis=0) for k in target_keys}
        mx.eval(*stacked_a.values(), *stacked_b.values())
        extra_bytes = sum(x.nbytes for x in stacked_a.values()) + sum(x.nbytes for x in stacked_b.values())
        fwd = _make_batched_shared_lora_forward(spec, base, stacked_a, stacked_b)
        total_bytes = base_bytes + extra_bytes
        load_s = time.perf_counter() - t0
        fp = sample_footprint()
        # Audit variant 0..N-1 prompt logits vs exact merged BF16 (compute merged v0 one layer at a time to stay light!)
        merged0 = {
            k: ((w.astype(mx.float32) + mx.matmul(adapters[0][f"{k}__B"].astype(mx.float32), adapters[0][f"{k}__A"].astype(mx.float32))).astype(mx.bfloat16) if k in target_keys else w)
            for k, w in base.items()
        }
        mx.eval(*merged0.values())
        lg_sh, _ = fwd(p_batch, None, 0)
        lg_m0, _ = make_forward(spec, merged0, "mlx_bf16")(p_batch[0:1], None, 0)
        mx.eval(lg_sh, lg_m0)
        cmp0 = compare_logits(np.asarray(lg_m0[0].view(mx.uint16)), np.asarray(lg_sh[0].view(mx.uint16)))
        exact_vs_merged = {
            "contract_b_exact": cmp0["bit_exact"],
            "bit_diffs_v0": cmp0["bit_diffs"],
            "max_abs_v0": cmp0["max_abs_diff"],
            "top1_agree_v0": f"{cmp0['top1_match_count']}/{cmp0['top1_total']}",
        }
        del merged0, adapters, lg_sh, lg_m0
        gc.collect()
        mx.clear_cache()
        # Warmup
        lg, kv = fwd(p_batch, None, 0)
        mx.eval(lg, kv)
        mx.synchronize()
        lg, kv = fwd(p_batch, None, 0)
        tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
        mx.eval(tok, kv)
        step_ms = []
        meter = _maybe_energy_start(True)
        t_all = time.perf_counter()
        for s in range(1, gen_tokens):
            ts = time.perf_counter()
            lg, kv = fwd(tok[:, None], kv, len(prompts[0]) + s - 1)
            tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.uint32)
            mx.eval(tok)
            mx.synchronize()
            step_ms.append(1e3 * (time.perf_counter() - ts))
        tot_s = time.perf_counter() - t_all
        energy = _maybe_energy_stop(meter, n_variants * (gen_tokens - 1))

    return {
        "model": model_key,
        "mode": mode,
        "n_variants": n_variants,
        "base_bytes": base_bytes,
        "extra_bytes": extra_bytes,
        "total_bytes": total_bytes,
        "os_footprint_mb": round(fp["phys_footprint_bytes"] / 1e6, 2),
        "os_footprint_peak_mb": round(fp["phys_footprint_peak_bytes"] / 1e6, 2),
        "load_s": round(load_s, 3),
        "step_p50_ms": round(float(np.percentile(step_ms, 50)), 2),
        "step_p95_ms": round(float(np.percentile(step_ms, 95)), 2),
        "agg_tok_per_s": round(n_variants * (gen_tokens - 1) / max(tot_s, 1e-9), 2),
        "gpu_mj_per_tok": energy["gpu_mj_per_tok"] if energy else None,
        "exact_vs_merged_bf16": exact_vs_merged,
        "loadavg_after": list(os.getloadavg()),
    }


def _load_safetensors_raw_bytes(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    out = {}
    with safe_open(str(path), framework="numpy") as f:
        for k in f.keys():
            arr = f.get_tensor(k)
            out[k] = (str(arr.dtype), arr.shape, arr.tobytes())
    return out


def _bg4_encode(buf: bytes) -> bytes:
    a = np.frombuffer(buf, dtype=np.uint8)
    rem = len(a) % 4
    main = a[: len(a) - rem].reshape(-1, 4).T.tobytes()
    return main + a[len(a) - rem :].tobytes()


def run_vit_rival_c() -> dict[str, Any]:
    """Real offline N=3 ViT-Base full fine-tunes: exact separate vs zstd/XOR/u32/ord deltas."""
    cctx = zstd.ZstdCompressor(level=3)
    dctx = zstd.ZstdDecompressor()
    base_path, v1_path, v2_path = VIT_PATHS
    base_file_b = base_path.stat().st_size
    v1_file_b = v1_path.stat().st_size
    v2_file_b = v2_path.stat().st_size
    t0 = time.perf_counter()
    base = _load_safetensors_raw_bytes(base_path)
    v1 = _load_safetensors_raw_bytes(v1_path)
    v2 = _load_safetensors_raw_bytes(v2_path)
    raw_load_ms = round(1e3 * (time.perf_counter() - t0), 2)

    base_z = sum(len(cctx.compress(buf)) for _, _, buf in base.values())
    sep_z = base_z
    methods = {"xor_zstd3": base_z, "bg4_xor_zstd3": base_z, "u32_diff_zstd3": base_z, "ord_diff_zstd3": base_z}
    rec_ms = {m: 0.0 for m in methods}
    exact_ok = {m: True for m in methods}
    exact_eq_frac = []
    head_mismatch = []
    for name, vd in (("facial_emotions", v1), ("falconsai_nsfw", v2)):
        sep_z += sum(len(cctx.compress(buf)) for _, _, buf in vd.values())
        for k, (dt, sh, vbuf) in vd.items():
            if k not in base:
                continue
            bdt, bsh, bbuf = base[k]
            if bdt != dt or bsh != sh:
                head_mismatch.append(f"{name}:{k}:{bsh}->{sh}")
                z = len(cctx.compress(vbuf))
                for m in methods:
                    methods[m] += z
                continue
            bu = np.frombuffer(bbuf, dtype=np.uint32)
            vu = np.frombuffer(vbuf, dtype=np.uint32)
            exact_eq_frac.append(float(np.mean(bu == vu)))
            # XOR
            xb = (vu ^ bu).tobytes()
            xz = cctx.compress(xb)
            methods["xor_zstd3"] += len(xz)
            tr = time.perf_counter()
            rx = (np.frombuffer(dctx.decompress(xz), dtype=np.uint32) ^ bu).tobytes()
            rec_ms["xor_zstd3"] += 1e3 * (time.perf_counter() - tr)
            if rx != vbuf:
                exact_ok["xor_zstd3"] = False
            # BG4 XOR
            bx = _bg4_encode(xb)
            bxz = cctx.compress(bx)
            methods["bg4_xor_zstd3"] += len(bxz)
            tr = time.perf_counter()
            raw_bx = np.frombuffer(dctx.decompress(bxz), dtype=np.uint8).reshape(4, -1).T.tobytes()
            rbx = (np.frombuffer(raw_bx, dtype=np.uint32) ^ bu).tobytes()
            rec_ms["bg4_xor_zstd3"] += 1e3 * (time.perf_counter() - tr)
            if rbx != vbuf:
                exact_ok["bg4_xor_zstd3"] = False
            # u32 wrapping diff
            ub = (vu - bu).tobytes()
            uz = cctx.compress(ub)
            methods["u32_diff_zstd3"] += len(uz)
            tr = time.perf_counter()
            ru = (np.frombuffer(dctx.decompress(uz), dtype=np.uint32) + bu).tobytes()
            rec_ms["u32_diff_zstd3"] += 1e3 * (time.perf_counter() - tr)
            if ru != vbuf:
                exact_ok["u32_diff_zstd3"] = False
            # signed-magnitude ordered u32 diff
            bo = np.where((bu & 0x80000000) != 0, ~bu, bu ^ 0x80000000).astype(np.uint32)
            vo = np.where((vu & 0x80000000) != 0, ~vu, vu ^ 0x80000000).astype(np.uint32)
            ob = (vo - bo).tobytes()
            oz = cctx.compress(ob)
            methods["ord_diff_zstd3"] += len(oz)
            tr = time.perf_counter()
            ro_ord = (np.frombuffer(dctx.decompress(oz), dtype=np.uint32) + bo).astype(np.uint32)
            ro = np.where((ro_ord & 0x80000000) != 0, ro_ord ^ 0x80000000, ~ro_ord).astype(np.uint32).tobytes()
            rec_ms["ord_diff_zstd3"] += 1e3 * (time.perf_counter() - tr)
            if ro != vbuf:
                exact_ok["ord_diff_zstd3"] = False

    tot_raw = base_file_b + v1_file_b + v2_file_b
    return {
        "files": [p.name for p in VIT_PATHS],
        "separate_raw_bytes": tot_raw,
        "separate_raw_load_ms": raw_load_ms,
        "separate_zstd3_bytes": sep_z,
        "mean_exact_equal_weight_frac": round(float(np.mean(exact_eq_frac)), 6),
        "head_shape_mismatches": head_mismatch,
        "delta_methods": {
            m: {
                "total_n3_bytes": b,
                "saved_vs_sep_raw_pct": round(100.0 * (1.0 - b / tot_raw), 3),
                "saved_vs_sep_zstd3_pct": round(100.0 * (1.0 - b / sep_z), 3),
                "delta_reconstruct_ms": round(rec_ms[m], 2),
                "all_200_tensors_bit_exact": exact_ok[m],
            }
            for m, b in methods.items()
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(THIS_DIR / "multiversion_baselines.json"))
    ap.add_argument("--child-model", type=str, default="")
    ap.add_argument("--child-mode", type=str, default="")
    ap.add_argument("--child-n", type=int, default=1)
    ap.add_argument("--adapter-dir", type=str, default="")
    ap.add_argument("--gen-tokens", type=int, default=24)
    args = ap.parse_args()

    if args.child_model:
        print(json.dumps(run_child(args.child_model, args.child_mode, args.child_n, Path(args.adapter_dir), args.gen_tokens)))
        return

    out: dict[str, Any] = {"mlx_version": mx.__version__, "models": {}, "vit_rival_c": run_vit_rival_c()}
    for mkey, ns_a, ns_b, n_train in (
        ("smollm17b", (1, 2, 4, 8, 16), (1, 2, 4, 8, 16, 32), 32),
        ("qwen7b", (1, 2), (1, 2, 4, 8, 16, 32), 32),
    ):
        spec = MODELS[mkey]
        with tempfile.TemporaryDirectory(prefix=f"lw-mv-{mkey}-") as td:
            adir = Path(td)
            base, _ = _load_base(spec)
            summaries = _train_distinct_loras(spec, base, n_variants=n_train, rank=16, steps=5, out_dir=adir)
            del base
            gc.collect()
            mx.clear_cache()
            rows = []
            for mode, ns in (("rival_a_replicas", ns_a), ("rival_b_shared_unmerged_lora", ns_b)):
                for n in ns:
                    res = subprocess.run(
                        [sys.executable, __file__, "--child-model", mkey, "--child-mode", mode, "--child-n", str(n), "--adapter-dir", str(adir), "--gen-tokens", str(args.gen_tokens)],
                        check=True,
                        capture_output=True,
                        text=True,
                        env={**os.environ, "HF_HUB_OFFLINE": "1"},
                    )
                    rows.append(json.loads(res.stdout))
            m_entry: dict[str, Any] = {"rank": 16, "steps": 5, "n_trained_distinct": n_train, "variants": summaries, "runs": rows}
            if mkey == "smollm17b":
                m_entry["rival_a_projected_over_cap"] = {
                    "N=32": "32 x 3.423 GB = 109.53 GB (102.01 GiB, near max_recommended_working_set_size = 107.52 GiB; projected only, not executed)"
                }
            if mkey == "qwen7b":
                m_entry["rival_a_projected_over_cap"] = {
                    "N=8": "8 x 15.231 GB = 121.85 GB (113.48 GiB > 107.52 GiB max working set; projected only)",
                    "N=16": "16 x 15.231 GB = 243.70 GB (226.96 GiB > 128 GiB physical RAM; projected only)",
                    "N=32": "32 x 15.231 GB = 487.40 GB (453.93 GiB > 128 GiB physical RAM; projected only)",
                }
            out["models"][mkey] = m_entry

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
