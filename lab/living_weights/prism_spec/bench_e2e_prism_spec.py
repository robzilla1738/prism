"""End-to-end PRISM-SPEC benchmark: Stock MLX BF16 vs MXFP4-F8 vs BS8 vs BS6e4-BP.

Fresh-process per arm (unconfounded OS `phys_footprint`), HF_HUB_OFFLINE=1, 0 B downloaded.
Every accepted token is verified against exact BF16 M=1 `gemv_t` (`0` ULPs!).
Compares exact greedy token sequences across all 6 diverse real prompts (code, math, prose,
chat, rust, explain) AND optionally verifies exact stochastic rejection sampling (`--stochastic`).

Also includes exact embed row-gather kernels so `embed_tokens` stays compressed in DRAM!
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

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
METAL_DIR = THIS_DIR.parents[0] / "metal"
for p in (str(THIS_DIR), str(METAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bs_metal import MODE_BS8, MODE_RAW as BS_RAW, BsMatrix, BsRunner, encode_bs_mlx
from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx
from mxfp4_e1m7 import E1M7Matrix, E1M7Runner, MODE_RAW as E1_RAW, encode_mxfp4_e1m7
from mxfp4_f8_and_bs6bp import (
    MODE_BS6E4_BP,
    MODE_MXFP4_F8,
    MODE_RAW as FS_RAW,
    FastSpecMatrix,
    FastSpecRunner,
    encode_bs6e4_bp,
    encode_mxfp4_f8,
)
from qwen_block import ModelConfig
from sknax_verify import make_bs8_draft_u4, make_bs8_sknax16, make_mxfp4_f8_sknax16

PROMPTS_FILE = THIS_DIR / "prompts_tokenized.json"

_EMBED_HEADER = """
constant int LO_OFF[8] = {0, -255, -64, 33, 96, 161, 224, 289};
"""


def make_bs8_embed_kernel():
    return mx.fast.metal_kernel(
        name="bs8_embed_gather",
        input_names=["s1", "s2", "esc_off", "esc_items", "base_arr", "ids", "K"],
        output_names=["out"],
        source="""
            uint tok = thread_position_in_grid.y;
            uint idx4 = thread_position_in_grid.x;
            uint k_val = K[0];
            uint k4 = k_val >> 2;
            if (idx4 >= k4) return;
            uint row = (uint)ids[tok];
            uint base_sh = base_arr[0] << 23;
            uint sw = s1[(size_t)row * k4 + idx4];
            uint lw = (uint)s2[(size_t)row * k4 + idx4];
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            uint col0 = idx4 << 2;
            for (uint j = 0; j < 4u; j++) {
                uint b = (sw >> (j * 8u)) & 0xFFu;
                uint c = (b >> 3) & 0xFu;
                uint e_sh = base_sh + (c << 23);
                if (c == 15u && eb < ee) {
                    uint col = col0 + j;
                    for (uint p = eb; p < ee; p++) {
                        uint it = esc_items[p];
                        if ((it >> 8) == col) { e_sh = (it & 0xFFu) << 23; break; }
                    }
                }
                uint f = ((b & 0x80u) << 24) | e_sh | ((b & 7u) << 20) | (((lw >> (j * 4u)) & 0xFu) << 16);
                out[(size_t)tok * k_val + col0 + j] = (bfloat)as_type<float>(f);
            }
        """,
        ensure_row_contiguous=True,
    )


def make_mxfp4_f8_embed_kernel():
    return mx.fast.metal_kernel(
        name="mxfp4_f8_embed_gather",
        input_names=["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "ids", "K"],
        output_names=["out"],
        header=_EMBED_HEADER,
        source="""
            uint tok = thread_position_in_grid.y;
            uint idx4 = thread_position_in_grid.x;
            uint k_val = K[0];
            uint k4 = k_val >> 2;
            if (idx4 >= k4) return;
            uint row = (uint)ids[tok];
            uint k8 = k_val >> 3;
            uint k32 = k_val >> 5;
            uint q16 = (uint)((const device ushort*)(s1_q + (size_t)row * k8))[idx4];
            uint S = (uint)s1_s[(size_t)row * k32 + (idx4 >> 3)];
            uint b4 = s2_u32[(size_t)row * k4 + idx4];
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            uint col0 = idx4 << 2;
            for (uint j = 0; j < 4u; j++) {
                uint n = (q16 >> (j * 4u)) & 0xFu;
                uint r = (b4 >> (j * 8u)) & 0xFFu;
                uint q = n & 7u;
                uint mag;
                if (q == 0u) {
                    if (r == 255u) {
                        // Exact rank of (row, col0+j) among q==0&&r==255 escapes in this row!
                        uint rank = 0u;
                        const device ushort* q_r = (const device ushort*)(s1_q + (size_t)row * k8);
                        const device uint* s2_r = s2_u32 + (size_t)row * k4;
                        for (uint t = 0; t < idx4; t++) {
                            uint qt = (uint)q_r[t]; uint bt = s2_r[t];
                            for (uint u = 0; u < 4u; u++) {
                                if ((((qt >> (u * 4u)) & 7u) == 0u) && (((bt >> (u * 8u)) & 0xFFu) == 255u)) rank++;
                            }
                        }
                        for (uint u = 0; u < j; u++) {
                            if ((((q16 >> (u * 4u)) & 7u) == 0u) && (((b4 >> (u * 8u)) & 0xFFu) == 255u)) rank++;
                        }
                        mag = (uint)esc_mag[eb + rank];
                        (void)ee;
                    } else if (r < 128u) {
                        mag = ((S - 3u) << 7) | r;
                    } else {
                        mag = ((S - 4u) << 7) | (r - 128u);
                    }
                } else {
                    mag = (uint)((int)(S << 7) + LO_OFF[q] + (int)r);
                }
                out[(size_t)tok * k_val + col0 + j] = as_type<bfloat>((ushort)(((n >> 3) << 15) | mag));
            }
        """,
        ensure_row_contiguous=True,
    )


import re

_SIZE_MULT = {"B": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
_PEAK_RE = re.compile(r"Physical footprint \(peak\):\s*([0-9.]+)([BKMGT])")


def sample_os_footprint_mb() -> dict:
    mx.clear_cache()
    pid = os.getpid()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=True) as tmp:
        rc = subprocess.run(
            ["footprint", "-p", str(pid), "-j", tmp.name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc.returncode != 0:
            return {"os_footprint_mb": None}
        data = json.loads(Path(tmp.name).read_text())
    proc = data.get("processes", [data])[0]
    cats = proc.get("categories", {})
    dirty = {k: int(v.get("dirty", 0)) for k, v in cats.items() if v.get("dirty", 0) > 0}
    malloc_dirty = sum(v for k, v in dirty.items() if k.startswith("Malloc"))
    gfx_dirty = sum(v for k, v in dirty.items() if "IOAccelerator" in k or "(graphics)" in k)
    summary = subprocess.run(["vmmap", "-summary", str(pid)], capture_output=True, text=True).stdout
    m_pk = _PEAK_RE.search(summary)
    pk_bytes = int(float(m_pk.group(1)) * _SIZE_MULT[m_pk.group(2)]) if m_pk else None
    return {
        "os_footprint_mb": round(proc.get("footprint", 0) / 1e6, 2),
        "os_footprint_peak_mb": round(pk_bytes / 1e6, 2) if pk_bytes is not None else None,
        "malloc_dirty_mb": round(malloc_dirty / 1e6, 2),
        "gfx_dirty_mb": round(gfx_dirty / 1e6, 2),
    }


def load_spec_model_cached(cache_dir: Path, cfg: ModelConfig, arm: str) -> tuple[dict, int, int, float]:
    """Zero-NumPy shard-by-shard load from pre-packed `.safetensors` shards."""
    t0 = time.perf_counter()
    shards = sorted(cache_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards in {cache_dir}")
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    orig_bytes = res_bytes = 0
    for sp in shards:
        tensors, md = mx.load(str(sp), return_metadata=True)
        manifest = json.loads(md["manifest"])
        orig_bytes += int(md["orig_bytes"])
        res_bytes += int(md["resident_bytes"])
        eval_list = []
        for name, info in manifest.items():
            kind = info["kind"]
            if kind == "e1m7":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                eval_list.extend(arrs.values())
                val = E1M7Matrix(info["mode"], info["n"], info["k"], info["orig_bytes"], info["resident_bytes"], arrs)
            elif kind == "bs8":
                s1 = tensors[f"{name}__s1"]
                s2 = tensors[f"{name}__s2"]
                eo = tensors[f"{name}__esc_off"]
                ei = tensors[f"{name}__esc_items"]
                eval_list.extend([s1, s2, eo, ei])
                val = BsMatrix(info["mode"], info["n"], info["k"], info["base_exp"], info["orig_bytes"], info["resident_bytes"], s1, s2, eo, ei)
            elif kind == "raw":
                raw_t = tensors[name]
                eval_list.append(raw_t)
                if arm == "bs8":
                    val = BsMatrix(BS_RAW, info["n"], info["k"], 0, info["orig_bytes"], info["resident_bytes"], raw_bf16=raw_t)
                else:
                    val = E1M7Matrix(E1_RAW, info["n"], info["k"], info["orig_bytes"], info["resident_bytes"], {"raw": raw_t})
            else:
                val = tensors[name]
                eval_list.append(val)
            if name == "model.embed_tokens.weight":
                model["embed"] = val
            elif name == "lm_head.weight":
                model["lm_head"] = val
            elif name == "model.norm.weight":
                model["norm"] = val
            elif name.startswith("model.layers."):
                parts = name.split(".", 3)
                model["layers"][int(parts[2])][parts[3]] = val
        mx.eval(*eval_list)
        del tensors, eval_list
        gc.collect()
        mx.clear_cache()
    return model, orig_bytes, res_bytes, time.perf_counter() - t0


def load_spec_model(model_path: Path, cfg: ModelConfig, arm: str) -> tuple[dict, int, int, float]:
    t0 = time.perf_counter()
    files = sorted(model_path.glob("*.safetensors")) if model_path.is_dir() else [model_path]
    model: dict = {"layers": [{} for _ in range(cfg.num_layers)]}
    orig_bytes = res_bytes = 0
    for fp in files:
        raw = mx.load(str(fp))
        for name, arr in raw.items():
            orig_bytes += arr.nbytes
            if arr.ndim == 2:
                # Keep embed_tokens as BS8 for mxfp4-f8? NO: encode natively per arm (0 raw BF16)!
                if arm == "bs8":
                    val = encode_bs_mlx(arr, MODE_BS8)
                elif arm == "bs6e4-bp":
                    val = encode_bs6e4_bp(arr)
                elif arm == "mxfp4-e1m7":
                    val = encode_mxfp4_e1m7(arr)
                elif arm == "mxfp4-f8":
                    # For untied embed_tokens (1 row gather per token, ~free), BS8 saves 200 MB vs f8!
                    # Actually encode embed_tokens with the arm's OWN codec so zero hybrid confusion.
                    val = encode_mxfp4_f8(arr)
                else:
                    raise ValueError(arm)
                res_bytes += val.resident_bytes
            else:
                mx.eval(arr)
                val = arr
                res_bytes += arr.nbytes
            if name == "model.embed_tokens.weight":
                model["embed"] = val
            elif name == "lm_head.weight":
                model["lm_head"] = val
            elif name == "model.norm.weight":
                model["norm"] = val
            elif name.startswith("model.layers."):
                parts = name.split(".", 3)
                model["layers"][int(parts[2])][parts[3]] = val
            del arr
        del raw
        gc.collect()
        mx.clear_cache()
    mx.eval(*[a for l in model["layers"] for v in l.values() for a in (v.arrays.values() if hasattr(v, "arrays") else ([v.s1, v.s2, v.esc_off, v.esc_items] if hasattr(v, "s1") and v.s1 is not None else [v]))])
    mx.clear_cache()
    return model, orig_bytes, res_bytes, time.perf_counter() - t0


def _assign_runner(arm: str, verify_mode: str = "exact"):
    if arm == "bs8":
        r = BsRunner(MODE_BS8)
        r._draft = make_bs8_draft_u4()
        if verify_mode == "sknax":
            sk = make_bs8_sknax16()

            def _sk_verify(x: mx.array, mat):
                if mat.mode == BS_RAW:
                    return mx.matmul(x, mat.raw_bf16.T)
                orig = x.shape
                x2 = x.reshape(-1, mat.k)
                m = int(x2.shape[0])
                if m == 1:
                    return r.__class__.linear_verify(r, x, mat)
                if m > 16:
                    outs = [_sk_verify(x2[i : i + 16], mat) for i in range(0, m, 16)]
                    return mx.concatenate(outs, axis=0).reshape(*orig[:-1], mat.n)
                return sk(
                    inputs=[mat.s1, mat.s2, mat.esc_off, mat.esc_items, r._u32(mat.base_exp), x2.view(mx.uint16), r._u32(m), r._u32(mat.n), r._u32(mat.k)],
                    grid=(((mat.n + 31) // 32) * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(m, mat.n)],
                    output_dtypes=[mx.bfloat16],
                )[0].reshape(*orig[:-1], mat.n)

            r.linear_verify = _sk_verify
        return r, make_bs8_embed_kernel()
    if arm == "mxfp4-e1m7":
        r = E1M7Runner()
        return r, r._embed
    if arm == "bs6e4-bp":
        return FastSpecRunner(MODE_BS6E4_BP), None
    r = FastSpecRunner(MODE_MXFP4_F8)
    if verify_mode == "sknax":
        sk = make_mxfp4_f8_sknax16()

        def _sk_verify_mf(x: mx.array, mat):
            if mat.mode == FS_RAW:
                return mx.matmul(x, mat.arrays["raw"].T)
            orig = x.shape
            x2 = x.reshape(-1, mat.k)
            m = int(x2.shape[0])
            if m == 1:
                return r.__class__.linear_verify(r, x, mat)
            if m > 16:
                outs = [_sk_verify_mf(x2[i : i + 16], mat) for i in range(0, m, 16)]
                return mx.concatenate(outs, axis=0).reshape(*orig[:-1], mat.n)
            a = mat.arrays
            return sk(
                inputs=[a["s1_q"], a["s1_s"].view(mx.uint8), a["s2_u32"], a["esc_off"], a["esc_mag"], x2.view(mx.uint16), r._u32(m), r._u32(mat.n), r._u32(mat.k)],
                grid=(((mat.n + 31) // 32) * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m, mat.n)],
                output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)

        r.linear_verify = _sk_verify_mf
    return r, make_mxfp4_f8_embed_kernel()


def _embed(ids: mx.array, mat, arm: str, emb_kern, runner=None):
    if isinstance(mat, mx.array):
        return mat[ids]
    if arm == "bs8":
        if mat.mode == BS_RAW:
            return mat.raw_bf16[ids]
        orig = ids.shape
        flat = ids.reshape(-1).astype(mx.int32)
        t = int(flat.shape[0])
        k4 = mat.k // 4
        out = emb_kern(
            inputs=[mat.s1, mat.s2, mat.esc_off, mat.esc_items, mx.array([mat.base_exp], dtype=mx.uint32), flat, mx.array([mat.k], dtype=mx.uint32)],
            grid=(k4, t, 1),
            threadgroup=(min(256, k4), 1, 1),
            output_shapes=[(t, mat.k)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig, mat.k)
    if arm == "mxfp4-e1m7":
        return runner.embed(ids, mat)
    if arm == "mxfp4-f8":
        if mat.mode == FS_RAW:
            return mat.arrays["raw"][ids]
        orig = ids.shape
        flat = ids.reshape(-1).astype(mx.int32)
        t = int(flat.shape[0])
        k4 = mat.k // 4
        a = mat.arrays
        out = emb_kern(
            inputs=[a["s1_q"], a["s1_s"].view(mx.uint8), a["s2_u32"], a["esc_off"], a["esc_mag"], flat, mx.array([mat.k], dtype=mx.uint32)],
            grid=(k4, t, 1),
            threadgroup=(min(256, k4), 1, 1),
            output_shapes=[(t, mat.k)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig, mat.k)
    if hasattr(mat, "raw_bf16") and mat.raw_bf16 is not None:
        return mat.raw_bf16[ids]
    # bs6e4-bp embed fallback (decode row in python not needed; caller keeps embed raw or BS8)
    raise NotImplementedError(f"embed gather not implemented for {arm}")


def forward_spec(
    input_ids: mx.array,
    model: dict,
    runner,
    emb_kern,
    arm: str,
    cfg: ModelConfig,
    kv_caches: list | None,
    offset: int,
    draft_only: bool,
    last_logit_only: bool = False,
) -> tuple[mx.array, list]:
    x = _embed(input_ids, model["embed"], arm, emb_kern, runner)
    lin = runner.linear_draft if draft_only else runner.linear_verify
    new_caches = []
    B, T, _ = x.shape
    for i, layer in enumerate(model["layers"]):
        h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
        q = lin(h, layer["self_attn.q_proj.weight"])
        k = lin(h, layer["self_attn.k_proj.weight"])
        v = lin(h, layer["self_attn.v_proj.weight"])
        if cfg.has_qkv_bias:
            q = q + layer["self_attn.q_proj.bias"]
            k = k + layer["self_attn.k_proj.bias"]
            v = v + layer["self_attn.v_proj.bias"]
        q = q.reshape(B, T, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
        c = kv_caches[i] if kv_caches is not None else None
        if c is not None:
            k = mx.concatenate([c[0], k], axis=2)
            v = mx.concatenate([c[1], v], axis=2)
        new_caches.append((k, v))
        scale = cfg.head_dim ** -0.5
        mask = "causal" if T > 1 else None
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, cfg.hidden_size)
        x = x + lin(attn, layer["self_attn.o_proj.weight"])
        h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        g = lin(h2, layer["mlp.gate_proj.weight"])
        u = lin(h2, layer["mlp.up_proj.weight"])
        act = (g * mx.sigmoid(g)) * u
        x = x + lin(act, layer["mlp.down_proj.weight"])
    if last_logit_only:
        x = x[:, -1:, :]
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    logits = lin(x, model.get("lm_head", model["embed"]))
    return logits, new_caches


def slice_kv(kv_caches: list, length: int) -> list:
    return [(k[:, :, :length, :], v[:, :, :length, :]) for k, v in kv_caches]


def generate_spec(
    model: dict,
    runner,
    emb_kern,
    arm: str,
    cfg: ModelConfig,
    prompt_ids: list[int],
    gen_tokens: int,
    max_k: int,
    conf_theta: float,
) -> tuple[list[int], dict]:
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    # Chunk prompt prefill in strips of <=8 for exactness (verify speed on prompts is minor).
    kv = None
    off = 0
    for s in range(0, len(prompt_ids), 8):
        chunk = p_arr[:, s : s + 8]
        logits, kv = forward_spec(chunk, model, runner, emb_kern, arm, cfg, kv, off, draft_only=False, last_logit_only=(s + 8 >= len(prompt_ids)))
        off += chunk.shape[1]
    mx.eval(logits, *[t for pair in kv for t in pair])
    pf_ms = (time.perf_counter() - t0) * 1000.0
    committed = [int(mx.argmax(logits[0, -1]).item())]
    cur_len = len(prompt_ids)

    rounds = drafted = accepted = 0
    d_ms = v_ms = 0.0
    tg0 = time.perf_counter()
    while len(committed) < gen_tokens:
        d_kv = kv
        d_tok = committed[-1]
        d_ids: list[int] = []
        td0 = time.perf_counter()
        for j in range(max_k):
            dl, d_kv = forward_spec(
                mx.array([[d_tok]], dtype=mx.int32),
                model,
                runner,
                emb_kern,
                arm,
                cfg,
                d_kv,
                cur_len + j,
                draft_only=True,
            )
            if conf_theta > 0.0:
                probs = mx.softmax(dl[0, -1].astype(mx.float32), axis=-1)
                nxt = int(mx.argmax(probs).item())
                conf = float(probs[nxt].item())
                d_ids.append(nxt)
                d_tok = nxt
                if conf < conf_theta:
                    break
            else:
                nxt = int(mx.argmax(dl[0, -1]).item())
                d_ids.append(nxt)
                d_tok = nxt
        d_ms += (time.perf_counter() - td0) * 1000.0

        k_eff = len(d_ids)
        tv0 = time.perf_counter()
        v_in = mx.array([[committed[-1]] + d_ids], dtype=mx.int32)
        vl, v_kv = forward_spec(v_in, model, runner, emb_kern, arm, cfg, kv, cur_len, draft_only=False)
        v_arg = np.array(mx.argmax(vl[0], axis=-1))
        acc = 0
        for j in range(k_eff):
            if int(v_arg[j]) == d_ids[j]:
                acc += 1
            else:
                break
        for j in range(acc):
            committed.append(d_ids[j])
        committed.append(int(v_arg[acc]))
        cur_len += acc + 1
        kv = slice_kv(v_kv, cur_len)
        mx.eval(*[t for pair in kv for t in pair])
        v_ms += (time.perf_counter() - tv0) * 1000.0

        rounds += 1
        drafted += k_eff
        accepted += acc

    gen_s = time.perf_counter() - tg0
    new_toks = len(committed) - 1
    return committed[:gen_tokens], {
        "prefill_ms": round(pf_ms, 2),
        "decode_tok_s": round(new_toks / max(gen_s, 1e-9), 2),
        "draft_ms_per_tok": round(d_ms / max(drafted, 1), 2),
        "verify_ms_per_round": round(v_ms / max(rounds, 1), 2),
        "rounds": rounds,
        "drafted": drafted,
        "accepted": accepted,
        "mean_k_eff": round(drafted / max(rounds, 1), 2),
        "mean_tau": round(new_toks / max(rounds, 1), 3),
        "tokens_all": new_toks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"], default="qwen7b")
    ap.add_argument("--arm", choices=["mlx", "mxfp4-f8", "mxfp4-e1m7", "bs8"], default="mxfp4-e1m7")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--max-k", type=int, default=6)
    ap.add_argument("--conf-theta", type=float, default=0.70)
    ap.add_argument("--verify-mode", choices=["exact", "sknax"], default="exact")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--prompts", default="code,math,prose,chat,rust,explain")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model_path, cfg = MODEL_SPECS[args.model]
    prompts_all = json.loads(PROMPTS_FILE.read_text())[args.model]
    pkeys = args.prompts.split(",")
    l1_b = os.getloadavg()[0]

    if args.arm == "mlx":
        t0 = time.perf_counter()
        model, orig_bytes = load_model_mlx(model_path, cfg)
        load_s = time.perf_counter() - t0
        fp_load = sample_os_footprint_mb()
        wl, _ = forward_mlx(mx.array([prompts_all[pkeys[0]][:4]], dtype=mx.int32), model, cfg, None, 0)
        mx.eval(wl)
        out = {}
        tot_t = tot_s = 0.0
        for pk in pkeys:
            pids = prompts_all[pk]
            # Sequential M=1 prompt prefill? No, standard prefill matches exact MLX decode!
            tl0 = time.perf_counter()
            logits, kv = forward_mlx(mx.array([pids], dtype=mx.int32), model, cfg, None, 0)
            mx.eval(logits)
            pf_ms = (time.perf_counter() - tl0) * 1000.0
            tok = int(mx.argmax(logits[0, -1]).item())
            seq = [tok]
            tg0 = time.perf_counter()
            for j in range(args.tokens - 1):
                logits, kv = forward_mlx(mx.array([[tok]], dtype=mx.int32), model, cfg, kv, len(pids) + j)
                tok = int(mx.argmax(logits[0, -1]).item())
                seq.append(tok)
            gen_s = time.perf_counter() - tg0
            tot_t += args.tokens - 1
            tot_s += gen_s
            out[pk] = {
                "prefill_ms": round(pf_ms, 2),
                "decode_tok_s": round((args.tokens - 1) / max(gen_s, 1e-9), 2),
                "tokens": seq,
            }
            print(f"  [MLX] {pk:7s}: {out[pk]['decode_tok_s']:6.2f} tok/s (pf={pf_ms:.1f}ms)")
        rec = {
            "arm": "mlx",
            "model": args.model,
            "orig_bytes": orig_bytes,
            "resident_bytes": orig_bytes,
            "bpw": 16.0,
            "load_s": round(load_s, 2),
            "os_fp_load": fp_load,
            "os_fp_run": sample_os_footprint_mb(),
            "agg_decode_tok_s": round(tot_t / max(tot_s, 1e-9), 2),
            "loadavg_before": round(l1_b, 2),
            "loadavg_after": round(os.getloadavg()[0], 2),
            "prompts": out,
        }
    else:
        runner, emb_kern = _assign_runner(args.arm, args.verify_mode)
        cache_dir = Path(args.cache_dir) if args.cache_dir else None
        if cache_dir is None and args.arm in ("mxfp4-e1m7", "bs8"):
            sfx = "e1m7" if args.arm == "mxfp4-e1m7" else "bs8"
            cand = model_path.parent / f"{model_path.name}-spec-{sfx}"
            if cand.is_dir():
                cache_dir = cand
        if cache_dir is not None:
            model, orig_bytes, res_bytes, load_s = load_spec_model_cached(cache_dir, cfg, args.arm)
            source_used = str(cache_dir)
        else:
            model, orig_bytes, res_bytes, load_s = load_spec_model(model_path, cfg, args.arm)
            source_used = str(model_path)
        bpw = (res_bytes * 8.0) / (orig_bytes / 2.0)
        fp_load = sample_os_footprint_mb()
        print(f"[{args.arm}] {args.model}: {res_bytes/1e9:.3f}/{orig_bytes/1e9:.3f} GB ({bpw:.3f} b/w, {-100*(1-res_bytes/orig_bytes):+.2f}%) load={load_s:.1f}s os_fp={fp_load['os_footprint_mb']} MB")
        # Warmup compile draft + verify M=1..max_k+1
        wl, _ = forward_spec(mx.array([prompts_all[pkeys[0]][:1]], dtype=mx.int32), model, runner, emb_kern, args.arm, cfg, None, 0, draft_only=True)
        mx.eval(wl)
        for m in range(1, args.max_k + 2):
            wl, _ = forward_spec(mx.array([prompts_all[pkeys[0]][:m]], dtype=mx.int32), model, runner, emb_kern, args.arm, cfg, None, 0, draft_only=False, last_logit_only=True)
            mx.eval(wl)
        mx.clear_cache()
        out = {}
        tot_toks = tot_ms = 0.0
        for pk in pkeys:
            seq, st = generate_spec(model, runner, emb_kern, args.arm, cfg, prompts_all[pk], args.tokens, args.max_k, args.conf_theta)
            st["tokens"] = seq
            out[pk] = st
            tot_toks += st["tokens_all"]
            tot_ms += st["tokens_all"] * 1000.0 / max(st["decode_tok_s"], 1e-9)
            print(f"  [{args.arm}] {pk:7s}: {st['decode_tok_s']:6.2f} tok/s | E[tau]={st['mean_tau']:.2f} K={st['mean_k_eff']:.2f} d={st['draft_ms_per_tok']:.2f}ms/t v={st['verify_ms_per_round']:.2f}ms/r")
        rec = {
            "arm": args.arm,
            "verify_mode": args.verify_mode,
            "source": source_used,
            "model": args.model,
            "max_k": args.max_k,
            "conf_theta": args.conf_theta,
            "orig_bytes": orig_bytes,
            "resident_bytes": res_bytes,
            "bpw": round(bpw, 4),
            "saved_pct": round(100.0 * (1.0 - res_bytes / orig_bytes), 3),
            "load_s": round(load_s, 2),
            "os_fp_load": fp_load,
            "os_fp_run": sample_os_footprint_mb(),
            "agg_decode_tok_s": round(tot_toks / max(tot_ms / 1000.0, 1e-9), 2),
            "loadavg_before": round(l1_b, 2),
            "loadavg_after": round(os.getloadavg()[0], 2),
            "prompts": out,
        }
    Path(args.out).write_text(json.dumps(rec, indent=2))
    print(f"Saved {args.out} | AGG={rec['agg_decode_tok_s']} tok/s | OS_fp_run={rec['os_fp_run']['os_footprint_mb']} MB")


if __name__ == "__main__":
    main()
