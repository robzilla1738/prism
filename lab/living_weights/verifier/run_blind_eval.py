#!/usr/bin/env python3
"""Single-shot frozen blind evaluation on unseen Slot A & Slot B (HF_HUB_OFFLINE=1)."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np

VERIFIER_DIR = Path(__file__).resolve().parent
LAB_DIR = VERIFIER_DIR.parent
METAL_DIR = LAB_DIR / "metal"
RUST_STREAM_DIR = LAB_DIR / "rust_stream"
SPEC_DIR = LAB_DIR / "prism_spec"
BOUNDS_DIR = LAB_DIR / "bounds"
REPO_ROOT = LAB_DIR.parents[1]
BLIND_ROOT = REPO_ROOT / "target/lw-blind"
PLW_CLI = REPO_ROOT / "target/lw-rust/release/plw-cli"
OUT_DIR = VERIFIER_DIR / "paired_results"

for _p in (VERIFIER_DIR, METAL_DIR, RUST_STREAM_DIR, SPEC_DIR, BOUNDS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_paired_bench import _summary_stats, bootstrap_paired_ratio_ci, check_environment_clean  # noqa: E402

PROMPTS_6 = ("code", "math", "prose", "chat", "rust", "explain")
CAP_BYTES = int(12.5 * (1024**3))

# Recorded locally here for post-evaluation unsealing only (never printed before eval completes).
SEALED_META = {
    "slot_a": {
        "repo": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "commit": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        "license": "apache-2.0",
        "architecture": "LlamaForCausalLM (22L, h=2048, ffn=5632, 32H/4KV, hd=64, vocab=32000, untied, BF16)",
    },
    "slot_b": {
        "repo": "microsoft/Phi-4-mini-instruct",
        "commit": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "license": "mit",
        "architecture": "Phi3ForCausalLM (32L, h=3072, ffn=8192, 24H/8KV, hd=128, rope_dim=96, vocab=200064, fused QKV/gate_up, tied, BF16)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _footprint_exact(pid: int) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jp = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(pid), "-j", str(jp)], check=True, capture_output=True)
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


def _run_plw_eval() -> dict:
    """Frozen PLW\\x01 dense/rex4/rex3 encode + CRC32C verify + SHA-256 restore + corruption + CSPRNG."""
    import mlx.core as mx
    from bs_metal import MODE_BS8, MODE_RAW as BS_RAW, encode_bs_mlx
    from mxfp4_e1m7 import MODE_RAW as E1_RAW, encode_mxfp4_e1m7

    def run_cli(*args: str) -> dict:
        p = subprocess.run([str(PLW_CLI), *args], check=True, capture_output=True, text=True)
        return json.loads(p.stdout.strip().splitlines()[-1])

    out: dict = {"slots": {}, "corruption_gate": {}, "csprng_control": {}}
    for slot in ("slot_a", "slot_b"):
        raw_dir = BLIND_ROOT / slot
        shards = sorted(raw_dir.glob("*.safetensors"))
        slot_res: dict = {"raw_shards": [], "profiles": {}}
        raw_shas = {}
        orig_total = 0
        for sp in shards:
            sh = sha256_file(sp)
            sz = sp.stat().st_size
            raw_shas[sp.name] = sh
            orig_total += sz
            slot_res["raw_shards"].append({"name": sp.name, "bytes": sz, "sha256": sh})

        for prof in ("dense", "rex4", "rex3"):
            keep_dir = BLIND_ROOT / f"{slot}_plw_{prof}"
            if prof in ("rex4", "rex3"):
                keep_dir.mkdir(parents=True, exist_ok=True)
            enc_rows, ver_rows, rest_ok = [], [], True
            arch_total = 0
            with tempfile.TemporaryDirectory(prefix=f"blind_plw_{slot}_{prof}_") as td:
                td_p = Path(td)
                for sp in shards:
                    dst = (keep_dir if prof in ("rex4", "rex3") else td_p) / sp.name.replace(".safetensors", ".plw")
                    if not dst.exists():
                        er = run_cli("encode", str(sp), str(dst), prof)
                    else:
                        er = {"archive_bytes": dst.stat().st_size, "note": "preexisting"}
                    vr = run_cli("verify", str(dst))
                    rest = td_p / sp.name
                    rr = run_cli("restore", str(dst), str(rest))
                    exact = sha256_file(rest) == raw_shas[sp.name]
                    rest.unlink(missing_ok=True)
                    if not exact or not vr.get("ok"):
                        rest_ok = False
                    arch_total += dst.stat().st_size
                    enc_rows.append(er)
                    ver_rows.append(vr)
            slot_res["profiles"][prof] = {
                "orig_bytes": orig_total,
                "archive_bytes": arch_total,
                "bits_per_weight": (arch_total * 16.0) / orig_total,
                "saving_pct": (1.0 - arch_total / orig_total) * 100.0,
                "all_verify_ok": all(v.get("ok") for v in ver_rows),
                "all_restore_sha256_exact": rest_ok,
                "encode": enc_rows,
                "verify": ver_rows,
            }
            print(f"  [PLW {slot}/{prof:5s}] {arch_total/1e9:.3f}/{orig_total/1e9:.3f} GB ({(arch_total*16.0)/orig_total:.3f} b/w, {(1-arch_total/orig_total)*100:.2f}%) ver={slot_res['profiles'][prof]['all_verify_ok']} sha={rest_ok}", flush=True)
        out["slots"][slot] = slot_res

    # Corruption & truncation gate on slot_a rex4
    src_plw = BLIND_ROOT / "slot_a_plw_rex4" / "model.plw"
    raw_bytes = bytearray(src_plw.read_bytes())
    sz = len(raw_bytes)
    dir_off = int.from_bytes(raw_bytes[sz - 48 : sz - 40], "little")
    mutants = [
        ("header_flip", 10),
        ("dir_flip", dir_off + 8),
        ("payload_flip_25pct", sz // 4),
        ("payload_flip_75pct", (sz * 3) // 4),
        ("footer_crc_flip", sz - 4),
        ("truncate_17b", -17),
        ("trailing_garbage", -1),
    ]
    with tempfile.TemporaryDirectory(prefix="blind_corrupt_") as td:
        for mname, pos in mutants:
            mp = Path(td) / f"{mname}.plw"
            if pos == -17:
                mp.write_bytes(raw_bytes[:-17])
            elif pos == -1:
                mp.write_bytes(raw_bytes + b"\xDE\xAD\xBE\xEF")
            else:
                b = bytearray(raw_bytes)
                b[pos] ^= 0x01
                mp.write_bytes(b)
            vr = subprocess.run([str(PLW_CLI), "verify", str(mp)], capture_output=True, text=True)
            rr = subprocess.run([str(PLW_CLI), "restore", str(mp), str(Path(td) / f"{mname}.st")], capture_output=True, text=True)
            out["corruption_gate"][mname] = {"verify_rejected": vr.returncode != 0, "restore_rejected": rr.returncode != 0}
    print("  [PLW corruption] rejected:", sum(1 for v in out["corruption_gate"].values() if v["verify_rejected"] and v["restore_rejected"]), "/", len(mutants), flush=True)

    # Synthetic CSPRNG BF16 negative control (0 B downloaded)
    rng = np.random.default_rng(20261221)
    cs = rng.integers(0, 65536, size=(512, 3072), dtype=np.uint16)
    with tempfile.TemporaryDirectory(prefix="blind_csprng_") as td:
        st_p = Path(td) / "cs.safetensors"
        mx.save_safetensors(str(st_p), {"w": mx.array(cs).view(mx.bfloat16)})
        cs_plw = {}
        for prof in ("dense", "rex4", "rex3"):
            dp = Path(td) / f"cs_{prof}.plw"
            er = run_cli("encode", str(st_p), str(dp), prof)
            cs_plw[prof] = {"bpw": round((dp.stat().st_size * 16.0) / st_p.stat().st_size, 4), "bytes": dp.stat().st_size, "orig": st_p.stat().st_size}
    w_cs = mx.array(cs).view(mx.bfloat16)
    e1 = encode_mxfp4_e1m7(w_cs)
    b8 = encode_bs_mlx(w_cs, MODE_BS8)
    out["csprng_control"] = {
        "plw": cs_plw,
        "mxfp4_e1m7": {"raw_fallback": e1.mode == E1_RAW, "bpw": round(e1.bpw, 4)},
        "bs8": {"raw_fallback": b8.mode == BS_RAW, "bpw": round(b8.bpw, 4)},
    }
    print("  [CSPRNG]", json.dumps(out["csprng_control"]), flush=True)
    return out


def _pack_spec_caches() -> dict:
    import mlx.core as mx
    from bs_metal import MODE_BS8, MODE_RAW as BS_RAW, encode_bs_mlx
    from mxfp4_e1m7 import MODE_RAW as E1_RAW, encode_mxfp4_e1m7

    res = {}
    for slot in ("slot_a", "slot_b"):
        src_files = sorted((BLIND_ROOT / slot).glob("*.safetensors"))
        for arm in ("mxfp4-e1m7", "bs8"):
            tag = "e1m7" if arm == "mxfp4-e1m7" else "bs8"
            out_dir = BLIND_ROOT / f"{slot}_spec_{tag}"
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            orig_total = res_total = 0
            for fp in src_files:
                out_fp = out_dir / fp.name
                raw = mx.load(str(fp))
                arrays, manifest = {}, {}
                s_orig = s_res = 0
                for name, arr in raw.items():
                    s_orig += arr.nbytes
                    if arr.ndim == 2:
                        if arm == "mxfp4-e1m7":
                            mat = encode_mxfp4_e1m7(arr)
                            if mat.mode == E1_RAW:
                                arrays[name] = mat.arrays["raw"]
                                manifest[name] = {"kind": "raw", "mode": E1_RAW, "n": mat.n, "k": mat.k, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                            else:
                                keys = list(mat.arrays.keys())
                                for ak, av in mat.arrays.items():
                                    arrays[f"{name}__{ak}"] = av.view(mx.uint8) if ak == "s1_s" else av
                                manifest[name] = {"kind": "e1m7", "mode": mat.mode, "n": mat.n, "k": mat.k, "keys": keys, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                            s_res += mat.resident_bytes
                        else:
                            mat = encode_bs_mlx(arr, MODE_BS8)
                            if mat.mode == BS_RAW:
                                arrays[name] = mat.raw_bf16
                                manifest[name] = {"kind": "raw", "mode": BS_RAW, "n": mat.n, "k": mat.k, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                            else:
                                arrays[f"{name}__s1"] = mat.s1
                                arrays[f"{name}__s2"] = mat.s2
                                arrays[f"{name}__esc_off"] = mat.esc_off
                                arrays[f"{name}__esc_items"] = mat.esc_items
                                manifest[name] = {"kind": "bs8", "mode": mat.mode, "n": mat.n, "k": mat.k, "base_exp": mat.base_exp, "orig_bytes": mat.orig_bytes, "resident_bytes": mat.resident_bytes}
                            s_res += mat.resident_bytes
                    else:
                        mx.eval(arr)
                        arrays[name] = arr
                        manifest[name] = {"kind": "tensor", "orig_bytes": arr.nbytes, "resident_bytes": arr.nbytes}
                        s_res += arr.nbytes
                    del arr
                mx.save_safetensors(str(out_fp), arrays, metadata={"orig_bytes": str(s_orig), "resident_bytes": str(s_res), "manifest": json.dumps(manifest)})
                orig_total += s_orig
                res_total += s_res
                del raw, arrays
                gc.collect()
                mx.clear_cache()
            bpw = (res_total * 16.0) / orig_total
            res[f"{slot}_{arm}"] = {"orig_bytes": orig_total, "resident_bytes": res_total, "bpw": round(bpw, 4), "saving_pct": round((1 - res_total / orig_total) * 100.0, 3), "pack_s": round(time.perf_counter() - t0, 2)}
            print(f"  [SPEC pack {slot}/{arm}] {res_total/1e9:.3f}/{orig_total/1e9:.3f} GB ({bpw:.4f} b/w, {res[f'{slot}_{arm}']['saving_pct']:.2f}%) in {res[f'{slot}_{arm}']['pack_s']:.1f}s", flush=True)
    return res


def _load_flat_mlx(slot: str):
    import mlx.core as mx

    flat = {}
    orig = 0
    for fp in sorted((BLIND_ROOT / slot).glob("*.safetensors")):
        raw = mx.load(str(fp))
        for k, v in raw.items():
            orig += v.nbytes
            flat[k] = v
    mx.eval(*flat.values())
    mx.clear_cache()
    return flat, orig


def _load_flat_plw(plw_dir: Path):
    from plw_loader import load_plw_rex_model

    flat = {}
    orig = res = 0
    for sp in sorted(plw_dir.glob("*.plw")):
        part, st = load_plw_rex_model(sp, verify_crc=True)
        orig += int(st["orig_tensor_bytes"])
        res += int(st["resident_bytes"])
        flat.update(part)
    return flat, orig, res


def _load_flat_spec(cache_dir: Path, arm: str):
    import mlx.core as mx
    from bs_metal import BsMatrix, MODE_RAW as BS_RAW
    from mxfp4_e1m7 import E1M7Matrix, MODE_RAW as E1_RAW

    flat = {}
    orig = res = 0
    for sp in sorted(cache_dir.glob("*.safetensors")):
        tensors, md = mx.load(str(sp), return_metadata=True)
        manifest = json.loads(md["manifest"])
        orig += int(md["orig_bytes"])
        res += int(md["resident_bytes"])
        ev = []
        for name, info in manifest.items():
            k = info["kind"]
            if k == "e1m7":
                arrs = {ak: tensors[f"{name}__{ak}"] for ak in info["keys"]}
                ev.extend(arrs.values())
                flat[name] = E1M7Matrix(info["mode"], info["n"], info["k"], info["orig_bytes"], info["resident_bytes"], arrs)
            elif k == "bs8":
                s1, s2, eo, ei = tensors[f"{name}__s1"], tensors[f"{name}__s2"], tensors[f"{name}__esc_off"], tensors[f"{name}__esc_items"]
                ev.extend([s1, s2, eo, ei])
                flat[name] = BsMatrix(info["mode"], info["n"], info["k"], info["base_exp"], info["orig_bytes"], info["resident_bytes"], s1, s2, eo, ei)
            elif k == "raw":
                rt = tensors[name]
                ev.append(rt)
                flat[name] = BsMatrix(BS_RAW, info["n"], info["k"], 0, info["orig_bytes"], info["resident_bytes"], raw_bf16=rt) if arm == "bs8" else E1M7Matrix(E1_RAW, info["n"], info["k"], info["orig_bytes"], info["resident_bytes"], {"raw": rt})
            else:
                flat[name] = tensors[name]
                ev.append(tensors[name])
        mx.eval(*ev)
        del tensors, ev
        gc.collect()
        mx.clear_cache()
    return flat, orig, res


def _make_forward(slot: str, w: dict, lin_fn, emb_fn):
    import mlx.core as mx

    if slot == "slot_a":
        # LlamaForCausalLM: 22L, h=2048, 32H/4KV, hd=64, rope_theta=10000, eps=1e-5, untied
        def fwd(ids, kv=None, offset=0, last_logit_only=False):
            b, t = ids.shape
            h = emb_fn(ids, w["model.embed_tokens.weight"])
            new_kv = []
            for i in range(22):
                p = f"model.layers.{i}"
                xn = mx.fast.rms_norm(h, w[f"{p}.input_layernorm.weight"], 1e-5)
                q = lin_fn(xn, w[f"{p}.self_attn.q_proj.weight"]).reshape(b, t, 32, 64).transpose(0, 2, 1, 3)
                k = lin_fn(xn, w[f"{p}.self_attn.k_proj.weight"]).reshape(b, t, 4, 64).transpose(0, 2, 1, 3)
                v = lin_fn(xn, w[f"{p}.self_attn.v_proj.weight"]).reshape(b, t, 4, 64).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, 64, traditional=False, base=10000.0, scale=1.0, offset=offset)
                k = mx.fast.rope(k, 64, traditional=False, base=10000.0, scale=1.0, offset=offset)
                if kv is not None:
                    k = mx.concatenate([kv[i][0], k], axis=2)
                    v = mx.concatenate([kv[i][1], v], axis=2)
                new_kv.append((k, v))
                ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=64 ** -0.5, mask="causal" if t > 1 else None)
                h = h + lin_fn(ao.transpose(0, 2, 1, 3).reshape(b, t, 2048), w[f"{p}.self_attn.o_proj.weight"])
                hn = mx.fast.rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], 1e-5)
                g = lin_fn(hn, w[f"{p}.mlp.gate_proj.weight"])
                u = lin_fn(hn, w[f"{p}.mlp.up_proj.weight"])
                h = h + lin_fn((g * mx.sigmoid(g)) * u, w[f"{p}.mlp.down_proj.weight"])
            if last_logit_only:
                h = h[:, -1:, :]
            h = mx.fast.rms_norm(h, w["model.norm.weight"], 1e-5)
            return lin_fn(h, w["lm_head.weight"]), new_kv

        return fwd

    # Phi3ForCausalLM (slot_b): 32L, h=3072, 24H/8KV, hd=128, partial_rotary=96, fused qkv & gate_up, tied embed
    def fwd(ids, kv=None, offset=0, last_logit_only=False):
        b, t = ids.shape
        h = emb_fn(ids, w["model.embed_tokens.weight"])
        new_kv = []
        for i in range(32):
            p = f"model.layers.{i}"
            xn = mx.fast.rms_norm(h, w[f"{p}.input_layernorm.weight"], 1e-5)
            qkv = lin_fn(xn, w[f"{p}.self_attn.qkv_proj.weight"])
            q = qkv[..., :3072].reshape(b, t, 24, 128).transpose(0, 2, 1, 3)
            k = qkv[..., 3072:4096].reshape(b, t, 8, 128).transpose(0, 2, 1, 3)
            v = qkv[..., 4096:5120].reshape(b, t, 8, 128).transpose(0, 2, 1, 3)
            # short_factor == [1.0]*48 for ctx <= 4096 -> standard partial RoPE dims=96
            q = mx.fast.rope(q, 96, traditional=False, base=10000.0, scale=1.0, offset=offset)
            k = mx.fast.rope(k, 96, traditional=False, base=10000.0, scale=1.0, offset=offset)
            if kv is not None:
                k = mx.concatenate([kv[i][0], k], axis=2)
                v = mx.concatenate([kv[i][1], v], axis=2)
            new_kv.append((k, v))
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -0.5, mask="causal" if t > 1 else None)
            h = h + lin_fn(ao.transpose(0, 2, 1, 3).reshape(b, t, 3072), w[f"{p}.self_attn.o_proj.weight"])
            hn = mx.fast.rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], 1e-5)
            gu = lin_fn(hn, w[f"{p}.mlp.gate_up_proj.weight"])
            g, u = gu[..., :8192], gu[..., 8192:]
            h = h + lin_fn((g * mx.sigmoid(g)) * u, w[f"{p}.mlp.down_proj.weight"])
        if last_logit_only:
            h = h[:, -1:, :]
        h = mx.fast.rms_norm(h, w["model.norm.weight"], 1e-5)
        return lin_fn(h, w["model.embed_tokens.weight"]), new_kv

    return fwd


def _worker(slot: str, arm: str, gen_tokens: int, baseline_gpu_w: float, mode: str, logits_out: str) -> dict:
    import mlx.core as mx
    from audit_memory import read_vm_stat, scan_vmmap
    from bench_e2e_prism_spec import _assign_runner, _embed, slice_kv
    from energy_meter import EnergyMeter
    from rex_core import RexKernelRunner

    prompts = json.loads((BLIND_ROOT / "prompts_tokenized.json").read_text())[slot]
    vocab = 32000 if slot == "slot_a" else 200064
    vm0 = read_vm_stat()
    mx.reset_peak_memory()

    with EnergyMeter(sample_interval_ms=25, baseline_gpu_watts=baseline_gpu_w) as meter:
        t0 = time.perf_counter()
        if arm == "mlx_bf16":
            w, orig_bytes = _load_flat_mlx(slot)
            res_bytes = orig_bytes
            fwd_v = _make_forward(slot, w, lambda x, wt: mx.matmul(x, wt.T), lambda ids, wt: wt[ids])
            fwd_d = None
        elif arm in ("rex4_lbf", "rex3_lbf", "rex4_lex", "rex3_lex"):
            prof = "rex4" if arm.startswith("rex4") else "rex3"
            pmode = "layer-exact" if arm.endswith("_lex") else "level-b-fused"
            runner = RexKernelRunner(prefill_mode=pmode, exact_m1=True)
            w, orig_bytes, res_bytes = _load_flat_plw(BLIND_ROOT / f"{slot}_plw_{prof}")
            fwd_v = _make_forward(slot, w, lambda x, wt: runner.linear(x, wt), lambda ids, wt: runner.embed(ids, wt))
            fwd_d = None
        elif arm in ("spec_e1m7", "spec_bs8"):
            s_arm = "mxfp4-e1m7" if arm == "spec_e1m7" else "bs8"
            tag = "e1m7" if s_arm == "mxfp4-e1m7" else "bs8"
            runner, emb_kern = _assign_runner(s_arm, verify_mode="exact")
            w, orig_bytes, res_bytes = _load_flat_spec(BLIND_ROOT / f"{slot}_spec_{tag}", s_arm)
            fwd_v = _make_forward(slot, w, lambda x, wt: runner.linear_verify(x, wt), lambda ids, wt: _embed(ids, wt, s_arm, emb_kern, runner))
            fwd_d = _make_forward(slot, w, lambda x, wt: runner.linear_draft(x, wt), lambda ids, wt: _embed(ids, wt, s_arm, emb_kern, runner))
        else:
            raise ValueError(arm)
        mx.synchronize()
        load_s = time.perf_counter() - t0
        mx_act_load = int(mx.get_active_memory())
        fp_load = _footprint_exact(os.getpid())
        vm_map = scan_vmmap(os.getpid()) if mode == "exact" else {"mapped_weight_files": []}
        meter.mark("load_done")

        if mode == "exact":
            pids = prompts["code"][:14]
            id_dt = mx.int32 if arm.startswith("spec_") else mx.uint32
            if arm.startswith("spec_"):
                # Sequential M=1 logits (8 steps) matching PRISM-SPEC contract
                rows_u16 = []
                kv = None
                cur = pids[:1]
                for pos in range(8 + 4 - 1):
                    tok = pids[pos] if pos < 8 else cur[-1]
                    lg, kv = fwd_v(mx.array([[tok]], dtype=id_dt), kv, offset=pos)
                    mx.eval(lg, *[t for pair in kv for t in pair])
                    if pos >= 7:
                        rows_u16.append(np.array(lg[0, -1].view(mx.uint16), dtype=np.uint16).copy())
                        cur.append(int(mx.argmax(lg[0, -1]).item()))
                np.savez(logits_out, seq_m1=np.stack(rows_u16))
            else:
                p_arr = mx.array([pids], dtype=id_dt)
                lg_p, kv = fwd_v(p_arr, None, 0)
                mx.eval(lg_p)
                p_u16 = np.array(lg_p[0].view(mx.uint16), dtype=np.uint16).copy()
                tok = int(mx.argmax(lg_p[0, -1]).item())
                gen_ids = [tok]
                dec_rows = []
                for s in range(31):
                    lg, kv = fwd_v(mx.array([[tok]], dtype=id_dt), kv, len(pids) + s)
                    mx.eval(lg)
                    dec_rows.append(np.array(lg[0, 0].view(mx.uint16), dtype=np.uint16).copy())
                    tok = int(mx.argmax(lg[0, -1]).item())
                    gen_ids.append(tok)
                lp = mx.array([[(i * 131 + 17) % vocab for i in range(128)]], dtype=id_dt)
                lg_l, _ = fwd_v(lp, None, 0)
                mx.eval(lg_l)
                m128_u16 = np.array(lg_l[0].view(mx.uint16), dtype=np.uint16).copy()
                # Also save sequential M=1 reference logits when mlx_bf16 runs
                extra = {}
                if arm == "mlx_bf16":
                    s_rows = []
                    skv = None
                    scur = pids[:1]
                    for pos in range(8 + 4 - 1):
                        tk = pids[pos] if pos < 8 else scur[-1]
                        slg, skv = fwd_v(mx.array([[tk]], dtype=mx.int32), skv, offset=pos)
                        mx.eval(slg, *[t for pair in skv for t in pair])
                        if pos >= 7:
                            s_rows.append(np.array(slg[0, -1].view(mx.uint16), dtype=np.uint16).copy())
                            scur.append(int(mx.argmax(slg[0, -1]).item()))
                    extra["seq_m1"] = np.stack(s_rows)
                np.savez(logits_out, prompt=p_u16, decode=np.stack(dec_rows), m128=m128_u16, greedy=np.array(gen_ids, dtype=np.int32), **extra)
            return {
                "slot": slot, "arm": arm, "orig_bytes": orig_bytes, "resident_bytes": res_bytes,
                "bits_per_weight": (res_bytes * 16.0) / orig_bytes, "load_s": load_s,
                "mapped_weight_file_count": len(vm_map["mapped_weight_files"]),
            }

        # Timed bench mode
        if mode == "spec":
            w_p = prompts["code"][:12]
            mx.eval(fwd_d(mx.array([w_p[:1]], dtype=mx.int32), None, 0)[0]) if fwd_d else mx.eval(fwd_v(mx.array([w_p[:4]], dtype=mx.int32), None, 0)[0])
            if fwd_d is not None:
                for m in range(1, 9):
                    mx.eval(fwd_v(mx.array([w_p[:m]], dtype=mx.int32), None, 0, last_logit_only=True)[0])
            mx.synchronize()
            mx.clear_cache()
            meter.mark("warmup_done")
            mx.reset_peak_memory()
            per_p = {}
            tot_t = tot_s = 0.0
            tot_r = 0
            for pname in PROMPTS_6:
                pids = prompts[pname]
                if fwd_d is None:
                    lg, kv = fwd_v(mx.array([pids], dtype=mx.int32), None, 0, last_logit_only=True)
                    mx.eval(lg)
                    tok = int(mx.argmax(lg[0, -1]).item())
                    ts = time.perf_counter()
                    for j in range(gen_tokens - 1):
                        lg, kv = fwd_v(mx.array([[tok]], dtype=mx.int32), kv, len(pids) + j, last_logit_only=True)
                        tok = int(mx.argmax(lg[0, -1]).item())
                    mx.synchronize()
                    dt = time.perf_counter() - ts
                    per_p[pname] = (gen_tokens - 1) / max(dt, 1e-9)
                    tot_t += gen_tokens - 1
                    tot_s += dt
                else:
                    p_arr = mx.array([pids], dtype=mx.int32)
                    kv = None
                    off = 0
                    for s in range(0, len(pids), 8):
                        ch = p_arr[:, s : s + 8]
                        lg, kv = fwd_v(ch, kv, off, last_logit_only=(s + 8 >= len(pids)))
                        off += ch.shape[1]
                    mx.eval(lg, *[t for pair in kv for t in pair])
                    committed = [int(mx.argmax(lg[0, -1]).item())]
                    cur_len = len(pids)
                    rounds = 0
                    ts = time.perf_counter()
                    while len(committed) < gen_tokens:
                        d_kv, d_tok, d_ids = kv, committed[-1], []
                        for j in range(7):
                            dl, d_kv = fwd_d(mx.array([[d_tok]], dtype=mx.int32), d_kv, cur_len + j)
                            probs = mx.softmax(dl[0, -1].astype(mx.float32), axis=-1)
                            nxt = int(mx.argmax(probs).item())
                            conf = float(probs[nxt].item())
                            d_ids.append(nxt)
                            d_tok = nxt
                            if conf < 0.70:
                                break
                        v_in = mx.array([[committed[-1]] + d_ids], dtype=mx.int32)
                        vl, v_kv = fwd_v(v_in, kv, cur_len)
                        v_arg = np.array(mx.argmax(vl[0], axis=-1))
                        acc = 0
                        for j in range(len(d_ids)):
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
                        rounds += 1
                    mx.synchronize()
                    dt = time.perf_counter() - ts
                    nt = len(committed) - 1
                    per_p[pname] = nt / max(dt, 1e-9)
                    tot_t += nt
                    tot_s += dt
                    tot_r += rounds
            meter.mark("done")
            fp_run = _footprint_exact(os.getpid())
            mx_pk = int(mx.get_peak_memory())
            vm1 = read_vm_stat()
        else:
            # Core mode: pf14, 64-tok decode, pf128
            pids = prompts["code"][:14]
            p14 = mx.array([pids], dtype=mx.uint32)
            p128 = mx.array([[(i * 131 + 17) % vocab for i in range(128)]], dtype=mx.uint32)
            lg, kv = fwd_v(p14, None, 0)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            mx.eval(fwd_v(mx.array([[tok]], dtype=mx.uint32), kv, len(pids))[0])
            mx.eval(fwd_v(p128, None, 0)[0])
            mx.synchronize()
            del lg, kv
            mx.clear_cache()
            meter.mark("warmup_done")

            mx.reset_peak_memory()
            t0 = time.perf_counter()
            lg, kv = fwd_v(p14, None, 0)
            nt = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            mx.synchronize()
            pf14_ms = (time.perf_counter() - t0) * 1e3
            meter.mark("pf14_done")
            t_d = time.perf_counter()
            for s in range(gen_tokens - 1):
                lg, kv = fwd_v(mx.array([[nt]], dtype=mx.uint32), kv, len(pids) + s)
                nt = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            mx.synchronize()
            dec_ms = (time.perf_counter() - t_d) * 1e3
            meter.mark("dec_done")
            t_128 = time.perf_counter()
            mx.eval(fwd_v(p128, None, 0)[0])
            mx.synchronize()
            pf128_ms = (time.perf_counter() - t_128) * 1e3
            fp_run = _footprint_exact(os.getpid())
            mx_pk = int(mx.get_peak_memory())
            vm1 = read_vm_stat()
    e = meter.result
    pk_os = max(fp_load["phys_footprint_bytes"], fp_load["phys_footprint_peak_bytes"], fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"])
    if mode == "spec":
        ph = e["phases"].get("warmup_done_to_done")
        gj = ph["gpu_energy_j"] if ph else None
        return {
            "slot": slot, "arm": arm, "orig_bytes": orig_bytes, "resident_bytes": res_bytes,
            "bits_per_weight": (res_bytes * 16.0) / orig_bytes, "load_s": load_s,
            "agg_tok_per_s": tot_t / max(tot_s, 1e-9), **{f"{k}_tok_per_s": v for k, v in per_p.items()},
            "mean_tau": (tot_t / tot_r) if tot_r else 1.0,
            "fp_run_bytes": fp_run["phys_footprint_bytes"], "fp_peak_bytes": pk_os,
            "mx_peak_run_bytes": mx_pk, "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
            "gpu_j_per_tok_raw": (gj / tot_t) if gj is not None else None,
        }
    pd = e["phases"].get("pf14_done_to_dec_done")
    gj = pd["gpu_energy_j"] if pd else None
    return {
        "slot": slot, "arm": arm, "orig_bytes": orig_bytes, "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes, "load_s": load_s,
        "prefill_14_ms": pf14_ms, "prefill_128_ms": pf128_ms,
        "decode_tok_per_s": (gen_tokens - 1) / (dec_ms / 1e3),
        "fp_run_bytes": fp_run["phys_footprint_bytes"], "fp_peak_bytes": pk_os,
        "mx_peak_run_bytes": mx_pk, "swapouts_delta": vm1["swapouts"] - vm0["swapouts"],
        "gpu_j_per_tok_raw": (gj / (gen_tokens - 1)) if gj is not None else None,
    }


def _run_child(args_list: list[str], out_json: Path) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args_list, "--out", str(out_json)]
    p = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"Blind child failed ({args_list}): {p.stderr[-900:]}")
    return json.loads(out_json.read_text())


def _compare_exact(ref_npz: Path, cand_npz: Path, is_spec: bool) -> dict:
    from verify_exactness import compare_logits

    ref = np.load(ref_npz)
    cand = np.load(cand_npz)
    if is_spec:
        c = compare_logits(ref["seq_m1"][None, ...], cand["seq_m1"][None, ...], dtype_label="BF16", weights_bit_exact=True)
        return {"seq_m1": {k: c[k] for k in ("verdict", "n_bit_diffs", "max_abs_diff", "max_ulp_diff") if k in c}}
    out = {}
    for k in ("prompt", "decode", "m128"):
        c = compare_logits(ref[k][None, ...], cand[k][None, ...], dtype_label="BF16", weights_bit_exact=True)
        out[k] = {f: c[f] for f in ("verdict", "n_bit_diffs", "max_abs_diff", "max_ulp_diff", "min_cosine_sim", "top1_agree_rate") if f in c}
    out["greedy_match"] = bool((ref["greedy"] == cand["greedy"]).all())
    return out


def run_all() -> dict:
    from energy_meter import measure_idle_baseline

    env_pre = check_environment_clean()
    print("=== STAGE 1: FROZEN PLW\\x01 ENCODE/VERIFY/RESTORE + CORRUPTION + CSPRNG ===", flush=True)
    plw_res = _run_plw_eval()
    print("=== STAGE 2: PACK PRISM-SPEC CACHES FOR BLIND SLOTS ===", flush=True)
    spec_pack = _pack_spec_caches()

    idle = measure_idle_baseline(0.6)
    base_gpu_w = float(idle["gpu_watts"] or 0.0)
    results: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "env_pre": env_pre, "idle_gpu_watts": base_gpu_w, "plw": plw_res, "spec_pack": spec_pack, "exactness": {}, "paired_core": {}, "paired_spec": {}}

    with tempfile.TemporaryDirectory(prefix="blind_eval_") as td:
        tmp = Path(td)
        for slot in ("slot_a", "slot_b"):
            print(f"=== STAGE 3 ({slot}): EXACTNESS AUDIT ===", flush=True)
            ref_npz = tmp / f"{slot}_ref.npz"
            _run_child(["--worker", "--slot", slot, "--arm", "mlx_bf16", "--mode", "exact", "--logits-out", str(ref_npz)], tmp / f"ex_{slot}_mlx.json")
            slot_ex = {}
            for arm in ("rex4_lbf", "rex3_lbf", "rex4_lex", "rex3_lex", "spec_e1m7", "spec_bs8"):
                c_npz = tmp / f"{slot}_{arm}.npz"
                info = _run_child(["--worker", "--slot", slot, "--arm", arm, "--mode", "exact", "--logits-out", str(c_npz)], tmp / f"ex_{slot}_{arm}.json")
                info["compare"] = _compare_exact(ref_npz, c_npz, is_spec=arm.startswith("spec_"))
                slot_ex[arm] = info
                print(f"  exact {slot}/{arm:10s}: mmaps={info['mapped_weight_file_count']} bpw={info['bits_per_weight']:.3f} {info['compare']}", flush=True)
            results["exactness"][slot] = slot_ex

            print(f"=== STAGE 4 ({slot}): CORE PAIRED (pairs=5, randomized) ===", flush=True)
            rng = random.Random(20261221)
            c_arms = ("mlx_bf16", "rex4_lbf", "rex3_lbf", "rex4_lex", "rex3_lex")
            c_rows = []
            for p_idx in range(5):
                order = list(c_arms)
                rng.shuffle(order)
                for s_idx, arm in enumerate(order):
                    time.sleep(0.6)
                    r = _run_child(["--worker", "--slot", slot, "--arm", arm, "--mode", "core", "--gen-tokens", "64", "--baseline-gpu-w", str(base_gpu_w)], tmp / f"c_{slot}_{p_idx}_{arm}.json")
                    r["pair_idx"], r["slot_idx"] = p_idx, s_idx
                    c_rows.append(r)
                    print(f"  [core {slot} p{p_idx} s{s_idx}] {arm:10s} dec={r['decode_tok_per_s']:6.2f} pf14={r['prefill_14_ms']:5.1f} pf128={r['prefill_128_ms']:5.1f} pk={r['fp_peak_bytes']/1e6:7.1f}MB", flush=True)
            c_by = {a: sorted([x for x in c_rows if x["arm"] == a], key=lambda x: x["pair_idx"]) for a in c_arms}
            c_sum = {}
            for a in c_arms:
                st = {m: _summary_stats([float(x[m]) for x in c_by[a] if x.get(m) is not None]) for m in ("decode_tok_per_s", "prefill_14_ms", "prefill_128_ms", "load_s", "fp_run_bytes", "fp_peak_bytes", "gpu_j_per_tok_raw")}
                vs = {} if a == "mlx_bf16" else {m: bootstrap_paired_ratio_ci([float(x[m]) for x in c_by["mlx_bf16"]], [float(x[m]) for x in c_by[a]], seed=20261221) for m in ("decode_tok_per_s", "prefill_14_ms", "prefill_128_ms", "fp_peak_bytes") if all(x.get(m, 0) > 0 for x in c_by[a])}
                c_sum[a] = {"stats": st, "vs_mlx_bf16": vs}
            results["paired_core"][slot] = {"summary": c_sum, "raw_samples": c_rows}

            print(f"=== STAGE 5 ({slot}): PRISM-SPEC PAIRED (pairs=5, 6 prompts x 96 tok) ===", flush=True)
            s_arms = ("mlx_bf16", "spec_e1m7", "spec_bs8")
            s_rows = []
            for p_idx in range(5):
                order = list(s_arms)
                rng.shuffle(order)
                for s_idx, arm in enumerate(order):
                    time.sleep(0.6)
                    r = _run_child(["--worker", "--slot", slot, "--arm", arm, "--mode", "spec", "--gen-tokens", "96", "--baseline-gpu-w", str(base_gpu_w)], tmp / f"s_{slot}_{p_idx}_{arm}.json")
                    r["pair_idx"], r["slot_idx"] = p_idx, s_idx
                    s_rows.append(r)
                    print(f"  [spec {slot} p{p_idx} s{s_idx}] {arm:10s} agg={r['agg_tok_per_s']:6.2f} code={r['code_tok_per_s']:6.2f} math={r['math_tok_per_s']:6.2f} tau={r['mean_tau']:.2f} pk={r['fp_peak_bytes']/1e6:7.1f}MB", flush=True)
            s_by = {a: sorted([x for x in s_rows if x["arm"] == a], key=lambda x: x["pair_idx"]) for a in s_arms}
            s_sum = {}
            for a in s_arms:
                st = {m: _summary_stats([float(x[m]) for x in s_by[a] if x.get(m) is not None]) for m in ("agg_tok_per_s", "code_tok_per_s", "math_tok_per_s", "prose_tok_per_s", "chat_tok_per_s", "rust_tok_per_s", "explain_tok_per_s", "mean_tau", "load_s", "fp_run_bytes", "fp_peak_bytes", "gpu_j_per_tok_raw")}
                vs = {} if a == "mlx_bf16" else {m: bootstrap_paired_ratio_ci([float(x[m]) for x in s_by["mlx_bf16"]], [float(x[m]) for x in s_by[a]], seed=20261221) for m in ("agg_tok_per_s", "code_tok_per_s", "math_tok_per_s", "fp_peak_bytes")}
                s_sum[a] = {"stats": st, "vs_mlx_bf16": vs}
            results["paired_spec"][slot] = {"summary": s_sum, "raw_samples": s_rows}

    results["env_post"] = check_environment_clean()
    results["unsealed_models"] = SEALED_META
    (VERIFIER_DIR / "blind_eval_scorecard.json").write_text(json.dumps(results, indent=2) + "\n")
    print("=== BLIND EVAL COMPLETE & UNSEALED -> blind_eval_scorecard.json ===", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--slot", choices=["slot_a", "slot_b"])
    ap.add_argument("--arm", type=str)
    ap.add_argument("--mode", choices=["exact", "core", "spec"])
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--baseline-gpu-w", type=float, default=0.0)
    ap.add_argument("--logits-out", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.worker:
        Path(args.out).write_text(json.dumps(_worker(args.slot, args.arm, args.gen_tokens, args.baseline_gpu_w, args.mode, args.logits_out)))
        return
    run_all()


if __name__ == "__main__":
    main()
