#!/usr/bin/env python3
"""Independent Phase 3 audit: #62 lazy-graph peak, #65 Gate 5 7B, #68 math, #69 PRISM-SPEC."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

VERIFIER_DIR = Path(__file__).resolve().parent
LAB_DIR = VERIFIER_DIR.parent
METAL_DIR = LAB_DIR / "metal"
RUST_STREAM_DIR = LAB_DIR / "rust_stream"
SPEC_DIR = LAB_DIR / "prism_spec"
REPO_ROOT = LAB_DIR.parents[1]

for _p in (VERIFIER_DIR, METAL_DIR, RUST_STREAM_DIR, SPEC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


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


def _worker_spec_exact(model_key: str, arm: str, steps: int) -> dict:
    import mlx.core as mx
    import numpy as np
    from audit_memory import scan_vmmap
    from bench_e2e_prism_spec import PROMPTS_FILE, _assign_runner, forward_spec, load_spec_model
    from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx
    from verify_exactness import compare_logits

    model_path, cfg = MODEL_SPECS[model_key]
    pids = json.loads(PROMPTS_FILE.read_text())[model_key]["code"][:8]

    # Save sequential M=1 reference logits in a separate inner pass, freeing ref before loading spec
    # so OS footprint reflects spec model alone (zero double-loading!).
    ref_model, orig_bytes = load_model_mlx(model_path, cfg)
    ref_logits = []
    ref_kv = None
    cur_toks = list(pids[:1])
    for pos in range(len(pids) - 1 + steps):
        inp = mx.array([[pids[pos] if pos < len(pids) else cur_toks[-1]]], dtype=mx.int32)
        rl, ref_kv = forward_mlx(inp, ref_model, cfg, ref_kv, offset=pos)
        mx.eval(rl, *[t for pair in ref_kv for t in pair])
        if pos >= len(pids) - 1:
            ref_logits.append(np.array(rl[0, -1].view(mx.uint16), dtype=np.uint16).copy())
            cur_toks.append(int(mx.argmax(rl[0, -1]).item()))
    del ref_model, ref_kv, rl
    import gc

    gc.collect()
    mx.clear_cache()

    mx.reset_peak_memory()
    runner, emb_kern = _assign_runner(arm, verify_mode="exact")
    spec_model, _, res_bytes, load_s = load_spec_model(model_path, cfg, arm)
    mx.synchronize()
    fp_load = _footprint_exact(os.getpid())
    mx_act_load = int(mx.get_active_memory())
    vm_map = scan_vmmap(os.getpid())

    kv = None
    cand_logits = []
    greedy_ok = True
    for pos in range(len(pids) - 1 + steps):
        inp = mx.array([[pids[pos] if pos < len(pids) else cur_toks[pos - (len(pids) - 1)]]], dtype=mx.int32)
        sl, kv = forward_spec(inp, spec_model, runner, emb_kern, arm, cfg, kv, offset=pos, draft_only=False)
        mx.eval(sl, *[t for pair in kv for t in pair])
        if pos >= len(pids) - 1:
            su = np.array(sl[0, -1].view(mx.uint16), dtype=np.uint16).copy()
            cand_logits.append(su)
            if int(np.argmax(su)) != int(np.argmax(ref_logits[pos - (len(pids) - 1)])):
                # Check float order rather than uint16 order for negatives
                rf = (ref_logits[pos - (len(pids) - 1)].astype(np.uint32) << 16).view(np.float32)
                sf = (su.astype(np.uint32) << 16).view(np.float32)
                if int(np.argmax(sf)) != int(np.argmax(rf)):
                    greedy_ok = False
    mx.synchronize()
    fp_run = _footprint_exact(os.getpid())
    mx_peak = int(mx.get_peak_memory())

    ref_arr = np.stack(ref_logits, axis=0)[None, ...]
    cand_arr = np.stack(cand_logits, axis=0)[None, ...]
    cmp = compare_logits(ref_arr, cand_arr, dtype_label="BF16", weights_bit_exact=True)
    return {
        "model": model_key,
        "arm": arm,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "load_s": load_s,
        "mx_active_load_bytes": mx_act_load,
        "mx_peak_bytes": mx_peak,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "mapped_weight_file_count": len(vm_map["mapped_weight_files"]),
        "steps_checked": steps,
        "greedy_match": greedy_ok,
        "logit_verdict": cmp["verdict"],
        "n_bit_diffs": cmp["n_bit_diffs"],
        "max_abs_diff": cmp["max_abs_diff"],
        "max_ulp_diff": cmp["max_ulp_diff"],
    }


def _worker_spec_mem_only(model_key: str, arm: str) -> dict:
    """Measure clean standalone OS footprint of PRISM-SPEC without loading reference model."""
    import mlx.core as mx
    from audit_memory import scan_vmmap
    from bench_e2e_prism_spec import PROMPTS_FILE, _assign_runner, generate_spec, load_spec_model
    from living_llm import MODEL_SPECS

    model_path, cfg = MODEL_SPECS[model_key]
    pids = json.loads(PROMPTS_FILE.read_text())[model_key]["code"]
    mx.reset_peak_memory()
    runner, emb_kern = _assign_runner(arm, verify_mode="exact")
    spec_model, orig_bytes, res_bytes, load_s = load_spec_model(model_path, cfg, arm)
    mx.synchronize()
    fp_load = _footprint_exact(os.getpid())
    mx_act_load = int(mx.get_active_memory())
    vm_map = scan_vmmap(os.getpid())

    _, stats = generate_spec(spec_model, runner, emb_kern, arm, cfg, pids, gen_tokens=32, max_k=7, conf_theta=0.70)
    mx.synchronize()
    fp_run = _footprint_exact(os.getpid())
    mx_peak = int(mx.get_peak_memory())
    return {
        "model": model_key,
        "arm": arm,
        "orig_bytes": orig_bytes,
        "resident_bytes": res_bytes,
        "bits_per_weight": (res_bytes * 16.0) / orig_bytes,
        "load_s": load_s,
        "mx_active_load_bytes": mx_act_load,
        "mx_peak_bytes": mx_peak,
        "fp_load_bytes": fp_load["phys_footprint_bytes"],
        "fp_run_bytes": fp_run["phys_footprint_bytes"],
        "fp_peak_bytes": max(fp_run["phys_footprint_bytes"], fp_run["phys_footprint_peak_bytes"]),
        "malloc_dirty_bytes": fp_run["malloc_dirty_bytes"],
        "mapped_weight_file_count": len(vm_map["mapped_weight_files"]),
        "gen_stats": stats,
    }


def _check_lazy_graph_peaks() -> dict:
    import mlx.core as mx
    from granite_check import GRANITE_PLW, GRANITE_RAW, forward_granite
    from living_llm import MODEL_SPECS, forward_mlx, forward_rex, load_model_mlx, load_model_plw
    from plw_loader import load_plw_rex_model
    from rex_core import RexKernelRunner

    w_gm = mx.load(str(GRANITE_RAW))
    mx.eval(*w_gm.values())
    ids_g = mx.array([[(i * 97 + 5) % 50265 for i in range(128)]], dtype=mx.uint32)
    mx.eval(forward_granite(ids_g[:, :16], w_gm, None))
    mx.clear_cache()
    mx.reset_peak_memory()
    mx.synchronize()
    act0_gm = int(mx.get_active_memory())
    mx.eval(forward_granite(ids_g, w_gm, None))
    mx.synchronize()
    pk_gm = int(mx.get_peak_memory())
    out = {
        "granite125m_mlx_bf16_seq128": {
            "orig_bytes": act0_gm,
            "mx_active_before_bytes": act0_gm,
            "mx_peak_bytes": pk_gm,
            "extra_peak_bytes": pk_gm - act0_gm,
        }
    }
    del w_gm
    mx.clear_cache()

    w_g, st_g = load_plw_rex_model(GRANITE_PLW, verify_crc=False)
    for mode in ("slab-exact", "level-b-fused"):
        r = RexKernelRunner(prefill_mode=mode, exact_m1=True)
        # warmup
        y = forward_granite(ids_g[:, :16], w_g, r)
        mx.eval(y)
        mx.clear_cache()
        mx.reset_peak_memory()
        mx.synchronize()
        act0 = int(mx.get_active_memory())
        y = forward_granite(ids_g, w_g, r)
        mx.eval(y)
        mx.synchronize()
        pk = int(mx.get_peak_memory())
        out[f"granite125m_{mode}_seq128"] = {
            "orig_bytes": int(st_g["orig_tensor_bytes"]),
            "resident_bytes": int(st_g["resident_bytes"]),
            "mx_active_before_bytes": act0,
            "mx_peak_bytes": pk,
            "extra_peak_bytes": pk - act0,
            "extra_over_whole_model_pct": (pk - act0) * 100.0 / int(st_g["orig_tensor_bytes"]),
        }

    cfg_q = MODEL_SPECS["qwen"][1]
    qm, qo, qr = load_model_plw(METAL_DIR / "cache/qwen_rex4.plw", cfg_q)
    ids_q = mx.array([[(i * 131 + 17) % cfg_q.vocab_size for i in range(128)]], dtype=mx.uint32)
    for mode in ("slab-exact", "level-b-fused"):
        r = RexKernelRunner(prefill_mode=mode, exact_m1=True)
        y, _ = forward_rex(ids_q[:, :16], qm, r, cfg_q, None, 0)
        mx.eval(y)
        mx.clear_cache()
        mx.reset_peak_memory()
        mx.synchronize()
        act0 = int(mx.get_active_memory())
        y, _ = forward_rex(ids_q, qm, r, cfg_q, None, 0)
        mx.eval(y)
        mx.synchronize()
        pk = int(mx.get_peak_memory())
        out[f"qwen05b_{mode}_m128"] = {
            "orig_bytes": qo,
            "resident_bytes": qr,
            "mx_active_before_bytes": act0,
            "mx_peak_bytes": pk,
            "extra_peak_bytes": pk - act0,
            "extra_over_whole_model_pct": (pk - act0) * 100.0 / qo,
        }
    return out


def _check_e1m7_edge_cases() -> dict:
    import mlx.core as mx
    import numpy as np
    from mxfp4_e1m7 import E1M7Runner, MODE_RAW, encode_mxfp4_e1m7

    rng = np.random.default_rng(42)
    specials = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x7F80, 0xFF80, 0x7FC1, 0x7FFF, 0xFFFF], dtype=np.uint16)
    u_norm = (rng.standard_normal((256, 512)) * 0.03).astype(np.float32)
    u_bf16 = (u_norm.view(np.uint32) >> 16).astype(np.uint16)
    cases = {
        "normal": u_bf16,
        "specials": np.where(np.arange(256 * 512).reshape(256, 512) < specials.size, np.pad(specials, (0, 256 * 512 - specials.size)).reshape(256, 512), u_bf16),
        "zeros_with_neg0": np.where((np.arange(256 * 512).reshape(256, 512) & 1) == 0, np.uint16(0x0000), np.uint16(0x8000)),
        "csprng": rng.integers(0, 65536, size=(256, 512), dtype=np.uint16),
    }
    runner = E1M7Runner()
    x = (mx.random.normal((4, 512), key=mx.random.key(0)) * 0.1).astype(mx.bfloat16)
    mx.eval(x)
    out = {}
    for name, arr in cases.items():
        w = mx.array(arr).view(mx.bfloat16)
        enc = encode_mxfp4_e1m7(w)
        y_e = runner.linear_verify(x, enc)
        mx.eval(y_e)
        eu = np.array(y_e.view(mx.uint16))
        diffs = 0
        for r in range(4):
            y_r = mx.matmul(x[r : r + 1], w.T)
            mx.eval(y_r)
            diffs += int(np.sum(eu[r : r + 1] != np.array(y_r.view(mx.uint16))))
        out[name] = {
            "mode": "RAW" if enc.mode == MODE_RAW else "E1M7",
            "bpw": round(enc.bpw, 4),
            "bit_diffs_m4": diffs,
            "total": int(eu.size),
        }
    return out


def _check_gate5_and_moonshot() -> dict:
    import struct
    import numpy as np

    plw_cli = REPO_ROOT / "target/lw-rust/release/plw-cli"
    plw_dir = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4"
    shard_checks = []
    for sp in sorted(plw_dir.glob("*.plw")):
        p = subprocess.run([str(plw_cli), "verify", str(sp)], check=True, capture_output=True, text=True)
        shard_checks.append(json.loads(p.stdout.strip().splitlines()[-1]))
    g5 = json.loads((RUST_STREAM_DIR / "gate5_qwen7b.json").read_text())

    def load_u16(path: str, name: str) -> np.ndarray:
        with (REPO_ROOT / path).open("rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl))
            s, e = hdr[name]["data_offsets"]
            f.seek(8 + hl + s)
            return np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(hdr[name]["shape"]).copy()

    def ent(arr: np.ndarray, size: int) -> float:
        c = np.bincount(arr.ravel(), minlength=size)
        p = c[c > 0] / float(arr.size)
        return float(-np.sum(p * np.log2(p)))

    q05 = load_u16("target/holdout-v4-data/hf_qwen25_05b.safetensors", "model.layers.0.mlp.gate_proj.weight")
    q7b_g = load_u16("target/lw-models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors", "model.layers.0.mlp.gate_proj.weight")
    q7b_q = load_u16("target/lw-models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors", "model.layers.0.self_attn.q_proj.weight")
    q7b_emb = load_u16("target/lw-models/Qwen2.5-7B-Instruct/model-00001-of-00004.safetensors", "model.embed_tokens.weight")
    exp = (q7b_q >> 7) & 0xFF
    mant = q7b_q & 0x7F
    sym8 = ((exp & 0x1F) << 3) | ((mant >> 4) & 0x7)
    f = (q7b_q.astype(np.uint32) << 16).view(np.float32)
    blk_max = np.max(np.abs(f).reshape(-1, 32), axis=1)
    max_exp = (blk_max.view(np.uint32) >> 23) & 0xFF
    S = np.where(blk_max == 0.0, 127, np.clip(max_exp.astype(np.int32) - 2, 0, 250))

    return {
        "gate5_qwen7b": {
            "all_4_plw_shards_crc_ok": all(r.get("ok") for r in shard_checks),
            "shard_checks": shard_checks,
            "stage5_mx_peak_mb": g5["stages"]["5_live_lora_update"]["mem_after_step3"]["mx_peak_mb"],
            "stage5_parent_os_fp_mb": g5["stages"]["5_live_lora_update"]["mem_after_step3"]["phys_footprint_mb"],
            "stage5_parent_malloc_mb": g5["stages"]["5_live_lora_update"]["mem_after_step3"]["malloc_dirty_mb"],
            "stage6_s1_dense_bytes": g5["stages"]["6_second_checkpoint"]["adapter_s1_dense_bytes"],
            "stage6_s3_delta_bytes": g5["stages"]["6_second_checkpoint"]["adapter_s3_delta_plw"]["archive_bytes"],
            "stage6_s3_ind_dense_bytes": g5["stages"]["6_second_checkpoint"]["adapter_s3_ind_dense_bytes"],
            "stage6_raw_bytes": g5["stages"]["6_second_checkpoint"]["adapter_raw_bytes"],
            "crash_truncations_all_rejected": all(c["verify_rejected"] and c["restore_rejected"] for c in g5["stages"]["6_second_checkpoint"]["crash_truncations"]),
            "stage7_post_logits_bit_diffs": g5["stages"]["7_fresh_process_resume"]["post_logits_bit_diffs"],
            "stage7_step4_loss_exact": g5["stages"]["7_fresh_process_resume"]["step4_loss_exact_match"],
            "stage7_wmv_bit_identical": g5["stages"]["7_fresh_process_resume"]["step4_weights_m_v_bit_identical"],
            "stage7_os_fp_mb": g5["stages"]["7_fresh_process_resume"]["mem"]["phys_footprint_mb"],
            "stage7_open_mmaps": g5["stages"]["7_fresh_process_resume"]["open_raw_or_plw_mmaps"],
            "bwd_dx_note": "gate5_qwen7b.py:180 skips r where dy_row[r]==0 (harmless on finite weights; would drop 0*NaN/0*Inf on adversarial non-finite weights).",
        },
        "moonshot_spot_check": {
            "qwen05b_L0_gate_even_mant_frac": round(float(np.mean((q05 & 1) == 0)), 5),
            "qwen7b_L0_gate_even_mant_frac": round(float(np.mean((q7b_g & 1) == 0)), 5),
            "qwen7b_embed_tail_ghost_0220_8220_frac": round(float(np.mean((q7b_emb[150000:152048] == 0x0220) | (q7b_emb[150000:152048] == 0x8220))), 5),
            "qwen7b_L0_q_H_u16": round(ent(q7b_q, 65536), 4),
            "qwen7b_L0_q_H_exp_plus_8": round(ent(exp, 256) + 8.0, 4),
            "qwen7b_L0_q_H_em8_plus_5": round(ent(sym8, 256) + 5.0, 4),
            "qwen7b_L0_q_em8_esc_hi3_ne_3": round(float(np.mean(((exp >> 5) & 0x7) != 3)), 6),
            "qwen7b_L0_q_mxfp4_e8m0_bpw": round(ent(S, 256) / 32.0, 4),
        },
    }


def _run_child(args_list: list[str], out_json: Path) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args_list, "--out", str(out_json)]
    p = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"Audit child failed ({args_list}): {p.stderr[-800:]}")
    return json.loads(out_json.read_text())


def run_all() -> dict:
    out: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print("1/4 Checking rex_core.py:1643 lazy-graph peaks...", flush=True)
    out["lazy_graph_peaks"] = _check_lazy_graph_peaks()
    print(json.dumps(out["lazy_graph_peaks"], indent=2), flush=True)

    print("2/4 Checking MXFP4-E1M7 edge cases...", flush=True)
    out["e1m7_edge_cases"] = _check_e1m7_edge_cases()
    print(json.dumps(out["e1m7_edge_cases"], indent=2), flush=True)

    print("3/4 Checking Gate 5 7B shards/JSON + moonshot spot-check...", flush=True)
    out.update(_check_gate5_and_moonshot())
    print(json.dumps(out["moonshot_spot_check"], indent=2), flush=True)

    print("4/4 Independent PRISM-SPEC exactness + standalone OS footprint...", flush=True)
    out["prism_spec_exactness"] = {}
    out["prism_spec_standalone_mem"] = {}
    with tempfile.TemporaryDirectory(prefix="audit_p3_") as td:
        tmp = Path(td)
        for mk, steps in (("smollm17b", 8), ("qwen7b", 4)):
            for arm in ("mxfp4-e1m7", "bs8"):
                ex = _run_child(["--worker-exact", "--model", mk, "--arm", arm, "--steps", str(steps)], tmp / f"ex_{mk}_{arm}.json")
                out["prism_spec_exactness"][f"{mk}_{arm}"] = ex
                print(f"  exact {mk}/{arm}: verdict={ex['logit_verdict']} diffs={ex['n_bit_diffs']} greedy={ex['greedy_match']} bpw={ex['bits_per_weight']:.3f}", flush=True)
                mm = _run_child(["--worker-mem", "--model", mk, "--arm", arm], tmp / f"mem_{mk}_{arm}.json")
                out["prism_spec_standalone_mem"][f"{mk}_{arm}"] = mm
                print(f"  mem   {mk}/{arm}: fp_load={mm['fp_load_bytes']/1e6:.1f}MB fp_run={mm['fp_run_bytes']/1e6:.1f}MB fp_pk={mm['fp_peak_bytes']/1e6:.1f}MB mmaps={mm['mapped_weight_file_count']} dec={mm['gen_stats']['decode_tok_s']}", flush=True)

    dest = VERIFIER_DIR / "phase3_claims_audit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {dest}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-exact", action="store_true")
    ap.add_argument("--worker-mem", action="store_true")
    ap.add_argument("--model", choices=["smollm17b", "qwen7b"])
    ap.add_argument("--arm", choices=["mxfp4-e1m7", "bs8"])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.worker_exact:
        Path(args.out).write_text(json.dumps(_worker_spec_exact(args.model, args.arm, args.steps)))
        return
    if args.worker_mem:
        Path(args.out).write_text(json.dumps(_worker_spec_mem_only(args.model, args.arm)))
        return
    run_all()


if __name__ == "__main__":
    main()
