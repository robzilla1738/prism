#!/usr/bin/env python3
"""§8 One-Command Prism Adaptive Exact Demo CLI (`HF_HUB_OFFLINE=1`).

Runs BOTH stock MLX BF16 and Prism (`--mode ba12|pav2-ba12|pav2-int6`) in
**isolated fresh subprocesses** (so MLX never inflates Prism's `fp_peak_mb`!),
validates the exactness contract, and prints the live two-counter readout +
latency + TTFT + isolated peak OS footprint + GPU-rail energy.

Note: Byte counters are honestly labeled `software_accounted_buffer_bytes`
(+ `cache_line_128b_est`), and `hw_dram_bytes_status` is read directly from
`exec/hw_counter_probe.json`. Energy is `gpu_rail_only_ioreport_nj`.
`CONTRACT_B_SPEC_EXACT_DECODE_M_LE_8` applies strictly to decode `M <= 8`
(`0` bit diffs vs sequential `M=1` MLX BF16).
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

CLI_DIR = Path(__file__).resolve().parent
EXEC_DIR = CLI_DIR.parent / "exec"
REPO_ROOT = CLI_DIR.parents[3]
PROMPTS_JSON = REPO_ROOT / "lab/living_weights/prism_spec/prompts_tokenized.json"
for _p in (EXEC_DIR, REPO_ROOT / "lab/living_weights/metal"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ba12_core import Ba12Runner  # noqa: E402
from ba12_llm import _footprint_self, cache_dir_for as ba12_cache_dir, forward_ba12, load_model_ba12, pack_model_ba12  # noqa: E402
from diagnose_energy_prefill import GpuTelemetry  # noqa: E402
from e1m7_ba_core import PrismAdaptV2Runner  # noqa: E402
from hf_loader import forward_hf_mlx, load_hf_model_mlx  # noqa: E402
from living_llm import MODEL_SPECS  # noqa: E402
from prism_adapt_v2 import cache_dir_for as pav2_cache_dir, load_model_pav2, pack_model_pav2, resolve_model_dir, spec_generate  # noqa: E402


def _hw_dram_status() -> str:
    p = EXEC_DIR / "hw_counter_probe.json"
    if p.exists():
        return str(json.loads(p.read_text()).get("hw_dram_bytes_status", "UNVERIFIED_UNPRIVILEGED"))
    return "UNVERIFIED_UNPRIVILEGED"


def _get_prompt(tag: str, name: str) -> list[int]:
    data = json.loads(PROMPTS_JSON.read_text())
    grp = "smollm17b" if "smollm" in tag else "qwen7b"
    src = data[grp] if grp in data else data["prompts"][grp]
    return list(src[name])


def _run_mlx_worker(src_path: Path, prompts: dict[str, list[int]], gen_tokens: int, out_path: Path) -> None:
    tel = GpuTelemetry()
    m, cfg, orig_b = load_hf_model_mlx(src_path)
    lg, kv = forward_hf_mlx(mx.array([prompts["easy"][:8]], dtype=mx.uint32), m, cfg)
    mx.eval(lg); mx.synchronize()
    res = {}; seqs = {}
    for label, ids in prompts.items():
        s0 = tel.snap(); tp = time.perf_counter()
        lg, kv = forward_hf_mlx(mx.array([ids], dtype=mx.uint32), m, cfg)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); mx.synchronize()
        ttft_ms = (time.perf_counter() - tp) * 1000.0
        seq = [tok]; td = time.perf_counter()
        for st in range(gen_tokens - 1):
            lg, kv = forward_hf_mlx(mx.array([[tok]], dtype=mx.uint32), m, cfg, kv, len(ids) + st)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq.append(tok)
        mx.synchronize(); dec_ms = (time.perf_counter() - td) * 1000.0
        d = tel.delta(s0, tel.snap())
        seqs[label] = seq
        res[label] = {
            "ttft_ms": round(ttft_ms, 2), "dec_ms": round(dec_ms, 2),
            "decode_tok_s": round((gen_tokens - 1) / (dec_ms / 1e3), 2),
            "software_accounted_buffer_bytes": orig_b * (gen_tokens - 1),
            "sw_gb_per_tok": round(orig_b / 1e9, 3),
            "gpu_mj_per_tok": round((d["gpu_j"] / max(1, gen_tokens - 1)) * 1000.0, 2),
            "p13_pct": round(d.get("pstate_pct_active", {}).get("P13", 0.0), 1),
        }
        del kv
    fp = _footprint_self()
    del m; gc.collect(); mx.clear_cache()
    out_path.write_text(json.dumps({
        "orig_bytes": orig_b,
        "seqs": seqs,
        "mlx": {"prompts": res, "fp_peak_mb": fp["fp_peak_mb"], "fp_run_mb": fp["fp_run_mb"]},
    }))


def _run_prism_worker(tag: str, src: Path, mode: str, prompts: dict[str, list[int]], gen_tokens: int, draft_k: int, ref_path: Path, out_path: Path) -> None:
    ref_seqs = json.loads(ref_path.read_text())["seqs"]
    tel = GpuTelemetry(); prism_prompts = {}; exact_ok = {}
    if mode == "ba12":
        if not (ba12_cache_dir(tag) / "ba12_manifest.json").exists():
            pack_model_ba12(tag)
        m, orig_b, res_b = load_model_ba12(tag)
        _, cfg = MODEL_SPECS[tag]
        runner = Ba12Runner("layer-exact")
        lg_w, _ = forward_ba12(mx.array([prompts["easy"][:8]], dtype=mx.uint32), m, runner, cfg)
        mx.eval(lg_w); mx.synchronize()
        for label, ids in prompts.items():
            s0 = tel.snap(); tp = time.perf_counter()
            lg, kv = forward_ba12(mx.array([ids], dtype=mx.uint32), m, runner, cfg)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); mx.synchronize()
            ttft_ms = (time.perf_counter() - tp) * 1000.0
            seq = [tok]; td = time.perf_counter()
            for st in range(gen_tokens - 1):
                lg, kv = forward_ba12(mx.array([[tok]], dtype=mx.uint32), m, runner, cfg, kv, len(ids) + st)
                tok = int(mx.argmax(lg[:, -1, :], axis=-1).item()); seq.append(tok)
            mx.synchronize(); dec_ms = (time.perf_counter() - td) * 1000.0
            d = tel.delta(s0, tel.snap())
            exact_ok[label] = (seq == ref_seqs[label])
            prism_prompts[label] = {
                "greedy_exact": exact_ok[label], "ttft_ms": round(ttft_ms, 2), "dec_ms": round(dec_ms, 2),
                "decode_tok_s": round((gen_tokens - 1) / (dec_ms / 1e3), 2),
                "E_tau": 1.0,
                "software_accounted_buffer_bytes": res_b * (gen_tokens - 1),
                "bytes_orig_bf16": orig_b * (gen_tokens - 1),
                "sw_gb_per_tok": round(res_b / 1e9, 3),
                "byte_ratio_vs_bf16": round(res_b / orig_b, 4),
                "lmh_fallbacks": 0, "lmh_mean_surv": 0.0,
                "gpu_mj_per_tok": round((d["gpu_j"] / max(1, gen_tokens - 1)) * 1000.0, 2),
                "p13_pct": round(d.get("pstate_pct_active", {}).get("P13", 0.0), 1),
            }
        contract = "CONTRACT_B_LAYER_EXACT"
        contract_scope = "layer-exact: 0 bit diffs vs stock MLX BF16 across decode & layer-slab prefill"
    else:
        lmh = "int6" if mode == "pav2-int6" else "ba12"
        if not (pav2_cache_dir(tag, lmh) / "pav2_manifest.json").exists():
            pack_model_pav2(tag, src, lmh)
        m, cfg, orig_b, res_b = load_model_pav2(tag, src, lmh)
        runner = PrismAdaptV2Runner(track_bytes=True)
        spec_generate(prompts["easy"][:12], m, runner, cfg, 8, draft_k=draft_k)
        for label, ids in prompts.items():
            s0 = tel.snap()
            seq, st = spec_generate(ids, m, runner, cfg, gen_tokens, draft_k=draft_k)
            d = tel.delta(s0, tel.snap())
            exact_ok[label] = (seq == ref_seqs[label])
            prism_prompts[label] = {
                "greedy_exact": exact_ok[label],
                "ttft_ms": st["ttft_ms"], "dec_ms": st["dec_ms"],
                "decode_tok_s": st["decode_tok_s"], "E_tau": st["E_tau"],
                "software_accounted_buffer_bytes": st["bytes_prism_total"],
                "bytes_orig_bf16": st["bytes_orig_bf16"],
                "sw_gb_per_tok": st["prism_gb_per_tok"],
                "byte_ratio_vs_bf16": st["byte_ratio_vs_bf16"],
                "lmh_fallbacks": st["lmh_fallbacks"], "lmh_mean_surv": st["lmh_mean_surv"],
                "gpu_mj_per_tok": round((d["gpu_j"] / max(1, gen_tokens - 1)) * 1000.0, 2),
                "p13_pct": round(d.get("pstate_pct_active", {}).get("P13", 0.0), 1),
            }
        if lmh == "int6":
            contract = "CONTRACT_A_ADAPTIVE_EXACT"
            contract_scope = "decode M<=8 adaptive exact argmax (full-verify fallback on any bound/non-finite flag)"
        else:
            contract = "CONTRACT_B_SPEC_EXACT_DECODE_M_LE_8"
            contract_scope = "decode M<=8: 0 bit diffs vs sequential M=1 MLX BF16 (layer-slab prefill exact for M>8)"

    fp = _footprint_self()
    out_path.write_text(json.dumps({
        "contract": contract,
        "contract_scope": contract_scope,
        "all_exact": all(exact_ok.values()),
        "orig_bytes": orig_b,
        "resident_bytes": res_b,
        "prism": {"prompts": prism_prompts, "fp_peak_mb": fp["fp_peak_mb"], "fp_run_mb": fp["fp_run_mb"]},
    }))


def main() -> None:
    ap = argparse.ArgumentParser(description="Prism Living Weights — Offline Adaptive Exact Demo")
    ap.add_argument("--model", default="smollm17b", help="MODEL_SPECS key (qwen, smollm17b, qwen7b)")
    ap.add_argument("--model-dir", default="", help="Optional local HF safetensors directory")
    ap.add_argument("--mode", choices=["ba12", "pav2-ba12", "pav2-int6"], default="pav2-ba12")
    ap.add_argument("--prompt-easy", default="code")
    ap.add_argument("--prompt-hard", default="prose")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--_role", choices=["", "mlx", "prism"], default="")
    ap.add_argument("--_ref-tmp", default="")
    ap.add_argument("--_out-tmp", default="")
    args = ap.parse_args()

    tag, src = resolve_model_dir(args.model, args.model_dir)
    prompts = {"easy": _get_prompt(tag, args.prompt_easy), "hard": _get_prompt(tag, args.prompt_hard)}
    if args._role == "mlx":
        _run_mlx_worker(src, prompts, args.gen_tokens, Path(args._out_tmp))
        return
    if args._role == "prism":
        _run_prism_worker(tag, src, args.mode, prompts, args.gen_tokens, args.draft_k, Path(args._ref_tmp), Path(args._out_tmp))
        return

    hw_status = _hw_dram_status()
    print(f"=== PRISM ADAPTIVE DEMO | model={tag} | mode={args.mode} | gen={args.gen_tokens} ===")
    print(f"  hw_dram_bytes_status : {hw_status}")
    print("  energy_scope         : gpu_rail_only_ioreport_nj (whole_system_power=UNVERIFIED_UNPRIVILEGED)")
    print("  isolation            : separate fresh subprocesses for MLX and Prism (independent fp_peak)")

    env = dict(os.environ, HF_HUB_OFFLINE="1")
    with tempfile.TemporaryDirectory(prefix="prism_demo_") as td:
        mlx_tmp = Path(td) / "mlx.json"
        prism_tmp = Path(td) / "prism.json"
        base_cmd = [
            sys.executable, __file__,
            "--model", args.model, "--model-dir", args.model_dir,
            "--mode", args.mode,
            "--prompt-easy", args.prompt_easy, "--prompt-hard", args.prompt_hard,
            "--gen-tokens", str(args.gen_tokens), "--draft-k", str(args.draft_k),
        ]
        subprocess.run(base_cmd + ["--_role", "mlx", "--_out-tmp", str(mlx_tmp)], check=True, env=env)
        subprocess.run(base_cmd + ["--_role", "prism", "--_ref-tmp", str(mlx_tmp), "--_out-tmp", str(prism_tmp)], check=True, env=env)
        mlx_data = json.loads(mlx_tmp.read_text())
        prism_data = json.loads(prism_tmp.read_text())

    mlx_out = mlx_data["mlx"]
    prism_out = prism_data["prism"]
    orig_b = prism_data["orig_bytes"]
    res_b = prism_data["resident_bytes"]
    contract = prism_data["contract"]
    contract_scope = prism_data["contract_scope"]
    all_exact = prism_data["all_exact"]

    print(f"\n  Exactness contract   : {contract} | all_exact={all_exact}")
    print(f"  Contract scope       : {contract_scope}")
    print(f"  Resident weights     : {res_b/1e6:.1f} MB ({res_b*16/orig_b:.3f} b/w) vs BF16 {orig_b/1e6:.1f} MB")
    print(f"  OS peak (isolated)   : Prism {prism_out['fp_peak_mb']:.1f} MB vs MLX {mlx_out['fp_peak_mb']:.1f} MB")
    print("\n  --- LIVE TWO-COUNTER READOUT (software_accounted_buffer_bytes, NOT hw DRAM!) ---")
    for label, p_name in (("easy", args.prompt_easy), ("hard", args.prompt_hard)):
        mr = mlx_out["prompts"][label]; pr = prism_out["prompts"][label]
        print(
            f"  [{label:4s}:{p_name:7s}] exact={pr['greedy_exact']} | "
            f"orig_bf16={pr['bytes_orig_bf16']/1e9:.2f} GB -> prism_sw={pr['software_accounted_buffer_bytes']/1e9:.2f} GB "
            f"({pr['byte_ratio_vs_bf16']:.3f}x, {pr['sw_gb_per_tok']:.2f} GB/t) | "
            f"fb={pr['lmh_fallbacks']} surv={pr['lmh_mean_surv']} | "
            f"{pr['decode_tok_s']:.2f} vs MLX {mr['decode_tok_s']:.2f} t/s ({pr['decode_tok_s']/mr['decode_tok_s']:.2f}x) | "
            f"TTFT {pr['ttft_ms']:.1f} vs {mr['ttft_ms']:.1f} ms | "
            f"GPU {pr['gpu_mj_per_tok']:.1f} vs {mr['gpu_mj_per_tok']:.1f} mJ/t (P13={pr['p13_pct']:.1f}%)"
        )

    out = {
        "model": tag, "mode": args.mode,
        "contract": contract, "contract_scope": contract_scope,
        "isolated_subprocesses": True,
        "all_exact": all_exact,
        "hw_dram_bytes_status": hw_status,
        "energy_scope": "gpu_rail_only_ioreport_nj",
        "whole_system_power": "UNVERIFIED_UNPRIVILEGED",
        "orig_bytes": orig_b, "resident_bytes": res_b, "bpw": round(res_b * 16.0 / orig_b, 3),
        "mlx": mlx_out, "prism": prism_out,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2))
        print(f"\n  Saved JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
