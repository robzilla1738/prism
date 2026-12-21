#!/usr/bin/env python3
"""Build standalone §7 Separate Lossy Quality/Cost/Speed Chart (lossy_chart.{json,md}).

Measures `mlx_bf16` (exact ref), `mlx_q8` (affine g=64 8b), `mlx_q4` (affine g=64 4b),
and `mlx_mxfp4` (mode='mxfp4' g=32 4b) at BOTH batch=1 and batch=4 on SmolLM2-1.7B-Instruct
and Qwen2.5-7B-Instruct (6 prompts x 64 tokens, prefill M=14/128/2048, live IOReport
GPU Energy raw + above_idle + GPUPH P13%). Never places lossy rows on exact leaderboards.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

THIS_DIR = Path(__file__).resolve().parent
RUNNER = THIS_DIR / "baselines_runner.py"
PY_LW = str(Path(__file__).resolve().parents[5] / ".venv-lw/bin/python")


def _run_arm(model: str, arm: str, bs: int, gen_tokens: int, ref_dir: Path, save_ref: bool) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_p = Path(tf.name)
    cmd = [
        PY_LW, str(RUNNER),
        "--model", model,
        "--arm", arm,
        "--batch-size", str(bs),
        "--prompt-set", "6",
        "--gen-tokens", str(gen_tokens),
        "--prefill-lens", "14,128,2048" if bs == 1 else "14,128",
        "--measure-energy",
        "--out", str(out_p),
    ]
    if save_ref:
        cmd += ["--save-ref-dir", str(ref_dir)]
    elif bs == 1:
        cmd += ["--ref-dir", str(ref_dir)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        d = json.loads(out_p.read_text())
    finally:
        out_p.unlink(missing_ok=True)
    d.pop("gen_by_prompt", None)
    return d


def _breakeven_requests(convert_s: float, ref_req_ms: float, cand_req_ms: float) -> float | None:
    saved_ms = ref_req_ms - cand_req_ms
    if saved_ms <= 0 or convert_s <= 0:
        return None
    return round((convert_s * 1000.0) / saved_ms, 1)


def _summarize_row(b1: dict[str, Any], b4: dict[str, Any], ref_b1: dict[str, Any]) -> dict[str, Any]:
    ea = b1.get("exact_audit")
    lcmp = ea["prompt_logits_vs_ref"] if ea else None
    be = _breakeven_requests(b1["convert_s"], ref_b1["total_request_ms"], b1["total_request_ms"])
    return {
        "arm": b1["arm"],
        "exactness_contract": b1["exactness_contract"],
        "bpw": b1["bpw_total"],
        "saved_pct": b1["saved_pct"],
        "load_s": b1["load_s"],
        "convert_s": b1["convert_s"],
        "cold_ttft_ms": b1["cold_ttft_ms"],
        "warm_ttft_ms": b1["warm_ttft_ms"],
        "total_request_ms": b1["total_request_ms"],
        "breakeven_requests_vs_bf16": be,
        "prefill_14_ms": b1["prefill_14_ms"],
        "prefill_128_ms": b1["prefill_128_ms"],
        "prefill_2048_ms": b1["prefill_2048_ms"],
        "batch1_tok_s": b1["batch1_tok_s"],
        "batch4_tok_s": b4["batch4_tok_s"],
        "batch4_per_stream_tok_s": b4["per_stream_tok_per_s"],
        "fp_run_mb": round(b1["fp_run_bytes"] / 1e6, 2),
        "fp_peak_mb": round(b1["fp_peak_bytes"] / 1e6, 2),
        "fp_peak_gib": round(b1["fp_peak_bytes"] / (1024**3), 3),
        "gpu_mj_per_tok_raw": b1["gpu_mj_per_tok_raw"],
        "gpu_mj_per_tok_above_idle": b1["gpu_mj_per_tok_above_idle"],
        "p13_pct": b1["p13_pct"],
        "batch4_gpu_mj_raw": b4["gpu_mj_per_tok_raw"],
        "prompt_top1_agree_pct": lcmp["top1_agree_pct"] if lcmp else 100.0,
        "prompt_min_cosine": round(lcmp["min_cosine"], 6) if lcmp else 1.0,
        "prompt_max_abs": round(lcmp["max_abs_diff"], 4) if lcmp else 0.0,
        "greedy_exact_all_prompts": ea["greedy_exact_all_prompts"] if ea else True,
        "greedy_token_agree_pct": ea["greedy_token_agree_pct"] if ea else 100.0,
        "swapouts_delta": b1["swapouts_delta"],
        "loadavg_before": b1["loadavg_before"],
        "loadavg_after": b1["loadavg_after"],
    }


def main() -> None:
    models = ("smollm17b", "qwen7b")
    arms = ("mlx_bf16", "mlx_q8", "mlx_q4", "mlx_mxfp4")
    gen_tokens = 64
    out: dict[str, Any] = {
        "note": "SEPARATE LOSSY CHART — lossy arms are NEVER eligible for Contract A or Contract B exact leaderboards.",
        "energy_scope": "gpu_rail_only_ioreport_nj (whole_system_power = UNVERIFIED_UNPRIVILEGED)",
        "gen_tokens": gen_tokens,
        "prompts": 6,
        "models": {},
    }
    for mk in models:
        with tempfile.TemporaryDirectory(prefix=f"lw-lossy-chart-{mk}-") as td:
            rdir = Path(td)
            ref_b1 = _run_arm(mk, "mlx_bf16", 1, gen_tokens, rdir, save_ref=True)
            ref_b4 = _run_arm(mk, "mlx_bf16", 4, gen_tokens, rdir, save_ref=False)
            rows = [_summarize_row(ref_b1, ref_b4, ref_b1)]
            for arm in arms[1:]:
                b1 = _run_arm(mk, arm, 1, gen_tokens, rdir, save_ref=False)
                b4 = _run_arm(mk, arm, 4, gen_tokens, rdir, save_ref=False)
                rows.append(_summarize_row(b1, b4, ref_b1))
            out["models"][mk] = rows

    (THIS_DIR / "lossy_chart.json").write_text(json.dumps(out, indent=2))

    lines = [
        "# Separate Lossy Quality / Cost / Speed Chart (Apple M5 Max, `mlx==0.33.0`)",
        "",
        "> **Strict separation (§7):** Lossy quantized baselines (`mlx_q8`, `mlx_q4`, `mlx_mxfp4`) **fail Contract A & Contract B** and are NEVER ranked on exact leaderboards. Shown strictly for quality/memory/cost/speed context.",
        "> **Energy scope:** `gpu_rail_only_ioreport_nj` (`raw / above_idle` + `GPUPH P13%`); `whole_system_power = UNVERIFIED_UNPRIVILEGED`. `HF_HUB_OFFLINE=1`, `0 B` downloaded. Units: decimal `MB = 10^6 B`, binary `GiB = 2^30 B`.",
        "",
    ]
    for mk, rows in out["models"].items():
        lines += [
            f"## `{mk}` (6 prompts × {gen_tokens} tok, single fresh-process runs)",
            "",
            "| Arm | `b/w` | `fp_peak` (MB / GiB) | Load / Conv (`s`) | BE reqs | Cold / Warm TTFT (`ms`) | `pf14/128/2k` (`ms`) | `b=1` / `b=4` (`t/s`) | GPU `mJ/t` raw / >idle (`P13%`) | `top1%` / `cos` / `max_abs` | Greedy % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            be = "—" if r["breakeven_requests_vs_bf16"] is None else f"{r['breakeven_requests_vs_bf16']:.1f}"
            pf = f"{r['prefill_14_ms']} / {r['prefill_128_ms']} / {r['prefill_2048_ms']}"
            mj = f"{r['gpu_mj_per_tok_raw']} / {r['gpu_mj_per_tok_above_idle']} ({r['p13_pct']}%)"
            qual = f"{r['prompt_top1_agree_pct']:.1f}% / {r['prompt_min_cosine']:.4f} / {r['prompt_max_abs']:.2f}"
            lines.append(
                f"| `{r['arm']}` | {r['bpw']:.3f} | {r['fp_peak_mb']:.1f} / {r['fp_peak_gib']:.2f} | {r['load_s']:.2f} / {r['convert_s']:.2f} | {be} | {r['cold_ttft_ms']:.1f} / {r['warm_ttft_ms']:.1f} | {pf} | {r['batch1_tok_s']:.1f} / {r['batch4_tok_s']:.1f} | {mj} | {qual} | {r['greedy_token_agree_pct']:.2f}% |"
            )
        lines.append("")
    lines += [
        "### Reference Exact Context (`@auditor #123`, `pairs=10`, separate run)",
        "- `Qwen2.5-7B`: `ba12_g4_lex` (Contract B, `12.028 b/w`, `11.78 GiB`, `42.95 t/s`, `284.8/266.3 mJ/t`, `P13=3.0%`), `prism_spec_e1m7` (Contract B, `13.007 b/w`, `11.86 GiB`, `54.38 t/s`, `849.8/833.2 mJ/t`, `P13=8.9%`), `binade_r4_official` (`0.32.2`, `12.072 b/w`, `13.75 GB`, `40.19 t/s`).",
        "- `SmolLM2-1.7B`: `ba12_g4_lex` (`136.87 t/s`, `3.41 GiB`, `91.0/88.8 mJ/t`), `prism_spec_e1m7` (`147.71 t/s`, `3.36 GiB`, `347.6/345.6 mJ/t`).",
        "",
    ]
    (THIS_DIR / "lossy_chart.md").write_text("\n".join(lines))
    print("Wrote lossy_chart.json and lossy_chart.md")


if __name__ == "__main__":
    main()
