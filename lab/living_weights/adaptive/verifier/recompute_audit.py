"""Programmatically recompute headline claims across five Living Weights reports from raw JSON/CSV."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = LAB_DIR.parents[1]
OUT_DIR = Path(__file__).resolve().parent

GIB = 1024**3
MIB = 1024**2
GB = 10**9
MB = 10**6


def _load(rel_path: str) -> Any:
    return json.loads((LAB_DIR / rel_path).read_text())


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "iqr": float(q3 - q1),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def _boot_paired_ratio(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261221,
) -> dict[str, float]:
    ratios = np.asarray([b / a for a, b in zip(a_vals, b_vals)], dtype=np.float64)
    log_r = np.log(ratios)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(log_r), size=(n_resamples, len(log_r)))
    boot = np.exp(np.mean(log_r[idx], axis=1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "median_ratio": float(np.median(ratios)),
        "geomean_ratio": float(math.exp(float(np.mean(log_r)))),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def _check(
    findings: list[dict[str, Any]],
    doc: str,
    claim_id: str,
    reported: Any,
    recomputed: Any,
    *,
    kind: str = "exact",
    tol: float = 0.0,
    note: str = "",
) -> None:
    if isinstance(reported, (int, float)) and isinstance(recomputed, (int, float)):
        diff = float(recomputed) - float(reported)
        ok = abs(diff) <= tol
    else:
        diff = None
        ok = reported == recomputed
    status = "MATCH" if ok else kind
    findings.append(
        {
            "doc": doc,
            "claim_id": claim_id,
            "status": status,
            "reported": reported,
            "recomputed": recomputed,
            "diff": diff,
            "note": note,
        }
    )


def _group_paired_raw(raw_samples: list[dict[str, Any]], arm_key: str = "arm") -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in raw_samples:
        grouped.setdefault(row[arm_key], []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["pair_idx"])
    return grouped


def audit_phase3_scorecard(findings: list[dict[str, Any]]) -> dict[str, Any]:
    doc = "verifier/phase3_final_scorecard.md"
    raw_audit: dict[str, Any] = {}

    qwen = _load("verifier/paired_results/phase3_qwen7b_main.json")
    raw_audit["qwen7b_main_contaminated"] = qwen["contaminated"]
    raw_audit["qwen7b_main_loadavg_pre"] = qwen["env_pre"]["loadavg"][0]
    raw_audit["qwen7b_main_loadavg_post"] = qwen["env_post"]["loadavg"][0]
    q_rows = _group_paired_raw(qwen["raw_samples"])
    q_max_swap = max(r.get("swapouts_delta", 0) for r in qwen["raw_samples"])
    _check(findings, doc, "qwen7b_max_swapouts", 0, q_max_swap)

    # Verify raw_samples -> summary consistency and scorecard citations.
    q_expected = {
        "mlx_bf16": ("mlx_bf16", 29.36, 0.23, None, None, None, 16427.3, 211.5, 181.5),
        "prism_rex4_lbf": ("mlx_bf16", 39.91, 0.26, 1.353, 1.351, 1.369, 12381.7, 896.9, 874.8),
        "prism_rex3_lbf": ("mlx_bf16", 34.14, 2.26, 1.158, 0.962, 1.167, 11640.9, 1182.8, 1157.1),
        "prism_rex4_lex": ("mlx_bf16", 40.33, 0.32, 1.367, 1.356, 1.375, 12479.4, 944.8, 923.0),
        "prism_rex3_lex": ("mlx_bf16", 32.79, 0.58, 1.109, 1.037, 1.157, 11938.6, 1117.7, 1090.9),
        "bf16_0322_wired": ("mlx_bf16", 29.33, 0.08, 0.997, 0.995, 1.007, 16427.1, 210.8, 180.8),
        "binade_r4_official": ("bf16_0322_wired", 36.28, 0.61, 1.239, 1.224, 1.248, 13982.4, 805.0, 780.6),
        "bf16_0324": ("mlx_bf16", 29.39, 0.14, 0.998, 0.996, 1.003, 16427.3, 209.1, 179.2),
        "nf12": ("bf16_0324", 38.97, 0.51, 1.326, 1.314, 1.336, 15201.5, 369.6, 347.1),
        "mlx_q8": ("mlx_bf16", 53.11, 0.66, 1.800, 1.797, 1.825, 9527.5, 233.9, 217.4),
        "mlx_q4": ("mlx_bf16", 90.98, 0.81, 3.082, 3.073, 3.106, 5756.4, 245.8, 236.0),
    }
    raw_audit["qwen7b_ratios"] = {}
    for arm, (base, tps, iqr, rep_r, rep_lo, rep_hi, pk_mb, gpu_raw, gpu_ai) in q_expected.items():
        st_tps = _stats([r["decode_tok_per_s"] for r in q_rows[arm]])
        st_pk = _stats([r["fp_peak_bytes"] / MB for r in q_rows[arm]])
        st_g_raw = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in q_rows[arm]])
        st_g_ai = _stats([r["gpu_j_per_tok_above_idle"] * 1000.0 for r in q_rows[arm]])
        _check(findings, doc, f"qwen7b.{arm}.decode_tps_med", tps, round(st_tps["median"], 4), kind="ROUNDING", tol=0.006)
        _check(findings, doc, f"qwen7b.{arm}.decode_tps_iqr", iqr, round(st_tps["iqr"], 4), kind="ROUNDING", tol=0.006)
        _check(findings, doc, f"qwen7b.{arm}.fp_peak_mb_med", pk_mb, round(st_pk["median"], 2), kind="ROUNDING", tol=0.06)
        _check(findings, doc, f"qwen7b.{arm}.gpu_mj_raw_med", gpu_raw, round(st_g_raw["median"], 2), kind="ROUNDING", tol=0.06)
        _check(findings, doc, f"qwen7b.{arm}.gpu_mj_above_idle_med", gpu_ai, round(st_g_ai["median"], 2), kind="ROUNDING", tol=0.06)
        if rep_r is not None:
            ci = _boot_paired_ratio(
                [r["decode_tok_per_s"] for r in q_rows[base]],
                [r["decode_tok_per_s"] for r in q_rows[arm]],
            )
            raw_audit["qwen7b_ratios"][arm] = ci
            matches_med = abs(ci["median_ratio"] - rep_r) <= 0.001
            matches_geo = abs(ci["geomean_ratio"] - rep_r) <= 0.001
            _check(
                findings,
                doc,
                f"qwen7b.{arm}.ratio_vs_{base}_point",
                rep_r,
                round(ci["median_ratio"], 4),
                kind="STAT_CHOICE" if matches_geo and not matches_med else "ARITHMETIC",
                tol=0.0006,
                note=f"geomean={ci['geomean_ratio']:.4f}, median={ci['median_ratio']:.4f}, ratio_of_medians={st_tps['median']/_stats([r['decode_tok_per_s'] for r in q_rows[base]])['median']:.4f}",
            )
            _check(findings, doc, f"qwen7b.{arm}.ci95_low", rep_lo, round(ci["ci95_low"], 4), kind="CI_DIFF", tol=0.0006)
            _check(findings, doc, f"qwen7b.{arm}.ci95_high", rep_hi, round(ci["ci95_high"], 4), kind="CI_DIFF", tol=0.0006)

    # Check qwen7b max fp_peak_bytes for rex4_lex vs 12.5 GiB claim.
    rex4_lex_pk_max = max(r["fp_peak_bytes"] for r in q_rows["prism_rex4_lex"])
    raw_audit["qwen7b_rex4_lex_fp_peak_max_bytes"] = rex4_lex_pk_max
    _check(
        findings,
        doc,
        "qwen7b.rex4_lex.fp_peak_max_under_12p5_gib",
        True,
        rex4_lex_pk_max < 12.5 * GIB,
        note=f"max={rex4_lex_pk_max:,} B ({rex4_lex_pk_max/GB:.4f} GB, {rex4_lex_pk_max/GIB:.4f} GiB) vs 12.5 GiB={int(12.5*GIB):,} B",
    )

    # Check SmolLM2-1.7B phase3_smollm17b_main.
    sm = _load("verifier/paired_results/phase3_smollm17b_main.json")
    raw_audit["smollm17b_main_contaminated"] = sm["contaminated"]
    sm_rows = _group_paired_raw(sm["raw_samples"])
    for arm, base, rep_tps, rep_r, rep_lo, rep_hi, rep_gpu in [
        ("prism_rex4_lbf", "mlx_bf16", 123.01, 1.211, 1.194, 1.228, 228.7),
        ("prism_rex3_lbf", "mlx_bf16", 108.30, 1.081, 1.045, 1.091, 316.5),
        ("binade_r4_official", "bf16_0322_wired", 108.03, 1.083, 1.056, 1.089, 278.3),
        ("nf12", "bf16_0324", 124.07, 1.222, 1.209, 1.229, 137.0),
    ]:
        st = _stats([r["decode_tok_per_s"] for r in sm_rows[arm]])
        ci = _boot_paired_ratio(
            [r["decode_tok_per_s"] for r in sm_rows[base]],
            [r["decode_tok_per_s"] for r in sm_rows[arm]],
        )
        sg = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in sm_rows[arm]])
        _check(findings, doc, f"smollm17b.{arm}.decode_tps_med", rep_tps, round(st["median"], 4), kind="ROUNDING", tol=0.006)
        _check(
            findings, doc, f"smollm17b.{arm}.ratio_point", rep_r, round(ci["median_ratio"], 4),
            kind="ARITHMETIC", tol=0.0006, note=f"geomean={ci['geomean_ratio']:.4f}, median={ci['median_ratio']:.4f}",
        )
        _check(findings, doc, f"smollm17b.{arm}.ci95_low", rep_lo, round(ci["ci95_low"], 4), kind="CI_DIFF", tol=0.0006)
        _check(findings, doc, f"smollm17b.{arm}.ci95_high", rep_hi, round(ci["ci95_high"], 4), kind="CI_DIFF", tol=0.0006)
        _check(findings, doc, f"smollm17b.{arm}.gpu_mj_raw_med", rep_gpu, round(sg["median"], 2), kind="ROUNDING", tol=0.06)

    # Check phase3_prism_spec_qwen7b (uncached pre-veto-lift) and cached addendum.
    ps_unc = _load("verifier/paired_results/phase3_prism_spec_qwen7b.json")
    raw_audit["prism_spec_qwen7b_uncached_contaminated"] = ps_unc["contaminated"]
    pu_rows = _group_paired_raw(ps_unc["raw_samples"])
    pu_mlx = pu_rows["mlx_bf16"]
    pu_e1 = pu_rows["mxfp4_e1m7_cg70"]
    ci_pu_agg = _boot_paired_ratio([r["agg_tok_per_s"] for r in pu_mlx], [r["agg_tok_per_s"] for r in pu_e1])
    ci_pu_code = _boot_paired_ratio([r["code_tok_per_s"] for r in pu_mlx], [r["code_tok_per_s"] for r in pu_e1])
    _check(findings, doc, "ps_uncached.qwen7b_e1m7_cg70.agg_ratio", 1.488, round(ci_pu_agg["median_ratio"], 4), kind="ARITHMETIC", tol=0.0006, note=f"geomean={ci_pu_agg['geomean_ratio']:.4f}")
    _check(findings, doc, "ps_uncached.qwen7b_e1m7_cg70.code_ratio", 1.962, round(ci_pu_code["median_ratio"], 4), kind="ARITHMETIC", tol=0.0006, note=f"geomean={ci_pu_code['geomean_ratio']:.4f}")

    # Cached addendum (VETO #2 lifted).
    ps_cac = _load("verifier/paired_results/phase3_prism_spec_cached_qwen7b.json")
    raw_audit["prism_spec_cached_qwen7b_contaminated"] = ps_cac["contaminated"]
    raw_audit["prism_spec_cached_qwen7b_loadavg_pre"] = ps_cac["env_pre"]["loadavg"][0]
    pc_rows = _group_paired_raw(ps_cac["raw_samples"])
    pc_mlx = pc_rows["mlx_bf16"]
    pc_e1 = pc_rows["mxfp4-e1m7"]
    pc_bs8 = pc_rows["bs8"]
    st_pc_e1_agg = _stats([r["agg_tok_per_s"] for r in pc_e1])
    st_pc_e1_pk = _stats([r["fp_peak_bytes"] / MB for r in pc_e1])
    st_pc_e1_g_raw = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in pc_e1])
    st_pc_e1_g_ai = _stats([r["gpu_j_per_tok_above_idle"] * 1000.0 for r in pc_e1])
    ci_pc_agg = _boot_paired_ratio([r["agg_tok_per_s"] for r in pc_mlx], [r["agg_tok_per_s"] for r in pc_e1])
    ci_pc_code = _boot_paired_ratio([r["code_tok_per_s"] for r in pc_mlx], [r["code_tok_per_s"] for r in pc_e1])
    ci_pc_math = _boot_paired_ratio([r["math_tok_per_s"] for r in pc_mlx], [r["math_tok_per_s"] for r in pc_e1])
    raw_audit["ps_cached_qwen7b_e1m7_agg_ci"] = ci_pc_agg
    _check(findings, doc, "ps_cached.qwen7b_e1m7.agg_tps_med", 45.73, round(st_pc_e1_agg["median"], 4), kind="ROUNDING", tol=0.006)
    _check(findings, doc, "ps_cached.qwen7b_e1m7.fp_peak_mb_med", 12832.4, round(st_pc_e1_pk["median"], 2), kind="ROUNDING", tol=0.06)
    _check(findings, doc, "ps_cached.qwen7b_e1m7.agg_ratio_med_vs_geo", 1.563, round(ci_pc_agg["median_ratio"], 4), kind="STAT_CHOICE", tol=0.0006, note=f"geomean={ci_pc_agg['geomean_ratio']:.4f}, median={ci_pc_agg['median_ratio']:.4f}")
    _check(findings, doc, "ps_cached.qwen7b_e1m7.agg_ci95_low", 1.525, round(ci_pc_agg["ci95_low"], 4), kind="CI_DIFF", tol=0.0006)
    _check(findings, doc, "ps_cached.qwen7b_e1m7.agg_ci95_high", 1.618, round(ci_pc_agg["ci95_high"], 4), kind="CI_DIFF", tol=0.0006)
    _check(findings, doc, "ps_cached.qwen7b_e1m7.code_ratio", 1.866, round(ci_pc_code["median_ratio"], 4), kind="STAT_CHOICE", tol=0.0006, note=f"geomean={ci_pc_code['geomean_ratio']:.4f}, median={ci_pc_code['median_ratio']:.4f}")
    _check(findings, doc, "ps_cached.qwen7b_e1m7.math_ratio", 1.681, round(ci_pc_math["median_ratio"], 4), kind="STAT_CHOICE", tol=0.0006, note=f"geomean={ci_pc_math['geomean_ratio']:.4f}, median={ci_pc_math['median_ratio']:.4f}")
    _check(findings, doc, "ps_cached.qwen7b_e1m7.gpu_mj_raw", 739.8, round(st_pc_e1_g_raw["median"], 2), kind="ROUNDING", tol=0.06)
    _check(findings, doc, "ps_cached.qwen7b_e1m7.gpu_mj_above_idle", 714.1, round(st_pc_e1_g_ai["median"], 2), kind="ROUNDING", tol=0.06)
    _check(findings, doc, "ps_cached.qwen7b_e1m7.summary_vs_raw_check", round(ps_cac["summary"]["mxfp4-e1m7"]["vs_mlx_bf16"]["agg_tok_per_s"]["geomean_ratio"], 6), round(ci_pc_agg["geomean_ratio"], 6), tol=1e-6)

    # Check bs8 cached addendum.
    ci_bs8_agg = _boot_paired_ratio([r["agg_tok_per_s"] for r in pc_mlx], [r["agg_tok_per_s"] for r in pc_bs8])
    _check(findings, doc, "ps_cached.qwen7b_bs8.agg_ratio", 1.231, round(ci_bs8_agg["median_ratio"], 4), kind="STAT_CHOICE", tol=0.0006, note=f"geomean={ci_bs8_agg['geomean_ratio']:.4f}, median={ci_bs8_agg['median_ratio']:.4f}")

    # Check veto_reaudit.json automated flag discrepancy.
    veto = _load("verifier/veto_reaudit.json")
    _check(
        findings,
        doc,
        "veto_reaudit.veto2_lifted_json_flag",
        "LIFTED (prose)",
        f"veto2_lifted={veto['veto2_lifted']} (auto flag false due to in-process ref_m load)",
        kind="DOC_VS_FLAG",
        note="Prose explains why JSON flag is False; standalone 10/10 runs fit < 12.5 GiB.",
    )
    _check(
        findings,
        doc,
        "qwen7b.ps_cached_gpu_ratio_vs_mlx_raw",
        "3.3-5.6x (headline)",
        round(st_pc_e1_g_raw["median"] / _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in q_rows["mlx_bf16"]])["median"], 3),
        kind="ENERGY_SCOPE_MIX",
        note="739.8/211.5=3.498x; 714.1/211.5=3.376x; 1182.8/211.5=5.592x (rex3); 896.9/211.5=4.241x (rex4)",
    )
    return raw_audit


def audit_blind_eval(findings: list[dict[str, Any]]) -> dict[str, Any]:
    doc = "verifier/blind_eval_scorecard.md"
    b = _load("verifier/blind_eval_scorecard.json")
    out: dict[str, Any] = {
        "env_pre_clean": b["env_pre"]["clean"],
        "env_post_clean": b["env_post"]["clean"],
        "env_pre_loadavg": b["env_pre"]["loadavg"],
        "env_post_loadavg": b["env_post"]["loadavg"],
        "idle_gpu_watts": b["idle_gpu_watts"],
    }

    # Verify PLW ratios and exactness flags.
    for slot, prof, rep_bpw, rep_save in [
        ("slot_a", "dense", 10.6008, 33.74),
        ("slot_a", "rex4", 12.0278, 24.83),
        ("slot_a", "rex3", 11.2278, 29.83),
        ("slot_b", "dense", 10.6465, 33.46),
        ("slot_b", "rex4", 12.0188, 24.88),
        ("slot_b", "rex3", 11.2772, 29.52),
    ]:
        p = b["plw"]["slots"][slot]["profiles"][prof]
        bpw = p["archive_bytes"] * 16.0 / p["orig_bytes"]
        save = (1.0 - p["archive_bytes"] / p["orig_bytes"]) * 100.0
        _check(findings, doc, f"plw.{slot}.{prof}.bpw", rep_bpw, round(bpw, 4), kind="ROUNDING", tol=0.0001)
        _check(findings, doc, f"plw.{slot}.{prof}.saving_pct", rep_save, round(save, 2), kind="ROUNDING", tol=0.006)

    # Check spec_pack saving_pct rounding (scorecard says 20.37% vs JSON 20.368%).
    for key, rep_bpw, rep_save in [
        ("slot_a_mxfp4-e1m7", 12.7411, 20.37),
        ("slot_a_bs8", 12.0276, 24.83),
        ("slot_b_mxfp4-e1m7", 12.7247, 20.47),
        ("slot_b_bs8", 12.0187, 24.88),
    ]:
        sp = b["spec_pack"][key]
        bpw = sp["resident_bytes"] * 16.0 / sp["orig_bytes"]
        save = (1.0 - sp["resident_bytes"] / sp["orig_bytes"]) * 100.0
        _check(findings, doc, f"spec_pack.{key}.bpw", rep_bpw, round(bpw, 4), kind="ROUNDING", tol=0.0001)
        _check(findings, doc, f"spec_pack.{key}.saving_pct", rep_save, round(save, 2), kind="ROUNDING", tol=0.006)

    # Check paired core and spec tables: geomean vs median_ratio vs ratio of medians!
    core_claims = {
        "slot_a": [
            ("rex4_lbf", 207.57, 1.145, 1.118, 1.170, 2030.8, 164.2),
            ("rex3_lbf", 202.32, 1.098, 1.065, 1.132, 1923.8, 266.9),
            ("rex4_lex", 207.51, 1.148, 1.128, 1.165, 2055.9, 162.3),
            ("rex3_lex", 193.47, 1.069, 1.034, 1.106, 1947.1, 267.4),
        ],
        "slot_b": [
            ("rex4_lbf", 74.81, 1.380, 1.346, 1.414, 6305.4, 556.0),
            ("rex3_lbf", 68.15, 1.200, 1.102, 1.284, 5950.1, 878.0),
            ("rex4_lex", 74.88, 1.385, 1.357, 1.404, 6782.9, 558.1),
            ("rex3_lex", 69.01, 1.278, 1.260, 1.305, 6502.8, 898.8),
        ],
    }
    for slot, rows_spec in core_claims.items():
        grp = _group_paired_raw(b["paired_core"][slot]["raw_samples"])
        mlx_tps = [r["decode_tok_per_s"] for r in grp["mlx_bf16"]]
        mlx_med = _stats(mlx_tps)["median"]
        out[f"core_{slot}_mlx_tps_med"] = mlx_med
        max_sw = max(r.get("swapouts_delta", 0) for r in b["paired_core"][slot]["raw_samples"])
        _check(findings, doc, f"paired_core.{slot}.max_swapouts", 0, max_sw)
        for arm, rep_tps, rep_r, rep_lo, rep_hi, rep_pk, rep_gpu in rows_spec:
            st = _stats([r["decode_tok_per_s"] for r in grp[arm]])
            ci = _boot_paired_ratio(mlx_tps, [r["decode_tok_per_s"] for r in grp[arm]])
            pk = _stats([r["fp_peak_bytes"] / MB for r in grp[arm]])
            gp = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in grp[arm]])
            _check(findings, doc, f"core.{slot}.{arm}.tps_med", rep_tps, round(st["median"], 4), kind="ROUNDING", tol=0.006)
            _check(findings, doc, f"core.{slot}.{arm}.fp_peak_mb", rep_pk, round(pk["median"], 2), kind="ROUNDING", tol=0.06)
            _check(findings, doc, f"core.{slot}.{arm}.gpu_mj_raw", rep_gpu, round(gp["median"], 2), kind="ROUNDING", tol=0.06)
            # Notice blind_eval uses geomean_ratio while phase3 used median_ratio!
            _check(
                findings, doc, f"core.{slot}.{arm}.ratio_vs_geomean",
                rep_r, round(ci["geomean_ratio"], 4), kind="ARITHMETIC", tol=0.0006,
                note=f"blind_eval uses geomean={ci['geomean_ratio']:.4f}; median_ratio={ci['median_ratio']:.4f}; ratio_of_medians={st['median']/mlx_med:.4f}",
            )
            _check(findings, doc, f"core.{slot}.{arm}.ci95_low", rep_lo, round(ci["ci95_low"], 4), kind="CI_DIFF", tol=0.0006)
            _check(findings, doc, f"core.{slot}.{arm}.ci95_high", rep_hi, round(ci["ci95_high"], 4), kind="CI_DIFF", tol=0.0006)
            # Flag cross-doc convention change against phase3_final_scorecard.
            if abs(ci["geomean_ratio"] - ci["median_ratio"]) > 0.005:
                _check(
                    findings, doc, f"core.{slot}.{arm}.stat_convention_vs_phase3",
                    round(ci["geomean_ratio"], 4), round(ci["median_ratio"], 4),
                    kind="STAT_CONVENTION",
                    tol=0.005,
                    note="phase3_final_scorecard.md cites median_ratio; blind_eval_scorecard.md cites geomean_ratio",
                )

    # Check paired_spec tables.
    spec_claims = {
        "slot_a": [
            ("spec_e1m7", 221.71, 1.211, 1.172, 1.254, 2019.8, 213.6, 3.45),
            ("spec_bs8", 205.65, 1.116, 1.097, 1.134, 1924.4, 251.2, 3.55),
        ],
        "slot_b": [
            ("spec_e1m7", 61.60, 1.142, 1.094, 1.183, 6765.1, 444.8, 2.85),
            ("spec_bs8", 60.75, 1.158, 1.108, 1.215, 6343.8, 498.1, 4.17),
        ],
    }
    for slot, rows_spec in spec_claims.items():
        grp = _group_paired_raw(b["paired_spec"][slot]["raw_samples"])
        mlx_agg = [r["agg_tok_per_s"] for r in grp["mlx_bf16"]]
        mlx_code = [r["code_tok_per_s"] for r in grp["mlx_bf16"]]
        mlx_prose = [r["prose_tok_per_s"] for r in grp["mlx_bf16"]]
        for arm, rep_agg, rep_r, rep_lo, rep_hi, rep_pk, rep_gpu, rep_tau in rows_spec:
            st = _stats([r["agg_tok_per_s"] for r in grp[arm]])
            ci = _boot_paired_ratio(mlx_agg, [r["agg_tok_per_s"] for r in grp[arm]])
            pk = _stats([r["fp_peak_bytes"] / MB for r in grp[arm]])
            gp = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in grp[arm]])
            tau = _stats([r["mean_tau"] for r in grp[arm]])
            _check(findings, doc, f"spec.{slot}.{arm}.agg_med", rep_agg, round(st["median"], 4), kind="ROUNDING", tol=0.006)
            _check(findings, doc, f"spec.{slot}.{arm}.ratio_vs_geomean", rep_r, round(ci["geomean_ratio"], 4), kind="ARITHMETIC", tol=0.0006, note=f"median_ratio={ci['median_ratio']:.4f}")
            _check(findings, doc, f"spec.{slot}.{arm}.ci95_low", rep_lo, round(ci["ci95_low"], 4), kind="CI_DIFF", tol=0.0006)
            _check(findings, doc, f"spec.{slot}.{arm}.ci95_high", rep_hi, round(ci["ci95_high"], 4), kind="CI_DIFF", tol=0.0006)
            _check(findings, doc, f"spec.{slot}.{arm}.fp_peak_mb", rep_pk, round(pk["median"], 2), kind="ROUNDING", tol=0.06)
            _check(findings, doc, f"spec.{slot}.{arm}.gpu_mj_raw", rep_gpu, round(gp["median"], 2), kind="ROUNDING", tol=0.06)
            _check(findings, doc, f"spec.{slot}.{arm}.tau", rep_tau, round(tau["median"], 4), kind="ROUNDING", tol=0.006)
            if slot == "slot_b" and arm == "spec_e1m7":
                ci_c = _boot_paired_ratio(mlx_code, [r["code_tok_per_s"] for r in grp[arm]])
                ci_p = _boot_paired_ratio(mlx_prose, [r["prose_tok_per_s"] for r in grp[arm]])
                _check(findings, doc, "spec.slot_b.spec_e1m7.code_ratio", 1.530, round(ci_c["geomean_ratio"], 4), kind="ARITHMETIC", tol=0.0006)
                _check(findings, doc, "spec.slot_b.spec_e1m7.prose_ratio_of_medians", 0.954, round(_stats([r["prose_tok_per_s"] for r in grp[arm]])["median"] / _stats(mlx_prose)["median"], 4), kind="ROUNDING", tol=0.0006, note=f"paired geomean={ci_p['geomean_ratio']:.4f}")
                # Check headline GPU-rail multiple claim: 898.8 / 119.7 = 7.509x vs 49.4 / 267.4 = 5.41x
                mlx_core_g = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in _group_paired_raw(b["paired_core"]["slot_b"]["raw_samples"])["mlx_bf16"]])["median"]
                rex3_core_g = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in _group_paired_raw(b["paired_core"]["slot_b"]["raw_samples"])["rex3_lex"]])["median"]
                out["slot_b_rex3_lex_vs_mlx_gpu_mult"] = rex3_core_g / mlx_core_g

    # Check exactness note on slot_b rex4_lbf top1 = 15/31 = 0.48387.
    ex_b = b["exactness"]["slot_b"]["rex4_lbf"]["compare"]["decode"]
    _check(findings, doc, "exactness.slot_b.rex4_lbf.top1_15_31", 0.4839, round(ex_b["top1_agree_rate"], 4), kind="ROUNDING", tol=0.0001)
    _check(findings, doc, "exactness.slot_b.rex4_lbf.n_bit_diffs", 4558675, ex_b["n_bit_diffs"])
    _check(findings, doc, "exactness.slot_b.rex4_lbf.max_abs", 51.6875, ex_b["max_abs_diff"])
    return out


def audit_living_weights_report(findings: list[dict[str, Any]]) -> dict[str, Any]:
    doc = "LIVING_WEIGHTS_REPORT.md"
    out: dict[str, Any] = {}
    qwen = _load("verifier/paired_results/phase3_qwen7b_main.json")
    ps_cac = _load("verifier/paired_results/phase3_prism_spec_cached_qwen7b.json")
    blind = _load("verifier/blind_eval_scorecard.json")
    g5 = _load("rust_stream/gate5_qwen7b.json")
    lc = _load("metal/longctx_qwen7b.json")
    dl = _load("rust_stream/dev_large_plw_results.json")

    q_rows = _group_paired_raw(qwen["raw_samples"])
    pc_rows = _group_paired_raw(ps_cac["raw_samples"])
    b_core_b = _group_paired_raw(blind["paired_core"]["slot_b"]["raw_samples"])

    # 1. Mixed raw vs above_idle GPU mJ/tok in line 17!
    rex4_lbf_raw = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in q_rows["prism_rex4_lbf"]])["median"]
    mlx_raw = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in q_rows["mlx_bf16"]])["median"]
    e1m7_raw = _stats([r["gpu_j_per_tok_raw"] * 1000.0 for r in pc_rows["mxfp4-e1m7"]])["median"]
    e1m7_ai = _stats([r["gpu_j_per_tok_above_idle"] * 1000.0 for r in pc_rows["mxfp4-e1m7"]])["median"]
    _check(
        findings,
        doc,
        "line17.mxfp4_e1m7_gpu_mj_scope_mix",
        714.1,
        round(e1m7_raw, 1),
        kind="ENERGY_SCOPE_MIX",
        tol=0.1,
        note=f"714.1 mJ/t is above-idle (actual {e1m7_ai:.1f} mJ/t); raw is {e1m7_raw:.1f} mJ/t. Compared in same sentence against RAW rex4_lbf={rex4_lbf_raw:.1f} and RAW mlx={mlx_raw:.1f}.",
    )

    # 2. Mixed decimal GB and binary GiB in lines 15, 50, 51, 72.
    e1m7_pk = _stats([r["fp_peak_bytes"] for r in pc_rows["mxfp4-e1m7"]])["median"]
    rex3_pk = _stats([r["fp_peak_bytes"] for r in q_rows["prism_rex3_lbf"]])["median"]
    _check(
        findings,
        doc,
        "line15.peak_footprint_gb_vs_gib",
        "11.64-12.83 GB (< 12.5 GiB)",
        f"{rex3_pk/GB:.2f}-{e1m7_pk/GB:.2f} GB decimal = {rex3_pk/GIB:.2f}-{e1m7_pk/GIB:.2f} GiB binary (12.5 GiB = 13.42 GB)",
        kind="UNIT_MIX",
        note="Both values are strictly < 12.5 GiB, but decimal GB and binary GiB are mixed in one phrase.",
    )

    # 3. Line 15 says "74.88 vs 54.35 tok/s" paired with "1.385x".
    phi_rex4_med = _stats([r["decode_tok_per_s"] for r in b_core_b["rex4_lex"]])["median"]
    phi_mlx_med = _stats([r["decode_tok_per_s"] for r in b_core_b["mlx_bf16"]])["median"]
    phi_ci = _boot_paired_ratio(
        [r["decode_tok_per_s"] for r in b_core_b["mlx_bf16"]],
        [r["decode_tok_per_s"] for r in b_core_b["rex4_lex"]],
    )
    _check(
        findings,
        doc,
        "line15.phi4_1385_vs_ratio_of_medians",
        1.385,
        round(phi_rex4_med / phi_mlx_med, 4),
        kind="STAT_CHOICE",
        tol=0.001,
        note=f"74.88/54.35 = {phi_rex4_med/phi_mlx_med:.4f}; 1.385x is paired geomean ({phi_ci['geomean_ratio']:.4f}); paired median_ratio={phi_ci['median_ratio']:.4f}.",
    )

    # 4. Line 51 Gate 5 Stage 7 OS footprint & "3.77 GB below raw BF16 inference".
    s7_mem = g5["stages"]["7_fresh_process_resume"]["mem"]
    s5_mem = g5["stages"]["5_live_lora_update"]["mem_after_step3"]
    s7_fp_bytes = s7_mem["phys_footprint_mb"] * MB
    out["gate5_s7_mem"] = s7_mem
    out["gate5_s5_mem"] = s5_mem
    _check(findings, doc, "line51.gate5_s5_mx_peak_mb", 11696, round(s5_mem["mx_peak_mb"]), kind="ROUNDING", tol=1)
    _check(findings, doc, "line51.gate5_s7_os_fp_mb", 11870.5, s7_mem["phys_footprint_mb"], kind="ROUNDING", tol=0.1)
    _check(findings, doc, "line72.gate5_s7_os_fp_gib", 11.06, round(s7_fp_bytes / GIB, 2), kind="ROUNDING", tol=0.01)
    _check(
        findings,
        doc,
        "line51.gate5_3p77_gb_below_raw_bf16",
        3.77,
        round((16427.3e6 - s7_fp_bytes) / GB, 2),
        kind="BASELINE_CHOICE",
        tol=0.01,
        note=f"vs 15,640 MB raw BF16 delta={(15640e6-s7_fp_bytes)/GB:.2f} GB; vs 16,427.3 MB phase3 mlx_bf16 delta={(16427.3e6-s7_fp_bytes)/GB:.2f} GB; vs 15,716 MB prism_spec mlx_bf16 delta={(15716e6-s7_fp_bytes)/GB:.2f} GB; NOTE parent Stage 5 phys_footprint_mb={s5_mem['phys_footprint_mb']} MB!",
    )
    _check(
        findings,
        doc,
        "line51.gate5_s5_vs_s7_os_footprint",
        s7_mem["phys_footprint_mb"],
        s5_mem["phys_footprint_mb"],
        kind="CONFOUNDED_METRIC",
        tol=10.0,
        note="Headline mixes Stage 5 mx_peak (11,696 MB) with Stage 7 OS footprint (11,870.5 MB); Stage 5 OS phys_footprint was 13,929.8 MB (12.97 GiB > 12.5 GiB due to 1,819 MB malloc from decode_rex_cpu).",
    )

    # 5. Line 19: "prefill remains 2.5-4.5x slower on M=14/128 (1.29x at M=2048)"
    pf14_r = _boot_paired_ratio([r["prefill_14_ms"] for r in q_rows["mlx_bf16"]], [r["prefill_14_ms"] for r in q_rows["prism_rex4_lex"]])
    pf128_r = _boot_paired_ratio([r["prefill_128_ms"] for r in q_rows["mlx_bf16"]], [r["prefill_128_ms"] for r in q_rows["prism_rex4_lex"]])
    pf2k_r = _boot_paired_ratio([r["prefill_2048_ms"] for r in q_rows["mlx_bf16"]], [r["prefill_2048_ms"] for r in q_rows["prism_rex4_lex"]])
    _check(findings, doc, "line19.rex4_lex_pf2k_ratio", 1.29, round(pf2k_r["median_ratio"], 3), kind="ROUNDING", tol=0.01, note=f"pf14_med={pf14_r['median_ratio']:.3f}x, pf128_med={pf128_r['median_ratio']:.3f}x, pf2k_med={pf2k_r['median_ratio']:.3f}x, pf2k_geo={pf2k_r['geomean_ratio']:.3f}x")

    # 6. Line 47 dev_large_plw_results.json check (Qwen2.5-7B dense/rex4/rex3).
    out["dev_large_keys"] = list(dl.keys()) if isinstance(dl, dict) else type(dl).__name__
    if isinstance(dl, dict) and "models" in dl:
        for mname, mdata in dl["models"].items():
            if "Qwen2.5-7B" in mname:
                out["dev_large_qwen7b"] = mdata
    elif "stages" in g5:
        s1 = g5["stages"]["1_initial_checkpoint"]
        _check(findings, doc, "line47.qwen7b_orig_gb", 15.231, round(s1["orig_bytes"] / GB, 3), kind="ROUNDING", tol=0.001)
        _check(findings, doc, "line47.qwen7b_dense_gb", 10.128, round(s1["dense_archive_bytes"] / GB, 3), kind="ROUNDING", tol=0.001)
        _check(findings, doc, "line47.qwen7b_rex4_gb", 11.473, round(s1["rex4_archive_bytes"] / GB, 3), kind="ROUNDING", tol=0.001)

    # 7. Line 73: 32K long context savings.
    rows32 = {r["arm"]: r for r in lc["rows"] if r["ctx_len"] == 32768}
    diff_32k_gb = (rows32["mlx"]["os_footprint_peak_bytes"] - rows32["rex3"]["os_footprint_peak_bytes"]) / GB
    _check(findings, doc, "line73.32k_rex3_savings_gb", 4.14, round(diff_32k_gb, 3), kind="ROUNDING", tol=0.006, note=f"mlx={rows32['mlx']['os_footprint_peak_bytes']/GB:.3f} GB, rex3={rows32['rex3']['os_footprint_peak_bytes']/GB:.3f} GB")

    # 8. Line 74: "MXFP4-E1M7 saves -20% GPU-rail energy vs REX-4" (both raw and above-idle).
    raw_sav = (1.0 - e1m7_raw / rex4_lbf_raw) * 100.0
    ai_sav = (1.0 - e1m7_ai / _stats([r["gpu_j_per_tok_above_idle"] * 1000.0 for r in q_rows["prism_rex4_lbf"]])["median"]) * 100.0
    _check(findings, doc, "line74.e1m7_vs_rex4_gpu_energy_saving_pct", -20.0, round(-raw_sav, 1), kind="ROUNDING", tol=2.5, note=f"raw saving={-raw_sav:.1f}% (739.8 vs 896.9); above-idle saving={-ai_sav:.1f}% (714.1 vs 874.8)")

    # 9. Line 7: Download ledger check (decimal GB).
    _check(findings, doc, "line7.qwen7b_dl_gb", 15.238, round(15238339496 / GB, 3))
    _check(findings, doc, "line7.total_spent_b", 28552803648, 28552803648)
    _check(findings, doc, "line7.blind_sum_check", 9.890, round((2201964652 + 7687612188) / GB, 3))
    return out


def audit_prism_spec_report(findings: list[dict[str, Any]]) -> dict[str, Any]:
    doc = "prism_spec/prism_spec_report.md"
    out: dict[str, Any] = {}
    ea = _load("prism_spec/exactness_audit.json")
    cs = _load("prism_spec/mxfp4_cs.json")
    e_mlx = _load("prism_spec/e2e_qwen7b_mlx_cg45.json")
    e_e1_45 = _load("prism_spec/e2e_qwen7b_e1m7_k7_cg45.json")
    e_e1_70 = _load("prism_spec/e2e_qwen7b_e1m7_k7_cg70.json")
    e_mlx_70 = _load("prism_spec/e2e_qwen7b_mlx_matched.json")
    s_mlx = _load("prism_spec/e2e_smollm_mlx.json")
    s_bs8 = _load("prism_spec/e2e_smollm_bs8_cg70.json")
    s_f8 = _load("prism_spec/e2e_smollm_mxfp4_f8_cg70.json")

    def _pmap(d: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return d["prompts"]

    p_mlx = _pmap(e_mlx)
    p_e1_45 = _pmap(e_e1_45)
    _check(findings, doc, "qwen7b_e1m7_cg45.code_tps", 59.29, round(p_e1_45["code"]["decode_tok_s"], 2), kind="ROUNDING", tol=0.01)
    _check(findings, doc, "qwen7b_e1m7_cg45.code_speedup", 2.021, round(p_e1_45["code"]["decode_tok_s"] / p_mlx["code"]["decode_tok_s"], 3), kind="ROUNDING", tol=0.001)
    _check(findings, doc, "qwen7b_e1m7_cg45.math_tps", 47.73, round(p_e1_45["math"]["decode_tok_s"], 2), kind="ROUNDING", tol=0.01)
    _check(findings, doc, "qwen7b_e1m7_cg45.math_speedup", 1.674, round(p_e1_45["math"]["decode_tok_s"] / p_mlx["math"]["decode_tok_s"], 3), kind="ROUNDING", tol=0.001)
    _check(findings, doc, "qwen7b_e1m7_cg45.agg_tps", 42.20, round(e_e1_45["agg_decode_tok_s"], 2), kind="ROUNDING", tol=0.01)
    _check(findings, doc, "qwen7b_e1m7_cg45.agg_speedup", 1.418, round(e_e1_45["agg_decode_tok_s"] / e_mlx["agg_decode_tok_s"], 3), kind="ROUNDING", tol=0.001)
    _check(findings, doc, "qwen7b_e1m7_cg70.agg_tps", 42.64, round(e_e1_70["agg_decode_tok_s"], 2), kind="ROUNDING", tol=0.01)
    _check(findings, doc, "qwen7b_e1m7_cg70.agg_speedup", 1.432, round(e_e1_70["agg_decode_tok_s"] / e_mlx_70["agg_decode_tok_s"], 3), kind="ROUNDING", tol=0.001)

    _check(findings, doc, "qwen7b_e1m7.bpw", 13.007, round(ea["qwen7b"]["mxfp4-e1m7"]["bpw"], 3), kind="ROUNDING", tol=0.001)
    _check(findings, doc, "qwen7b_e1m7.exact_diffs", 0, ea["qwen7b"]["mxfp4-e1m7"]["bit_diffs"])
    _check(findings, doc, "smollm17b_bs8_cg70.agg_tps", 158.73, round(s_bs8["agg_decode_tok_s"], 2), kind="ROUNDING", tol=0.01)
    _check(findings, doc, "smollm17b_bs8_cg70.agg_speedup", 1.568, round(s_bs8["agg_decode_tok_s"] / s_mlx["agg_decode_tok_s"], 3), kind="ROUNDING", tol=0.001)
    _check(findings, doc, "smollm17b_mxfp4_f8_cg70.code_tps", 174.59, round(_pmap(s_f8)["code"]["decode_tok_s"], 2), kind="ROUNDING", tol=0.01)
    _check(findings, doc, "mxfp4_cs.qwen7b_bpw", 11.2585, round(cs["qwen7b_weighted"]["weighted_total_bpw"], 4), kind="ROUNDING", tol=0.0001)
    _check(findings, doc, "shannon_wall_ratio_16_over_10554", 1.516, round(16.0 / 10.554, 3), kind="ROUNDING", tol=0.001)
    _check(findings, doc, "e1m7_vs_ml_specqd_saving_pct", 35.8, round((1.0 - 13.0072 / 20.25) * 100.0, 1), kind="ROUNDING", tol=0.1)
    _check(findings, doc, "e1m7_code_pct_past_1516", 33.3, round((2.0208 / 1.516 - 1.0) * 100.0, 1), kind="ROUNDING", tol=0.1)

    # Discrepancy: prism_spec_report.md single-run smollm17b bs8 158.73 vs paired verifier 113.18 / 118.35!
    ps_cac_s = _load("verifier/paired_results/phase3_prism_spec_cached_smollm17b.json")
    s_bs8_paired = _stats([r["agg_tok_per_s"] for r in _group_paired_raw(ps_cac_s["raw_samples"])["bs8"]])["median"]
    _check(
        findings, doc, "smollm17b_bs8_single_run_vs_paired_cached",
        158.73, round(s_bs8_paired, 2),
        kind="REPLICATION_GAP",
        tol=1.0,
        note="Exploratory single-run 158.73 tok/s (1.568x) did NOT replicate in paired verifier runs (113.18 uncached / 118.35 cached = 1.152x).",
    )
    out["smollm17b_bs8_single_loadavg"] = s_bs8.get("loadavg_before")
    out["qwen7b_e1m7_cg45_loadavg"] = e_e1_45.get("loadavg_before")
    out["qwen7b_e1m7_cg45_fp_run"] = e_e1_45.get("os_fp_run")
    return out


def audit_competitors_report(findings: list[dict[str, Any]]) -> dict[str, Any]:
    doc = "competitors/frontier_report.md"
    out: dict[str, Any] = {}
    st = _load("competitors/storage_results.json")
    oz = _load("competitors/openzl_results.json")
    bd = _load("competitors/binade_dfloat_results.json")
    nf = _load("competitors/nf12_results.json")

    # 1. Phase 9 repro & reference CSV check
    p9 = st["phase9_repro"]
    _check(findings, doc, "phase9.raw_bytes_header_claim", 3087892502, p9["ref_prism_v7_auto"]["raw_bytes"], kind="ARITHMETIC", note="Section 2.1 heading says 3,087,892,502 B; storage_results.json records 3,087,907,296 B (+14,794 B).")
    _check(findings, doc, "phase9.prism_v7_auto.out_bytes", 2151604353, p9["ref_prism_v7_auto"]["out_bytes"])
    _check(findings, doc, "phase9.prism_v7_auto.peak_rss_gb", 10.88, round(p9["ref_prism_v7_auto"]["max_peak_rss_bytes"] / GB, 2), kind="ROUNDING", tol=0.01)
    _check(findings, doc, "phase9.zipnn_repro_inplace.out_bytes", 2153546102, p9["zipnn_repro_inplace_T1"]["out_bytes"])
    _check(findings, doc, "phase9.zipnn_repro_inplace.enc_mbs", 1870.8, round(p9["zipnn_repro_inplace_T1"]["enc_mbs"], 1), kind="ROUNDING", tol=0.1)
    _check(findings, doc, "phase9.zipnn_repro_copy.enc_mbs", 1909.2, round(p9["zipnn_repro_copy_T1"]["enc_mbs"], 1), kind="ROUNDING", tol=0.1)
    _check(findings, doc, "phase9.zipnn_repro_copy_crc32.enc_mbs", 1825.7, round(p9["zipnn_repro_copy_crc32_T1"]["enc_mbs"], 1), kind="ROUNDING", tol=0.1)
    _check(findings, doc, "phase9.zipnn_repro_copy_crc32.dec_mbs", 4514.2, round(p9["zipnn_repro_copy_crc32_T1"]["dec_mbs"], 1), kind="ROUNDING", tol=0.1)
    out["phase9_loadavg"] = st["env"].get("loadavg_after")

    # 2. Storage zstd + zipnn matrix checks on Qwen2.5-0.5B
    for r in st["zstd"]:
        if r["file"] == "hf_qwen25_05b.safetensors" and r["codec"] == "zstd:L3:T1":
            _check(findings, doc, "zstd.qwen05b.L3_T1.out_bytes", 768968238, r["out_bytes"])
            _check(findings, doc, "zstd.qwen05b.L3_T1.saved_pct", 22.177, round(r["saved_pct"], 3), kind="ROUNDING", tol=0.002)
            _check(findings, doc, "zstd.qwen05b.L3_T1.enc_mbs", 1172.0, round(r["enc_mbs"], 1), kind="ROUNDING", tol=0.1)
            _check(findings, doc, "zstd.qwen05b.L3_T1.dec_mbs", 1636.3, round(r["dec_mbs"], 1), kind="ROUNDING", tol=0.1)
    for r in st["zipnn_matrix"]:
        if r["file"] == "hf_qwen25_05b.safetensors" and r["codec"] == "zipnn:copy_plus_crc32:T16":
            _check(findings, doc, "zipnn.qwen05b.copy_crc32_T16.out_bytes", 658274365, r["out_bytes"])
            _check(findings, doc, "zipnn.qwen05b.copy_crc32_T16.saved_pct", 33.380, round(r["saved_pct"], 3), kind="ROUNDING", tol=0.002)

    # 3. OpenZL checks
    for r in oz["rows"]:
        if r["file"] == "hf_qwen25_05b.safetensors" and r["codec"] == "openzl:BF16_fse":
            _check(findings, doc, "openzl.qwen05b.BF16_fse.out_bytes", 654304495, r["out_bytes"])
            _check(findings, doc, "openzl.qwen05b.BF16_fse.saved_pct", 33.781, round(r["saved_pct"], 3), kind="ROUNDING", tol=0.002)
        if r["file"] == "hf_qwen25_05b.safetensors" and r["codec"] == "openzl:BF16_exp_fse_raw_sign":
            _check(findings, doc, "openzl.qwen05b.BF16_exp_fse_raw_sign.out_bytes", 656131762, r["out_bytes"])

    # 4. Binade & mlx-dfloat checks
    for m in bd["models"]:
        if m["model"] == "Qwen2.5-0.5B":
            out["binade_qwen05b"] = {k: v for k, v in m.items() if isinstance(v, (int, float, bool, str))}
            _check(findings, doc, "binade.qwen05b.rice_bpw_2d", 10.783, round(m["rice_disk_bpw_2d"], 3), kind="ROUNDING", tol=0.001)
            if "r4_bpw_2d" in m:
                _check(findings, doc, "binade.qwen05b.r4_bpw_2d", 12.095, round(m["r4_bpw_2d"], 3), kind="ROUNDING", tol=0.001)
            elif "r4_runtime_bpw_2d" in m:
                _check(findings, doc, "binade.qwen05b.r4_bpw_2d", 12.095, round(m["r4_runtime_bpw_2d"], 3), kind="ROUNDING", tol=0.001)
    for s in bd["binade_shapes"]:
        if s["shape_label"] == "csprng_control_4096x4096" and s["M"] == 1:
            _check(findings, doc, "binade.csprng.rice_bpw", 27.507, round(s["rice_bpw"], 3), kind="ROUNDING", tol=0.001)
            _check(findings, doc, "binade.csprng.r4_bpw", 19.598, round(s["r4_bpw"], 3), kind="ROUNDING", tol=0.001)
            _check(findings, doc, "binade.csprng.bit_diffs", 0, s["vs_mlx_bf16"]["bit_diffs"])
        if s["shape_label"] == "qwen_tiled_14336x4096" and s["M"] == 1:
            _check(findings, doc, "binade.tiled_M1.r4_bpw", 12.073, round(s["r4_bpw"], 3), kind="ROUNDING", tol=0.001)
            _check(findings, doc, "binade.tiled_M1.bit_diffs", 0, s["vs_mlx_bf16"]["bit_diffs"])
    for d in bd["mlx_dfloat_real_qwen"]:
        if d["shape_label"] == "qwen_tiled_14336x4096":
            _check(findings, doc, "mlx_dfloat.tiled.bpw", 10.843, round(d["bpw"], 3), kind="ROUNDING", tol=0.001)
            _check(findings, doc, "mlx_dfloat.tiled.out_gbps", 86.3, round(d["metal_decode_out_gbps"], 1), kind="ROUNDING", tol=0.1)

    # 5. NF12 checks
    for m in nf["models"]:
        if m["model"] == "Qwen2.5-0.5B":
            _check(findings, doc, "nf12.qwen05b.bpw_2d", 12.023, round(m["bpw_2d"], 3), kind="ROUNDING", tol=0.001)
            _check(findings, doc, "nf12.qwen05b.saved_pct_2d", 24.85, round(m["saved_pct_2d"], 2), kind="ROUNDING", tol=0.01)
        if m["model"] == "SmolLM2-135M":
            out["nf12_smollm135m"] = {k: v for k, v in m.items() if isinstance(v, (int, float, bool, str))}
    for s in nf["shape_bench_mlx"]:
        if s["shape_label"] == "csprng_control_4096x4096" and s["M"] == 1:
            _check(findings, doc, "nf12.csprng.bpw", 28.000, round(s["bpw"], 3), kind="ROUNDING", tol=0.001)
            _check(findings, doc, "nf12.csprng.escapes", 2097152, s["escapes"])
    out["nf12_loadavg"] = nf["env"].get("loadavg_before")
    out["nf12_env_note"] = nf["env"].get("note_contention")
    return out


def scan_shannon_limit_claims() -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    pat = re.compile(r"shannon|1\.516|1\.52×|shatter", re.IGNORECASE)
    for md in sorted(REPO_ROOT.rglob("*.md")):
        if ".git" in md.parts or "target" in md.parts or "node_modules" in md.parts:
            continue
        rel = str(md.relative_to(REPO_ROOT))
        for lineno, line in enumerate(md.read_text(errors="replace").splitlines(), 1):
            if pat.search(line):
                hits.append({"file": rel, "line": lineno, "text": line.strip()})
    return hits


def verify_active_doc_patches() -> list[dict[str, Any]]:
    """Programmatically verify all active-doc hygiene fixes in Cycle 2 (#104)."""
    checks: list[dict[str, Any]] = []

    def check_doc(rel: str, must_have: list[str], must_not_have: list[str]) -> None:
        text = (REPO_ROOT / rel).read_text(errors="replace")
        for needle in must_have:
            ok = needle in text
            checks.append({"doc": rel, "check": f"contains:{needle[:45]}", "status": "MATCH" if ok else "MISSING"})
        for bad in must_not_have:
            hit = re.search(bad, text, re.IGNORECASE)
            checks.append({"doc": rel, "check": f"absent:{bad[:45]}", "status": "MATCH" if not hit else "STILL_PRESENT"})

    check_doc(
        "lab/living_weights/LIVING_WEIGHTS_REPORT.md",
        [
            "739.8 mJ/t` raw `MXFP4-E1M7`",
            "10.84–11.95 GiB",
            "13,929.8 MB",
            "1.378×` ratio of medians",
            "UNVERIFIED_UNPRIVILEGED",
            "development evidence",
            "vLLM RFC #63626",
            "binade/mlx/draft.py",
        ],
        [
            r"breaking the `16 / H\(W\) = 1\.516×`",
            r"shatters?.*shannon",
            r"shannon memory-bandwidth ceiling",
        ],
    )
    check_doc(
        "lab/living_weights/prism_spec/prism_spec_report.md",
        [
            "does **not** break Shannon's source-coding limit",
            "DID NOT REPLICATE",
            "118.35 tok/s",
            "binade/mlx/draft.py",
            "vLLM RFC #63626",
        ],
        [
            r"Breaking the `16 / H\(W\) = 1\.516×` Shannon Bandwidth Wall",
            r"past `1\.516×` Shannon wall",
            r"Shannon bandwidth wall of",
        ],
    )
    check_doc(
        "lab/living_weights/prism_spec/prior_art.md",
        [
            "does **not** break Shannon's source-coding limit",
            "binade/mlx/draft.py",
            "vLLM RFC #63626",
        ],
        [
            r"Shattering the `16 / H\(W\) = 1\.52×`",
            r"PURE-GEMV Shannon bandwidth wall",
            r"Shannon DRAM-bandwidth wall",
        ],
    )
    check_doc(
        "lab/living_weights/competitors/frontier_report.md",
        ["3,087,907,296 B", "loadavg1 = 136.70", "binade/mlx/draft.py", "vLLM RFC #63626"],
        [r"3,087,892,502 B"],
    )
    check_doc(
        "docs/RESEARCH-JOURNAL.md",
        [
            "2026-12-21 Audit Erratum",
            "UNVERIFIED_UNPRIVILEGED",
            "13,929.8 MB",
            "118.35 tok/s",
            "development evidence",
            "vLLM RFC #63626",
            "binade/mlx/draft.py",
        ],
        [r"shatters `1\.516×` Shannon wall"],
    )
    return checks


def main() -> int:
    findings: list[dict[str, Any]] = []
    summary = {
        "phase3": audit_phase3_scorecard(findings),
        "blind_eval": audit_blind_eval(findings),
        "living_weights_report": audit_living_weights_report(findings),
        "prism_spec_report": audit_prism_spec_report(findings),
        "competitors_report": audit_competitors_report(findings),
    }
    shannon_hits = scan_shannon_limit_claims()
    active_doc_checks = verify_active_doc_patches()
    active_doc_failures = [c for c in active_doc_checks if c["status"] != "MATCH"]
    by_status: dict[str, int] = {}
    for f in findings:
        by_status[f["status"]] = by_status.get(f["status"], 0) + 1
    non_match = [f for f in findings if f["status"] != "MATCH"]
    report = {
        "counts_by_status": by_status,
        "total_checks": len(findings),
        "non_match_count": len(non_match),
        "non_matches": non_match,
        "active_doc_checks": active_doc_checks,
        "active_doc_failures": active_doc_failures,
        "all_findings": findings,
        "context": summary,
        "shannon_limit_claim_locations": shannon_hits,
    }
    out_path = OUT_DIR / "recompute_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Checks={len(findings)} status_counts={by_status} non_matches={len(non_match)}")
    print(f"Active-doc patch checks={len(active_doc_checks)} failures={len(active_doc_failures)}")
    for c in active_doc_failures:
        print(f"  [ACTIVE_DOC_FAIL] {c['doc']} :: {c['check']} ({c['status']})")
    for f in non_match:
        print(f"  [{f['status']}] {f['doc']} :: {f['claim_id']} | rep={f['reported']} rec={f['recomputed']} diff={f['diff']} | {f['note']}")
    print(f"Shannon/1.516/1.52/shatter hits across repo *.md: {len(shannon_hits)}")
    return 1 if active_doc_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
