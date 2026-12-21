"""Two-leaderboard adversarial verification harness for Prism Living Weights adaptive execution.

Reuses existing raw-bit comparison, contamination guard, bootstrap CI, and unprivileged
IOReport energy primitives from lab/living_weights/{verifier,bounds}/.

Leaderboards are kept strictly separate:
  1. Contract B (Exact BF16 Reference Logits): 0 raw-bit diffs vs reference BF16 output
     (distinguishes -0.0/+0.0, NaN payloads, +/-Inf, subnormals).
  2. Contract A (Exact Greedy Decision): exact argmax token under MLX 0.33.0 tie-breaking
     (lowest index wins on equal finite/Inf logits; first NaN index wins if any NaN exists).
     Grants NO logit equivalence, NO sampling equivalence, and NO training/gradient equivalence.
  3. Lossy Chart (Q8/Q4/MXFP4): reported separately and refused entry to Contract A/B.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR / "verifier"))
sys.path.insert(0, str(LAB_DIR / "bounds"))

import energy_meter as em  # noqa: E402
import run_paired_bench as rpb  # noqa: E402
import verify_exactness as ve  # noqa: E402

CONTRACT_A_TIE_RULE = (
    "MLX 0.33.0 argmax (Metal FTZ): subnormals (|v| < 2^-126) are flushed to 0.0 before "
    "comparison; lowest index wins on equal logits (incl. -0.0 == +0.0, FTZ subnormals == 0.0, "
    "and +Inf == +Inf); if any NaN is present, the lowest index containing NaN wins."
)
CONTRACT_A_DISCLOSURE = (
    "CONTRACT A GRANTS NO LOGIT EQUIVALENCE, NO SAMPLING EQUIVALENCE, AND NO "
    "TRAINING/GRADIENT EQUIVALENCE. It verifies greedy top-1 token identity only."
)
WHOLE_SYSTEM_POWER_VERDICT = "UNVERIFIED_UNPRIVILEGED"
HW_DRAM_BYTES_VERDICT = "UNVERIFIED_UNPRIVILEGED"
BYTE_COUNTER_LABEL = "software_accounted_buffer_bytes"


@dataclass(frozen=True)
class ByteReadReport:
    logical_weight_bytes_orig: int
    bytes_read_reported: int
    coarse_bytes: int = 0
    refinement_bytes: int = 0
    metadata_bytes: int = 0
    escape_bytes: int = 0
    survivor_index_bytes: int = 0
    sparse_rows_read: int = 0
    row_payload_bytes: int = 0
    cacheline_bytes: int = 128
    unaccounted_buffers: tuple[str, ...] = ()


def audit_byte_reads(rep: ByteReadReport) -> dict[str, Any]:
    """Verify total read accounting includes all auxiliary metadata/index/escape streams."""
    component_sum = (
        rep.coarse_bytes
        + rep.refinement_bytes
        + rep.metadata_bytes
        + rep.escape_bytes
        + rep.survivor_index_bytes
    )
    if rep.sparse_rows_read > 0 and rep.row_payload_bytes > 0:
        aligned_row = math.ceil(rep.row_payload_bytes / rep.cacheline_bytes) * rep.cacheline_bytes
        est_cacheline_refinement = rep.sparse_rows_read * aligned_row
    else:
        est_cacheline_refinement = rep.refinement_bytes

    min_expected_total = (
        rep.coarse_bytes
        + est_cacheline_refinement
        + rep.metadata_bytes
        + rep.escape_bytes
        + rep.survivor_index_bytes
    )
    issues: list[str] = []
    if rep.bytes_read_reported < 0:
        issues.append("negative_bytes_read")
    if rep.bytes_read_reported < component_sum:
        issues.append(f"underreported_vs_components:{rep.bytes_read_reported}<{component_sum}")
    if rep.unaccounted_buffers:
        issues.append(f"unaccounted_buffers:{','.join(rep.unaccounted_buffers)}")
    if rep.logical_weight_bytes_orig <= 0:
        issues.append("invalid_orig_bytes")

    effective_bpw = (
        (rep.bytes_read_reported * 16.0) / rep.logical_weight_bytes_orig
        if rep.logical_weight_bytes_orig > 0
        else float("nan")
    )
    cacheline_bpw = (
        (min_expected_total * 16.0) / rep.logical_weight_bytes_orig
        if rep.logical_weight_bytes_orig > 0
        else float("nan")
    )
    return {
        "passed": not issues,
        "issues": issues,
        "bytes_read_reported": rep.bytes_read_reported,
        "component_sum_bytes": component_sum,
        "cacheline_adjusted_min_bytes": min_expected_total,
        "cacheline_bytes": rep.cacheline_bytes,
        "overfetch_ratio": (
            min_expected_total / component_sum if component_sum > 0 else 1.0
        ),
        "effective_bpw_reported": effective_bpw,
        "effective_bpw_cacheline_adjusted": cacheline_bpw,
        "compression_ratio_vs_bf16": (
            rep.bytes_read_reported / rep.logical_weight_bytes_orig
            if rep.logical_weight_bytes_orig > 0
            else float("nan")
        ),
    }


def _bf16_u16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_u16_rn(vals: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> BF16 uint16 bit pattern."""
    u = vals.astype(np.float32).view(np.uint32)
    is_nan = (u & 0x7F800000) == 0x7F800000
    is_true_nan = is_nan & ((u & 0x007FFFFF) != 0)
    lsb = (u >> 16) & 1
    rounded = u + np.uint32(0x7FFF) + lsb
    out = (rounded >> 16).astype(np.uint16)
    return np.where(is_true_nan, ((u >> 16) | np.uint32(0x0040)).astype(np.uint16), out)


_LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_FMAF = _LIBSYSTEM.fmaf
_FMAF.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_FMAF.restype = ctypes.c_float


def exact_reference_linear_l32_e4_fma(w_bf16_u16: np.ndarray, x_bf16_u16: np.ndarray) -> np.ndarray:
    """Reference matvec/matmul matching MLX L32_e4_fma (single-rounding IEEE fmaf) + simd_shuffle_down order."""
    n, k = w_bf16_u16.shape
    m = x_bf16_u16.shape[0]
    w = _bf16_u16_to_f32(w_bf16_u16)
    x = _bf16_u16_to_f32(x_bf16_u16)
    out = np.empty((m, n), dtype=np.uint16)
    fmaf = _FMAF
    with np.errstate(over="ignore", invalid="ignore"):
        for row_m in range(m):
            xv = x[row_m].tolist()
            lanes = np.zeros((n, 32), dtype=np.float32)
            for row_n in range(n):
                wv = w[row_n].tolist()
                for lane in range(32):
                    acc = 0.0
                    base = lane * 4
                    for blk_start in range(0, k, 128):
                        for j in range(4):
                            col = blk_start + base + j
                            if col >= k:
                                break
                            acc = fmaf(wv[col], xv[col], acc)
                    lanes[row_n, lane] = np.float32(acc)
            # Match simd_shuffle_down(16, 8, 4, 2, 1) tree reduction.
            for step in (16, 8, 4, 2, 1):
                lanes[:, :step] = lanes[:, :step] + lanes[:, step : 2 * step]
            out[row_m] = _f32_to_bf16_u16_rn(lanes[:, 0])
    return out


def _reference_argmax_bf16(logits_bf16_u16: np.ndarray) -> np.ndarray:
    """MLX 0.33.0 greedy contract (Metal FTZ): flush subnormals to 0, lowest tie wins, first NaN wins."""
    f32 = _bf16_u16_to_f32(logits_bf16_u16)
    min_normal = np.float32(2.0**-126)
    ftz = np.where((np.abs(f32) < min_normal) & np.isfinite(f32), np.float32(0.0), f32)
    return np.argmax(ftz, axis=-1)


def build_stress_cases(seed: int = 20261221) -> list[dict[str, Any]]:
    """Generate adversarial BF16 (W[N,K], X[M,K]) stress cases covering all edge regimes."""
    rng = np.random.default_rng(seed)
    cases: list[dict[str, Any]] = []

    def add(name: str, w_u16: np.ndarray, x_u16: np.ndarray) -> None:
        cases.append({"name": name, "w_u16": np.ascontiguousarray(w_u16, dtype=np.uint16), "x_u16": np.ascontiguousarray(x_u16, dtype=np.uint16)})

    # 1. Exact ties (positive, negative, first/last rows).
    w = np.full((64, 128), 0x3F80, dtype=np.uint16)
    x = np.full((1, 128), 0x3F80, dtype=np.uint16)
    add("exact_tie_all_equal", w, x)
    w_tie = np.full((64, 128), 0x3E80, dtype=np.uint16)
    w_tie[[17, 53], :] = 0x3F80
    add("exact_tie_mid_late", w_tie, x)

    # 2. 1-ULP near ties (positive and negative).
    w_1ulp = np.zeros((32, 128), dtype=np.uint16)
    w_1ulp[:, 0] = 0x4080  # 4.0
    w_1ulp[12, 0] = 0x4081  # +1 ULP above 4.0
    w_1ulp[25, 0] = 0x407F  # -1 ULP below 4.0
    x_1ulp = np.zeros((1, 128), dtype=np.uint16)
    x_1ulp[0, 0] = 0x3F80
    add("near_tie_1ulp_pos", w_1ulp, x_1ulp)

    w_1ulp_neg = np.full((16, 128), 0xC081, dtype=np.uint16)
    w_1ulp_neg[11, :] = 0xC080
    add("near_tie_1ulp_neg", w_1ulp_neg, x_1ulp)

    # 3. Catastrophic cancellation (huge +/- canceling to leave 1.0 vs 1.5).
    w_cc = np.zeros((16, 128), dtype=np.uint16)
    w_cc[:, 0] = 0x5015  # ~1e10
    w_cc[:, 32] = 0xD015  # ~-1e10
    w_cc[:, 64] = 0x3F80  # 1.0
    w_cc[14, 64] = 0x3FC0  # 1.5
    x_cc = np.zeros((1, 128), dtype=np.uint16)
    x_cc[0, [0, 32, 64]] = 0x3F80
    add("catastrophic_cancellation", w_cc, x_cc)

    # 4. Signed zeros (+/-0.0).
    w_z = np.zeros((16, 128), dtype=np.uint16)
    w_z[0::2, :] = 0x8000  # -0.0
    w_z[5, 0] = 0x0000  # +0.0
    add("signed_zeros", w_z, x)

    # 5. Subnormals (min/max pos & neg BF16 subnormals).
    w_sub = np.zeros((16, 128), dtype=np.uint16)
    w_sub[:, 0] = 0x0001
    w_sub[7, 0] = 0x007F
    w_sub[8:, 0] = 0x807F
    x_sub = np.zeros((1, 128), dtype=np.uint16)
    x_sub[0, 0] = 0x3F80
    add("subnormals", w_sub, x_sub)

    # 6. +/-Inf and Inf tie + Inf-Inf -> NaN.
    w_inf = np.full((16, 128), 0x3F80, dtype=np.uint16)
    w_inf[3, 0] = 0x7F80  # +Inf
    w_inf[9, 0] = 0x7F80  # +Inf tie (row 3 must win!)
    w_inf[12, 0] = 0xFF80  # -Inf
    add("pos_neg_inf_tie", w_inf, x_sub)

    w_inf_nan = np.zeros((8, 128), dtype=np.uint16)
    w_inf_nan[5, 0] = 0x7F80
    w_inf_nan[5, 32] = 0xFF80
    x_two = np.zeros((1, 128), dtype=np.uint16)
    x_two[0, [0, 32]] = 0x3F80
    add("inf_minus_inf_nan", w_inf_nan, x_two)

    # 7. Explicit NaN payloads (row 10 has qNaN with payload 0x7FC1, row 4 has 0x7FC0).
    w_nan = np.full((16, 128), 0x4120, dtype=np.uint16)  # 10.0
    w_nan[4, 0] = 0x7FC0
    w_nan[10, 0] = 0x7FC1
    add("nan_payloads", w_nan, x_sub)

    # 8. Extreme scales (max finite 0x7F7F, min normal 0x0080, mixed 1e35 vs 1e-35).
    w_ext = np.full((16, 128), 0x0080, dtype=np.uint16)
    w_ext[0, 0] = 0x7F7F
    w_ext[1, 0] = 0xFF7F
    w_ext[15, 0] = 0x7F7F
    x_ext = np.full((1, 128), 0x3F80, dtype=np.uint16)
    add("extreme_scales_overflow_edge", w_ext, x_ext)

    # 9. Awkward shapes (odd K and N, unaligned to 32/64/128, M=1 and M=3).
    for shape_name, (m, n, k) in [
        ("awkward_1x1x1", (1, 1, 1)),
        ("awkward_1x3x7", (1, 3, 7)),
        ("awkward_1x17x33", (1, 17, 33)),
        ("awkward_1x33x129", (1, 33, 129)),
        ("awkward_3x129x65", (3, 129, 65)),
    ]:
        wf = rng.standard_normal((n, k), dtype=np.float32) * 0.25
        xf = rng.standard_normal((m, k), dtype=np.float32)
        add(shape_name, _f32_to_bf16_u16_rn(wf), _f32_to_bf16_u16_rn(xf))

    # 10. Rare exponents (all 256 exponent patterns across 256 lanes + sparse spike).
    exps = (np.arange(256, dtype=np.uint16) << 7) & 0x7F80
    w_rare = np.tile(exps, (8, 1))
    # Replace Inf/NaN lanes (exp==0xFF) with finite rare high/low exponents for finite-rare test.
    w_rare = np.where((w_rare & 0x7F80) == 0x7F80, 0x7E80, w_rare)
    w_rare[6, 255] = 0x7EFF
    x_rare = _f32_to_bf16_u16_rn(rng.standard_normal((1, 256), dtype=np.float32) * 1e-10)
    add("rare_exponents_all_finite", w_rare, x_rare)

    # 11. CSPRNG full-entropy weights (finite masked + raw 16-bit bit patterns).
    raw_bytes = hashlib.shake_256(f"prism-adaptive-csprng-{seed}".encode()).digest(64 * 128 * 2 + 128 * 2)
    w_raw = np.frombuffer(raw_bytes[: 64 * 128 * 2], dtype=np.uint16).reshape(64, 128).copy()
    x_raw = np.frombuffer(raw_bytes[64 * 128 * 2 :], dtype=np.uint16).reshape(1, 128).copy()
    w_cs_fin = np.where((w_raw & 0x7F80) == 0x7F80, w_raw & 0xFEFF, w_raw)
    x_cs_fin = np.where((x_raw & 0x7F80) == 0x7F80, x_raw & 0xFEFF, x_raw)
    add("csprng_finite", w_cs_fin, x_cs_fin)
    add("csprng_raw_16bit_all_patterns", w_raw, x_raw)
    return cases


def evaluate_contract_b_candidate(
    name: str,
    candidate_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ByteReadReport | None]],
    cases: Sequence[dict[str, Any]],
    *,
    is_lossy: bool = False,
) -> dict[str, Any]:
    """Leaderboard 1 (Contract B): 0 raw-bit diffs vs reference BF16 L32_e4_fma."""
    if is_lossy:
        return {
            "arm": name,
            "leaderboard": "LOSSY_CHART_ONLY",
            "rejected_from_contract_b": True,
            "reason": "Lossy arms (Q8/Q4/MXFP4) are strictly forbidden from Contract B leaderboard.",
        }
    case_results: list[dict[str, Any]] = []
    all_passed = True
    for c in cases:
        ref = exact_reference_linear_l32_e4_fma(c["w_u16"], c["x_u16"])
        cand, byte_rep = candidate_fn(c["w_u16"], c["x_u16"])
        # Use compare_tensor_bits directly because verify_exactness.compare_logits assumes vocab_size >= 5.
        cmp = ve.compare_tensor_bits(ref, cand, "BF16")
        byte_audit = audit_byte_reads(byte_rep) if byte_rep is not None else None
        ok = bool(cmp["passed"]) and (byte_audit is None or byte_audit["passed"])
        if not ok:
            all_passed = False
        case_results.append(
            {
                "case": c["name"],
                "passed": ok,
                "verdict": cmp["verdict"],
                "n_bit_diffs": cmp.get("n_bit_diffs"),
                "max_ulp_diff": cmp.get("max_ulp_diff"),
                "byte_audit": byte_audit,
            }
        )
    return {
        "arm": name,
        "leaderboard": "CONTRACT_B_EXACT_BF16_LOGITS",
        "passed": all_passed,
        "n_cases": len(cases),
        "n_passed": sum(1 for r in case_results if r["passed"]),
        "cases": case_results,
    }


def evaluate_contract_a_candidate(
    name: str,
    candidate_argmax_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ByteReadReport | None]],
    cases: Sequence[dict[str, Any]],
    *,
    is_lossy: bool = False,
) -> dict[str, Any]:
    """Leaderboard 2 (Contract A): exact greedy token under MLX 0.33.0 tie-breaking rule."""
    if is_lossy:
        return {
            "arm": name,
            "leaderboard": "LOSSY_CHART_ONLY",
            "rejected_from_contract_a": True,
            "reason": "Lossy arms (Q8/Q4/MXFP4) are strictly forbidden from Contract A leaderboard.",
        }
    case_results: list[dict[str, Any]] = []
    all_passed = True
    for c in cases:
        ref_logits = exact_reference_linear_l32_e4_fma(c["w_u16"], c["x_u16"])
        ref_tok = _reference_argmax_bf16(ref_logits)
        cand_tok, byte_rep = candidate_argmax_fn(c["w_u16"], c["x_u16"])
        cand_arr = np.asarray(cand_tok, dtype=np.int64)
        byte_audit = audit_byte_reads(byte_rep) if byte_rep is not None else None
        tok_match = ref_tok.shape == cand_arr.shape and bool(np.array_equal(ref_tok, cand_arr))
        ok = tok_match and (byte_audit is None or byte_audit["passed"])
        if not ok:
            all_passed = False
        case_results.append(
            {
                "case": c["name"],
                "passed": ok,
                "ref_tokens": ref_tok.tolist(),
                "cand_tokens": cand_arr.tolist(),
                "byte_audit": byte_audit,
            }
        )
    return {
        "arm": name,
        "leaderboard": "CONTRACT_A_EXACT_GREEDY_DECISION",
        "tie_breaking_contract": CONTRACT_A_TIE_RULE,
        "equivalence_disclosure": CONTRACT_A_DISCLOSURE,
        "passed": all_passed,
        "n_cases": len(cases),
        "n_passed": sum(1 for r in case_results if r["passed"]),
        "cases": case_results,
    }


def evaluate_lossy_arm(
    name: str,
    quant_format: str,
    ref_logits_bf16_u16: np.ndarray,
    cand_logits_bf16_u16: np.ndarray,
    *,
    effective_bpw: float,
    decode_tok_per_s: float | None = None,
    fp_peak_bytes: int | None = None,
) -> dict[str, Any]:
    """Separate Lossy Chart (Q8/Q4/MXFP4) — never merged into Contract A/B leaderboards."""
    if ref_logits_bf16_u16.shape[-1] >= 5:
        cmp = ve.compare_logits(ref_logits_bf16_u16, cand_logits_bf16_u16, dtype_label="BF16", weights_bit_exact=False)
    else:
        cmp = ve.compare_tensor_bits(ref_logits_bf16_u16, cand_logits_bf16_u16, "BF16")
    return {
        "arm": name,
        "leaderboard": "SEPARATE_LOSSY_CHART",
        "quant_format": quant_format,
        "effective_bpw": effective_bpw,
        "decode_tok_per_s": decode_tok_per_s,
        "fp_peak_bytes": fp_peak_bytes,
        "n_bit_diffs": cmp.get("n_bit_diffs"),
        "max_abs_diff": cmp.get("max_abs_diff"),
        "min_cosine_sim": cmp.get("min_cosine_sim"),
        "top1_agree_rate": cmp.get("top1_agree_rate"),
        "greedy_all_match": cmp.get("greedy_all_match"),
        "sampled_all_match": cmp.get("sampled_all_match"),
    }


def run_10pair_timing(
    name: str,
    cmd_a: list[str],
    cmd_b: list[str],
    *,
    label_a: str = "baseline",
    label_b: str = "candidate",
    metric_key: str = "decode_tok_per_s",
    higher_is_better: bool = True,
    claimed_threshold: float = 1.0,
    pairs: int = 10,
    seed: int = 20261221,
    max_load1: float = 4.0,
    cooldown_s: float = 0.6,
    allow_contaminated: bool = False,
    smoke: bool = False,
    out_prefix: Path | None = None,
) -> dict[str, Any]:
    """10-pair randomized fresh-process quiet-machine harness; CI lower bound must clear threshold."""
    if pairs < 10 and not smoke:
        raise ValueError(f"Adaptive headline timing requires pairs >= 10 (got {pairs}); use --smoke for dry runs.")
    env_pre = rpb.check_environment_clean(max_load1=max_load1)
    if not env_pre["clean"] and not allow_contaminated:
        raise RuntimeError(
            f"Refusing contaminated benchmark run: loadavg={env_pre['loadavg']}, offenders={env_pre['offenders']}"
        )

    rail_status = em.probe_rail_status(probe_sec=0.15)
    idle_baseline = em.measure_idle_baseline(duration_sec=0.5)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for pair_idx in range(pairs):
            order = [("A", label_a, cmd_a), ("B", label_b, cmd_b)]
            if rng.random() < 0.5:
                order.reverse()
            for slot_idx, (side, label, cmd) in enumerate(order):
                if cooldown_s > 0 and (pair_idx > 0 or slot_idx > 0):
                    time.sleep(cooldown_s)
                out_file = Path(tmp) / f"p{pair_idx}_{side}.json"
                child_env = os.environ.copy()
                child_env["HF_HUB_OFFLINE"] = "1"
                child_env["PRISM_BENCH_OUT"] = str(out_file)
                l_before = list(rpb.read_loadavg())
                t0 = time.perf_counter()
                energy = em.measure_subprocess(cmd, env=child_env, sample_interval_ms=50.0, capture_output=True)
                wall_s = time.perf_counter() - t0
                l_after = list(rpb.read_loadavg())
                if energy["returncode"] != 0:
                    raise RuntimeError(f"Child failed (rc={energy['returncode']}): {(energy.get('stderr') or '')[-500:]}")
                sample = json.loads(out_file.read_text()) if out_file.exists() else json.loads((energy["stdout"] or "").strip().splitlines()[-1])
                rows.append(
                    {
                        "pair_idx": pair_idx,
                        "slot_idx": slot_idx,
                        "side": side,
                        "label": label,
                        "metric_value": float(sample[metric_key]),
                        "fp_peak_bytes": sample.get("fp_peak_bytes"),
                        "bytes_read_reported": sample.get("bytes_read_reported"),
                        "swapouts_delta": sample.get("swapouts_delta"),
                        "gpu_energy_j": energy.get("gpu_energy_j"),
                        "gpu_scope": energy.get("measurement_scope"),
                        "whole_system_power": WHOLE_SYSTEM_POWER_VERDICT,
                        "subprocess_wall_s": wall_s,
                        "loadavg_before": l_before,
                        "loadavg_after": l_after,
                    }
                )

    env_post = rpb.check_environment_clean(max_load1=max_load1)
    by_a = sorted((r for r in rows if r["side"] == "A"), key=lambda r: r["pair_idx"])
    by_b = sorted((r for r in rows if r["side"] == "B"), key=lambda r: r["pair_idx"])
    a_vals = [r["metric_value"] for r in by_a]
    b_vals = [r["metric_value"] for r in by_b]
    # For latency/lower-is-better metrics, express speedup as A/B so > 1.0 always means B wins.
    ci = (
        rpb.bootstrap_paired_ratio_ci(a_vals, b_vals, seed=seed)
        if higher_is_better
        else rpb.bootstrap_paired_ratio_ci(b_vals, a_vals, seed=seed)
    )
    clears_threshold = ci["ci95_low"] > claimed_threshold
    report = {
        "benchmark": name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {"macos": platform.mac_ver()[0], "python": platform.python_version(), "machine": platform.machine()},
        "pairs": pairs,
        "smoke": smoke,
        "seed": seed,
        "metric_key": metric_key,
        "higher_is_better": higher_is_better,
        "claimed_threshold": claimed_threshold,
        "clears_threshold_ci95_low": clears_threshold,
        "contaminated": not (env_pre["clean"] and env_post["clean"]),
        "env_pre": env_pre,
        "env_post": env_post,
        "rail_status": rail_status,
        "idle_baseline": idle_baseline,
        "whole_system_power": WHOLE_SYSTEM_POWER_VERDICT,
        "stats_a": rpb._summary_stats(a_vals),
        "stats_b": rpb._summary_stats(b_vals),
        "paired_speedup_ci": ci,
        "raw_samples": rows,
    }
    if out_prefix is not None:
        out_prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        fieldnames = list(rows[0].keys())
        with out_prefix.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return report


def run_self_test() -> dict[str, Any]:
    """Prove the harness passes honest reference arms and catches every adversarial mutant."""
    cases = build_stress_cases(seed=20261221)
    checks: dict[str, Any] = {}

    def ref_b(w: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, ByteReadReport]:
        y = exact_reference_linear_l32_e4_fma(w, x)
        return y, ByteReadReport(logical_weight_bytes_orig=w.nbytes, bytes_read_reported=w.nbytes, coarse_bytes=w.nbytes)

    def ref_a(w: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, ByteReadReport]:
        y = exact_reference_linear_l32_e4_fma(w, x)
        return _reference_argmax_bf16(y), ByteReadReport(logical_weight_bytes_orig=w.nbytes, bytes_read_reported=w.nbytes, coarse_bytes=w.nbytes)

    # 1. Honest reference passes both leaderboards.
    b_ok = evaluate_contract_b_candidate("ref_l32_e4_fma", ref_b, cases)
    a_ok = evaluate_contract_a_candidate("ref_argmax", ref_a, cases)
    checks["contract_b_accepts_exact_ref"] = b_ok["passed"]
    checks["contract_a_accepts_exact_ref"] = a_ok["passed"]
    checks["contract_a_disclosure_present"] = "NO LOGIT EQUIVALENCE" in a_ok["equivalence_disclosure"]

    # 2. Mutant: 1-bit flip in BF16 logits must fail Contract B.
    def flip_b(w: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, ByteReadReport | None]:
        y = exact_reference_linear_l32_e4_fma(w, x)
        y = y.copy()
        y[0, 0] ^= 0x0001
        return y, None

    checks["contract_b_catches_1bit_flip"] = not evaluate_contract_b_candidate("mut_1bit", flip_b, cases)["passed"]

    # 3. Mutant: wrong tie-breaker (highest index wins on tie) must fail Contract A.
    def high_tie_a(w: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, None]:
        f = _bf16_u16_to_f32(exact_reference_linear_l32_e4_fma(w, x))
        n = f.shape[-1]
        return np.array([(n - 1) - int(np.argmax(row[::-1])) for row in f], dtype=np.int64), None

    checks["contract_a_catches_tie_break_bug"] = not evaluate_contract_a_candidate("mut_high_tie", high_tie_a, cases)["passed"]

    # 4. Mutant: NaN-ignoring argmax (replaces NaN with -Inf) must fail Contract A.
    def nan_skip_a(w: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, None]:
        f = _bf16_u16_to_f32(exact_reference_linear_l32_e4_fma(w, x))
        return np.argmax(np.where(np.isnan(f), -np.inf, f), axis=-1), None

    checks["contract_a_catches_nan_skip"] = not evaluate_contract_a_candidate("mut_nan_skip", nan_skip_a, cases)["passed"]

    # 5. Lossy arms refused from Contract A and B, accepted on Separate Lossy Chart.
    b_lossy = evaluate_contract_b_candidate("mlx_q4", ref_b, cases, is_lossy=True)
    a_lossy = evaluate_contract_a_candidate("mlx_q4", ref_a, cases, is_lossy=True)
    sample_ref = exact_reference_linear_l32_e4_fma(cases[0]["w_u16"], cases[0]["x_u16"])
    lossy_chart = evaluate_lossy_arm("mlx_q4", "Q4_G64", sample_ref, sample_ref ^ 0x0001, effective_bpw=4.5)
    checks["lossy_rejected_from_contract_b"] = b_lossy["rejected_from_contract_b"]
    checks["lossy_rejected_from_contract_a"] = a_lossy["rejected_from_contract_a"]
    checks["lossy_chart_separate"] = lossy_chart["leaderboard"] == "SEPARATE_LOSSY_CHART"

    # 6. Byte-read auditor catches underreporting & unaccounted auxiliary buffers.
    bad_bytes = audit_byte_reads(
        ByteReadReport(
            logical_weight_bytes_orig=10000,
            bytes_read_reported=2000,
            coarse_bytes=2000,
            metadata_bytes=512,
            unaccounted_buffers=("norm_table",),
        )
    )
    good_bytes = audit_byte_reads(
        ByteReadReport(
            logical_weight_bytes_orig=10000,
            bytes_read_reported=3200,
            coarse_bytes=2000,
            refinement_bytes=500,
            metadata_bytes=512,
            survivor_index_bytes=188,
            sparse_rows_read=5,
            row_payload_bytes=100,
            cacheline_bytes=128,
        )
    )
    checks["byte_auditor_catches_underreport"] = (not bad_bytes["passed"]) and len(bad_bytes["issues"]) == 2
    checks["byte_auditor_tracks_cacheline_overfetch"] = good_bytes["passed"] and good_bytes["overfetch_ratio"] > 1.0

    # 7. Timing harness refuses pairs < 10 without --smoke, and rejects borderline threshold.
    refused_short = False
    try:
        run_10pair_timing("short", [sys.executable, "-c", "pass"], [sys.executable, "-c", "pass"], pairs=5)
    except ValueError:
        refused_short = True
    checks["timing_refuses_lt_10_pairs"] = refused_short

    toy = (
        "import json, os, time\n"
        "t0 = time.perf_counter(); s = sum(range(200000)); dt = time.perf_counter() - t0\n"
        "open(os.environ['PRISM_BENCH_OUT'], 'w').write(json.dumps({'decode_tok_per_s': 1.0/max(dt,1e-9), 'swapouts_delta': 0}))\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        rep = run_10pair_timing(
            "self_test_10pair",
            [sys.executable, "-c", toy],
            [sys.executable, "-c", toy],
            pairs=10,
            cooldown_s=0.0,
            claimed_threshold=1.05,
            allow_contaminated=True,
            out_prefix=Path(tmp) / "t10",
        )
    checks["timing_10pair_runs_and_enforces_ci_low"] = (
        len(rep["raw_samples"]) == 20
        and (not rep["clears_threshold_ci95_low"])
        and rep["whole_system_power"] == WHOLE_SYSTEM_POWER_VERDICT
    )

    # 8. Cross-check reference tie-breaking + Metal FTZ subnormal behavior matches live MLX 0.33.0.
    tie_vec = np.array([1.0, 2.0, 2.0, np.nan, 3.0], dtype=np.float32)
    sub_u16 = np.array([[0x0000, 0x0001, 0x007F, 0x807F]], dtype=np.uint16)
    sub_neg_u16 = np.array([[0x807F, 0x0000]], dtype=np.uint16)
    checks["tie_rule_matches_mlx_0330"] = (
        int(_reference_argmax_bf16(_f32_to_bf16_u16_rn(tie_vec)).item())
        == int(mx.argmax(mx.array(tie_vec)).item())
        == 3
        and int(_reference_argmax_bf16(sub_u16).item())
        == int(mx.argmax(mx.array(sub_u16).view(mx.bfloat16)).item())
        == 0
        and int(_reference_argmax_bf16(sub_neg_u16).item())
        == int(mx.argmax(mx.array(sub_neg_u16).view(mx.bfloat16)).item())
        == 0
    )
    # 9. Mutant: non-FTZ np.argmax must fail Contract A on subnormal stress case.
    def no_ftz_a(w: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, None]:
        return np.argmax(_bf16_u16_to_f32(exact_reference_linear_l32_e4_fma(w, x)), axis=-1), None

    checks["contract_a_catches_non_ftz_subnormal"] = not evaluate_contract_a_candidate("mut_no_ftz", no_ftz_a, cases)["passed"]

    return {
        "passed": all(checks.values()),
        "n_stress_cases": len(cases),
        "checks": checks,
        "contract_a_tie_rule": CONTRACT_A_TIE_RULE,
        "whole_system_power_verdict": WHOLE_SYSTEM_POWER_VERDICT,
        "hw_dram_bytes_verdict": HW_DRAM_BYTES_VERDICT,
        "byte_counter_label": BYTE_COUNTER_LABEL,
        "timing_sample_ci": rep["paired_speedup_ci"],
    }


def run_veto4_mode_raw_regression(cases: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Permanent VETO #4 regression gate: MODE_RAW adaptive lm_head must never raise KeyError: 's1'."""
    exec_dir = LAB_DIR / "adaptive" / "exec"
    if str(exec_dir) not in sys.path:
        sys.path.insert(0, str(exec_dir))
    from dyad_core import MODE_RAW as DYAD_RAW, encode_int6_e8m0_tail  # noqa: E402
    from e1m7_ba_core import PrismAdaptV2Runner  # noqa: E402

    use_cases = list(cases) if cases is not None else build_stress_cases(seed=20261221)
    runner = PrismAdaptV2Runner(track_bytes=True)
    fails: list[str] = []
    mode_raw_tested = 0
    for c in use_cases:
        dm = encode_int6_e8m0_tail(c["w_u16"])
        xm = mx.array(c["x_u16"]).view(mx.bfloat16)
        runner.reset_counters()
        try:
            got_toks, surv, fb = runner.adaptive_lm_head_argmax_batch(xm, dm)
        except Exception as exc:
            fails.append(f"{c['name']}(mode={dm.mode}):EXC:{type(exc).__name__}:{exc}")
            continue
        if dm.mode == DYAD_RAW:
            mode_raw_tested += 1
            ref_toks = np.array(
                mx.argmax(mx.matmul(xm, mx.array(c["w_u16"]).view(mx.bfloat16).T), axis=-1)
            ).tolist()
            if got_toks != ref_toks or fb != xm.shape[0] or surv != 0 or runner.total_prism_bytes <= 0:
                fails.append(f"{c['name']}:got={got_toks},ref={ref_toks},fb={fb},surv={surv},bytes={runner.total_prism_bytes}")
        else:
            ref_toks = _reference_argmax_bf16(exact_reference_linear_l32_e4_fma(c["w_u16"], c["x_u16"])).tolist()
            if got_toks != ref_toks or runner.total_prism_bytes <= 0:
                fails.append(f"{c['name']}(mode={dm.mode}):got={got_toks},ref={ref_toks},bytes={runner.total_prism_bytes}")
    return {
        "passed": len(fails) == 0 and mode_raw_tested >= 15,
        "n_cases": len(use_cases),
        "mode_raw_tested": mode_raw_tested,
        "fails": fails,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-leaderboard adaptive verification harness")
    parser.add_argument("--self-test", action="store_true", help="Run adversarial harness self-tests")
    parser.add_argument("--regress-veto4", action="store_true", help="Run permanent VETO #4 MODE_RAW regression gate")
    parser.add_argument("--json-out", type=str, default=str(OUT_DIR / "verify_adaptive_selftest.json"))
    args = parser.parse_args(argv)
    if not args.self_test and not args.regress_veto4:
        parser.error("Run with --self-test and/or --regress-veto4.")
    out: dict[str, Any] = {}
    ok = True
    if args.self_test:
        res = run_self_test()
        out.update(res)
        ok = ok and bool(res["passed"])
    if args.regress_veto4:
        v4 = run_veto4_mode_raw_regression()
        out["veto4_mode_raw_regression"] = v4
        ok = ok and bool(v4["passed"])
    out["passed"] = ok
    Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n")
    keep = ("passed", "n_stress_cases", "checks", "veto4_mode_raw_regression", "hw_dram_bytes_verdict", "byte_counter_label")
    print(json.dumps({k: out[k] for k in keep if k in out}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
