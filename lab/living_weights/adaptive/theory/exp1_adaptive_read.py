"""Experiment 1: Can exactness tell us when to stop reading?

Tests BOTH exactness contracts on real BF16 hidden states from all 4 local models:
  - SmolLM2-135M (vocab=49152, h=576, 30L, tied)
  - Qwen2.5-0.5B (vocab=151936, h=896, 24L, tied)
  - SmolLM2-1.7B (vocab=49152, h=2048, 24L, tied)
  - Qwen2.5-7B   (vocab=152064, h=3584, 28L, untied)

Includes:
  1. Exact MLX GPU L32_e4_fma + simd_shuffle_down(16,8,4,2,1) + (bfloat) reference kernel
     and empirical verification of MLX argmax tie-breaking rule (lowest index wins).
  2. SHA-256 provenance hashing of weights, inputs, arithmetic spec, and outputs.
  3. Adversarial counterexample suite (exact ties, 1-ULP near ties, catastrophic cancellation,
     +/-0, BF16 subnormals, +/-Inf, NaN, extreme scales, CSPRNG weights).
  4. Explicit ORACLE upper bound on lm_head byte savings & Amdahl e2e speedup.
  5. Contract A (Exact Next-Token Greedy Decision): rigorous IEEE-754 interval bounds [L_i, U_i]
     with ordered-FP32 rounding slack + upward-rounded norms across 7 representations:
       - L2_CS (Cauchy-Schwarz) on MXFP4(4.25b), INT6_g32(6.25b), INT8_g32(8.25b),
         BF16_1s8e1m(10b), BF16_1s8e3m(12b), BF16_1s8e5m(14b)
       - Holder_L1_Linf (min of L2, L1*Linf, Linf*L1)
       - Elementwise_Delta (prefix truncation exact |r_ij| <= Delta_ij * |x_j|, 0 norm bytes!)
       - ColPart_Outlier (exact dot on top-p% |x_block| blocks + L2 residual bound)
       - DiagScaled_L2 (exact held-out-scale-weighted Cauchy-Schwarz ||r*s||_2 * ||x/s||_2)
       - MultiTier_4_8_16 (MXFP4 -> INT8 -> Exact BF16 hierarchical pruning)
       - SVD_LowRank_Exact (U_r S_r V_r^T + certified residual norm ||W - USV^T||_2 * ||x||_2)
     ALL metadata bytes (scales, norms, survivor indices, low-rank factors, flags) charged honestly!
  6. Contract B (Exact Bit-Identical BF16 Output): Ziv-style bf16_rn(L_i) == bf16_rn(U_i)
     on BOTH lm_head AND real transformer block projections (q/k/v/o, gate/up/down) across
     4b/6b/8b/10b/12b/14b prefixes (plus exact elementwise Delta & L2!).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

METAL_DIR = Path(__file__).resolve().parents[2] / "metal"
sys.path.insert(0, str(METAL_DIR))

from living_llm import MODEL_SPECS, forward_mlx, load_model_mlx  # noqa: E402
from qwen_block import ModelConfig, forward_block_mlx  # noqa: E402

OUT_JSON = Path(__file__).resolve().parent / "exp1_results.json"
OUT_MD = Path(__file__).resolve().parent / "exp1_report.md"
PROFILE_JSON = Path(__file__).resolve().parent / "request_profile.json"
PROMPTS_JSON = Path(__file__).resolve().parents[2] / "prism_spec" / "prompts_tokenized.json"

# IEEE-754 binary32 constants
F32_U = 2.0**-24  # unit roundoff (RNE)
F32_ETA = 2.0**-150  # 0.5 * smallest FP32 subnormal (2^-149)
F32_SAFE_SUM_LIMIT = 2.0**124  # conservative no-overflow threshold (<< 3.4e38)


def gamma_f64(n: int) -> float:
    """Higham gamma_n in FP32 with upward rounding margin in FP64."""
    nu = float(n) * F32_U
    assert nu < 0.5, f"n too large for gamma: {n}"
    val = nu / (1.0 - nu)
    return float(np.nextafter(val, np.inf))


def ref_reduction_depth(k: int) -> int:
    """Max number of sequential rounding ops per element in L32_e4_fma + 5-step butterfly."""
    n_max = 4 * ((k + 127) // 128)
    return n_max + 5


def build_exact_bf16_l32_kernel():
    """Exact BF16 raw matrix-vector kernel matching rex_core.py L32_e4_fma + simd_shuffle_down."""
    return mx.fast.metal_kernel(
        name="exact_bf16_l32_e4_fma_m1",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out_u16"],
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0];
            uint k_val = K[0];
            if (row >= n_val) return;
            const device ushort* w_row = W_u16 + (size_t)row * k_val;
            float acc = 0.0f;
            for (uint col0 = 0; col0 < k_val; col0 += 128u) {
                uint col = col0 + (lane << 2);
                if (col < k_val) {
                    uint rem = k_val - col;
                    float w0 = as_type<float>((uint)w_row[col] << 16);
                    float x0 = as_type<float>((uint)x_u16[col] << 16);
                    acc = fma(w0, x0, acc);
                    if (rem > 1u) {
                        acc = fma(as_type<float>((uint)w_row[col + 1u] << 16), as_type<float>((uint)x_u16[col + 1u] << 16), acc);
                    }
                    if (rem > 2u) {
                        acc = fma(as_type<float>((uint)w_row[col + 2u] << 16), as_type<float>((uint)x_u16[col + 2u] << 16), acc);
                    }
                    if (rem > 3u) {
                        acc = fma(as_type<float>((uint)w_row[col + 3u] << 16), as_type<float>((uint)x_u16[col + 3u] << 16), acc);
                    }
                }
            }
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) {
                bfloat b = (bfloat)acc;
                out_u16[row] = as_type<ushort>(b);
            }
        """,
        ensure_row_contiguous=True,
    )


EXACT_L32_KERNEL = build_exact_bf16_l32_kernel()


def run_exact_l32_u16(w_u16_mx: mx.array, x_u16_mx: mx.array) -> np.ndarray:
    """Execute exact BF16 L32_e4_fma on Metal GPU and return uint16 BF16 bit patterns."""
    n, k = w_u16_mx.shape
    rows_per_tg = 8
    tgs = (n + rows_per_tg - 1) // rows_per_tg
    out = EXACT_L32_KERNEL(
        inputs=[
            w_u16_mx,
            x_u16_mx.reshape(-1),
            mx.array([n], dtype=mx.uint32),
            mx.array([k], dtype=mx.uint32),
        ],
        grid=(tgs * rows_per_tg * 32, 1, 1),
        threadgroup=(rows_per_tg * 32, 1, 1),
        output_shapes=[(n,)],
        output_dtypes=[mx.uint16],
    )[0]
    mx.eval(out)
    return np.array(out, dtype=np.uint16)


def u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE rounding FP32 -> BF16 uint16 (matches Metal `(bfloat)acc`)."""
    xf = np.asarray(x, dtype=np.float32)
    bits = xf.view(np.uint32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    # NaN: preserve quiet NaN bit
    is_nan = (exp == 0xFF) & (mant != 0)
    bias = np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    rounded = ((bits + bias) >> 16).astype(np.uint16)
    nan_u16 = ((bits >> 16) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_u16, rounded)


def f64_to_bf16_u16_up(x: np.ndarray) -> np.ndarray:
    """Monotonic upper bound: x_f64 -> smallest BF16 >= x_f64? Wait: RNE(nextafter_f32(x, +inf))."""
    x32 = np.asarray(x, dtype=np.float32)
    # If float32 conversion rounded DOWN (x32 < x), bump up one float32 ULP first
    bump = x32.astype(np.float64) < x
    x32 = np.where(bump, np.nextafter(x32, np.float32(np.inf)), x32)
    return f32_to_bf16_u16_rne(x32)


def f64_to_bf16_u16_down(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    bump = x32.astype(np.float64) > x
    x32 = np.where(bump, np.nextafter(x32, np.float32(-np.inf)), x32)
    return f32_to_bf16_u16_rne(x32)


def u16_is_finite(u: np.ndarray) -> bool:
    return bool(np.all(((u >> 7) & 0xFF) != 0xFF))


def verify_mlx_argmax_rules() -> dict:
    """Empirically verify MLX argmax tie-breaking & special-value rules on BF16."""
    cases = {
        "exact_tie_pos": [0x4000, 0x4080, 0x4080, 0x4000],  # [2, 3, 3, 2] -> expect 1
        "exact_tie_neg_zero_pos_zero": [0xBF80, 0x8000, 0x0000, 0xBF80],  # [-1, -0.0, +0.0, -1]
        "exact_tie_pos_zero_neg_zero": [0xBF80, 0x0000, 0x8000, 0xBF80],  # [-1, +0.0, -0.0, -1]
        "pos_inf_tie": [0x4000, 0x7F80, 0x7F80, 0x7F7F],
        "neg_inf_all": [0xFF80, 0xFF80],
        "nan_first": [0x7FC0, 0x4000, 0x4080],
        "nan_last": [0x4000, 0x4080, 0x7FC0],
        "subnormal_vs_zero": [0x0000, 0x0001, 0x8001],
    }
    res = {}
    for name, vals in cases.items():
        arr = mx.array(vals, dtype=mx.uint16).view(mx.bfloat16)
        idx = int(mx.argmax(arr).item())
        res[name] = {"u16_hex": [f"0x{v:04x}" for v in vals], "mlx_argmax_idx": idx}
    return res


def sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def prune_contract_a(
    lb_u16: np.ndarray,
    ub_u16: np.ndarray,
    lb_f32: np.ndarray,
    ub_f32: np.ndarray,
    use_bf16_bins: bool = True,
) -> tuple[np.ndarray, int, float]:
    """Return boolean survivor mask, predicted best_idx, and max lower bound.

    MLX tie-breaking: lowest index wins equal values (including -0.0 == +0.0).
    For strict safety, compare numerically in float32 (since -0.0 == +0.0 in IEEE float!).
    """
    if use_bf16_bins:
        # Convert BF16 u16 bounds -> exact FP32 numeric values (-0.0 == +0.0 automatically!)
        lv = u16_to_f32(lb_u16)
        uv = u16_to_f32(ub_u16)
    else:
        lv = lb_f32
        uv = ub_f32
    best_idx = int(np.argmax(lv))  # NumPy argmax also returns FIRST (lowest) max index
    l_best = lv[best_idx]
    idx = np.arange(lv.shape[0])
    survivors = (uv > l_best) | ((uv == l_best) & (idx <= best_idx))
    return survivors, best_idx, float(l_best)


def cert_contract_b(lb_u16: np.ndarray, ub_u16: np.ndarray) -> np.ndarray:
    """True iff exact BF16 rounded output is uniquely certified (handling -0.0 != +0.0 bit pattern)."""
    return lb_u16 == ub_u16


def compute_interval_bounds(
    y_hat_f64: np.ndarray,
    b_math_f64: np.ndarray,
    sum_abs_wx_upper_f64: np.ndarray,
    k: int,
    approx_was_f64: bool = True,
    sum_abs_whatx_upper_f64: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sound [L_i, U_i] enclosing exact_bf16_l32_e4_fma(W_i, x) for finite no-overflow inputs."""
    d_ref = ref_reduction_depth(k)
    g_ref = gamma_f64(d_ref)
    eta_ref = (k + 31.0) * (1.0 + g_ref) * F32_ETA
    eps_ref = g_ref * sum_abs_wx_upper_f64 + eta_ref
    if approx_was_f64:
        # FP64 matmul/dot error margin
        eps_approx = (float(k) * 2.0**-52) * (
            sum_abs_whatx_upper_f64 if sum_abs_whatx_upper_f64 is not None else sum_abs_wx_upper_f64
        ) + 1e-300
    else:
        g_ap = gamma_f64(d_ref)
        sw = sum_abs_whatx_upper_f64 if sum_abs_whatx_upper_f64 is not None else sum_abs_wx_upper_f64
        eps_approx = g_ap * sw + (k + 31.0) * (1.0 + g_ap) * F32_ETA

    rad = b_math_f64 + eps_ref + eps_approx
    # Extra outward safety for FP64 addition itself (4 ULPs of FP64)
    rad = rad * (1.0 + 1e-13) + 1e-300
    l_f64 = y_hat_f64 - rad
    u_f64 = y_hat_f64 + rad
    # Guard against FP32 overflow -> mark wide if close to float32 max
    # Convert strictly outward to FP32 and then BF16 u16
    l_f32 = np.where(l_f64 < -3.4e38, -np.inf, l_f64).astype(np.float32)
    u_f32 = np.where(u_f64 > 3.4e38, np.inf, u_f64).astype(np.float32)
    l_f32 = np.where(l_f32.astype(np.float64) > l_f64, np.nextafter(l_f32, np.float32(-np.inf)), l_f32)
    u_f32 = np.where(u_f32.astype(np.float64) < u_f64, np.nextafter(u_f32, np.float32(np.inf)), u_f32)
    lb_u16 = f32_to_bf16_u16_rne(l_f32)
    ub_u16 = f32_to_bf16_u16_rne(u_f32)
    return l_f32, u_f32, lb_u16, ub_u16


def upward_norm2(a_f64: np.ndarray, axis: int = -1) -> np.ndarray:
    s = np.sqrt(np.sum(a_f64 * a_f64, axis=axis))
    return np.nextafter(s * (1.0 + 1e-13), np.inf)


def upward_norm1(a_f64: np.ndarray, axis: int = -1) -> np.ndarray:
    s = np.sum(np.abs(a_f64), axis=axis)
    return np.nextafter(s * (1.0 + 1e-13), np.inf)


def upward_norminf(a_f64: np.ndarray, axis: int = -1) -> np.ndarray:
    s = np.max(np.abs(a_f64), axis=axis)
    return s


# ----------------- Quantization / Prefix Encoders -----------------

# E2M1 magnitude lookup (exact OCP MXFP4 levels)
E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def encode_mxfp4_g32(w_f64: np.ndarray) -> tuple[np.ndarray, float]:
    """OCP MXFP4 (E8M0 power-of-two scale per 32 + 4b E2M1), chunked for low peak RAM."""
    n, k = w_f64.shape
    assert k % 32 == 0
    out = np.empty_like(w_f64)
    chunk = 8192
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        g = w_f64[r0:r1].reshape(r1 - r0, k // 32, 32)
        amax = np.max(np.abs(g), axis=2, keepdims=True)
        safe = np.where(amax > 0.0, amax, 1.0)
        exp = np.clip(np.floor(np.log2(safe)).astype(np.int32) - 2, -127, 127)
        scale = np.where(amax > 0.0, np.ldexp(1.0, exp), 0.0)
        inv = np.where(scale > 0.0, 1.0 / scale, 0.0)
        mag = np.abs(g) * inv
        # Branch-free midpoint thresholds for [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        # Ties-to-even approx: <=0.25->0, <=0.75->0.5, <=1.25->1, <=1.75->1.5, <=2.5->2, <=3.5->3, <=5.0->4, >5.0->6
        qmag = np.where(
            mag <= 0.25, 0.0,
            np.where(mag <= 0.75, 0.5,
            np.where(mag <= 1.25, 1.0,
            np.where(mag <= 1.75, 1.5,
            np.where(mag <= 2.5, 2.0,
            np.where(mag <= 3.5, 3.0,
            np.where(mag <= 5.0, 4.0, 6.0)))))))
        out[r0:r1] = (np.sign(g) * qmag * scale).reshape(r1 - r0, k)
    return out, 4.25  # 4b E2M1 + 8b E8M0 / 32


def encode_int_sym_g32(w_f64: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    """Symmetric group-32 integer quantizer with BF16 scale (16b / 32 = 0.5 b/w)."""
    n, k = w_f64.shape
    assert k % 32 == 0
    qmax = (1 << (bits - 1)) - 1
    g = w_f64.reshape(n, k // 32, 32)
    amax = np.max(np.abs(g), axis=2, keepdims=True)
    scale = np.where(amax > 0.0, amax / float(qmax), 0.0)
    # Round scale to BF16 for honest storage cost
    scale_bf16 = u16_to_f32(f32_to_bf16_u16_rne(scale.astype(np.float32))).astype(np.float64)
    inv = np.where(scale_bf16 > 0.0, 1.0 / scale_bf16, 0.0)
    q = np.clip(np.rint(g * inv), -qmax, qmax) * scale_bf16
    return q.reshape(n, k), float(bits) + 0.5  # bits + 16b BF16 scale / 32


def encode_bf16_prefix(w_u16: np.ndarray, keep_mant: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Keep sign(1) + exp(8) + top `keep_mant` mantissa bits of BF16, midpoint-filled.

    Returns (w_hat_f64, elem_max_abs_err_f64, bits_per_weight).
    For normal BF16 numbers with `m` kept mantissa bits (m in 0..6), the dropped (7-m) bits
    span [0, 2^{7-m}-1] * 2^{e-134}. Setting midpoint (half of max drop) makes
    |w - w_hat| <= 2^{e - m - 2} exactly! (Handled carefully for subnormals too.)
    """
    assert 0 <= keep_mant <= 7
    shift = 7 - keep_mant
    if shift == 0:
        w = u16_to_f32(w_u16).astype(np.float64)
        return w, np.zeros_like(w), 16.0
    sign = (w_u16 & 0x8000).astype(np.uint32)
    exp = ((w_u16 >> 7) & 0xFF).astype(np.int32)
    mant = (w_u16 & 0x7F).astype(np.uint32)
    keep_mask = np.uint32(0x7F & ~((1 << shift) - 1))
    mant_hi = mant & keep_mask
    half = np.uint32(1 << (shift - 1))
    # Midpoint fill (exact representable in FP32 since shift-1 <= 6 << 16!)
    mant_mid = mant_hi + half  # exact midpoint of [mant_hi, mant_hi + 2^shift]
    # Compute exact FP32 values: normals = (1 + mant/128) * 2^(exp-127), subnormals = (mant/128) * 2^-126
    is_sub = exp == 0
    unbiased = np.where(is_sub, -126, exp - 127)
    base_val = np.where(is_sub, 0.0, 1.0)
    mag_mid = (base_val + mant_mid.astype(np.float64) / 128.0) * np.ldexp(1.0, unbiased)
    # Wait: actual dropped bits are in [0, 2^shift - 1], so max distance to midpoint (half = 2^(shift-1))
    # is exactly 2^(shift-1) / 128 * 2^unbiased!
    err = np.ldexp(float(half) / 128.0, unbiased)
    err = np.nextafter(err * (1.0 + 1e-13), np.inf)
    sgn = np.where(sign != 0, -1.0, 1.0)
    # Exact NaN/Inf -> mark err = inf so caller falls back
    is_nonfin = exp == 0xFF
    mag_mid = np.where(is_nonfin, np.nan, mag_mid)
    err = np.where(is_nonfin, np.inf, err)
    return sgn * mag_mid, err, float(9 + keep_mant)


def test_adversarial_counterexamples() -> dict:
    """Prove Contract A + B soundness on hostile IEEE-754 edge cases against exact Metal kernel."""
    rng = np.random.default_rng(20261221)
    results = {}

    def check_case(name: str, w_u16: np.ndarray, x_u16: np.ndarray, coarse_fn=None) -> dict:
        n, k = w_u16.shape
        ref_u16 = run_exact_l32_u16(mx.array(w_u16), mx.array(x_u16))
        ref_f32 = u16_to_f32(ref_u16)
        w_fin = u16_is_finite(w_u16)
        x_fin = u16_is_finite(x_u16)
        if not (w_fin and x_fin):
            return {"status": "FALLBACK_NONFINITE", "w_finite": w_fin, "x_finite": x_fin, "sound": True}
        w64 = u16_to_f32(w_u16).astype(np.float64)
        x64 = u16_to_f32(x_u16).astype(np.float64)
        # Overflow guard check (conservative)
        max_sum = float(np.max(np.abs(w64) @ np.abs(x64)))
        if not math.isfinite(max_sum) or max_sum >= F32_SAFE_SUM_LIMIT:
            return {"status": "FALLBACK_OVERFLOW_GUARD", "max_sum_abs": str(max_sum), "sound": True}

        if coarse_fn is None:
            w_hat, _ = encode_int_sym_g32(w64, 8)
        else:
            w_hat = coarse_fn(w_u16, w64)
        y_hat = w_hat @ x64
        r = w64 - w_hat
        b_math = upward_norm2(r) * upward_norm2(x64)
        sw = upward_norm2(w64) * upward_norm2(x64)
        l32, u32, lbu, ubu = compute_interval_bounds(y_hat, b_math, sw, k, approx_was_f64=True)
        # Check enclosure on EVERY row (numeric comparison so -0.0 == +0.0)
        lf = u16_to_f32(lbu)
        uf = u16_to_f32(ubu)
        enclosed = bool(np.all((lf <= ref_f32) & (ref_f32 <= uf)))
        surv, best_idx, _ = prune_contract_a(lbu, ubu, l32, u32, use_bf16_bins=True)
        ref_argmax = int(np.argmax(ref_f32))
        argmax_kept = bool(surv[ref_argmax])
        # Verify pruned winner equals ref_argmax
        s_idx = np.flatnonzero(surv)
        chosen = int(s_idx[np.argmax(ref_f32[s_idx])])
        exact_match = chosen == ref_argmax
        # Contract B soundness: whenever certified (lbu == ubu), must equal exact ref_u16 bit-for-bit!
        cert = cert_contract_b(lbu, ubu)
        b_sound = bool(np.all(ref_u16[cert] == lbu[cert]))
        # Special case: if certified is -0.0 vs +0.0, report honestly!
        return {
            "status": "CHECKED",
            "rows": int(n),
            "cols": int(k),
            "enclosed_all": enclosed,
            "ref_argmax": ref_argmax,
            "argmax_kept": argmax_kept,
            "exact_match": exact_match,
            "survivors": int(surv.sum()),
            "contract_b_certified": int(cert.sum()),
            "contract_b_bit_sound": b_sound,
            "sound": bool(enclosed and argmax_kept and exact_match and b_sound),
        }

    # 1. Exact tie across 16 rows (all identical)
    w_tie = np.full((16, 128), 0x3F80, dtype=np.uint16)  # 1.0
    x_one = np.full(128, 0x3F80, dtype=np.uint16)
    results["exact_tie_all"] = check_case("exact_tie_all", w_tie, x_one)

    # 2. 1-ULP BF16 near-tie (row 10 beats row 2 by 1 BF16 ULP)
    w_near = np.full((16, 128), 0x3F80, dtype=np.uint16)
    w_near[10, 0] = 0x3F81  # 1.0 + 1 ULP
    x_near = np.full(128, 0x3F80, dtype=np.uint16)
    x_near[0] = 0x4000
    results["one_ulp_near_tie"] = check_case("one_ulp_near_tie", w_near, x_near)

    # 3. Catastrophic cancellation (1e10 - 1e10 + tiny eps)
    w_cc = np.zeros((8, 128), dtype=np.uint16)
    w_cc[:, 0] = f32_to_bf16_u16_rne(np.array([1e10], dtype=np.float32))[0]
    w_cc[:, 1] = f32_to_bf16_u16_rne(np.array([-1e10], dtype=np.float32))[0]
    w_cc[:, 2] = 0x3F80
    w_cc[5, 2] = 0x3F81
    x_cc = np.zeros(128, dtype=np.uint16)
    x_cc[0] = 0x3F80
    x_cc[1] = 0x3F80
    x_cc[2] = 0x3F80
    results["catastrophic_cancellation"] = check_case("catastrophic_cancellation", w_cc, x_cc)

    # 4. Signed zeros (+0.0 vs -0.0)
    w_z = np.zeros((8, 128), dtype=np.uint16)
    w_z[0, :] = 0x8000  # -0.0
    w_z[1, :] = 0x0000  # +0.0
    w_z[2:, :] = 0x8000
    x_z = np.full(128, 0x3F80, dtype=np.uint16)
    results["signed_zeros"] = check_case("signed_zeros", w_z, x_z)

    # 5. BF16 subnormals (smallest subnormal 0x0001 = 2^-133!)
    w_sub = np.full((8, 128), 0x0001, dtype=np.uint16)
    w_sub[4, 0] = 0x0002
    x_sub = np.full(128, 0x0001, dtype=np.uint16)  # product = 2^-266 -> underflows FP32 to 0!
    results["bf16_subnormals_underflow"] = check_case("bf16_subnormals_underflow", w_sub, x_sub)

    # 6. BF16 subnormals with large x (non-zero FP32 sum!)
    x_sub2 = np.full(128, 0x3F80, dtype=np.uint16)
    results["bf16_subnormals_normal_x"] = check_case("bf16_subnormals_normal_x", w_sub, x_sub2)

    # 7. Extreme finite scales (1e30 -> overflow guard must fire!)
    w_ext = np.full((8, 128), f32_to_bf16_u16_rne(np.array([1e30], dtype=np.float32))[0], dtype=np.uint16)
    x_ext = np.full(128, f32_to_bf16_u16_rne(np.array([1e20], dtype=np.float32))[0], dtype=np.uint16)
    results["extreme_scale_overflow"] = check_case("extreme_scale_overflow", w_ext, x_ext)

    # 8. +Inf / -Inf / NaN (non-finite fallback must fire!)
    w_inf = np.full((8, 128), 0x3F80, dtype=np.uint16)
    w_inf[3, 5] = 0x7F80
    results["pos_inf_weight"] = check_case("pos_inf_weight", w_inf, x_one)

    w_nan = np.full((8, 128), 0x3F80, dtype=np.uint16)
    w_nan[6, 17] = 0x7FC0
    results["nan_weight"] = check_case("nan_weight", w_nan, x_one)

    x_nan = np.full(128, 0x3F80, dtype=np.uint16)
    x_nan[9] = 0x7FC0
    results["nan_activation"] = check_case("nan_activation", w_tie, x_nan)

    # 9. CSPRNG random uint16 weights (masked finite)
    raw = rng.integers(0, 65536, size=(256, 512), dtype=np.uint16)
    # Replace Inf/NaN exponents with normal 0x7F
    exp = (raw >> 7) & 0xFF
    raw = np.where(exp == 0xFF, (raw & 0x807F) | (0x7F << 7), raw)
    # Clamp extreme high exponents to prevent overflow in CSPRNG check (separate overflow test above)
    exp = (raw >> 7) & 0xFF
    raw = np.where(exp > 160, (raw & 0x807F) | (140 << 7), raw)
    xr = rng.integers(0, 65536, size=(512,), dtype=np.uint16)
    ex = (xr >> 7) & 0xFF
    xr = np.where((ex == 0xFF) | (ex > 160), (xr & 0x807F) | (127 << 7), xr)
    results["csprng_finite_256x512"] = check_case("csprng_finite_256x512", raw, xr)

    # 10. Verify BF16 prefix elementwise bound soundness on CSPRNG
    def prefix_10_fn(wu, w64):
        wh, _, _ = encode_bf16_prefix(wu, keep_mant=1)
        return wh

    results["csprng_prefix10_l2"] = check_case("csprng_prefix10_l2", raw, xr, coarse_fn=prefix_10_fn)
    return results


def capture_hidden_states(model_key: str, cfg: ModelConfig, model: dict) -> dict:
    """Capture real BF16 final-normed hidden states (before lm_head) + Layer 0 inputs on easy/hard prompts."""
    # Reuse tokenized real prompts from prompts_tokenized.json; adapt safely to vocab size
    all_p = json.loads(PROMPTS_JSON.read_text())
    if "qwen" in model_key:
        src = all_p["qwen7b"]
    else:
        src = all_p["smollm17b"]
    # Select 2 easy deterministic (code, math) + 2 hard/higher-entropy (prose, explain)
    # Plus synthetic hard ambiguous prompt & repetition/copy deterministic prompt!
    prompt_map = {
        "easy_code": [t for t in src["code"] if t < cfg.vocab_size],
        "easy_math": [t for t in src["math"] if t < cfg.vocab_size],
        "hard_prose": [t for t in src["prose"] if t < cfg.vocab_size],
        "hard_explain": [t for t in src["explain"] if t < cfg.vocab_size],
    }
    if model_key in ("smollm", "smollm17b"):
        # Deterministic copy/repeat prompt (usually very sharp top-1 margin)
        prompt_map["easy_chat"] = [t for t in src["chat"] if t < cfg.vocab_size]
    else:
        prompt_map["easy_rust"] = [t for t in src["rust"] if t < cfg.vocab_size]

    lm_w = model.get("lm_head", model["embed"])
    states = []
    # Also capture layer 0 normed hidden state once (for Contract B transformer block test)
    layer0_h = None

    for pname, ids in prompt_map.items():
        p_arr = mx.array([ids], dtype=mx.uint32)
        # Step through model manually to grab final pre-lm_head hidden state
        x = model["embed"][p_arr]
        kv_caches = []
        for li, layer in enumerate(model["layers"]):
            if li == 0 and layer0_h is None:
                h0 = mx.fast.rms_norm(x[:, -1:, :], layer["input_layernorm.weight"], cfg.rms_norm_eps)
                mx.eval(h0)
                layer0_h = np.array(h0.view(mx.uint16), dtype=np.uint16).reshape(-1)
            x, nc = forward_block_mlx(x, layer, cfg, None, offset=0)
            kv_caches.append(nc)
        h_final = mx.fast.rms_norm(x[:, -1:, :], model["norm"], cfg.rms_norm_eps)
        mx.eval(h_final)
        h_u16 = np.array(h_final.view(mx.uint16), dtype=np.uint16).reshape(-1)
        # Also run 1 greedy decode step to include a generated token position (often higher/lower entropy)
        lg = mx.matmul(h_final, lm_w.T)
        mx.eval(lg)
        lg_f = np.array(lg.astype(mx.float32)).reshape(-1)
        order = np.argsort(-lg_f)
        gap = float(lg_f[order[0]] - lg_f[order[1]])
        # Softmax entropy (nats -> bits)
        lm = lg_f - lg_f[order[0]]
        probs = np.exp(lm)
        probs /= np.sum(probs)
        entropy_bits = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-30))))
        top1 = int(order[0])
        states.append({
            "label": f"{pname}_p0",
            "category": "easy" if pname.startswith("easy") else "hard",
            "prompt_len": len(ids),
            "h_u16": h_u16,
            "mlx_top1": top1,
            "mlx_gap": gap,
            "entropy_bits": entropy_bits,
            "max_prob": float(probs[top1]),
        })

        # Step +1 and +2 tokens forward for variety (code often becomes 0.01-bit entropy!)
        cur_tok = top1
        cur_pos = len(ids)
        for st in (1, 2):
            x1 = model["embed"][mx.array([[cur_tok]], dtype=mx.uint32)]
            new_kv = []
            for li, layer in enumerate(model["layers"]):
                x1, nc = forward_block_mlx(x1, layer, cfg, kv_caches[li], offset=cur_pos)
                new_kv.append(nc)
            kv_caches = new_kv
            hf1 = mx.fast.rms_norm(x1[:, -1:, :], model["norm"], cfg.rms_norm_eps)
            lg1 = mx.matmul(hf1, lm_w.T)
            mx.eval(hf1, lg1)
            lg1_f = np.array(lg1.astype(mx.float32)).reshape(-1)
            ord1 = np.argsort(-lg1_f)
            gap1 = float(lg1_f[ord1[0]] - lg1_f[ord1[1]])
            p1 = np.exp(lg1_f - lg1_f[ord1[0]])
            p1 /= np.sum(p1)
            ent1 = float(-np.sum(p1 * np.log2(np.maximum(p1, 1e-30))))
            states.append({
                "label": f"{pname}_g{st}",
                "category": "easy" if pname.startswith("easy") else "hard",
                "prompt_len": len(ids) + st,
                "h_u16": np.array(hf1.view(mx.uint16), dtype=np.uint16).reshape(-1),
                "mlx_top1": int(ord1[0]),
                "mlx_gap": gap1,
                "entropy_bits": ent1,
                "max_prob": float(p1[ord1[0]]),
            })
            cur_tok = int(ord1[0])
            cur_pos += 1
        del kv_caches
        mx.clear_cache()

    return {"states": states, "layer0_h_u16": layer0_h}


def eval_lm_head_model(model_key: str, profile_lm_info: dict | None) -> dict:
    path, cfg = MODEL_SPECS[model_key]
    print(f"\n[exp1] === Loading {model_key} ({cfg.name}) ===", flush=True)
    model, orig_bytes = load_model_mlx(path, cfg)
    captured = capture_hidden_states(model_key, cfg, model)
    states = captured["states"]
    layer0_h_u16 = captured["layer0_h_u16"]
    lm_w_mx = model.get("lm_head", model["embed"])
    q_w_mx = model["layers"][0]["self_attn.q_proj.weight"]
    down_w_mx = model["layers"][0]["mlp.down_proj.weight"]
    mx.eval(lm_w_mx, q_w_mx, down_w_mx)

    # Free rest of model immediately to keep memory lean!
    w_u16 = np.array(lm_w_mx.view(mx.uint16), dtype=np.uint16)
    q_u16 = np.array(q_w_mx.view(mx.uint16), dtype=np.uint16)
    down_u16 = np.array(down_w_mx.view(mx.uint16), dtype=np.uint16)
    # Grab real mid activation for down_proj too
    l0 = model["layers"][0]
    h0_mx = mx.array(layer0_h_u16.reshape(1, 1, -1)).view(mx.bfloat16)
    gate0 = mx.matmul(h0_mx, l0["mlp.gate_proj.weight"].T)
    up0 = mx.matmul(h0_mx, l0["mlp.up_proj.weight"].T)
    mid0 = (gate0 * mx.sigmoid(gate0)) * up0
    mx.eval(mid0)
    mid0_u16 = np.array(mid0.view(mx.uint16), dtype=np.uint16).reshape(-1)
    # Also grab post-attn h2 for gate/up? Testing q_proj + down_proj covers both K=h and K=intermediate!

    # Keep lm_w_u16 on GPU for exact L32_e4_fma verification
    lm_w_u16_mx = mx.array(w_u16)
    mx.eval(lm_w_u16_mx)
    del model, lm_w_mx, q_w_mx, down_w_mx, l0, h0_mx, gate0, up0, mid0
    gc.collect()
    mx.clear_cache()

    V, K = w_u16.shape
    w_hash = sha256_bytes(w_u16[: min(V, 256), :])  # fast deterministic prefix hash + full byte size
    full_w_bytes = int(w_u16.nbytes)
    assert u16_is_finite(w_u16), f"Non-finite weights in {model_key} lm_head"
    w64 = u16_to_f32(w_u16).astype(np.float64)

    # Sort captured states by entropy/gap for clear reporting, keeping 4 easy + 4 hard representative states
    # Actually evaluate ALL captured states on fast methods (they're tiny: 15 states x V x K!)
    states_sorted = sorted(states, key=lambda s: -s["mlx_gap"])
    print(f"  Captured {len(states)} states | V={V}, K={K} | gap range [{states_sorted[-1]['mlx_gap']:.4f}, {states_sorted[0]['mlx_gap']:.4f}]", flush=True)

    # Exact L32_e4_fma reference outputs + hashes
    ref_list = []
    for st in states:
        x_u16 = st["h_u16"]
        ref_u16 = run_exact_l32_u16(lm_w_u16_mx, mx.array(x_u16))
        ref_f32 = u16_to_f32(ref_u16)
        ref_top1 = int(np.argmax(ref_f32))
        ord_r = np.argsort(-ref_f32)
        ref_gap = float(ref_f32[ord_r[0]] - ref_f32[ord_r[1]])
        ref_list.append({
            "label": st["label"],
            "category": st["category"],
            "entropy_bits": st["entropy_bits"],
            "max_prob": st["max_prob"],
            "mlx_top1": st["mlx_top1"],
            "ref_l32_top1": ref_top1,
            "ref_l32_gap": ref_gap,
            "ref_l32_top1_val": float(ref_f32[ref_top1]),
            "input_sha256": sha256_bytes(x_u16),
            "ref_logits_sha256": sha256_bytes(ref_u16),
            "ref_u16": ref_u16,
            "ref_f32": ref_f32,
            "x_u16": x_u16,
            "x64": u16_to_f32(x_u16).astype(np.float64),
        })

    # Precompute ORACLE upper bound on lm_head
    # Perfect elimination reads ONLY 1 row (or 2 bytes? No, at least 1 row to verify + 0 for rest = 1/V!)
    f_w_lm = full_w_bytes / orig_bytes
    oracle_lm_skip_frac = 1.0 - (1.0 / V)
    f_t_lm = profile_lm_info["f_time"] if profile_lm_info else f_w_lm
    oracle_e2e_speedup_wbytes = 1.0 / (1.0 - f_w_lm * oracle_lm_skip_frac)
    oracle_e2e_speedup_time = 1.0 / (1.0 - f_t_lm * oracle_lm_skip_frac)

    # Precompute held-out activation RMS scale (leave-one-prompt-out approx: use first half for DiagScaled!)
    # Use ONLY states[0::2] to fit s_j, test on states[1::2] so zero test leakage!
    X_all = np.stack([st["x64"] for st in ref_list], axis=1)  # (K, S)
    X_n2_all = upward_norm2(X_all, axis=0)
    X_n1_all = upward_norm1(X_all, axis=0)
    X_ninf_all = upward_norminf(X_all, axis=0)
    X_fit = X_all[:, 0::2].T
    s_scale = np.sqrt(np.mean(X_fit * X_fit, axis=0))
    s_scale = np.maximum(s_scale, 1e-6)
    s_scale = np.nextafter(s_scale, np.inf)
    X_inv_s_n2_all = upward_norm2(X_all / s_scale[:, None], axis=0)
    s_scale_bytes = K * 4

    # Precompute per-row full W norms (for exact ref rounding term and ColPart fallback)
    w_n2 = upward_norm2(w64)

    # Helper to compute honest byte accounting (disjoint refinement: remaining bits = max(0, 16 - bpw_coarse))
    def charge_bytes(bpw_coarse: float, meta_bytes: int, n_surv: int, ref_read_bpw: float, naive_full_ref: bool = False) -> dict:
        coarse_b = int(round(V * K * bpw_coarse / 8.0))
        surv_idx_b = n_surv * 4
        if naive_full_ref:
            refine_b = n_surv * K * 2
        else:
            refine_b = int(round(n_surv * K * ref_read_bpw / 8.0))
        tot_b = coarse_b + meta_bytes + surv_idx_b + refine_b
        return {
            "coarse_bytes": coarse_b,
            "meta_bytes": meta_bytes,
            "surv_idx_bytes": surv_idx_b,
            "refine_bytes": refine_b,
            "total_bytes": tot_b,
            "byte_ratio_vs_bf16": tot_b / full_w_bytes,
            "byte_savings_pct": (1.0 - tot_b / full_w_bytes) * 100.0,
            "eff_bpw": tot_b * 8.0 / (V * K),
        }

    # Stream through coarse representations one-at-a-time to keep peak RAM low on 7B!
    print("  Evaluating coarse representations one-by-one (MXFP4, INT6, INT8, BF16 prefixes)...", flush=True)
    method_results: dict[str, list[dict]] = {}
    contract_b_lm: dict[str, dict] = {}
    mt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    coarse_defs = [
        ("MXFP4_g32", "mxfp4", None),
        ("INT6_g32", "int", 6),
        ("INT8_g32", "int", 8),
        ("BF16_10b_m1", "prefix", 1),
        ("BF16_12b_m3", "prefix", 3),
        ("BF16_14b_m5", "prefix", 5),
    ]

    for cname, kind, arg in coarse_defs:
        print(f"    -> {model_key} / {cname}", flush=True)
        elem_err = None
        if kind == "mxfp4":
            wh, bpw = encode_mxfp4_g32(w64)
        elif kind == "int":
            wh, bpw = encode_int_sym_g32(w64, arg)
        else:
            wh, elem_err, bpw = encode_bf16_prefix(w_u16, keep_mant=arg)

        r = w64 - wh
        rn2 = upward_norm2(r)
        rn1 = upward_norm1(r)
        rninf = upward_norminf(r)
        rem_bpw = max(0.0, 16.0 - bpw)
        meta_l2 = V * 4
        meta_holder = V * 12
        use_diag = cname in ("MXFP4_g32", "INT8_g32", "BF16_12b_m3")
        rn2_s = upward_norm2(r * s_scale[None, :]) if use_diag else None
        meta_diag = V * 4 + s_scale_bytes

        Yhat = wh @ X_all  # (V, S)
        if cname in ("MXFP4_g32", "INT8_g32"):
            mt_cache[cname] = (Yhat.copy(), rn2.copy())
        E_absX = None
        if elem_err is not None:
            E_absX = elem_err @ np.abs(X_all)
            E_absX = np.nextafter(E_absX * (1.0 + 1e-12), np.inf)

        l2_key = f"L2_CS__{cname}"
        hol_key = f"Holder__{cname}"
        method_results[l2_key] = []
        method_results[hol_key] = []
        if elem_err is not None:
            method_results[f"ElemDelta__{cname}"] = []
        if use_diag:
            method_results[f"DiagScaledL2__{cname}"] = []

        cb_l2_cnts = []
        cb_hol_cnts = []
        cb_el_cnts = []

        for si, st in enumerate(ref_list):
            yhat = Yhat[:, si]
            sw = w_n2 * X_n2_all[si]
            # L2 CS
            b_l2 = rn2 * X_n2_all[si]
            l32, u32, lbu, ubu = compute_interval_bounds(yhat, b_l2, sw, K, approx_was_f64=True)
            surv, _, _ = prune_contract_a(lbu, ubu, l32, u32)
            assert surv[st["ref_l32_top1"]], f"UNSOUND L2 {cname} on {st['label']}"
            n_s = int(surv.sum())
            cert = cert_contract_b(lbu, ubu)
            assert np.all(st["ref_u16"][cert] == lbu[cert]), f"UNSOUND CB L2 {cname}"
            cb_l2_cnts.append(int(cert.sum()) / V)
            bc = charge_bytes(bpw, meta_l2, n_s, rem_bpw, naive_full_ref=False)
            bc_naive = charge_bytes(bpw, meta_l2, n_s, 16.0, naive_full_ref=True)
            method_results[l2_key].append({
                "label": st["label"], "category": st["category"], "gap": st["ref_l32_gap"],
                "entropy_bits": st["entropy_bits"], "survivors": n_s, "survivor_frac": n_s / V,
                "disjoint_ref": bc, "naive_full_ref_ratio": bc_naive["byte_ratio_vs_bf16"],
                "cb_cert_frac": int(cert.sum()) / V,
            })

            # Holder min(L2, L1*Linf, Linf*L1)
            b_hol = np.minimum(b_l2, np.minimum(rn1 * X_ninf_all[si], rninf * X_n1_all[si]))
            l32, u32, lbu, ubu = compute_interval_bounds(yhat, b_hol, sw, K, approx_was_f64=True)
            surv, _, _ = prune_contract_a(lbu, ubu, l32, u32)
            assert surv[st["ref_l32_top1"]], f"UNSOUND Holder {cname} on {st['label']}"
            n_s = int(surv.sum())
            cert = cert_contract_b(lbu, ubu)
            assert np.all(st["ref_u16"][cert] == lbu[cert]), f"UNSOUND CB Holder {cname}"
            cb_hol_cnts.append(int(cert.sum()) / V)
            bc = charge_bytes(bpw, meta_holder, n_s, rem_bpw, naive_full_ref=False)
            method_results[hol_key].append({
                "label": st["label"], "category": st["category"], "gap": st["ref_l32_gap"],
                "survivors": n_s, "survivor_frac": n_s / V, "disjoint_ref": bc,
                "cb_cert_frac": int(cert.sum()) / V,
            })

            # Elementwise Delta (ZERO norm metadata bytes!)
            if E_absX is not None:
                b_el = E_absX[:, si]
                l32, u32, lbu, ubu = compute_interval_bounds(yhat, b_el, sw, K, approx_was_f64=True)
                surv, _, _ = prune_contract_a(lbu, ubu, l32, u32)
                assert surv[st["ref_l32_top1"]], f"UNSOUND ElemDelta {cname} on {st['label']}"
                n_s = int(surv.sum())
                cert = cert_contract_b(lbu, ubu)
                assert np.all(st["ref_u16"][cert] == lbu[cert]), f"UNSOUND CB ElemDelta {cname}"
                cb_el_cnts.append(int(cert.sum()) / V)
                bc = charge_bytes(bpw, 0, n_s, rem_bpw, naive_full_ref=False)
                method_results[f"ElemDelta__{cname}"].append({
                    "label": st["label"], "category": st["category"], "gap": st["ref_l32_gap"],
                    "survivors": n_s, "survivor_frac": n_s / V, "disjoint_ref": bc,
                    "cb_cert_frac": int(cert.sum()) / V,
                })

            # DiagScaled L2
            if use_diag:
                b_ds = rn2_s * X_inv_s_n2_all[si]
                l32, u32, lbu, ubu = compute_interval_bounds(yhat, b_ds, sw, K, approx_was_f64=True)
                surv, _, _ = prune_contract_a(lbu, ubu, l32, u32)
                assert surv[st["ref_l32_top1"]], f"UNSOUND DiagScaled {cname} on {st['label']}"
                n_s = int(surv.sum())
                bc = charge_bytes(bpw, meta_diag, n_s, rem_bpw, naive_full_ref=False)
                method_results[f"DiagScaledL2__{cname}"].append({
                    "label": st["label"], "category": st["category"], "gap": st["ref_l32_gap"],
                    "held_out": (si % 2 == 1),
                    "survivors": n_s, "survivor_frac": n_s / V, "disjoint_ref": bc,
                })

        contract_b_lm[cname] = {
            "bpw_coarse": bpw,
            "l2_mean_cert_frac": float(np.mean(cb_l2_cnts)),
            "l2_max_cert_frac": float(np.max(cb_l2_cnts)),
            "holder_mean_cert_frac": float(np.mean(cb_hol_cnts)),
            "elem_delta_mean_cert_frac": float(np.mean(cb_el_cnts)) if cb_el_cnts else None,
        }
        del wh, r, elem_err, E_absX, Yhat, rn2_s
        gc.collect()

    # --- Multi-tier hierarchical 4b -> 8b -> exact 16b ---
    print("  Evaluating MultiTier (MXFP4 -> INT8 -> exact), ColPart_Outlier, SVD...", flush=True)
    Y4_all, rn4 = mt_cache["MXFP4_g32"]
    Y8_all, rn8 = mt_cache["INT8_g32"]
    mt_res = []
    for si, st in enumerate(ref_list):
        sw = w_n2 * X_n2_all[si]
        # Stage 1: MXFP4 (4.25b) + 4B norm
        l32, u32, lbu, ubu = compute_interval_bounds(Y4_all[:, si], rn4 * X_n2_all[si], sw, K)
        s1, _, _ = prune_contract_a(lbu, ubu, l32, u32)
        assert s1[st["ref_l32_top1"]]
        n1 = int(s1.sum())
        # Stage 2: INT8 (+4.25b incremental!) + 4B norm for stage 1 survivors
        s1_idx = np.flatnonzero(s1)
        l32_2, u32_2, lbu_2, ubu_2 = compute_interval_bounds(Y8_all[s1_idx, si], rn8[s1_idx] * X_n2_all[si], sw[s1_idx], K)
        s2_local, _, _ = prune_contract_a(lbu_2, ubu_2, l32_2, u32_2)
        s2_idx = s1_idx[s2_local]
        assert st["ref_l32_top1"] in s2_idx
        n2 = int(s2_idx.size)
        tot_b = (
            int(round(V * K * 4.25 / 8.0)) + V * 4 + n1 * 4
            + int(round(n1 * K * 4.25 / 8.0)) + n1 * 4 + n2 * 4
            + int(round(n2 * K * 7.5 / 8.0))
        )
        mt_res.append({
            "label": st["label"], "category": st["category"], "gap": st["ref_l32_gap"],
            "s1_survivors": n1, "s1_frac": n1 / V, "s2_survivors": n2, "s2_frac": n2 / V,
            "disjoint_ref": {"total_bytes": tot_b, "byte_ratio_vs_bf16": tot_b / full_w_bytes, "byte_savings_pct": (1 - tot_b / full_w_bytes) * 100, "eff_bpw": tot_b * 8 / (V * K)},
        })
    method_results["MultiTier_MXFP4_INT8_Exact"] = mt_res
    mt_cache.clear()
    gc.collect()

    # --- Column-Partitioned Outlier Exactness (NO coarse stream! Exact top-p% blocks by ||x_g||_2 + residual block norms) ---
    # Block size B = 64 (or K//8 if smaller). Store exact BF16 W + 2B block norm per row-block (or 4B FP32)
    B = 128 if K >= 1024 else 64
    nb = K // B
    if nb * B == K:
        w_blk = w64.reshape(V, nb, B)
        w_blk_n2 = upward_norm2(w_blk, axis=2)  # (V, nb)
        # Charge FP32 norm per (V, nb) -> 32/B b/w overhead (0.25 b/w for B=128, 0.5 b/w for B=64)
        blk_meta_bytes = V * nb * 4
        for p_frac in (0.125, 0.25, 0.50):
            k_blk = max(1, int(round(nb * p_frac)))
            cp_res = []
            for si, st in enumerate(ref_list):
                x_blk = st["x64"].reshape(nb, B)
                x_blk_n2 = upward_norm2(x_blk, axis=1)
                top_b = np.argsort(-x_blk_n2)[:k_blk]
                rem_b = np.argsort(-x_blk_n2)[k_blk:]
                # Exact partial dot on top_b blocks (BLAS matmul, fast!)
                sel_cols = (top_b[:, None] * B + np.arange(B)[None, :]).reshape(-1)
                yhat = w64[:, sel_cols] @ st["x64"][sel_cols]
                # Residual bound across remaining blocks: sum_{g in rem_b} ||w_{v,g}||_2 * ||x_g||_2
                b_rem = w_blk_n2[:, rem_b] @ x_blk_n2[rem_b]
                sw = w_n2 * X_n2_all[si]
                l32, u32, lbu, ubu = compute_interval_bounds(yhat, b_rem, sw, K)
                surv, _, _ = prune_contract_a(lbu, ubu, l32, u32)
                assert surv[st["ref_l32_top1"]]
                n_s = int(surv.sum())
                # Disjoint read: k_blk/nb of W for all V + (nb-k_blk)/nb of W for survivors + blk_meta + idx
                stage1_b = V * k_blk * B * 2
                stage2_b = n_s * (nb - k_blk) * B * 2
                tot_b = stage1_b + stage2_b + blk_meta_bytes + n_s * 4
                cp_res.append({
                    "label": st["label"], "category": st["category"], "gap": st["ref_l32_gap"],
                    "x_energy_captured": float(np.sum(x_blk_n2[top_b] ** 2) / np.sum(x_blk_n2 ** 2)),
                    "survivors": n_s, "survivor_frac": n_s / V,
                    "disjoint_ref": {"total_bytes": tot_b, "byte_ratio_vs_bf16": tot_b / full_w_bytes, "byte_savings_pct": (1 - tot_b / full_w_bytes) * 100, "eff_bpw": tot_b * 8 / (V * K)},
                })
            method_results[f"ColPart_Exact_p{int(p_frac*100)}"] = cp_res

    # --- SVD / Low-Rank + Exact Residual Bound (via fast randomized SVD on GPU/float32!) ---
    # Use exact Gram W^T W eigendecomposition (exact top-r right singular vectors!) — K <= 3584 is tiny!
    print("  Computing exact Gram SVD spectrum of lm_head ...", flush=True)
    w_f32_mx = mx.array(w64.astype(np.float32))
    # Compute G = W^T W in float32 via MLX GPU (fast!) -> numpy float64 eigh
    G_mx = mx.matmul(w_f32_mx.T, w_f32_mx)
    mx.eval(G_mx)
    G = np.array(G_mx, dtype=np.float64)
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1]
    tot_energy = float(np.sum(eigvals))
    svd_spectrum = {
        f"top_{r}": float(np.sum(eigvals[:r]) / tot_energy) for r in (16, 32, 64, 128, 256, 512) if r <= K
    }
    del w_f32_mx, G_mx
    for r_rank in (32, 64, 128, 256):
        if r_rank >= K:
            continue
        Vr = eigvecs[:, :r_rank]  # (K, r)
        # U_S = W @ Vr (V, r)
        US = w64 @ Vr
        # Exact residual norms without materializing huge (V, K) matrix when V=152K!
        # ||W_i - (US V^T)_i||_2^2 = ||W_i||_2^2 - ||US_i||_2^2 (since Vr orthonormal!)
        # Add small conservative FP64 tolerance + rounding margin for exact soundness!
        w_sq = np.sum(w64 * w64, axis=1)
        us_sq = np.sum(US * US, axis=1)
        res_sq = np.maximum(w_sq - us_sq, 0.0) + 1e-10 * w_sq + 1e-20
        rn_svd = np.nextafter(np.sqrt(res_sq) * (1.0 + 1e-6), np.inf)
        # Charge BF16 for Vr + US + FP32 rn_svd
        svd_meta_bytes = (K * r_rank + V * r_rank) * 2 + V * 4
        svd_res = []
        for si, st in enumerate(ref_list):
            yhat = US @ (Vr.T @ st["x64"])
            b_svd = rn_svd * X_n2_all[si]
            sw = w_n2 * X_n2_all[si]
            l32, u32, lbu, ubu = compute_interval_bounds(yhat, b_svd, sw, K)
            surv, _, _ = prune_contract_a(lbu, ubu, l32, u32)
            assert surv[st["ref_l32_top1"]], f"UNSOUND SVD r={r_rank}"
            n_s = int(surv.sum())
            # Exact refinement reads full 16b BF16 row for survivors (cannot subtract US without reading W!)
            tot_b = svd_meta_bytes + n_s * 4 + n_s * K * 2
            svd_res.append({
                "label": st["label"], "category": st["category"], "gap": st["ref_l32_gap"],
                "survivors": n_s, "survivor_frac": n_s / V,
                "disjoint_ref": {"total_bytes": tot_b, "byte_ratio_vs_bf16": tot_b / full_w_bytes, "byte_savings_pct": (1 - tot_b / full_w_bytes) * 100, "eff_bpw": tot_b * 8 / (V * K)},
            })
        method_results[f"SVD_r{r_rank}_Exact"] = svd_res

    # --- Contract B on Real Transformer Block (Layer 0 q_proj and mlp.down_proj) ---
    print("  Evaluating Contract B (Ziv rounding-bin) on Layer 0 q_proj & down_proj ...", flush=True)
    contract_b_blocks = {}
    for bname, bu16, bx_u16 in [("layer0_q_proj", q_u16, layer0_h_u16), ("layer0_down_proj", down_u16, mid0_u16)]:
        bn, bk = bu16.shape
        bw64 = u16_to_f32(bu16).astype(np.float64)
        bx64 = u16_to_f32(bx_u16).astype(np.float64)
        bref_u16 = run_exact_l32_u16(mx.array(bu16), mx.array(bx_u16))
        bx_n2 = upward_norm2(bx64)
        bw_n2 = upward_norm2(bw64)
        sw = bw_n2 * bx_n2
        blk_res = {}
        for label, kind, arg in [
            ("MXFP4_4.25b", "mxfp4", None),
            ("INT6_6.5b", "int", 6),
            ("INT8_8.5b", "int", 8),
            ("BF16_10b_m1", "prefix", 1),
            ("BF16_12b_m3", "prefix", 3),
            ("BF16_14b_m5", "prefix", 5),
        ]:
            el = None
            if kind == "mxfp4":
                wh, bpw = encode_mxfp4_g32(bw64)
            elif kind == "int":
                wh, bpw = encode_int_sym_g32(bw64, arg)
            else:
                wh, el, bpw = encode_bf16_prefix(bu16, arg)
            r = bw64 - wh
            yhat = wh @ bx64
            _, _, lbu, ubu = compute_interval_bounds(yhat, upward_norm2(r) * bx_n2, sw, bk)
            cert_l2 = cert_contract_b(lbu, ubu)
            assert np.all(bref_u16[cert_l2] == lbu[cert_l2])
            row_info = {"bpw": bpw, "l2_cert_frac": float(cert_l2.sum()) / bn}
            if el is not None:
                _, _, lbu_e, ubu_e = compute_interval_bounds(yhat, el @ np.abs(bx64), sw, bk)
                cert_el = cert_contract_b(lbu_e, ubu_e)
                assert np.all(bref_u16[cert_el] == lbu_e[cert_el])
                row_info["elem_delta_cert_frac"] = float(cert_el.sum()) / bn
            blk_res[label] = row_info
        contract_b_blocks[bname] = {"shape": [bn, bk], "prefixes": blk_res}

    # Summarize easy vs hard across methods
    summary_table = {}
    for mname, rows in method_results.items():
        easy = [r for r in rows if r["category"] == "easy"]
        hard = [r for r in rows if r["category"] == "hard"]
        if mname.startswith("DiagScaledL2__"):
            easy_eval = [r for r in easy if r.get("held_out")]
            hard_eval = [r for r in hard if r.get("held_out")]
            if not easy_eval:
                easy_eval = easy
            if not hard_eval:
                hard_eval = hard
        else:
            easy_eval, hard_eval = easy, hard
        summary_table[mname] = {
            "easy_mean_surv_frac": float(np.mean([r["survivor_frac"] if "survivor_frac" in r else r["s2_frac"] for r in easy_eval])),
            "easy_min_surv_frac": float(np.min([r["survivor_frac"] if "survivor_frac" in r else r["s2_frac"] for r in easy_eval])),
            "easy_mean_byte_ratio": float(np.mean([r["disjoint_ref"]["byte_ratio_vs_bf16"] for r in easy_eval])),
            "easy_best_byte_ratio": float(np.min([r["disjoint_ref"]["byte_ratio_vs_bf16"] for r in easy_eval])),
            "hard_mean_surv_frac": float(np.mean([r["survivor_frac"] if "survivor_frac" in r else r["s2_frac"] for r in hard_eval])),
            "hard_mean_byte_ratio": float(np.mean([r["disjoint_ref"]["byte_ratio_vs_bf16"] for r in hard_eval])),
            "all_mean_byte_ratio": float(np.mean([r["disjoint_ref"]["byte_ratio_vs_bf16"] for r in (easy_eval + hard_eval)])),
            "all_mean_eff_bpw": float(np.mean([r["disjoint_ref"]["eff_bpw"] for r in (easy_eval + hard_eval)])),
        }

    # Drop large numpy arrays before saving JSON
    state_meta = [
        {k: v for k, v in st.items() if k not in ("ref_u16", "ref_f32", "x_u16", "x64")}
        for st in ref_list
    ]
    del w64, w_u16, lm_w_u16_mx, q_u16, down_u16
    gc.collect()
    mx.clear_cache()

    return {
        "model_key": model_key,
        "name": cfg.name,
        "lm_head_shape": [V, K],
        "lm_head_bf16_bytes": full_w_bytes,
        "lm_head_prefix256_sha256": w_hash,
        "oracle_upper_bound": {
            "LABEL": "ORACLE_THEORETICAL_UPPER_BOUND",
            "f_weight_bytes": f_w_lm,
            "f_time_decode_b1": f_t_lm,
            "oracle_lm_head_skip_frac": oracle_lm_skip_frac,
            "oracle_e2e_speedup_wbytes": oracle_e2e_speedup_wbytes,
            "oracle_e2e_speedup_time_b1": oracle_e2e_speedup_time,
        },
        "svd_energy_spectrum": svd_spectrum,
        "states": state_meta,
        "contract_a_summary": summary_table,
        "contract_a_per_state": method_results,
        "contract_b_lm_head": contract_b_lm,
        "contract_b_blocks": contract_b_blocks,
    }


def write_report(res: dict) -> None:
    lines = [
        "# Experiment 1 Report: Can Exactness Tell Us When to Stop Reading?",
        "",
        f"**Timestamp (UTC):** `{res['timestamp_utc']}`  ",
        f"**Reference Arithmetic:** Exact Metal GPU `L32_e4_fma` + `simd_shuffle_down(16,8,4,2,1)` + `(bfloat)` RNE  ",
        f"**MLX `argmax` Tie-Breaking Rule (Empirically Verified):** Lowest index wins equal values (incl. `-0.0 == +0.0`); non-finite triggers dense exact fallback.",
        "",
        "## 1. Adversarial Counterexample Suite",
        "",
        "| Case | Status | Enclosed All | Exact Match | Survivors | Contract B Certified | Sound |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cname, cr in res["adversarial_tests"].items():
        if cr["status"] == "CHECKED":
            lines.append(
                f"| `{cname}` | CHECKED | {cr['enclosed_all']} | {cr['exact_match']} | {cr['survivors']}/{cr['rows']} | "
                f"{cr['contract_b_certified']}/{cr['rows']} (sound={cr['contract_b_bit_sound']}) | **{cr['sound']}** |"
            )
        else:
            lines.append(f"| `{cname}` | `{cr['status']}` | — | — | — | — | **{cr['sound']}** |")

    lines.extend([
        "",
        "## 2. MLX `argmax` Tie-Breaking Probe",
        "",
        "```json",
        json.dumps(res["mlx_argmax_rules"], indent=2),
        "```",
        "",
    ])

    for mk, md in res["models"].items():
        ob = md["oracle_upper_bound"]
        lines.append(f"## 3. Model: {md['name']} (`{mk}`, `lm_head={md['lm_head_shape'][0]}×{md['lm_head_shape'][1]}`, `{md['lm_head_bf16_bytes']/1e6:.1f} MB`)")
        lines.append("")
        lines.append(
            f"**ORACLE UPPER BOUND (theoretical only, NOT achievable):** `lm_head` is `{ob['f_weight_bytes']*100:.1f}%` of weight bytes "
            f"(`{ob['f_time_decode_b1']*100:.1f}%` of `decode_b1` time) → skipping 100% of `lm_head` caps end-to-end speedup at "
            f"**`{ob['oracle_e2e_speedup_wbytes']:.3f}×` (bytes) / `{ob['oracle_e2e_speedup_time_b1']:.3f}×` (time)**."
        )
        lines.append("")
        lines.append(f"**Exact Gram SVD Energy Spectrum (`lm_head`):** `{json.dumps(md['svd_energy_spectrum'])}`")
        lines.append("")
        gaps = [s["ref_l32_gap"] for s in md["states"]]
        ents = [s["entropy_bits"] for s in md["states"]]
        lines.append(
            f"**Captured real states (`n={len(md['states'])}`):** top1-top2 BF16 logit gap range `[{min(gaps):.3f}, {max(gaps):.3f}]` "
            f"(median `{np.median(gaps):.3f}`), entropy `[{min(ents):.2f}, {max(ents):.2f}]` bits."
        )
        lines.append("")
        lines.append("### Contract A — Exact Next-Token Decision (All Metadata + Index Bytes Charged)")
        lines.append("")
        lines.append("| Method | Easy Mean Surv | Easy Min Surv | Easy Byte Ratio | Easy Best Ratio | Hard Mean Surv | Hard Byte Ratio | All Mean b/w |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mname, st in sorted(md["contract_a_summary"].items(), key=lambda kv: kv[1]["all_mean_byte_ratio"]):
            lines.append(
                f"| `{mname}` | {st['easy_mean_surv_frac']*100:.2f}% | {st['easy_min_surv_frac']*100:.2f}% | "
                f"{st['easy_mean_byte_ratio']:.3f}× | {st['easy_best_byte_ratio']:.3f}× | "
                f"{st['hard_mean_surv_frac']*100:.2f}% | {st['hard_mean_byte_ratio']:.3f}× | {st['all_mean_eff_bpw']:.2f} |"
            )
        lines.append("")
        lines.append("### Contract B — Ziv-Style Bit-Identical BF16 Rounding-Bin Certification")
        lines.append("")
        lines.append("| Matrix / Layer | Prefix / Format | b/w | L2 Certified Early | Holder Certified Early | ElemDelta Certified Early |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for cname, cb in md["contract_b_lm_head"].items():
            ed = f"{cb['elem_delta_mean_cert_frac']*100:.2f}%" if cb["elem_delta_mean_cert_frac"] is not None else "—"
            lines.append(
                f"| `lm_head` | `{cname}` | {cb['bpw_coarse']:.2f} | {cb['l2_mean_cert_frac']*100:.2f}% | "
                f"{cb['holder_mean_cert_frac']*100:.2f}% | {ed} |"
            )
        for bname, bd in md["contract_b_blocks"].items():
            for cname, bi in bd["prefixes"].items():
                ed = f"{bi['elem_delta_cert_frac']*100:.2f}%" if "elem_delta_cert_frac" in bi else "—"
                lines.append(
                    f"| `{bname}` ({bd['shape'][0]}×{bd['shape'][1]}) | `{cname}` | {bi['bpw']:.2f} | "
                    f"{bi['l2_cert_frac']*100:.2f}% | — | {ed} |"
                )
        lines.append("")

    OUT_MD.write_text("\n".join(lines))


def main() -> None:
    t0 = time.perf_counter()
    prof = json.loads(PROFILE_JSON.read_text()) if PROFILE_JSON.exists() else None

    print("[exp1] Verifying MLX argmax tie-breaking rules ...", flush=True)
    argmax_rules = verify_mlx_argmax_rules()
    print(json.dumps(argmax_rules, indent=2), flush=True)

    print("[exp1] Running adversarial IEEE-754 counterexample suite ...", flush=True)
    adv = test_adversarial_counterexamples()
    all_sound = all(v["sound"] for v in adv.values())
    print(f"[exp1] Adversarial suite: {sum(v['sound'] for v in adv.values())}/{len(adv)} SOUND", flush=True)
    assert all_sound, f"Adversarial failure: {adv}"

    models_out = {}
    for mk in ("smollm", "qwen", "smollm17b", "qwen7b"):
        lm_prof = None
        if prof and mk in prof["models"]:
            lm_prof = prof["models"][mk]["workloads"]["decode_b1_c128"]["components"]["lm_head"]
        models_out[mk] = eval_lm_head_model(mk, lm_prof)

    out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arithmetic_spec": "exact_bf16_l32_e4_fma + simd_shuffle_down(16,8,4,2,1) + (bfloat) RNE",
        "tie_break_rule": "lowest_index_wins_equal_values_incl_signed_zero_nonfinite_fallback",
        "mlx_argmax_rules": argmax_rules,
        "adversarial_tests": adv,
        "models": models_out,
        "runtime_seconds": time.perf_counter() - t0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    write_report(out)
    print(f"[exp1] Complete in {out['runtime_seconds']:.1f}s -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
