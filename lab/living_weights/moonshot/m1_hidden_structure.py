"""Track M1: Hidden Mathematical Structure Within Mantissas & Algebraic Reconstruction.

CPU-only (numpy/scipy/pure Python). Zero GPU / zero MLX / zero downloads.
Tests on real Qwen2.5-7B-Instruct, SmolLM2-1.7B-Instruct, Granite-Embed-125M,
Qwen2.5-0.5B, FP16 hf_mxbai_embed_large, and true FP32 hf_bert_base_uncased /
hf_modernbert_base / hf_resnet50.

Sections:
  M1.1 Spectral / Low-Rank + Exact Residual (W = U_r S V_r^T + R_exact) + rank-1 scaling
  M1.2 Orthogonal / Reversible Integer Lifting Transforms (1D/2D S-transform, MED,
       3-shear Haar/DCT-II lifting, causal XOR) in ord/u16/exp/mant spaces vs shuffled
  M1.3 Deep Mantissa Forensic Audit:
       - Analytical Gaussian/Laplace I(mant; exp) vs empirical
       - Bit-plane bias, LSB parity, mant==0 spike, chi-square, FFT power spectrum
       - Bit-plane autocorrelations (incl. d_head and row-stride K)
       - Row / col / head-slice MI (MM + held-out + shuffled)
       - K-means / Voronoi clustering (1D & 4D) + exact residual
       - Held-out nonlinear/autoregressive predictors (Order-2 table, Logistic,
         2-layer ReLU MLP, Histogram GBDT) vs marginal & shuffled control
"""

from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
OUT_DIR = REPO_ROOT / "lab" / "living_weights" / "moonshot"
OUT_JSON = OUT_DIR / "m1_results.json"

QWEN7B_DIR = REPO_ROOT / "target" / "lw-models" / "Qwen2.5-7B-Instruct"
SMOLLM17B_PATH = REPO_ROOT / "target" / "lw-models" / "SmolLM2-1.7B-Instruct" / "model.safetensors"
QWEN05B_PATH = REPO_ROOT / "target" / "holdout-v4-data" / "hf_qwen25_05b.safetensors"
GRANITE_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_granite_embed_125m.safetensors"
MXBAI_FP16_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_mxbai_embed_large.safetensors"
BERT_FP32_PATH = REPO_ROOT / "target" / "holdout-v4-data" / "hf_bert_base_uncased.safetensors"
MODERNBERT_FP32_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_modernbert_base.safetensors"
RESNET50_FP32_PATH = REPO_ROOT / "target" / "holdout-v4-data" / "hf_resnet50.safetensors"

LN2 = float(np.log(2.0))


# ---------------------------------------------------------------------------
# Safetensors raw mmap reader (single file & sharded)
# ---------------------------------------------------------------------------

def _read_st_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    return 8 + n, hdr


class StReader:
    def __init__(self, path_or_dir: Path):
        self.files: dict[str, tuple[Path, int, dict[str, Any]]] = {}
        self.mmaps: dict[Path, np.memmap] = {}
        if path_or_dir.is_dir():
            idx = json.loads((path_or_dir / "model.safetensors.index.json").read_text())
            seen: dict[Path, tuple[int, dict[str, Any]]] = {}
            for k, fn in idx["weight_map"].items():
                p = path_or_dir / fn
                if p not in seen:
                    seen[p] = _read_st_header(p)
                self.files[k] = (p, seen[p][0], seen[p][1][k])
        else:
            off, hdr = _read_st_header(path_or_dir)
            for k, meta in hdr.items():
                if k != "__metadata__":
                    self.files[k] = (path_or_dir, off, meta)

    def get_raw(self, name: str) -> tuple[str, tuple[int, ...], np.ndarray]:
        p, off, meta = self.files[name]
        if p not in self.mmaps:
            self.mmaps[p] = np.memmap(p, dtype=np.uint8, mode="r")
        mm = self.mmaps[p]
        dt = meta["dtype"]
        sh = tuple(int(x) for x in meta["shape"])
        s, e = meta["data_offsets"]
        raw = mm[off + s : off + e]
        if dt in ("BF16", "F16", "U16", "I16"):
            arr = raw.view(np.uint16).reshape(sh) if sh else raw.view(np.uint16)
        elif dt in ("F32", "U32", "I32"):
            arr = raw.view(np.uint32).reshape(sh) if sh else raw.view(np.uint32)
        else:
            arr = raw
        return dt, sh, arr


# ---------------------------------------------------------------------------
# Bit conversions & entropy helpers (100% bijective!)
# ---------------------------------------------------------------------------

def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16_rtne(x: np.ndarray) -> np.ndarray:
    """Deterministic IEEE round-to-nearest-even FP32 -> BF16 uint16."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # Preserve NaNs by silencing/keeping upper bits (no NaN expected in weights)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    out = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return out


def f16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return u.view(np.float16).astype(np.float32)


def float_u16_to_ord(u: np.ndarray) -> np.ndarray:
    """Bijective monotonic order map: uint16 IEEE float -> sortable uint16."""
    u = np.asarray(u, dtype=np.uint16)
    neg = (u & np.uint16(0x8000)) != 0
    out = np.where(neg, ~u, u ^ np.uint16(0x8000)).astype(np.uint16)
    return out


def ord_to_float_u16(o: np.ndarray) -> np.ndarray:
    o = np.asarray(o, dtype=np.uint16)
    pos = (o & np.uint16(0x8000)) != 0
    return np.where(pos, o ^ np.uint16(0x8000), ~o).astype(np.uint16)


def zigzag_u16(diff_u16: np.ndarray) -> np.ndarray:
    s = diff_u16.view(np.int16).astype(np.int32)
    z = np.where(s >= 0, s * 2, (-s) * 2 - 1).astype(np.uint16)
    return z


def entropy_counts(counts: np.ndarray) -> float:
    n = float(counts.sum())
    if n <= 0:
        return 0.0
    nz = counts[counts > 0].astype(np.float64)
    p = nz / n
    return float(-np.sum(p * np.log2(p)))


def entropy_mm(counts: np.ndarray) -> tuple[float, float, int]:
    n = float(counts.sum())
    if n <= 0:
        return 0.0, 0.0, 0
    nz = counts[counts > 0].astype(np.float64)
    k = int(nz.size)
    p = nz / n
    h = float(-np.sum(p * np.log2(p)))
    h_mm = h + (k - 1) / (2.0 * n * LN2)
    return h, h_mm, k


def h_u16(arr: np.ndarray) -> float:
    return entropy_counts(np.bincount(arr.ravel(), minlength=65536))


def h_bf16_split(u: np.ndarray) -> dict[str, float]:
    flat = u.ravel()
    s = (flat >> 15).astype(np.uint8)
    e = ((flat >> 7) & 0xFF).astype(np.uint8)
    m = (flat & 0x7F).astype(np.uint8)
    hs = entropy_counts(np.bincount(s, minlength=2))
    he = entropy_counts(np.bincount(e, minlength=256))
    hm = entropy_counts(np.bincount(m, minlength=128))
    hu = h_u16(flat)
    return {"H_sign": hs, "H_exp": he, "H_mant": hm, "H_sum": hs + he + hm, "H_u16": hu}


def h_delta_split_u16(d: np.ndarray) -> dict[str, float]:
    """Compare entropy of modular uint16 residual under raw, hi/lo bytes, and ZigZag."""
    flat = d.ravel().astype(np.uint16)
    z = zigzag_u16(flat)
    hi = (z >> 8).astype(np.uint8)
    lo = (z & 0xFF).astype(np.uint8)
    h_raw = h_u16(flat)
    h_z_split = entropy_counts(np.bincount(hi, minlength=256)) + entropy_counts(np.bincount(lo, minlength=256))
    # Also exact sign-magnitude on signed int16
    si = flat.view(np.int16)
    sgn = (si < 0).astype(np.uint8)
    mag = np.where(si < 0, (-si.astype(np.int32)), si.astype(np.int32)).astype(np.uint16)
    h_mag = h_u16(mag)
    h_sm = entropy_counts(np.bincount(sgn, minlength=2)) + h_mag
    # Also exp-bucketed delta: bit-length (0..16) + exact low bits (exact integer coder!)
    bl = np.zeros(flat.shape, dtype=np.uint8)
    nz = z > 0
    bl[nz] = np.floor(np.log2(z[nz].astype(np.float64))).astype(np.uint8) + 1
    c_bl = np.bincount(bl, minlength=17)
    h_bl = entropy_counts(c_bl)
    extra_bits = float(np.mean(np.maximum(0, bl.astype(np.int32) - 1)))
    h_elias = h_bl + extra_bits
    return {
        "H_u16": h_raw,
        "H_zz_hilo": h_z_split,
        "H_signed_mag": h_sm,
        "H_zz_bitlen_exact": h_elias,
        "exact_zero_frac": float(np.mean(flat == 0)),
        "abs_delta_median": float(np.median(np.abs(si.astype(np.int32)))),
    }


def _verify_ord_bijection() -> None:
    x = np.arange(65536, dtype=np.uint16)
    assert np.array_equal(ord_to_float_u16(float_u16_to_ord(x)), x), "ord bijection failed"


# ---------------------------------------------------------------------------
# M1.1 Spectral / Low-Rank + Exact Residual
# ---------------------------------------------------------------------------

def randomized_svd_f32(A: np.ndarray, rank: int, n_oversamp: int = 16, n_iter: int = 2, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast randomized SVD in float32 using Halko-Martinsson-Tropp."""
    rng = np.random.default_rng(seed)
    m, n = A.shape
    l = min(rank + n_oversamp, min(m, n))
    if m >= n:
        omega = rng.standard_normal((n, l), dtype=np.float32)
        Y = A @ omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(n_iter):
            Z = A.T @ Q
            Qz, _ = np.linalg.qr(Z, mode="reduced")
            Y = A @ Qz
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = Q.T @ A  # (l, n)
        Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
        U = Q @ Ub
    else:
        omega = rng.standard_normal((m, l), dtype=np.float32)
        Y = A.T @ omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(n_iter):
            Z = A @ Q
            Qz, _ = np.linalg.qr(Z, mode="reduced")
            Y = A.T @ Qz
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = A @ Q  # (m, l)
        U, S, Vbt = np.linalg.svd(B, full_matrices=False)
        Vt = Vbt @ Q.T
    return U[:, :rank], S[:rank], Vt[:rank, :]


def analyze_m1_1_spectral(rng_seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[M1.1] Spectral / Low-Rank + Exact Residual ...")
    q7 = StReader(QWEN7B_DIR)
    s17 = StReader(SMOLLM17B_PATH)
    g125 = StReader(GRANITE_PATH)

    targets: list[tuple[str, StReader, str, list[int], int | None]] = [
        # (label, reader, key, ranks, row_cap_for_svd)
        ("qwen7b_L0_q_proj", q7, "model.layers.0.self_attn.q_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L0_k_proj", q7, "model.layers.0.self_attn.k_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L0_v_proj", q7, "model.layers.0.self_attn.v_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L0_o_proj", q7, "model.layers.0.self_attn.o_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L0_gate_proj", q7, "model.layers.0.mlp.gate_proj.weight", [1, 16, 64, 256], 4096),
        ("qwen7b_L0_up_proj", q7, "model.layers.0.mlp.up_proj.weight", [1, 16, 64, 256], 4096),
        ("qwen7b_L0_down_proj", q7, "model.layers.0.mlp.down_proj.weight", [1, 16, 64, 256], None),
        ("qwen7b_L14_q_proj", q7, "model.layers.14.self_attn.q_proj.weight", [1, 16, 64, 256], None),
        ("qwen7b_L14_k_proj", q7, "model.layers.14.self_attn.k_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L14_v_proj", q7, "model.layers.14.self_attn.v_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L27_k_proj", q7, "model.layers.27.self_attn.k_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L27_v_proj", q7, "model.layers.27.self_attn.v_proj.weight", [1, 4, 16, 64, 128, 256], None),
        ("qwen7b_L27_o_proj", q7, "model.layers.27.self_attn.o_proj.weight", [1, 16, 64, 256], None),
        ("qwen7b_embed_tokens_full", q7, "model.embed_tokens.weight", [1, 8, 32, 128, 256], None),
        ("qwen7b_lm_head_full", q7, "lm_head.weight", [1, 8, 32, 128, 256], None),
        ("smollm17b_L0_q_proj", s17, "model.layers.0.self_attn.q_proj.weight", [1, 16, 64, 256], None),
        ("smollm17b_L12_v_proj", s17, "model.layers.12.self_attn.v_proj.weight", [1, 16, 64, 256], None),
        ("smollm17b_L23_gate_proj", s17, "model.layers.23.mlp.gate_proj.weight", [1, 16, 64, 256], 4096),
        ("smollm17b_embed_tokens", s17, "model.embed_tokens.weight", [1, 16, 64, 256], 16384),
        ("granite125m_L0_query", g125, "encoder.layer.0.attention.self.query.weight", [1, 16, 64, 128, 256], None),
        ("granite125m_L6_value", g125, "encoder.layer.6.attention.self.value.weight", [1, 16, 64, 128, 256], None),
        ("granite125m_word_emb", g125, "embeddings.word_embeddings.weight", [1, 16, 64, 128], 16384),
    ]

    results = []
    for label, reader, key, ranks, row_cap in targets:
        if key not in reader.files:
            print(f"  skip missing {label}: {key}")
            continue
        dt, sh, arr_u16 = reader.get_raw(key)
        assert dt == "BF16", f"{label} expected BF16 got {dt}"
        if row_cap is not None and sh[0] > row_cap:
            # Uniform strided sample of rows to stay representative while keeping CPU light
            idx = np.linspace(0, sh[0] - 1, row_cap, dtype=np.int64)
            W_u16 = np.ascontiguousarray(arr_u16[idx])
        else:
            W_u16 = np.ascontiguousarray(arr_u16)
        m, n = W_u16.shape
        W_f32 = bf16_u16_to_f32(W_u16)
        W_ord = float_u16_to_ord(W_u16)
        total_frob2 = float(np.sum(W_f32.astype(np.float64) ** 2))
        base_ent = h_bf16_split(W_u16)
        max_r = max(ranks)

        # For huge embed/lm_head (152064 x 3584), use randomized SVD; for smaller k/v/q/granite use exact full SVD if min<=2048
        min_dim = min(m, n)
        is_exact_svd = False
        if min_dim <= 1024 and m * n <= 16_000_000:
            U_all, S_all, Vt_all = np.linalg.svd(W_f32, full_matrices=False)
            is_exact_svd = True
            p_sv = (S_all.astype(np.float64) ** 2)
            p_sv = p_sv / np.sum(p_sv)
            eff_rank = float(np.exp(-np.sum(p_sv[p_sv > 0] * np.log(p_sv[p_sv > 0]))))
            sv_top10 = [float(x) for x in S_all[:10]]
            sv_ratio_1_50 = float(S_all[0] / max(S_all[49], 1e-12)) if S_all.size >= 50 else None
            sv_ratio_1_min = float(S_all[0] / max(S_all[-1], 1e-12))
            # Save exact MP comparison: for i.i.d. entries, sigma_max/sigma_min = (1+sqrt(gamma))/(1-sqrt(gamma))
            gamma = min(m, n) / max(m, n)
            mp_ratio = (1.0 + math.sqrt(gamma)) / max(1.0 - math.sqrt(gamma), 1e-9)
        else:
            # Keep max_r modest for 152064x3584 so runtime stays fast
            eff_max_r = min(max_r, 128 if m * n > 200_000_000 else max_r)
            ranks = [r for r in ranks if r <= eff_max_r]
            U_all, S_all, Vt_all = randomized_svd_f32(W_f32, eff_max_r, n_oversamp=12, n_iter=2, seed=rng_seed)
            eff_rank = None
            sv_top10 = [float(x) for x in S_all[:10]]
            sv_ratio_1_50 = float(S_all[0] / max(S_all[49], 1e-12)) if S_all.size >= 50 else None
            sv_ratio_1_min = None
            gamma = min(m, n) / max(m, n)
            mp_ratio = (1.0 + math.sqrt(gamma)) / max(1.0 - math.sqrt(gamma), 1e-9)

        # Rank-1 row/col RMS scaling test (exact residual in ord space vs raw)
        row_rms = np.sqrt(np.mean(W_f32 ** 2, axis=1, keepdims=True)).astype(np.float32)
        col_rms = np.sqrt(np.mean(W_f32 ** 2, axis=0, keepdims=True)).astype(np.float32)
        glob_rms = float(np.sqrt(total_frob2 / W_f32.size))
        # Normalized matrix W / (row_rms * col_rms / glob_rms) — exact float factors charged at 16b each
        scale_mat = np.maximum((row_rms * col_rms) / max(glob_rms, 1e-12), 1e-12)
        W_norm_bf16 = f32_to_bf16_u16_rtne(W_f32 / scale_mat)
        # Re-check exactness: BF16 scaling alone isn't bijective, so charge exact W_ord - ord(bf16(W_norm * scale))!
        # Wait: more cleanly, shift exponents by integer round(log2(row_rms)) + round(log2(col_rms))!
        # THAT IS 100% EXACT BIJECTIVE FOR EXPONENTS (0 rounding error on mantissas!!)!
        exp_w = ((W_u16 >> 7) & 0xFF).astype(np.int32)
        row_exp_mode = np.array([np.argmax(np.bincount(exp_w[i], minlength=256)) for i in range(m)], dtype=np.int32)
        exp_minus_row = (exp_w - row_exp_mode[:, None]).astype(np.uint8)
        col_exp_mode = np.array([np.argmax(np.bincount(exp_minus_row[:, j], minlength=256)) for j in range(n)], dtype=np.int32)
        exp_minus_rc = (exp_w - row_exp_mode[:, None] - col_exp_mode[None, :]).astype(np.uint8)
        h_exp_row = entropy_counts(np.bincount(exp_minus_row.ravel(), minlength=256))
        h_exp_rc = entropy_counts(np.bincount(exp_minus_rc.ravel(), minlength=256))
        rc_overhead_bw = ((m + n) * 8.0) / W_u16.size

        rank_rows = []
        sample_full_ok = True
        # For very large matrices (embed/lm_head 545M elems), evaluate residual entropy on a 4M-elem deterministic sample
        # to keep memory/time fast while computing exact R^2 on the full matrix in chunked matmul!
        use_sample = (m * n > 40_000_000)
        if use_sample:
            s_rows = np.linspace(0, m - 1, 2048, dtype=np.int64)
            W_u16_ev = np.ascontiguousarray(W_u16[s_rows])
            W_f32_ev = np.ascontiguousarray(W_f32[s_rows])
            W_ord_ev = np.ascontiguousarray(W_ord[s_rows])
            U_ev = U_all[s_rows]
            base_ent_ev = h_bf16_split(W_u16_ev)
        else:
            W_u16_ev = W_u16
            W_f32_ev = W_f32
            W_ord_ev = W_ord
            U_ev = U_all
            base_ent_ev = base_ent

        for r in ranks:
            if r > S_all.size:
                continue
            r2 = float(np.sum(S_all[:r].astype(np.float64) ** 2) / total_frob2)
            r2_clamped = min(r2, 1.0 - 1e-12)
            shannon_gain = -0.5 * math.log2(1.0 - r2_clamped)
            factor_bw_16 = (r * (m + n) * 16.0) / (m * n)
            factor_bw_8 = (r * (m + n) * 8.0) / (m * n)
            # Reconstruct W_hat on eval slice
            U_s = U_ev[:, :r] * S_all[:r][None, :]
            W_hat_f32 = U_s @ Vt_all[:r, :]
            W_hat_bf16 = f32_to_bf16_u16_rtne(W_hat_f32)
            W_hat_ord = float_u16_to_ord(W_hat_bf16)
            # Exact bijective residual in monotonic float-order space
            d_ord = (W_ord_ev.astype(np.int32) - W_hat_ord.astype(np.int32)).astype(np.uint16)
            # Verify 100% exact roundtrip
            recon_u16 = ord_to_float_u16((W_hat_ord.astype(np.int32) + d_ord.astype(np.int32)).astype(np.uint16))
            if not np.array_equal(recon_u16, W_u16_ev):
                sample_full_ok = False
            # Also check raw u16 subtraction and exact float residual entropy (not bijective in general, lower bound!)
            d_stats = h_delta_split_u16(d_ord)
            # Also check actual variance of (W - W_hat) on eval slice + residual BF16 split entropy
            res_f32 = W_f32_ev - bf16_u16_to_f32(W_hat_bf16)
            ev_r2 = 1.0 - float(np.sum(res_f32.astype(np.float64) ** 2)) / max(float(np.sum(W_f32_ev.astype(np.float64) ** 2)), 1e-12)
            res_bf16 = f32_to_bf16_u16_rtne(res_f32)
            h_res_bf16 = h_bf16_split(res_bf16)["H_sum"]
            # Check exact BF16 exponent of residual + sign + mant vs original
            # Actual total b/w = best exact residual entropy + factor cost
            best_res_h = min(d_stats["H_u16"], d_stats["H_zz_hilo"], d_stats["H_signed_mag"], d_stats["H_zz_bitlen_exact"])
            rank_rows.append({
                "r": r,
                "R2_full": r2,
                "R2_eval_after_bf16_round": ev_r2,
                "shannon_gauss_gain_bits": shannon_gain,
                "factor_bw_bf16": factor_bw_16,
                "factor_bw_fp8": factor_bw_8,
                "res_ord_H_u16": d_stats["H_u16"],
                "res_ord_H_zz_hilo": d_stats["H_zz_hilo"],
                "res_ord_H_signed_mag": d_stats["H_signed_mag"],
                "res_ord_H_zz_bitlen": d_stats["H_zz_bitlen_exact"],
                "res_ord_zero_frac": d_stats["exact_zero_frac"],
                "res_float_bf16_H_sum_approx_lb": h_res_bf16,
                "total_bw_bf16_factors": best_res_h + factor_bw_16,
                "total_bw_fp8_factors": best_res_h + factor_bw_8,
                "total_bw_res_float_plus_bf16_fac": h_res_bf16 + factor_bw_16,
                "delta_vs_H_u16": (best_res_h + factor_bw_16) - base_ent_ev["H_u16"],
                "delta_vs_1055": (best_res_h + factor_bw_16) - 10.554,
            })

        # Shuffled control (only on smaller matrices to keep runtime fast)
        shuf_r64 = None
        if m * n <= 16_000_000 and 64 in ranks:
            rng = np.random.default_rng(rng_seed + 7)
            perm = rng.permutation(W_f32.size)
            Ws = W_f32.ravel()[perm].reshape(m, n)
            _, Ss, _ = randomized_svd_f32(Ws, 64, n_oversamp=12, n_iter=1, seed=rng_seed + 8)
            shuf_r64 = float(np.sum(Ss[:64].astype(np.float64) ** 2) / total_frob2)

        assert sample_full_ok, f"Exact roundtrip failed on {label}"
        rec = {
            "label": label,
            "key": key,
            "orig_shape": list(sh),
            "eval_shape": [m, n],
            "eval_sampled_for_res": use_sample,
            "is_exact_svd": is_exact_svd,
            "base_ent": base_ent,
            "base_ent_ev": base_ent_ev,
            "exp_row_shift_H": h_exp_row,
            "exp_row_col_shift_H": h_exp_rc,
            "exp_rc_overhead_bw": rc_overhead_bw,
            "exp_rc_net_saving_bw": (base_ent["H_exp"] - h_exp_rc) - rc_overhead_bw,
            "effective_rank": eff_rank,
            "sv_top10": sv_top10,
            "sv_ratio_1_50": sv_ratio_1_50,
            "sv_ratio_1_min": sv_ratio_1_min,
            "marchenko_pastur_ratio": mp_ratio,
            "shuf_R2_r64": shuf_r64,
            "ranks": rank_rows,
        }
        results.append(rec)
        best = min(rank_rows, key=lambda x: x["total_bw_bf16_factors"])
        best_fl = min(rank_rows, key=lambda x: x["total_bw_res_float_plus_bf16_fac"])
        print(
            f"  {label:26s} {m}x{n:5d} H_u16={base_ent['H_u16']:.3f} | "
            f"exp_rc_net={rec['exp_rc_net_saving_bw']:+.4f}b | "
            f"r={best['r']:3d} R2={best['R2_full']:.4f} (shuf64={shuf_r64 if shuf_r64 else -1:.4f}) "
            f"ord_tot={best['total_bw_bf16_factors']:.3f} | "
            f"flt_lb={best_fl['total_bw_res_float_plus_bf16_fac']:.3f} (r={best_fl['r']})"
        )

    return {"elapsed_s": time.perf_counter() - t0, "matrices": results}


# ---------------------------------------------------------------------------
# M1.2 Orthogonal / Reversible Integer Lifting Transforms
# ---------------------------------------------------------------------------

def _s_transform_1d_fwd(x: np.ndarray, mod_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact modular integer Haar S-transform (bijective mod 2^b).
    Pairs (a, b) -> d = (b - a) mod M; s = (a + (d_signed >> 1)) mod M.
    """
    mask = (1 << mod_bits) - 1
    half = 1 << (mod_bits - 1)
    a = x[..., 0::2].astype(np.int64)
    b = x[..., 1::2].astype(np.int64)
    d = (b - a) & mask
    d_signed = np.where(d >= half, d - (1 << mod_bits), d)
    s = (a + (d_signed >> 1)) & mask
    return s.astype(np.uint16 if mod_bits <= 16 else np.uint32), d.astype(np.uint16 if mod_bits <= 16 else np.uint32)


def _s_transform_1d_inv(s: np.ndarray, d: np.ndarray, mod_bits: int) -> np.ndarray:
    mask = (1 << mod_bits) - 1
    half = 1 << (mod_bits - 1)
    si = s.astype(np.int64)
    di = d.astype(np.int64)
    d_signed = np.where(di >= half, di - (1 << mod_bits), di)
    a = (si - (d_signed >> 1)) & mask
    b = (a + di) & mask
    out = np.empty((*s.shape[:-1], s.shape[-1] * 2), dtype=s.dtype)
    out[..., 0::2] = a.astype(s.dtype)
    out[..., 1::2] = b.astype(s.dtype)
    return out


def _dct_lift_2pt_fwd(x: np.ndarray, mod_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-shear reversible rotation (45-deg orthogonal Haar/DCT-II pair!).
    alpha = (1 - sqrt(2)) = -tan(pi/8), beta = 1/sqrt(2) = sin(pi/4).
    Always 100% bijective mod 2^mod_bits because every shear depends only on the other lane!
    """
    mask = (1 << mod_bits) - 1
    half = 1 << (mod_bits - 1)
    alpha = 1.0 - math.sqrt(2.0)  # -tan(pi/8)
    beta = 1.0 / math.sqrt(2.0)   # sin(pi/4)

    def to_s(v: np.ndarray) -> np.ndarray:
        return np.where(v >= half, v - (1 << mod_bits), v)

    a = x[..., 0::2].astype(np.int64)
    b = x[..., 1::2].astype(np.int64)
    a = (a + np.rint(alpha * to_s(b)).astype(np.int64)) & mask
    b = (b + np.rint(beta * to_s(a)).astype(np.int64)) & mask
    a = (a + np.rint(alpha * to_s(b)).astype(np.int64)) & mask
    dt = np.uint16 if mod_bits <= 16 else np.uint32
    return a.astype(dt), b.astype(dt)


def _dct_lift_2pt_inv(a_in: np.ndarray, b_in: np.ndarray, mod_bits: int) -> np.ndarray:
    mask = (1 << mod_bits) - 1
    half = 1 << (mod_bits - 1)
    alpha = 1.0 - math.sqrt(2.0)
    beta = 1.0 / math.sqrt(2.0)

    def to_s(v: np.ndarray) -> np.ndarray:
        return np.where(v >= half, v - (1 << mod_bits), v)

    a = a_in.astype(np.int64)
    b = b_in.astype(np.int64)
    a = (a - np.rint(alpha * to_s(b)).astype(np.int64)) & mask
    b = (b - np.rint(beta * to_s(a)).astype(np.int64)) & mask
    a = (a - np.rint(alpha * to_s(b)).astype(np.int64)) & mask
    out = np.empty((*a_in.shape[:-1], a_in.shape[-1] * 2), dtype=a_in.dtype)
    out[..., 0::2] = a.astype(a_in.dtype)
    out[..., 1::2] = b.astype(a_in.dtype)
    return out


def _med_predict_2d_fwd(X: np.ndarray, mod_bits: int) -> np.ndarray:
    """Exact JPEG-LS MED (LOCO-I) causal predictor mod 2^mod_bits."""
    mask = (1 << mod_bits) - 1
    half = 1 << (mod_bits - 1)
    Xi = X.astype(np.int64)
    # Signed representation for min/max comparison
    Xs = np.where(Xi >= half, Xi - (1 << mod_bits), Xi)
    pred = np.zeros_like(Xi)
    # First row: left
    pred[0, 1:] = Xs[0, :-1]
    # First col: up
    pred[1:, 0] = Xs[:-1, 0]
    a = Xs[1:, :-1]   # left
    b = Xs[:-1, 1:]   # up
    c = Xs[:-1, :-1]  # diag
    mx = np.maximum(a, b)
    mn = np.minimum(a, b)
    p = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    pred[1:, 1:] = p
    res = (Xi - pred) & mask
    return res.astype(X.dtype)


def _med_predict_2d_inv(R: np.ndarray, mod_bits: int) -> np.ndarray:
    mask = (1 << mod_bits) - 1
    half = 1 << (mod_bits - 1)
    H, W = R.shape
    out = np.zeros((H, W), dtype=np.int64)
    Ri = R.astype(np.int64)
    # Fast row-by-row exact inverse check (only called on small test tile for verification!)
    out[0, 0] = Ri[0, 0]
    for j in range(1, W):
        a = out[0, j - 1]
        a_s = a - (1 << mod_bits) if a >= half else a
        out[0, j] = (Ri[0, j] + a_s) & mask
    for i in range(1, H):
        b = out[i - 1, 0]
        b_s = b - (1 << mod_bits) if b >= half else b
        out[i, 0] = (Ri[i, 0] + b_s) & mask
        for j in range(1, W):
            a = out[i, j - 1]
            b = out[i - 1, j]
            c = out[i - 1, j - 1]
            a_s = a - (1 << mod_bits) if a >= half else a
            b_s = b - (1 << mod_bits) if b >= half else b
            c_s = c - (1 << mod_bits) if c >= half else c
            if c_s >= max(a_s, b_s):
                p = min(a_s, b_s)
            elif c_s <= min(a_s, b_s):
                p = max(a_s, b_s)
            else:
                p = a_s + b_s - c_s
            out[i, j] = (Ri[i, j] + p) & mask
    return out.astype(R.dtype)


def _verify_lifting_bijections() -> None:
    rng = np.random.default_rng(123)
    for bits in (7, 8, 16):
        mask = (1 << bits) - 1
        x = rng.integers(0, mask + 1, size=(16, 16), dtype=np.uint16)
        s, d = _s_transform_1d_fwd(x, bits)
        assert np.array_equal(_s_transform_1d_inv(s, d, bits), x), f"S-lift failed {bits}"
        a, b = _dct_lift_2pt_fwd(x, bits)
        assert np.array_equal(_dct_lift_2pt_inv(a, b, bits), x), f"DCT-lift failed {bits}"
        r = _med_predict_2d_fwd(x, bits)
        assert np.array_equal(_med_predict_2d_inv(r, bits), x), f"MED failed {bits}"


def _eval_space_lifts(mat: np.ndarray, mod_bits: int, label_prefix: str) -> dict[str, Any]:
    """Evaluate raw + reversible lifting transforms on a 2D array (uint16 values in [0, 2^mod_bits))."""
    H, W = mat.shape
    H2 = (H // 2) * 2
    W2 = (W // 2) * 2
    X = np.ascontiguousarray(mat[:H2, :W2], dtype=np.uint16)
    mask = (1 << mod_bits) - 1
    nbins = 1 << mod_bits

    def h_mod(a: np.ndarray) -> float:
        return entropy_counts(np.bincount(a.ravel(), minlength=nbins))

    def measure(A: np.ndarray) -> dict[str, float]:
        base = h_mod(A)
        # 1D row/col deltas
        d_row = ((A[:, 1:].astype(np.int32) - A[:, :-1].astype(np.int32)) & mask).astype(np.uint16)
        d_col = ((A[1:, :].astype(np.int32) - A[:-1, :].astype(np.int32)) & mask).astype(np.uint16)
        xor_row = (A[:, 1:] ^ A[:, :-1]).astype(np.uint16)
        xor_col = (A[1:, :] ^ A[:-1, :]).astype(np.uint16)
        # 1D S-transform (row)
        sr, dr = _s_transform_1d_fwd(A, mod_bits)
        h_s1_r = 0.5 * (h_mod(sr) + h_mod(dr))
        # 1D S-transform (col)
        sc, dc = _s_transform_1d_fwd(A.T, mod_bits)
        h_s1_c = 0.5 * (h_mod(sc) + h_mod(dc))
        # 2D separable S-transform
        s_ll, s_lh = _s_transform_1d_fwd(sr.T, mod_bits)
        s_hl, s_hh = _s_transform_1d_fwd(dr.T, mod_bits)
        h_s2 = 0.25 * (h_mod(s_ll) + h_mod(s_lh) + h_mod(s_hl) + h_mod(s_hh))
        # 3-shear reversible DCT-II/Haar 2-point rotation (row + 2D)
        da, db = _dct_lift_2pt_fwd(A, mod_bits)
        h_dct1_r = 0.5 * (h_mod(da) + h_mod(db))
        dll, dlh = _dct_lift_2pt_fwd(da.T, mod_bits)
        dhl, dhh = _dct_lift_2pt_fwd(db.T, mod_bits)
        h_dct2 = 0.25 * (h_mod(dll) + h_mod(dlh) + h_mod(dhl) + h_mod(dhh))
        # 2D MED causal predictor
        med = _med_predict_2d_fwd(A, mod_bits)
        h_med = h_mod(med)
        return {
            "raw_H": base,
            "delta_row_H": h_mod(d_row),
            "delta_col_H": h_mod(d_col),
            "xor_row_H": h_mod(xor_row),
            "xor_col_H": h_mod(xor_col),
            "S1_row_H": h_s1_r,
            "S1_col_H": h_s1_c,
            "S2_2d_H": h_s2,
            "DCTlift1_row_H": h_dct1_r,
            "DCTlift2_2d_H": h_dct2,
            "MED_2d_H": h_med,
            "best_gain_vs_raw": base - min(
                h_mod(d_row), h_mod(d_col), h_mod(xor_row), h_mod(xor_col),
                h_s1_r, h_s1_c, h_s2, h_dct1_r, h_dct2, h_med,
            ),
        }

    # For 16-bit space, also include hi/lo split entropy for S2 / MED / DCTlift2
    real = measure(X)
    rng = np.random.default_rng(77)
    shuf = measure(rng.permutation(X.ravel()).reshape(X.shape))
    # Also check head-stride delta if W % 128 == 0
    return {"space": label_prefix, "bits": mod_bits, "real": real, "shuffled": shuf}


def analyze_m1_2_lifting() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[M1.2] Reversible Integer Lifting Transforms ...")
    q7 = StReader(QWEN7B_DIR)
    s17 = StReader(SMOLLM17B_PATH)
    g125 = StReader(GRANITE_PATH)

    specs = [
        ("qwen7b_L0_q_proj", q7, "model.layers.0.self_attn.q_proj.weight"),
        ("qwen7b_L0_k_proj", q7, "model.layers.0.self_attn.k_proj.weight"),
        ("qwen7b_L0_gate_proj_crop", q7, "model.layers.0.mlp.gate_proj.weight"),
        ("qwen7b_embed_crop", q7, "model.embed_tokens.weight"),
        ("qwen7b_lm_head_crop", q7, "lm_head.weight"),
        ("smollm17b_L12_q_proj", s17, "model.layers.12.self_attn.q_proj.weight"),
        ("granite125m_L6_query", g125, "encoder.layer.6.attention.self.query.weight"),
        ("granite125m_word_emb_crop", g125, "embeddings.word_embeddings.weight"),
    ]
    out = []
    for label, reader, key in specs:
        _, sh, u = reader.get_raw(key)
        # Crop to at most 2048 x 2048 for clean speed (1M..4M elems!)
        r_end = min(sh[0], 2048)
        c_end = min(sh[1], 2048)
        W = np.ascontiguousarray(u[:r_end, :c_end])
        W_ord = float_u16_to_ord(W)
        W_exp = ((W >> 7) & 0xFF).astype(np.uint16)
        W_mant = (W & 0x7F).astype(np.uint16)
        # Sign-magnitude packed into 8 bits? Test raw u16 (16b), ord (16b), exp (8b), mant (7b)
        row = {
            "label": label,
            "shape": [int(W.shape[0]), int(W.shape[1])],
            "spaces": [
                _eval_space_lifts(W, 16, "u16_raw"),
                _eval_space_lifts(W_ord, 16, "ord_u16"),
                _eval_space_lifts(W_exp, 8, "exp_8b"),
                _eval_space_lifts(W_mant, 7, "mant_7b"),
            ],
        }
        # Also test 2D reversible Haar/S+P lifting on Qwen/Granite full row/col in ord space + hi/lo byte split!
        out.append(row)
        print(f"  {label:26s} " + " | ".join(
            f"{sp['space']}: raw={sp['real']['raw_H']:.3f} gain={sp['real']['best_gain_vs_raw']:+.4f} (shuf={sp['shuffled']['best_gain_vs_raw']:+.4f})"
            for sp in row["spaces"]
        ))
    return {"elapsed_s": time.perf_counter() - t0, "matrices": out}


# ---------------------------------------------------------------------------
# M1.3 Deep Mantissa Forensic Audit
# ---------------------------------------------------------------------------

def analytical_gaussian_bf16_mi(n_samples: int = 10_000_000, sigma: float = 0.02, seed: int = 0) -> dict[str, float]:
    """Monte-Carlo exact analytical I(mant; exp) for pure i.i.d. N(0, sigma^2) rounded to BF16."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, sigma, size=n_samples).astype(np.float32)
    u = f32_to_bf16_u16_rtne(x)
    e = ((u >> 7) & 0xFF).astype(np.int32)
    m = (u & 0x7F).astype(np.int32)
    he = entropy_counts(np.bincount(e, minlength=256))
    hm = entropy_counts(np.bincount(m, minlength=128))
    joint = e * 128 + m
    h_em = entropy_counts(np.bincount(joint, minlength=256 * 128))
    mi = he + hm - h_em
    # Also Laplace(0, b) with matched std
    b = sigma / math.sqrt(2.0)
    xl = rng.laplace(0.0, b, size=n_samples).astype(np.float32)
    ul = f32_to_bf16_u16_rtne(xl)
    el = ((ul >> 7) & 0xFF).astype(np.int32)
    ml = (ul & 0x7F).astype(np.int32)
    he_l = entropy_counts(np.bincount(el, minlength=256))
    hm_l = entropy_counts(np.bincount(ml, minlength=128))
    h_em_l = entropy_counts(np.bincount(el * 128 + ml, minlength=256 * 128))
    mi_l = he_l + hm_l - h_em_l
    return {
        "gaussian_H_exp": he, "gaussian_H_mant": hm, "gaussian_MI_mant_exp": mi,
        "laplace_H_exp": he_l, "laplace_H_mant": hm_l, "laplace_MI_mant_exp": mi_l,
    }


def _train_logreg_bit(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, steps: int = 80, lr: float = 0.2, l2: float = 1e-4) -> dict[str, float]:
    n, d = X_tr.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    p_base = float(np.clip(y_tr.mean(), 1e-7, 1 - 1e-7))
    b = math.log(p_base / (1.0 - p_base))
    for _ in range(steps):
        z = np.clip(X_tr @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        diff = p - y_tr
        gw = (X_tr.T @ diff) / n + l2 * w
        gb = float(diff.mean())
        w -= lr * gw
        b -= lr * gb
    z_va = np.clip(X_va @ w + b, -20.0, 20.0)
    p_va = np.clip(1.0 / (1.0 + np.exp(-z_va)), 1e-7, 1 - 1e-7)
    ce = float(-np.mean(y_va * np.log2(p_va) + (1.0 - y_va) * np.log2(1.0 - p_va)))
    p_m = float(np.clip(y_va.mean(), 1e-7, 1 - 1e-7))
    h_marg = -(p_m * math.log2(p_m) + (1.0 - p_m) * math.log2(1.0 - p_m))
    return {"marginal_bits": h_marg, "val_ce_bits": ce, "gain_bits": h_marg - ce}


def _train_mlp_bit(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, hidden: int = 48, epochs: int = 12, batch: int = 4096, lr: float = 0.015, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n, d = X_tr.shape
    W1 = (rng.standard_normal((d, hidden)) * math.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = (rng.standard_normal((hidden, 1)) * math.sqrt(1.0 / hidden)).astype(np.float32)
    p_base = float(np.clip(y_tr.mean(), 1e-6, 1 - 1e-6))
    b2 = np.array([math.log(p_base / (1.0 - p_base))], dtype=np.float32)
    params = [W1, b1, W2, b2]
    m_opt = [np.zeros_like(p) for p in params]
    v_opt = [np.zeros_like(p) for p in params]
    t = 0
    X_tr32 = X_tr.astype(np.float32)
    y_tr32 = y_tr.astype(np.float32)[:, None]
    X_va32 = X_va.astype(np.float32)

    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            bi = idx[s : s + batch]
            xb = X_tr32[bi]
            yb = y_tr32[bi]
            h_pre = xb @ W1 + b1
            h = np.maximum(0.0, h_pre)
            z = np.clip(h @ W2 + b2, -18.0, 18.0)
            p = 1.0 / (1.0 + np.exp(-z))
            dz = (p - yb) / xb.shape[0]
            gW2 = h.T @ dz
            gb2 = dz.sum(axis=0)
            dh = (dz @ W2.T) * (h_pre > 0)
            gW1 = xb.T @ dh
            gb1 = dh.sum(axis=0)
            t += 1
            for pi, (param, grad) in enumerate(zip(params, (gW1, gb1, gW2, gb2))):
                m_opt[pi] = 0.9 * m_opt[pi] + 0.1 * grad
                v_opt[pi] = 0.999 * v_opt[pi] + 0.001 * (grad * grad)
                mh = m_opt[pi] / (1.0 - 0.9 ** t)
                vh = v_opt[pi] / (1.0 - 0.999 ** t)
                param -= lr * mh / (np.sqrt(vh) + 1e-8)

    h_va = np.maximum(0.0, X_va32 @ W1 + b1)
    z_va = np.clip((h_va @ W2 + b2).ravel(), -18.0, 18.0)
    p_va = np.clip(1.0 / (1.0 + np.exp(-z_va)), 1e-7, 1 - 1e-7)
    ce = float(-np.mean(y_va * np.log2(p_va) + (1.0 - y_va) * np.log2(1.0 - p_va)))
    p_m = float(np.clip(y_va.mean(), 1e-7, 1 - 1e-7))
    h_marg = -(p_m * math.log2(p_m) + (1.0 - p_m) * math.log2(1.0 - p_m))
    return {"marginal_bits": h_marg, "val_ce_bits": ce, "gain_bits": h_marg - ce}


def _train_hist_gbdt_bit(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, n_trees: int = 20, lr: float = 0.3, bins: int = 16) -> dict[str, float]:
    """Fast pure-numpy histogram gradient-boosted depth-2 decision trees (binary log-loss)."""
    n, d = X_tr.shape
    # Quantize features to [0, bins)
    edges = []
    Xtr_q = np.empty((n, d), dtype=np.uint8)
    Xva_q = np.empty((X_va.shape[0], d), dtype=np.uint8)
    for j in range(d):
        qs = np.unique(np.quantile(X_tr[:, j], np.linspace(0, 1, bins + 1)[1:-1]))
        edges.append(qs)
        Xtr_q[:, j] = np.searchsorted(qs, X_tr[:, j]).astype(np.uint8)
        Xva_q[:, j] = np.searchsorted(qs, X_va[:, j]).astype(np.uint8)

    p0 = float(np.clip(y_tr.mean(), 1e-6, 1 - 1e-6))
    F_tr = np.full(n, math.log(p0 / (1.0 - p0)), dtype=np.float64)
    F_va = np.full(X_va.shape[0], math.log(p0 / (1.0 - p0)), dtype=np.float64)

    def best_split(mask_idx: np.ndarray, g: np.ndarray, h: np.ndarray) -> tuple[int, int, float]:
        G_tot = float(g[mask_idx].sum())
        H_tot = float(h[mask_idx].sum()) + 1.0
        best_gain = 1e-6
        best_f = -1
        best_t = -1
        sub_X = Xtr_q[mask_idx]
        sub_g = g[mask_idx]
        sub_h = h[mask_idx]
        for j in range(d):
            nb = int(edges[j].size) + 1
            if nb <= 1:
                continue
            hg = np.bincount(sub_X[:, j], weights=sub_g, minlength=nb)
            hh = np.bincount(sub_X[:, j], weights=sub_h, minlength=nb)
            cg = np.cumsum(hg[:-1])
            ch = np.cumsum(hh[:-1])
            gain = (cg * cg) / (ch + 1.0) + ((G_tot - cg) ** 2) / (H_tot - ch) - (G_tot * G_tot) / H_tot
            t_idx = int(np.argmax(gain))
            if gain[t_idx] > best_gain:
                best_gain = float(gain[t_idx])
                best_f = j
                best_t = t_idx
        return best_f, best_t, best_gain

    all_idx = np.arange(n)
    for _ in range(n_trees):
        p = 1.0 / (1.0 + np.exp(-np.clip(F_tr, -18.0, 18.0)))
        g = p - y_tr
        h = np.maximum(p * (1.0 - p), 1e-6)
        f0, t0, gain0 = best_split(all_idx, g, h)
        if f0 < 0:
            break
        go_l = Xtr_q[:, f0] <= t0
        va_l = Xva_q[:, f0] <= t0
        for side_tr, side_va in ((go_l, va_l), (~go_l, ~va_l)):
            idx_s = np.nonzero(side_tr)[0]
            if idx_s.size < 200:
                val = -lr * float(g[idx_s].sum()) / (float(h[idx_s].sum()) + 1.0)
                F_tr[side_tr] += val
                F_va[side_va] += val
                continue
            f1, t1, _ = best_split(idx_s, g, h)
            if f1 < 0:
                val = -lr * float(g[idx_s].sum()) / (float(h[idx_s].sum()) + 1.0)
                F_tr[side_tr] += val
                F_va[side_va] += val
            else:
                l2 = side_tr & (Xtr_q[:, f1] <= t1)
                r2 = side_tr & (~(Xtr_q[:, f1] <= t1))
                vl2 = side_va & (Xva_q[:, f1] <= t1)
                vr2 = side_va & (~(Xva_q[:, f1] <= t1))
                for mtr, mva in ((l2, vl2), (r2, vr2)):
                    val = -lr * float(g[mtr].sum()) / (float(h[mtr].sum()) + 1.0)
                    F_tr[mtr] += val
                    F_va[mva] += val

    p_va = np.clip(1.0 / (1.0 + np.exp(-np.clip(F_va, -18.0, 18.0))), 1e-7, 1 - 1e-7)
    ce = float(-np.mean(y_va * np.log2(p_va) + (1.0 - y_va) * np.log2(1.0 - p_va)))
    p_m = float(np.clip(y_va.mean(), 1e-7, 1 - 1e-7))
    h_marg = -(p_m * math.log2(p_m) + (1.0 - p_m) * math.log2(1.0 - p_m))
    return {"marginal_bits": h_marg, "val_ce_bits": ce, "gain_bits": h_marg - ce}


def _build_predictor_features(W_u16: np.ndarray, d_head: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build causal/structural features for interior weights (row>=1, col>=2)."""
    W = W_u16
    H, C = W.shape
    f_w = bf16_u16_to_f32(W)
    row_rms = np.sqrt(np.mean(f_w ** 2, axis=1))
    col_rms = np.sqrt(np.mean(f_w ** 2, axis=0))
    row_rms = (row_rms - row_rms.mean()) / max(row_rms.std(), 1e-9)
    col_rms = (col_rms - col_rms.mean()) / max(col_rms.std(), 1e-9)

    cur = W[1:, 2:]
    left = W[1:, 1:-1]
    left2 = W[1:, :-2]
    up = W[:-1, 2:]
    diag = W[:-1, 1:-1]

    def sgn(x): return ((x >> 15) & 1).astype(np.float32) * 2.0 - 1.0
    def expn(x): return (((x >> 7) & 0xFF).astype(np.float32) - 120.0) / 3.0
    def mnt(x): return ((x & 0x7F).astype(np.float32) - 63.5) / 36.8

    ri = np.broadcast_to(row_rms[1:, None], cur.shape)
    ci = np.broadcast_to(col_rms[None, 2:], cur.shape)
    pos_h = np.broadcast_to((np.arange(2, C) % d_head)[None, :] / float(d_head), cur.shape)

    feats = np.stack([
        sgn(cur), expn(cur), (expn(cur) ** 2),
        sgn(left), expn(left), mnt(left),
        sgn(left2), expn(left2), mnt(left2),
        sgn(up), expn(up), mnt(up),
        sgn(diag), expn(diag), mnt(diag),
        ri.astype(np.float32), ci.astype(np.float32), pos_h.astype(np.float32),
    ], axis=-1)
    # Also return raw mantissa, exp, sign for order-2 table checks
    return feats, (cur & 0x7F).astype(np.uint8), ((cur >> 7) & 0xFF).astype(np.uint8), (cur >> 15).astype(np.uint8)


def _kmeans_1d_voronoi(w_f32: np.ndarray, w_u16: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> dict[str, float]:
    """1D k-means quantization + exact monotonic-int residual entropy (charging codebook!)."""
    rng = np.random.default_rng(seed)
    x = w_f32.ravel()
    sub = x[rng.choice(x.size, size=min(200_000, x.size), replace=False)]
    # Init via quantiles
    qs = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
    centers = np.quantile(sub, qs).astype(np.float32)
    for _ in range(iters):
        idx = np.argmin(np.abs(sub[:, None] - centers[None, :]), axis=1)
        new_c = centers.copy()
        for j in range(k):
            mj = idx == j
            if mj.any():
                new_c[j] = float(sub[mj].mean())
        centers = np.sort(new_c)
    # Map centers to BF16 and compute exact ord residual on eval slice (up to 1M elems)
    ev_n = min(1_000_000, x.size)
    ev_x = x[:ev_n]
    ev_u = w_u16.ravel()[:ev_n]
    ev_idx = np.argmin(np.abs(ev_x[:, None] - centers[None, :]), axis=1).astype(np.uint16)
    c_u16 = f32_to_bf16_u16_rtne(centers)
    c_ord = float_u16_to_ord(c_u16)
    ev_ord = float_u16_to_ord(ev_u)
    d_ord = (ev_ord.astype(np.int32) - c_ord[ev_idx].astype(np.int32)).astype(np.uint16)
    # Verify roundtrip
    recon = ord_to_float_u16((c_ord[ev_idx].astype(np.int32) + d_ord.astype(np.int32)).astype(np.uint16))
    assert np.array_equal(recon, ev_u)
    h_idx = entropy_counts(np.bincount(ev_idx, minlength=k))
    d_st = h_delta_split_u16(d_ord)
    best_res = min(d_st["H_u16"], d_st["H_zz_hilo"], d_st["H_signed_mag"], d_st["H_zz_bitlen_exact"])
    cb_bw = (k * 16.0) / ev_n
    return {
        "k": k, "H_idx": h_idx, "res_best_H": best_res,
        "total_bw": h_idx + best_res + cb_bw,
        "res_zero_frac": d_st["exact_zero_frac"],
    }


def _audit_single_matrix_forensics(label: str, W_u16: np.ndarray, is_fp16: bool = False, d_head: int = 128) -> dict[str, Any]:
    mant_bits = 10 if is_fp16 else 7
    mant_mask = (1 << mant_bits) - 1
    n_mant = 1 << mant_bits
    flat = W_u16.ravel()
    mant = (flat & mant_mask).astype(np.int32)
    exp = ((flat >> mant_bits) & 0x1F if is_fp16 else (flat >> 7) & 0xFF).astype(np.int32)
    sign = (flat >> 15).astype(np.int32)

    # 1. Bit-plane bias & z-scores
    bit_bias = {}
    for b in range(16):
        p = float(((flat >> b) & 1).mean())
        z = (p - 0.5) / math.sqrt(0.25 / flat.size)
        bit_bias[f"b{b}"] = {"p1": p, "z": z}

    # 2. Mantissa histogram chi-square vs uniform, parity, mant==0 spike, FFT max peak
    m_counts = np.bincount(mant, minlength=n_mant).astype(np.float64)
    chi2_val, chi2_p = stats.chisquare(m_counts)
    even_frac = float(np.sum(m_counts[0::2]) / flat.size)
    m0_frac = float(m_counts[0] / flat.size)
    # DFT power spectrum (exclude DC)
    spec = np.abs(np.fft.rfft(m_counts - m_counts.mean())) ** 2
    spec_nodc = spec[1:]
    fft_peak_idx = int(np.argmax(spec_nodc)) + 1
    fft_peak_ratio = float(spec_nodc.max() / max(np.median(spec_nodc), 1e-12))

    # 3. Marginal & I(mant; exp)
    he = entropy_counts(np.bincount(exp, minlength=256))
    hm = entropy_counts(m_counts)
    h_em = entropy_counts(np.bincount(exp * n_mant + mant, minlength=256 * n_mant))
    mi_em = he + hm - h_em

    # 4. Bit-plane autocorrelation (lags 1,2,4,8,16,32,64,128,row_stride) on flat 2M sample
    s_len = min(2_000_000, flat.size)
    fs = flat[:s_len]
    K = W_u16.shape[1] if W_u16.ndim == 2 else 0
    lags = [1, 2, 4, 8, 16, 32, 64, 128]
    if K > 128 and K < s_len // 2:
        lags.append(K)
    acf = {}
    for b_name, b_idx in [("lsb_m0", 0), ("m_mid", mant_bits // 2), ("msb_m", mant_bits - 1), ("exp_lsb", mant_bits), ("sign", 15)]:
        v = ((fs >> b_idx) & 1).astype(np.float32) - 0.5
        denom = float(np.mean(v * v)) + 1e-12
        acf[b_name] = {str(L): float(np.mean(v[:-L] * v[L:]) / denom) for L in lags}

    # 5. Row / col / head-slice MI (only BF16 to keep table small, with held-out + shuffled!)
    mi_2d = {}
    if not is_fp16 and W_u16.ndim == 2:
        H, C = W_u16.shape
        # Take up to 1024 x 1024
        sub_m = (W_u16[:min(H, 1024), :min(C, 1024)] & 0x7F).astype(np.int32)
        sr, sc = sub_m.shape
        n_el = sr * sc
        # Row MI (MM)
        r_idx = np.broadcast_to(np.arange(sr)[:, None], (sr, sc)).ravel()
        c_idx = np.broadcast_to(np.arange(sc)[None, :], (sr, sc)).ravel()
        h_idx = c_idx % d_head
        m_flat = sub_m.ravel()
        rng = np.random.default_rng(19)
        m_shuf = rng.permutation(m_flat)
        for gname, gidx, k_g in [("row", r_idx, sr), ("col", c_idx, sc), ("col_mod_dhead", h_idx, d_head)]:
            _, hm_r, _ = entropy_mm(np.bincount(m_flat, minlength=128))
            _, hg_r, _ = entropy_mm(np.bincount(gidx, minlength=k_g))
            _, hj_r, _ = entropy_mm(np.bincount(gidx * 128 + m_flat, minlength=k_g * 128))
            _, hj_s, _ = entropy_mm(np.bincount(gidx * 128 + m_shuf, minlength=k_g * 128))
            mi_2d[gname] = {
                "mi_mm_real": float(hm_r + hg_r - hj_r),
                "mi_mm_shuf": float(hm_r + hg_r - hj_s),
            }

    # 6. Held-out nonlinear/autoregressive predictors (BF16 only, disjoint rows!)
    pred_res = None
    kmeans_res = None
    if not is_fp16 and W_u16.ndim == 2:
        H, C = W_u16.shape
        # Sample 256 rows x 1024 cols max -> split rows 0..127 train, 128..255 val
        rr = min(H, 256)
        cc = min(C, 1024)
        subW = np.ascontiguousarray(W_u16[:rr, :cc])
        feats, cur_m, cur_e, cur_s = _build_predictor_features(subW, d_head=d_head)
        # Flatten disjoint half-row train/val
        half_r = feats.shape[0] // 2
        X_tr_all = feats[:half_r].reshape(-1, feats.shape[-1])
        X_va_all = feats[half_r:].reshape(-1, feats.shape[-1])
        m_tr = cur_m[:half_r].ravel()
        m_va = cur_m[half_r:].ravel()
        e_tr = cur_e[:half_r].ravel()
        e_va = cur_e[half_r:].ravel()
        # Cap at 120k train / 120k val for brisk CPU training
        rng = np.random.default_rng(31)
        tr_i = rng.choice(X_tr_all.shape[0], size=min(100_000, X_tr_all.shape[0]), replace=False)
        va_i = rng.choice(X_va_all.shape[0], size=min(100_000, X_va_all.shape[0]), replace=False)
        X_tr = X_tr_all[tr_i]
        X_va = X_va_all[va_i]
        y_m_tr = m_tr[tr_i]
        y_m_va = m_va[va_i]
        y_e_tr = e_tr[tr_i]
        y_e_va = e_va[va_i]
        # Shuffled target control
        y_m_tr_shuf = rng.permutation(y_m_tr)
        y_m_va_shuf = rng.permutation(y_m_va)

        # Autoregressive conditioning on all 7 mantissa bits: for bit b (6->0), append bits 6..b+1!
        bit_results = {}
        # Predict m_6 (MSB), m_5, m_3, m_0 (LSB) with LogReg, MLP, GBDT + shuffled controls!
        # Plus order-2 table P(m_b | exp, left_exp_bin) on held-out val
        le_tr = np.clip(np.rint(X_tr[:, 4] * 3.0 + 120.0).astype(np.int32), 0, 255)
        le_va = np.clip(np.rint(X_va[:, 4] * 3.0 + 120.0).astype(np.int32), 0, 255)
        for b in [6, 5, 3, 0]:
            # Include higher mantissa bits of current weight (exact autoregressive factor!)
            higher_tr = [((y_m_tr >> hb) & 1).astype(np.float32) for hb in range(6, b, -1)]
            higher_va = [((y_m_va >> hb) & 1).astype(np.float32) for hb in range(6, b, -1)]
            Xb_tr = np.column_stack([X_tr, *higher_tr]) if higher_tr else X_tr
            Xb_va = np.column_stack([X_va, *higher_va]) if higher_va else X_va
            yb_tr = ((y_m_tr >> b) & 1).astype(np.float64)
            yb_va = ((y_m_va >> b) & 1).astype(np.float64)
            yb_tr_sh = ((y_m_tr_shuf >> b) & 1).astype(np.float64)
            yb_va_sh = ((y_m_va_shuf >> b) & 1).astype(np.float64)

            # Standardize for logreg/mlp
            mu = Xb_tr.mean(axis=0)
            sd = np.maximum(Xb_tr.std(axis=0), 1e-5)
            Xn_tr = (Xb_tr - mu) / sd
            Xn_va = (Xb_va - mu) / sd

            lr_r = _train_logreg_bit(Xn_tr, yb_tr, Xn_va, yb_va)
            mlp_r = _train_mlp_bit(Xn_tr, yb_tr, Xn_va, yb_va, hidden=48, epochs=10, seed=b)
            gbdt_r = _train_hist_gbdt_bit(Xb_tr, yb_tr, Xb_va, yb_va, n_trees=16)
            mlp_sh = _train_mlp_bit(Xn_tr, yb_tr_sh, Xn_va, yb_va_sh, hidden=48, epochs=10, seed=b + 100)
            # Also MLP *without* cur_exp to isolate pure spatial predictability vs I(mant; exp)!
            no_cur_cols = list(range(3, Xb_tr.shape[1]))
            mlp_nocurexp = _train_mlp_bit(Xn_tr[:, no_cur_cols], yb_tr, Xn_va[:, no_cur_cols], yb_va, hidden=48, epochs=10, seed=b + 200)

            # Order-2 table: P(m_b=1 | cur_exp, cur_mant_above)
            prev_tr = (y_m_tr >> (b + 1)).astype(np.int32)
            prev_va = (y_m_va >> (b + 1)).astype(np.int32)
            # Joint key with cur_exp only vs cur_exp + left_exp (order-2 spatial)
            k_e_tr = y_e_tr * 128 + prev_tr
            k_e_va = y_e_va * 128 + prev_va
            cnt1 = np.bincount(k_e_tr, weights=yb_tr, minlength=256 * 128)
            cntn = np.bincount(k_e_tr, minlength=256 * 128)
            p_tbl = (cnt1 + 0.5) / (cntn + 1.0)
            p_v = np.clip(p_tbl[k_e_va], 1e-7, 1 - 1e-7)
            ce_tbl_e = float(-np.mean(yb_va * np.log2(p_v) + (1 - yb_va) * np.log2(1 - p_v)))

            k_2_tr = (y_e_tr % 32) * 32 * 16 + (le_tr % 32) * 16 + (prev_tr % 16)
            k_2_va = (y_e_va % 32) * 32 * 16 + (le_va % 32) * 16 + (prev_va % 16)
            cnt1_2 = np.bincount(k_2_tr, weights=yb_tr, minlength=32 * 32 * 16)
            cntn_2 = np.bincount(k_2_tr, minlength=32 * 32 * 16)
            p_tbl2 = (cnt1_2 + 0.5) / (cntn_2 + 1.0)
            p_v2 = np.clip(p_tbl2[k_2_va], 1e-7, 1 - 1e-7)
            ce_tbl_2 = float(-np.mean(yb_va * np.log2(p_v2) + (1 - yb_va) * np.log2(1 - p_v2)))

            bit_results[f"m{b}"] = {
                "marginal_bits": lr_r["marginal_bits"],
                "logreg_gain": lr_r["gain_bits"],
                "mlp_gain_with_exp": mlp_r["gain_bits"],
                "mlp_gain_no_cur_exp": mlp_nocurexp["gain_bits"],
                "gbdt_gain_with_exp": gbdt_r["gain_bits"],
                "mlp_gain_shuffled": mlp_sh["gain_bits"],
                "table_exp_prev_gain": lr_r["marginal_bits"] - ce_tbl_e,
                "table_ord2_spatial_gain": lr_r["marginal_bits"] - ce_tbl_2,
            }

        # Also test predicting sign bit from spatial + exp
        ys_tr = cur_s[:half_r].ravel()[tr_i].astype(np.float64)
        ys_va = cur_s[half_r:].ravel()[va_i].astype(np.float64)
        mu = X_tr.mean(axis=0); sd = np.maximum(X_tr.std(axis=0), 1e-5)
        sign_mlp = _train_mlp_bit((X_tr - mu) / sd, ys_tr, (X_va - mu) / sd, ys_va, hidden=32, epochs=8, seed=99)
        pred_res = {"bits": bit_results, "sign_mlp_gain": sign_mlp["gain_bits"]}

        # 7. 1D K-means / Voronoi clustering + exact residual
        sub_f32 = bf16_u16_to_f32(W_u16[:min(H, 512), :min(C, 2048)])
        sub_u = W_u16[:min(H, 512), :min(C, 2048)]
        kmeans_res = [_kmeans_1d_voronoi(sub_f32, sub_u, k, iters=12) for k in (16, 64, 256)]

    return {
        "label": label,
        "dtype": "FP16" if is_fp16 else "BF16",
        "n_elems": int(flat.size),
        "H_exp": he, "H_mant": hm, "MI_mant_exp": mi_em,
        "bit_bias": bit_bias,
        "mant_chi2": float(chi2_val), "mant_chi2_p": float(chi2_p),
        "mant_even_frac": even_frac,
        "mant_zero_frac": m0_frac,
        "mant_fft_peak_freq": fft_peak_idx,
        "mant_fft_peak_over_median": fft_peak_ratio,
        "acf": acf,
        "mi_2d": mi_2d,
        "predictors": pred_res,
        "kmeans_voronoi": kmeans_res,
    }


def _audit_fp32_mantissa_forensics(label: str, W_u32: np.ndarray) -> dict[str, Any]:
    flat = W_u32.ravel()[:min(4_000_000, W_u32.size)]
    mant = (flat & 0x7FFFFF).astype(np.int32)
    exp = ((flat >> 23) & 0xFF).astype(np.int32)
    bit_bias = {}
    for b in range(32):
        p = float(((flat >> b) & 1).mean())
        z = (p - 0.5) / math.sqrt(0.25 / flat.size)
        bit_bias[f"b{b}"] = {"p1": p, "z": z}
    # Check low 16 bits, top 7 mantissa bits (BF16-equivalent), and parity
    m_hi7 = (mant >> 16).astype(np.int32)
    m_counts = np.bincount(m_hi7, minlength=128).astype(np.float64)
    chi2_hi7, _ = stats.chisquare(m_counts)
    lo16 = (flat & 0xFFFF).astype(np.uint16)
    h_lo16 = entropy_counts(np.bincount(lo16, minlength=65536))
    h_mant23_hi = entropy_counts(np.bincount(m_hi7, minlength=128))
    h_exp = entropy_counts(np.bincount(exp, minlength=256))
    # Lag-1 autocorrelation of LSB b0, b15, b22
    acf1 = {}
    for b in (0, 8, 15, 16, 22, 23, 31):
        v = ((flat >> b) & 1).astype(np.float32) - 0.5
        acf1[f"b{b}"] = float(np.mean(v[:-1] * v[1:]) / (np.mean(v * v) + 1e-12))
    return {
        "label": label,
        "dtype": "FP32",
        "n_elems": int(flat.size),
        "H_exp": h_exp,
        "H_mant_hi7": h_mant23_hi,
        "H_lo16": h_lo16,
        "mant_hi7_chi2": float(chi2_hi7),
        "lsb_b0_p1": bit_bias["b0"]["p1"],
        "lsb_b0_z": bit_bias["b0"]["z"],
        "max_abs_mant_z": max(abs(bit_bias[f"b{b}"]["z"]) for b in range(23)),
        "acf1": acf1,
    }


def analyze_m1_3_forensics() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[M1.3] Deep Mantissa Forensic Audit ...")
    theory = analytical_gaussian_bf16_mi(n_samples=6_000_000, sigma=0.02, seed=0)
    print(f"  Analytical I(mant;exp): Gaussian={theory['gaussian_MI_mant_exp']:.5f}b, Laplace={theory['laplace_MI_mant_exp']:.5f}b")

    q7 = StReader(QWEN7B_DIR)
    s17 = StReader(SMOLLM17B_PATH)
    q05 = StReader(QWEN05B_PATH)
    g125 = StReader(GRANITE_PATH)
    mx16 = StReader(MXBAI_FP16_PATH)

    bf_specs = [
        ("qwen7b_L0_q_proj", q7, "model.layers.0.self_attn.q_proj.weight", 128),
        ("qwen7b_L14_gate_proj", q7, "model.layers.14.mlp.gate_proj.weight", 128),
        ("qwen7b_embed_crop", q7, "model.embed_tokens.weight", 128),
        ("smollm17b_L12_gate_proj", s17, "model.layers.12.mlp.gate_proj.weight", 64),
        ("qwen05b_L10_q_proj", q05, "model.layers.10.self_attn.q_proj.weight", 64),
        ("granite125m_L6_query", g125, "encoder.layer.6.attention.self.query.weight", 64),
    ]
    bf_res = []
    for label, reader, key, dh in bf_specs:
        _, sh, u = reader.get_raw(key)
        crop = np.ascontiguousarray(u[:min(sh[0], 2048), :min(sh[1], 2048)])
        r = _audit_single_matrix_forensics(label, crop, is_fp16=False, d_head=dh)
        bf_res.append(r)
        mb = r["predictors"]["bits"]
        km = r["kmeans_voronoi"]
        print(
            f"  {label:24s} MI={r['MI_mant_exp']:.4f} even={r['mant_even_frac']:.5f} "
            f"fft={r['mant_fft_peak_over_median']:.1f}x | "
            f"m6_mlp={mb['m6']['mlp_gain_with_exp']:+.5f}(noE={mb['m6']['mlp_gain_no_cur_exp']:+.5f},sh={mb['m6']['mlp_gain_shuffled']:+.5f}) "
            f"m0_mlp={mb['m0']['mlp_gain_with_exp']:+.5f} | "
            f"km64={km[1]['total_bw']:.3f}"
        )

    # FP16
    _, sh, u16 = mx16.get_raw("encoder.layer.12.attention.self.query.weight")
    fp16_res = _audit_single_matrix_forensics("mxbai_fp16_L12_query", np.ascontiguousarray(u16), is_fp16=True, d_head=64)
    print(f"  mxbai_fp16_L12_query     MI={fp16_res['MI_mant_exp']:.4f} even={fp16_res['mant_even_frac']:.5f} fft={fp16_res['mant_fft_peak_over_median']:.1f}x")

    # True FP32
    fp32_res = []
    for label, path, key in [
        ("bert_fp32_L6_interm", BERT_FP32_PATH, "bert.encoder.layer.6.intermediate.dense.weight"),
        ("modernbert_fp32_L10_attn", MODERNBERT_FP32_PATH, "layers.10.attn.Wqkv.weight"),
        ("resnet50_fp32_conv", RESNET50_FP32_PATH, "resnet.encoder.stages.3.layers.0.layer.1.convolution.weight"),
    ]:
        rd = StReader(path)
        if key not in rd.files:
            # Fallback to largest F32 tensor
            key = max((k for k, v in rd.files.items() if v[2]["dtype"] == "F32"), key=lambda k: math.prod(rd.files[k][2]["shape"]))
        _, _, u32 = rd.get_raw(key)
        rr = _audit_fp32_mantissa_forensics(label, u32)
        fp32_res.append(rr)
        print(f"  {label:24s} H_exp={rr['H_exp']:.3f} H_lo16={rr['H_lo16']:.3f} b0_p1={rr['lsb_b0_p1']:.5f} (z={rr['lsb_b0_z']:+.2f}) max_mz={rr['max_abs_mant_z']:.2f}")

    return {
        "elapsed_s": time.perf_counter() - t0,
        "analytical_theory": theory,
        "bf16": bf_res,
        "fp16": fp16_res,
        "fp32": fp32_res,
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _verify_ord_bijection()
    _verify_lifting_bijections()
    print("Bijection self-tests: PASS (ord, S-transform, 3-shear DCT-II lift, 2D MED)")

    m1_1 = analyze_m1_1_spectral()
    m1_2 = analyze_m1_2_lifting()
    m1_3 = analyze_m1_3_forensics()

    payload = {
        "elapsed_total_s": time.perf_counter() - t_all,
        "m1_1_spectral": m1_1,
        "m1_2_lifting": m1_2,
        "m1_3_forensics": m1_3,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"DONE M1 in {payload['elapsed_total_s']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
