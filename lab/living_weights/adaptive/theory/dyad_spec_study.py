"""Cycle 2 DYAD-SPEC Study: DYAD4+8 (SM4/Q4/INT5 E8M0 + Branch-Free Tail),
Zero-Duplicate INT6_g32_e8m0 Exact Tail for lm_head, and Real E[tau] Drafting
(Linear K=3..6 + Entropy-Gated M_draft<=2 Tree) on Qwen2.5-7B & SmolLM2-1.7B.

Strictly offline (HF_HUB_OFFLINE=1, 0 B downloaded), owned dir only.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

THEORY_DIR = Path(__file__).resolve().parent
METAL_DIR = Path(__file__).resolve().parents[2] / "metal"
PRISM_SPEC_DIR = Path(__file__).resolve().parents[2] / "prism_spec"
sys.path.insert(0, str(METAL_DIR))

from living_llm import MODEL_SPECS, load_model_mlx  # noqa: E402
from qwen_block import ModelConfig, forward_block_mlx  # noqa: E402

PROMPTS_JSON = PRISM_SPEC_DIR / "prompts_tokenized.json"
OUT_JSON = THEORY_DIR / "dyad_spec_study.json"

# --- Monotonic SM4_g32_e8m0 constant verification ---
# Base = (E_b - 1) << 7 (for rounded SM4, mag=1..7)
# Intervals in exact BF16 uint16 magnitude space relative to base:
#   mag=1: [0, 191]   (len 192: E-1:0..127, E:0..63)
#   mag=2: [192, 287] (len 96:  E:64..127, E+1:0..31)
#   mag=3: [288, 351] (len 64:  E+1:32..95)
#   mag=4: [352, 399] (len 48:  E+1:96..127, E+2:0..15)
#   mag=5: [400, 431] (len 32:  E+2:16..47)
#   mag=6: [432, 463] (len 32:  E+2:48..79)
#   mag=7: [464, 511] (len 48:  E+2:80..127) -- and up to +128 = 639 (len 176) when E = max-3!
SM4_RND_REL_LO_DIV16 = (0, 12, 18, 22, 25, 27, 29)  # mag=1..7
SM4_RND_PACK_U64 = sum(v << (i * 5) for i, v in enumerate(SM4_RND_REL_LO_DIV16))


def _verify_sm4_rnd_pack() -> None:
    for mag in range(1, 8):
        off = ((SM4_RND_PACK_U64 >> ((mag - 1) * 5)) & 0x1F) << 4
        assert off == SM4_RND_REL_LO_DIV16[mag - 1] * 16, (mag, off)
    # Test exact roundtrip on all normal BF16 patterns with E_b = 127 (E = 0)
    E_b = 127
    base = (E_b - 1) << 7
    for mag in range(1, 8):
        lo = base + (((SM4_RND_PACK_U64 >> ((mag - 1) * 5)) & 0x1F) << 4)
        hi = base + (511 if mag == 7 else (((SM4_RND_PACK_U64 >> (mag * 5)) & 0x1F) << 4) - 1)
        assert hi - lo + 1 <= 255, f"mag={mag} len={hi - lo + 1}"
        for bf in range(lo, hi + 1):
            b = bf - lo
            val = float(np.uint32(bf << 16).view(np.float32))
            q = int(np.rint(val / 1.0))  # E=0 -> scale=1.0
            assert min(q, 7) == mag or (abs(val / 1.0 - (mag - 0.5)) < 1e-12), (mag, val, q)


_verify_sm4_rnd_pack()


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def encode_dyad_stats(
    w_u16: np.ndarray,
    scheme: str,
    group: int = 32,
) -> dict:
    """Measure exact lossless b/w, escape rate, bit-exact roundtrip, and MSE/SNR on a 2D BF16 matrix.

    Schemes:
      - sm4_rnd_e2: rounded SM4 [s:1][mag:3], E = max_exp - 2 (0 escapes on mag=1..7)
      - sm4_rnd_e3: rounded SM4 [s:1][mag:3], E = max_exp - 3 (absorbs E+3 into mag=7! 0 escapes on mag=1..7!)
      - sm4_flr_e2: floor SM4 [s:1][mag:3], E = max_exp - 2 (pure bit-slice on mag=1..7)
      - sm4_rnd_e2_beste: rounded SM4 trying E in {max-2, max-3} per 32-group to minimize escapes? (note: compare MSE!)
      - q4_asym_e8m0: unsigned 4-bit offset [0..15] with E8M0 step (compare MSE/escape!)
      - int5_rnd_e3: rounded SM5 [s:1][mag:4] (mag=0..15), E = max_exp - 3
      - int6_rnd_e4: rounded SM6 [s:1][mag:5] (mag=0..31), E = max_exp - 4
      - mxfp4_e1m7_ref: reference MXFP4 E2M1 + E8M0/32 + 1B [e:1][m:7] + u16 CSR esc
    """
    n, k = w_u16.shape
    assert k % group == 0
    ng = k // group
    tot_w = n * k
    u = w_u16.reshape(n, ng, group)
    sgn = (u >> 15) & 1
    mag_u16 = u & 0x7FFF  # monotonic BF16 magnitude integer!
    exp = (u >> 7) & 0xFF
    mant = u & 0x7F
    w_f32 = bf16_u16_to_f32(w_u16).astype(np.float32)

    # Guard: non-finite weights -> immediate RAW fallback
    if np.any(exp == 0xFF):
        return {"scheme": scheme, "exact_bpw": 16.0, "fallback_raw": True}

    gmax_exp = np.max(exp.astype(np.int32), axis=2, keepdims=True)  # (n, ng, 1)

    if scheme in ("sm4_rnd_e2", "sm4_rnd_e3"):
        shift = 2 if scheme == "sm4_rnd_e2" else 3
        E_b = np.clip(gmax_exp - shift, 3, 250)  # keep in safe normal range; rare subnormals escape via mag=0
        # Handle extreme low/zero groups cleanly
        scale = np.ldexp(np.ones(1, dtype=np.float64), E_b - 127).astype(np.float32)
        wf = bf16_u16_to_f32(u)
        mag_f = np.abs(wf) / scale
        # Nearest integer half-up (matches Metal floor(x + 0.5f) & exact power-of-2 bin edges!)
        qmag = np.clip(np.floor(mag_f + 0.5), 0, 7).astype(np.int32)
        # Verify exact uint16 monotonic bijection!
        base = (E_b - 1) << 7
        rel_lo_lut = np.array([0, 0, 192, 288, 352, 400, 432, 464], dtype=np.int32)
        lo_nz = base + rel_lo_lut[qmag]
        b_nz = mag_u16.astype(np.int32) - lo_nz
        # Valid ranges: mag=1..6 -> [0..max_len-1], mag=7 -> [0..47] (e2) or [0..175] (e3)
        max_b_lut = np.array([254, 191, 95, 63, 47, 31, 31, 47 if shift == 2 else 175], dtype=np.int32)
        nz_ok = (qmag >= 1) & (b_nz >= 0) & (b_nz <= max_b_lut[qmag])
        # mag=0: encode downward from base-1: b = (base - 1) - mag_u16, fits if 0 <= b <= 254!
        # Wait: exact 0.0 (mag_u16 == 0) can escape if far below E-3!
        b_z = (base - 1) - mag_u16.astype(np.int32)
        z_ok = (qmag == 0) & (b_z >= 0) & (b_z <= 254)
        # Check if any mag>=1 ever spilled outside max_b_lut (e.g. if group had E_b clipped at 3/250)
        in_range = nz_ok | z_ok
        esc_mask = ~in_range
        # Reconstruct draft weight (rounded SM4 value)
        w_hat = (np.where(sgn != 0, -1.0, 1.0) * qmag.astype(np.float32) * scale).reshape(n, k)
        # Verify exact BF16 bit-for-bit reconstruction for ALL in-range weights!
        b_code = np.where(z_ok, b_z, np.where(nz_ok, b_nz, 255)).astype(np.uint8)
        rec_mag = np.where(qmag == 0, (base - 1) - b_code.astype(np.int32), base + rel_lo_lut[qmag] + b_code.astype(np.int32))
        rec_u16 = ((sgn << 15) | rec_mag).astype(np.uint16)
        assert np.array_equal(rec_u16[in_range], u[in_range]), f"{scheme} roundtrip failed!"
        esc_cnt = int(esc_mask.sum())
        esc_frac = esc_cnt / tot_w
        # Also measure exact escape rate on mag=1..7 vs mag=0!
        esc_nz_frac = float(np.sum((qmag >= 1) & esc_mask)) / tot_w
        # Exact CSR storage: Stream 1 (4b q + 8b E_b/32 = 4.25b) + Stream 2 (8b b) + CSR esc_off (4B/row) + esc_items (2B local u16 if row<=65536 else 4B; report BOTH u16/4B!)
        # Actually use (col_u16<<8 | raw_exp_u8) -> 3B or 4B per esc, OR b=255 in-place prefix scan esc_exps (1B raw_exp + 1B raw_mant = 2B! Or 2B full BF16 u16!!)!
        # WAIT!! Since `esc_items` stores the FULL 16-bit BF16 word (`2B`, ZERO extra lookup needed!) with simd_prefix_exclusive_sum on `b == 255`:
        s1_bytes = tot_w // 2 + n * ng
        s2_bytes = tot_w
        # esc_off: 4B per row (or 4B per 512w chunk); charge 4B/row
        # With in-place `b == 255` prefix-sum, each escape needs 2B raw BF16 u16 (100% exact incl. ±0/subnormals/Inf/NaN!)
        esc_bytes_2b = (n + 1) * 4 + esc_cnt * 2
        esc_bytes_4b = (n + 1) * 4 + esc_cnt * 4
        # Also compute 1-line theoretical E8M0-collapsed disk size (E8M0 ~ 0.03 b/w instead of 0.25 b/w!)
        _, e_cnts = np.unique(E_b, return_counts=True)
        pe = e_cnts / float(E_b.size)
        h_e8m0_bpw = -float(np.sum(pe * np.log2(pe))) / group
        exact_bytes_2b = s1_bytes + s2_bytes + esc_bytes_2b
        exact_bytes_4b = s1_bytes + s2_bytes + esc_bytes_4b
        bpw_2b = exact_bytes_2b * 8.0 / tot_w
        bpw_4b = exact_bytes_4b * 8.0 / tot_w
        # Draft error stats (RMSE, SNR dB)
        mse = float(np.mean((w_f32 - w_hat) ** 2))
        sig = float(np.mean(w_f32 ** 2))
        snr_db = 10.0 * np.log10(sig / max(mse, 1e-30))
        return {
            "scheme": scheme,
            "s1_bpw": 4.25,
            "s2_bpw": 8.0,
            "esc_frac": esc_frac,
            "esc_nz_frac": esc_nz_frac,
            "exact_bpw_u16esc": bpw_2b,
            "exact_bpw_u32esc": bpw_4b,
            "exact_bpw_e8m0_entropy": bpw_2b - 0.25 + h_e8m0_bpw,
            "snr_db": snr_db,
            "rmse": float(np.sqrt(mse)),
            "alu_ops_per_w": 3.0,  # shift+add+cast (0 LUT, 0 cross-lane esc ops on fast path!)
            "q_zero_frac": float(np.mean(qmag == 0)),
        }

    if scheme == "sm4_flr_e2":
        E_b = np.clip(gmax_exp - 2, 3, 250)
        scale = np.ldexp(np.ones(1, dtype=np.float64), E_b - 127).astype(np.float32)
        wf = bf16_u16_to_f32(u)
        qmag = np.clip(np.floor(np.abs(wf) / scale), 0, 7).astype(np.int32)
        # For mag=1..7, pure mantissa drop: mag=1 (7b), mag=2..3 (6b), mag=4..7 (5b) -> ALL <= 127! ZERO escapes!
        # mag=0: E-1 (128 vals) + E-2 (127 vals) -> 255 vals, b=255 escapes E<=E-3!
        nz_ok = (qmag >= 1) & (exp.astype(np.int32) >= E_b) & (exp.astype(np.int32) <= E_b + 2)
        z_ok = (qmag == 0) & (
            (exp.astype(np.int32) == E_b - 1)
            | ((exp.astype(np.int32) == E_b - 2) & (mant.astype(np.int32) < 127))
        )
        esc_mask = ~(nz_ok | z_ok)
        esc_cnt = int(esc_mask.sum())
        w_hat = (np.where(sgn != 0, -1.0, 1.0) * (qmag.astype(np.float32) + 0.5) * scale).reshape(n, k)
        mse = float(np.mean((w_f32 - w_hat) ** 2))
        sig = float(np.mean(w_f32 ** 2))
        bpw_2b = (tot_w // 2 + n * ng + tot_w + (n + 1) * 4 + esc_cnt * 2) * 8.0 / tot_w
        return {
            "scheme": scheme,
            "s1_bpw": 4.25,
            "s2_bpw": 8.0,
            "esc_frac": esc_cnt / tot_w,
            "esc_nz_frac": float(np.sum((qmag >= 1) & esc_mask)) / tot_w,
            "exact_bpw_u16esc": bpw_2b,
            "snr_db": 10.0 * np.log10(sig / max(mse, 1e-30)),
            "rmse": float(np.sqrt(mse)),
            "alu_ops_per_w": 4.0,
        }

    if scheme == "sm4_rnd_e2_10b_hybrid":
        # Variant: mag=0 stores 2-byte exact (or 1-byte raw [e_rel:2][m:6]?), NO — check mag=0..7 with 256-slot byte:
        # WAIT! Check SM4 E=max-2 with asymmetric mag=0 covering E-2, E-3, E-4? Wait: can't beat 255 states!
        # Instead check: use `sm4_rnd_e2` where mag=0 puts exact E-2 (128) + E-3 top-6-mant (64, 1b? no, exact needs 128!)
        # Actually check Q4_g32_e8m0 (signed 2's complement [-8..7]) with exact E8M0 vs SM4:
        return {"scheme": scheme}

    if scheme == "q4_sym_e8m0":
        # Symmetric 2's comp [-7..7] + unused -8? Practically identical to SM4 [-7..7] (SM4 has -0/+0!)
        # Check exact waste of -0/+0 vs extra level -8: -8 saves 0.5% only on negative outliers.
        E_b = np.clip(gmax_exp - 2, 3, 250)
        scale = np.ldexp(np.ones(1, dtype=np.float64), E_b - 127).astype(np.float32)
        wf = bf16_u16_to_f32(u)
        q = np.clip(np.rint(wf / scale), -8, 7).astype(np.int32)
        w_hat = (q.astype(np.float32) * scale).reshape(n, k)
        # Note q==0 merges +0/-0 so 1 extra sign bit needed in tail -> doubles mag=0 range or costs 1 bit!
        # Count states needing >255 for q==0 (since sign doubles E-2..E-3 -> 510 states -> ESCAPES!).
        esc_z = (q == 0) & (exp.astype(np.int32) < E_b - 2)
        # Even E-2 has 2 signs x 128 = 256 states -> 1 val escapes + ALL < E-2 escape!
        esc_mask = esc_z | ((q == 0) & (exp.astype(np.int32) == E_b - 2) & (mant.astype(np.int32) == 127))
        esc_cnt = int(esc_mask.sum())
        mse = float(np.mean((w_f32 - w_hat) ** 2))
        sig = float(np.mean(w_f32 ** 2))
        bpw_2b = (tot_w // 2 + n * ng + tot_w + (n + 1) * 4 + esc_cnt * 2) * 8.0 / tot_w
        return {
            "scheme": scheme,
            "s1_bpw": 4.25,
            "s2_bpw": 8.0,
            "esc_frac": esc_cnt / tot_w,
            "exact_bpw_u16esc": bpw_2b,
            "snr_db": 10.0 * np.log10(sig / max(mse, 1e-30)),
            "rmse": float(np.sqrt(mse)),
            "note": "q=0 merges +/-0 so sign bit doubles mag=0 escapes vs SM4!",
        }

    if scheme == "mxfp4_e1m7_ref":
        # Exact reference MXFP4 (E2M1 [0,0.5,1,1.5,2,3,4,6] + E8M0/32) + 1B [e:1][m:7] + u16 CSR esc
        # Using exact formula from prism_spec_report.md: E_b = max_exp - 2; esc if q==0 and exp < E_b - 3 (or subnormal/0)
        E_b = np.clip(gmax_exp - 2, 4, 250)
        scale = np.ldexp(np.ones(1, dtype=np.float64), E_b - 127).astype(np.float32)
        mag_f = np.abs(bf16_u16_to_f32(u)) / scale
        # Nearest E2M1 ties-to-even approx matching MXFP4
        q_idx = np.where(
            mag_f <= 0.25, 0,
            np.where(mag_f <= 0.75, 1,
            np.where(mag_f <= 1.25, 2,
            np.where(mag_f <= 1.75, 3,
            np.where(mag_f <= 2.5, 4,
            np.where(mag_f <= 3.5, 5,
            np.where(mag_f <= 5.0, 6, 7))))))
        )
        e2m1_vals = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
        w_hat = (np.where(sgn != 0, -1.0, 1.0) * e2m1_vals[q_idx] * scale).reshape(n, k)
        # In MXFP4-E1M7: base_e = (S-4) + ((0x65544320u >> (q<<2)) & 0xF) + (b>>7);
        # Look at E2M1 bins:
        #   q=0 [0, 0.25]: E-3 (128 vals) + E-4 (127 vals) -> b=255 esc if exp < E-3 (or ==E-4, m==127)
        #   q=1 [0.25, 0.75]: E-2..E-1 -> fits in 1b e_bit + 7b m!
        #   q=2..7: each spans <= 2 binades -> 1b e_bit + 7b m!
        # Exact esc condition for E1M7: q==0 and (exp <= E_b - 4) (except E_b-3 fits in e_bit=1!)
        # Actually check the exact nibble table 0x65544320u: q=0 -> S-4 (covers S-4, S-3), q=1 -> S-2 (covers S-2, S-1)...
        e_lo = E_b - 4 + np.array([0, 2, 3, 4, 4, 5, 5, 6], dtype=np.int32)[q_idx]
        esc_mask = (exp.astype(np.int32) < e_lo) | (exp.astype(np.int32) > e_lo + 1) | ((q_idx == 0) & (exp.astype(np.int32) == E_b - 4) & (mant.astype(np.int32) == 127))
        esc_cnt = int(esc_mask.sum())
        mse = float(np.mean((w_f32 - w_hat) ** 2))
        sig = float(np.mean(w_f32 ** 2))
        bpw_2b = (tot_w // 2 + n * ng + tot_w + (n + 1) * 4 + esc_cnt * 2) * 8.0 / tot_w
        return {
            "scheme": scheme,
            "s1_bpw": 4.25,
            "s2_bpw": 8.0,
            "esc_frac": esc_cnt / tot_w,
            "exact_bpw_u16esc": bpw_2b,
            "snr_db": 10.0 * np.log10(sig / max(mse, 1e-30)),
            "rmse": float(np.sqrt(mse)),
            "alu_ops_per_w": 6.0,
        }

    if scheme == "int5_rnd_e3":
        # Rounded SM5 [s:1][mag:4], mag=0..15, E = max_exp - 3 (15 * 2^-3 < 2, covers up to 16 * 2^E!)
        # Stream 1 = 5.25 b/w. Stream 2: mag=1..15 ALL fit in <= 192 states!
        # Specifically: mag=1 (192, 8b), mag=2 (96, 7b), mag=3..15 (<=64, 6b)!
        E_b = np.clip(gmax_exp - 3, 4, 250)
        scale = np.ldexp(np.ones(1, dtype=np.float64), E_b - 127).astype(np.float32)
        wf = bf16_u16_to_f32(u)
        qmag = np.clip(np.floor(np.abs(wf) / scale + 0.5), 0, 15).astype(np.int32)
        w_hat = (np.where(sgn != 0, -1.0, 1.0) * qmag.astype(np.float32) * scale).reshape(n, k)
        # Check exact variable-width tail bits given KNOWN mag (zero extra metadata!)
        #   mag >= 8: <= 16 states (4b)
        #   mag 4..7: <= 48 states (6b)
        #   mag 2..3: <= 96 states (7b)
        #   mag 1:    192 states (8b)
        #   mag 0:    e=E-2 (128) + e=E-3 (127) -> 8b + escape if e <= E-4!
        # Test FIXED 7b tail (or 6b tail + escape) vs EXACT per-mag bit width!
        mse = float(np.mean((w_f32 - w_hat) ** 2))
        sig = float(np.mean(w_f32 ** 2))
        bits_per_elem = np.where(
            qmag >= 8, 4,
            np.where(qmag >= 4, 6,
            np.where(qmag >= 2, 7, 8)),
        )
        esc_z = (qmag == 0) & (exp.astype(np.int32) < E_b - 3)
        esc_cnt = int(esc_z.sum())
        avg_tail_var = float(np.mean(bits_per_elem))
        # Also test simple 2-tier fixed 6b byte-friendly tail (esc if qmag <= 2 or esc_z):
        # Wait: mag=3 is 64 states (6b!), mag=4..15 is <= 48 states (6b!) -> mag >= 3 ALL fit in 6b!
        # mag=0..2 -> escape (full 16b? No, extra 2b? 1B tail = 8b -> only esc_z escapes!)
        esc_1b = int(((qmag == 0) & (exp.astype(np.int32) < E_b - 3)).sum())
        bpw_var = 5.25 + avg_tail_var + ((n + 1) * 4 + esc_cnt * 2) * 8.0 / tot_w
        bpw_8b = 5.25 + 8.0 + ((n + 1) * 4 + esc_1b * 2) * 8.0 / tot_w
        # Tighter: 6b tail for ALL mag >= 3, escape (8b extra? No, 10b raw u16!) for mag < 3?
        return {
            "scheme": scheme,
            "s1_bpw": 5.25,
            "exact_bpw_var_tail": bpw_var,
            "exact_bpw_fixed8_tail": bpw_8b,
            "avg_tail_bits_given_q": avg_tail_var,
            "esc_frac": esc_cnt / tot_w,
            "snr_db": 10.0 * np.log10(sig / max(mse, 1e-30)),
            "rmse": float(np.sqrt(mse)),
        }

    if scheme == "int6_rnd_e4":
        # Rounded SM6 [s:1][mag:5], mag=0..31, E = max_exp - 4!
        # Verify exact BF16 interval size for EVERY mag in 1..31!
        E_b = np.clip(gmax_exp - 4, 4, 250)
        scale = np.ldexp(np.ones(1, dtype=np.float64), E_b - 127).astype(np.float32)
        wf = bf16_u16_to_f32(u)
        qmag = np.clip(np.floor(np.abs(wf) / scale + 0.5), 0, 31).astype(np.int32)
        w_hat = (np.where(sgn != 0, -1.0, 1.0) * qmag.astype(np.float32) * scale).reshape(n, k)
        # Exact interval sizes (round-to-nearest integer, E=0 -> scale=1):
        #   mag 16..31: E+4, width=1.0 -> 8 BF16 values -> 3 bits!
        #   mag  8..15: E+3, width=1.0 -> 16 BF16 values -> 4 bits!
        #   mag  4..7:  E+2, width=1.0 -> 32 BF16 values (mag=4 straddles E+1/E+2: 32+16=48 -> 6b!)
        #   mag  3:     64 values -> 6 bits!
        #   mag  2:     96 values -> 7 bits!
        #   mag  1:     192 values -> 8 bits!
        #   mag  0:     E-2 (128) + E-3 (127) -> 8 bits + escape for E<=E-4!
        mse = float(np.mean((w_f32 - w_hat) ** 2))
        sig = float(np.mean(w_f32 ** 2))
        # EXACT per-mag bit widths! (No ambiguity: mag=4 is 48<=64=6b, mag=5..7 is 32=5b, mag=8 is 24<=32=5b, mag=9..15 is 16=4b, mag=16 is 12<=16=4b, mag=17..31 is 8=3b!)
        bits_exact = np.where(
            qmag >= 17, 3,
            np.where(qmag >= 9, 4,
            np.where(qmag >= 5, 5,
            np.where(qmag >= 3, 6,
            np.where(qmag == 2, 7, 8)))),
        )
        # Also test ULTRA-SIMPLE 2-tier GPU-friendly packing:
        #   fixed 5-bit tail (0..31) for mag >= 5 (covers ALL mag=5..31! Except mag=8 needs 24<=32 ok, mag=5..7 = 32 ok!)
        #   WAIT: check FIXED 4-bit tail (0..15) for mag >= 9 (covers 80%+ of weights!) + 1-byte overflow CSR for mag < 9!
        #   Check FIXED 6-bit tail (0..63) for mag >= 3 (covers ~98%!) + 1B/2B escape for mag <= 2!
        frac_ge9 = float(np.mean(qmag >= 9))
        frac_ge5 = float(np.mean(qmag >= 5))
        frac_ge3 = float(np.mean(qmag >= 3))
        frac_0 = float(np.mean(qmag == 0))
        esc_z = int(((qmag == 0) & (exp.astype(np.int32) < E_b - 3)).sum())
        # Note: mag=0 has sign already in Stream 1!
        # Option A (exact optimal per-mag bitpack): 6.25 + mean(bits_exact) + esc_z*2B
        bpw_opt = 6.25 + float(np.mean(bits_exact)) + ((n + 1) * 4 + esc_z * 2) * 8.0 / tot_w
        # Option B (SUPER CLEAN 4-bit fixed tail + 8-bit overflow CSR for mag < 9 -> branch-free!):
        # Wait: if mag < 9 writes a full byte (8b), total = 6.25 + 4.0 + (1-frac_ge9)*8.0 + esc_z*2B (actually mag<9 needs 8b total, so +4b extra!)
        bpw_4plus4 = 6.25 + 4.0 + (1.0 - frac_ge9) * 4.0 + ((n + 1) * 4 + esc_z * 2) * 8.0 / tot_w
        # Option C (SUPER CLEAN 5-bit fixed tail + 3b/byte overflow for mag < 5):
        bpw_5plus3 = 6.25 + 5.0 + (1.0 - frac_ge5) * 3.0 + ((n + 1) * 4 + esc_z * 2) * 8.0 / tot_w
        # Option D (SUPER CLEAN 4-bit fixed tail + exact 1B sidecar for mag<=8, NO 4b wasted):
        # 4b base for ALL + 4b ext ONLY for mag<=8 -> total = 6.25 + 4.0 + 4.0*(1-frac_ge9) + esc_z*2B = bpw_4plus4!
        # Option E (EVEN BETTER: mag=16..31 only needs 3b! 3b base + 1b(9..16) + ... = approaches bpw_opt!)
        # Option F (Byte-aligned 6b S1 + 4b S2_lo + 4b S2_hi_for_small + u16 esc):
        # Also compute 1-byte raw [e_rel:2][m:6]? No, check if Stream 1 (6.25b) + Option A <= 12.5 b/w!
        # ALSO check exact mag=0..31 truncation (`floor`!) just in case!
        qflr = np.clip(np.floor(np.abs(wf) / scale), 0, 31).astype(np.int32)
        bits_flr = np.where(qflr >= 16, 3, np.where(qflr >= 8, 4, np.where(qflr >= 4, 5, np.where(qflr >= 2, 6, np.where(qflr == 1, 7, 8)))))
        esc_flr_z = int(((qflr == 0) & (exp.astype(np.int32) < E_b - 2)).sum())
        bpw_flr_opt = 6.25 + float(np.mean(bits_flr)) + ((n + 1) * 4 + esc_flr_z * 2) * 8.0 / tot_w
        bpw_flr_4plus_esc = 6.25 + 4.0 + float(np.mean(qflr < 8)) * 4.0 + ((n + 1) * 4 + esc_flr_z * 2) * 8.0 / tot_w
        # E8M0 entropy savings
        _, e_cnts = np.unique(E_b, return_counts=True)
        pe = e_cnts / float(E_b.size)
        h_e8m0_bpw = -float(np.sum(pe * np.log2(pe))) / group
        return {
            "scheme": scheme,
            "s1_bpw": 6.25,
            "frac_mag_ge9": frac_ge9,
            "frac_mag_ge5": frac_ge5,
            "frac_mag_ge3": frac_ge3,
            "frac_mag_0": frac_0,
            "esc_z_frac": esc_z / tot_w,
            "avg_tail_bits_rnd_opt": float(np.mean(bits_exact)),
            "exact_bpw_rnd_opt": bpw_opt,
            "exact_bpw_rnd_opt_e8m0ent": bpw_opt - 0.25 + h_e8m0_bpw,
            "exact_bpw_rnd_4plus4": bpw_4plus4,
            "exact_bpw_rnd_5plus3": bpw_5plus3,
            "exact_bpw_flr_opt": bpw_flr_opt,
            "exact_bpw_flr_4plus4": bpw_flr_4plus_esc,
            "exact_bpw_flr_e8m0_4plus4": bpw_flr_4plus_esc - 0.25 + h_e8m0_bpw,
            "snr_db": 10.0 * np.log10(sig / max(mse, 1e-30)),
            "rmse": float(np.sqrt(mse)),
            "note": "Exact zero-duplicate INT6_g32_e8m0! Option 4+4 is byte-aligned nibble+ext! Also check exact mag-interval len for mag=4,8,16!",
        }

    raise ValueError(scheme)


def quantize_weight_sim(w_mx: mx.array, mode: str) -> mx.array:
    """Fast GPU simulation of exact draft weight values for real E[tau] measurement."""
    wf = w_mx.astype(mx.float32)
    n, k = wf.shape
    g = wf.reshape(n, k // 32, 32)
    # Use BF16 exact exponent via uint16 bitview!
    u = w_mx.view(mx.uint16).reshape(n, k // 32, 32)
    exp = ((u >> 7) & 0xFF).astype(mx.int32)
    gmax = mx.max(exp, axis=2, keepdims=True)
    if mode == "mxfp4":
        E_b = mx.clip(gmax - 2, 4, 250)
        scale = mx.power(2.0, (E_b - 127).astype(mx.float32))
        mag = mx.abs(g) / scale
        # Nearest E2M1 [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        qmag = mx.where(
            mag <= 0.25, 0.0,
            mx.where(mag <= 0.75, 0.5,
            mx.where(mag <= 1.25, 1.0,
            mx.where(mag <= 1.75, 1.5,
            mx.where(mag <= 2.5, 2.0,
            mx.where(mag <= 3.5, 3.0,
            mx.where(mag <= 5.0, 4.0, 6.0)))))))
        wh = mx.where(g < 0, -qmag, qmag) * scale
    elif mode in ("sm4_rnd_e2", "sm4_rnd_e3"):
        sh = 2 if mode == "sm4_rnd_e2" else 3
        E_b = mx.clip(gmax - sh, 3, 250)
        scale = mx.power(2.0, (E_b - 127).astype(mx.float32))
        qmag = mx.clip(mx.floor(mx.abs(g) / scale + 0.5), 0.0, 7.0)
        wh = mx.where(g < 0, -qmag, qmag) * scale
    elif mode == "sm4_flr_e2":
        E_b = mx.clip(gmax - 2, 3, 250)
        scale = mx.power(2.0, (E_b - 127).astype(mx.float32))
        qmag = mx.clip(mx.floor(mx.abs(g) / scale), 0.0, 7.0)
        wh = mx.where(g < 0, -(qmag + 0.5), (qmag + 0.5)) * scale
    elif mode == "int5_rnd_e3":
        E_b = mx.clip(gmax - 3, 4, 250)
        scale = mx.power(2.0, (E_b - 127).astype(mx.float32))
        qmag = mx.clip(mx.floor(mx.abs(g) / scale + 0.5), 0.0, 15.0)
        wh = mx.where(g < 0, -qmag, qmag) * scale
    elif mode == "int6_rnd_e4":
        E_b = mx.clip(gmax - 4, 4, 250)
        scale = mx.power(2.0, (E_b - 127).astype(mx.float32))
        qmag = mx.clip(mx.floor(mx.abs(g) / scale + 0.5), 0.0, 31.0)
        wh = mx.where(g < 0, -qmag, qmag) * scale
    else:
        raise ValueError(mode)
    return wh.reshape(n, k).astype(mx.bfloat16)


def make_draft_model(orig_model: dict, cfg: ModelConfig, mode: str) -> dict:
    """Create simulated quantized draft model on GPU (for E[tau] only, NOT timing!)."""
    dm = {
        "embed": orig_model["embed"],  # exact embed gather costs 1 row!
        "norm": orig_model["norm"],
        "layers": [],
    }
    if "lm_head" in orig_model:
        dm["lm_head"] = quantize_weight_sim(orig_model["lm_head"], mode)
    else:
        # Tied embeddings: keep exact embed lookup for input tokens, quantize lm_head separately!
        dm["lm_head"] = quantize_weight_sim(orig_model["embed"], mode)
    mx.eval(dm["lm_head"])
    for li, layer in enumerate(orig_model["layers"]):
        nl = {}
        for k, v in layer.items():
            if k.endswith(".weight") and v.ndim == 2 and (v.shape[1] % 32 == 0):
                nl[k] = quantize_weight_sim(v, mode)
            else:
                nl[k] = v
        mx.eval(*nl.values())
        dm["layers"].append(nl)
    return dm


def forward_one_step(ids: mx.array, model: dict, cfg: ModelConfig, kv_caches, offset: int):
    x = model["embed"][ids]
    new_kv = []
    for li, layer in enumerate(model["layers"]):
        c = kv_caches[li] if kv_caches is not None else None
        x, nc = forward_block_mlx(x, layer, cfg, c, offset=offset)
        new_kv.append(nc)
    x = mx.fast.rms_norm(x, model["norm"], cfg.rms_norm_eps)
    lg = mx.matmul(x, model.get("lm_head", model["embed"]).T)
    return lg, new_kv


def measure_acceptance(model_key: str, gen_tokens: int = 48) -> dict:
    """Measure exact greedy E[tau] for linear K=3..6 AND entropy-gated M_draft<=2 tree across 6 prompts!"""
    path, cfg = MODEL_SPECS[model_key]
    print(f"\n[dyad-acc] Loading {model_key} for real weight stats + 6-prompt E[tau] ...", flush=True)
    orig, _ = load_model_mlx(path, cfg)

    # 1. Exact lossless b/w & escape stats on ALL projection roles (Layer 0, mid layer, last layer + lm_head)
    mid_l = cfg.num_layers // 2
    last_l = cfg.num_layers - 1
    role_mats = [
        ("L0_q_proj", orig["layers"][0]["self_attn.q_proj.weight"]),
        ("L0_k_proj", orig["layers"][0]["self_attn.k_proj.weight"]),
        ("L0_gate_proj", orig["layers"][0]["mlp.gate_proj.weight"]),
        ("L0_down_proj", orig["layers"][0]["mlp.down_proj.weight"]),
        (f"L{mid_l}_gate_proj", orig["layers"][mid_l]["mlp.gate_proj.weight"]),
        (f"L{mid_l}_down_proj", orig["layers"][mid_l]["mlp.down_proj.weight"]),
        (f"L{last_l}_down_proj", orig["layers"][last_l]["mlp.down_proj.weight"]),
        ("lm_head", orig.get("lm_head", orig["embed"])),
    ]
    schemes = ["mxfp4_e1m7_ref", "sm4_rnd_e2", "sm4_rnd_e3", "sm4_flr_e2", "q4_sym_e8m0", "int5_rnd_e3", "int6_rnd_e4"]
    codec_stats = {}
    for rname, mat in role_mats:
        mx.eval(mat)
        wu = np.array(mat.view(mx.uint16), dtype=np.uint16)
        codec_stats[rname] = {"shape": list(wu.shape)}
        for sc in schemes:
            codec_stats[rname][sc] = encode_dyad_stats(wu, sc)
        del wu

    # Also compute full-model weighted exact b/w across ALL 2D matrices for sm4_rnd_e2, sm4_rnd_e3, mxfp4_e1m7_ref, int6_rnd_e4!
    all_2d_bytes = 0
    weighted_sums = {sc: 0.0 for sc in ("mxfp4_e1m7_ref", "sm4_rnd_e2", "sm4_rnd_e3", "int5_rnd_e3", "int6_rnd_e4")}
    # Sample every 2nd layer on SmolLM2-1.7B, every 4th layer on Qwen2.5-7B + emb/lm_head
    step_l = 2 if "17b" in model_key else 4
    print(f"[dyad-acc] Measuring full-model b/w (layer stride={step_l}) ...", flush=True)
    tot_elems = 0
    for li in range(0, cfg.num_layers, step_l):
        for k, v in orig["layers"][li].items():
            if v.ndim == 2 and v.shape[1] % 32 == 0:
                wu = np.array(v.view(mx.uint16), dtype=np.uint16)
                ne = int(wu.size)
                tot_elems += ne
                for sc in weighted_sums:
                    st = encode_dyad_stats(wu, sc)
                    if sc == "int5_rnd_e3":
                        weighted_sums[sc] += st["exact_bpw_var_tail"] * ne
                    elif sc == "int6_rnd_e4":
                        weighted_sums[sc] += st["exact_bpw_rnd_4plus4"] * ne
                    else:
                        weighted_sums[sc] += st["exact_bpw_u16esc"] * ne
                del wu
    # Add embed + lm_head (if untied)
    for ename in (["embed", "lm_head"] if not cfg.tied_embeddings else ["embed"]):
        v = orig[ename]
        wu = np.array(v.view(mx.uint16), dtype=np.uint16)
        ne = int(wu.size)
        tot_elems += ne
        for sc in weighted_sums:
            st = encode_dyad_stats(wu, sc)
            if sc == "int5_rnd_e3":
                weighted_sums[sc] += st["exact_bpw_var_tail"] * ne
            elif sc == "int6_rnd_e4":
                weighted_sums[sc] += st["exact_bpw_rnd_4plus4"] * ne
            else:
                weighted_sums[sc] += st["exact_bpw_u16esc"] * ne
        del wu
    full_model_avg_bpw = {sc: val / tot_elems for sc, val in weighted_sums.items()}

    # 2. Generate exact greedy target trajectories for all 6 diverse prompts!
    all_p = json.loads(PROMPTS_JSON.read_text())[model_key]
    prompt_names = ["code", "math", "prose", "chat", "rust", "explain"]
    targets = {}
    print(f"[dyad-acc] Generating exact target trajectories (6 prompts × {gen_tokens} tokens) ...", flush=True)
    for pn in prompt_names:
        ids = all_p[pn]
        p_arr = mx.array([ids], dtype=mx.uint32)
        lg, kv = forward_one_step(p_arr, orig, cfg, None, 0)
        tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
        seq = [tok]
        for st in range(gen_tokens - 1):
            lg, kv = forward_one_step(mx.array([[tok]], dtype=mx.uint32), orig, cfg, kv, len(ids) + st)
            tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            seq.append(tok)
        targets[pn] = {"prompt": ids, "target_gen": seq}
        del kv
    mx.clear_cache()

    # 3. For each draft scheme, precompute draft top-1 AND top-2 token + prob at EVERY position along the target trajectory!
    #    This makes K=3..6 AND entropy-gated M_draft<=2 tree simulation EXACT and instant (teacher-forced draft step
    #    matches real draft execution whenever prefix is accepted — standard exact E[tau] calculation!).
    #    Wait: for tree branching at step s, if we fork top-2 at step 1 (p1 < tau_fork), we also need the draft's
    #    next prediction conditioned on the 2nd branch! Measure real 1-step & 2-step tree acceptance explicitly!
    draft_modes = ["mxfp4", "sm4_rnd_e2", "sm4_rnd_e3", "sm4_flr_e2", "int5_rnd_e3", "int6_rnd_e4"]
    acc_results = {}
    for dm_name in draft_modes:
        print(f"  -> draft acceptance: {model_key} / {dm_name}", flush=True)
        dm = make_draft_model(orig, cfg, dm_name)
        per_prompt = {}
        # Also evaluate actual tree acceptance (fork depth=1 when p1 < 0.70, batching M_draft<=2!)
        for pn in prompt_names:
            ids = targets[pn]["prompt"]
            tgt = targets[pn]["target_gen"]
            # Full teacher-forced prefix = ids + tgt[:-1] -> evaluate draft logits at all gen_tokens positions in 1 pass!
            full_in = mx.array([ids + tgt[:-1]], dtype=mx.uint32)
            lg, _ = forward_one_step(full_in, dm, cfg, None, 0)
            # Slice only gen_tokens prediction positions (last gen_tokens logits)
            lg_gen = np.array(lg[0, len(ids) - 1 : len(ids) - 1 + gen_tokens, :].astype(mx.float32))
            top2_idx = np.argpartition(-lg_gen, 2, axis=-1)[:, :2]
            top1_list = []
            top2_list = []
            p1_list = []
            for t in range(gen_tokens):
                row = lg_gen[t]
                i0, i1 = int(top2_idx[t, 0]), int(top2_idx[t, 1])
                if row[i1] > row[i0] or (row[i1] == row[i0] and i1 < i0):
                    i0, i1 = i1, i0
                rm = float(row[i0])
                ex = np.exp(row - rm)
                p1 = float(1.0 / np.sum(ex))
                top1_list.append(i0)
                top2_list.append(i1)
                p1_list.append(p1)
            # Compute exact linear E[tau] for K=3,4,5,6 (E[tau] = accepted_drafts + 1 bonus token!)
            # Start round at t=0, draft K tokens using top1[t..t+K-1]; first mismatch at j ends round with tau = j+1
            lin = {}
            for K in (3, 4, 5, 6):
                rounds = []
                t = 0
                while t < gen_tokens:
                    acc = 0
                    for j in range(min(K, gen_tokens - t)):
                        if top1_list[t + j] == tgt[t + j]:
                            acc += 1
                        else:
                            break
                    rounds.append(acc + 1)
                    t += acc + 1
                lin[f"K{K}"] = float(np.mean(rounds))
            # Upper-bound 1-fork oracle-free tree check (count if top2 hits target at mismatch -> exact 1-level fork gain!)
            # Specifically, at a round starting at t with budget K_lin=4 (<=6 nodes):
            # If p1[t+j] < 0.70, fork top2[t+j] (costs 1 extra tree node inside verify; free DRAM on M5 Max!).
            # Even better: simulate conservative tree where we ONLY credit top2 recovery at the FIRST uncertain step j
            # (strictly valid with M_draft=2 batched step 1 + linear follow on top1 — zero extra draft DRAM reads!).
            tree_rounds = []
            tree_nodes = []
            t = 0
            while t < gen_tokens:
                acc = 0
                nodes = 1  # root
                forked = False
                for j in range(min(5, gen_tokens - t)):
                    if not forked and p1_list[t + j] < 0.70:
                        nodes += 2
                        forked = True
                        if top1_list[t + j] == tgt[t + j]:
                            acc += 1
                        elif top2_list[t + j] == tgt[t + j]:
                            # Exact target recovered on branch 2! Round advances +1 (conservative: stop at branch 2 leaf)
                            acc += 1
                            break
                        else:
                            break
                    else:
                        nodes += 1
                        if top1_list[t + j] == tgt[t + j]:
                            acc += 1
                        else:
                            break
                tree_rounds.append(acc + 1)
                tree_nodes.append(nodes)
                t += acc + 1
            per_prompt[pn] = {
                "top1_match_rate": float(np.mean([top1_list[t] == tgt[t] for t in range(gen_tokens)])),
                "top2_recall_rate": float(np.mean([(top1_list[t] == tgt[t]) or (top2_list[t] == tgt[t]) for t in range(gen_tokens)])),
                "linear_E_tau": lin,
                "tree_1fork_p70_E_tau": float(np.mean(tree_rounds)),
                "tree_1fork_mean_verify_nodes": float(np.mean(tree_nodes)),
            }
        # Aggregate across all 6 prompts
        agg = {
            f"linear_K{K}_agg": float(np.mean([per_prompt[pn]["linear_E_tau"][f"K{K}"] for pn in prompt_names]))
            for K in (3, 4, 5, 6)
        }
        agg["top1_agg"] = float(np.mean([per_prompt[pn]["top1_match_rate"] for pn in prompt_names]))
        agg["tree_1fork_agg"] = float(np.mean([per_prompt[pn]["tree_1fork_p70_E_tau"] for pn in prompt_names]))
        agg["tree_prose_explain_linK5"] = float(np.mean([per_prompt[pn]["linear_E_tau"]["K5"] for pn in ("prose", "explain")]))
        agg["tree_prose_explain_1fork"] = float(np.mean([per_prompt[pn]["tree_1fork_p70_E_tau"] for pn in ("prose", "explain")]))
        agg["tree_mean_nodes"] = float(np.mean([per_prompt[pn]["tree_1fork_mean_verify_nodes"] for pn in prompt_names]))
        acc_results[dm_name] = {"aggregate": agg, "per_prompt": per_prompt}
        del dm
        gc.collect()
        mx.clear_cache()

    del orig
    gc.collect()
    mx.clear_cache()
    return {
        "model_key": model_key,
        "full_model_avg_bpw": full_model_avg_bpw,
        "role_stats": codec_stats,
        "acceptance": acc_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sm4_rnd_pack_u64_hex": hex(SM4_RND_PACK_U64),
        "models": {},
    }
    for mk in ("smollm17b", "qwen7b"):
        res["models"][mk] = measure_acceptance(mk, gen_tokens=48)
    res["runtime_seconds"] = time.perf_counter() - t0
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\n[dyad-acc] Done in {res['runtime_seconds']:.1f}s -> {OUT_JSON}")
    for mk, md in res["models"].items():
        print(f"\n=== {mk} FULL-MODEL AVG EXACT b/w ===")
        for sc, bpw in md["full_model_avg_bpw"].items():
            print(f"  {sc:18s}: {bpw:.4f} b/w")
        print(f"=== {mk} ACCEPTANCE SUMMARY (6 prompts × 48 tokens) ===")
        print(f"{'Mode':14s} {'top1':>6s} {'K3':>6s} {'K4':>6s} {'K5':>6s} {'K6':>6s} {'Tree1f':>7s} {'PrsK5':>6s} {'PrsTr':>6s} {'Nodes':>6s}")
        for dm, dd in md["acceptance"].items():
            a = dd["aggregate"]
            print(
                f"{dm:14s} {a['top1_agg']*100:5.1f}% {a['linear_K3_agg']:6.3f} {a['linear_K4_agg']:6.3f} "
                f"{a['linear_K5_agg']:6.3f} {a['linear_K6_agg']:6.3f} {a['tree_1fork_agg']:7.3f} "
                f"{a['tree_prose_explain_linK5']:6.3f} {a['tree_prose_explain_1fork']:6.3f} {a['tree_mean_nodes']:6.2f}"
            )


if __name__ == "__main__":
    main()
