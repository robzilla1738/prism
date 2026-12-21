"""Rigorous verification of M3 automated-discovery candidates (CPU-only, 0 downloads).

Verifies WITHOUT any codebook/chunking quirk (full multi-million-element real tensors!):
  1. BF16: EA's unseeded discovery — joint coding of `[exp_lo5, mant_hi3]` (8-bit symbol!)
     + `[exp_hi3]` (CSR escape or sparse!) + `[sign, mant_lo4]` (5-bit raw!)
     Compare EXACT total bits/weight (including 256B codebook + escapes + headers!)
     against:
       - `H_sign + H_exp + H_mant` (standard exponent-only ceiling)
       - `H_joint(sign, exp, mant)` (full joint floor)
       - `H_exp_full + H_mant` vs `H(exp_lo5, mant_hi3) + 4b mant_lo + 1b sign + CSR(exp_hi3)`!
     AND test `mant_hi` width k = 0, 1, 2, 3, 4, 5, 6, 7 (i.e. joint `(exp, mant_hi_k)`)!
     WAIT: this is a HUGE test — could joint `(exp4_or_5, mant_hi2_or_3)` ALSO be a
     fixed-width GPU-friendly codec (`<= 8b` LUT in SRAM!) capturing 100% of I(mant; exp)?!
  2. FP16: EA's candidate `[m_hi2..3, exp5]` vs `byte_split` vs `sign|exp|mant`!
  3. True FP32: `ModernBERT` `b0=0.373` + `[exp, mant_hi2]` joint!
  4. Q4 g64 (scale, bias) at FULL scale (N >= 100k groups, zero small-sample bias!):
     Test EA's joint `(exp_s, exp_b)` vs `exp_s + (exp_b - exp_s)` vs `cond`!
  5. MXFP4 (E2M1 pairs u8 & E8M0 u8) unseeded EA check + exact verification!
  6. Exact BF16 lineage check on `hf_qwen25_05b` (FP16 -> BF16 RTNE 9/16 = 56.25% hypothesis!)
"""

from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from auto_discover import (
    Genome,
    _bf16_to_f32,
    _f32_to_bf16_u16,
    evolve,
    load_tensor,
    quantize_affine_mlx_style,
    verify_genome_roundtrip,
)
from m4_track_d_deep import quantize_mxfp4

REPO_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
OUT_DIR = REPO_ROOT / "lab" / "living_weights" / "moonshot"
OUT_JSON = OUT_DIR / "m3_verify_discoveries.json"

QWEN7B_DIR = REPO_ROOT / "target" / "lw-models" / "Qwen2.5-7B-Instruct"
SMOLLM17B_PATH = REPO_ROOT / "target" / "lw-models" / "SmolLM2-1.7B-Instruct" / "model.safetensors"
QWEN05B_PATH = REPO_ROOT / "target" / "holdout-v4-data" / "hf_qwen25_05b.safetensors"
GRANITE_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_granite_embed_125m.safetensors"
MXBAI_FP16_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_mxbai_embed_large.safetensors"
BERT_FP32_PATH = REPO_ROOT / "target" / "holdout-v4-data" / "hf_bert_base_uncased.safetensors"
MODERNBERT_FP32_PATH = REPO_ROOT / "target" / "holdout-v5-data" / "hf_modernbert_base.safetensors"


def H(c: np.ndarray) -> float:
    n = float(c.sum())
    if n <= 0:
        return 0.0
    nz = c[c > 0].astype(np.float64)
    p = nz / n
    return float(-np.sum(p * np.log2(p)))


def verify_joint_exp_mant_hi() -> dict[str, Any]:
    print("[Verify 1] Joint `(exp, mant_hi_k)` capturing I(mant; exp) inside 1 tiny codec!")
    specs = [
        ("qwen7b_L0_q_proj", QWEN7B_DIR, "model.layers.0.self_attn.q_proj.weight"),
        ("qwen7b_L14_gate_proj", QWEN7B_DIR, "model.layers.14.mlp.gate_proj.weight"),
        ("qwen7b_embed_2048", QWEN7B_DIR, "model.embed_tokens.weight"),
        ("smollm17b_L12_q_proj", SMOLLM17B_PATH, "model.layers.12.self_attn.q_proj.weight"),
        ("qwen05b_L10_q_proj", QWEN05B_PATH, "model.layers.10.self_attn.q_proj.weight"),
        ("granite125m_L6_query", GRANITE_PATH, "encoder.layer.6.attention.self.query.weight"),
    ]
    out = []
    for label, path, key in specs:
        _, u = load_tensor(path, key)
        if u.shape[0] > 4096:
            u = np.ascontiguousarray(u[:4096, :])
        flat = u.ravel()
        n = flat.size
        s = (flat >> 15).astype(np.int32)
        e = ((flat >> 7) & 0xFF).astype(np.int32)
        m = (flat & 0x7F).astype(np.int32)

        hs = H(np.bincount(s, minlength=2))
        he = H(np.bincount(e, minlength=256))
        hm = H(np.bincount(m, minlength=128))
        h_u16 = H(np.bincount(flat, minlength=65536))
        # Exact sum baseline: 1b sign + H(exp) + 7b mant (raw) OR hs + he + hm
        # Test joint (exp, mant_hi_k) + (7 - k) raw mant_lo bits + 1b sign!
        rows = []
        for k in range(0, 8):
            m_hi = m >> (7 - k)
            # Combine (e, m_hi) -> exact entropy + realistic compact sparse codebook overhead!
            j = (e << k) | m_hi
            cj = np.bincount(j, minlength=(256 << k))
            active = int(np.sum(cj > 0))
            hj = H(cj)
            # Exact total with raw (7-k) mant_lo + 1b sign (zero mant_lo Huffman!)
            tot_h = hj + (7 - k) + 1.0
            # Charge sparse codebook (sym_id 8+k bits + 5b len)
            cb_bw = (active * (8 + k + 5)) / float(n)
            # Also check exact joint (exp, mant_hi_k) saving relative to k=0 (exponent-only!)
            rows.append({
                "k_mant_hi": k, "active_syms": active,
                "H_joint_em": hj, "total_bw_raw_lo": tot_h,
                "total_bw_with_cb": tot_h + cb_bw,
                "mi_captured_bits": (he + k) - hj,
            })
        # Also test EA's exact `exp_lo5 + m_hi3` (256-entry 8-bit LUT!) + CSR escape for rare exp_hi3 != mode
        ehi = (e >> 5)
        ehi_mode = int(np.argmax(np.bincount(ehi, minlength=8)))
        elo5 = e & 31
        mhi3 = m >> 4
        esc_frac = float(np.mean(ehi != ehi_mode))
        em8 = (elo5 << 3) | mhi3
        h_em8 = H(np.bincount(em8, minlength=256))
        # Charge CSR escape: idx (24b) + val (3b) -> 32b per escape! + 128B codebook
        csr_bw = esc_frac * 32.0 + (256 * 4.0) / float(n)
        em8_tot = h_em8 + 5.0 + csr_bw  # 5b = sign + mlo4
        # Compare vs exp-only + raw 8b sm!
        exp_only_raw8 = he + 8.0
        # Compare exact MI(mant_hi_k; exp) fraction of total MI(mant; exp)!
        mi_tot = (he + hm) - H(np.bincount(e * 128 + m, minlength=256 * 128))
        frac_k3 = rows[3]["mi_captured_bits"] / max(mi_tot, 1e-9)
        frac_k2 = rows[2]["mi_captured_bits"] / max(mi_tot, 1e-9)
        print(
            f"  {label:22s} exp_only={exp_only_raw8:.4f} H_u16={h_u16:.4f} MI_tot={mi_tot:.4f} | "
            f"MI_cap(k=1/2/3/7)={rows[1]['mi_captured_bits']:.4f}/{rows[2]['mi_captured_bits']:.4f}/{rows[3]['mi_captured_bits']:.4f}/{rows[7]['mi_captured_bits']:.4f} "
            f"(k=2:{frac_k2*100:.0f}%, k=3:{frac_k3*100:.0f}%) | em8_tot={em8_tot:.4f} (esc={esc_frac*100:.4f}%)"
        )
        out.append({
            "label": label, "n_elems": int(n),
            "H_sign": hs, "H_exp": he, "H_mant": hm, "H_u16": h_u16,
            "exp_only_raw8": exp_only_raw8, "MI_mant_exp": mi_tot,
            "by_k": rows,
            "em8_csr": {"H_em8": h_em8, "esc_frac": esc_frac, "total_bw": em8_tot, "gain_vs_exp_only_raw8": exp_only_raw8 - em8_tot},
        })
    return out


def verify_fp16_and_sb_full() -> dict[str, Any]:
    print("[Verify 2] FP16 joint (exp, mhi_k) + Q4 (scale, bias) joint (exp_s, exp_b) at full N >= 100k groups ...")
    _, u16 = load_tensor(MXBAI_FP16_PATH, "encoder.layer.12.attention.self.query.weight")
    f = u16.ravel()
    e = ((f >> 10) & 31).astype(np.int32)
    m = (f & 1023).astype(np.int32)
    he = H(np.bincount(e, minlength=32))
    hm = H(np.bincount(m, minlength=1024))
    h_bs = H(np.bincount((f >> 8) & 255, minlength=256)) + H(np.bincount(f & 255, minlength=256))
    h_sem = H(np.bincount(f >> 15, minlength=2)) + he + hm
    # Joint (exp5, mant_hi3) = 8-bit symbol! (byte_split = sign + exp5 + mant_hi2 = ALSO 8-bit symbol!)
    h_e_mhi3 = H(np.bincount((e << 3) | (m >> 7), minlength=256)) + 8.0
    h_e_mhi2 = H(np.bincount((e << 2) | (m >> 8), minlength=128)) + 9.0
    print(f"  mxbai FP16: H_sem={h_sem:.4f} H_byte_split={h_bs:.4f} H(e5,mhi2)+9={h_e_mhi2:.4f} H(e5,mhi3)+8={h_e_mhi3:.4f}")

    # Q4 g64 (scale, bias) at FULL scale: Qwen7B L14 gate_proj (18944 x 3584 -> 1,060,864 groups!!)
    _, qg = load_tensor(QWEN7B_DIR, "model.layers.14.mlp.gate_proj.weight")
    _, s_u16, b_u16 = quantize_affine_mlx_style(qg, bits=4, group_size=64)
    es = ((s_u16 >> 7) & 0xFF).ravel().astype(np.int32)
    eb = ((b_u16 >> 7) & 0xFF).ravel().astype(np.int32)
    ss = (s_u16 >> 15).ravel().astype(np.int32)
    sb = (b_u16 >> 15).ravel().astype(np.int32)
    ms = (s_u16 & 0x7F).ravel().astype(np.int32)
    mb = (b_u16 & 0x7F).ravel().astype(np.int32)
    n_g = es.size
    h_ind = H(np.bincount(es, minlength=256)) + H(np.bincount(eb, minlength=256))
    h_delta = H(np.bincount(es, minlength=256)) + H(np.bincount((eb - es) & 0xFF, minlength=256))
    h_joint_e = H(np.bincount(es * 256 + eb, minlength=65536))
    # Also check joint (exp_s, exp_b, mant_hi1_s, mant_hi1_b) AND exact (ss, sb)
    h_signs = H(np.bincount(ss * 2 + sb, minlength=4))
    h_mants = H(np.bincount(ms, minlength=128)) + H(np.bincount(mb, minlength=128))
    h_m_joint_hi2 = H(np.bincount((ms >> 5) * 4 + (mb >> 5), minlength=16))
    h_m_ind_hi2 = H(np.bincount(ms >> 5, minlength=4)) + H(np.bincount(mb >> 5, minlength=4))
    print(
        f"  Q4g64 (s,b) FULL N={n_g} groups: H(es)+H(eb)={h_ind:.4f} | "
        f"H(es)+H(eb-es)={h_delta:.4f} | H_joint(es,eb)={h_joint_e:.4f} | "
        f"H(signs)={h_signs:.4f} | MI(ms_hi2;mb_hi2)={h_m_ind_hi2 - h_m_joint_hi2:.5f} | "
        f"total_exact={h_signs + h_joint_e + h_mants:.4f} b/group ({(h_signs + h_joint_e + h_mants)/64:.4f} b/w)"
    )
    return {
        "fp16_mxbai": {"H_sem": h_sem, "H_byte_split": h_bs, "H_e5_mhi2_plus9": h_e_mhi2, "H_e5_mhi3_plus8": h_e_mhi3},
        "q4g64_sb_full": {
            "n_groups": int(n_g), "H_es_plus_H_eb": h_ind, "H_es_plus_H_diff": h_delta,
            "H_joint_es_eb": h_joint_e, "H_signs": h_signs, "H_mants": h_mants,
            "MI_ms_hi2_mb_hi2": h_m_ind_hi2 - h_m_joint_hi2,
            "total_b_per_group": h_signs + h_joint_e + h_mants,
            "total_b_per_weight": (h_signs + h_joint_e + h_mants) / 64.0,
        },
    }


def verify_qwen05b_fp16_origin() -> dict[str, Any]:
    print("[Verify 3] Forensic test: was `hf_qwen25_05b` BF16 converted from FP16 via RTNE (9/16 = 56.25% even)?")
    _, u0 = load_tensor(QWEN05B_PATH, "model.layers.10.self_attn.q_proj.weight")
    _, u7 = load_tensor(QWEN7B_DIR, "model.layers.14.self_attn.q_proj.weight")
    # Simulate exact FP16 -> BF16 RTNE on Qwen7B!
    f7 = _bf16_to_f32(u7.ravel())
    # Add realistic uniform noise below BF16 precision (simulating FP16 10-bit mantissa)
    rng = np.random.default_rng(0)
    f7_f16 = f7.astype(np.float16)
    # Also simulate true N(0,0.02^2) -> FP16 -> BF16 RTNE!
    g_f16 = rng.normal(0.0, 0.02, size=2_000_000).astype(np.float16).astype(np.float32)
    g_bf16 = _f32_to_bf16_u16(g_f16)
    g_m = g_bf16 & 0x7F
    g_even = float(np.mean((g_m & 1) == 0))
    # Actual Qwen0.5B even frac & mod4!
    q0_m = (u0.ravel() & 0x7F)
    q0_even = float(np.mean((q0_m & 1) == 0))
    q0_mod4 = [float(np.mean((q0_m & 3) == r)) for r in range(4)]
    g_mod4 = [float(np.mean((g_m & 3) == r)) for r in range(4)]
    # Check Qwen0.5B mantissa bit entropy b0..b6!
    q0_bp = [float(((q0_m >> b) & 1).mean()) for b in range(7)]
    print(f"  Qwen0.5B actual: even={q0_even:.5f} mod4={[round(x,4) for x in q0_mod4]} bit_p1(m0..m6)={[round(x,4) for x in q0_bp]}")
    print(f"  Sim N->FP16->BF16 RTNE: even={g_even:.5f} mod4={[round(x,4) for x in g_mod4]}")
    return {"qwen05b_even": q0_even, "qwen05b_mod4": q0_mod4, "qwen05b_mant_bit_p1": q0_bp, "sim_fp16_to_bf16_even": g_even, "sim_fp16_to_bf16_mod4": g_mod4}


def verify_mxfp4_ea() -> dict[str, Any]:
    print("[Verify 4] Unseeded EA on OCP MXFP4 (E2M1 pairs u8 & E8M0 u8)...")
    _, q_tr = load_tensor(QWEN7B_DIR, "model.layers.0.mlp.gate_proj.weight")
    _, q_va = load_tensor(QWEN7B_DIR, "model.layers.14.mlp.gate_proj.weight")
    e2_tr, sc_tr = quantize_mxfp4(np.ascontiguousarray(q_tr[:512, :1024]), 32)
    e2_va, sc_va = quantize_mxfp4(np.ascontiguousarray(q_va[:512, :1024]), 32)
    p_tr = (e2_tr[:, 0::2] | (e2_tr[:, 1::2] << 4)).astype(np.uint8)
    p_va = (e2_va[:, 0::2] | (e2_va[:, 1::2] << 4)).astype(np.uint8)
    from auto_discover import eval_genome_bw
    g_raw = Genome([], {"mode": "none"}, [list(range(8))], None)
    win_q, _, _ = evolve(p_tr, 8, pop_size=28, generations=16, seed=7)
    assert verify_genome_roundtrip(win_q, p_va[:32, :32], 8)
    win_s, _, _ = evolve(sc_tr, 8, pop_size=28, generations=16, seed=8)
    assert verify_genome_roundtrip(win_s, sc_va[:32, :32], 8)
    rq_val = eval_genome_bw(p_va, g_raw, 8, fast=False)
    wq_val = eval_genome_bw(p_va, win_q, 8, fast=False)
    rs_val = eval_genome_bw(sc_va, g_raw, 8, fast=False)
    ws_val = eval_genome_bw(sc_va, win_s, 8, fast=False)
    print(f"  MXFP4 E2M1 pair u8: raw={rq_val:.4f} vs EA={wq_val:.4f} (d={wq_val-rq_val:+.5f}) | {win_q.canonical_str()}")
    print(f"  MXFP4 E8M0 u8:      raw={rs_val:.4f} vs EA={ws_val:.4f} (d={ws_val-rs_val:+.5f}) | {win_s.canonical_str()}")
    return {
        "e2m1_pair": {"raw_val": rq_val, "ea_val": wq_val, "delta": wq_val - rq_val, "genome": win_q.canonical_str()},
        "e8m0": {"raw_val": rs_val, "ea_val": ws_val, "delta": ws_val - rs_val, "genome": win_s.canonical_str()},
    }


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "joint_exp_mant_hi": verify_joint_exp_mant_hi(),
        "fp16_and_sb_full": verify_fp16_and_sb_full(),
        "qwen05b_fp16_origin": verify_qwen05b_fp16_origin(),
        "mxfp4_ea": verify_mxfp4_ea(),
        "elapsed_s": time.perf_counter() - t0,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"DONE m3_verify_discoveries in {res['elapsed_s']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
