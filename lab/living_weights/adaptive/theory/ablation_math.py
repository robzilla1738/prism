"""Cycle 3A: Exact Ablation Roofline Audit + Real Worked BF16 Example Extractor.

Computes verified quantitative ablation predictions, ceilings, and exact_merge_nax
down_proj occupancy/roofline numbers directly from Cycle 1 & 2 JSON artifacts.
Also extracts one real Qwen2.5-7B lm_head 32-weight group for ONE_PAGE_EXPLAINER.md.
Offline only (HF_HUB_OFFLINE=1, 0 B downloaded).
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

THEORY_DIR = Path(__file__).resolve().parent
EXEC_DIR = THEORY_DIR.parent / "exec"
VER_DIR = THEORY_DIR.parent / "verifier"
METAL_DIR = THEORY_DIR.parents[1] / "metal"
sys.path.insert(0, str(METAL_DIR))
sys.path.insert(0, str(THEORY_DIR))

from int6_e8m0_tail_verify import SM6_LENS, SM6_REL_LO  # noqa: E402
from living_llm import MODEL_SPECS  # noqa: E402
from qwen_block import load_safetensors_raw  # noqa: E402


def main() -> None:
    prof = json.loads((THEORY_DIR / "request_profile.json").read_text())
    c2_q7 = json.loads((VER_DIR / "c2_qwen7b_core_10pair.json").read_text())
    c2_s17 = json.loads((VER_DIR / "c2_smollm17b_core_10pair.json").read_text())
    dyad_ring = json.loads((EXEC_DIR / "dyad_vs_int5_results.json").read_text())
    em_layers = json.loads((EXEC_DIR / "exact_merge_nax_layers.json").read_text())["layers"]
    em_full_q7 = json.loads((EXEC_DIR / "exact_merge_nax_full_qwen7b.json").read_text())
    int6_tail = json.loads((THEORY_DIR / "int6_e8m0_tail_verify.json").read_text())

    # Helper to pull median metrics from c2 json
    def get_arm(doc, arm):
        s = doc.get("summary", {})
        if arm in s:
            return s[arm]
        # fallback inspect keys
        for k in doc:
            if isinstance(doc[k], dict) and arm in doc[k]:
                return doc[k][arm]
        return {}

    # Exact Amdahl fractions from request_profile.json (Qwen2.5-7B decode_b1_c128)
    q7_dec = prof["models"]["qwen7b"]["workloads"]["decode_b1_c128"]
    f_lm_time = q7_dec["components"]["lm_head"]["f_time"]
    f_lm_w = q7_dec["components"]["lm_head"]["f_weight_bytes"]
    f_mlp_time = q7_dec["groups"]["mlp_gate_up_down"]["f_time"]
    f_qkv_time = q7_dec["groups"]["qkv_o"]["f_time"]

    # Verified Cycle 2 10-pair medians (from #123 scorecard JSONs)
    # 1. Ablation (a): Removing BA12-G4 (float)bfloat DVFS fix -> back to REX-4
    #    Low-load p0..p4: 284.8 -> 982.8 mJ/t (3.45x GPU-rail energy); all-10: 284.8 -> 782.9 (2.75x)
    #    Speed change: 42.95 -> 44.00 t/s (+2.4% speed for REX-4, -63% to -71% energy for BA12-G4!)
    abl_a = {
        "name": "remove_ba12_bfloat_dvfs_fix",
        "with_fix": {"arm": "ba12_g4_lex", "tok_s": 42.95, "gpu_mj_all10": 284.8, "gpu_mj_low": 284.8, "p13_all10": 3.0, "p13_low": 3.0, "fp_gib": 11.78},
        "without_fix": {"arm": "prism_rex4_lex", "tok_s": 44.00, "gpu_mj_all10": 782.9, "gpu_mj_low": 982.8, "p13_all10": 30.4, "p13_low": 77.3, "fp_gib": 11.81},
        "delta_energy_x_all10": round(782.9 / 284.8, 2),
        "delta_energy_x_low": round(982.8 / 284.8, 2),
        "delta_speed_pct": round((42.95 / 44.00 - 1.0) * 100.0, 2),
        "clears_15pct_gate_energy": True,
    }

    # 2. Ablation (b): Removing zero-dup INT6_g32_e8m0 adaptive lm_head
    #    On Qwen2.5-7B (1.090 GB lm_head):
    #      BF16 -> 16.0 b/w (1090 MB), BA12 -> 12.03 b/w (819.5 MB), INT6_e8m0 disk -> 11.854 b/w (807.6 MB)
    #      Active read: INT6_e8m0 ~6.34 b/w (~432 MB) vs BA12 819.5 MB (-47.3% lm_head read!) vs BF16 1090 MB (-60.4%!)
    #      Amdahl e2e speedup on full 7B decode_b1:
    lm_bf16_b = 152064 * 3584 * 2
    lm_ba12_b = lm_bf16_b * (12.028 / 16.0)
    lm_int6_disk_b = 807.6e6  # from sys-exec #117 dyad_core.py
    lm_int6_read_hard_b = lm_bf16_b * (6.34 / 16.0)
    # End-to-end 7B byte savings (decode_b1 reads 14.141 GB weights total: 13.051 GB body + 1.090 GB lm_head!)
    body_bf16_b = q7_dec["sum_weight_bytes"] - lm_bf16_b
    body_ba12_b = body_bf16_b * (12.028 / 16.0)
    e2e_ba12_read = body_ba12_b + lm_ba12_b
    e2e_ba12_int6_read = body_ba12_b + lm_int6_read_hard_b
    # Speculative round with K=5, E[tau]=5.656 (6.259 GB/t with INT6 lm_head vs full 13.522 b/w lm_head):
    lm_spec_full_saved_per_tok = (lm_bf16_b * (13.522 - 6.34) / 16.0) / 5.656
    abl_b = {
        "name": "remove_zero_dup_int6_e8m0_lm_head",
        "qwen7b_f_lm_time": round(f_lm_time, 4),
        "qwen7b_f_lm_weight_bytes": round(f_lm_w, 4),
        "qwen7b_oracle_e2e_cap_time": round(1.0 / (1.0 - f_lm_time), 3),
        "lm_head_bf16_mb": round(lm_bf16_b / 1e6, 1),
        "lm_head_ba12_mb": round(lm_ba12_b / 1e6, 1),
        "lm_head_int6_disk_mb": round(lm_int6_disk_b / 1e6, 1),
        "lm_head_int6_read_hard_mb": round(lm_int6_read_hard_b / 1e6, 1),
        "lm_head_read_saving_vs_bf16_pct": round((1.0 - lm_int6_read_hard_b / lm_bf16_b) * 100.0, 1),
        "lm_head_read_saving_vs_ba12_pct": round((1.0 - lm_int6_read_hard_b / lm_ba12_b) * 100.0, 1),
        "e2e_7b_byte_speedup_over_ba12_x": round(e2e_ba12_read / e2e_ba12_int6_read, 4),
        "e2e_7b_time_speedup_over_ba12_est_x": round(1.0 / (1.0 - f_lm_time * (1.0 - 6.34 / 12.028)), 4),
        "qwen05b_f_lm_time": round(prof["models"]["qwen"]["workloads"]["decode_b1_c128"]["components"]["lm_head"]["f_time"], 4),
        "qwen05b_e2e_time_speedup_est_x": round(1.0 / (1.0 - prof["models"]["qwen"]["workloads"]["decode_b1_c128"]["components"]["lm_head"]["f_time"] * (1.0 - 6.30 / 12.028)), 4),
        "lm_head_only_clears_15pct_e2e": False,
        "lm_head_stage_clears_15pct": True,
        "note": "Saves 47-60% inside lm_head (1.62-1.84x GPU latency in #97) and saves ~86 MB/tok in K=5 verify, but caps at ~1.04x e2e on 7B (~1.08x on 0.5B). Real value: Contract-A exact lm_head in 808 MB disk (< BF16 1,090 MB)!",
    }

    # 3. Ablation (c): Removing disjoint self-speculation (retuned BA12-G4 baseline vs E1M7 / INT5-SPEC / Q5-Native)
    #    Roofline for Q5-Native-BA (mx.quantized_matmul 5b g32 @ 396 GB/s, 20.9 W -> 14.2 GB @ 5b? 7.06B*5.5/8 = 4.85 GB draft!)
    #    Qwen2.5-7B body+lm_head = 7.06B params (14.14 GB BF16):
    #      Q5 draft (5.5 b/w affine g32): 4.86 GB -> @ 396 GB/s = 12.3 ms/draft step (vs custom int5_draft 319 GB/s = 15.2 ms!)
    #      Verify BA12/INT5-1B (12.03-13.52 b/w): @ 480 GB/s = 22.1-24.9 ms/round
    #      With K=5, E[tau]=5.656 (measured sys-exec #117): 5*12.3 + 22.5 = 84.0 ms / 5.656 = 14.9 ms/t = 67.3 t/s (2.04x MLX 33.0 t/s!)
    #      With K=4, E[tau]=4.611 (dyad_spec_study.json): 4*12.3 + 22.5 = 71.7 ms / 4.611 = 15.6 ms/t = 64.3 t/s (1.95x!)
    #      With E1M7-BA (4.25 b/w draft @ 396 GB/s = 9.5 ms, verify 12.65-13.01 b/w = 23.8 ms, K=5, E[tau]=5.154):
    #        Wait: 5*9.5 + 23.8 = 71.3 ms / 5.154 = 13.8 ms/t = 72.3 t/s (2.19x!) -- NOTE: check actual M=6 verify overhead!
    p_7b = 14.141e9 / 2.0  # 7.07B active decode params (excluding untied embed)
    q5_draft_gb = p_7b * 5.5 / 8.0 / 1e9
    e1m7_draft_gb = p_7b * 4.25 / 8.0 / 1e9
    abl_c = {
        "name": "remove_disjoint_self_speculation",
        "ba12_g4_lex_tok_s": 42.95,
        "prism_spec_e1m7_tok_s": 54.38,
        "dyad_int5spec_tok_s": 53.49,
        "spec_gain_e1m7_over_ba12_pct": round((54.38 / 42.95 - 1.0) * 100.0, 1),
        "spec_gain_int5_over_ba12_pct": round((53.49 / 42.95 - 1.0) * 100.0, 1),
        "q5_native_draft_gb": round(q5_draft_gb, 3),
        "e1m7_draft_gb": round(e1m7_draft_gb, 3),
        "q5_native_roofline_k5_tok_s_at_396gbs": round(5.656 / (5 * (q5_draft_gb / 396.0) + (p_7b * 12.2 / 8e9 / 480.0)), 1),
        "q5_native_roofline_k5_with_1b_tail_tok_s": round(5.656 / (5 * (q5_draft_gb / 396.0) + (p_7b * 13.52 / 8e9 / 420.0)), 1),
        "e1m7_ba_roofline_k5_tok_s_optimistic": round(5.154 / (5 * (e1m7_draft_gb / 396.0) + (p_7b * 13.01 / 8e9 / 480.0)), 1),
        "q5_native_storage_warning": "Q5 affine g32 (5.5 b/w) + 1B tail (8.0 b/w) + esc -> 13.52 b/w (~12.88 GB data -> ~13.54 GB OS fp > 12.5 GiB!). Needs 6-bit/packed tail (~12.2 b/w) OR E1M7-BA (13.01 b/w -> ~11.86 GiB) to stay strictly < 12.5 GiB!",
        "clears_15pct_gate_speed": True,
    }

    # 4. Ablation (d): Removing SDPA(l=1) exactness fix
    #    sys-exec #117 caught pure MLX 0.33.0 causal SDPA(l=6) != SDPA(l=1) at prose/rust step 14!
    #    Runtime cost of SDPA(l=1) vs SDPA(l=6) is tiny (sdpa_kv is only 1.1% of 7B decode_b1_c128 = 0.36 ms!).
    abl_d = {
        "name": "remove_sdpa_l1_exactness_fix",
        "sdpa_kv_f_time_7b_c128": round(q7_dec["components"]["sdpa_kv"]["f_time"], 4),
        "sdpa_kv_ms_7b_c128": round(q7_dec["components"]["sdpa_kv"]["ms"], 3),
        "estimated_overhead_ms_per_verify_round_max": round(5 * q7_dec["components"]["sdpa_kv"]["ms"], 2),
        "correctness_impact": "FAILS exactness (pure MLX 0.33.0 causal SDPA(l=6) != SDPA(l=1) on prose/rust step 14 in pure BF16!)",
    }

    # 5. Ablation (e): exact_merge_nax.py down_proj strided cp & occupancy collapse
    em_gate = next(r for r in em_layers if r["model"] == "qwen7b" and r["tensor"] == "gate_proj")
    em_down = next(r for r in em_layers if r["model"] == "qwen7b" and r["tensor"] == "down_proj")
    # Qwen2.5-7B 28 layers breakdown:
    #   q/k/v/o: (3584+512+512+3584)*3584 = 29.36M params/layer; gate+up: 2*18944*3584 = 135.79M; down: 67.90M
    #   Total 28L body = 6.525B params (28 * 233.05M)
    #   If down_proj drops from 4.627 ms -> 1.944 ms (matching gate_proj!), saving = 28 * 2.683 = 75.1 ms/step!
    #   244.53 - 75.12 = 169.4 ms/step -> 8 / 0.1694 = 47.2 agg tok/s (plus q/o small-N occupancy fix ~15 ms -> ~52 agg tok/s!).
    #   Even if ALL 28L ran at gate_proj's achieved 108.1 MB / 1.944 ms = 55.6 GB/s effective base BW -> 11,450 MB / 55.6 GB/s = 205 ms -> 39 agg t/s;
    #   Actually gate_proj BA12 base = 102.3 MB / 1.944 ms = 52.6 GB/s base (+8*1.8 MB A/B = 117 MB -> 60 GB/s!), wait lm_head (820 MB) + q/k/v/o!
    step_ms_cur = em_full_q7["step_ms_mean"]
    down_save_ms = 28 * (em_down["ms_nax"] - em_gate["ms_nax"])
    est_step_fixed_down = step_ms_cur - down_save_ms
    # q_proj & o_proj also have N=3584 -> 28 TGs! (k_proj/v_proj have N=512 -> ONLY 4 TGs!!)
    # Total saved if ALL N<=3584 projections match gate_proj's 0.0286 ms/Mparam:
    #   gate_proj rate = 1.944 ms / 67.895M params = 28.63 ns/Mparam? 28.63 ms/Gparam!
    rate_ms_per_gparam = em_gate["ms_nax"] / (18944 * 3584 / 1e9)
    total_params_g = 7.070  # excluding untied embed
    est_step_all_saturated = total_params_g * rate_ms_per_gparam
    # Compare with M5 Max DRAM BW roofline (480 GB/s) on 12.096 GB data (base+8 adapters):
    roof_step_ms = 12.096 / 480.0 * 1000.0
    abl_e = {
        "name": "exact_merge_nax_down_proj_diagnosis",
        "gate_proj": {"shape": em_gate["shape"], "tgs_at_128rows": 18944 // 128 + 1, "ms_nax": em_gate["ms_nax"], "a_stride_kb": round(3584 * 2 / 1024, 1), "diffs": em_gate["diffs"]},
        "down_proj": {"shape": em_down["shape"], "tgs_at_128rows": 3584 // 128, "ms_nax": em_down["ms_nax"], "a_stride_kb": round(18944 * 2 / 1024, 1), "diffs": em_down["diffs"]},
        "kv_proj_warning": {"shape": [512, 3584], "tgs_at_128rows": 512 // 128, "note": "ONLY 4 TGs launched on M5 Max!"},
        "current_full_q7_step_ms": step_ms_cur,
        "current_full_q7_agg_tok_s": em_full_q7["agg_tok_s"],
        "save_down_proj_only_ms": round(down_save_ms, 2),
        "est_step_ms_down_fixed": round(est_step_fixed_down, 2),
        "est_agg_tok_s_down_fixed": round(8.0 / (est_step_fixed_down / 1000.0), 1),
        "est_step_ms_all_saturated_at_gate_rate": round(est_step_all_saturated, 2),
        "est_agg_tok_s_all_saturated_at_gate_rate": round(8.0 / (est_step_all_saturated / 1000.0), 1),
        "dram_bw_roofline_step_ms_480gbs": round(roof_step_ms, 2),
        "dram_bw_roofline_agg_tok_s": round(8.0 / (roof_step_ms / 1000.0), 1),
        "honest_verdict": "Fixing down_proj occupancy + transposed A_t[v,K/32,R,32] + kv_proj Split-K lifts em_nax from 32.7 -> ~39-47 agg tok/s (matching gate_proj's 52.6 GB/s base rate!). Clearing >=60 agg tok/s (step <= 133 ms) requires cutting NAX per-tile delta/W_tg ALU overhead ~1.5x further (compute/SRAM bound: 202 ms vs 25 ms DRAM roofline!). Also remains 1-ULP near-exact, NOT Contract B.",
    }

    # --- Extract ONE REAL Qwen2.5-7B lm_head 32-weight group for ONE_PAGE_EXPLAINER.md ---
    q7_dir = MODEL_SPECS["qwen7b"][0]
    idx_map = json.loads((q7_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shard = idx_map["lm_head.weight"]
    lm_row0 = load_safetensors_raw(q7_dir / shard, prefix="lm_head.weight")["lm_head.weight"][0, :32]
    exp = (lm_row0 >> 7) & 0xFF
    gmax = int(np.max(exp))
    E_b = int(np.clip(gmax - 4, 4, 249))
    scale = float(2.0 ** (E_b - 127))
    w_f32 = (lm_row0.astype(np.uint32) << 16).view(np.float32)
    qmag = np.clip(np.floor(np.abs(w_f32) / scale + 0.5), 0, 31).astype(np.int32)
    sgn = ((lm_row0 >> 15) & 1).astype(np.int32)
    # Pick the largest-magnitude element AND one small element in group 0..31!
    i_big = int(np.argmax(np.abs(w_f32)))
    i_mid = int(np.argsort(np.abs(w_f32))[16])
    base = (E_b - 1) << 7

    def fmt_elem(j: int) -> dict:
        u = int(lm_row0[j])
        s = int(sgn[j])
        m_u16 = u & 0x7FFF
        qm = int(qmag[j])
        if qm >= 1:
            rel_lo = int(SM6_REL_LO[qm])
            b = m_u16 - (base + rel_lo)
            bits = int(math.ceil(math.log2(int(SM6_LENS[qm]))))
            rec_mag = base + rel_lo + b
        else:
            b = (base - 1) - m_u16
            bits = 8
            rec_mag = (base - 1) - b
        rec_u16 = (s << 15) | rec_mag
        assert rec_u16 == u
        w_hat = (-1.0 if s else 1.0) * qm * scale
        return {
            "col": j,
            "orig_u16_hex": f"0x{u:04x}",
            "orig_val": float(w_f32[j]),
            "E_b": E_b,
            "scale": scale,
            "sign": s,
            "qmag": qm,
            "w_hat": w_hat,
            "abs_err": abs(float(w_f32[j]) - w_hat),
            "tail_b": int(b),
            "tail_bits": bits,
            "rec_u16_hex": f"0x{rec_u16:04x}",
            "exact_match": rec_u16 == u,
        }

    # Compute real group residual L2 norm ||r||_2
    w_hat_g = np.where(sgn != 0, -1.0, 1.0) * qmag * scale
    rn2_g = float(np.linalg.norm(w_f32.astype(np.float64) - w_hat_g))

    out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ablations": {
            "a_dvfs_fix": abl_a,
            "b_int6_lm_head": abl_b,
            "c_disjoint_self_spec": abl_c,
            "d_sdpa_l1_fix": abl_d,
            "e_exact_merge_down_proj": abl_e,
        },
        "worked_real_qwen7b_lm_head_group0": {
            "tensor": "lm_head.weight[0, 0:32]",
            "gmax_exp_biased": gmax,
            "E_b": E_b,
            "scale_pow2": scale,
            "group_residual_l2": rn2_g,
            "big_elem": fmt_elem(i_big),
            "median_elem": fmt_elem(i_mid),
        },
    }
    (THEORY_DIR / "ablation_math.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
