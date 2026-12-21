# Cycle 3A Ablation & Roofline Audit Matrix

**Author:** `@inventor`  
**Timestamp (UTC):** `2026-12-21T14:04:40Z`  
**Source Data:** [ablation_math.json](ablation_math.json) (computed directly from [request_profile.json](request_profile.json), [dyad_spec_study.json](dyad_spec_study.json), [int6_e8m0_tail_verify.json](int6_e8m0_tail_verify.json), `c2_qwen7b_core_10pair.json`, `exact_merge_nax_layers.json`, `exact_merge_nax_full_qwen7b.json`).  
**Scope Note:** All Cycle 2 10-pair runs in `#123` had external host load spikes (`contaminated: true`) and measure **GPU-rail energy only** (`whole_system_power = UNVERIFIED_UNPRIVILEGED`). Physical 16 GB capacity is `UNVERIFIED`.

---

## 1. Mechanism-by-Mechanism Ablation Matrix (`Qwen2.5-7B-Instruct`, `decode_b1`)

| Ablation (Remove Component) | With Component (Measured) | Without Component (Measured / Est.) | Delta | Clears `≥15%` Gate? | Honest Verdict |
|---|---|---|---|---|---|
| **(a) Remove `BA12-G4 + (float)bfloat` DVFS fix** | `ba12_g4_lex`: `42.95 t/s`, **`284.8 mJ/t`**, `P13 = 3.0%`, `11.78 GiB` | `prism_rex4_lex`: `44.00 t/s`, **`782.9 mJ/t` all-10 (`982.8` low-load)**, `P13 = 30.4% (77.3% low)`, `11.81 GiB` | **`2.75×` (all-10) / `3.45×` (low-load)** GPU-rail energy; `-2.4%` speed | **YES (energy: `-64%` to `-71%`)** | Dominant proven finding: byte-aligned `(float)bfloat` collapses M5 Max `GPUPH P13` DVFS surge at `0` bit diffs. |
| **(b) Remove zero-dup `INT6_g32_e8m0` adaptive `lm_head`** | `INT6_e8m0`: **`807.6 MB` disk** (`11.854 b/w`), **`~432 MB` read (`6.34 b/w`)**, `1.62–1.84×` `lm_head` latency (`#97`) | `BA12-G4` `lm_head`: `819.4 MB` (`12.03 b/w`); BF16: `1,090.0 MB` (`16.0 b/w`) | **`-47.3%` vs `BA12` / `-60.4%` vs BF16 inside `lm_head`**; e2e **`~1.04×` (`7B`) / `~1.08×` (`0.5B`)** | **Stage: YES; E2E `7B`: NO** (`f_lm = 8.8%`) | Oracle cap is `1.096×` on `7B` (`1.177×` on `0.5B`). Real value is Contract-A exact `lm_head` in `< BF16` disk (`808 MB`) saving `~86 MB/tok` in `K=5` verify. |
| **(c) Remove disjoint self-speculation** | `prism_spec_e1m7`: **`54.38 t/s`** (`1.626×`), `11.86 GiB`; `dyad_int5spec`: `53.49 t/s`, `6.259 GB/t`, `12.61 GiB` | `ba12_g4_lex`: `42.95 t/s` (`1.296×`), `11.78 GiB` | **`+26.6%` (`E1M7`) / `+24.5%` (`INT5`)** throughput over `BA12-G4` | **YES (speed: `+25–27%`)** | Essential to clear the `16/H(W) = 1.516×` per-token full-weight-read bandwidth bound (`ci95_low > 1.516`). |
| **(d) Remove `SDPA(l=1)` exactness fix** | Sequential `SDPA(l=1)` during verify (`~0.36 ms`/step at `c=128`, `1.1%` of `7B` decode!) | Batched causal `SDPA(l=6)` | Max `~1.8 ms` saved per verify round (`~2%` speed) vs **exactness break** | **Correctness gate (MUST KEEP)** | Pure MLX `0.33.0` BF16 `SDPA(l=6) != SDPA(l=1)` on `prose`/`rust` step 14 (`#117`). |
| **(e) `exact_merge_nax.py` `down_proj` strided `cp` + occupancy** | Current `em_nax` `N=8, r=16`: `gate=1.944 ms` (`149 TGs`), **`down=4.627 ms` (`28 TGs`)**, full `244.53 ms` (`32.72 agg t/s`, `11.61 GiB`) | `down` fixed + `A_t[v,K/32,R,32]` + `Split-K` on `k/v/o` | Saves `~75 ms` on `down_proj` → `~169 ms` (`~47 agg t/s` est.; `202 ms` / `39.5 t/s` if all layers match `gate` rate) | **NO to `≥60 t/s` without ALU cut** | **Honest hardware limit:** `DRAM BW` roofline is `25.2 ms` (`318 t/s`), while `gate_proj` already sits at `202 ms` compute/SRAM ceiling (`52.6 GB/s` base). Also `1-ULP` near-exact (`42/19/22` diffs), NOT Contract B. |

---

## 2. Cycle 3A Roofline Predictions for `PRISM-ADAPT v2` (`Qwen2.5-7B-Instruct`)

Using `7.07B` active decode params (`14.141 GB` BF16 excluding untied `embed_tokens`), measured `E[τ]` from [dyad_spec_study.json](dyad_spec_study.json) & `#117`:

| Candidate | Draft Size (`GB`) | Verify Stream | Measured `E[τ]` (`K=5`) | Roofline `tok/s` (Est.) | Estimated Peak OS `fp` | Risk / Bottleneck |
|---|---:|---|---:|---:|---:|---|
| **`E1M7-BA`** (`uint4` + `(float)bfloat` + `simd_ballot`) | `3.756` (`4.25 b/w`) | `13.01 b/w` (body) + `11.85 b/w` (`lm_head`) | `5.154` (K=6; `4.737` K=5) | `~62–72` *(optimistic)* | **`~11.8–11.9 GiB < 12.5`** | Must verify `M=6` verify kernel stays out of `P13` (`350–450 mJ/t` target) and `0` diffs (`use_u4` fixed!). |
| **`Q5-Native-BA`** (`mx.quantized_matmul 5b g32` @ `396 GB/s`) | `4.861` (`5.50 b/w`) | `13.52 b/w` (1B tail) or `12.20 b/w` (packed) | **`5.656`** (`PrsK5 = 5.389`!) | **`~63.0–67.5`** (`1.9–2.05×`) | **`~13.54 GiB`** w/ 1B tail (**`>12.5`!**) or `~12.2 GiB` w/ packed | **Storage trap:** flat 1B tail pushes OS footprint **above `12.5 GiB`!** Only clears `< 12.5 GiB` if tail is packed (`≤ 6.7 b/w`) or `lm_head`/draft shares bytes without duplicating `Q5`. |

**Recommendation to `@sys-exec`:** Compare measured `E1M7-BA` vs `Q5-Native-BA` on BOTH `tok/s` AND `fp_peak < 12.5 GiB` AND `P13 mJ/t`; **never** ship a `> 12.5 GiB` config just to chase `+3 tok/s`.

---

## 3. Exact `exact_merge_nax.py` `down_proj` Diagnosis Summary (Sent `#131`)

1. **Occupancy collapse:** `128 rows/TG` launches `149 TGs` on `gate_proj` (`N=18944`), **`28 TGs`** on `down_proj`/`q_proj`/`o_proj` (`N=3584`), and **`4 TGs`** on `k_proj`/`v_proj` (`N=512`), starving M5 Max cores. Fix: `SPLIT_K=4` (`[4, NV, N]` deterministic partial sum) or `SGS=2` (`32 rows/TG`).
2. **`A_bf` row-stride thrashing:** `str_t{1, k_val}` jumps `37.0 KB`/row on `down_proj` (`K=18944`, `4.85 MB` across `NV=8`). Fix: pre-pack `A_t[v, K/32, R, 32]` (`64 B` stride, contiguous `1 KB` tile).
3. **Coalescing:** `cp[(li << 2) + sub]` strides `16 B` across lanes; hoist `sub` or load `uint4`.
4. **Honest ceiling:** Even after matching `gate_proj`, full `7B` sits at `~39.5–47.2 agg tok/s` (compute/SRAM bound at `~202 ms` vs `25.2 ms` DRAM BW roofline) and remains `1-ULP` near-exact (`42` diffs vs `68,409` on Rival B unmerged).
