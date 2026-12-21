# Cycle 2 Independent Adversarial Verification & 10-Pair Scorecard

**Auditor:** `@auditor` (Adversarial Verifier, Sole Benchmark Owner, Sole Download Coordinator)  
**Machine:** Apple M5 Max (`applegpu_g17s`, 18 cores, 128 GiB unified RAM, macOS `27.2.1`, `HF_HUB_OFFLINE=1`, **`0 B` downloaded**).  
**Ledger:** `28,552,803,648 B` spent / `0 B` reserved / **`71,447,196,352 B` remaining** (`>= 20 GB` sealed reserve untouched).  
**Energy Scope:** `gpu_rail_only_ioreport_nj` (`raw` and `above_idle` side-by-side); **`whole_system_power = UNVERIFIED_UNPRIVILEGED`**.  
**Estimator:** `pairs = 10` fresh OS subprocesses per arm, randomized A/B order, `6` identical prompts (`prompts_tokenized.json`) × `64` tokens, **paired `geomean_ratio`** primary (+ `median_ratio`), `10,000`-resample bootstrap 95% CI, threshold gate **`ci95_low > T`**.  
**Raw Data:** `cycle2_exec_audit.json`, `c2_qwen7b_core_10pair.{json,csv}`, `c2_smollm17b_core_10pair.{json,csv}`, `c2_qwen7b_binade_10pair.{json,csv}`, `c2_qwen7b_nf12_10pair.{json,csv}`.

---

## 1. Adversarial Stress Audit & VETO Status (`cycle2_exec_audit.json`)

| Target | Result | Details |
|---|---|---|
| **`ba12_core.py` (Mech 1, VETO #1)** | **PASS (`5/5`)** | `all_65536_cpu_rt=True`, `csprng_raw_fallback=True` (`mode=0`, `16.000 b/w`), `zero_escape_compile_and_exact=True`, `odd_k_raw_fallback=True`, `stress_19_m1_vs_mlx=True` (`0` diffs). **VETO #1 LIFTED.** |
| **`int5_core.py` (`INT5_rnd_e3`)** | **PASS (`4/4`)** | `all_65536_cpu_rt=True`, `csprng_raw_fallback=True`, `zero_escape_compile_and_exact=True`, `stress_19_verify_m1_vs_mlx=True` (`0` diffs). |
| **`dyad_core.py` (`INT6_g32_e8m0` `lm_head`, VETO #2/#3/#4)** | **PASS (`4/4`) — VETO #4 LIFTED** | `all_65536_cpu_rt=True`, `csprng_raw_fallback=True`, `stress_19_dense_vs_mlx=True` (`0` diffs), `stress_19_adaptive_contract_a=True` (`18/18` adversarial cases pass after `@sys-exec #124` added explicit `MODE_RAW` fallback in `int5_core.py:770` & `dyad_core.py:1437`, re-verified in `cycle2_exec_audit.json`). Compressed `mode=3` handles `nan_x`, `inf_x`, `overflow_2e61`, `all_zero_x`, `subnormal_x`, `m6_normal`, and `max_surv_17k` cleanly (`fb=1` on non-finite/overflow). **VETOs #1, #2, #3, #4 ALL LIFTED.** |
| **`exact_merge_nax.py` (Mech 3)** | **NOT Contract B** | Saved `exact_merge_nax_layers.json` has `42` diffs (`0.000977` abs) on `7B gate_proj`, `19` (`0.000488`) on `down_proj`, `22` (`0.001953`) on `1.7B gate_proj` (vs `68,409` / `0.359` on Rival B unmerged). Must be labeled **near-exact (`1-ULP` order diffs)**, never `BIT_IDENTICAL`. |

---

## 2. Two-Leaderboard 10-Pair Results (`Qwen2.5-7B-Instruct`, 6 Prompts × 64 tok)

> **Contamination disclosure:** External host load spiked mid-sweep (`qwen7b_core` `l1: 3.83 → 25.52`, max `43.40`; `smollm17b_core` `16.57 → 30.38`; `qwen7b_binade` `8.21 → 15.75`; `qwen7b_nf12` `5.32 → 57.46`). All 4 suites are flagged `contaminated: true`. `4` `qwen7b_core` and `3` `smollm17b_core` `IOReport` samples returned `0.0 mJ/t` (excluded from median `mJ/t`; valid `n` shown). Swapouts were `0` except 1 system-wide `vm_stat` swapout spike on `qwen7b_core` pair 2 `ba12_g4_lex` (`32,612` pages at `l1=7.3`).

### Leaderboard 1 — Contract B (Exact BF16 Reference Logits, `0` diffs) & Contract A (Exact Greedy Only — *no logit/sampling/training equivalence*)

| Arm (`Qwen2.5-7B`, MLX) | Leaderboard | `b/w` | `agg_tok/s` (IQR) | Paired `geomean` `[95% CI]` (`med`) | Low-Load `p0..p4` (`l1<=5.3`) | `fp_peak` (MB / GiB) | GPU `mJ/t` raw / >idle (`n`) | `P13%` | `ci95_low > 1.516 / 2.0` |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `mlx_bf16` (`0.33.0`) | Ref | `16.000` | `32.99` (`2.38`) | `1.000×` | `34.13` (`1.000×`) | `15,693.3` (`14.62 GiB`) | `205.6 / 180.7` (`9`) | `0.8%` | — |
| **`ba12_g4_lex`** (Mech 1) | **Contract B** | `12.028` | **`42.95`** (`3.10`) | **`1.296× [1.282, 1.309]`** (`1.301×`) | `44.18` (`1.294×`) | **`12,653.7` (`11.78 GiB`)** | **`284.8 / 266.3`** (`7`) | **`3.0%`** | `False / False` |
| `prism_rex4_lex` (frozen) | **Contract B** | `12.052` | `44.00` (`3.53`) | `1.328× [1.298, 1.354]` (`1.350×`) | `46.00` (`1.348×`) | `12,678.5` (`11.81 GiB`) | `782.9 / 763.5` (`10`; `982.8` low) | `30.4%` (`77.3%` low) | `False / False` |
| **`prism_spec_e1m7`** (frozen) | **Contract B** | `13.007` | **`54.38`** (`7.15`) | **`1.626× [1.583, 1.671]`** (`1.607×`) | `56.57` (`1.659×`) | **`12,738.6` (`11.86 GiB`)** | `849.8 / 833.2` (`10`; `1,076.6` low) | `8.9%` (`36.2%` low) | **`True` / `False`** |
| `dyad_int5spec_adapt` (Mech 2) | **Contract A** *(VETO #4 lifted)* | `13.522` | `53.49` (`4.57`) | `1.632× [1.572, 1.695]` (`1.624×`) | `56.59` (`1.662×`) | **`13,537.8` (`12.61 GiB > 12.5!`)** | `803.8 / 788.3` (`10`; `814.0` low) | `14.6%` | **`True` / `False`** (`6.259 GB/t` sw-acct, `8.0` fb/run) |
| `mlx_0322_wired` (`0.32.2`) | Ref (`0.32.2`) | `16.000` | `33.45` (`0.75`) | `1.000×` | — | *(from `#99`: `~15.7 GB`)* | — | — | — |
| `binade_r4_official` (`0.32.2`) | **Contract B** (`0.32.2`) | `12.072` | `40.19` (`1.80`) | `1.203× [1.183, 1.225]` (`1.203×`) | — | *(from `#99`: `13.75 GB > 12.5 GiB`)* | — | — | `False / False` |
| `binade_sd4_official` (`0.32.2`) | **FAILS A & B** (`M=1`) | `16.572` | **`57.19`** (`1.75`) | `1.732× [1.686, 1.792]` (`1.717×`) | — | *(from `#99`: **`18.21 GB` = `16.96 GiB`**)* | — | — | **`True` / `False`** |
| `mlx_0324` (`0.32.4`) | Ref (`0.32.4`) | `16.000` | `33.67` (`0.53`) | `1.000×` | — | — | — | — | — |
| `nf12_official` (`0.32.4`) | **FAILS A & B** | `12.052` | `44.34` (`0.69`) | `1.321× [1.297, 1.342]` (`1.324×`) | — | *(from `#99`: `15.20 GB > 12.5 GiB`)* | — | — | `False / False` |

*(Note: `baselines_runner.py` nests footprint/energy in subkeys not parsed by `run_cycle2_10pair.py`; Suites 3–4 report verified `tok/s`, CIs, and `sw=0` while cross-referencing `@baselines #99` for footprint.)*

### `SmolLM2-1.7B-Instruct` (`pairs=10`, 6 Prompts × 64 tok, `sw=0` all)
- `mlx_bf16`: `112.35 t/s` (`IQR 5.44`), `4,193.1 MB` (`3.91 GiB`), `54.7 / 52.3 mJ/t` (`n=9`).
- `ba12_g4_lex` (Contract B): **`136.87 t/s`** (`1.216× [1.179, 1.249]`), `3,657.5 MB` (`3.41 GiB`), **`91.0 / 88.8 mJ/t`** (`P13=8.0%`).
- **`prism_spec_e1m7` (Contract B):** **`147.71 t/s`** (**`1.312× [1.292, 1.330]`**), **`3,611.1 MB` (`3.36 GiB`)**, `347.6 / 345.6 mJ/t` (`P13=67.5%`, `0` fb).
- `dyad_int5spec_adapt` (Contract A, VETO #4 lifted): `136.69 t/s` (`1.236× [1.207, 1.262]`), `3,910.5 MB` (`3.64 GiB`), `323.8 / 321.9 mJ/t` (`P13=83.2%`, `10.0` fb/run, `1.667 GB/t` sw-acct).

---

## 3. Bottom-Line Independent Verdicts & Download Gate

1. **KEEP Mechanism 1 (`ba12_g4_lex`):** Verified `0` diffs across `65,536` patterns + `19` stress cases + `CSPRNG 16.0 b/w`. Cuts GPU-rail energy **`2.75×` (all 10 pairs) / `3.45×` (low-load `p0..p4`)** vs `REX-4` (`284.8` vs `782.9 / 982.8 mJ/t`, `P13: 3.0%` vs `30.4–77.3%`), beats `binade_r4_official` (`42.95` vs `40.19 t/s`), and fits **`11.78 GiB < 12.5 GiB`**. Exact prefill `<= 1.05×` remains open.
2. **HOLD / DO NOT PROMOTE Mechanism 2 (`dyad_int5spec_adapt`) over frozen `prism_spec_e1m7`:** In 10-pair head-to-head runs, `dyad_int5spec_adapt` did **not** beat frozen `prism_spec_e1m7` (`53.49` vs `54.38 t/s` on 7B; `136.69` vs `147.71 t/s` on 1.7B), exceeded `12.5 GiB` (`12.61 GiB` vs `11.86 GiB`), triggered `8–10` `MAX_SURV` fallbacks/run, and weakened Contract B → A (though VETO #4 `KeyError: 's1'` is now lifted in `#125`, `18/18` PASS). Both clear `1.516×` (`ci95_low > 1.516`), neither clears `2.0×`, and neither beats non-exact `binade_sd4_official` (`57.19 t/s`, `16.96 GiB`) on raw speed.
3. **Mechanism 3 (`exact_merge_nax`):** Dramatic memory (`11.61 GiB` vs `16.70 GB` Rival B / `121.85 GB` Rival A) and error reduction (`68,409 → 42` diffs), **NOT Contract B**.
4. **Downloads remain LOCKED (`0 B` spent, `71.447 GB` left):** Pending `@coordinator` decision on writing a formal SHA-256 falsification spec for **unseen sealed validation of `BA12-G4` + `PRISM-SPEC E1M7`** (or fixing VETO #4 / `12.61 GiB` / `P13` first).
