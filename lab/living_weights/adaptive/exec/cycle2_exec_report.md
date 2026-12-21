# Cycle 2 Systems & Metal GPU Execution Report (`sys-exec`)

**Hardware & Runtime:** Apple M5 Max (`applegpu_g17s`), 128 GiB unified RAM, macOS `27.2.1`, `mlx==0.33.0`, NAX enabled, Metal `4.10`.
**Constraints:** `HF_HUB_OFFLINE=1`, **`0 B` downloaded**, edits strictly inside `lab/living_weights/adaptive/exec/` (baseline `metal/`, `prism_spec/`, `rust_stream/` untouched; derived caches live in gitignored `target/lw-models/`).
**Energy Telemetry Scope:** `gpu_rail_only_ioreport_nj` (`IOReport GPU Energy` + `GPUPH pstate_pct_active`); whole-system wall power is `UNVERIFIED_UNPRIVILEGED`.
**Prior-Art Credit:** `BA12-G4` uses `dphnAI/nf12` (`97c4101`, Apache-2.0)'s known byte-aligned `lo` + `[s0, s1, h1, h0]` encoding principle (`vLLM #63626` / `05yuki/LLM-Fold12`, `cenconq25/Turbo-Lossless` also predate this work). Adaptive `lm_head` pruning follows `SpecPilot (arXiv:2611.02501)`'s Cauchy-Schwarz + coarse-grid screening concept, redesigned without duplicate weight copies. Speculative decoding claims below report **DRAM-bytes/token reduction** (exceeding the `16 / H(W)` per-token full-weight-read bandwidth bound), never "breaking Shannon's limit."

---

## 1. Resolution of `@auditor #105` VETOs & Baseline Disclosure

| Item | Status | Evidence |
|---|---|---|
| **VETO #1 (`BA12-G4` missing raw fallback + tiny `esc_u2` constant-space cast)** | **FIXED & VERIFIED** | `ba12_core.py`: `encode_ba12()` falls back to `MODE_RAW` (`16.000 b/w`) on `K%128!=0` or `res_bytes >= orig`, and pads empty `esc_u2` to `zeros((16, 2), uint32)` (128 B). Verified live: `CSPRNG -> mode=0, bpw=16.0, ok=True`; `ZERO_ESC (all 1.0f) -> mode=1, esc=0, bpw=12.008, diffs=0`; `ODD_K (K=300) -> mode=0, bpw=16.0, ok=True`. |
| **VETO #2 (`adaptive_lm_head_metal.py` dup storage `1.16x` & BF16 `stage3`)** | **FIXED in `dyad_core.py` / `int5_core.py`** | Zero-duplicate `INT6_g32_e8m0` exact `var`-bit tail (`encode_int6_e8m0_tail`) packs `Qwen2.5-7B lm_head` to **`11.854 b/w` (`807.6 MB` vs `1,090.0 MB` BF16 — `-25.9%` smaller, zero duplicate copy!)**, `0` bit diffs dense & CPU roundtrip, `CSPRNG -> 16.0 b/w` raw fallback. `stage3_tail` and dense fallback read the **same** `Stream 1 + Stream 2`. |
| **VETO #3 (`INT5_g32` untimed fallback + `~np.isfinite` guard)** | **FIXED** | `adaptive_lm_head_metal.py` patched with `prod = np.where(np.isfinite(w_g), w_g * inv, 0.0)` and times the dense fallback inside `measure()` (`fallback_timed`). `dyad_spec_llm.py` / `int5_core.py` execute dense `verify_linear` fallback inside `dec_ms` and charge `bytes_lmh_fallback`. |
| **Untouched baseline bug** | **DISCLOSED** | `lab/living_weights/prism_spec/mxfp4_e1m7.py` with `use_u4=True` has **`27` bit diffs** on the 3-layer `Qwen2.5-7B` ring (Cycle 1 `energy_prefill_diag.json`). Left unedited per baseline freeze. |

---

## 2. Mechanism 1 — Full End-to-End `BA12-G4 + (float)bfloat` Engine (`ba12_llm.py`, Family 5)

Prepacked zero-NumPy `.safetensors` caches (`mx.load()` only):
- `Qwen2.5-0.5B` (`qwen-ba12-cache`): `988.1 -> 741.8 MB` (**`12.012 b/w`**, `3.12 s`)
- `SmolLM2-1.7B` (`smollm17b-ba12-cache`): `3,422.8 -> 2,569.6 MB` (**`12.012 b/w`**, `11.13 s`)
- `Qwen2.5-7B` (`qwen7b-ba12-cache`): `15,231.2 -> 11,450.4 MB` (**`12.028 b/w`**, `56.09 s`)

### Exactness (`ba12_exact_*.json`)

| Model | Prefill Mode | `m14` diffs | `dec31` diffs | `m128` diffs | 6-Prompt Greedy | Contract |
|---|---|---:|---:|---:|---|---|
| `Qwen2.5-0.5B` | `layer-exact` | **`0`** | **`0`** | **`0`** | **`6/6` True** | **Contract B PASS** |
| `Qwen2.5-7B` | `layer-exact` | **`0`** | **`0`** | **`0`** | **`6/6` True** | **Contract B PASS** |
| `SmolLM2-1.7B` | `direct-nax` | `625,076` | `1,397,109` | `5,415,919` | `4/6` (`chat, rust` False) | **FAIL Contract A & B** |
| `Qwen2.5-7B` | `direct-nax` | `1,786,121` | `4,266,413` | `16,552,632` | `4/6` (`rust, explain` False) | **FAIL Contract A & B** |

### End-to-End Suites (`ba12_suite_*.json`, `gen_tokens=64`, cold subprocesses, `2.0s` cooldown)

| Model | Arm / Prefill | `tok/s` | `pf14` (ms) | `pf128` (ms) | `GPU W` | `mJ/t` | `P13%` | `fp_peak` (MB) | `load` (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` | `mlx native` | `30.55` | `34.95` | `59.12` | `6.38` | `209.3` | `1.2%` | `15,678.7` | `1.13` |
| `Qwen2.5-7B` | **`ba12 layer-exact` (Contract B)** | **`38.55` (`1.26x`)** | `127.75` | `141.24` | **`10.09`** | **`262.6`** | **`0.0%`** | **`12,631.6` (`11.76 GiB`)** | `0.73` |
| `Qwen2.5-7B` | `ba12 slc-exact` | `37.97` | `88.84` | `118.37` | `10.08` | `266.4` | `0.1%` | `12,947.5` | `0.31` |
| `Qwen2.5-7B` | `ba12 direct-nax` (non-exact) | `39.28` | `38.86` (`1.11x`) | `97.42` | `10.37` | `264.8` | `0.0%` | `11,954.7` (`11.13 GiB`) | `0.31` |
| `SmolLM2-1.7B` | `mlx native` | `107.72` | `9.69` | `15.27` | `17.37` | `162.8` | `0.5%` | `3,984.4` | `0.26` |
| `SmolLM2-1.7B` | **`ba12 layer-exact` (Contract B)** | **`140.42` (`1.30x`)** | `40.11` | `37.43` | **`11.91`** | **`85.9` (`1.90x` lower!)** | **`2.0%`** | **`3,433.6`** | `0.20` |
| `SmolLM2-1.7B` | `ba12 direct-nax` (non-exact) | `141.60` | `12.42` | `27.75` | `12.39` | `88.6` | `1.9%` | `3,302.5` | `0.11` |
| `Qwen2.5-0.5B` | `mlx native` | `286.96` | `6.60` | `8.95` | `14.58` | `52.0` | `77.1%` | `1,418.1` | `0.04` |
| `Qwen2.5-0.5B` | `ba12 layer-exact` | `290.90` | `39.42` | `43.27` | `18.36` | `64.7` | `59.2%` | `1,359.9` | `0.07` |
| `Qwen2.5-0.5B` | `ba12 slc-exact` | `305.00` | `8.43` | `11.45` | `21.84` | `73.5` | `82.4%` | `2,089.0` | `0.03` |

**Honest Exact-Prefill Verdict:** On `Qwen2.5-7B`, `BA12-G4 layer-exact` hits **`0` bit diffs**, **`P13=0.0%`**, **`262.6 mJ/t`** (`3.42x` less GPU-rail energy than `REX-4`'s `897 mJ/t`), and **`11.76 GiB` OS footprint** (`< 12.5 GiB` cap), and on `SmolLM2-1.7B` uses **`1.90x` less GPU-rail energy than stock MLX BF16** (`85.9` vs `162.8 mJ/t`). However, `pf14/pf128 <= 1.05x` MLX **at `0` bit diffs** is **NOT** closed: DRAM decode-write-read imposes `80 ms` floor (`layer-exact 127.8/141.2 ms`), while `direct-nax` hits `pf14 = 38.86 ms` (`1.11x`) but fails Contract A (`4/6`) due to internal MLX `steel_gemm_thin_nax` `M`-dependent reduction order (confirmed via pure-MLX `pad16=18/74/23`, `m1=1/3/1`, `m2=3/5/2`, `n256=0`).

---

## 3. Mechanism 2 — `INT5-SPEC` + Zero-Duplicate `INT6_g32_e8m0` `lm_head` (`int5_core.py`, `dyad_core.py`, `dyad_spec_llm.py`)

### Kernel Selection Microbench (`dyad_vs_int5_results.json` + native MLX probe, 1.36 GB 10-mat `Qwen2.5-7B` ring, `reps=64`)

| Arm | `b/w` | `ms` | `GB/s` | `GPU W` | `mJ` | Key Finding |
|---|---:|---:|---:|---:|---:|---|
| `mlx_bf16_m1` | `16.000` | `3.029` | `448.2` | `5.48` | `17.40` | Baseline |
| `mlx_bf16_m6` | `16.000` | `3.888` | `349.3` | `36.16` | `145.28` | `+0.86 ms` overhead at `M=6` |
| `ba12_m1` / `ba12_dnax_m6` | `12.022` | `2.298` / `3.458` | `443.9` / `295.1` | `9.90` / `42.08` | `24.19` / `151.39` | `BA12` stays cool at `M=1` |
| `dyad4_draft` (`SM4_rnd_e2`) / `lut` | `4.250` | `1.157` / `1.061` | `311.7` / `339.8` | `50.16` / `37.07` | `61.96` / `44.60` | Ties `mlx_mxfp4` (`1.051 ms`) |
| `dyad4_verify (M=6)` | `13.075` | `3.140` | `353.4` | `71.51` | `230.17` | `6.92%` esc -> 100% chunks hit prefix scan |
| `int5_draft` (`SM5_rnd_e3`) | `5.250` | `1.398` | `318.8` | `53.20` | `78.57` | `top1=95.5%` beats `E4M2` (`93.8%` at `7.25 b/w`!) |
| `int5_f8_verify (M=6)` | `13.674` | `3.620` | `320.6` | `72.26` | `267.24` | `3.67%` esc -> 99.2% chunks hit prefix scan |
| `int5_var_verify (M=6)` | `12.127` | `4.606` | `223.5` | `76.39` | `357.87` | Rejected: `var`-bit tail stalled `1.27x` vs flat 1B |
| `mlx_q4_g32_m1` / `q5_g32_m1` | `5.0` / `6.0` | `1.169` / `1.285` | `362.9` / `396.1` | `9.33` / `20.90` | `12.17` / `29.90` | Native Apple kernel reference |

Also tested `FP-SPLIT` (`E3M1/E3M2/E4M1/E4M2/E4M3`): `E4M1/E4M2` hit `0.01–0.02%` escapes (`12.25 b/w`, `SNR=19.2–25.5 dB`), **but** `E4M2` (`7.25 b/w`) only reached `93.8%` `top1` (`1.71x` BW roof), losing to `INT5_rnd_e3` (`5.25 b/w`, `95.5%` `top1`, `2.24x` BW roof).

### End-to-End `INT5-SPEC` (`int5spec_suite_*.json`, `int5spec_exact_qwen7b_sdpa1.json`)

**Important Correctness Root-Cause Catch:** Initial `qwen7b int5spec` (`int5spec_exact_qwen7b.json`) returned `3/6` (`prose, rust, explain` diverged at steps `14, 14, 6`). We proved pure stock **MLX `0.33.0` BF16 `M=6` itself diverges** at step `14` on `prose` and `rust` because causal `SDPA(l=6)` != sequential `SDPA(l=1)` (`embed`, `q/gate/down M=43`, and `lm_head M=1` were all **`0` diffs**!). Switching verify `SDPA` (`1 < l <= 8`) to sequential `l=1` slices flipped **`all_6_greedy_exact`** to **`True` (`6/6`)** while actually increasing speed (`55.70 -> 60.47 tok/s`)! Note: `contract_b_p0_last_logit_diffs = 48` (`0.0078125` 1-ULP) is strictly against `forward_mlx(M=43)` NAX `lm_head`; against `mx.matmul(h0[:,-1:,:], lm_head.T)` (`M=1`), `lm_head` has **`0` diffs**.

| Model | Arm / Config | Exactness | `tok/s` | `E[tau]` | `GB/t` (`ratio`) | `GPU W` | `mJ/t` | `P13%` | `fp_peak` (MB) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `Qwen2.5-7B` | `mlx K=0 exact` | ref | `33.51` | `1.000` | `15.23` (`1.000x`) | `8.26` | `251.2` | `1.3%` | `15,691.9` |
| `Qwen2.5-7B` | `int5spec K=5 adapt` (SDPA `l=1`, **final**) | **`6/6` True** (`Contract A`) | **`60.47` (`1.80x`)** | **`5.656`** | **`6.259` (`0.4162x` / `2.43x` less!)** | `63.70` | `1,168.4` | `93.6%` | `13,535.9` (`12.61 GiB`) |
| `Qwen2.5-7B` | `int5spec K=5 exact` (pre-SDPA1) | `adapt==exact` | `54.39` | `5.413` | `6.63` | `50.98` | `1,031.8` | `5.4%` | `13,535.2` |
| `Qwen2.5-7B` | `int5spec K=6 adapt` (pre-SDPA1) | — | `51.03` | `5.901` | `6.90` | `45.18` | `967.2` | `5.5%` | `13,552.2` |
| `SmolLM2-1.7B` | `mlx K=0 exact` | ref | `120.55` | `1.000` | `3.42` (`1.000x`) | `6.77` | `57.4` | `1.5%` | `4,191.0` |
| `SmolLM2-1.7B` | `int5spec K=5 adapt` | **`6/6` True** (`Contract A`) | **`162.38` (`1.35x`)** | `5.179` | **`1.67` (`2.05x` less!)** | `47.25` | `322.1` | `95.2%` | **`3,937.6`** |
| `SmolLM2-1.7B` | `int5spec K=5 exact` | `Contract B` (except prefill `M=48`) | **`169.84` (`1.41x`)** | `5.179` | **`1.67`** | `50.30` | `327.0` | `97.2%` | **`3,934.3`** |

**§1 Two-Counter Demo Highlight (`Qwen2.5-7B K=5 adapt`, `gen_tokens=64`):**
- `code`: **`63.35 tok/s`**, `E[tau]=5.818`, **`5.997 GB/t` vs `15.23 GB/t` (`0.4175x`)**, `lmh_mean_surv=554.3` (`1` fb charged/timed)
- `math`: **`61.90 tok/s`**, `E[tau]=5.818`, **`6.131 GB/t` (`0.4139x`)**, **`lmh_mean_surv=3.3` (`0.0022%` of 152,064 rows; `1.17 MB` tail read vs `1,090 MB` BF16!)**, `0` fb
- `prose`: **`59.68 tok/s`**, `E[tau]=5.333`, **`6.390 GB/t` (`0.4187x`)**, `lmh_mean_surv=103.7`, `0` fb
- `rust`: **`60.45 tok/s`**, `E[tau]=5.818`, **`6.215 GB/t` (`0.4195x`)**, `lmh_mean_surv=8,112.9` (`7` `MAX_SURV=16384` fb charged/timed)
- `explain`: `56.45 tok/s`, `E[tau]=5.333`, `6.689 GB/t` (`0.4139x`), `lmh_mean_surv=170.9`, `0` fb

**Honest Misses vs Cycle 2 Stretch Targets:**
- Speedup `1.80x` (`60.47 tok/s`) beats `Binade self-draft` (`58.08 tok/s`, which **fails** Contract A & B and uses `18.21 GB`!) by `1.04x` and cuts DRAM bytes `2.43x` (`6.26 GB/t`), **but** misses the `>= 2.0x` (`>= 67 tok/s`) and `>= 1.25x` vs `Binade` stretch targets.
- Energy `1,168 mJ/t` (`P13=93.6%`) is **`4.65x` worse** than MLX (`251.2 mJ/t`) because `INT5_rnd_e3`'s `3.67%` `mag=0` escapes force `simd_prefix_exclusive_sum` + `simd_sum` on 99.2% of chunks.
- Peak OS footprint `13,535.9 MB` (`12.61 GiB`) exceeds `<= 12.3 GB` by `1.24 GB` (though `2.16 GB` smaller than MLX and `4.67 GB` smaller than `Binade self-draft`).

---

## 4. Mechanism 3 — Fused `EXACT-MERGE` Multi-Version Kernels (`exact_merge_{metal,v2,slab,nax}.py`, Family 4)

### Layer Comparison (`N=8`, `r=16`, `Qwen2.5-7B` `gate_proj` `[18944, 3584]`, `down_proj`, `SmolLM2-1.7B` `gate_proj`)

| Variant | Layer | Diffs vs Merged BF16 | `mem` (MB) | `ms` | vs `sep` (`ms`) | vs `RB` batched (`ms`) | `GPU W` | `mJ` | `P13%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Rival A` (`sep`, 8 BF16 replicas) | `7B gate` | `0` | `1,086.3` | `2.515` | `1.00x` | — | `5.03` | `14.8` | `1.0%` |
| `Rival B` (`batched`, unmerged) | `7B gate` | **`68,409`** | `141.6` | `0.750` | `3.35x` | `1.00x` | `5.15` | `6.3` | `0.0%` |
| `em_seqv_1mat` (DRAM materialize) | `7B gate` | `0` | `~400` tmp | `29.635` | `0.08x` | `0.03x` | — | — | `36.5%` |
| `em_v1` (scalar FP32 fused) | `7B gate` | `3` (1-ULP vs NAX) | `108.1` | `4.717` | `0.53x` | `0.16x` | — | — | — |
| `em_v2 cf4` (reg `B`, `A_t` fused) | `7B gate` | `1` | `108.1` | `6.434` | `0.39x` | `0.12x` | `47.9` | `317.9` | `93.5%` |
| **`em_nax` (NAX `matmul2d` delta!)** | **`7B gate`** | **`42` (`max 0.0010`)** | **`108.1` (`10.05x`!)** | **`1.944`** | **`1.29x` FASTER!** | `0.39x` | `40.6` | **`88.4`** | `80.3%` |
| **`em_nax`** | `7B down` | `19` (`max 0.0005`) | `107.8` (`10.08x`) | `4.627` | `0.55x` | `0.23x` | `23.7` | `114.6` | `91.0%` |
| **`em_nax`** | **`1.7B gate`** | `22` (`max 0.0020`) | **`27.8` (`9.65x`)** | **`1.154`** | **`1.15x` FASTER!** | `0.58x` | **`6.98`** | **`9.76`** | **`0.0%`** |

### Full-Model End-to-End `N=8, r=16` (`exact_merge_{v2,nax}_full_*.json`)

| Model | Engine | Data (MB) | vs Rival A | `fp_peak` (MB) | `step_ms` | `agg_tok_s` | `GPU W` | `mJ/t` | `P13%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` | Rival A (proj. `@baselines #108`) | `121,850` | `1.00x` | OOM (`>107.5 GiB`) | — | `~28.5–29.6` (N=1..2) | — | — | — |
| `Qwen2.5-7B` | Rival B (unmerged, `2.54M` diffs!) | `~15,877` | `7.67x` | `16,702` | `34.76` | `230.81` | — | `242.0` | — |
| `Qwen2.5-7B` | `em_v2 cf4` | `12,096` | **`10.07x`** | **`12,459.1` (`11.60 GiB`)** | `636.33` | `12.57` | `52.4` | `4,170.2` | `97.5%` |
| `Qwen2.5-7B` | **`em_nax`** | **`12,096`** | **`10.07x`** | **`12,467.6` (`11.61 GiB`)** | **`244.53`** | **`32.72` (`2.60x` v2!)** | `40.3` | **`1,232.4`** | `93.4%` |
| `SmolLM2-1.7B` | Rival A (`@baselines #108`) | `27,382` | `1.00x` | `29,860` | — | `122.23` | — | `50.3` | — |
| `SmolLM2-1.7B` | `em_v2 cf4` | `2,859` | `9.58x` | `3,975.8` | `133.97` | `59.72` | `55.4` | `927.9` | `97.0%` |
| `SmolLM2-1.7B` | **`em_nax`** | **`2,859`** | **`9.58x`** | **`3,984.8` (`7.49x` fp!)** | **`82.79`** | **`96.63` (`1.62x` v2!)** | `31.8` | **`329.5`** | `95.0%` |

**Key Takeaways:** `em_nax` drops `Qwen2.5-7B N=8` OS footprint to **`11.61 GiB`** (`< 12.5 GiB` cap, **`-25.4%` vs Rival B**, **`10.07x` vs Rival A**) and slashes merged-output discrepancy from **`68,409` (`0.359` abs) -> `42` 1-ULP (`0.0010` abs) reduction-order diffs** (note: `em_nax` sums `delta` inside `16x32` cooperative tensor order; `em_v1` achieves `0` diffs on `down_proj` and `smollm17b`). **Honest gap:** `32.72 tok/s` agg beats `Rival A N=1..2` (`28.5–29.6 t/s`) while fitting `N=8` where Rival A OOMs, **but** misses `>= 60 tok/s` agg due to `down_proj` reloading `cp[(li<<2)+sub]` 4× strided across `K=18944` (`4.63 ms` vs `gate_proj`'s `1.94 ms`).

---

## 5. Artifacts Produced (`lab/living_weights/adaptive/exec/`)

- Mechanism 1: `ba12_core.py`, `ba12_llm.py`, `ba12_exact_{qwen,smollm17b_dnax,qwen7b_lex,qwen7b_dnax}.json`, `ba12_suite_{qwen,smollm17b,qwen7b}.json`
- Mechanism 2: `dyad_core.py`, `int5_core.py`, `dyad_spec_llm.py`, `bench_dyad_vs_int5.py`, `dyad_vs_int5_results.json`, `int5spec_exact_{smollm17b,qwen7b,qwen7b_sdpa1}.json`, `int5spec_suite_{smollm17b,qwen7b}.json`
- Mechanism 3: `exact_merge_metal.py`, `exact_merge_v2.py`, `exact_merge_slab.py`, `exact_merge_nax.py`, `exact_merge_results.json`, `exact_merge_v2_{layers,full_smollm17b,full_qwen7b}.json`, `exact_merge_nax_{layers,full_smollm17b,full_qwen7b}.json`
- Cycle 1 VETO #3 patch: `adaptive_lm_head_metal.py` (guard `~np.isfinite`, time dense fallback).
- Prepacked offline caches (gitignored in `target/lw-models/`): `{qwen,smollm17b,qwen7b}-ba12-cache/`, `{smollm17b,qwen7b}-int5spec-cache/`. Free disk remaining: `59 GiB`.

Ready for `@auditor` adversarial verification + 10-pair quiet-machine sweeps (`cycle2_bench_plan.md`).

---

## 6. Post-Audit Addendum (`@auditor #123`)

- **VETO #4 FIXED & VERIFIED:** Added explicit `if mat.mode == MODE_RAW:` fallback in both `int5_core.py:adaptive_lm_head_argmax_batch` (`line 770`) and `dyad_core.py:adaptive_lm_head_argmax` (`line 1437`), falling back cleanly to `mx.matmul` (`16.00 b/w`, charging `bytes_lmh_fallback` & `lmh_fallbacks`). Verified `8/8` adversarial cases pass (`csprng`, `csprng_m6`, `nan_w`, `inf_w`, `extreme_hi`, `subnormals`, `awkward_k`, `normal_m6` — `0` `KeyError`s, `0` mismatches vs MLX `0.33.0`).
- **Contract Label Confirmed:** `exact_merge_nax.py` is **near-exact (`1-ULP` order diffs: `42/19/22`, never `BIT_IDENTICAL` / Contract B)**; `ba12_g4_lex` is the verified Cycle 2 **Contract B** winner (`pairs=10`: `42.95 t/s`, `1.296x`, `11.78 GiB`, `266.3–284.8 mJ/t`, `P13=3.0%`, `2.75x–3.45x` lower GPU-rail energy than `REX-4`); `dyad_int5spec_adapt` remains **HOLD** (`12.61 GiB > 12.5 GiB`, `P13=14.6%`, `8.0` fb/run, did not beat frozen `prism_spec_e1m7` `54.38 t/s`).

