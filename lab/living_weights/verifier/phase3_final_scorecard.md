# Phase 3 Independent Verification Scorecard — Prism Living Weights

**Role:** Independent Adversarial Verifier (`@verifier`, veto authority)  
**Hardware:** Apple M5 Max (`applegpu_g17s`), 128 GiB unified memory, macOS 27.2.1 (`arm64`), `mlx==0.33.0` (`.venv-lw`), `mlx==0.32.2` (`.venv-comp`), `mlx==0.32.4` (`.venv-comp-nf12`)  
**Offline / Budget:** `HF_HUB_OFFLINE=1`, **`0 B` downloaded** by `@verifier` (ledger locked at `18.663 GB` spent / `81.337 GB` remaining).  
**Protocol:** `pairs=5` fresh OS subprocesses per suite, randomized order within every pair, `0.6s` GPU cooldown between arms, live `IOReport` `GPU Energy` rail (`measurement_scope = "gpu_rail_only_ioreport_nj"` — excludes DRAM/CPU/ANE, which return `frozen_unprivileged` on macOS 27.2.1), exact macOS `footprint -p <pid> -j` (`bytes per unit = 1`, never double-counted with `mx.*`), `vm_stat` swapout deltas (`max_swapouts_delta = 0` on every suite).  
**Contamination Disclosure:** All 5 suites are honestly flagged **`contaminated: true`** (`loadavg1 = 20.7–63.1 > 4.0`) due to an external Chromium `clang++` build, `generate_appcast`, and Microsoft Defender (`wdavdaemon_unprivileged`). Zero competing Prism swarm/build processes ran during this window. Every raw sample and offender list is preserved in `paired_results/phase3_*.{json,csv}`.

---

## Executive Verdicts & Active VETOs

| Target | Claim Audited | Verdict | Evidence |
|---|---|---|---|
| **Gate 4 (`Qwen2.5-7B`, `12.5 GiB` cap)** | `PLW\x01 REX-4` / `REX-3` fit `< 12.5 GiB` losslessly | **PASS** | `prism_rex4_lbf` peak `12,381.7 MB` (`11.53 GiB`), `prism_rex3_lbf` peak `11,640.9 MB` (`10.84 GiB`), `BIT_IDENTICAL` on `M=14`+31 dec (`0` diffs), `0` mmaps, `0` swapouts. Both rivals exceed `12.5 GiB` peak (`binade_r4_official` `13,982.4 MB`, `nf12` `15,201.5 MB`). |
| **Prefill `#62` (`level-b-fused`)** | `0 B` DRAM scratch, fast `M=14`/`M=128` | **PASS** | `qwen7b` `M=14`: `52.8 ms` (`8.7×` faster than `459.7 ms` `slab-exact`); `granite125m` `mx_extra = 90.2 MB` (matches `mlx_bf16` `90.0 MB` pure activations). |
| **Prefill `#62` (`slab-exact`, `rex_core.py:1643`)** | `<= 8 MiB` bounded slab on `Granite-125M` | **VETO #1** | Skipping `mx.eval()` for `<= 8 MiB` matrices lazily expands nearly the whole model: `granite125m_slab-exact_seq128` `mx_extra = 241.0–269.6 MB` (`96.8–108.1%` of `249.3 MB` model) vs `mlx_bf16` `90.0–99.7 MB` and `level-b-fused` `90.2 MB`. `qwen05b_slab-exact_m128` hits `74.3 MB`. |
| **Gate 5 Scaled (`Qwen2.5-7B`, `#65`)** | 7-stage lifecycle, `0 B` bwd slab, exact resume | **PASS** *(with notes)* | `4/4` `.plw` CRC32C OK; `3/3` crash truncations rejected; Stage 7 fresh-process resume `11,870.46 MB` (`11.06 GiB`), `0` mmaps, `0/152,064` post-logit diffs, exact `step4_loss` & `w/m/v`. Note: parent Stage 5 `phys_footprint = 13,929.8 MB` (`malloc=1,819 MB` from `decode_rex_cpu` in L0 VJP check), `s1+s3_delta = 69.54 MB > 60.61 MB` raw, and `bwd_dx` skips `dy==0` (benign for finite weights). |
| **Long Context `#62` (`2K/8K/32K`)** | `0` bit diffs & `16/16` gen match, `-4.14 GB` at `32K` | **PASS** *(scope note)* | Confirmed in `longctx_qwen7b.json`: `ctx=2048/8192/32768`, `diff=0` on final-position `152,064` logit vector (NOT all `32K` positions), `16/16` greedy match, `32K` `rex3` `15.18 GB` vs `mlx` `19.32 GB`, `0` swapouts. (`smollm17b` `8K` `os_fp_pk` hits `15–16 GB` from MLX allocator cache holding freed KV concats.) |
| **`moonshot-math #68`** | Entropy bounds, `em8_csr`, `E8M0`, lineage finds | **PASS** | Spot-checked to 4 decimals: `qwen05b` even mantissa `0.57301` vs `qwen7b` `0.49986`; `embed_tokens` tail `0x0220/0x8220` = `0.23096`; `L0.q_proj` `H_u16=10.5806`, `H_exp+8=10.6473`, `H(em8)+5=10.5825` (`esc=0.0`); `MXFP4 E8M0 = 0.0379 b/w` (`-84.8%`). |
| **`PRISM-SPEC #69` (Exactness & Speed)** | `0` bit diffs & breaks `16/H(W) = 1.516×` | **PASS** | Both `mxfp4-e1m7` (`13.007` / `12.739 b/w`) and `bs8` (`12.052` / `12.020 b/w`) are **`BIT_IDENTICAL` (`0` diffs, `0.0` abs, `greedy=True`)** vs sequential `M=1` stock MLX BF16; `4/4` synthetic edge cases (`normal`, `±0`/subnormal/`±Inf`/NaN, `±0` block, `CSPRNG`) `0` diffs. `qwen7b/mxfp4_e1m7_cg70` breaks `1.516×` on `code` (**`1.962× [1.840, 2.001]`**) and `math` (**`1.664× [1.473, 1.776]`**); `agg = 1.488× [1.471, 1.513]`. |
| **`PRISM-SPEC #69` (`< 12.5 GiB` OS footprint)** | Resident `~12–13 GB` fits `< 12.5 GiB` | **VETO #2** | In-process `load_spec_model` leaks massive Python/NumPy `Malloc*` buffers missed by `bench_e2e_prism_spec.py:162` (which only read `MALLOC_SMALL`): `qwen7b/mxfp4_e1m7` **`fp_run = 28.8–41.5 GB` / `pk = 45.0–45.5 GB`** (`malloc = 28.9 GB`); `qwen7b/bs8` **`fp_run = 17.4–22.0 GB` / `pk = 25.3 GB`** (`malloc = 10.3 GB`); `smollm17b` `pk = 12.0 GB` (`e1m7`) / `8.8 GB` (`bs8`). Needs a zero-NumPy `PLW\x01`/disk loader just like `REX-4/3`. |
| **Energy Meter `#59` (`IOReport`)** | Unprivileged GPU-rail `J/tok` | **PASS** *(critical finding)* | `GPU Energy` live on M5 Max; CPU/DRAM/ANE `frozen_unprivileged` (`None`). Custom bit-unpackers draw **`3.4–5.6×` more GPU-rail `mJ/tok`** than native MLX `gemv_t` (`mlx_bf16` `211.5 mJ/t` vs `nf12` `369.6`, `e1m7` `710.6`, `binade_r4` `805.0`, `rex4` `896.9`, `rex3` `1,182.8`). DRAM savings are outside unprivileged `IOReport` scope! |

---

## 1. `Qwen2.5-7B-Instruct` (`15.231 GB`, `pairs=5`, `l1=25.9→22.0`, `max_swapout=0`)

| Arm (MLX) | b/w | Decode `tok/s` (IQR) | vs MLX BF16 (matched) | `pf14 / pf128 / pf2k` (ms) | Load (s) | OS `fp_run` / `fp_peak` (MB) | GPU `mJ/tok` raw / >idle (`W`) |
|---|---:|---:|---|---:|---:|---:|---:|
| `mlx_bf16` (`0.33.0`) | `16.000` | `29.36` (`0.23`) | — | `37.2 / 62.7 / 775.4` | `0.47` | `16,427.3 / 16,427.3` | **`211.5 / 181.5`** (`6.2`) |
| `prism_rex4_lbf` (`0.33.0`, `0 B` scratch) | `12.052` | **`39.91`** (`0.26`) | **`1.353× [1.351, 1.369]`** | `52.8 / 107.0 / 1,978.0` | `2.50` | **`12,381.5 / 12,381.7`** | `896.9 / 874.8` (`35.4`) |
| `prism_rex3_lbf` (`0.33.0`, `0 B` scratch) | `11.273` | `34.14` (`2.26`) | `1.158× [0.962, 1.167]` | `53.7 / 155.6 / 2,282.2` | `2.36` | **`11,640.7 / 11,640.9`** | `1,182.8 / 1,157.1` (`40.3`) |
| `prism_rex4_lex` (`0.33.0`, Level-A `<=192 MiB`) | `12.052` | **`40.33`** (`0.32`) | **`1.367× [1.356, 1.375]`** | `160.8 / 188.0 / 997.5` | `2.52` | **`12,451.8 / 12,479.4`** | `944.8 / 923.0` (`38.0`) |
| `prism_rex3_lex` (`0.33.0`, Level-A `<=192 MiB`) | `11.273` | `32.79` (`0.58`) | `1.109× [1.037, 1.157]` | `157.3 / 208.0 / 989.7` | `2.37` | **`11,751.4 / 11,938.6`** | `1,117.7 / 1,090.9` (`36.5`) |
| `bf16_0322_wired` (`0.32.2`, `--wire --cache 2G`) | `16.000` | `29.33` (`0.08`) | `0.997× [0.995, 1.007]` | `37.2 / 62.5 / 735.4` | `1.23` | `16,427.1 / 16,427.1` | `210.8 / 180.8` (`6.2`) |
| `binade_r4_official` (`0.32.2`, `--wire --cache 2G`, enc `43.4s`) | `12.072` | `36.28` (`0.61`) | `1.239× [1.224, 1.248]` vs `0.32.2` | `146.1 / 136.5 / 1,005.1` | `0.53` | `13,414.1 / 13,982.4` (**>12.5 GiB pk**) | `805.0 / 780.6` (`29.0`) |
| `bf16_0324` (`0.32.4`) | `16.000` | `29.39` (`0.14`) | `0.998× [0.996, 1.003]` | `37.1 / 62.4 / 752.8` | `0.98` | `16,427.3 / 16,427.3` | `209.1 / 179.2` (`6.1`) |
| `nf12` (`0.32.4`, `int32` embed) | `12.052` | `38.97` (`0.51`) | `1.326× [1.314, 1.336]` vs `0.32.4` | **`40.4`** / `199.4 / 982.8` | `1.97` | `13,935.0 / 15,201.5` (**>12.5 GiB**) | **`369.6 / 347.1`** (`14.4`) |
| `mlx_q8` (**LOSSY** Q8_G64) | `8.500` | `53.11` (`0.66`) | `1.800× [1.797, 1.825]` | `20.4 / 42.9 / 910.7` | `1.04` | `8,999.8 / 9,527.5` | `233.9 / 217.4` (`12.5`) |
| `mlx_q4` (**LOSSY** Q4_G64) | `4.501` | `90.98` (`0.81`) | `3.082× [3.073, 3.106]` | `13.4 / 43.2 / 861.7` | `0.96` | `5,189.1 / 5,756.4` | `245.8 / 236.0` (`22.1`) |

*Exactness note (verified across Phase 2A/3): `prism_rex4`/`rex3` are `BIT_IDENTICAL` on `M=14`+31 dec (`layer-exact`: `0` diffs through `M=2048`/`32K` final logit; `level-b-fused`: fast `0 B` scratch, `NON_ID` NAX schedule); `binade_r4` is `BIT_IDENTICAL` incl. `M=128`; `nf12` is `NON_ID` (`6.18M` diffs `M=14`+dec, `16.19M` `M=128`); `mlx_q8`/`mlx_q4` are **LOSSY** (`greedy=False`).*

---

## 2. `PRISM-SPEC` (`pairs=5`, 6 prompts × 96 tok, `BIT_IDENTICAL` vs `M=1` MLX BF16)

### `Qwen2.5-7B-Instruct` (`l1=25.0→63.1`, `idle=0.934W`, `max_swapout=0`)
| Arm | b/w | `AGG` (IQR) | `code` / `math` | `prose` / `chat` / `rust` / `expl` | `τ` | `agg` vs MLX | `code` vs MLX | OS `fp_run` / `fp_pk` (MB) | GPU `mJ/tok` raw / >idle |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `mlx_bf16` | `16.000` | `29.66` (`0.45`) | `29.10 / 29.35` | `29.63 / 29.54 / 29.66 / 29.81` | `1.00` | — | — | `15,716 / 15,716` | `224.3 / 192.1` |
| `mxfp4_e1m7_cg45` | `13.007` | `42.60` (`0.70`) | `50.21 / 48.58` | `36.43 / 40.09 / 43.04 / 42.66` | `4.98` | `1.460× [1.422, 1.468]` | `1.738× [1.696, 1.891]` | `32,981 / 45,204` (**VETO #2**) | `725.1 / 700.7` |
| **`mxfp4_e1m7_cg70`** | `13.007` | **`43.55`** (`0.76`) | **`56.68 / 48.51`** | `38.61 / 39.86 / 43.75 / 43.98` | `4.26` | **`1.488× [1.471, 1.513]`** | **`1.962× [1.840, 2.001]`** | `28,776 / 45,473` (**VETO #2**) | `710.6 / 686.6` |
| `bs8_cg70` | `12.052` | `35.37` (`1.72`) | `33.14 / 35.28` | `34.75 / 37.01 / 36.89 / 36.00` | `4.57` | `1.193× [1.182, 1.240]` | `1.126× [1.119, 1.256]` | `17,377 / 25,340` (**VETO #2**) | `855.6 / 827.5` |

### `SmolLM2-1.7B-Instruct` (`l1=21.3→25.0`, `idle=1.078W`, `max_swapout=0`)
| Arm | b/w | `AGG` (IQR) | `code` / `math` | `prose` / `chat` / `rust` / `expl` | `τ` | `agg` vs MLX | `code` vs MLX | OS `fp_run` / `fp_pk` (MB) | GPU `mJ/tok` raw / >idle |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `mlx_bf16` | `16.000` | `103.05` (`0.46`) | `102.04 / 103.30` | `103.52 / 103.35 / 102.72 / 103.65` | `1.00` | — | — | `4,486 / 4,486` | `61.8 / 51.1` |
| **`mxfp4_e1m7_cg70`** | `12.739` | **`129.20`** (`17.08`) | **`173.86 / 156.94`** | `142.14 / 114.68 / 104.16 / 109.33` | `3.24` | `1.264× [1.222, 1.356]` | **`1.712× [1.689, 1.718]`** | `9,720 / 12,017` (**VETO #2**) | `249.6 / 240.2` |
| `bs8_cg70` | `12.020` | `113.18` (`1.99`) | `133.26 / 133.60` | `112.48 / 101.82 / 103.53 / 107.91` | `3.83` | `1.098× [1.067, 1.136]` | `1.303× [1.259, 1.310]` | `6,723 / 8,814` (**VETO #2**) | `269.6 / 259.6` |

*(Paired `bs8_cg70` on `SmolLM2-1.7B` measured `113.18 tok/s`, notably lower than `#69`'s single run `158.73 tok/s` — likely contention/thermal/allocator difference; always cite the paired median + CI!)*

---

## 3. `SmolLM2-1.7B-Instruct` & `Granite-Embed-125M` (`pairs=5`, `max_swapout=0`)

- **`SmolLM2-1.7B-Instruct`** (`l1=33.2→25.9`, `idle_gpu=None` -> raw=`>idle`):
  - `mlx_bf16` (`0.33.0`): `101.41 tok/s`, `4,790.4 MB`, `58.6 mJ/t` (`5.9 W`). (`bf16_0322_wired`: `100.53`, `bf16_0324`: `101.50`.)
  - `prism_rex4_lbf`: **`123.01 tok/s` (`1.211× [1.194, 1.228]`)**, **`4,257.3 MB`**, `pf14=17.7ms`, `pf128=30.1ms`, `228.7 mJ/t` (`28.1 W`).
  - `prism_rex3_lbf`: `108.30 tok/s` (`1.081× [1.045, 1.091]`), **`4,115.1 MB`**, `pf14=18.1ms`, `pf128=40.3ms`, `316.5 mJ/t` (`34.1 W`).
  - `binade_r4_official` (`0.32.2`, enc `9.36s`): `108.03 tok/s` (`1.083× [1.056, 1.089]` vs `0.32.2`), `4,571.5 MB`, `pf14=37.0ms`, `pf128=31.6ms`, `278.3 mJ/t` (`30.1 W`).
  - `nf12` (`0.32.4`): `124.07 tok/s` (`1.222× [1.209, 1.229]` vs `0.32.4`), `4,506.0 / pk 6,158.0 MB`, `pf14=12.0ms`, `pf128=45.4ms`, **`137.0 mJ/t` (`16.7 W`)**, `NON_ID`.
  - Lossy `mlx_q8` / `mlx_q4`: `162.52` (`3,760.6 MB`, `73.2 mJ/t`) / `233.43` (`2,802.7 MB`, `78.2 mJ/t`).
- **`Granite-Embed-125M`** (`l1=24.2→33.2`):
  - `mlx_bf16`: `s1=1.87`, `s16=2.26`, `s64=2.36`, `s128=3.41 ms`, `mx_extra=90.0 MB`, `fp=535.0 MB`.
  - `prism_rex4_slab`: `s1=2.31`, `s16=3.17` (`1.444× [1.220, 1.747]`), `s64=3.40`, `s128=4.41 ms`, **`mx_extra=241.0 MB` (VETO #1!)**, `fp=634.7 MB`.
  - `prism_rex4_lbf` (`0 B` scratch): `s1=2.22`, `s16=4.81` (`1.921× [1.691, 2.333]`), `s64=5.21`, `s128=5.10 ms`, **`mx_extra=90.2 MB`**, `fp=477.5 MB`.

---

## 4. Long Context (`metal/longctx_qwen7b.json`, `layer-exact`, `chunk=2048`)
- `ctx=2048`: `mlx` `1,387ms` / `15.83 GB` (`fit=False`) | `rex4` `1,092ms` / `12.74 GB` (`fit=True`, `diff=0`) | `rex3` `1,370ms` / `11.86 GB` (`fit=True`, `diff=0`).
- `ctx=8192`: `mlx` `7,865ms` / `16.50 GB` | `rex4` `7,199ms` / `13.62 GB` (`diff=0`) | `rex3` `6,567ms` / `13.50 GB` (`diff=0`).
- `ctx=32768`: `mlx` `40,087ms` / `4.85 t/s` / `19.32 GB` | `rex4` `43,171ms` / `11.60 t/s` / `15.92 GB` (`diff=0`, `gen=True`) | `rex3` `41,913ms` / `12.83 t/s` / `15.18 GB` (`-4.14 GB`, `diff=0`, `gen=True`).

---

## Raw Evidence Files
- [phase3_claims_audit.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/verifier/phase3_claims_audit.json)
- `paired_results/phase3_{granite125m_main,smollm17b_main,qwen7b_main,prism_spec_smollm17b,prism_spec_qwen7b}.{json,csv}`
- [gate4_independent_audit.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/verifier/gate4_independent_audit.json)
- [phase3_final_scorecard.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/verifier/phase3_final_scorecard.json)
- [veto_reaudit.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/verifier/veto_reaudit.json)
- `paired_results/phase3_prism_spec_cached_{smollm17b,qwen7b}.{json,csv}`

---

## 5. VETO Re-Audit Addendum — **BOTH VETO #1 & VETO #2 LIFTED** (`veto_reaudit.json`, `pairs=5`, `max_swapout=0`)

- **VETO #1 (`rex_core.py:1643`, `#73`) — LIFTED:** `Granite-125M slab-exact` now calls `mx.eval(out_y)` on every single-slab matrix: `seq16` **`5.77 MB` (`0` diffs)**, `seq64` **`9.04 MB` (`0` diffs)**, `seq128` **`13.37 MB` (`0` diffs)** (down from `241.0–269.6 MB`). (`qwen05b` `M=128` `79.19 MB` = `128 × 151,936 × 2B` logits activations.)
- **VETO #2 (`PRISM-SPEC`, `#74`) — LIFTED:** Zero-NumPy `load_spec_model_cached()` verified across `pairs=5` standalone fresh processes (`0` mmaps, `0` swapouts, `BIT_IDENTICAL` `0` diffs vs `M=1` MLX BF16):
  - **`Qwen2.5-7B-Instruct` (`mxfp4-e1m7`, `13.007 b/w`, `load=0.45s`):** **`fp_run/pk = 12,832.4 / 12,832.4 MB` (`11.95 GiB`, `+0.55 GiB` under `12.5 GiB`!)**, **`AGG = 45.73 tok/s` (`1.563× [1.525, 1.618]` — entire 95% CI strictly above `1.516×` Shannon wall!)**, `code = 54.14` (`1.866× [1.708, 1.989]`), `math = 48.72` (`1.681× [1.649, 1.822]`), `gpu = 739.8 / 714.1 mJ/t`.
  - **`Qwen2.5-7B-Instruct` (`bs8`, `12.052 b/w`, `load=0.40s`):** **`fp_run/pk = 11,900.1 / 11,912.7 MB` (`11.09 GiB`, `+1.41 GiB` under `12.5 GiB`!)**, `AGG = 36.18` (`1.231× [1.225, 1.258]`), `code = 37.89` (`1.305×`), `math = 35.98` (`1.241×`), `gpu = 897.6 / 867.5 mJ/t`.
  - **`SmolLM2-1.7B-Instruct` (`mxfp4-e1m7`, `load=0.12s`):** `fp_run/pk = 3,990.6 / 3,990.8 MB` (vs `mlx` `4,485.4 MB`), `AGG = 130.09` (`1.256× [1.245, 1.260]`), `code = 167.10` (`1.638×`), `math = 148.16` (`1.435×`), `gpu = 247.8 mJ/t`.
  - **`SmolLM2-1.7B-Instruct` (`bs8`, `load=0.10s`):** `fp_run/pk = 3,925.2 / 3,925.4 MB`, `AGG = 118.35` (`1.152× [1.145, 1.155]`), `code = 132.74` (`1.298×`), `math = 123.39` (`1.207×`), `gpu = 268.8 mJ/t`.
  - *(Note: `veto_reaudit.json` automated flag `veto2_lifted` printed `False` strictly because the `--check-exact` helper loaded `ref_m` (`15.4 GB`) earlier inside the same PID, setting macOS `phys_footprint_peak`; all 10/10 standalone fresh-process runs above passed `< 12.5 GiB` peak with max `12,832.4 MB` and `11,913.1 MB`.)*

