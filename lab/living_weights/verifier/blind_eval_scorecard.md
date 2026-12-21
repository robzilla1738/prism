# Prism Living Weights — Unsealed Final Blind Evaluation Scorecard

**Status**: Complete & Unsealed (`exit 0`, `task-785`, `HF_HUB_OFFLINE=1`, frozen build per `#76` — zero codec/kernel/format edits).  
**Raw Data**: [blind_eval_scorecard.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/verifier/blind_eval_scorecard.json)  
**Harness**: [run_blind_eval.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/verifier/run_blind_eval.py)  
**Run Timestamp**: `2026-12-21T07:23:30Z` (Apple M5 Max `applegpu_g17s`, 128 GiB unified memory, macOS 27.2.1, `mlx==0.33.0`, NAX enabled).

> [!WARNING]
> **Environment & Energy Disclosures**
> - **Host contamination**: `env_pre.clean = false` (`loadavg = [8.26, 12.64, 18.34]`, offender `com.apple.Virtualization.VirtualMachine` PID `83265` at `42.5%` CPU / `12.5 GB` RSS). `env_post.clean = false` (`loadavg = [7.13, 9.07, 13.64]`, `offenders = []`).
> - **Swapouts**: `max_swapouts_delta = 0` across all 80 paired runs (`25 × 2` core + `15 × 2` spec).
> - **Energy scope**: `gpu_rail_only_ioreport_nj` (macOS 27.2.1 unprivileged `IOReport` exposes GPU Energy only; CPU/DRAM/ANE are `frozen_unprivileged`). Idle baseline GPU power was `1.33 W`.
> - **Disk**: `target/lw-blind/` is `37G`; `/System/Volumes/Data` has `40Gi` free (`99%` capacity).

---

## 1. Unsealed Blind Models & Transfer Accounting

Identities remained strictly private (12 `--opaque` reservations under `@ledger` `seq=4514`, `<= 10.000 GB` sub-cap) until single-shot execution completed.

| Slot | Repo ID | Commit SHA | License | Architecture | Downloaded Total | Safetensors Bytes & SHA-256 |
|---|---|---|---|---|---:|---|
| `slot_a` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | `apache-2.0` | `LlamaForCausalLM` (22L, h=2048, ffn=5632, 32H/4KV, hd=64, vocab=32000, untied, BF16) | `2,201,964,652 B` | `model.safetensors`: `2,200,119,864 B` (`6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`) |
| `slot_b` | `microsoft/Phi-4-mini-instruct` | `cfbefacb99257ffa30c83adab238a50856ac3083` | `mit` | `Phi3ForCausalLM` (32L, h=3072, ffn=8192, 24H/8KV, hd=128, rope_dim=96, vocab=200064, fused QKV/gate_up, tied, BF16) | `7,687,612,188 B` | `model-00001-of-00002.safetensors`: `4,903,637,712 B` (`bc703090b63eda16f639fa4de7ac54635c23105ab1da2f6ec4d3403151d38ee6`); `model-00002-of-00002.safetensors`: `2,768,428,504 B` (`7ff79b9d2d31076bac2663393451f6530f4fc8ca49b09002116c92c373dba983`) |

**`download_guard.py status`** (zero further transfers): `spent = 28,552,803,648 B` (`28.553 GB`), `reserved = 0 B`, `remaining = 71,447,196,352 B` (`71.447 GB`), `over_ceiling_bytes = 0`, `released_reservations = 26`.

*(Both models are genuinely unseen model families vs Qwen2, SmolLM2, and Granite-Embed-125M, and Phi-4-mini exercises fused `qkv_proj`/`gate_up_proj`, partial RoPE `96/128`, and a tied `200,064 × 3,072` embedding/`lm_head` with zero code changes.)*

---

## 2. Frozen Storage, Integrity, Corruption & CSPRNG Gates

### `PLW\x01` Archives (All `verify=True`, All Restore SHA-256 Exact)

| Slot | Profile | Archive Bytes | Orig Bytes | `b/w` | Saving | Verify (`GB/s`, Peak RSS) | Restore SHA-256 Exact |
|---|---|---:|---:|---:|---:|---|---|
| `slot_a` | `dense` | `1,457,690,293` | `2,200,119,864` | `10.6008` | `33.74%` | `16.74 GB/s`, `3.03 MiB` | YES |
| `slot_a` | `rex4` | `1,653,916,501` | `2,200,119,864` | `12.0278` | `24.83%` | `17.71 GB/s`, `2.50 MiB` | YES |
| `slot_a` | `rex3` | `1,543,907,413` | `2,200,119,864` | `11.2278` | `29.83%` | `10.56 GB/s`, `2.48 MiB` | YES |
| `slot_b` | `dense` | `5,105,054,728` | `7,672,066,216` | `10.6465` | `33.46%` | `18.24 / 20.57 GB/s`, `3.91 / 3.14 MiB` | YES |
| `slot_b` | `rex4` | `5,763,053,552` | `7,672,066,216` | `12.0188` | `24.88%` | `10.05 / 10.66 GB/s`, `2.41 / 2.42 MiB` | YES |
| `slot_b` | `rex3` | `5,407,466,032` | `7,672,066,216` | `11.2772` | `29.52%` | `10.18 / 10.09 GB/s`, `2.44 / 2.42 MiB` | YES |

*(Note: `dense` Rust encode throughput was `322.65 MB/s` at `5.08 MiB` peak RSS on `slot_a`, and `337.07 / 338.28 MB/s` at `6.70 / 4.92 MiB` peak RSS on `slot_b`. `rex4`/`rex3` archives were reused from `task-769` during the `task-785` re-run, so `encode` rows were marked `preexisting` in JSON; `verify` and SHA-256 `restore` ran fresh on all shards.)*

### `PRISM-SPEC` Packed Caches

| Slot | Arm | Resident Bytes | Orig Tensor Bytes | `b/w` | Saving | Pack Time |
|---|---|---:|---:|---:|---:|---:|
| `slot_a` | `mxfp4-e1m7` | `1,751,981,280` | `2,200,096,768` | `12.7411` | `20.37%` | `6.34 s` |
| `slot_a` | `bs8` | `1,653,872,244` | `2,200,096,768` | `12.0276` | `24.83%` | `6.80 s` |
| `slot_b` | `mxfp4-e1m7` | `6,101,523,194` | `7,672,043,520` | `12.7247` | `20.47%` | `22.44 s` |
| `slot_b` | `bs8` | `5,763,011,480` | `7,672,043,520` | `12.0187` | `24.88%` | `24.49 s` |

### Corruption & CSPRNG Negative Controls

- **Corruption/truncation (`slot_a/rex4`)**: **7 / 7 rejected by both `verify` and `restore`**: `header_flip` (offset 10), `dir_flip` (`dir_off + 8`), `payload_flip_25pct`, `payload_flip_75pct`, `footer_crc_flip`, `truncate_17b`, `trailing_garbage` (`+4 B`).
- **CSPRNG BF16 `(512, 3072)`**: `plw dense = 16.0041 b/w`, `rex4 = 16.0013 b/w`, `rex3 = 16.0013 b/w`; `mxfp4_e1m7 = RAW fallback (16.0 b/w)`; `bs8 = RAW fallback (16.0 b/w)`.

---

## 3. Execution Exactness Audit (`mmaps = 0` on ALL 12 Arm/Slot Pairs)

| Slot | Arm | Prompt (14 tok) | Decode (31 steps) | `M=128` | `seq_m1` | Greedy Match |
|---|---|---|---|---|---|---|
| `slot_a` | `rex4_lbf` | `NON_ID` (`345,133` diffs, `cos=0.999877`, `top1=1.0`) | `NON_ID` (`773,197` diffs, `max_abs=0.53125`, `top1=1.0`) | `NON_ID` (`3,340,489` diffs, `top1=0.9844`) | — | True |
| `slot_a` | `rex3_lbf` | `NON_ID` (`345,133` diffs, `cos=0.999877`, `top1=1.0`) | `NON_ID` (`773,197` diffs, `max_abs=0.53125`, `top1=1.0`) | `NON_ID` (`3,340,489` diffs, `top1=0.9844`) | — | True |
| `slot_a` | `rex4_lex` | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | — | **True** |
| `slot_a` | `rex3_lex` | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | — | **True** |
| `slot_a` | `spec_e1m7` | — | — | — | **`BIT_IDENTICAL` (`0`)** | — |
| `slot_a` | `spec_bs8` | — | — | — | **`BIT_IDENTICAL` (`0`)** | — |
| `slot_b` | `rex4_lbf` | `NON_ID` (`1,126,867` diffs, `cos=0.999985`, `top1=1.0`) | **`NON_ID` DIVERGED** (`4,558,675` diffs, `max_abs=51.6875`, `min_cos=0.7628`, `top1=0.4839`) | `BIT_IDENTICAL` (`0`) | — | **False** |
| `slot_b` | `rex3_lbf` | `NON_ID` (`1,126,867` diffs, `cos=0.999985`, `top1=1.0`) | **`NON_ID` DIVERGED** (`4,558,675` diffs, `max_abs=51.6875`, `min_cos=0.7628`, `top1=0.4839`) | `BIT_IDENTICAL` (`0`) | — | **False** |
| `slot_b` | `rex4_lex` | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | — | **True** |
| `slot_b` | `rex3_lex` | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | **`BIT_IDENTICAL` (`0`)** | — | **True** |
| `slot_b` | `spec_e1m7` | — | — | — | **`BIT_IDENTICAL` (`0`)** | — |
| `slot_b` | `spec_bs8` | — | — | — | **`BIT_IDENTICAL` (`0`)** | — |

*(Critical verification takeaway: `level-b-fused` is **lossless storage with non-identical execution** and actually flipped greedy tokens on unseen `Phi-4-mini-instruct` (`top1 = 15/31` steps). Only `layer-exact` (`rex*_lex`) and `PRISM-SPEC` (`spec_*`) achieved `BIT_IDENTICAL` execution.)*

---

## 4. Core Paired Benchmarks (`pairs=5`, Randomized Order, `0` Swapouts)

*(Ratios below are paired `candidate / mlx_bf16` geometric mean + bootstrap 95% CI: for `decode_tok_per_s`, `> 1` is faster; for `prefill_*_ms` latency, `> 1` is **slower**; for `fp_peak_bytes`, `< 1` is smaller. GPU energy is raw GPU-rail `mJ/tok` only.)*

### `slot_a`: `TinyLlama-1.1B-Chat-v1.0`

| Arm | Decode `tok/s` (IQR) | vs MLX BF16 | `pf14` ms (ratio) | `pf128` ms (ratio) | Load `s` | `fp_pk` MB (ratio) | GPU `mJ/t` |
|---|---:|---|---:|---:|---:|---:|---:|
| `mlx_bf16` | `179.32` (`7.20`) | `1.000×` | `6.71` (`1.00×`) | `12.97` (`1.00×`) | `0.063` | `2,518.0` (`1.000×`) | `49.4` |
| `rex4_lbf` | `207.57` (`7.07`) | `1.145× [1.118, 1.170]` | `12.17` (`1.82×` slower) | `19.11` (`1.47×` slower) | `0.326` | `2,030.8` (`0.807×`) | `164.2` |
| `rex3_lbf` | `202.32` (`7.50`) | `1.098× [1.065, 1.132]` | `12.49` (`1.88×` slower) | `21.29` (`1.64×` slower) | `0.276` | `1,923.8` (`0.765×`) | `266.9` |
| `rex4_lex` | `207.51` (`8.90`) | `1.148× [1.128, 1.165]` | `30.27` (`4.50×` slower) | `32.57` (`2.53×` slower) | `0.303` | `2,055.9` (`0.817×`) | `162.3` |
| `rex3_lex` | `193.47` (`4.86`) | `1.069× [1.034, 1.106]` | `31.86` (`4.83×` slower) | `32.87` (`2.51×` slower) | `0.290` | `1,947.1` (`0.773×`) | `267.4` |

### `slot_b`: `Phi-4-mini-instruct`

| Arm | Decode `tok/s` (IQR) | vs MLX BF16 | `pf14` ms (ratio) | `pf128` ms (ratio) | Load `s` | `fp_pk` MB (ratio) | GPU `mJ/t` |
|---|---:|---|---:|---:|---:|---:|---:|
| `mlx_bf16` | `54.35` (`0.47`) | `1.000×` | `19.86` (`1.00×`) | `33.33` (`1.00×`) | `0.230` | `8,081.6` (`1.000×`) | `119.7` |
| `rex4_lbf` | `74.81` (`1.52`) | **`1.380× [1.346, 1.414]`** | `29.67` (`1.49×` slower) | `50.23` (`1.59×` slower) | `0.902` | `6,305.4` (`0.780×`) | `556.0` |
| `rex3_lbf` | `68.15` (`6.95`) | `1.200× [1.102, 1.284]` | `30.44` (`1.53×` slower) | `61.55` (`2.11×` slower) | `0.837` | **`5,950.1` (`0.736×`)** | `878.0` |
| `rex4_lex` | **`74.88`** (`1.68`) | **`1.385× [1.357, 1.404]`** | `82.36` (`4.12×` slower) | `87.72` (`2.63×` slower) | `0.902` | `6,782.9` (`0.840×`) | `558.1` |
| `rex3_lex` | `69.01` (`1.27`) | `1.278× [1.260, 1.305]` | `84.88` (`4.27×` slower) | `89.79` (`2.68×` slower) | `0.843` | `6,502.8` (`0.805×`) | `898.8` |

---

## 5. `PRISM-SPEC` Paired Benchmarks (`pairs=5`, 6 Prompts × 96 tok, `0` Swapouts)

### `slot_a`: `TinyLlama-1.1B-Chat-v1.0`

| Arm | AGG `tok/s` (IQR) | vs MLX BF16 | Code | Math | Prose | Chat | Rust | Explain | `τ` | Load `s` | `fp_pk` MB (ratio) | GPU `mJ/t` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlx_bf16` | `184.75` (`8.34`) | `1.000×` | `181.80` | `185.05` | `184.11` | `184.01` | `185.08` | `182.02` | `1.00` | `0.067` | `2,540.0` (`1.000×`) | `59.8` |
| `spec_e1m7` | `221.71` (`8.80`) | `1.211× [1.172, 1.254]` | `250.50` (`1.291×`) | `233.50` (`1.230×`) | `199.42` | `222.54` | `224.39` | `228.73` | `3.45` | `0.065` | `2,019.8` (`0.795×`) | `213.6` |
| `spec_bs8` | `205.65` (`1.42`) | `1.116× [1.097, 1.134]` | `213.02` (`1.165×`) | `210.35` (`1.150×`) | `205.99` | `203.07` | `201.99` | `197.23` | `3.55` | `0.055` | `1,924.4` (`0.758×`) | `251.2` |

### `slot_b`: `Phi-4-mini-instruct`

| Arm | AGG `tok/s` (IQR) | vs MLX BF16 | Code | Math | Prose | Chat | Rust | Explain | `τ` | Load `s` | `fp_pk` MB (ratio) | GPU `mJ/t` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlx_bf16` | `53.77` (`0.95`) | `1.000×` | `53.49` | `54.07` | `54.00` | `53.18` | `53.96` | `53.64` | `1.00` | `0.232` | `8,223.6` (`1.000×`) | `128.8` |
| `spec_e1m7` | `61.60` (`2.23`) | `1.142× [1.094, 1.183]` | **`81.98` (`1.530× [1.458, 1.618]`)** | `66.73` (`1.237×`) | **`51.52` (0.954×)** | `58.56` | `65.28` | `53.69` | `2.85` | `0.193` | `6,765.1` (`0.823×`) | `444.8` |
| `spec_bs8` | `60.75` (`3.18`) | `1.158× [1.108, 1.215]` | `78.08` (`1.434×`) | `71.32` (`1.289×`) | `63.04` | `57.54` | `57.98` | `55.29` | `4.17` | `0.179` | `6,343.8` (`0.771×`) | `498.1` |

---

## 6. Independent Verifier Verdict — What Generalized vs Honest Limits

**Confirmed Generalized Wins (zero edits on two unseen architectures)**:
1. **Lossless compression & integrity**: `PLW\x01` (`dense` `10.60–10.65 b/w`, `rex4` `12.02–12.03 b/w`, `rex3` `11.23–11.28 b/w`) and `PRISM-SPEC` caches (`e1m7` `12.72–12.74 b/w`, `bs8` `12.02–12.03 b/w`) match seen-model ratios closely, pass `7/7` corruption rejections, fall back cleanly on CSPRNG, restore exact SHA-256 bytes, and map `0` raw weight files.
2. **Decode speedup & DRAM reduction**: `REX-4` (`layer-exact`, **`BIT_IDENTICAL`**) reaches **`1.385× [1.357, 1.404]`** on unseen `Phi-4-mini-instruct` (`74.88 tok/s`, `-16.0%` peak footprint; `level-b-fused` `-22.0%` peak) — exceeding `Qwen2.5-7B`'s `1.367×` — and `1.148× [1.128, 1.165]` on `TinyLlama-1.1B` (`207.51 tok/s`, `-18.3%` peak).
3. **Cold load speed**: Pre-packed `PRISM-SPEC` caches load faster than uncompressed safetensors on both models (`0.179–0.193 s` vs `0.232 s` on `Phi-4-mini`; `0.055–0.065 s` vs `0.067 s` on `TinyLlama`).

**Honest Limits / Veto-Enforced Caveats**:
1. **`level-b-fused` diverges on greedy tokens**: On unseen `Phi-4-mini-instruct`, `rex4_lbf`/`rex3_lbf` diverged (`greedy_match=False`, `top1=15/31`, `max_abs=51.6875`). Never advertise `level-b-fused` as bit-identical; only `layer-exact` and `PRISM-SPEC` passed `0`-diff checks across both blind models.
2. **`PRISM-SPEC` aggregate speedup depends on model size & `lm_head` cost**: Unlike `Qwen2.5-7B` (`1.563× [1.525, 1.618]` aggregate), `PRISM-SPEC` did **not** beat the `1.516×` Shannon wall in aggregate on either smaller blind model (`1.142×–1.158×` on `Phi-4-mini`, `1.116×–1.211×` on `TinyLlama`; only `Phi-4-mini` `code` hit `1.530× [1.458, 1.618]`, while `prose` regressed to `51.52 tok/s`, `0.954×`). On `Phi-4-mini`, **`REX-4` (`74.88 tok/s`) beat `PRISM-SPEC` (`61.60 / 60.75 tok/s`)**.
3. **Prefill & GPU-rail power penalties**: `REX-4` `layer-exact` prefill is `2.5–4.5×` slower than native MLX (`level-b-fused` `1.5–1.9×` slower), and custom GPU bit-unpackers consume **`3.3–7.5×` higher GPU-rail `mJ/tok`** than native MLX BF16 (`gpu_rail_only_ioreport_nj`; excludes CPU/DRAM/ANE).
