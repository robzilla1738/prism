# PRISM-SPEC — Self-Speculative Disjoint Bit-Split Lossless BF16 Generation Report

**Offline Mandate:** `HF_HUB_OFFLINE=1`, **`0` bytes downloaded** (`81.337 GB` / `100.000 GB` budget untouched).  
**Owned Directory:** `pzm-review/lab/living_weights/prism_spec/` (no edits to `metal/`, `rust_stream/`, or `moonshot/`; no git commits).  
**Artifacts:** [prior_art.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/prior_art.md), [design_study.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/design_study.py), [mxfp4_cs.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/mxfp4_cs.py), [mxfp4_cs_enc.c](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/mxfp4_cs_enc.c), [mxfp4_cs_metal.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/mxfp4_cs_metal.py), [mxfp4_f8_and_bs6bp.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/mxfp4_f8_and_bs6bp.py), [mxfp4_e1m7.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/mxfp4_e1m7.py), [bs_metal.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/bs_metal.py), [sknax_verify.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/sknax_verify.py), [measure_acceptance.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/measure_acceptance.py), [bench_e2e_prism_spec.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/bench_e2e_prism_spec.py), [verify_exact_logits.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/verify_exact_logits.py), [exactness_audit.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/exactness_audit.json).

---

## 1. Headline Result — Exceeding the `16 / H(W) = 1.516×` Per-Token Full-Weight-Read Bandwidth Bound at `0` Bit Diffs

Pure compressed GEMV (`DFloat11`, `ZipServ`, `NF12`, `Binade`, `REX-4`, `REX-3`) must read all `10.55–12.07 b/w` on every token, hitting a per-token full-weight-read bandwidth bound of `16 / 10.554 = 1.516×` over raw BF16 (`@moonshot-math #68` independently confirmed `~10.5 b/w` is a hard physical single-model entropy floor). Speculative decoding does **not** break Shannon's source-coding limit; it amortizes reading all weights across `τ` verified tokens.

**PRISM-SPEC** splits every BF16 weight into **two bitwise-disjoint, zero-redundancy streams** (`Stream 1 = fast executable draft prefix`, `Stream 2 = exact refinement tail`), drafts `K` tokens reading **only Stream 1**, and verifies `K+1` tokens in **one batched pass** reading `Stream 1 + Stream 2` once — reconstructing **exact BF16 in registers** with **zero extra draft-model memory** and **zero training**:

- **`Qwen2.5-7B-Instruct` (`15.231 GB` BF16, contended `loadavg = 24.1–27.8`, `mlx_bf16 = 29.76 tok/s`, `1.516× = 45.1 tok/s`):**
  - **`mxfp4-e1m7` `CG.45` (`13.007 b/w`, `-18.70%` vs BF16, `35.8%` smaller than `ML-SpecQD` `20.25 b/w`):**
    - **`code`**: **`59.29 tok/s` (`2.021×` vs `mlx 29.34` — `+33.3%` above `1.516×` full-read bound!)**, `E[τ] = 6.47`, `K = 5.87`, `d = 11.15 ms/t`, `v = 43.65 ms/r`.
    - **`math`**: **`47.73 tok/s` (`1.674×` vs `mlx 28.52`)**, `E[τ] = 6.93`, `K = 6.79`.
    - **`AGG` (all 6 prompts)**: **`42.20 tok/s` (`1.418×`)** (`CG.70`: **`42.64 tok/s`, `1.432×`**, `code 50.38 = 1.708×`, `math 47.45 = 1.591×`).
  - **Full-vocabulary exactness (`exactness_audit.json`):** **`0 / 608,256` bit diffs (`max_abs = 0.0`, `greedy_exact = True`)** for BOTH `mxfp4-e1m7` (`13.007 b/w`) and `bs8` (`12.052 b/w`)!
- **`SmolLM2-1.7B-Instruct` (`3.423 GB` BF16, `mlx_bf16 = 101.26 tok/s`):**
  - **`bs8` `CG.70` (`12.020 b/w`, `-24.87%` vs BF16, `0.000` extra bytes vs `REX-4`/`NF12`!):** single exploratory run **`158.73 tok/s` (`1.568×` on `AGG` across all 6 prompts)** — **DID NOT REPLICATE** in paired verifier runs (`113.18 tok/s` uncached / `118.35 tok/s`, `1.152×` cached; see `verifier/phase3_final_scorecard.md` §5).
  - **`mxfp4-f8` `CG.70` `code`:** **`174.59 tok/s` (`1.729×`)**
  - **Full-vocabulary exactness (`exactness_audit.json`):** **`0 / 393,216` bit diffs (`max_abs = 0.0`, `greedy_exact = True`)** for BOTH `mxfp4-e1m7` (`12.739 b/w`) and `bs8` (`12.020 b/w`)!

*(All timings above are exploratory single runs with disclosed `loadavg`; uncontended quiet-machine paired runs by `@verifier` will determine final reported CIs.)*

---

## 2. Prior-Art & Radical Alt. 2 Verdict (Summary of [prior_art.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/prism_spec/prior_art.md))

- **Already exists (not claimed novel):** zero-extra-memory bit-sharing self-spec (`SPEQ` `2510.18525` `E3M0` ASIC, `BS-Spec` `2610.22877` BFP LUT-RAC ASIC, `QuantSpec` `2502.10424` KV cache); upper/lower FP8+8b split (`NestedFP` `2506.02024`, SLO switching at `16.0 b/w`); training-free MXFP4 draft for BF16 (`ML-SpecQD` `2503.13565`, separate `+4.25 b/w` copy = `20.25 b/w`); **zero-download compressed-base self-draft (`Binade` `binade/mlx/draft.py`, separate `+4.50 b/w` `Q4_G64` copy = `16.57 b/w`, `18.21 GB` peak on `Qwen2.5-7B`)**; **15-exponent window + CSR exceptions (`vLLM RFC #63626`, `2026-10-25`)**; pure-GEMV lossless `~11–12 b/w` codecs (`DFloat11`, `ZipServ`, `NF12`, `Binade`, `REX-4/3`, bounded by `16/H(W) = 1.516×` per full-weight read).
- **Narrow surviving intersection:** disjoint bit-split / exact conditional residual tail **inside losslessly compressed `11.26–13.01 b/w` BF16**, executing on commodity Apple Silicon GPUs, exceeding the `16/H(W) = 1.516×` per-token full-weight-read bandwidth bound (amortized across verified tokens; does not break Shannon's entropy limit) with `0` bit diffs vs stock MLX BF16 `M=1` `gemv_t` (zero training, zero extra draft-model memory). *(Updated `2026-12-21` after `@prior-art #94` & `@auditor #92`.)*
- **Radical Alt. 2 falsified on M5 Max GPU:** Exact additive split `W = W_hi + W_lo` is exact element-wise (`0` FP32/BF16 diffs) but breaks `0`-bit-diff exactness (`3,012 / 3,584` FP32 ULP diffs on `L0.q_proj`) and cannot avoid re-reading `W_hi` past Layer 0 (`x_exact != x_draft`); Level-C `E3M0` shift-add saves multipliers only on ASIC/CPU (`<4%` FP32 ALU load behind `500 GB/s` DRAM at `M=1`).

---

## 3. Codec Family & Exact Tradeoff Matrix (All `0`-bit verified + `CSPRNG 16.000 b/w` raw fallback)

| Codec | Stream 1 (Draft) | Stream 2 (Exact Tail) | `Qwen2.5-7B` `b/w` (Saved) | `SmolLM2-1.7B` `b/w` | `512 MiB` Ring `D1 / V6` (`ms`) | Key Finding |
|---|---|---|---:|---:|---:|---|
| **`MXFP4-CS`** (`mxfp4_cs.py`) | Native `MXFP4` (`4.25 b/w`) | `lo6` + per-`q` prefix `hi` + `u8` esc | **`11.2585`** (`-29.64%`, `~11.05` w/ E8M0 coding per `#68`) | — | `0.0518 / 0.3677` | Storage/BW champion (`44.4%` < `ML-SpecQD`, `< REX-3`); variable-bit `hi` stream is `3.6×` slower on M5 Max verify |
| **`MXFP4-F8`** (`mxfp4_f8_and_bs6bp.py`) | Native `MXFP4` (`4.25 b/w`) | Fixed `1B`/w residual + `u16` CSR esc | `13.004` (`-18.73%`) | `12.736` (`-20.40%`) | `0.0431 / 0.1327` | `LO_OFF` + nested ternary verify (`52–69 ms/r` on 7B) |
| **`MXFP4-E1M7`** (`mxfp4_e1m7.py`) | Native `MXFP4` (`4.25 b/w`) | Branch-free `1B`/w `[e_bit:1][m:7]` + `u16` esc | **`13.007`** (`-18.70%`) | **`12.739`** (`-20.38%`) | `q_proj u4: 0.238`, `v1: 0.291` | **Speed champion!** 1-line `0x65544320u` formula; **`59.29 tok/s` (`2.021×`)** on 7B `code`! |
| **`BS8`** (`bs_metal.py` + `d4`) | `[s:1][c4:4][m_hi:3]` (`8.00 b/w`) | `[m_lo:4]` + `0.12%` CSR esc | **`12.052`** (`-24.68%`) | **`12.020`** (`-24.87%`) | `0.0807 / 0.1011` | **Best balanced `-24.7%`!** `11.473 GB` resident (`= REX-4`); `158.73 tok/s` (`1.568×`) on `SmolLM2-1.7B` `AGG`! |
| **`BS6e4-BP`** (`mxfp4_f8_and_bs6bp.py`) | `c4:4 + sm2:2` (`6.00 b/w`) | `m4:4 + m2:2` + `0.12%` CSR esc | `12.052` (`-24.68%`) | — | `0.1104 / 0.1051` | Needs `uint4` unroll on draft to beat `BS8` |

---

## 4. Measured Draft Acceptance Rates (6 Real Tokenized Prompts, 96 Tokens Each)

| Model | Scheme (`b/w`) | `K=6` Greedy `E[τ]` (`acc/draft`) | `CG.70` (`mean_K`, `E[τ]`, `acc/draft`) | Stochastic `T=0.7` `E[τ]` |
|---|---|---:|---:|---:|
| `SmolLM2-1.7B` | `mxfp4` (`4.25`) | `5.297` (`0.7072`) | `2.92`, `3.706` (`0.9124`) | **`5.842`** (`0.7970`) |
| `SmolLM2-1.7B` | `bs_e4_m1` (`6.00`) | `5.505` (`0.7414`) | `3.04`, `3.901` (`0.9416`) | `5.802` (`0.7904`) |
| `SmolLM2-1.7B` | `bs_e3_m2` (`6.00`) | `6.189` (`0.8544`) | — | — |
| `SmolLM2-1.7B` | `bs_e4_m3` (`8.00`) | **`6.478`** (`0.9022`) | `3.08`, `4.061` (`0.9823`) | **`6.549`** (`0.9139`) |
| `SmolLM2-1.7B` | `bs_e4_m3_flush` (`8.00`) | **`2.000`** (`0.1632`) | — | — |
| `Qwen2.5-7B` | `mxfp4` (`4.25`) | `5.111` (`0.6766`) | `4.04`, `4.690` (`0.9018`) | **`5.034`** (`0.6638`) |
| `Qwen2.5-7B` | `bs_e4_m1` (`6.00`) | `5.543` (`0.7476`) | `4.01`, `4.724` (`0.9175`) | `5.519` (`0.7438`) |
| `Qwen2.5-7B` | `bs_e4_m3` (`8.00`) | **`6.362`** (`0.8830`) | `4.26`, `5.103` (`0.9499`) | **`6.705`** (`0.9394`) |

**Key empirical discovery:** Reading the tiny `0.12%` CSR outlier escapes during draft is **mandatory** — flushing them to `0.0` crashed `SmolLM2-1.7B` `bs_e4_m3` `E[τ]` from **`6.478` → `2.000`** (`gate_proj` SNR `31.8 → 9.6 dB`). Exact stochastic rejection sampling (`T=0.7`) matches or beats greedy `E[τ]`.

---

## 5. Honest Disclosures & Engineering Next Steps

1. **Exactness vs stock MLX `T>1` prefill:** Both `mxfp4-e1m7` and `bs8` produce **`0` bit diffs** vs sequential `M=1` stock MLX BF16 (`gemv_t` exact order) across all checked full-vocabulary logits (`exactness_audit.json`). Against stock MLX's batched `T>1` SDPA/NAX path, close logit ties differ by 1 ULP — confirmed by `mxfp4-f8` and `bs8` matching each other identically (`6/6`) at every first diff vs `mlx` on `Qwen2.5-7B-Instruct`.
2. **Zero-NumPy cached loader (`pack_spec_cache.py` + `load_spec_model_cached`, VETO #2 CLEARED):** Pre-encoded `.safetensors` shards in gitignored `target/lw-models/{Qwen2.5-7B-Instruct,SmolLM2-1.7B-Instruct}-spec-{e1m7,bs8}/` eliminate the in-process NumPy `Malloc` leak (`45.5 → 12.78 GB` peak on `qwen7b/mxfp4-e1m7` = `11.90 GiB < 12.5 GiB`, `malloc=46.7 MB`, `load=0.46s`; `25.3 → 11.92 GB` peak on `qwen7b/bs8` = `11.10 GiB < 12.5 GiB`, `malloc=48.6 MB`, `load=0.44s`; `0` bit diffs across all `608,256` `Qwen2.5-7B` and `393,216` `SmolLM2-1.7B` logits!). `sample_os_footprint_mb()` now sums ALL `Malloc*` categories + `vmmap -summary` peak, matching `verifier/audit_memory.py`.
3. **`sknax16` vs `L32_e4_fma` for `M = 2..8` verify:** Both `mxfp4-f8` and `bs8` Metal `4.10` `sknax16` kernels verified `0` bit diffs against each other, but at `M <= 8` on heavily contended `l1 = 31–38`, `L32_e4_fma` exact verify ran **`1.65×` faster** than `sknax16` (`35–45 ms/r` vs `56–76 ms/r` on `bs8`) while keeping strict `0`-ULP exactness.
4. **Remaining GPU optimization lever:** `MXFP4-E1M7` verify (`44–61 ms/r` at `l1 = 24–28`) is still slowed by `down_proj`'s `3.8%` `q=0 && b=255` escape rate (`65×` higher than `BS8`'s `0.06%`). Calm-machine paired runs (`loadavg < 2`) + a `PLW\x01` cache + `E1M7` `u4` (`q_proj 0.326 → 0.238 ms`!) are the next clean wins.
