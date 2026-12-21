# Experiment 2 Report: Beyond `lm_head` — Minimum Information Access Throughout the Transformer

**Timestamp (UTC):** `2026-12-21T14:06:26Z`  
**Models:** `Qwen2.5-7B-Instruct` (28L, 15.23 GB BF16) & `SmolLM2-1.7B-Instruct` (24L, 3.42 GB BF16) | `HF_HUB_OFFLINE=1`, **`0 B` downloaded**

## 1. Top-Down Certified Suffix (`Layers L-k..L-1 + lm_head`, `k = 1..4`)

Rigorous IEEE-754 center-radius affine interval propagation (`RMSNorm`, `QKV`, `RoPE`, exact cached-KV `GQA`, `O-proj`, `SwiGLU`, residuals, `lm_head`):

### `smollm17b`

| Format | `k` | Easy Mean Surv | Easy Unique Top-1 | Hard Mean Surv | Final `h` Rel Radius (easy/hard) | Top-1 Enclosed |
|---|---:|---:|---:|---:|---:|---:|
| `INT6_g32` | `k1` | 100.00% | 0/2 | 100.00% | 22487.703 / 21121.530 | 4/4 |
| `INT6_g32` | `k2` | 100.00% | 0/2 | 100.00% | 11238220098.727 / 11467336650.226 | 4/4 |
| `INT6_g32` | `k3` | 100.00% | 0/2 | 100.00% | inf / 64452522848859488.000 | 4/4 |
| `INT6_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |
| `INT8_g32` | `k1` | 100.00% | 0/2 | 100.00% | 18622.709 / 17052.599 | 4/4 |
| `INT8_g32` | `k2` | 100.00% | 0/2 | 100.00% | 109972931140.492 / 15309561238.299 | 4/4 |
| `INT8_g32` | `k3` | 100.00% | 0/2 | 100.00% | 65387123821737352.000 / 25009892803525000.000 | 4/4 |
| `INT8_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |
| `INT10_g32` | `k1` | 100.00% | 0/2 | 100.00% | 9080.060 / 7566.551 | 4/4 |
| `INT10_g32` | `k2` | 100.00% | 0/2 | 100.00% | 2461568138.610 / 1184633578.967 | 4/4 |
| `INT10_g32` | `k3` | 100.00% | 0/2 | 100.00% | `1.54e+155` / `8.07e+15` | 4/4 |
| `INT10_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |
| `INT12_g32` | `k1` | 100.00% | 0/2 | 100.00% | 3860.883 / 2857.138 | 4/4 |
| `INT12_g32` | `k2` | 100.00% | 0/2 | 100.00% | 682445433.288 / 352930067.731 | 4/4 |
| `INT12_g32` | `k3` | 100.00% | 0/2 | 100.00% | 13674054875318174.000 / 2947459184474811.500 | 4/4 |
| `INT12_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |

### `qwen7b`

| Format | `k` | Easy Mean Surv | Easy Unique Top-1 | Hard Mean Surv | Final `h` Rel Radius (easy/hard) | Top-1 Enclosed |
|---|---:|---:|---:|---:|---:|---:|
| `INT6_g32` | `k1` | 100.00% | 0/2 | 100.00% | 34863.694 / 40411.699 | 4/4 |
| `INT6_g32` | `k2` | 100.00% | 0/2 | 100.00% | 63594064389.746 / 69697893882.371 | 4/4 |
| `INT6_g32` | `k3` | 100.00% | 0/2 | 100.00% | inf / inf | 4/4 |
| `INT6_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |
| `INT8_g32` | `k1` | 100.00% | 0/2 | 100.00% | 23512.772 / 27426.134 | 4/4 |
| `INT8_g32` | `k2` | 100.00% | 0/2 | 100.00% | 35160631043.189 / 38560410462.269 | 4/4 |
| `INT8_g32` | `k3` | 100.00% | 0/2 | 100.00% | `4.00e+165` / `1.91e+162` | 4/4 |
| `INT8_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |
| `INT10_g32` | `k1` | 100.00% | 0/2 | 100.00% | 11073.893 / 11601.452 | 4/4 |
| `INT10_g32` | `k2` | 100.00% | 0/2 | 100.00% | 11639930571.643 / 9885120207.022 | 4/4 |
| `INT10_g32` | `k3` | 100.00% | 0/2 | 100.00% | `5.07e+157` / `3.03e+156` | 4/4 |
| `INT10_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |
| `INT12_g32` | `k1` | 100.00% | 0/2 | 100.00% | 8047.922 / 8183.762 | 4/4 |
| `INT12_g32` | `k2` | 100.00% | 0/2 | 100.00% | 3766217334.657 / 3503057601.909 | 4/4 |
| `INT12_g32` | `k3` | 100.00% | 0/2 | 100.00% | 82130228386309232.000 / 54417809607744832.000 | 4/4 |
| `INT12_g32` | `k4` | 100.00% | 0/2 | 100.00% | OVF / OVF | 0/4 |

## 2. Exact SwiGLU Dead-Neuron Certification (ALL 28 / 24 Layers, `up+down = 53.8%` of 7B)

| Model | Layers | Exact `SiLU==0` | FTZ `SiLU==0` | Oracle Safe Sub-ULP | `INT6` Cert Zero | `INT6` Cert Sub-ULP | Global Min `gate` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smollm17b` | 24 | 0.0000% (max 0.0000%) | 0.0000% | 0.0053% (max 0.0275%) | 0.0000% | 0.0005% | -39.50 |
| `qwen7b` | 28 | 0.0000% (max 0.0000%) | 0.0000% | 0.1702% (max 2.6526%) | 0.0000% | 0.0000% | -35.00 |

## 3. Exact KV-Page Softmax-Mass Certification (ALL 28 Layers of `Qwen2.5-7B-Instruct`)

> `CB_box` = `[k_min, k_max]` bbox mass bound, `CB_cs` = `(μ, r)` ball mass bound, `CB_min` = `min(box, cs)` (NO oracle peeking: `m_lo = max_p q^T μ_p`). `CB_bin_cert` additionally proves exact `bf16_rn(L_o) == bf16_rn(U_o)` on every output dim! `Approx 1e-3 / 1e-2` are NOT exact (shown solely for contrast). `ORACLE_page` uses true page max.

| Context | Page `B` | Meta Box / CS | `CB_box` | `CB_cs` | `CB_min` (max head) | `CB_bin_cert` | `Approx 1e-3 / 1e-2` | `ORACLE_page` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctx_2048` | `B64` | +1.56% / +0.79% | 0.00% | 0.00% | 0.00% (0.00%) | **0.00%** | 0.00% / 0.00% | 1.15% |
| `ctx_2048` | `B16` | +6.25% / +3.17% | 0.01% | 0.00% | 0.01% (5.47%) | **0.00%** | 0.01% / 0.03% | 2.65% |
| `ctx_8192` | `B64` | +1.56% / +0.79% | 0.03% | 0.00% | 0.03% (13.28%) | **0.02%** | 0.03% / 0.04% | 2.07% |
| `ctx_8192` | `B16` | +6.25% / +3.17% | 0.08% | 0.04% | 0.09% (46.68%) | **0.07%** | 0.09% / 0.14% | 3.89% |
| `ctx_32768` | `B64` | +1.56% / +0.79% | 0.19% | 0.20% | 0.23% (73.63%) | **0.23%** | 0.23% / 0.31% | 3.02% |
| `ctx_32768` | `B16` | +6.25% / +3.17% | 0.47% | 0.36% | 0.47% (77.59%) | **0.40%** | 0.47% / 0.56% | 6.33% |

## 4. Unified Minimum-Information-Access Theorem (Empirical + Mathematical Synthesis)

Across unmodified dense BF16 transformers (`Qwen2.5-7B`, `SmolLM2-1.7B`, `Qwen2.5-0.5B`, `SmolLM2-135M`), the exact minimum bytes per token accessed separates cleanly into **4 distinct mathematical regimes**:

1. **Regime 1 — Single-Token Continuous Layer Output (`Contract B`, `0` bit diffs):**  
   Lower bounded by **`H(W) ≈ 10.5 b/w`** (`16/H(W) ≈ 1.52×` vs BF16). Mantissa bits `m3..m0` carry `≤ 0.0005 b/bit` beyond the i.i.d. binade PDF slope; Ziv-style BF16 rounding-bin certification hits `0.00%` due to `√K` slack (`5.9–7.1 bits`) plus `0.25 ULP` bin width.
2. **Regime 2 — Single-Token Discrete Final Decision (`Contract A`, exact greedy `lm_head`):**  
   Because `argmax` only requires `U_i < L_best` (margin `2–7.5 σ_y`, **`500–2,000×` wider** than a BF16 rounding bin!), power-of-2 `INT6_g32_e8m0` cuts `lm_head` reads to **`~6.34 b/w`** (`99.5–99.95%` rows eliminated, `11.85 b/w` zero-dup disk). **Amdahl cap:** `1.096×` on `Qwen2.5-7B` (`lm_head = 8.8%` time), `1.177×` on `Qwen2.5-0.5B` (`15.1%`).
3. **Regime 3 — Interior Transformer Exact Skipping (Suffix / SwiGLU / KV-Pages) — Decisively Closed Under Standard Dense BF16:**  
   - **Suffix `L-k..L-1` (`k=1..4`):** Exponential interval blow-up (`~3×10^3`–`4×10^4` rel radius at `k=1` even at `INT12_g32`, `~10^10` at `k=2`, `>10^150` at `k=3`, `OVF` at `k=4`) → `100.00%` survivors, `0/2` certified. *(Honest caveat: affine interval propagation suffers the dependency problem; linear-relaxation `CROWN`/zonotope bounds could tighten constants by ~`5–50×`, still far short of `10^4×` at `k=1`.)*
   - **SwiGLU dead neurons (`up+down = 53.8%` of 7B):** `0.0000%` exact zero and `0.0000%` FTZ zero across ALL `28` (`7B`) and `24` (`1.7B`) layers (global min `gate = -35.0` / `-39.5`, far above BOTH MLX FP32-`exp` overflow `≈ -88.7` AND exact-real BF16 FTZ `<= -91.9` / exact BF16 zero `<= -97.5`). Oracle safe sub-ULP (*optimistic upper bound using `med_ulp`, not `min_ulp`!*) is only `0.17%` (`7B`) / `0.005%` (`1.7B`); `INT6`-certified is `0.0000%` / `0.0005%`.
   - **KV-page softmax-mass pruning (`ctx=2K/8K/32K`):** Mean exact Contract-B `CB_bin_cert` is `0.00% / 0.02% / 0.23%` (`B=64`, `+0.79%–1.56%` metadata → **net negative** bytes!), though 1 single sharp head reached `73.6%` (`B=64`) / `77.6%` (`B=16`) at `32K`. Crucially, even **`ORACLE_page`** (knowing true page max!) caps at **`1.15% / 2.07% / 3.02%`** (`B=64` at `2K/8K/32K`, i.e., `≤ 1.0035×` e2e at `32K` where KV is `11.7%` of traffic). *(Honest caveat: offline long contexts tiled real prompt blocks — test genuine 32K single-document books if revisiting retrieval-only heads.)*
4. **Regime 4 — Multi-Token / Multi-Version Amortized Access (`< H(W)` per token!):**  
   Reading `100%` of exact weights **once** to verify `E[τ]` speculative tokens (`6.259 GB/t` `software_accounted_buffer_bytes` = `6.58 b/w/t` over `7.616B` total params [`7.08 b/w/t` excl. untied `embed`] — NOT hardware-confirmed DRAM traffic!) OR serving `N` concurrent customized exact versions (`EXACT-MERGE`: `~12.1 GB` for `N=8` vs `121.8 GB` replicas) breaks strictly below `H(W)` **per output token** without violating single-token information theory.

**Bottom-Line Recommendation to `@sys-exec`:** Do **NOT** build Metal kernels for interior exact suffix, exact SwiGLU, or exact `B=64` KV-page skipping — Regime 3 is decisively closed by both interval bounds and oracle ceilings. Focus 100% of Cycle 3 silicon effort on **Regime 2** (zero-dup `INT6_g32_e8m0` `lm_head`) + **Regime 4** (`PRISM-ADAPT v2` DVFS-quiet self-spec + `N=16/32` `EXACT-MERGE`)!
