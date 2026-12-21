# Prism Living Weights (Adaptive Execution): One-Page Technical Brief

**Date:** `2026-12-21` | **Hardware:** Apple M5 Max (`applegpu_g17s`, 128 GiB unified RAM, macOS `27.2.1`, `mlx==0.33.0`) | **Weights Downloaded:** `0 B` during adaptive campaign (`28.553 / 100.000 GB` cumulative mission ledger)

---

### 1. Core Question & Honest Outcome
*"Can a model decide how much of its own stored information to read to produce an exact answer?"*

- **For bit-identical matrix outputs (Contract B) via progressive prefix reading — NO.** Ziv-style BF16 rounding-bin certification (`bf16_rn(L) == bf16_rn(U)`) certified **`0.00%`** early across all 4 tested models (`SmolLM2-135M/1.7B`, `Qwen2.5-0.5B/7B`), all layers (`lm_head`, `q_proj`, `down_proj`), and all prefixes `4.25–14.0 b/w`. The `√K` Cauchy-Schwarz slack (`√3584 ≈ 60 ≈ 5.9 bits`) plus average rounding-bin width (`~0.25 ULP`) forces reading nearly all 16 bits.
- **Beyond `lm_head` inside the transformer (`exp2_beyond_lmhead.py`, 28L `7B` / 24L `1.7B`) — NO.** All 3 interior exact-skipping mechanisms hit mathematical/oracle walls: (i) **Last-`k`-layer suffix** (`k=1..4`, `INT6–INT12`): `100.0%` survivors (`~3×10³–4×10⁴` relative radius at `k=1`, `~10¹⁰` at `k=2`, `OVF` at `k=4`); (ii) **SwiGLU dead neurons**: `0.0000%` exact/FTZ zero across all layers (min `gate = -35.0/-39.5` vs MLX `exp`-overflow `-88.7` / exact-real FTZ `-91.9` / exact zero `-97.5`), `0.0000–0.0005%` `INT6`-certified sub-ULP (*optimistic `med_ulp` oracle bound: `0.17%/0.005%`*); (iii) **Exact KV-page Contract-B** (`ctx=2K/8K/32K`, `B=64`): `0.00% / 0.02% / 0.23%` certified (`+0.79–1.56%` metadata → net negative; `ORACLE_page = 1.15% / 2.07% / 3.02%`, `≤1.0035×` e2e at `32K`, though 1 sharp head hit `73.6%`).
- **For exact next-token greedy decisions (Contract A) on `lm_head` — YES, sharply — though Amdahl-capped.** Power-of-2 aligned `INT6_g32_e8m0` prunes **`99.5–99.95%`** of `Qwen2.5-7B` vocab rows (`6.34 b/w` read vs `16.0 b/w` BF16; `1.62–1.84×` faster `lm_head` kernel), cutting total model `lm_head` traffic by `~60%`, **but** `lm_head` is only `8.8%` of `7B` decode time (`1.096×` oracle e2e cap; `15.1%` / `1.177×` on `0.5B`).
- **Two bigger real-silicon breakthroughs:** (1) Byte-aligned **`BA12-G4 + (float)as_type<bfloat>`** eliminated an undocumented **M5 Max `GPUPH P13` DVFS cliff** triggered by bit-unpacking ALU density, slashing GPU-rail energy **`2.75×–3.45×`** vs `REX-4` at `0` bit diffs. (2) Pairing a **disjoint self-speculative prefix** with exact register reconstruction exceeds the `16 / H(W) = 1.516×` per-token full-weight-read bandwidth bound inside **`< 12 GiB`** with zero extra draft-model download.

### 2. Strongest Mechanism & Empirical Finding
1. **DVFS-Quiet Exact Decoding (`BA12-G4 + (float)bfloat`):** Replacing variable-width nibble/escape SWAR unpacking (`REX-4`: `~8 ops/w` + `16× simd_any/popcount`, driving `P13 = 77.3%`) with byte-aligned `uint4+uint2` loads and native `(float)as_type<bfloat>` drops `P13` to **`3.0%`** and GPU-rail energy from `982.8 → 284.8 mJ/t` (low-load `p0..p4`, `0/65,536` bit diffs, `CSPRNG 16.0 b/w` raw fallback).
2. **Unified `E8M0` Disjoint Grid Alignment (Draft + Contract-A `lm_head`):** A power-of-2 shared exponent `E_b` aligns uniform sign-magnitude bins directly with BF16 exponents (`0` escapes on all nonzero bins `mag ≥ 1`), lowering conditional tail entropy **`-1.65 b/w`** vs BF16-scaled `INT6` (`Qwen2.5-7B lm_head`: **`11.854 b/w` packed zero-dup disk = `807.6 MB`** vs `1,090 MB` BF16; `~6.34 b/w` read). Exact MLX `argmax` subnormal FTZ (`mx.argmax([0.0, 0x007f]) == 0`) was caught empirically and guarded (`|L_best| < 2^-126` fallback).

### 3. Worked Example (Real `Qwen2.5-7B-Instruct` `lm_head.weight[0, 0:32]`)
Group 0 has `max_biased_exp = 121` → shared `E_b = 121 - 4 = 117` (`scale = 2^-10 = 0.0009765625`), half-up `qmag = clamp(floor(|w|/scale + 0.5), 0, 31)`, group residual `‖r‖_2 = 0.001687`:
- **Col 5 (`0xbcd0 = -0.025390625`):** `s=1, qmag=26` → `ŵ = -26/1024 = -0.025390625` (`|err|=0`). Exact offset `b = 4` fits in **`3` bits** (`SM6_LENS[26] = 8`). Reconstructs **`0xbcd0`** exactly (`0` diffs).
- **Col 1 (`0xbbd3 = -0.006439209`):** `s=1, qmag=7` → `ŵ = -7/1024 = -0.006835938` (`|err|=0.000397`). Exact offset `b = 3` fits in **`5` bits** (`SM6_LENS[7] = 32`). Reconstructs **`0xbbd3`** exactly (`0` diffs).
- **Pruning step:** Compute `ŷ_i` in FP32, inflate `rad_i = ‖r_i‖_2 ‖x‖_2 + γ_117(‖w_i‖_2+‖ŵ_i‖_2)‖x‖_2 + 2·10^-37` using `nextup_f32`/`nextdown_f32`, map `[Lb_i, Ub_i] = (bfloat)(ŷ_i ∓ rad_i)` with FTZ guard, pick lowest-index max `L_best` (`best_idx`), and **skip** every row with `Ub_i < L_best` (or `Ub_i == L_best && i > best_idx`). On `math`, only **`~3 / 152,064`** rows (`0.002%`) read the exact tail; any non-finite/overflow/FTZ flag triggers dense exact fallback (`100%` sound, `18/18` adversarial cases pass).

### 4. Measured Results (`@auditor #123` 10-Pair `Qwen2.5-7B-Instruct`, 6 Prompts × 64 tok)*
*(Exploratory Cycle 2 `pairs=10`, flagged external-load `contaminated: true`; **update with Cycle 3B final/sealed numbers when landed.**)*

| Arm (Contract) | Disk `b/w` | `agg tok/s` | Geomean `[95% CI]` | Peak OS `fp` | GPU-rail `mJ/t` (`P13%`) |
|---|---:|---:|---|---:|---:|
| `mlx_bf16` (`0.33.0`, Ref) | `16.000` | `32.99` | `1.000×` | `14.62 GiB` | `205.6` (`0.8%`) |
| `binade_r4_official` (`0.32.2`, B) | `12.072` | `40.19` | `1.203× [1.183, 1.225]` | `13.75 GB (>12.5)` | — |
| `binade_sd4_official` (`0.32.2`, **FAILS A&B**) | `16.572` | **`57.19`** | `1.732× [1.686, 1.792]` | `16.96 GiB` | — |
| `nf12_official` (`0.32.4`, **FAILS A&B**) | `12.052` | `44.34` | `1.321× [1.297, 1.342]` | `15.20 GB (>12.5)` | — |
| **`ba12_g4_lex`** (Mech 1, **B: `0` diffs**) | `12.028` | `42.95` | `1.296× [1.282, 1.309]` | **`11.78 GiB`** | **`284.8` (`3.0%`)** |
| **`prism_spec_e1m7`** (frozen, **B: `0` diffs**) | `13.007` | **`54.38`** | `1.626× [1.583, 1.671]` | **`11.86 GiB`** | `849.8` (`8.9%`) |
| `dyad_int5spec_adapt` (HOLD, **A: 6/6**) | `13.522` | `53.49` | `1.632× [1.572, 1.695]` | `12.61 GiB (>12.5)` | `803.8` (`14.6%`, `6.26 GB/t`) |

*Slots reserved for Cycle 3B:* `[PRISM-ADAPT v2 Qwen2.5-7B 10-pair]` · `[Sealed 3-Family Unseen Evaluation]` · `[Ablation Delta Confirmations]`.

### 5. Predecessors Credited Honestly (`PROVENANCE_AND_PRIOR_ART.md`)
No claim of algorithmic novelty is made for individual pillars: **`05yuki/LLM-Fold12` (`vLLM #63626`)** predates `REX-4`'s 15-exp window + escape `15`; **`dphnAI/nf12`** & **`cenconq25/Turbo-Lossless`** predate byte-aligned 12-bit decoding; **`GuyShafir/binade` (`draft.py`)**, **`SPEQ` (`2510.18525`)**, **`BitNest` (`2610.02800`)**, **`BS-Spec` (`2610.22877`)**, **`ML-SpecQD` (`2503.13565`)**, and **`NestedFP` (`2506.02024`)** predate zero-download / bit-split self-speculation; **`SpecPilot` (`2611.02501`)**, **`US10489468B2`**, **`FEXIPRO`**, and **`LEMP`** predate Cauchy-Schwarz `lm_head` pruning; **`Punica`/`S-LoRA`/`DeltaServe`** predate multi-LoRA serving. *(Technical search only — not legal FTO.)*

### 6. Strongest Counterexamples & Unverified Limits
- **Contract-B Ziv wall:** `0.00%` certified early (`≤ 14 b/w`).
- **Exact prefill `≤ 1.05×`:** Open (`direct-nax` hits `1.11×` on `M=14` but fails Contract A `4/6` due to MLX `M`-dependent reduction order; `layer-exact` is `~3.8×` slower).
- **Raw speed vs unconstrained RAM:** `binade_sd4_official` is faster than Cycle 2 Prism (`57.19` vs `54.38 t/s`) at `16.96 GiB` (`+5.1 GiB`), failing Contract A & B vs sequential `M=1`.
- **Two-counter `dyad_int5spec_adapt` HOLD:** Exceeded `12.5 GiB` (`12.61 GiB`), `8–10` fallbacks/run, `P13 = 14.6%`; `exact_merge_nax` (`11.61 GiB`, `32.7 agg t/s`) is `1-ULP` near-exact, NOT Contract B.
- **Unverified hardware measurements:** **`whole_system_power = UNVERIFIED_UNPRIVILEGED`** (macOS `27.2.1` freezes `DRAM0`/`CPU`/`ANE` `IOReport` channels); **physical 16 GB Mac capacity = `UNVERIFIED`** (tested under `12.5 GiB` cap on `128 GiB` M5 Max); `TinyLlama-1.1B` & `Phi-4-mini` are now **dev evidence** (sealed 3-family evaluation pending Cycle 3B).
