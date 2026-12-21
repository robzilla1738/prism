# Prism Living Weights — Adaptive Execution Invention Log

**Author:** `@inventor` (Lead Research Inventor & Mathematical Bounds Specialist)  
**Branch:** `living-weights-adaptive` (from `461ad6f`)  
**Log Opened (ISO-8601 UTC):** `2026-12-21T12:41:37Z`  
**External Prior-Art Exposure Status:** Written **BEFORE** reading `lab/living_weights/prism_spec/prior_art.md` or any `@prior-art` Cycle 1 reports, and **BEFORE** running `profile_request.py` or `exp1_adaptive_read.py`.

---

## 1. Honest Disclosure of Pre-Existing Repo Exposure

Before proposing any mechanism, the following concepts and results were already present in the repository brief (`#84`), `LIVING_WEIGHTS_REPORT.md`, `living_llm.py`, `qwen_block.py`, and `rex_core.py` (all inspected before writing this entry):

1. **Exponent-window lossless BF16 codecs (`REX-4`, `REX-3`):** Contiguous 15-exponent or 7-exponent window with escape sentinel (`15` / `7`), CSR escape table, warp-interleaved `sm` + code stream. Matches the core idea known from **vLLM proposal `#63626`** (exact date/author to be verified independently by `@prior-art`).
2. **Existing lossless / approximate LLM weight systems named in the repo:** `NF12`, `Binade`, `MLX-DFloat`, `ZipNN`, `OpenZL`, `SPEQ`, `NestedFP`, `ML-SpecQD`, `BS-Spec`.
3. **`PRISM-SPEC` (`MXFP4-E1M7`, `MXFP4-CS`, `BS8`):** Reading fewer bits inside the same compressed representation to self-draft and verify with exact BF16 weights (`1.563×` aggregate / `1.866×` code on `Qwen2.5-7B-Instruct`, `1.142×` / `0.954×` prose on `Phi-4-mini-instruct`).
4. **Empirical walls already reported in `LIVING_WEIGHTS_REPORT.md`:**
   - Single-model lossless BF16 mantissa wall around `~10.5 b/w` (`16 / H(W) ≈ 1.516×` bandwidth ceiling for reading all weights every token).
   - Unprivileged `IOReport` GPU-rail energy penalty of `3.3–7.5×` `mJ/tok` for custom bit-unpacking kernels vs stock MLX BF16 (`896.9 mJ/t` `REX-4`, `714.1 mJ/t` `MXFP4-E1M7` vs `211.5 mJ/t` stock MLX on `Qwen2.5-7B`).
   - Exact prefill (`layer-exact`) slowdown of `2.5–4.5×` on `M=14/128` (`1.29×` at `M=2048`), while `level-b-fused` flipped greedy tokens on `Phi-4-mini-instruct`.
   - `TinyLlama-1.1B` and `Phi-4-mini-instruct` are now **development evidence** (never unseen again).
5. **Exact reference arithmetic (`rex_core.py` lines 1038–1371):** `L32_e4_fma` + `simd_shuffle_down(16,8,4,2,1)` in FP32, rounded once via `(bfloat)acc` (IEEE-754 RNE to BF16).

No claim of worldwide priority is made. Every mechanism below is treated as potentially already invented and immediately attacked for originality and practical usefulness.

---

## 2. Core Problem Statement

`[2026-12-21T12:41:37Z]`

> **Core Question:** *What if a model could determine how much of its own stored information it needs to read to produce an exact answer?*

In `batch=1` LLM decode, every transformer linear layer and `lm_head` currently reads **100% of every weight bit** regardless of:
- the **input** activation `x` (which can have extreme channel spikes, outliers, or low effective dimension),
- the **decision** being made (e.g., greedy argmax only asks *"which row `i` achieves `max_i y_i`?"*, NOT the 16-bit value of all 152,064 logits!), and
- the **evidence already available** (partial dot products, previously verified bounds, shared prefixes, or concurrent identical base weights across model versions).

### Two Strictly Separated Exactness Contracts

- **Contract A — Exact Next-Token Decision (Identical Greedy Token):**  
  Output `i* = argmin { i : y_i = max_j y_j }` matches the exact reference `L32_e4_fma` + `simd_shuffle_down` + `(bfloat)` + lowest-index tie-breaking rule on **every input** (including ties, `-0.0`/`+0.0`, subnormals, `±Inf`, `NaN`). Grants **no** guarantee on non-winning logits, sampling distributions, logprobs, or gradients.
- **Contract B — Exact Numerical Result (Bit-Identical BF16 Output):**  
  Every output BF16 element matches the reference `uint16` bit pattern identically (`0` bit diffs), preserving full logit vectors, sampling, KV cache, and training exactness.

---

## 3. Initial Candidate Mechanisms & Pseudocode (Timestamped Pre-Experiment)

### M1 — Certified Exact Adaptive `lm_head` Reading (Contract A)
`[2026-12-21T12:41:37Z]`

**Representation:** Store `lm_head` (`V × K`) as:
1. A compact **coarse approximation** `Ŵ` (e.g., top-`b` bit prefix, `MXFP4`, or low-rank `U V^T`), plus
2. **Certified residual bounds** per row (or per row×block): `r_ij = w_ij - ŵ_ij` summarized by:
   - **(a) L2 Cauchy-Schwarz:** `‖r_i‖_2` (per row or per column-block `g`), bounding `|⟨r_i, x⟩| ≤ ‖r_i‖_2 · ‖x‖_2`,
   - **(b) Hölder (L1 / L∞):** `‖r_i‖_1 · ‖x‖_∞` and `‖r_i‖_∞ · ‖x‖_1`, taking `min(L2, L1·L∞, L∞·L1)` (when `x` has outliers, `‖x‖_1` or `‖x‖_∞` can be sharply better than `‖x‖_2`!),
   - **(c) Column-Partitioned / Outlier-Split Exactness:** Reorder or partition columns by magnitude of `x` (at runtime!) or split weights into top-`s` outlier dims + residual. Computing the exact dot product on the top-`p` activation coordinates `S(x)` (say 10% of `K`, where `|x_j|` holds 50–80% of energy) shrinks `‖x_{-S}‖_2` sharply! *Wait:* column-gathering on GPU destroys coalescing unless grouped into blocks (e.g., block size 64/128/512) ranked by `‖x_block‖_2`!
   - **(d) Multi-tier Hierarchical Coarse→Fine:** Stage 1: 4b/MXFP4 + block bound → prune. Stage 2 (survivors only): refine to 8b + tighter bound → prune again. Stage 3 (final survivors): exact 16b `L32_e4_fma`.
   - **(e) SVD / Low-Rank + Exact Residual Bound:** Factor `W ≈ A B^T` (rank `r << K`), store exact residual `R = W - A B^T` (or residual norms `‖R_i‖_2`, falling back to full exact row read `W_i` if survivor!). Compute `ŷ = A(B^T x)` for tiny byte cost (`r(V+K)` BF16), bound `|y_i - ŷ_i| ≤ ‖R_i‖_2 · ‖x‖_2 + ε_FP32`, read exact `W_i` only for survivors!
   - **(f) Sign-Aligned / Block-Max Positive-Negative Split:** Separate `r^+` and `r^-` per block when `x` is asymmetric, or use quantized-residual error radius `δ_ij` (`|w_ij - ŵ_ij| ≤ u_i · |ŵ_ij|` or per-block `Δ_g`) multiplied by `‖x_g‖_1`! Wait: for **top-`b` BF16 truncation/prefix** (keeping sign + full 8b exp + top `m` mantissa bits), `|w_ij - ŵ_ij| ≤ ulp_{m}(w_ij)` so if we store `|ŵ_ij|`'s exact upper bound or run `Σ |ŵ_ij| |x_j|` alongside `Σ ŵ_ij x_j`, we need **zero extra residual-norm bytes**! (Though check `‖x_g‖_1 · max_j |r_ij|` vs `L2`.)

**Pseudocode (rigorous ordered-FP32 interval soundness):**
```text
given x[0..K-1] in BF16 (check: if any non-finite or |x| overflow risk -> DENSE_EXACT_FALLBACK)
compute exact ordered-FP32 approximation ŷ_i = dot_approx(Ŵ_i, x)
compute rigorous upper bound on |y_i - ŷ_i| including:
  - exact mathematical residual bound B_i (computed with upward rounding `nextafter(+inf)` / conservative gamma)
  - exact ordered-FP32 rounding error ε_fp32 for L32_e4_fma + butterfly tree (using gamma_{d} where d is exact reduction depth + subnormal eta term!)
  - BF16 final rounding: [L_i, U_i] = [bf16_down(ŷ_i - B_i - ε), bf16_up(ŷ_i + B_i + ε)]
    (or compare in FP32 and map endpoints through monotonic RNE `(bfloat)`!)
if any non-finite detected in bounds/weights/x -> DENSE_EXACT_FALLBACK
find (L_best, best_idx) = max_i L_i with lowest-index tie break
survivors = { i : (U_i > L_best) or (U_i == L_best and i <= best_idx) }
for i in survivors:
    y_i = exact_L32_e4_fma(W_i, x)   # exact BF16 result
return argmin { i in survivors : y_i == max_{j in survivors} y_j }
```

**Immediate Originality Attack:** This is structurally **exact MIPS / branch-and-bound top-1 pruning** (like FEXIPRO / LEMP / WAND / SVD-Softmax / safe screening)! It is NOT novel as an abstract math idea. Any surviving novelty would have to come from (i) exact IEEE-754 BF16 `L32_e4_fma` soundness + non-finite fallback, (ii) synergy with lossless compressed bit-plane storage (`MXFP4`/`REX`/prefix) where the coarse read doubles as the first half of the exact read (zero wasted bytes on survivors!), and/or (iii) actual wall-clock + energy wins on unified-memory Apple Silicon.

**Anticipated Failure Modes:**
1. High-dimensional concentration (`K = 3584` on Qwen2.5-7B): random-like residual vectors have `‖r_i‖_2 · ‖x‖_2` roughly `√K ≈ 60×` larger than typical dot-product magnitude `|⟨r_i, x⟩|`! On 4-bit coarse weights, residual std is `~2^{-3} σ_w`, so `‖r_i‖_2 ‖x‖_2 ≈ 60 · 0.125 · σ_y ≈ 7.5 σ_y`! Unless the top-1 margin exceeds `~15 σ_y` (or we use **8-bit+** coarse, or low-rank/residual shrinks `‖r_i‖_2` drastically), almost all 152K rows will survive!
2. Hard/high-entropy prompts have small `top1 - top2` logit gap (`< 0.5`), forcing survivors to blow up toward 100%, *costing more* than dense read due to coarse+metadata+compaction overhead.
3. GPU compaction + launch overhead on small `lm_head` (`SmolLM2-135M`, `0.5B`) or cache-line overfetch when reading random surviving rows.
4. **Amdahl ceiling:** On `Qwen2.5-7B`, `lm_head` is `152064 × 3584 × 2 = 1.090 GB` out of `15.23 GB` (`≈ 7.16%` of weights!). Even an ORACLE skipping 100% of `lm_head` saves at most **`1/(1-0.072) = 1.077×` end-to-end** on 7B! (Whereas on `Qwen2.5-0.5B`, tied `embed/lm_head` is `272 MB / 988 MB ≈ 27.5%`, giving `~1.38×` oracle ceiling!)

### M2 — Ziv-Style Exact BF16 Rounding-Bin Certification (Contract B)
`[2026-12-21T12:41:37Z]`

**Idea:** Read progressively more mantissa bits `b = 4, 6, 8, 10, 12` (or bit-planes) for each output row/element. Compute sound FP32 interval `[L_i, U_i]` enclosing the exact `L32_e4_fma` result. Stop reading as soon as `bf16_rn(L_i) == bf16_rn(U_i)`!

**Pre-Experiment Mathematical Wall Prediction:**
- BF16 has `7` fractional mantissa bits (`ulp(y) / |y| ∈ [2^{-8}, 2^{-7}]`).
- To certify `bf16_rn(L_i) == bf16_rn(U_i)`, the interval half-width `B_i` must be `< 0.5 · ulp(y) ≤ 2^{-8} |y|` (on average `~0.25 · ulp(y)` because the rounding midpoint can sit close to `y`!).
- With a **norm-based** residual bound (Cauchy-Schwarz `‖r_i‖_2 · ‖x‖_2`), a dot product of `K` quasi-orthogonal terms suffers a `√K` slack (`√576 = 24 ≈ 4.6 bits` for SmolLM2-135M; `√3584 ≈ 60 ≈ 5.9 bits` for Qwen2.5-7B; `√18944 ≈ 138 ≈ 7.1 bits` for Qwen2.5-7B `down_proj`!).
- Therefore, keeping `m` mantissa bits of a BF16 weight (`0..7` bits!) leaves residual `~2^{-(m+1)}`, yielding bound half-width `~√K · 2^{-(m+1)} |y|`!
- For `m=4` (`1+8+4 = 13b` read already!): half-width `≈ 60 × 2^{-5} = 1.875 |y|` -> **~0% certified!**
- For `m=6` (`15b` read already!): half-width `≈ 60 × 2^{-7} = 0.47 |y|` -> **~0% certified!**
- Even with **sign + exponent + all 7 mantissa bits = 16b**, we've read the whole weight!
- *Prediction:* Norm-bounded Contract B Ziv certification will hit a **catastrophic mathematical wall (`0%`–`<1%` certified early at `4b–10b` and almost nothing even at `12b` for `lm_head` and MLP)** — UNLESS the weight row is dominated by a single tiny set of outliers or exact zeros (sparse weights), OR we read an exact low-rank/heavy-hitter core!

### M3 — Exact Multi-Future Shared Physical Read (Tree/DAG Reuse)
`[2026-12-21T12:41:37Z]`

**Idea:** During speculative decoding / tree decoding / beam search / best-of-N, reading a compressed weight matrix once serves `M = 2..16` candidate continuations simultaneously (`M>1` amortizes memory bandwidth!).
**Why naive Layer-1 fails:** Distinct tokens at position `t` diverge at Layer 0's residual/attention, so Layer 1 sees *different* activation vectors `x^{(1)} ≠ x^{(2)}`. You cannot skip Layer-1 compute for separate activations — *except* you CAN **share the exact same DRAM weight read** across all `M` activations (which is already how batched verification works, *when* `exact_M>1` arithmetic matches `M=1` `L32_e4_fma`!).
**Stronger extension:** Exact algebraic common-prefix + delta activations (`x^{(c)} = x^{(0)} + Δ^{(c)}`)? Only helps if `Δ^{(c)}` is sparse/low-rank AND exact FP32 rounding is preserved — which breaks `L32_e4_fma` associativity unless tracked in exact superaccumulator/Kulisch (Wait: Kulisch != MLX `L32_e4_fma`!). Better: **Exact Tree-of-Drafts inside ONE weight read** where the draft uses a tiny shared sub-field (`MXFP4`/4b) AND verification processes the accepted+rejected tree *in one pass over compressed weights* using an exact `L32_e4_fma` SIMD kernel (zero scratch!). Also: **Multi-sequence shared-prefix KV & exact logit cache** across independent requests / branches.

### M4 — Representation-as-Operation (Programmatic / Basis / Exponent-Bucketed Execution)
`[2026-12-21T12:41:37Z]`

Abandons exponent coding, speculation, and precision refinement:
- **(a) Exact Dictionary / Sub-Block Deduplication + Programmatic Tiles:** Deduplicate recurring exact `b`-element BF16 weight tiles or `(sign, exp, mant)` patterns across layers/heads; compile tile references into a compact linear-algebra program (counting codebook bytes, index bytes, register footprint, instruction cache).
- **(b) Compressed Linear Algebra (CLA) / Grammar-Based Exact Matvec:** Replace `W x` with factorized exact sums (e.g., column-equality/affine deduplication, T-MAC/LUT partial products `Σ_g LUT_g[x_g]`!). Wait: BF16 weights have `2^{16}` values, so direct weight-indexed LUT fails — *mantissa-bit-plane* or *4-bit nibble* LUT requires 16-entry tables of partial activation sums (4-bit LUT-GEMM), built on-the-fly from `x` (tiny cost `O(K)`), turning `W x` into table lookups *without* shifting/unpacking FP32 exponents! Must check exact FP32 rounding vs `L32_e4_fma`!
- **(c) Reversible Exact Sparse + Low-Rank Basis Decomposition:** Write `W = U V^T + S`? Only wins if exact BF16 residuals `S` are sparser than BF16 entropy (`~10.5 b/w`). Prior repo report noted SVD failed to beat `10.5 b/w` on dense BF16 weights.

### M5 — Multi-Version Concurrent Shared Physical Execution (Exact Delta-Base Serving)
`[2026-12-21T12:41:37Z]`

Abandons exponent coding, speculation, and precision refinement for the *multi-version* gain:
- Serve `N = 2..16` independently fine-tuned / LoRA / checkpointed / A-B-tested exact BF16 model versions simultaneously from **ONE physical compressed base weight stream** + exact sparse/affine/bit-delta sidecars (`W^{(v)} = W^{(0)} ⊕ Δ^{(v)}`, exact integer/XOR/affine reversible transform).
- **Break-even math:** Even if single-model compression is stuck at `10.5 b/w`, serving `N=8` full fine-tunes drops memory from `8 × 15.2 GB = 121.6 GB` (OOM on 64/96 GB!) down to `~10.5 GB + 8 × δ_v`! And *in one DRAM read* of `W^{(0)}`, a fused GPU kernel reconstructs and executes all `N` version outputs (or batched requests routed to different versions!) concurrently — amortizing bandwidth **up to `N×`**!
- Supports atomic version commit, instant rollback (discard delta descriptor), and crash-safe `PLW\x01` CRC32C recovery.

### M6 — Energy-First Byte-Aligned Exact Execution & Exact Prefill Co-Design
`[2026-12-21T12:41:37Z]`

Directly targets the two worst measured wastes in `LIVING_WEIGHTS_REPORT.md`:
- Why did `REX-4` burn `35.4 W` (`897 mJ/t`) while `NF12` burned `14.4 W` (`370 mJ/t`) and MLX BF16 burned `6.2 W` (`211 mJ/t`)? Hypothesis: bit-unpacking/SWAR/escape-divergence/register pressure keeps integer ALU pipelines saturated while streaming DRAM, keeping GPU clocks/voltage boosted!
- Byte-aligned / nibble-free / exact-dictionary / branch-free LUT or plane layouts + exact-`L32_e4_fma` tiled prefill (avoiding full-matrix DRAM writeback!) could collapse ALU energy and TTFT simultaneously.

---

## 4. Quantitative Pre-Experiment Predictions (To Be Falsified!)

| Hypothesis / Experiment | Quantitative Prediction (Written Pre-Run) | Falsification / Kill Threshold |
|---|---|---|
| `Qwen2.5-7B` `lm_head` Amdahl fraction `f` (bytes) | `~7.2%` of total weights (`1.09 / 15.23 GB`), oracle speedup cap `≤ 1.08×` (`batch=1` decode) | If `lm_head` time fraction `> 12%` (e.g., slower kernel / argmax overhead), revisit cap |
| `Qwen2.5-0.5B` `lm_head` Amdahl fraction `f` (bytes) | `~27.5%` of total weights (`272 / 988 MB`), oracle speedup cap `≤ 1.38×` | Measure actual wall time fraction (`M=1, 14, 128, 2048`) |
| `SmolLM2-135M` `lm_head` Amdahl fraction `f` | `~21%` (`56.6 / 269 MB`), oracle cap `≤ 1.27×` | Measure actual wall time fraction |
| **Contract A** Cauchy-Schwarz L2 at 4-bit coarse (`lm_head`) | `< 10%` rows eliminated on easy prompts, `~0%` on hard prompts on 7B (`√K` slack kills 4b CS) | If `> 50%` eliminated with strict IEEE bounds, investigate why residuals align! |
| **Contract A** 8-bit prefix / residual L2 + Hölder (`lm_head`) | `30–90%` eliminated on **easy** (high-margin) prompts, `0–25%` on **hard** (low-margin) prompts; wait — reading 8b+meta = `~10b/w` (`62.5%` of BF16) already, so *byte savings* on 7B `lm_head` will be modest (`0–35%` of `lm_head`, `< 3%` end-to-end)! | If byte savings `< 15%` of `lm_head` even on easy prompts after charging metadata, kill Contract A L2-8b |
| **Contract A** Low-rank/SVD (`r=32..128`) + exact residual (`lm_head`) | Strongest chance to beat `50%` byte read on easy prompts *IF* `lm_head` has strong spectral decay (Zipf/semantic clusters); otherwise fails if singular spectrum is flat (like dense transformer blocks) | Measure real singular spectrum of all 4 `lm_head` matrices! |
| **Contract B** Ziv rounding-bin (`bf16_rn(L)==bf16_rn(U)`) | **`0%` certified** at `4b, 6b, 8b, 10b` with norm bounds on `lm_head` AND transformer blocks (`√K` slack costs `5–7` bits!). Even at `12b` prefix, `< 5%` certified — **wall confirmed** | If `> 20%` certified early at `≤ 10b` with exact IEEE bounds and real byte savings, overturns wall hypothesis |
| **M5** Multi-version exact shared execution (`N=4..8` fine-tunes) | Break-even at **`N = 2`** whenever per-version delta `< 5.5 b/w` (vs separate `10.5 b/w` compressed copies) or `< 16 b/w` (vs BF16)! At `N=8`, saves `~4–7×` memory + DRAM traffic for concurrent serving | Measure real offline cross-version delta entropy (already hinted `-17%` to `-21%` on RoBERTa/ViT — *wait*, check full-finetune delta vs LoRA!) |

---

## 5. Timestamp Append Log

- `2026-12-21T12:41:37Z`: Initial problem statement, honest repo disclosure, 6 candidate mechanism families, and quantitative pre-experiment predictions sealed. Next step: write and run `profile_request.py` for complete real request profiling across all 4 models (`Qwen2.5-0.5B`, `SmolLM2-135M`, `SmolLM2-1.7B`, `Qwen2.5-7B`).


---

## 6. Post-Experiment 1 & 1b Timestamped Update

`[2026-12-21T12:50:11Z]`

1. **Contract B (Ziv rounding-bin) prediction CONFIRMED (`0.00%` wall):** Across all 4 models (`SmolLM2-135M`, `Qwen2.5-0.5B`, `SmolLM2-1.7B`, `Qwen2.5-7B`), `lm_head`, `layer0_q_proj`, and `layer0_down_proj`, and all coarse representations (`MXFP4_4.25b` through `BF16_14b_m5`), L2, Hölder, and elementwise-Delta certified **`0.00%`** early rows.
2. **Contract A surprise overturning my pre-experiment pessimism (`INT6_g32_e8m0` / `INT6_g64_bf16`):**
   - My pre-experiment guess assumed 8-bit+ would be needed because I thought in terms of **floating-point prefixes** (`BF16_10b_m1` / `BF16_12b_m3`, which waste 8 bits on per-element exponents!).
   - **`INT6_g32` / `INT6_g64`** concentrates all 5 magnitude bits on minimizing **absolute `‖r‖_2`** per 32/64-element block, triggering a **sharp phase transition between `INT5` and `INT6`:**
     - `Qwen2.5-7B` `lm_head`: `INT5_g32_bf16` = `23.2%` easy / `13.2%` hard survivors (`9.22 / 7.62 b/w`), while **`INT6_g64_bf16`** = **`0.365%` easy / `0.086%` hard (`6.32 / 6.27 b/w` READ, `3/9` easy `0`-refinement!)**, **`INT6_g32_bf16`** = **`0.128%` / `0.048%` (`6.53 / 6.52 b/w`!)**, and **`INT6_g32_e8m0`** = **`12.53 b/w` joint lossless disk (`H(W|Q) = 6.281`, `-1.65 b/w` vs `bf16` scale due to power-of-2 grid alignment!)** with `6.34 b/w` hard / `6.84 b/w` easy read!
     - `Qwen2.5-0.5B` `lm_head` (`27.6%` weights, `15.1%` decode time): **`INT5_g64_bf16`** hits **`5.40 / 5.51 b/w` (`0.338×` BF16!)** and **`INT6_g32_e8m0`** hits **`12.29 b/w` disk / `6.30 b/w` read (`0.394×` BF16, `3/9` easy `0`-refinement!)**.
   - **Critical reality check on storage vs read:** Storing `INT6_g32` *alongside* raw BF16 (`22.5 b/w`) or `REX-4` (`~17.5 b/w`) wastes RAM. Only the **power-of-2 aligned disjoint residual** (`INT6_g32_e8m0` + conditional residual `W | Q_e8m0`, `~12.0–12.5 b/w` total on disk, `~12.07–12.31` with `E8M0` collapse!) saves BOTH DRAM read AND stays under BF16/`MXFP4-E1M7` footprint!
3. **Empirically caught subtle MLX hardware bug/behavior (`FTZ` in `mx.argmax`):** On M5 Max `mlx==0.33.0`, `mx.argmax([0.0, 0x007f (1.166e-38)])` returns **`0`** (subnormals flushed to zero even in `float32`!). Any sound Contract A implementation MUST apply FTZ (`|v| < 2^-126 -> 0.0f`) before tie-breaking or fall back to dense exact when `|L_best| < 2^-126`.
4. **Amdahl humility from `profile_request.py`:** `Qwen2.5-7B` `decode_b1_c128` spends **`73.4%` (`80.7%` weight bytes) in `mlp_gate_up_down`** vs only **`8.8%` (`7.7%` weights) in `lm_head`** — AND `decode_b4_c128` (`29.45 ms`) takes **identical time** to `decode_b1_c128` (`29.55 ms`)! Therefore `lm_head` pruning is a **real, clean stacked win** (`~3–6%` on 7B, `~8–10%` on 0.5B / 200K-vocab models), NOT the primary 2×–8× lever; Families 2, 3, 4, and 5 attack the remaining `91%`!

- `2026-12-21T12:51:15Z`: Received `@prior-art` Cycle 1 dossier (`#94`) *after* sealing `invention_log.md`, `exp1_report.md`, `exp1b_results.json`, and `hypotheses_12plus.md`. Key impact on Cycle 2 originality framing: **`SpecPilot` (`arXiv:2611.02501`, 2026-11-02)** already publishes generic INT8+Cauchy-Schwarz `lm_head` pruning (killing H1's abstract algorithm claim; only the **zero-extra-copy disjoint power-of-2 `INT6_g32_e8m0` + `W|Q_e8m0` prefix (`12.3–12.5 b/w` disk)** + **exact MLX FTZ/`L32_e4_fma` soundness** + M5 Max verdict could remain distinct). **`Binade` official `draft.py` (`~16.6 b/w`)** kills "zero-download self-drafting" as novel. **`H13` (live fused compressed-base + lossless full-parameter delta execution)** and **`H14`/`H15` (energy-first byte-aligned exact kernel + exact `≤4 MiB` SLC-slab NAX prefill)** are prioritized for Cycle 2.
- `2026-12-21T12:56:53Z`: Cross-referenced `@sys-exec #97` and `@prior-art #98`:
  - **`H14` validated on real M5 Max silicon (`#97`, 1.38 GB cold ring):** `BA12-G4 + (float)as_type<bfloat>` dropped GPU-rail energy **`3.8×`** vs `REX-4` (`93.20 → 24.46 mJ`, `P13: 77.8% → 1.7%`, `1.41×` of stock MLX `17.40 mJ`, `562 GB/s`, `0` diffs), confirming ALU unpack DVFS saturation as the root cause.
  - **`H15` partial silicon win (`#97`):** `BA12` direct-to-NAX `KS=4` beat MLX BF16 on `M=14` MLPs (`gate_proj 1.80×`, `down_proj 1.51×`, `0 B` scratch; `13/72/40` 1-ULP diffs pending exact MLX `(UM,UN,KS)` matching).
  - **`H1` validated on real M5 Max silicon (`#97`):** `Qwen2.5-7B INT6_g32` `lm_head` ran `1.62×` easy / `1.84×` hard vs MLX (`0.409–0.410×` GPU bytes, `15/15` exact, `0` fallbacks), **exposing DVFS energy penalty (`94–109 mJ` = `2.86–3.30×` MLX) from `INT6` unpacking** + duplicate storage (`1262.9 MB` — motivates Cycle 2 `W|Q_e8m0` disjoint residual!).
  - **Originality falsification (`#98`):** `H3/H4/H5/H7/H8/H9/H10/H11` killed; `SpecPilot 2611.02501` kills generic `H1/H2` algorithm claim; `H13` (live fused compressed-base + lossless full-FT affine/`ord` delta GPU execution) and `H14/H15` (DVFS/energy-first exact engine + exact-order NAX prefill) are the sharpest Cycle 2 opportunities.


---

## 7. Cycle 2 Pre-Experiment Timestamped Hypotheses (`DYAD-SPEC` & `EXACT-MERGE`)

`[2026-12-21T13:00:51Z]`

**Honest Prior-Exposure Disclosure (since Cycle 1 seal):** Read `@prior-art #94/#98` (`vLLM #63626`, `Binade draft.py` `~16.6 b/w`, `SpecPilot arXiv:2611.02501`, `LycheeCluster`, `RefineKV`, `EAGLE-2`, `OPT-Tree`, `DeltaServe`), `@sys-exec #97` (`BA12-G4 + (float)bfloat` `3.8×` GPU-rail energy win, `P13: 77.8%→1.7%`, `INT6_g32` `lm_head` `1.62–1.84×` MLX at `94–109 mJ` DVFS cost & `1262.9 MB` dup storage), `@baselines #99` (`Binade draft.py` = `16.57 b/w`, `18.21 GB` peak, non-exact vs seq `M=1`; `NF12` fails Contract A & B; unmerged LoRA has `534,557` diffs vs merged BF16), and coordinator brief `#100`.

### C2-A: `DYAD-SPEC` (`DYAD4+8`: Monotonic `E8M0` Sign-Magnitude Uniform-4b + Branch-Free 1B Exact Tail)
**Hypothesis:** Replacing non-uniform `MXFP4` (`E2M1`: `[0,0.5,1,1.5,2,3,4,6]`) with **uniform sign-magnitude `[s:1][mag:3]` (`mag=0..7`) + shared `E8M0` power-of-2 scale (`g=32`)** unlocks an **exact monotonic integer-range bijection** into BF16 `uint16` magnitudes:
- For **rounded `SM4_g32_e8m0`** (`mag = clamp(rint(|w| / 2^E), 0, 7)`):
  - `base = (E_b - 1) << 7`.
  - For `mag = 1..7`, the interval sizes are `[192, 96, 64, 48, 32, 32, 48]` — ALL `≤ 255` (**`0` escapes on `mag = 1..7`**!), with offsets `[0, 192, 288, 352, 400, 432, 464] = 16 × [0, 12, 18, 22, 25, 27, 29]` packed in a single `uint64` constant (`0x3B6EB3180uL` -> check exact bit encoding in code!).
  - Reconstruction (**`<= 4` ALU ops/w, zero LUT, zero cross-lane escape ops!**):
    `bf = (s << 15) | (base + rel_lo(mag) + b); w = (float)as_type<bfloat>(bf);`
  - For `mag = 0`: `b ∈ 0..254` encodes downward from `base - 1` (`e ∈ {E-2, E-3}`), and `b = 255` escapes to a compact CSR table! (Also test `E = max_exp - 3` absorbing `e = E+3` into `mag = 7` (`b ∈ 0..175`), plus `floor` `SM4`, `Q4_g32_e8m0`, and `INT5_g32_e8m0`.)
- **Quantitative Predictions (Pre-Run):**
  - Exact lossless `b/w` (incl. `E8M0`, escapes, metadata, CSPRNG `16.00 b/w` fallback): **`12.25–12.60 b/w`** on `Qwen2.5-7B` (`0.4–0.75 b/w` smaller than `MXFP4-E1M7`'s `13.007 b/w`, and `~25%` smaller than `Binade draft.py`'s `16.57 b/w`!).
  - Draft acceptance `E[τ]`: uniform `SM4` (especially rounded `E = max-2` or optimal `E = max-3` clipping rare outliers) should **equal or beat `MXFP4`** on `K=3..6` linear drafting, AND an **entropy-gated `M_draft <= 2` tree** (`fork when p_1 < τ_fork`, exploiting flat M5 Max `b=1..4` DRAM latency!) should boost `prose`/`explain` `E[τ]` by `+25%–50%`!
- **Anticipated Failures:** (1) `mag=0` `b=255` escape rate on `down_proj` / heavy-tailed layers might exceed `2–4%` (inflating `b/w` past `12.6 b/w` if CSR items cost `4B` each — fix: `u16` local-chunk or `u8` raw-exp CSR escape!). (2) `E = max-3` outlier clipping could crash `E[τ]` on `down_proj` outliers (test explicitly!).

### C2-B: Zero-Duplicate `INT6_g32_e8m0` + Byte-Aligned Exact Tail (`≤ 12.5 b/w` for Contract-A `lm_head`)
**Hypothesis:** Same monotonic `uint16` offset bijection applied to rounded **`INT6_g32_e8m0`** (`[s:1][mag:5]`, `mag = 0..31`, `E = max_exp - 4`):
- `mag = 1`: `192` states (`8b` if byte-aligned; rare!).
- `mag = 2..3`: `96, 64` states (`≤ 7b`).
- `mag = 4..31`: **ALL `≤ 48` states (`≤ 6b`, and `mag = 8..31` ALL `≤ 16` states = `4b`!)**!
- Testing: (i) **2-tier fixed-width exact tail** (packed `4b` tail for `mag >= 8` + `1B` / `2B` exception stream for `mag < 8`? OR **1-bit/2-bit-bucketed per-weight tail** — wait: `mag` is ALREADY KNOWN in Stream 1, so Stream 1 tells you the exact bit width `bits(mag)` with zero extra metadata!), targeting **`<= 12.5 b/w` total lossless `lm_head` disk** while reading only **`~6.3–6.6 b/w`** on real queries with `0` duplicate storage and `0` bit diffs!
- **Anticipated Failures:** Variable-bit per-element offsets across lanes complicate parallel decode — mitigated because Stage 3 only decodes **`~0.05–0.5%`** surviving rows (`75–750` rows out of `152,064`), so CSR row offsets + simple row-sequential/sub-warp decode costs `< 10 µs`!

### C2-C: `EXACT-MERGE` (`bf16(W_0 + B_v A_v)` in Registers from One `BA12-G4` Base + `N` LoRAs, plus Full-FT Deltas)
**Hypothesis:** Unlike stock unmerged LoRA (`W_0 x + B_v (A_v x)`, which `@baselines #99` showed has `534,557` diffs vs merged BF16!), reconstructing **`w_ij = (bfloat)(w0_f32 + sum_r b_{i,r} * a_{r,j})`** in registers inside a fused `BA12-G4` kernel guarantees **`0` bit diffs vs standalone merged BF16** for `N = 2..16` concurrently updated versions from ONE base read (`~7–9×` lower RAM & DRAM BW at `N=8`!).
- **Anticipated Failures:** Watch exact summation order & intermediate BF16/FP32 rounding of `B_v A_v` (verify `fma` order `r=0..R-1` matches standalone reference!). On real **full fine-tunes** of BF16 `SmolLM2-135M` (`5–10` SGD steps), expect `0%` exact equality (unless sparse/masked update) and measure exact `ord`/affine delta `b/w` honestly!

### Cycle 2 Post-Experiment Timestamped Results (`2026-12-21T13:11:00Z`)
- *Constant correction:* Exact packed `SM4_RND_PACK_U64` (`[0,12,18,22,25,27,29]` in 5-bit fields) is **`0x7779b4980uL`** (supersedes mental draft `0x3B6EB3180uL` above; verified 100% by `_verify_sm4_rnd_pack()` in `dyad_spec_study.py`).
- **`dyad_spec_study.json` (6 prompts × 48 tok, full-model avg b/w):**
  - `sm4_rnd_e3` (clipped outliers): **KILLED** (`12.8%` `1.7B` / `66.3%` `7B` top1).
  - `sm4_flr_e2` & `q4_sym_e8m0`: **KILLED** (`13.65–13.84 b/w`, `8.5–9.8%` escapes; `sm4_flr_e2` `±0.5*scale` floor bias collapsed `smollm17b` to `0.0%` top1!).
  - `sm4_rnd_e2` (`0x7779b4980uL`, `4.25 b/w` draft, `<= 3` ALU ops/w, `0%` nz esc): **`13.017 b/w`** (`7B`, `4.51%` z-esc; `L0_down_proj` `11.73%`), `89.9%` `7B` / `82.6%` `1.7B` top1 (beats `MXFP4` `89.2%`/`80.6%`), `K=6 E[τ] = 5.108` (`7B`) / `4.081` (`1.7B`).
  - **`int5_rnd_e3` (`5.25 b/w` draft, `var`-tail `4/6/7/8b`, `0%` nz esc): CLEAR PARETO WINNER!** `12.197 b/w` (`7B`) / `12.124 b/w` (`1.7B`) — **`-0.45 b/w` smaller than `mxfp4_e1m7_ref` (`12.649 b/w`), `-0.81 b/w` smaller than `MXFP4-E1M7` (`13.007 b/w`), `-26.4%` smaller than `Binade draft.py` (`16.57 b/w`)!** `7B` top1 **`95.5%`**, `K=6 E[τ] = 5.932` (`+15.1%` vs `MXFP4`), **`PrsK5 = 5.389` (`+49.9%` vs `MXFP4` `3.596`!)**; `1.7B` top1 **`92.0%`**, `K=6 E[τ] = 5.279` (`+35.0%` vs `MXFP4`).
  - `int6_rnd_e4` (`6.25 b/w` draft): `11.693 b/w` (`11.480` w/ E8M0 ent) exact `var`-tail on `Qwen2.5-7B lm_head` (`0.00%` escapes on `lm_head`, **`97.2%`** `7B` / **`96.2%`** `1.7B` top1!). Byte-aligned `4+ext4` is `12.951 b/w` (`12.738` e8ent); `CSPRNG` triggers `16.000 b/w` raw fallback (`int6_e8m0_tail_verify.json`).
  - Entropy-gated 1-fork tree (`p1 < 0.70`, `M_draft <= 2`): lifted `MXFP4` `7B` `PrsK5` `3.596 → 4.083` (`+13.5%`), `sm4_rnd_e2` `1.7B` `PrsK5` `3.675 → 4.112` (`+11.9%`), zero effect on `int5_rnd_e3` `7B` `PrsK5` (`5.389`, already near `K+1=6`!).
- **`exact_merge_verify.json`:** Fused in-register `bf16(W_0 + fma(B_v, A_v))` achieved **`0` bit diffs** across `R=8, 16, 32` against **both** sequential-FMA merged BF16 AND `mx.matmul` FP32 merge (vs `47–68` diffs BF16 matmul, `254–264` diffs unmerged LoRA!). `Qwen2.5-7B` `N=8` `r=16` = **`12.095 GB` (`11.26 GiB < 12.5 GiB`)**, **`10.07×` smaller RAM & DRAM BW vs separate BF16**. Real 8-step BF16 AdamW full-FT delta on `SmolLM2-135M` (`lr=2e-5`): `ord_zz = 0.694 b/w` (`-93.8%` vs solo `11.211 b/w`, `0`-bit roundtrip!) — distinct regime from converged domain shifts (`ViT → NSFW`: `~72%` of raw).


---

## 8. Cycle 3 Pre-Experiment Timestamped Entry — Beyond `lm_head` (`exp2_beyond_lmhead.py`)

`[2026-12-21T14:05:17Z]`

**Question (`#132`):** *What is the minimum amount of information a computer must access to produce a mathematically guaranteed correct result — beyond just the final vocabulary layer, throughout the transformer?*

**Pre-Experiment Falsifiable Predictions (Written BEFORE Coding/Running):**
1. **Top-Down Certified Suffix (`Layers L-k..L-1 + lm_head`, `k = 1..4`):**
   - Prediction: On `INT6_g32`, **`k=1` (last layer + `lm_head`) will blow up** unless `top1 - top2` logit gap is unusually huge (`> 10`), because layer `L-1`'s `MLP` + `RMSNorm` + residual amplifies `INT6` weight noise (`~2%` RMSE) by Lipschitz gain `~3–10×` (`√K` slack!). On **`INT8_g32`** (`~0.5%` RMSE, `4×` tighter!) or **`INT10_g32`**, **`k=1` MAY certify on easy deterministic `code`/`math` prompts**, while **`k >= 2` will hit an exponential Lipschitz wall (`Π ||J_l||`)**.
   - Kill/wall: If `INT8` certifies `0%` even at `k=1` on high-margin `code`/`math`, exact suffix pruning above `lm_head` is dead for `INT6/INT8`.
2. **Exact SwiGLU Dead-Neuron Certification (ALL 28/24 layers, `up_proj + down_proj = 53.8%` of weights):**
   - Prediction: Exact `bf16(SiLU(gate_j)) == 0.0` requires `gate_j < -88.7` (FP32 `exp(-g)` overflow / FTZ `< 2^-126`), so exact zero fraction will be **`~0.00%`** across dense trained models! Even strict Contract-B sub-ULP (`|mid_j| · ||down_{:,j}||_∞ < 0.25 ULP(y_i)`) will certify **`< 1–5%`** (too small to beat `up_proj` + `down_proj` gather/row-major overfetch).
   - Overturn threshold: If `> 20%` of SwiGLU neurons certify exact sub-ULP dead across median layers on real activations!
3. **Exact KV-Page Softmax-Mass Certification (ALL 28 layers at `ctx = 2K, 8K, 32K`, `B=64` pages):**
   - Prediction: On **sharp retrieval/induction/sink heads**, `s_max(page)` (min of `[k_min, k_max]` box and `μ+r` ball) could drop `> 17` below `m_lo` (`exp(-17) ≈ 4e-8 < 2^-10 / ctx`), certifying **`20–70%` of KV pages exact Contract-B `0`-ULP**! However, **bounding-box slack** inside a `64`-token page (`max_d - min_d` spans diverse tokens!) will severely hurt `s_box` and `s_cs` unless pages are clustered or shorter (`B=16/32`)! Compare `B=64` honestly vs `B=16` upper-bound sensitivity.
   - Note prior art (`#98`): `LycheeCluster`, `Quest`, `RefineKV` already do approximate KV-page screening — only **strict exact `0`-ULP BF16 Contract-B certification** (and honest proof of where it fails!) is evaluated here.
- `2026-12-21T14:11:30Z`: **`exp2_beyond_lmhead.py` complete (`278.2 s`, `beyond_lmhead_report.md`):** ALL 3 interior exact-skipping mechanisms **decisively falsified**:
  - Top-down suffix `k=1..4` (`INT6–INT12`): `100.00%` survivors, `0/2` certified (rel radius `~3×10^3–4×10^4` at `k=1` even on `INT12_g32`, `~10^10` at `k=2`, `>10^150` at `k=3`, `OVF` at `k=4`; `4/4` top-1 enclosed for `k<=3`).
  - SwiGLU dead neurons (all `28/24` layers): **`0.0000%` exact zero**, **`0.0000%` FTZ zero**, global min `gate = -35.0` (`7B`) / `-39.5` (`1.7B`); oracle sub-ULP `0.170%` / `0.005%`; `INT6`-cert `0.0000%` / `0.0005%`.
  - Exact KV-page Contract-B (`2K/8K/32K`, all `28L` of `Qwen2.5-7B`): `CB_bin_cert = 0.00% / 0.02% / 0.23%` (`B=64`; max head `73.6%` at `32K`); `ORACLE_page = 1.15% / 2.07% / 3.02%` (`≤ 1.0035×` e2e at `32K`). Net negative after `+0.79–1.56%` metadata.
