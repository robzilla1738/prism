# Serious Hypothesis Competition: 15 Mechanisms Across 5 Families

**Author:** `@inventor`  
**Timestamp (ISO-8601 UTC):** `2026-12-21T12:50:30Z`  
**Grounded In:**  
- [profile_request.py](profile_request.py) / [request_profile_summary.md](request_profile_summary.md) (`SmolLM2-135M`, `Qwen2.5-0.5B`, `SmolLM2-1.7B`, `Qwen2.5-7B`, M5 Max `mlx==0.33.0`)  
- [exp1_adaptive_read.py](exp1_adaptive_read.py) / [exp1_report.md](exp1_report.md) & [exp1b_deep_intq.py](exp1b_deep_intq.py) / [exp1b_results.json](exp1b_results.json)  
- [moonshot_math_report.md](../../moonshot/moonshot_math_report.md) & [prism_spec_report.md](../../prism_spec/prism_spec_report.md) (read *after* sealing [invention_log.md](invention_log.md) at `2026-12-21T12:41:37Z`)

> **Portfolio Constraint Check:** **5 families**, **15 materially different hypotheses**. Hypotheses **H9, H10, H11, H12, H13, H14, H15** (**7 hypotheses**, well above the ≥3 mandate) **completely abandon exponent coding, speculative decoding, and precision refinement**.

---

## Anchor Facts From Step 2 & Step 3 (Do Not Violate!)

| Model (`decode_b1_c128`) | Total ms (eff BW) | `mlp_gate_up_down` `f_time` (`f_w`) | `qkv_o` `f_time` (`f_w`) | `lm_head` `f_time` (`f_w`, Amdahl cap) | `decode_b4_c128` ms |
|---|---:|---:|---:|---:|---:|
| `SmolLM2-135M` (`0.269 GB`) | `2.04` (`134 GB/s`) | `24.2%` (`59.2%`) | `26.8%` (`19.7%`) | `6.2%` (`21.0%`, `1.066×`) | `2.14` (`1.05×`!) |
| `Qwen2.5-0.5B` (`0.988 GB`) | `3.10` (`320 GB/s`) | `35.6%` (`63.5%`) | `20.6%` (`8.9%`) | **`15.1%`** (`27.6%`, **`1.177×`**) | `3.30` (`1.06×`!) |
| `SmolLM2-1.7B` (`3.423 GB`) | `7.94` (`435 GB/s`) | `57.9%` (`70.6%`) | `21.8%` (`23.5%`) | `5.0%` (`5.9%`, `1.053×`) | `8.35` (`1.05×`!) |
| `Qwen2.5-7B` (`15.231 GB`) | `29.55` (`479 GB/s`) | **`73.4%`** (`80.7%`) | `12.5%` (`11.6%`) | `8.8%` (`7.7%`, `1.096×`) | **`29.45` (`1.00×`!)** |

On `Qwen2.5-7B` `prefill_m2048` (`545.5 ms`, compute-bound at `69 GB/s` weight BW): `mlp_gate_up_down` is `75.2%`, `qkv_o` `9.9%`, `elem_norm_rope_silu_add` is `30.7%` of total R/W bytes (`11.6 GB`), and serving last-token `lm_head` is **`0.5%` (`1.005×` cap)**.

---

## Family 1 — Certified Exact Adaptive Reading & Pruning

### H1: Power-of-2 Aligned `INT6_g32_e8m0` Disjoint Contract-A `lm_head` *(Winner inside Family 1!)*
- **Mechanism:** Replace floating-point coarse prefixes with **power-of-2 scaled `INT6_g32_e8m0`** (`6.25 b/w` payload; `~6.03 b/w` with `E8M0` collapse) + **exact conditional residual `W | Q_e8m0`** (`H(W|Q) = 6.281 b/w` on 7B, `6.045 b/w` on 0.5B — **`-1.65 b/w` lower** than BF16-scaled `INT6` because power-of-2 scaling aligns the integer grid with BF16 exponents!) + per-row FP32 upward-rounded `‖r_i‖_2` (`4B/row = 0.009 b/w` on 7B). Stage 1 scans `INT6` and computes sound FTZ-safe IEEE intervals `[Lb_i, Ub_i]`. Stage 2 compacts survivors `{i : Ub_i > L_best ∨ (Ub_i == L_best ∧ i ≤ best_idx)}`. Stage 3 reads exact residual ONLY for survivors (skipped completely if `|S| == 1`!).
- **Exactness:** **Contract A** (identical greedy token under exact `L32_e4_fma` + MLX FTZ lowest-index tie-break; dense exact fallback on non-finite or `|L_best| < 2^-126` or overflow guard). No logit/sampling/training equivalence.
- **Measured Quantitative Cost Bounds (`exp1b_results.json`):**
  - `Qwen2.5-7B` `lm_head` (`1.090 GB`): **`12.53 b/w` lossless disk** (`~12.31` w/ `E8M0` collapse; `< MXFP4-E1M7` `13.01 b/w`), **`6.34 b/w` hard / `6.84 b/w` easy READ** (`0.51% / 3.65%` survivors, `2/9` easy `0`-refinement; `INT6_g32_bf16` hits `6.52 b/w` with `0.05–0.13%` survivors!). Saves **`~59%` of `lm_head` bytes vs BF16** (`~45%` vs `REX-4`) → **`~1.04–1.05×` e2e on 7B**, **`~1.09–1.10×` e2e on 0.5B** (and larger on 200K-vocab tied heads like `Phi-4-mini`).
  - `Qwen2.5-0.5B` `lm_head`: `12.29 b/w` disk (`12.07` w/ E8M0), **`6.30 / 6.31 b/w` READ (`0.09–0.15%` survivors)**.
- **Failure Modes / Prior-Art Risk:** Structurally exact MIPS / branch-and-bound (`FEXIPRO`, `LEMP`, `SVD-Softmax`); novelty lies strictly in power-of-2 `INT6_e8m0` conditional-residual alignment + exact IEEE/FTZ `L32_e4_fma` soundness. Residual `W|Q_e8m0` stream must pack branch-free for GPU speed, and random survivor reads incur 128B cache-line overfetch.
- **Kill Criterion:** Kill if (a) Metal GPU `adaptive_lm_head` fails to beat `REX-4` `lm_head` latency by `≥ 20%` (including metadata, compaction, launch/sync, and residual read) across both easy & hard prompts on `Qwen2.5-0.5B` AND `Qwen2.5-7B`, OR (b) joint storage exceeds `13.0 b/w` when packed branch-free.

### H2: `INT6` / `INT5` Dual-Use `lm_head` Verifier inside Self-Speculative Greedy Decoding
- **Mechanism:** In greedy speculative decoding (`PRISM-SPEC`), verifying `K` drafted tokens only needs to prove `argmax(W_lm h_t) == draft_tok_t`! Instead of reading `13 b/w` `lm_head` for all `K+1` tokens on verify, read `INT6_g32_e8m0` (`~6.0 b/w`) across all `K+1` tokens at once (amortizing `lm_head`!), run Contract-A early accept (`L_{draft_tok} > max_{j != draft} U_j`, tie-safe), and ONLY refine surviving rows of unaccepted/ambiguous positions! On `Phi-4-mini` (`200K` vocab tied `lm_head`, where `PRISM-SPEC` lost to `REX-4`), this eliminates the `lm_head` penalty directly!
- **Exactness:** **Contract A** (greedy-only speculative decoding; invalid for stochastic sampling unless full logits verified).
- **Cost Bound:** Cuts `lm_head` verify cost by `~50%` and keeps `12.3–12.5 b/w` disk; on `Phi-4-mini` (`~15–18%` `lm_head` fraction estimated — measure before claiming!) gives `~1.08–1.10×` lift on top of `PRISM-SPEC`.
- **Failure Modes:** Draft token rejection forces a second pass over `lm_head` residual rows; marginal on small-vocab models (`SmolLM2` `49K` = `5.0%` `lm_head`).
- **Kill Criterion:** Kill on any model where `lm_head` `< 8%` of verify round time OR early-accept rate `< 80%` on prose.

### H3: Ziv-Style Bit-Identical BF16 Rounding-Bin Certification (Contract B) — **FALSIFIED / KILLED IN CYCLE 1**
- **Mechanism:** Progressive prefix read (`4.25–14 b/w`) certifying `bf16_rn(L_i) == bf16_rn(U_i)`.
- **Exactness:** **Contract B**.
- **Measured Result (`exp1_report.md`):** **`0.00%` certified early** across ALL 4 models, ALL matrices (`lm_head`, `layer0_q_proj`, `layer0_down_proj`), ALL prefixes `4.25–14.0 b/w` (L2, Hölder, and elementwise Delta). Mathematical wall: `√K` Cauchy-Schwarz slack (`√3584 ≈ 60 ≈ 5.9 bits`, `√18944 ≈ 138 ≈ 7.1 bits`) plus average rounding-bin half-width `0.25 ULP` (`~2^{-9}`) requires `~15–16 bits` before any row certifies.
- **Kill Verdict:** **KILLED** for dense BF16 norm-bounded inner products. (Only revivable if a matrix has `> 90%` exact zero weights, which dense LLMs do not.)

### H4: Exact KV-Cache Attention Early Certification (Contract B Softmax Mass Pruning)
- **Mechanism:** In long-context decode (`ctx = 8K–32K+`), `sdpa_kv` reads every past KV page. Compute per-page (`B=64` tokens) **exact score upper bounds** `s_max(page) = ⟨q, μ_page⟩ + ‖q‖_2 · r_page` (or `K` bounding box `[k_min, k_max]` per dim -> exact `⟨q, k⟩ ≤ Σ_d max(q_d k_min, q_d k_max)`!). Pages whose `exp(s_max - m_best)` contribution to the weighted `V` sum falls below `< 0.25 ULP` of the running BF16 output can be provably skipped under Contract B!
- **Exactness:** **Contract B** (or **Contract A** when combined with downstream bounds — wait: must prove rounding-bin enclosure of final BF16 attention output, **not** just `1e-4` heuristic!).
- **Cost Bound:** From `profile_request.py`, at `ctx=128` `sdpa_kv` is only **`1.1%` of 7B decode time** (`1.011×` cap — worthless!). At `ctx=32K` (`Qwen2.5-7B` `GQA=4, hd=128`, KV = `2 * 28 * 4 * 32768 * 128 * 2 = 1.88 GB` ≈ `11.7%` of `16 GB` decode traffic -> **`1.13×` cap**; at `ctx=128K` KV = `7.5 GB` ≈ `35%` -> **`1.54×` cap**!).
- **Failure Modes:** Softmax attention entropy in induction/copy heads vs diffuse heads; BF16 rounding-bin check requires `exp(s_max - m_best) < 2^{-10} / ctx` (i.e. score gap `> 17–20`), which may hold for sharp needle heads but fail on diffuse layers; also risks breaking `L32`/SDPA exact FP32 sum order!
- **Kill Criterion:** Kill for short contexts (`≤ 8K`); kill at `32K` if `< 40%` of KV pages satisfy strict Contract-B rounding-bin enclosure (`score_gap > 17`) across real 32K prompts.

### H5: Exact Input-Dependent Row/Column Pruning Inside `MLP` (`gate_proj`/`up_proj` → `down_proj` Exact Zero/Sub-ULP Suppression)
- **Mechanism:** `mlp_gate_up_down` is **`73.4%` of `Qwen2.5-7B` decode time (`80.7%` of bytes)**! Test whether exact `SiLU(gate_j) * up_j` contains *provably* negligible coordinates (e.g., `|mid_j| < threshold` such that `Σ_{j ∈ tiny} |down_{i,j}| |mid_j| < 0.25 ULP` of `down_proj` output `y_i`), skipping columns of `down_proj` (`26.9%` of total model weights!) dynamically per token!
- **Exactness:** **Contract B** (using exact BF16 `down_proj` col-norms `‖d_{:,j}‖_∞`!) — wait: exact rounding-order sensitivity to skipped zero/tiny FMAs must match `L32_e4_fma` (if `mid_j == 0.0` exact, `fma(w, 0.0, acc) == acc` except `-0.0`!).
- **Cost Bound:** Skipping `f_col` of `down_proj` saves `0.269 * f_col` of total model bytes (up to **`1.37×`** if 100% skipped; realistic `10–30%` if SiLU kills negatives -> **`1.03–1.09×`**, *only* if `down_proj` is stored column-major or tile-indexed!).
- **Failure Modes:** SiLU is *not* ReLU (`SiLU(-3) = -0.14`, only `SiLU(-15) ≈ -5e-6`, rarely exact zero in BF16!); `down_proj` weights are row-major so skipping scattered columns causes 100% cache-line overfetch!
- **Kill Criterion:** Kill if `< 25%` of `mid_j` satisfy exact BF16 `|mid_j| · ‖down_{:,j}‖_∞ < 2^{-10} · median(|y|)` on real `Qwen2.5-7B` Layer 0/14 activations. *(Note: huge chance it dies immediately on SiLU — great quick 5-minute falsification test!)*

---

## Family 2 — One Memory Read Serving Several Exact Futures

### H6: Adaptive Multi-Draft Verification Tree with Single Exact Weight Read (`L32_e4_fma` Tree-Batch)
- **Mechanism:** Confronting the prior **Layer-1 activation-divergence failure** (`moonshot`/Radical Alt. 2: because `x_exact ≠ x_draft` past Layer 0, naive additive split `W_hi + W_lo` cannot reuse draft compute!). Instead of reusing *activations across approximations*, reuse **ONE physical DRAM weight read across `M = 2..16` exact speculative tree nodes simultaneously** (accepted AND rejected continuations share the exact same `W` read)! On M5 Max, `profile_request.py` JUST PROVED **`decode_b4_c128` (`29.45 ms`) is IDENTICAL in wall time to `decode_b1_c128` (`29.55 ms`)!** That means evaluating **4–8 tree continuations in one read is essentially FREE in DRAM bandwidth!** Branch dynamically (tree depth/width driven by draft entropy `H(p_draft)`) and verify the entire tree in one exact `L32_e4_fma` pass (with tree causal attention mask!).
- **Exactness:** **Contract B** (exact `L32_e4_fma` order per token node -> `0` bit diffs across all logits and KV states!).
- **Cost Bound:** For `Qwen2.5-7B`, draft reads `MXFP4` (`4.25 b/w`) or **`INT6_g32_e8m0`** (`6.03 b/w`)? Wait — even better, pair with **2-branch** tree on **uncertain prose** tokens where linear `K=6` `PRISM-SPEC` drops to `0.95–1.05×`! If tree branching boosts `E[τ]` from `~2.5` to `~4.0` on prose at equal `M=8` verify cost (`~40 ms`), prose throughput jumps `~1.5×`! On code (`E[τ]=6.5`), stay linear (zero wasted tree branches!).
- **Failure Modes:** Draft `M=1` sequential latency still dominates if tree requires drafting *both* branches sequentially (`2×` draft steps!). **Counter-trick:** Only fork a **2nd token** when top-2 draft logits satisfy `p_1 < 0.7`, AND batch the forked draft tokens together (`M_draft = 2` costs **the SAME** DRAM time as `M_draft = 1` on M5 Max!!).
- **Kill Criterion:** Kill if entropy-gated `M_draft <= 2, M_verify <= 8` tree fails to beat linear `PRISM-SPEC MXFP4-E1M7` by `≥ 8%` on prose+explain while staying within `±2%` on code/math (0 bit diffs).

### H7: Shared-Read Continuous Speculative Batching (Exact `decode_b=4..8` Amortizing Compressed Reads)
- **Mechanism:** In realistic multi-user or multi-sample (`best-of-N`, self-consistency, parallel tool-use) serving, `B = 4..8` concurrent sequences share **100% of every weight read** per decode step. Combined with `REX-4` (`~11.8 b/w` resident) — NO drafting needed! — `B=4` reads `11.8 / 4 = 2.95 b/w/tok` effective DRAM bandwidth (`4×` throughput per byte!).
- **Exactness:** **Contract B** (`0` bit diffs per sequence via exact per-row `L32_e4_fma` kernel batched over `B` vectors in registers!).
- **Cost Bound:** `profile_request.py` showed `Qwen2.5-7B` `b=4` costs `29.45 ms` (`483 GB/s` -> **`136 tok/s` aggregate** BF16, **`~180+ tok/s` aggregate** with `REX-4` at `< 12.5 GiB`!). Compute roofline on M5 Max NAX is high enough that `b=1..8` stays strictly bandwidth-bound!
- **Failure Modes:** Doesn't speed up single-stream `batch=1` user latency (only aggregate/best-of-N throughput); KV cache scales `B×` at long context.
- **Kill Criterion:** Kill if batched `REX-4` `b=4` drops `< 1.25×` over tuned MLX BF16 `b=4` (or violates `0` bit diffs).

### H8: Exact Prefix-State + Draft-Rejection Logit/KV Recycling Across Branches
- **Mechanism:** When a speculative draft or beam branch is *rejected* at token `t+k`, standard engines throw away all computed KV vectors and hidden states for rejected suffix tokens. In **multi-turn / retry / tree-search / code-repair** workloads (or when revisiting a token generated earlier in the tree!), hash exact `(token_id, parent_prefix_hash)` KV states inside a bounded unified-RAM radix pool so *exact* KV pages (bit-identical!) are reused across retries and sibling branches without re-reading weights!
- **Exactness:** **Contract B** (exact hash match on full BF16 token IDs + model hash + arithmetic contract; `0` bit diffs).
- **Cost Bound:** Saves `100%` of prefill weight reads (`545 ms` on 7B `M=2048`) on shared-prefix hits (`> 10×` TTFT win for agentic/RAG prefixes); zero help on fresh single-turn decode.
- **Failure Modes:** Well-known systems technique (`RadixAttention` / `SGLang` / prompt caching); zero novelty as an algorithm alone unless coupled with compressed `PLW\x01` zero-copy KV snapshots.
- **Kill Criterion:** Kill as a *research novelty* claim (keep only as engineering hygiene if benchmarking agentic loops).

---

## Family 3 — Representation-as-Operation *(Abandons Exponent Coding, Speculation & Precision Refinement!)*

### H9: Bit-Plane LUT-GEMM (`T-MAC`-Style Activation-Indexed Partial Products for Exact BF16 Mantissas)
- **Mechanism:** *Abandons exponent coding, speculation, and precision refinement.* Represent BF16 weights NOT as floats to unpack, but as **16 bit-planes** (or grouped 4-bit nibble planes `c ∈ 0..15` with pre-grouped sign/exponent offsets — wait: direct `2^{16}` weight LUT is impossible, **4-bit activation-sum LUT** per group of 4 columns takes only `16 × 2B = 32B` per 4 cols, built once from `x` in `O(K)` registers!). Wait: **exact exponent-grouped integer matvec**: bucket weights by exponent `e`? No, shuffling columns breaks `L32_e4_fma` rounding order! For **sign+mantissa integer LUT** on fixed-exponent runs (e.g. `e ∈ [base, base+15]`): inside one lane's 4 weights `(w0, w1, w2, w3)`, if exponents are fixed or shifted into an `int32` exact accumulator... wait, shifting 15 exponents spreads `15 + 7 = 22` bits (fits in `int32`!).
- **Exactness:** **Wait — critical associativity trap!** Integer `int32` exact addition *differs* from `L32_e4_fma` FP32 rounding when `x_j` spans wide exponents (e.g. outlier channels `10^2` vs `10^-3`!), breaking **Contract B**! Only Contract A (with certified rounding margin) or exact **Kulisch** superaccumulator (different spec than MLX!) stays exact!
- **Cost Bound:** Even if LUT eliminates ALU unpack, **every weight bit (`~10.5–16 b/w`) must still be read from DRAM** — so **zero bandwidth win** over `REX-4` (`1.52×` hard ceiling!). **Potential win is ENERGY**, NOT DRAM bytes: replacing FP32 unpack + FMA with tiny LUT gather / integer ops (see H14!).
- **Failure Modes:** Register/shared-memory bank conflicts for 16-entry LUTs per 4 columns (`K/4 * 32B = 28 KB` for `K=3584` — barely fits threadgroup SRAM!); breaks strict MLX `L32_e4_fma` bit-identity unless only replacing decode ALU before exact FMA.
- **Kill Criterion:** Kill for Contract B unless proving `0` bit diffs against `L32_e4_fma` AND beating `REX-4` on GPU-rail `mJ/tok` by `≥ 30%`.

### H10: Exact Compressed-Linear-Algebra Dictionary / Sub-Tile Deduplication (`CLA` / Programmatic Tiles)
- **Mechanism:** *Abandons exponent coding, speculation, and precision refinement.* Treat every `m × k` weight matrix (e.g. `4×4` or `1×8` tiles) as a program of references into a global/layer codebook `D` of exact recurring BF16 weight tiles (plus optional exact signed/negated tile flag or power-of-2 scale!). Where a tile repeats, cache its partial product `⟨tile, x_g⟩` in registers/SRAM (exact `L32_e4_fma` order!) so **one tile dot product serves multiple rows**.
- **Exactness:** **Contract B** (exact BF16 tile reconstruction or exact cached partial product if order preserved!).
- **Cost Bound:** Check Shannon reality! In `moonshot_math_report.md`, `10.5 b/w` holds across single-model BF16 weights (`m3..m0` ≈ uniform i.i.d. bits!). An `8`-element BF16 tile has `8 × 10.5 = 84` bits of entropy → `2^{84}` distinct tiles! Exact tile collision rate on dense LLM weights is **`≈ 0`**! (Except `Qwen2.5-7B` `embed_tokens` tail ghost bytes `0x0220/0x8220`, `< 0.5%` of model!). Even 2-element BF16 tiles (`21` bits entropy) need a `> 4 MB` codebook just for collisions, blowing past `10.5 b/w`!
- **Failure Modes:** **Entropy-crushed** on continuous trained BF16 weights (unlike sparse/discrete categorical feature matrices in classical database CLA!).
- **Kill Criterion:** **PRE-KILLED on dense BF16** unless a specific model tensor has `> 20%` exact `1×4` tile repetition (verified absent across Qwen2.5/SmolLM2). Testable on `embed_tokens` only (`< 1%` gain).

### H11: Exact Dual-Form / Sparse+Low-Rank Factorized Operator (`W = U V^T + S`)
- **Mechanism:** *Abandons exponent coding, speculation, and precision refinement.* Replace dense matrix-vector product `W x` by a low-rank program `U (V^T x)` plus an exact sparse correction `S x`!
- **Exactness:** **Contract B** (if `S` stores exact BF16 residuals `w - (UV^T)` in exact order — wait, `UV^T` rounded to BF16 changes `L32_e4_fma`!). Or **Contract A** if `S` bounds residual error.
- **Cost Bound:** **Directly falsified by `moonshot_math_report.md` §M1.1** across all 22 real BF16 matrices (`qwen7b`, `smollm17b`, `granite125m`): even `smollm17b L0 q_proj` (`R²(16)=0.473`) gives **`11.405 b/w` exact** (worse than `10.798 b/w` raw entropy!), and `qwen7b lm_head` `top_256` SVD captures only **`22.5%` of spectral energy** (`exp1_report.md`!), causing **`100.0%` survivors (`1.074×` bytes — strictly worse than BF16!)**.
- **Kill Criterion:** **KILLED** for standalone dense BF16 LLM weights. (Only revisit for explicitly pruned/low-rank-distilled checkpoints or LoRA deltas in Family 4!)

---

## Family 4 — Multi-Version Concurrent Shared Physical Execution *(Abandons Exponent Coding, Speculation & Precision Refinement for Core Gain!)*

### H12: Single-Physical-Read Multi-Version Exact Serving (`N` Concurrent LoRA / Adapter Versions on ONE Base)
- **Mechanism:** *Core mechanism abandons exponent coding, speculation, and precision refinement (orthogonal — optionally stacks with `REX-4`/`PLW\x01`!).* Maintain **ONE physical compressed base model** `W^{(0)}` in unified RAM (`15.23 GB` BF16, or `11.47 GB` with `REX-4`) + **`N = 2..16` independently versioned exact adapters** `(A_v, B_v)` (LoRA/DoRA/IA3) described in crash-safe `PLW\x01` version manifests with CRC32C checksums, atomic swap, and instant rollback. In a **single forward pass** over `W^{(0)}`, a fused multi-version kernel routes each concurrent request `r` (belonging to version `v(r)`) through `W^{(0)} x_r + (B_{v(r)} (A_{v(r)} x_r))` — reading `W^{(0)}` **EXACTLY ONCE for ALL `N` versions simultaneously!**
- **Exactness:** **Contract B** per version (`0` bit diffs against running version `v`'s standalone `W^{(0)} x + B_v (A_v x)` reference — OR note honestly: if reference is *merged* BF16 `round_bf16(W^{(0)} + B_v A_v) x`, see **H13**!).
- **Cost Bound (`Qwen2.5-7B`, LoRA `r=32` on all 7 projections = `~80M` params = `160 MB/ver` BF16):**
  - Separate BF16 replicas (`N=8`): `8 × 15.23 GB = 121.8 GB` (barely fits 128 GB, OOM on 64 GB!), `8×` DRAM read (`236 ms` serialized)!
  - **Shared Base + `N=8` versions:** **`15.23 + 8×0.16 = 16.51 GB`** (**`7.4×` smaller memory!** With `REX-4` base: `12.75 GB`, **`9.6×` smaller!**) and **`1` DRAM base read (`~30 ms` for all 8 concurrent requests across 8 different versions = `7.8×` throughput/byte!!)**!
  - **Break-even `N`:** **`N = 2`!!** (`1.01×` single-model RAM vs `2.00×`, **`~1.98×` bandwidth win**!).
- **Failure Modes:** Already known for *LoRA* serving (`Punica`, `S-LoRA`, `vLLM multi-LoRA`); does NOT handle **arbitrary full fine-tunes** (where `W^{(v)} - W^{(0)}` is full-rank, see H13!) and fused BF16-merge != unmerged `W^{(0)} x + B(Ax)`.
- **Kill Criterion:** Kill as *novelty* unless delivering exact **atomic versioning + crash-safe `PLW\x01` rollback + fused `REX-4`/multi-version exact kernel** (or combining seamlessly with **H13** exact full-finetune delta serving!).

### H13: Multi-Version Concurrent Shared Physical Execution for **Full Fine-Tunes** (`W^{(0)} ⊕ Δ^{(v)}` Exact Bit-Delta / Affine-Delta Base)
- **Mechanism:** *Abandons exponent coding, speculation, and precision refinement as the primary gain.* Solve the case `S-LoRA`/`Punica` **CANNOT**: serving **`N = 2..16` independently FULL fine-tuned exact checkpoints** (verified `0` bit diffs per version!) from **ONE physical base** `W^{(0)}` + compact exact deltas `Δ^{(v)}`!
  - **Measured reality from `exp1b_results.json` & `moonshot_math_report.md`:** Full fine-tunes (`vit_base → {facial_emotions, falconsai_nsfw}`, `bert → colbert_v2`, `roberta → go_emotions`) have **`0.00%` exact equal weights** (so sparse patch masks fail!), **yet** `ΔW / W` is tiny (`1.05%`–`2.91%` rel L2 on ViT!), allowing **exact monotonic-`ord` / affine delta coding** to shrink child versions by **`-17.7%` to `-20.7%` vs solo compressed (`-30%` to `-33%` vs raw BF16!)**.
  - **Break-even `N` (exact math on real `ViT` `N=3` family!):**
    - `vit_base` (`346.3 MB` raw, `292.3 MB` solo `zstd`). `facial_emotions` delta = `240.5 MB` (`69.4%` of raw, `82.3%` of solo). `falconsai_nsfw` delta = `251.2 MB` (`72.5%` of raw, `85.9%` of solo).
    - **Storage (`N=3` real models):** Raw = `1,032.7 MB` | Solo compressed = `876.9 MB` | **Shared-base delta = `784.0 MB` (`-24.1%` vs raw, `-10.6%` vs solo)**. Break-even is **`N = 2`**.
    - **Crucial honesty on DRAM *bandwidth*:** Unlike LoRA (`1.0%` delta), a *full* fine-tune delta still has `~7–8 b/w` of entropy (`240 MB / 343 MB × 32b ≈ 22b` for F32, `~7.5–8.5 b/w` for BF16!) — so reading `N` full-finetune deltas concurrently reads **`10.5 + N × 8 b/w`** vs **`N × 10.5 b/w`** solo: **only a `~24%` asymptotic bandwidth saving** (at `N=8`: `74.5` vs `84 b/w` = `1.13×`), NOT `8×`! **UNLESS** the update is **sparse/structured** (e.g. `1–5%` layer/row fine-tuning, `k`-bit delta quantization = lossy, or exact **delta-from-base** for `N=8` live checkpoints!).
    - **Big honest catch for `full fine-tune` vs `LoRA`:** `H13` wins **`~1.2–1.3×`** on real full fine-tunes (`N ≥ 2`), while `H12` (LoRA/sparse-patch exact versions) wins **`~4–12×`**! Combining both in one unified versioned `PLW\x01` format (dispatching exact `affine-delta` for full-FT versions and `low-rank/sparse` for LoRA/patch versions) covers **every** model update lifecycle!
- **Exactness:** **Contract B** (`0` bit diffs per version; atomic commit/rollback via `PLW\x01` CRC32C version manifest + crash truncation recovery).
- **Failure Modes:** For full fine-tunes with `delta_rel_l2 > 1.0` (`bert_base → bert_base_ner`: `1.28`), delta hurts (`-1.5%` only!) — must auto-fallback to independent base!
- **Kill Criterion:** Kill full-FT delta *bandwidth* claim if decoded delta `b/w` exceeds `0.85 × solo_b/w` on held-out real BF16 fine-tunes (measure exact BF16 LLM fine-tune delta when available, since ViT/RoBERTa are F32).

---

## Family 5 — Shifting Exactness Cost Off Hot Path & Observed-Waste Elimination *(Abandons Exponent Coding, Speculation & Precision Refinement!)*

### H14: Energy-First Byte-Aligned Exact Execution Layout (`12b`/Byte-Split Zero-Bit-Shift Unpack)
- **Mechanism:** *Abandons variable-width bit-packing, speculation, and precision refinement — directly attacks the `3.3–7.5×` GPU-rail energy penalty (`896.9 mJ/t` `REX-4`, `714.1 mJ/t` `E1M7` vs `370 mJ/t` `NF12` vs `211.5 mJ/t` stock MLX BF16!).*
  - Hypothesis: `REX-4` (`35.4 W`) keeps integer ALU/shifter pipelines saturated doing nibble masking, variable-position shifts, SWAR popcount, and escape divergence per 4 weights.
  - **Byte-aligned exact representation:** Store `sm` (`1 B/w`) + **byte-aligned** exponent code (`0.5 B/w` pair loaded as `uint4`, *or* **1-byte exact exponent index for 2 weights** using a 256-entry shared `uchar2` LUT, *or* **plane-segregated `uint4` loads** where 32 lanes process zero-branch chunks and `simd_any(esc_flag)` uses a **single per-chunk bitmap word** instead of per-nibble `(c & c>>1 & c>>2 & c>>3)` SWAR!) — cutting unpack integer ALU instructions by `3–5×`!
  - Plus co-designing **exact `M=1` register layout** to minimize register pressure/spills and maximize memory-level parallelism (lower GPU clocks/voltage while hitting the same `480–520 GB/s` DRAM ceiling!).
- **Exactness:** **Contract B** (`0` bit diffs vs `L32_e4_fma`).
- **Cost Bound:** Targets keeping **`12.0 b/w` (`-25%` bytes, `< 12.5 GiB` on 7B)** and **`≥ 40 tok/s` (`≥ 1.36×`)** while slashing `IOReport` GPU-rail `mJ/tok` from **`897 mJ/t` down toward `300–400 mJ/t` (`> 2×` energy reduction vs `REX-4`, beating/matching `NF12` `370 mJ/t` with `0` bit diffs!)**.
- **Failure Modes:** If `IOReport` GPU-rail penalty turns out to be *kernel-cache/clock-state* or *dispatch-width* rather than ALU instruction density (e.g., if `sys-exec`'s root-cause profiler proves it's L2 thrashing or occupancy!), changing unpack ALU alone won't hit `< 400 mJ/t`.
- **Kill Criterion:** Kill if ALU-minimal byte-aligned kernel cuts GPU-rail `mJ/tok` by `< 20%` vs `REX-4` at equal throughput (`±3%`) on quiet-machine `Qwen2.5-7B`.

### H15: Exact-Prefill NAX-Compatible Co-Design (`L32_e4_fma` Tile-Streaming Zero-DRAM-Materialize Prefill)
- **Mechanism:** *Abandons exponent coding, speculation, and precision refinement — directly attacks the `2.5–4.5×` exact-prefill TTFT regression (`160–188 ms` vs `37–63 ms` MLX on `M=14/128`, plus `level-b-fused` greedy divergence on `Phi-4-mini`!).*
  - First note from `profile_request.py`: on `M=2048` (`545.5 ms`), `mlp_gate_up_down` is `75.2%` compute-bound and `elem_norm_rope_silu_add` is `30.7%` of total R/W bytes (`11.6 GB`)!
  - Two-regime exact prefill:
    1. **Small/medium prefill (`M ≤ 128`):** Stream each compressed matrix tile directly into shared memory / registers, run **exact MLX `M>1` Steel/NAX tile accumulation order** (Wait: match MLX's actual `M>1` matmul tile order rather than forcing `M=1` `L32_e4_fma` — OR decode into a tiny **`≤ 4 MiB` L2/SLC-resident slab** reused directly by MLX's own NAX `matmul` without hitting DRAM!). Wait: `slab-exact` already exists — why was `layer-exact` slow (`160–188 ms`)? Because of per-layer synchronization/launch overhead and decoding full layers (`~136–300 MB` >> SLC!) instead of **per-slab chunked async pipelining** (`≤ 4 MiB` fitting M5 Max SLC/L2)!
    2. **Large prefill (`M ≥ 512`):** Decode into a double-buffered `≤ 4 MiB` ring buffer (overlapped across Metal command queue) fed straight into native **M5 Max NAX `matmul`** (`0` bit diffs vs stock MLX `M>1`!) + fuse `RMSNorm`/`RoPE`/`SiLU*up` to shave the `11.6 GB` elementwise traffic!
- **Exactness:** **Contract B** (`0` bit diffs vs stock MLX `M>1` prefill — explicitly tested on `Phi-4-mini` + `Qwen2.5-7B`!).
- **Cost Bound:** Target **p95 TTFT within `≤ 5%` of stock MLX BF16** on `M=14`, `M=128`, and `M=2048` (turning a `2.5–4.5×` regression into `≤ 1.05×`, while keeping `< 12.5 GiB` peak footprint!).
- **Failure Modes:** If MLX `matmul` internally splits `K` differently when fed sliced `4 MiB` row-blocks vs full `(N, K)`, tiling along `N` (rows) preserves exact `K`-reduction order, whereas tiling along `K` breaks it! **Must tile along `N` (output rows) ONLY** so every row's full `K` dot product runs untouched in native MLX NAX!
- **Kill Criterion:** Kill any variant that either (a) produces `> 0` bit diffs vs stock MLX `M>1` on `Qwen2.5-7B` or `Phi-4-mini`, OR (b) exceeds `1.10×` stock MLX `M=14/128/2048` TTFT.

---

## Summary Comparison & Top-3 Ranked Mechanisms for Real Silicon Prototyping

| # | Family | Hypothesis | Abandons Exp/Spec/Ref? | Contract | Primary Gain (`Qwen2.5-7B` / Target) | Realistic Bottleneck |
|---|---|---|---|---|---|---|
| **H1** | F1 | `INT6_g32_e8m0` disjoint Contract-A `lm_head` | Partial (uses INT6+res) | **A** | `-59%` `lm_head` read (`6.3 b/w`), `12.5 b/w` disk; **`~1.05×` 7B / `~1.10×` 0.5B** | `lm_head` is only `8.8%` of 7B time |
| **H2** | F1 | `INT6` dual-use `lm_head` verifier in self-spec | No | **A** | Halves `lm_head` verify cost on 200K-vocab (`Phi-4-mini`) | Marginal on 49K vocab |
| H3 | F1 | Ziv BF16 rounding-bin (`lm_head`/blocks) | No | B | **`0.00%` — KILLED** | `√K` slack math wall |
| H4 | F1 | Exact KV-page attention pruning | Partial | B | `1.13×` cap at 32K (`1.01×` at 128) | Diffuse heads fail `gap > 17` |
| H5 | F1 | Exact `down_proj` SiLU col suppression | Partial | B | `1.03–1.09×` theoretical | SiLU rarely exact-zero; gather overhead |
| **H6** | F2 | Entropy-gated exact tree self-spec (`b=4` free!) | No | **B** | Targets `PRISM-SPEC` prose weakness (`0.95 → ~1.3–1.4×`) | Draft step latency if not `M_draft=2` batched |
| H7 | F2 | Batched `REX-4` `b=4..8` exact serving | No | **B** | `~180+ tok/s` agg (`4×` BW amortize, `<12.5 GiB`) | Aggregate only, not `b=1` latency |
| H8 | F2 | Exact radix KV/prefix reuse | **Yes** | B | `>10×` TTFT on shared prefixes | Standard `SGLang`/vLLM idea |
| H9 | F3 | Bit-plane LUT-GEMM (`T-MAC`) | **Yes** | A/B? | Energy-only (still reads `10.5+ b/w`) | Breaks `L32_e4_fma` associativity |
| H10 | F3 | Exact CLA tile deduplication | **Yes** | B | **`~0%` — PRE-KILLED** | `84b` tile entropy on dense BF16 |
| H11 | F3 | Exact SVD + sparse residual | **Yes** | B | **KILLED** (`11.4 b/w`, `100%` surv) | Flat spectrum (`top_256 = 22.5%`) |
| **H12** | F4 | **Shared-base `N` concurrent exact LoRA versions** | **Yes** | **B** | **`7.4–9.6×` mem & `~7.8×` DRAM BW at `N=8` (`N=2` break-even!)** | LoRA/adapter only (not full-FT) |
| **H13** | F4 | **Shared-base `N` concurrent exact full-FT deltas** | **Yes** | **B** | **`-18%` to `-24%` RAM (`N=3` ViT real!), `~1.13–1.24×` BW at `N=8`** | High residual entropy (`~7–8 b/w`) |
| **H14** | F5 | **Energy-first low-ALU byte-aligned exact kernel** | **Yes** | **B** | **`897 → ~300–400 mJ/t` GPU-rail (`>2×`!) at `0` diffs** | Needs root-cause confirmation |
| **H15** | F5 | **Row-tiled `≤4 MiB` SLC-slab exact NAX prefill** | **Yes** | **B** | **`2.5–4.5×` TTFT regression → `≤ 1.05×` MLX (`0` diffs!)** | Must tile `N` only, never `K` |

### Top 3 Strongest Independent Mechanisms to Prototype on Real M5 Max Silicon (Cycle 2)

1. **Rank #1 — `H14` + `H15` Combined: Energy-First, Exact-Prefill-Native Execution Engine** *(Family 5, abandons exp/spec/ref!)*  
   - **Why #1:** Attacks the **two biggest verified blockers** preventing Living Weights from beating stock MLX everywhere right now — the **`3.3–7.5×` GPU-rail energy penalty** (`897 mJ/t` vs `211 mJ/t`) and the **`2.5–4.5×` exact-prefill TTFT regression** (`160–188 ms` vs `37–63 ms`) — across **`100%` of the model** (Amdahl `f = 1.00`, Contract B `0` bit diffs!). Row-tiled `≤ 4 MiB` SLC-resident decoding into native NAX `matmul` solves prefill cleanly without `K`-split divergence.
2. **Rank #2 — `H12` (+ `H13` Fallback): Multi-Version Concurrent Shared-Base Exact Serving** *(Family 4, abandons exp/spec/ref!)*  
   - **Why #2:** Delivers **order-of-magnitude gains (`7–10×` memory, `~4–8×` concurrent DRAM bandwidth at `N=8`, break-even at `N=2`)** that single-model `10.5 b/w` entropy **fundamentally forbids**, directly solving real enterprise/agentic multi-tenant serving (with crash-safe `PLW\x01` rollback, exact `0`-bit-diff version outputs, and `H13` affine-delta support for real full fine-tunes where `exact_eq ≈ 0%`).
3. **Rank #3 — `H1` + `H2` (Stacked with `H6` Entropy-Gated Tree Self-Spec): `INT6_g32_e8m0` Disjoint Contract-A `lm_head` + Dual-Use Verifier** *(Families 1 + 2!)*  
   - **Why #3:** Already **proven mathematically and empirically** in `exp1b` (`6.3 b/w` read / `12.3–12.5 b/w` joint disk, `0.05–0.51%` hard survivors, `0` unsound prunings across 4 models + 12 adversarial tests!). Honest scope: standalone Amdahl cap is `1.05×` on `Qwen2.5-7B` (`lm_head = 8.8%`) and `~1.10×` on `Qwen2.5-0.5B` / `200K`-vocab tied heads — so it shines as a **clean, composable stacker** fixing `PRISM-SPEC`'s `Phi-4-mini` 200K-vocab weakness (`H2`) alongside `M_draft <= 2` entropy-gated tree verification (`H6`) targeting prose (`0.95× → >1.3×`).

---

## Timestamp & Provenance
- `2026-12-21T12:50:30Z`: Sealed Cycle 1 `hypotheses_12plus.md` after completing `invention_log.md` (`12:41:37Z`), `profile_request.py` (`12:42:47Z`), `exp1_adaptive_read.py` (`12:47:26Z`), and `exp1b_deep_intq.py` (`12:50:11Z`). Zero model weight bytes downloaded (`HF_HUB_OFFLINE=1`).
