# Beyond-Exponents Information Theory, Cross-Model & Automated Discovery Report (`moonshot-math`)

**Mandate:** 100% offline (`HF_HUB_OFFLINE=1`, **0 B downloaded**), **100% CPU-only** (`numpy`/`scipy`/`zstandard`/pure Python — zero GPU/MLX usage while GPU belonged to `@metal-kern` / `@format-rust` / `@prism-spec`).  
**Consolidated Data:** [moonshot_math_results.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/moonshot/moonshot_math_results.json)  
**Reproducible Scripts:** [m1_hidden_structure.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/moonshot/m1_hidden_structure.py), [m1_drilldown.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/moonshot/m1_drilldown.py), [m2_cross_deps.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/moonshot/m2_cross_deps.py), [auto_discover.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/moonshot/auto_discover.py), [m3_verify_discoveries.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/moonshot/m3_verify_discoveries.py), [m4_track_d_deep.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/moonshot/m4_track_d_deep.py).

---

## Executive Verdict — Can Anything Shatter the `~10.55 b/w` Exponent-Only Ceiling?

**Rigorous answer: NO magic compression cliff hides inside single-model BF16 mantissas (`~10.5 b/w` is a true physical wall for standalone lossless weights), so beating `1.52×` live decode throughput requires architectural paradigms like `PRISM-SPEC` (`#64`), NOT mantissa magic.** However, we discovered **five real, rigorously verified gains** (and proved tight negative bounds everywhere else):

1. **Automated Discovery (`M3`) + Exact Row/Col Exponent Shift (`M1`) Break *Below* `H_exp + 8` by `-0.113 b/w` on `Qwen2.5-7B-Instruct`:**
   - Unseeded evolutionary search independently discovered **`em3` / `em8` joint coding** of `(exp, mant_hi3)` (capturing **100% of `I(mant; exp)` plus ~95% of `(7 - H_mant)`** inside a single 256-entry 8-bit codebook — **`+0.0020 b/w`** from full 16-bit `H_u16` on `q_proj` and `gate_proj`!).
   - Adding **exact bijective adaptive row/column integer exponent shifting** (`exp[r,c] - rm[r] - cm[c]`, charging full `8 b/row, 8 b/col`!) cuts `Qwen2.5-7B` `H_exp` by **`+0.0378 b/w` net** (shuffled control: `-0.0438 b/w`) and slashes `REX-3` `top-7` escapes from **`3.322% -> 2.802%` (`-15.7%`, `-0.893 pp` on `gate_proj`!)**.
   - Combined `em3_rc` reaches **`10.5226 b/w`** on `Qwen2.5-7B-Instruct` (**`-0.1126 b/w` below exponent-only `10.6352` ≈ `-107 MB` on 7B, `~1.07 GB` on 70B**), **`10.4962 b/w`** on `SmolLM2-1.7B`, and **`10.5306 b/w`** on `Qwen2.5-0.5B`.
2. **Real Cross-Model Fine-Tune Families (`M2.2`) Shrink `-10.9%` to `-20.7%` Below Solo Byte-Split Zstd (Beating ZipLLM/BitX XOR!):**
   - `roberta_base -> roberta_go_emotions`: `498.7 MB` raw → `422.6 MB` solo → `355.1 MB` XOR (`BitX`) → **`335.0 MB` affine monotonic-`ord` delta (`-20.7%` vs solo, `-32.8%` vs raw, `20.1 MB` smaller than XOR!)**.
   - `vit_base -> facial_emotions` / `falconsai_nsfw`: **`-17.7%` / `-14.1%` vs solo (`-29.9%` / `-26.8%` vs raw)**.
   - `bert_uncased -> colbert_v2`: **`-10.9%` vs solo (`-24.5%` vs raw)**.
   - `bge_small -> e5_small_v2` (`FP16-in-F32 -> FP16-in-F32`): **`-6.6%` vs solo (`-57.4%` vs raw)** via exponent-aligned delta (`56.9 MB` vs `60.3 MB` XOR; naive `ord`/`aff` *hurt* to `69.7`/`113.7 MB` by breaking 13 trailing zero bits!).
3. **Deep Track D (`M4`) — `q | q_center` Conditioning & `MXFP4` `E8M0` Collapse:**
   - Conditioning quantized `q` on the **already-stored** group center **`q_center = -bias / scale`** yields **`+0.055` to `+0.097 b/w`** real held-out gain (`+0.000` shuffled!). Combined with exact `(scale, bias)` coding (`0.500 -> 0.231–0.248 b/w` at `g64`; discovered **`MI(ms_hi2; mb_hi2) = 0.1446 b/group`** at `N=1,060,864`!), **already-quantized `Q4 g128` drops `4.250 -> 3.692–3.757 b/w` (`-11.6%` to `-13.1%` lossless!)**, and **`Q4 g64` drops `4.500 -> 3.949–4.011 b/w` (`-10.9%` to `-12.2%`)**.
   - **`OCP MXFP4` (`E2M1 + E8M0/32`, `4.250 b/w`)**: `E8M0` collapses **`-85%` to `-90%` (`0.250 -> 0.026–0.038 b/w`)**, yielding **`4.025–4.057 b/w` (`-4.5%` to `-5.3%`, `zstd 3.954 = -7.0%`)** — and **`4.039–4.047 b/w` (`-4.8%` to `-5.0%`) even at hardware-aligned `T=256, a16`**. This directly complements **`@prism-spec`'s `MXFP4-CS` (`11.2585 -> ~11.05 b/w` on disk!)**.
4. **Hard Negative Bounds Proven (`0` Overclaiming):**
   - **Low-rank SVD + exact residual** fails on ALL 22 standalone BF16 matrices (even `smollm17b_L0_q_proj` with real `R²(16) = 0.4725` vs `shuf64 = 0.0881` yields `11.405 b/w` vs `H_u16 = 10.798`), and on lossless fine-tune deltas (`vit_base -> facial_emotions` `r=32` captures `86.6%` of `ΔW` energy, yet lossless SVD+residual barely ties pure `ord` delta: `1,576 KB` vs `1,582 KB`).
   - **Reversible integer lifting** (Haar S-transform, 3-shear DCT-II rotation, 2D MED, row/col delta/XOR) loses **`-0.20` to `-0.66 b/w`** on `u16`/`ord`/`mant`.
   - **Held-out ML mantissa predictors (LogReg, 2-layer ReLU MLP, Histogram GBDT, Order-2 table)** confirm that beyond `I(mant_hi; exp)` (which **matches analytical i.i.d. Gaussian `0.0533 b` / Laplace `0.0280 b`**!), normal transformer mantissa bits `m3..m0` are computationally indistinguishable from uniform (`<= 0.0005 b/bit`; `noE` is strictly negative everywhere!).
   - **`Qwen2.5-7B-Instruct` untied `embed_tokens ↔ lm_head` (`2.18 GB` = 14.3% of model!)**: **`cos = 0.0009`, `row_med = 0.0012` (`shuf = -0.0004`), `sign_eq = 0.5006`, `MI_exp = 0.0097 b/w`** — completely uncorrelated! Cross-layer `q/k/v/o/gate/up/down` and same-layer `gate↔up` / `k↔v` are all `|cos| < 0.02` (delta hurts by `-0.52` to `-0.99 b/w`).
   - **Scalar K-means / Voronoi + exact residual** (`k=16/64/256`): `11.18–11.52 b/w` (strictly worse than `10.50–10.62`).
5. **Checkpoint-Lineage Forensic Discoveries (Do NOT Mistake for Universal Laws!):**
   - `hf_qwen25_05b` (BF16): **`57.06–57.31%` even mantissas** across ALL layers (`mod4 = [0.286, 0.216, 0.285, 0.213]`), matching simulated `N(0,0.02²) -> FP16 -> BF16 RTNE` (`56.31%`, `[0.282, 0.220, 0.281, 0.217]`) — absent in `Qwen2.5-7B` (`50.01%`) and `SmolLM2-1.7B` (`50.00%`).
   - `hf_modernbert_base` (true FP32): **model-wide `b0_p1 = 0.3734` (`3/8`, `z = -506σ`)** across `tok_embeddings`, `L0 Wqkv`, `L10 Wqkv` (`zero_frac = 0.0000`, `b1..b15 = 0.5000`), an exact IEEE half-ULP RTNE fingerprint (`-0.047 b/w` on bit 0 alone).
   - `Qwen2.5-7B` `embed_tokens` tail (`rows 150000..152048`): `0` duplicate rows across all `152,064`, yet **`H_u16 = 9.438 b/w` (`-1.06 b/w`!)**, **`MI = 0.7514 b/w`**, driven by **`±1.25×2^-123` (`0x0220` / `0x8220`) ghost weights** (`6.25%` of tail rows, `5.08%` of `rows 0..256`).

---

## Track M1 — Mantissa Structure, Spectral/Lifting Bounds & Row+Col Exponent Shift

### M1.1 Spectral / Low-Rank + Exact Residual (`W = U_r Σ V_r^T + R_exact`)

Bijection `ord_to_float_u16(W_hat_ord + d_ord) == W_u16` verified `0`-bit exact on all 22 matrices (`m1_hidden_structure.py`). Full BF16 & FP8 factor costs charged:

| Matrix (`m×n`) | `H_u16` | Best `r` | `R²(r)` (shuf `r=64`) | Shannon Gain | Exact `ord` Tot (BF16 / FP8 fac) | Non-bijective float-res LB |
|---|---:|---:|---:|---:|---:|---:|
| `qwen7b_L0_q_proj` (`3584×3584`) | 10.581 | 16 | 0.242 (0.050) | 0.20 b | 12.000 / 11.93 | 10.601 (`r=4`) |
| `qwen7b_L0_k_proj` (`512×3584`) | 10.581 | 4 | 0.036 (0.170) | 0.01 b | 12.269 / — | 10.647 (`r=1`) |
| `qwen7b_L0_gate_proj` (`4096×3584`*) | 11.039 | 16 | 0.138 (0.049) | 0.11 b | 12.064 / 12.00 | 11.126 (`r=1`) |
| `qwen7b_L27_k_proj` (`512×3584`) | 10.677 | 4 | 0.049 (0.170) | 0.01 b | 12.166 / — | 10.732 (`r=1`) |
| `qwen7b_embed_tokens_full` (`152064×3584`) | 10.538 | 32 | 0.098 | — | 11.899 / — | 10.657 (`r=1`) |
| `qwen7b_lm_head_full` (`152064×3584`) | 10.541 | 8 | 0.119 | — | 11.917 / — | 10.549 (`r=1`) |
| `smollm17b_L0_q_proj` (`2048×2048`) | 10.798 | 16 | **0.473** (0.088) | 0.46 b | 11.405 / 11.28 | 10.760 (`r=1`) |
| `granite125m_word_emb` (`16384×768`) | 10.374 | 1 | **0.222** (0.221) | 0.18 b | 10.870 / 10.86 | 10.400 (`r=1`) |

*\*Row-strided 4,096-row slice. Note `smollm17b_L0_q_proj` hits `R²(64)=0.700` (Shannon gain `0.87 b`), yet BF16 rounding + `(U, V)` factor cost still lose by `+0.42–0.61 b/w`.*

### M1.2 Reversible Integer Lifting Transforms (Bijections Unit-Tested!)

`S-transform`, `3-shear DCT-II/Haar rotation`, `2D MED`, and 1D/2D `delta`/`XOR` all **hurt** raw/monotonic float space (`-0.20` to `-0.66 b/w`, matching shuffled controls). The lone positive outlier was **`qwen7b_L0_gate_proj` `exp_8b`: `+0.0496 b/w` (vs shuffled `-0.2054 b/w`, a `+0.255 b/w` real spatial gap)** — which led directly to full-model exact row+col exponent shifting below.

### M1.3 Exact Bijective Row+Column Exponent-Mode Shifting + `em3` (ALL Layers!)

Full `8 b/row` + `8 b/col` overhead charged (conservative; actual shift entropy is ~2–3 b). `embed_tokens`/`lm_head` row-strided `1/4` with exact weight `4.0` (so column overhead is `4×` conservatively overcharged). `em3` = joint `(exp, mant_hi3)` + 5 raw bits (`sign, mant_lo4`):

| Model (2D BF16 Elems) | `H_exp` Raw → Adaptive RC (`Net`, Shuf) | `esc7` Raw → RC (`REX-3`!) | `esc15` Raw → RC (`REX-4`) | `em3_raw` → **`em3_rc`** |
|---|---:|---:|---:|---:|
| **`Qwen2.5-7B-Instruct`** (`7.615B`) | `2.6352 → 2.5974` (**`+0.0378`**, `-0.0438`) | **`3.322% → 2.802%`** (`-15.7%`!) | `0.0297% → 0.0280%` | `10.5608 →` **`10.5226`** |
| `SmolLM2-1.7B-Instruct` (`1.711B`) | `2.5748 → 2.5696` (`+0.0052`, `-0.0078`) | `2.870% → 2.818%` | `0.0225% → 0.0222%` | `10.5018 →` **`10.4962`** |
| `Qwen2.5-0.5B` (`494.0M`) | `2.6155 → 2.6012` (`+0.0143`, `-0.0164`) | `2.812% → 2.733%` | `0.0264% → 0.0293%` | `10.5459 →` **`10.5306`** |
| `Granite-Embed-125M` (`124.5M`) | `2.6188 → 2.6019` (`+0.0169`, `-0.0208`) | `3.029% → 2.899%` | `0.0288% → 0.0274%` | `10.4987 → 10.4905`* |

*\*Granite `em3` covers `48.05%` matched role substrings (`word_embeddings`, `query`, `key`, `value`); `H_exp` and `esc` cover 100% of 2D tensors. Note on `Qwen2.5-7B`: `gate_proj` (`25.0%` of weights!) gains **`+0.0440 b/w` (`esc7 -0.893 pp`!)**, `q_proj +0.0524`, `k_proj +0.0678`, `down_proj +0.0209`, `up_proj +0.0197`.*  
**Caveat:** `em3_raw`/`em3_rc` figures above are plug-in entropies (`~0.002 b/w` codebook cost for `em8` verified separately in `m3_verify_discoveries.json`).

### M1.4 Deep Mantissa Forensic Audit (Theory + Held-Out Nonlinear Predictors)

- **Analytical origin of `I(mant; exp) = 0.037–0.049 b/w`:** Pure i.i.d. `N(0, 0.02²)` rounded to BF16 gives **`MI = 0.05332 b/w`**; matched-variance Laplace gives **`0.02802 b/w`**. Real LLM weights sit cleanly between Gaussian and Laplace — the entire `~0.04 b/w` intra-word MI comes from the **falling PDF slope across each power-of-2 binade**, NOT hidden correlations!
- **Held-out LogReg / 2-layer ReLU MLP / Hist-GBDT / Order-2 (disjoint rows, 100k train / 100k val):**
  - Across all 5 standard linear matrices (`qwen7b L0 q_proj`, `L14 gate_proj`, `smollm17b L12 gate_proj`, `qwen05b L10 q_proj`, `granite125m L6 query`):
    - `m6 (MSB)` w/ `cur_exp`: **`+0.026` to `+0.033 b/bit`** (real PDF slope); **w/o `cur_exp`: `-0.0012` to `-0.0024` (ZERO, matches shuffled `-0.0017` to `-0.0027`!)**.
    - `m5` w/ `cur_exp`: **`+0.0075` to `+0.0104`** (GBDT); **w/o `cur_exp`: `-0.0013` to `-0.0022` (ZERO)**.
    - `m3` / `m0 (LSB)`: **`<= 0.0005 b/bit`** (except `qwen05b` `m0 = +0.0010` from its FP16→BF16 RTNE even-parity bias!).
    - `sign` (fixed leak-free check excluding `feats[:, 0]`!): **`-0.00833 b/bit`** (ZERO). *(Disclosed bug: `m1_results.json`'s raw `sign_mlp` field leaked `feats[:, 0]` and is superseded by `meta.fixed_sign_mlp_no_leak`.)*
  - `qwen7b_embed_crop` (`rows 0..256` byte/control tokens) had real `m6..m0` gains (`+0.060` to `+0.093`) purely from **`5.08%` ghost values `0x0220 / 0x8220` (`±1.25×2^-123`)**.
  - **Mean-centering check on ModernBERT `tok_embeddings`:** raw `acf1_b0 = +0.06376` equaled `(p - 0.5)² / 0.25 = 0.06408` (`P(b0_t == b0_{t-1}) = 0.53213 == p² + (1-p)² = 0.53206`) — **zero** lag-1 correlation beyond the `3/8` global LSB bias.
  - **1D K-means / Voronoi + exact `ord` residual (`k=16/64/256`):** `11.18–11.52 b/w` across all 6 matrices — strictly worse than direct entropy coding.

---

## Track M2 — Cross-Tensor, Cross-Layer & Cross-Model Dependencies

### M2.1 Intra-Model Bounds (`Qwen2.5-7B-Instruct` & `SmolLM2-1.7B-Instruct`)
- **`Qwen2.5-7B` untied `embed_tokens` ↔ `lm_head` (`1.090 GB` each = `2.18 GB` / 14.3% of model):** `cos = 0.0009` (`row_med = 0.0012`, `shuf = -0.0004`), `sign_eq = 0.5006`, `exp_eq = 0.1978`, `MI_exp = 0.0097 b/w`, `H_lm = 10.580 → ord 11.809 / aff 12.290 / row_aff 12.553`. **Verdict: independent.**
- **Same-layer (`gate↔up`, `k↔v`) and cross-layer (`L↔L-1`):** All matrix roles show `|cos| = 0.000–0.010`, `MI_exp <= 0.004`, delta hurts by `-0.52` to `-0.99 b/w` (only `L0 gate_vs_up` had `MI_exp = 0.184` but `cos = 0.0001`, delta `-0.631 b/w`). Only tiny 1D `layernorm` vectors correlate (`cos = 0.942–0.997`, `+0.75` to `+2.20 b/w`, `<0.01%` of model bytes).

### M2.2 Real Cross-Model Fine-Tune Families (Parent Prerequisite Charged & Disclosed!)

All methods verified `0`-bit exact roundtrip; unmatched tensors charged at `zstd:19` byte-split + `1 B`/tensor method tag. Matched tensors use `zstd:6` byte-split:

| Family (`Parent → Child`) | Matched | Precision | Child Raw | Solo `zstd` | XOR (`BitX`-style) | `ord` ZZ | Affine `ord` | `expalign` | **Best / tensor** (vs Solo / Raw) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`roberta_base → roberta_go_emotions`** | 197/202 | `FP16→F32` | 498.7 MB | 422.6 MB | 355.1 MB | 342.7 MB | **335.4 MB** | 343.3 MB | **`335.0 MB` (`-20.7%` / `-32.8%`)** |
| **`vit_base → facial_emotions`** | 198/200 | `F32→F32` | 343.2 MB | 292.3 MB | 248.9 MB | **241.0 MB** | 241.0 MB | 245.5 MB | **`240.5 MB` (`-17.7%` / `-29.9%`)** |
| **`vit_base → falconsai_nsfw`** | 198/200 | `F32→F32` | 343.2 MB | 292.3 MB | 260.2 MB | **252.0 MB** | 252.0 MB | 256.0 MB | **`251.2 MB` (`-14.1%` / `-26.8%`)** |
| **`bert_uncased → colbert_v2`** | 149/201 | `F32→F32` | 438.3 MB | 371.7 MB | 339.4 MB | **331.4 MB** | 336.4 MB | 332.9 MB | **`331.0 MB` (`-10.9%` / `-24.5%`)** |
| **`bge_small → e5_small_v2`** | 199/200 | `FP16→FP16` | 133.4 MB | 60.9 MB | 60.3 MB | 69.7 MB* | 113.7 MB* | **56.9 MB** | **`56.9 MB` (`-6.6%` / `-57.4%`)** |
| `bge_small → msmarco_minilm_l12` | 199/202 | `FP16→F32` | 133.4 MB | 113.8 MB | 113.7 MB | 114.0 MB | 114.2 MB | **110.0 MB** | `109.9 MB` (`-3.4%` / `-17.6%`) |
| `bert_uncased → bert_base_ner` | 148/201 | `F32→F32` | 433.3 MB | 368.2 MB | 371.8 MB | 378.3 MB | 382.3 MB | **362.8 MB** | `362.7 MB` (`-1.5%` / `-16.3%`) |
| `t5_small → flan_t5_small` | 33/190 | `BF16→F32` | 307.8 MB | 260.7 MB | 262.1 MB | 262.6 MB | 263.8 MB | **259.8 MB** | `259.8 MB` (`-0.3%` / `-15.6%`) |

*\*Parent prerequisites (not included in child delta): `vit_base` 346.3 MB, `roberta_base` 498.8 MB, `bert_uncased` 440.4 MB, `t5_small` 242.0 MB, `bge_small` 133.5 MB. On `FP16-in-F32 -> FP16-in-F32` (`bge -> e5`), `ord` and `float32 α * W` destroy the 13 exact trailing zeros — `expalign` preserves them!*  
**Low-rank SVD of `ΔW` (exact FP32 factors + exact `ord` residual):** Despite huge variance captured (`vit -> facial_emotions L0.key`: `r=32` explains `86.6%` of `ΔW`), lossless SVD+residual (`1,576 KB`) barely ties pure `ord` delta (`1,582 KB`). SVD wins dramatically for *lossy* deltas, not exact *lossless* deltas.

---

## Track M3 — Automated Discovery (`auto_discover.py` + `m3_verify_discoveries.json`)

Every primitive (`xor_bit`, `swap_bits`, `rotl`, `xor_shr/shl`, `gray`, `float_ord`, `zigzag`, `add_const`, `mul_odd`, `feistel`, field-masked `row/col delta/xor`, `s_lift`, `med_2d`) passed exact bijection unit tests on `W = 8, 16, 32` with odd `13×17` shapes and adversarial edge words.

**Key genuine discovery (`em8_csr`, found unseeded in 5.1 s on `Qwen7B q_proj`!):**
Evolution placed `[m4..m6, e0..e4]` (`exp_lo5 + mant_hi3`) into a **single 8-bit joint symbol**, leaving `[sign, mant_lo4]` as 5 raw bits (and separating `exp_hi3`, which is nearly constant!). Verified independently at multi-million-element scale (NO chunking/table artifacts!):

| Matrix | `exp_only + raw8` | Full `H_u16` | **`em8_csr` (256-entry LUT + CSR `exp_hi3`)** | Gap vs `H_u16` | `MI_cap` (`k=3` vs `MI_tot`) |
|---|---:|---:|---:|---:|---:|
| `qwen7b_L0_q_proj` | 10.6473 | 10.5806 | **`10.5826`** (`esc=0.0000%`) | **`+0.0020 b/w`** | `0.0648` (`167%`!) |
| `qwen7b_L14_gate_proj` | 10.5898 | 10.5160 | **`10.5180`** (`esc=0.0000%`) | **`+0.0020 b/w`** | `0.0719` (`156%`!) |
| `smollm17b_L12_q_proj` | 10.6559 | 10.5892 | **`10.5919`** (`esc=0.0001%`) | **`+0.0027 b/w`** | `0.0643` (`168%`!) |
| `granite125m_L6_query` | 10.5671 | 10.4878 | **`10.4967`** (`esc=0.0000%`) | **`+0.0089 b/w`** | `0.0721` (`148%`!) |
| `qwen7b_embed_2048` | 10.5886 | 10.4886 | `10.6050` (`esc=0.3174%`) | `+0.1164`* | `0.0852` (`120%`) |

*\*Why `MI_cap(k=3) > 100%` of `MI_tot`: `em8` captures BOTH `I(mant; exp)` AND `(7 - H_mant)` from the non-uniform top 3 mantissa bits (`m6` `p1=0.417`!), using only one `128 B` codebook! On `embed_tokens`, `0x0220/0x8220` caused `0.317%` `exp_hi3` escapes; using `(top-31 exp_code, mant_hi3)` fixes that cleanly.*

**Other domains (strict honesty & bug catches):**
- **FP16 (`mxbai`):** `byte_split` (`sign|exp5|mant_hi2` = `13.4886`) already captures most of `I(m_hi; exp)` (`H(e5,mhi3)+8 = 13.4866`, `-0.0020 b/w`).
- **Q4 nibble pairs (`u8`) & Q8 bytes (`u8`) & MXFP4 E2M1 pairs (`u8`):** EA converged to **identity (`d = +0.00000`)** — raw nibble-pair / byte entropy coding is optimal; no hidden GF(2)/Feistel/spatial mixer beats it!
- **Q4 `(scale, bias)` (`u32`) & MXFP4 `E8M0` (`u8`):** EA discovered **joint `(exp_s, exp_b)` coding** (verified at `N=1,060,864` groups: `H_joint(es,eb) = 1.2414` vs `H(es)+H(eb-es) = 1.2768` vs `H(es)+H(eb) = 1.4058`!) and splitting `E8M0` into low/high nibbles (`1.3201 → 1.2478 b/group`).
- **Disclosed EA caveat caught by shuffled/unseen controls:** On `BF16_Qwen7B_qproj`, splitting `exp_hi3` (`k=1` constant in Qwen) saved `0.002 b/w` locally but suffered a **`+0.998 b/w` canonical-Huffman 1-bit symbol-floor blowup** on unseen `SmolLM2` (`p=0.9999 / 0.0001`). Always use CSR/escape coding rather than raw Huffman on near-constant bit groups!

---

## Track M4 — Deep Track D (Lossless Compression of Already-Quantized Weights)

Pure numpy CPU conversions (exact min-max affine `Q4 g64/g128`, `Q8 g64`, and OCP `MXFP4` `E2M1 + E8M0/32`, **0 B downloaded**, held-out row-half split + shuffled controls):

| Matrix | Format (Raw `b/w`) | `H(q)` | **`q \| center` (Shuf)** | `s+b` / `E8M0` Opt (`zstd19`) | Total `T=1024` (Save) | HW-Align `T=256,a16` (Save) |
|---|---|---:|---:|---:|---:|---:|
| `qwen7b_L14_down_proj` | `Q4 g64` (4.500) | 3.731 | **`3.645` (`+0.087`)** | `0.231` (0.237) | **`3.949` (`-12.2%`)** | `4.231` (`-6.0%`) |
| `qwen7b_L14_down_proj` | **`Q4 g128` (4.250)** | 3.599 | **`3.504` (`+0.097`)** | **`0.113`** (0.116) | **`3.692` (`-13.1%`)** | `4.083` (`-3.9%`) |
| `qwen7b_L14_gate_proj` | `Q4 g128` (4.250) | 3.606 | **`3.518` (`+0.087`)** | `0.114` (0.117) | **`3.707` (`-12.8%`)** | `4.090` (`-3.8%`) |
| `qwen7b_L14_down_proj` | `Q8 g64` (8.500) | 7.717 | **`7.627` (`+0.090`)** | `0.233` (0.237) | **`7.934` (`-6.7%`)** | `8.233` (`-3.1%`) |
| `qwen7b_L14_down_proj` | **`MXFP4` (4.250)** | 3.910 | `q\|e8m0: 3.857` | **`0.026` (`H=0.843/32`)** | **`4.025` (`-5.3%`, z `3.954`)** | **`4.039` (`-5.0%`)** |
| `qwen7b_embed_crop` | **`MXFP4` (4.250)** | 3.919 | `q\|e8m0: 3.846` | **`0.029` (`H=0.917/32`)** | **`4.033` (`-5.1%`, z `3.959`)** | **`4.041` (`-4.9%`)** |
| `qwen7b_L0_q_proj` | `MXFP4` (4.250) | 3.931 | `q\|e8m0: 3.915` | `0.038` (`H=1.214/32`) | `4.048` (`-4.7%`, z `4.019`) | **`4.045` (`-4.8%`)** |
| `smollm17b_L12_gate` | `MXFP4` (4.250) | 3.943 | `q\|e8m0: 3.883` | `0.035` (`H=1.111/32`) | `4.057` (`-4.5%`, z `4.030`) | **`4.047` (`-4.8%`)** |

- **Combinatorial extrema constraint (`∃ q=0 ∧ ∃ q=q_max` per group):** real but small (`+0.013 b/w` at `Q4 g64`, `+0.006 b/w` at `Q4 g128`, `+0.023 b/w` at `Q8 g64`).
- **Practical takeaway for `Q4` / `MXFP4` execution:** For `Q4`, `T=256, a16` alignment erases `q` entropy savings (`~4–6%` net, purely from `scales+biases`), whereas for **`MXFP4`**, nearly **all** of the `-4.8%` to `-5.0%` lossless savings sit inside the tiny `E8M0` scale array (`-85%` to `-90%`), making compressed `E8M0` practical for both **disk storage (`MXFP4-CS` `11.26 → ~11.05 b/w`)** and potentially lightweight runtime decoding. *(Note: `q_center` verified strictly against shuffled controls: `shuf = 3.600 / 3.737 / 3.751`, zero leak.)*

---

## Primary Prior-Art Audit (Verified via Web Search)

| Method / System | What It Already Covers | How Our Findings Differ / Align |
|---|---|---|
| **`DFloat11`** (arXiv:2504.11651, NeurIPS 2025) | Huffman on BF16 `exp` only + GPU LUT decode (`~11 b/w`, `-30%`). | Our **`em8_csr`** (`[exp_lo5, mant_hi3]` + CSR `exp_hi3`) captures `I(mant; exp) + (7 - H_mant)` (`-0.074 b/w`), and **`em3_rc`** adds exact row/col exp shift (`-0.113 b/w` total on 7B). |
| **`ZipNN`** (arXiv:2411.05239) | Byte-split + Huffman/zstd for AI checkpoint storage (explains FP16's win because FP16's byte boundary captures `mant_hi2`!). | BF16's byte boundary cuts *inside* `exp` (`[sign, exp_hi7] | [exp_lo1, mant]`), missing `mant_hi3` — **`em8`** aligns the exact optimal 8-bit boundary for BF16! |
| **`FM-Delta`** (NeurIPS 2024) | Integer-mapped delta + entropy coding for fine-tuned checkpoints (`~50%` cloud storage avg; ranks `BF16 > FP16 > FP32`). | Independently confirms monotonic-`ord` integer delta beats XOR on F32 fine-tunes (`roberta_go_emotions`: `335.0` vs `355.1 MB`!); adds honest `FP16-in-F32` caveat where `ord`/`aff` break trailing zeros and **`expalign`** wins! |
| **`ZipLLM` / `BitX`** (USENIX) | Family clustering + tensor dedup + bitwise XOR delta (`~54%` total hub reduction). | Our M2.2 benchmark gives direct head-to-head proof on 8 real offline pairs that **affine/monotonic-`ord` delta beats XOR by `8–20 MB`** on standard F32 fine-tunes, while **`expalign` beats XOR on `FP16-in-F32`**. |
| **`Statistically-Lossless Quant`** (arXiv:2605.02404), **`BASE-Q`**, **`D²Quant`** | Task/distribution-lossless *lossy* low-bit quantization, dual scales, bias correction. | Strictly orthogonal: Track M4 compresses **already-quantized** `Q4`/`Q8`/`MXFP4` bit-exacts (`0` extra distortion), adding **`q \| q_center`** (`+0.06–0.10 b/w`) and **`E8M0` `-85–90%`**. |
| **OCP `MXFP4` spec** | `E2M1` + `E8M0` per 32 (`4.25 b/w` raw). | Quantifies `E8M0` collapse (`0.84–1.21 b/32w`) + `q \| e8m0` gain for both standalone `MXFP4` and `@prism-spec`'s `MXFP4-CS`. |
