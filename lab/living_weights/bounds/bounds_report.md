# Track A + Track D Early Probe — Information Bounds & Exact Format Design Space

**Offline Mandate:** 100% offline (`HF_HUB_OFFLINE=1`, **0 bytes downloaded**) over the 41 local Safetensors files (`13,414,946,933 B`) in `pzm-review/target/holdout-v3-data/`..`holdout-v7-data/`.  
**Scripts & Raw Data:** [common.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/common.py), [analyze_entropy.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/analyze_entropy.py), [analyze_formats.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/analyze_formats.py), [bounds_cascade_probe.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/bounds_cascade_probe.py), [verify_wire_roundtrip.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/verify_wire_roundtrip.py), [track_d_quant_probe.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/track_d_quant_probe.py), [track_d_random_access_probe.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/track_d_random_access_probe.py), [bounds_report.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/bounds_report.json).

---

## Executive Findings

1. **Where the compressible bits live in BF16:** Nearly **all** redundancy is in the 8-bit exponent (`H_exp = 2.639–2.742 b`, vs `H_sign = 0.997–1.000 b`, `H_mant = 6.957–6.972 b`), giving a global joint entropy floor of **`10.554–10.671 b/w` (`33.3–34.0%` max reduction from 16 b/w)**. Only **`0.037–0.042 b/w`** lives in intra-word `(exp, mant)` mutual information; **horizontal order-1, cross-layer, and tile locality on Qwen2.5-0.5B are indistinguishable from shuffled controls** (except Granite-Embed-125M's real `0.151 b` column locality).
2. **Stored `F32` reality (33 files):** **`2` are BF16-in-FP32** (`hf_t5_base`, `hf_t5_small`: `bf16_frac >= 0.999996`, `H_lo16 = 0.0001`), **`6` are 100% FP16-in-FP32** (`hf_bge_small_en_v15`, `hf_whisper_tiny`, `hf_e5_small_v2`, `hf_roberta_base`, `hf_wav2vec2_base_960h`, `hf_bart_base`: `fp16_frac = 1.0`, `H_lo16 = 2.832–3.000`), **`2` are mixed** (`hf_gte_base_en_v15`: `48.1%` FP16; `hf_gpt2`: `9.2%` BF16 / `9.2%` FP16, `4.59%` zeros), and **`23` are true FP32** (`H_sum_fields = 26.316–27.404 b/w`, `~14–18%` theoretical ceiling).
3. **Breakthrough execution-first format (`C2_2_3_8` SIMD32 Popcount Cascade):** Beats `PHUFF32`, `DF11`, `EXP3-8`, `PEX3`, and `dphnAI/nf12` (`12.023 b/w`!) with **zero Huffman table, zero variable-length bit-shifting, and a 13-byte per-tensor palette in 4 scalar registers**:
   - **`C2_2_3_8`** (`2b -> 2b -> 3b -> 8b`): **`10.751 b/w`** (`t1024_dir`) / **`10.829 b/w`** (full per-tile byte pad + `<IHHH>` dir = **`-32.32%`**) on Qwen2.5-0.5B, **`0.085%` raw escapes**.
   - **`C2_3_8`** (2 levels, 10B palette): **`10.963 b/w`** (`-31.48%`), `0.504%` raw escapes.
   - **`EXP3-8` falsified for 10.9 b/w target:** broad geometric exponent tails (`27.5%, 27.3%, 17.1%, 9.1%, 9.1%, 4.7%...`) force **`9.01–9.34%` escaped triples** (`15.55%` on Qwen2.5 `q_proj`), yielding **`11.423 b/w`** (seq esc), **`11.873 b/w`** (compact indexed), and **`12.594 b/w`** (GPU-aligned esc).
   - **No low-cardinality 2D matrices for Level-C value-LUT:** all 2D linear/embedding matrices in BF16 have `2,772–5,596` unique BF16 values (`6,121–6,723` model-wide).
4. **Track D Early Probe (local MLX 4-bit/8-bit conversions — NOT uniform noise!):**
   - `q4` indices cluster around the bell center (`H(q) = 3.689 b/w` at `g64`, `3.557 b/w` at `g128`).
   - Across **100.0000%** of groups in both models, **`sign(scale) != sign(bias)`**, and **`exp(bias) - exp(scale)`** takes virtually only 2 values (`+3`: ~93% / `+4`: ~7% for 4-bit; `+7`: ~86% / `+8`: ~14% for 8-bit).
   - **Exact full-tensor random-access (`T=1024`)**: **`-10.30%` to `-11.71%`** on top of MLX 4-bit (`4.500 -> 4.020 b/w` g64; `4.250 -> 3.753 b/w` g128) and **`-5.76%` to `-6.01%`** on MLX 8-bit g64.
   - **Fine-grained 16B-aligned GPU tiles (`T=256`)**: alignment + 4B dir eat almost all `q` savings (`q_a16 = 3.957–4.000 b/w`), leaving only **`2.62–5.05%`** total (mostly from `scales+biases`).

---

## 1. Track A — Marginal, Conditional & Shuffled-Control Bounds (41 Models)

### 1.1 BF16 & FP16 Full-Corpus Entropy

| Model | Dtype | Elems (M) | `H_sign` | `H_exp` | `H_mant` | `H_sum` | `H_joint` | Intra-word MI | `k_exp` | `k_u16` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hf_qwen25_05b` | BF16 | 494.03 | 1.0000 | 2.6386 | 6.9573 | 10.5959 | **10.5541** | 0.0418 | 38 | 6,723 |
| `hf_smollm2_135m` | BF16 | 134.52 | 1.0000 | 2.6602 | 6.9719 | 10.6320 | **10.5947** | 0.0373 | 33 | 6,121 |
| `hf_granite_embed_125m` | BF16 | 124.65 | 0.9971 | 2.7420 | 6.9721 | 10.7112 | **10.6711** | 0.0401 | 36 | 6,148 |
| `hf_mxbai_embed_large` | F16 | 335.14 | 0.9992 | 2.5876 | 9.9706 | 13.5573 | **13.5081** | 0.0492 | — | — |
| `hf_deberta_v3_mnli` | F16 | 184.42 | 1.0000 | 2.7394 | 9.9657 | 13.7051 | **13.6650** | 0.0401 | — | — |
| `hf_jina_embed_v2_base` | F16 | 137.38 | 0.9973 | 2.6159 | 9.9721 | 13.5853 | **13.5409** | 0.0444 | — | — |
| `hf_pythia_70m` | F16 | 70.43 | 1.0000 | 2.8698 | 9.9616 | 13.8314 | **13.6734*** | 0.1580 | — | — |
| `hf_gte_small` | F16 | 33.36 | 1.0000 | 2.7822 | 9.9712 | 13.7534 | **13.7159** | 0.0375 | — | — |

*\*On `hf_pythia_70m`, separate embedding/output matrices have distinct exponent means, so per-tensor `Huff16` (`13.2885 b/w`) beats global mixture `H_joint` (`13.6734 b/w`) by Jensen's inequality.*

All 3 BF16 models have **0** `-0.0`, **0** subnormals, **0** `Inf`, **0** `NaN`, and **`0.000%`** zeros. All 5 FP16 models contain `-0.0` (`16–110`) and subnormals (`50,640–487,197`).

### 1.2 Real Structure vs Shuffled Controls (BF16, Miller-Madow + Held-Out Half-Split)

| Metric (8M-elem stratified matrix sample) | `hf_qwen25_05b` (Real / Shuf) | `hf_smollm2_135m` (Real / Shuf) | `hf_granite_embed_125m` (Real / Shuf) | Verdict |
|---|---:|---:|---:|---|
| `H(mant \| exp)` MI_mm (bits) | **0.0502** / 0.0022 (`HO_MI=+0.0385` / `-0.0094`) | **0.0434** / 0.0052 (`+0.0130` / `-0.0253`) | Real (global `MI=0.040`) | **Real** (~0.04 b) |
| `H(sign \| exp)` global MI_mm (bits) | 0.0001 | 0.0000 | 0.0017 | Negligible |
| `H(e_t \| e_{t-1})` horiz MI_mm (bits) | 0.0005 / 0.0002 | 0.0077 / 0.0006 | Real global `~0.01` | **Noise / tiny** |
| `H(e_t ^ e_{t-1})` horiz (bits) | 3.0810 / 3.0819 | 3.2576 / 3.2643 | — | **XOR hurts** vs marginal |
| `H(exp \| row)` mm / `top7` | 2.5638 / 2.5747 (`97.50%` / `97.49%`) | 2.5897 / 2.6507 (`97.10%` / `96.36%`) | 2.6430 / 2.6803 (`96.60%` / `96.42%`) | Tiny (0.01–0.06 b) |
| `H(exp \| col)` mm / `top7` | 2.4765 / 2.4886 (`98.61%` / `98.59%`) | 2.5060 / 2.5530 (`98.41%` / `98.12%`) | **2.4691 / 2.6204** (`98.48%` / `97.39%`) | **Real only in Granite (0.151 b)** |
| `H(exp \| tile_64)` mm / `top7` | 2.5267 / 2.5341 (`98.25%` / `98.20%`) | 2.5490 / 2.6064 (`97.96%` / `97.43%`) | 2.5884 / 2.6382 (`97.66%` / `97.31%`) | **~72% finite-sample bias!** |
| Cross-layer `I(e_L; e_{L-1})` mm | 0.00268 / 0.00011 (`HO=-0.013`) | 0.00102 / 0.00016 (`HO=-0.017`) | 0.00488 / 0.00005 (`HO=-0.002`) | **Zero cross-layer gain** |
| Head-to-head `I(h_1; h_0)` mm | 0.01358 / 0.00067 | 0.04600 / 0.00102 | 0.00129 / 0.00086 | Tiny (0.001–0.045 b) |

**Key BF16 exponent law (geometric decay `×0.5` below peak):**
- `hf_qwen25_05b`: `121: 27.54%`, `120: 27.27%`, `119: 17.08%`, `118: 9.15%`, `122: 9.08%`, `117: 4.67%`, `116: 2.35%`, `115: 1.17%`, `114: 0.59%`, `123: 0.48%`, `113: 0.30%`, `112: 0.15%`.
- Cumulative coverage: **`top-3 = 68.1–71.9%`**, **`top-7 = 96.54–97.13%`**, **`top-15 = 99.95–99.97%`**, **`top-20 = 99.991–99.998%`**.
- **Consequence:** Per-tensor shared palettes beat per-tile palettes on the big Qwen2.5 matrices (`embed`, `mlp_*` = `91.1%` of weights), while `attn_q`/`k`/`o` mildly favor per-tile palettes (`PEX3-t256 = 11.837` vs `PEX3-ten = 12.099` on `attn_q`).

### 1.3 FP32 Corpus Precision Classification (33 `F32` files)

- **BF16-in-FP32 (2):** `hf_t5_base` (`bf16=99.9998%`, `H_lo16=0.0001`, `sum=11.321`), `hf_t5_small` (`99.9996%`, `0.0001`, `11.542`).
- **FP16-in-FP32 (6, all `fp16_frac=1.000`):** `hf_bge_small_en_v15` (`H_lo16=2.832`, `sum=13.581`), `hf_whisper_tiny` (`3.000`, `13.676`), `hf_e5_small_v2` (`3.000`, `13.749`), `hf_roberta_base` (`3.000`, `13.796`), `hf_wav2vec2_base_960h` (`3.000`, `13.681`), `hf_bart_base` (`3.000`, `13.653`).
- **Mixed (2):** `hf_gte_base_en_v15` (`fp16=48.1%`, `bf16=6.2%`, `H_lo16=4.356`), `hf_gpt2` (`fp16=9.2%`, `bf16=9.2%`, `zeros=4.59%`, `H_lo16=14.972`).
- **True FP32 (23, incl. `hf_flan_t5_small`):** `H_lo16 = 15.51–16.00`, `H_sum_fields = 26.316–27.404 b/w`.

---

## 2. Track A Part 2 — Exact Metadata-Charged Bits/Weight (R1–R4 + Cascades + CSPRNG)

Every figure below charges **all** headers, palettes/LUTs, codebooks, escape lists, tile offset directories, and alignment padding. `verify_wire_roundtrip.py` verified **0-byte discrepancy** vs formula and **0-bit reconstruction error** across `9` awkward lengths (`1..4864`), `-0.0`, `NaN` payloads, `±Inf`, subnormals, and real Qwen2.5 `q_proj` (`PEX3-t256`, `EXP3-8`, `C2_2_3_8`).

### 2.1 BF16 Models (Full-Model Weighted Total, Raw = `16.0000 b/w`)

| Family / Representation | `hf_qwen25_05b` (494.0M) | `hf_smollm2_135m` (134.5M) | `hf_granite_embed_125m` (124.6M) | Esc Rate (Qwen) | Notes |
|---|---:|---:|---:|---:|---|
| *Theoretical `H_joint` floor* | *10.5541 (-34.04%)* | *10.5947 (-33.78%)* | *10.6711 (-33.31%)* | — | Empirical plug-in |
| **R3 `PTANS4` (`L=2048, t4096`)** | **10.6444 (-33.47%)** | **10.6480 (-33.45%)** | **10.6487 (-33.45%)** | — | 4-way tANS + flush + 4B dir |
| **R3 `Huff16` ideal** (no tile sync) | 10.6531 (-33.42%) | 10.6614 (-33.37%) | 10.6603 (-33.37%) | — | 256B cb, Kraft verified |
| **R3 `PTANS4` (`L=2048, t1024`)** | 10.7089 (-33.07%) | 10.7124 (-33.05%) | 10.7131 (-33.04%) | — | Tighter random access |
| **★ `C2_2_3_8` Cascade (`t1024_dir`)** | **10.7512 (-32.80%)** | **10.7705 (-32.68%)** | **10.7690 (-32.69%)** | **0.085%** | 13B palette (4 scalar regs!) |
| **★ `C2_2_3_8` Cascade (`t1024_pad`)** | **10.8294 (-32.32%)** | **10.8487 (-32.20%)** | **10.8471 (-32.21%)** | **0.085%** | Full byte-pad + 10B `<IHHH>` dir |
| **★ `C2_3_8` Cascade (`t1024_pad`)** | **10.9632 (-31.48%)** | **10.9866 (-31.33%)** | **10.9916 (-31.30%)** | **0.504%** | 2-level, 10B palette |
| **R3 `PHUFF32` (`t4096, u32sync`)** | 10.7838 (-32.60%) | 10.7909 (-32.56%) | 10.7902 (-32.56%) | — | 32-lane interleaved word-sync |
| **R3 `PHUFF32` (`t1024, u8sync`)** | 10.7934 (-32.54%) | 10.8020 (-32.49%) | 10.8008 (-32.49%) | — | 32-lane byte-sync |
| **R3 `PHUFF32` (`t1024, u32sync`)** | 11.0972 (-30.64%) | 11.1136 (-30.54%) | 11.1088 (-30.57%) | — | Word-sync tax at 1024w |
| **R3 `DF11`-style (`e32, b1024`)** | 10.8406 (-32.25%) | 10.8489 (-32.19%) | 10.8478 (-32.20%) | — | 5b gap/32w + 4B/1024w + cb |
| **R3 `DF11`-style (`e16, b1024`)** | 10.9969 (-31.27%) | 11.0051 (-31.22%) | 11.0041 (-31.22%) | — | 5b gap/16w |
| **R3 `DF11`-style (`e8, b512`)** | 11.3406 (-29.12%) | 11.3489 (-29.07%) | 11.3478 (-29.08%) | — | 5b gap/8w |
| **R2 `EXP4-12` compact** | 11.3573 (-29.02%) | 11.4888 (-28.20%) | 11.3971 (-28.77%) | 2.591% | 16 KiB LUT |
| **R2 `EXP2-6` compact** | 11.3892 (-28.82%) | 11.4218 (-28.61%) | 11.4085 (-28.70%) | 2.424% | 128 B LUT |
| **R2 `EXP3-10` compact** | 11.4091 (-28.69%) | 11.4456 (-28.46%) | 11.4230 (-28.61%) | 0.473% | 4 KiB LUT |
| **R2 `EXP3-8` seq escape** | 11.4227 (-28.61%) | 11.4596 (-28.38%) | 11.4447 (-28.47%) | 9.014% | 0B idx, 3B raw/esc + 1 KiB LUT |
| **R1 `PEX3-tensor`** (shared 7B pal) | 11.6869 (-26.96%) | 11.7790 (-26.38%) | 11.7388 (-26.63%) | 2.813% | 4096-elem blk esc |
| **R1 `PEX3-t256`** (per-tile 7B pal) | 11.7740 (-26.41%) | 11.8128 (-26.17%) | 11.7867 (-26.33%) | 2.468% | `a16`: `12.0138` (Qwen) |
| **R2 `EXP3-8` compact blk-idx** | 11.8729 (-25.79%) | 11.9274 (-25.45%) | 11.9047 (-25.60%) | 9.014% | `gpu` aligned: `12.5943` |
| **R1 `PEX4-base` (ZERO LUT)** | **12.0181 (-24.89%)** | **12.0191 (-24.88%)** | **12.0190 (-24.88%)** | **0.026%** | Matches `nf12` (`12.023`) + fallback! |
| **R1 `PEX4-t256`** (per-tile 15B pal) | 12.6290 (-21.07%) | 12.6292 (-21.07%) | 12.6291 (-21.07%) | 0.000% | Palette eats tile savings |
| **R4 `r4c_xor_huff16`** | 11.1923 (-30.05%) | — | 11.3087 (-29.32%) | — | XOR inflates entropy |
| **R4 `r4e_sign_exp_joint_huff16`** | 10.6519 (-33.43%) | — | 10.6188 (-33.63%) | — | Gains 0.001 b (Qwen), 0.04 b (Granite) |
| **Zstd-19 ref (sampled `~33M` elems)** | 12.390 raw / **10.680 split** | 12.445 / **10.673** | 12.505 / **10.684** | — | Storage-only, non-executable |

**`hf_qwen25_05b` per-role highlight:** `embed` (`27.6%`), `mlp_up` (`21.2%`), `mlp_gate` (`21.2%`), `mlp_down` (`21.2%`) all achieve `10.61–10.67` Huff16 and prefer `PEX3-ten` (`11.61–11.72`) over `PEX3-t256` (`11.76–11.78`). Only `attn_q` (`3.9%`), `attn_k` (`0.6%`), `attn_o` (`3.9%`) prefer `PEX3-t256` (`11.82–11.84`) over `PEX3-ten` (`11.84–12.10`).

### 2.2 Synthetic CSPRNG 16 MiB Control (Raw Fallback Verification)

| Codec | `b/w` | Overhead vs 16.0000 |
|---|---:|---:|
| `r1.pex3_tensor`, `r2.exp3_8_compact`, `r3.phuff32.t1024_u32sync`, `r3.df11.e16_b1024`, `r3.ptans4.L2048_t1024`, `r4.r4a_split_2b1b_global` | **16.0000** | **+0.000%** |
| `r1.pex3_t512` | 16.0645 | +0.403% |
| `r1.pex3_t256` / `r1.hybrid_t256_a16` | 16.1289 / 16.1328 | +0.806% / +0.830% |

### 2.3 FP16 Reference (`3` of `5` models)

FP16 carries 11 bits of `sign+mantissa`, limiting lossless savings to **`14.3–16.9%`**:
- `hf_mxbai_embed_large` (`335.1M`): `Huff16=13.6043`, `tANS-2k-t1k=13.6498`, `DF11-e32=13.7918`, `PH32-t1k=14.0651`, `PEX3-ten=14.6069`.
- `hf_pythia_70m` (`70.4M`): `Huff16=13.2885`, `tANS-2k-t1k=13.3119`, `DF11-e32=13.4760`, `PH32-t1k=13.7421`, `PEX3-ten=14.5682`.
- `hf_gte_small` (`33.4M`): `Huff16=13.6589`, `tANS-2k-t1k=13.7074`, `DF11-e32=13.8465`, `PH32-t1k=14.0976`, `PEX3-ten=14.7184`.

---

## 3. Track D Early Probe — Quantized Weights That Stay Exact

*Method: Local `mlx==0.33.0` affine quantization conversions strictly in RAM from offline BF16 weights (**0 bytes downloaded**).*

### 3.1 Exact Findings & Required Caveats

- **Caveat 1 (`hf_smollm2_135m`, `mlx_4bit_g128`):** `181/211` 2D tensors have `K=576` (`576 % 128 != 0`) and were **skipped** (only the `30` `down_proj` matrices with `K=1536` were quantized; `215.95 MB` remained untouched BF16). On Qwen2.5-0.5B, `169/169` 2D tensors were quantized in all 3 configs.
- **Caveat 2 (`zstd:19` vs exact full-tensor):** In [track_d_quant_probe.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/track_d_quant_probe.json), `q_indices.zstd` sampled `136.1M / 494.0M` elems (`27.6%`) on Qwen2.5 and `64.6M / 134.5M` on SmolLM2 and extrapolated to total payload (non-random-access). Full-tensor exact random-access numbers are reported separately below from [track_d_random_access.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/bounds/track_d_random_access.json).
- **Caveat 3 (Shuffled control killed `H(q8 | group)` bias):** Plug-in `q8 H(q|group=64)` looked like `5.6902 b/w` (vs global `7.6924`), but random permutation yields **`5.6827 b/w`** — 100% finite-sample bias (`N=64 < K=256`).
- **Real structural discovery on MLX `(scale, bias)`:** Across **100.0000%** of all `7,718,144` Qwen2.5 groups and `2,101,248` SmolLM2 groups, **`sign(scale) != sign(bias)`** (MLX flips `(s, b)` sign pair jointly!). Furthermore, **`exp(bias) - exp(scale)`** is **`+3` (92.6–93.4%) / `+4` (6.6–7.4%)** for 4-bit and **`+7` (86.4%) / `+8` (13.6%)** for 8-bit (`+2` is `<0.01%`).

### 3.2 Exact Full-Tensor Random-Access vs Sampled Zstd-19

| Model & MLX Format | Raw `b/w` (`q / s / b`) | `H(q)` | Exact `q` Huff16 `t=1024` | Exact `q` Huff16 `t=256, a16` | Exact `s+b` Delta-Huff | **Total Exact `t=1024` (Savings)** | **Total Exact `t=256, a16` (Savings)** | Sampled `zstd:19` Extrap. *(non-RA)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_05b` `4b g64` | 4.500 (`4.00/0.25/0.25`) | 3.6892 | 3.758 (`pair: 3.741`) | 4.000 *(raw)* | 0.279 | **4.036 (-10.30%)** *(pair: 4.020, -10.66%)* | 4.279 (-4.92%) | 3.929 (-12.69%) |
| `qwen25_05b` `4b g128` | 4.250 (`4.00/0.125/0.125`) | 3.5573 | 3.621 (`pair: 3.609`) | 3.957 | 0.144 | **3.765 (-11.41%)** *(pair: 3.753, -11.71%)* | 4.101 (-3.50%) | 3.664 (-13.79%) |
| `qwen25_05b` `8b g64` | 8.500 (`8.00/0.25/0.25`) | 7.6683 | 7.733 | 8.000 *(raw)* | 0.278 | **8.011 (-5.76%)** | 8.278 (-2.62%) | 7.878 (-7.31%) |
| `smollm2_135m` `4b g64` | 4.500 (`4.00/0.25/0.25`) | 3.6732 | 3.731 (`pair: 3.714`) | 3.988 | 0.285 | **4.016 (-10.76%)** *(pair: 3.999, -11.12%)* | 4.273 (-5.05%) | 3.917 (-12.97%) |
| `smollm2_135m` `4b g128`* | 4.250 (`4.00/0.125/0.125`) | 3.5607 | 3.623 (`pair: 3.614`) | 3.959 | 0.146 | **3.769 (-11.31%)** *(pair: 3.760, -11.52%)* | 4.105 (-3.41%) | 3.716 (-12.57%) |
| `smollm2_135m` `8b g64` | 8.500 (`8.00/0.25/0.25`) | 7.6525 | 7.707 | 7.981 | 0.283 | **7.989 (-6.01%)** | 8.263 (-2.79%) | 7.908 (-6.96%) |

*\*`smollm2_135m` `4b g128` covers only the 30 `down_proj` matrices (`K=1536`).*

**Honest Track D Verdict:** For **storage, download, and cold loading (`T >= 1024`)**, lossless compression on top of MLX 4-bit delivers a real **10.3–11.7%** saving (`~44%` on scales+biases via exact `sign(s)!=sign(b)` + `exp(b)-exp(s)` delta coding, plus `~6.5–9.8%` on `q` nibbles/pairs). For **fine-grained 16B-aligned GPU execution tiles (`T=256`)**, directory + padding eat nearly all `q` gains, leaving only **2.6–5.1%** (almost purely from `scales+biases`).

---

## Recommendations & Empirical Metal Reconciliation (`#22`)

1. **Two distinct optima on Apple M5 Max (`applegpu_g17s`):**
   - **Density-optimal (disk / cold transfer / archive):** `PLW\x01 dense` (`10.635 b/w`, `-33.53%` on Qwen2.5-0.5B) matches/beats `PTANS4 t4096` (`10.644 b/w`) and `zstd:19` split (`10.680 b/w`). `C2_2_3_8` (`10.751–10.829 b/w`, `-32.3%`, `0.085%` raw escape) leads LUT-free random-access density.
   - **Execution-optimal (live Level-B Metal GEMV, `#22`):** In `@metal-kern`'s 512 MiB cold-cache ring experiment, variable-offset/gather codecs (`C2_2_3_8`: `0.46×`, `C2_3_8`: `0.56×`, `EXP3-8`: `0.63×`, `PHUFF32`: `0.82×`) paid too much ALU/gather latency to overcome DRAM savings. Fixed-width contiguous **`PEX4-base` / `REX-4 ILV-512`** (`12.02 b/w`, `-24.9%`, `0.026%` esc, raw fallback) won at **`1.260–1.276×` vs stock MLX** (`0` bit diffs), and **`REX-3 BP32`** (`11.26 b/w`, `-29.6%`) hit `1.018×` — confirming the Pareto-optimal **two-tier** split (`PLW\x01 dense` on disk + `REX-4`/`REX-3` in Metal memory).
2. **Closed hypotheses:** Do not pursue `EXP3-8` (`11.423–12.594 b/w`, `9–15.5%` triple escapes, `0.63×` Metal), per-tile `PEX4-t256` (`12.629 b/w`), or horizontal XOR residuals (`11.192 b/w`).
