# Prism Living Weights — Frontier & Competitor Benchmark Report (Apple M5 Max)

> **Zero model downloads (`HF_HUB_OFFLINE=1`).** All storage and Apple Silicon tests ran exclusively on local offline Safetensors files (`holdout-v3`..`holdout-v7`).
> **Contention & version disclosure:** Host load was elevated during these runs (e.g. `nf12_results.json`: `loadavg1 = 136.70`; Phase 9 repro: `7.03`; exact `loadavg` recorded per JSON); all throughput numbers are **exploratory/directional** pending a quiet-machine paired run via `verifier/run_paired_bench.py`. Sizes, byte-exactness, bit-diffs, and mutation hazards are deterministic.
> **2026-12-21 Audit Update:** `Binade` (`0.1.4`/`0.1.5`) also ships an official self-draft path (`binade/mlx/draft.py`, separate `+4.50 b/w` `Q4_G64` copy -> `16.57 b/w` / `18.21 GB` peak on `Qwen2.5-7B`, fails `M=1` Contract A/B due to `gemv_wide` order) not benchmarked below — see `lab/living_weights/adaptive/baselines/baselines_report.md`. `vLLM RFC #63626` (`2026-10-25`) predates `REX-4`'s core.
> **MLX versions:** `binade==0.1.4` pins `mlx==0.32.2` (`.venv-comp`); `nf12==1.1.0` uses `mlx==0.32.4` + `nanobind==3.1.0` (`.venv-comp-nf12`); Prism `.venv-lw` uses `mlx==0.33.0`.

## 1. Executive Summary — The Real M5 Max Bar to Beat

| Competitor | Role | Classification | Qwen2.5-0.5B bpw / Saved | Exact vs MLX BF16 | CSPRNG `4096×4096` bpw | M5 Max Speed (Directional) |
| --- | --- | --- | --- | --- | --- | --- |
| Stock MLX BF16 | Baseline | Runnable (ref) | `16.00` bpw (`0.0%`) | ref (0b) | `16.00` | Qwen `279.97` tok/s (`0.32.2`) / `272.16` (`0.32.4`) |
| **Binade R4** (`0.1.4`) | Lossless exec | **Runnable (M5 Max)** | `12.095` R4 (`-24.40%`) / `10.783` Rice disk | **YES (0 diffs / 0 ULP, 2.43M logits)** | **`19.60` R4 / `27.51` Rice** | `tiled M=1`: `1.18×`, `embed M=1`: `1.32×`, `M=32`: `0.58×`, Qwen `234.04` tok/s |
| **NF12** (`dphnAI/nf12`) | Lossless exec | **Runnable (M5 Max)** | `12.023` (`-24.85%`) | **NO** (`bf16t`-exact `M<=16` only; SmolLM2 `top1=15/16`, `max_abs=8.61`) | **`28.00` (1.75× blowup)** | Ring `418 MB`: `1.33×`, `embed M=1`: `1.21×`, `tiled M=32`: `0.43×`, Qwen `298.94` tok/s (`1.10×`) |
| **mlx-dfloat** (`0.2.2`) | Lossless Level-A | **Runnable (M5 Max)** | `10.843` tiled (`-32.23%`) | weights bit-exact (`rt=True`); no fused GEMV | N/A | Metal decode `86.3 GB/s` out; Level-A `M=1` **`0.28×`** |
| MLX 8-bit (`g=64`) | **LOSSY** practical | Runnable (M5 Max) | `8.50` (`-46.9%`) | **LOSSY** (Qwen `top1=14/16`, SmolLM2 `0/32` greedy) | ~`8.5` | Qwen `311.61` tok/s (`1.11×`) |
| MLX 4-bit (`g=64`) | **LOSSY** practical | Runnable (M5 Max) | `4.50` (`-71.9%`) | **LOSSY** (Qwen `top1=5/16`, greedy `1/32`) | ~`4.5` | Qwen `399.44` tok/s (`1.43×`) |

## 2. Track 1 — Storage & CPU Loading Competitors (Offline)

### 2.1 Audit & Reproduction of `~/Downloads/Prism-Phase9-ZipNN.zip` (10 `holdout-v4` Files, `3,087,907,296 B`)

- **Exact environment finding:** `zipnn==0.5.4` **fails to import under `torch==2.16.0`** (`AttributeError: module 'torch.jit' has no attribute 'script'`). Pinning `torch==2.10.0` (matching Phase 9 `requirements.txt`) restores clean execution.
- **Input-mutation hazard reproduced:** Passing a caller buffer directly to `ZipNN(input_format='byte', bytearray_dtype=...).compress(src)` **overwrites caller bytes in place**: **`74.99%`** mutated on BF16 (`hf_qwen25_05b`), **`37.49%`** on FP32, and **`0.00%`** on FP16.
- **Integrity mismatch disclosed:** Phase 9 Prism (`v7:auto`) included CRC32C; ZipNN & Zstd did not. Below we report ZipNN (a) raw in-place mutating, (b) non-mutating user-facing (protective copy INCLUDED inside encode timer), and (c) integrity-matched (+ `zlib.crc32` on encode & decode — note CRC32 != hardware CRC32C, disclosed explicitly).

| Configuration (10 `holdout-v4` files, `threads=1`) | Output Bytes | Saved % | Enc MB/s | Dec MB/s | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Prism `v7:auto` (`PTN\x01`, Phase 9 CSV) | `2,151,604,353` | `30.322%` | `1477.2` | `2139.0` | Includes CRC32C; peak RSS 10.88 GB |
| Rust `zstd:3` (Phase 9 CSV) | `2,502,696,602` | `18.952%` | `711.0` | `1514.0` | No checksum; peak RSS 10.88 GB |
| ZipNN `0.5.4` (Phase 9 CSV) | `2,153,546,102` | `30.259%` | `1951.2` | `5072.9` | Copy excluded from timer; no checksum |
| ZipNN `0.5.4` **in-place mutating** (repro) | `2,153,546,102` | `30.259%` | `1870.8` | `4986.3` | Mutates 74.99% BF16 / 37.49% FP32 caller bytes! |
| ZipNN `0.5.4` **non-mutating (+copy)** (repro) | `2,153,546,102` | `30.259%` | `1909.2` | `4978.0` | Copy included in encode timer; no checksum |
| ZipNN `0.5.4` **+copy + CRC32** (repro) | `2,153,546,102` | `30.259%` | `1825.7` | `4514.2` | Integrity-matched (`zlib.crc32`, not CRC32C) |

### 2.2 Storage Matrix — Zstd 1.6.0 (ST/MT), ZipNN 0.5.4 (ST/MT), OpenZL 0.3.0 (Official Float Graphs)

- **OpenZL 0.3.0 note:** Single frames >8 MiB trigger OpenZL 0.3.0 RTGM_createNode err 81; reusing CCtx after ref_compressor fails CCTX_isGraphSet; fresh CCtx per 8 MiB chunk fixes both cleanly.
- **Apples-to-apples framing note (verifier #47):** OpenZL uses **8 MiB frames (64× coarser random access)** with no CRC32C (only `8B`/span descriptor), whereas `PLW\x01 dense` (`656,783,788 B`, `33.53%`) charges `128 KiB` tile directories (`~213 KiB`), `64B` alignment padding (`~245 KiB`), and per-tile + full-file hardware CRC32C.

| File | Codec | Out Bytes | Saved % | Enc MB/s | Dec MB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `hf_qwen25_05b.safetensors` | `zstd:L1:T1` | `769,275,657` | `22.146%` | `1399.8` | `1536.5` |
| `hf_qwen25_05b.safetensors` | `zstd:L1:T16` | `769,264,810` | `22.147%` | `18343.1` | `1667.0` |
| `hf_qwen25_05b.safetensors` | `zstd:L3:T1` | `768,968,238` | `22.177%` | `1172.0` | `1636.3` |
| `hf_qwen25_05b.safetensors` | `zstd:L3:T8` | `769,017,543` | `22.172%` | `7690.8` | `1627.8` |
| `hf_qwen25_05b.safetensors` | `zstd:L3:T16` | `769,017,543` | `22.172%` | `10011.5` | `1612.7` |
| `hf_qwen25_05b.safetensors` | `zstd:L19:T16` | `749,791,170` | `24.118%` | `34.6` | `675.8` |
| `hf_qwen25_05b.safetensors` | `zipnn:inplace_mutating:T1` | `658,274,365` | `33.380%` | `1929.2` | `4175.9` |
| `hf_qwen25_05b.safetensors` | `zipnn:copy_nonmutating:T1` | `658,274,365` | `33.380%` | `2059.2` | `4276.3` |
| `hf_qwen25_05b.safetensors` | `zipnn:copy_nonmutating:T8` | `658,274,365` | `33.380%` | `9000.1` | `27449.7` |
| `hf_qwen25_05b.safetensors` | `zipnn:copy_nonmutating:T16` | `658,274,365` | `33.380%` | `12638.7` | `50408.4` |
| `hf_qwen25_05b.safetensors` | `zipnn:copy_plus_crc32:T16` | `658,274,365` | `33.380%` | `9460.2` | `22127.0` |
| `hf_qwen25_05b.safetensors` | `openzl:BF16_exp_fse_raw_sign` | `656,131,762` | `33.596%` | `1422.8` | `1852.7` |
| `hf_qwen25_05b.safetensors` | `openzl:BF16_fse` | `654,304,495` | `33.781%` | `1044.8` | `1698.2` |
| `hf_qwen25_05b.safetensors` | `openzl:BF16_huff` | `659,053,612` | `33.301%` | `1982.1` | `2711.7` |
| `hf_qwen25_05b.safetensors` | `openzl:BF16_zstd` | `684,859,634` | `30.689%` | `154.3` | `1578.6` |
| `hf_smollm2_135m.safetensors` | `zstd:L1:T1` | `210,456,354` | `21.781%` | `1273.0` | `1378.5` |
| `hf_smollm2_135m.safetensors` | `zstd:L1:T16` | `210,457,690` | `21.780%` | `15100.8` | `1375.1` |
| `hf_smollm2_135m.safetensors` | `zstd:L3:T1` | `210,439,748` | `21.787%` | `1105.6` | `1471.9` |
| `hf_smollm2_135m.safetensors` | `zstd:L3:T8` | `210,452,786` | `21.782%` | `6903.4` | `1461.1` |
| `hf_smollm2_135m.safetensors` | `zstd:L3:T16` | `210,452,786` | `21.782%` | `10705.9` | `1470.2` |
| `hf_smollm2_135m.safetensors` | `zstd:L19:T16` | `203,790,250` | `24.259%` | `23.5` | `779.0` |
| `hf_smollm2_135m.safetensors` | `zipnn:inplace_mutating:T1` | `179,418,148` | `33.317%` | `1791.2` | `4114.1` |
| `hf_smollm2_135m.safetensors` | `zipnn:copy_nonmutating:T1` | `179,418,148` | `33.317%` | `1868.9` | `3967.2` |
| `hf_smollm2_135m.safetensors` | `zipnn:copy_nonmutating:T8` | `179,418,148` | `33.317%` | `9350.5` | `28812.4` |
| `hf_smollm2_135m.safetensors` | `zipnn:copy_nonmutating:T16` | `179,418,148` | `33.317%` | `13203.9` | `53831.2` |
| `hf_smollm2_135m.safetensors` | `zipnn:copy_plus_crc32:T16` | `179,418,148` | `33.317%` | `9505.4` | `22372.4` |
| `hf_smollm2_135m.safetensors` | `openzl:BF16_exp_fse_raw_sign` | `178,743,243` | `33.568%` | `1324.6` | `1666.3` |
| `hf_smollm2_135m.safetensors` | `openzl:BF16_fse` | `178,740,449` | `33.569%` | `1135.5` | `1684.4` |
| `hf_smollm2_135m.safetensors` | `openzl:BF16_huff` | `179,570,779` | `33.260%` | `1945.1` | `2653.2` |
| `hf_smollm2_135m.safetensors` | `openzl:BF16_zstd` | `187,321,369` | `30.380%` | `155.0` | `1705.3` |
| `hf_granite_embed_125m.safetensors` | `zstd:L1:T1` | `194,977,874` | `21.794%` | `1517.0` | `1633.5` |
| `hf_granite_embed_125m.safetensors` | `zstd:L1:T16` | `194,974,800` | `21.795%` | `18068.6` | `1664.3` |
| `hf_granite_embed_125m.safetensors` | `zstd:L3:T1` | `194,989,365` | `21.790%` | `1249.3` | `1641.3` |
| `hf_granite_embed_125m.safetensors` | `zstd:L3:T8` | `194,998,911` | `21.786%` | `7262.4` | `1645.5` |
| `hf_granite_embed_125m.safetensors` | `zstd:L3:T16` | `194,998,911` | `21.786%` | `10032.6` | `1644.0` |
| `hf_granite_embed_125m.safetensors` | `zstd:L19:T16` | `189,934,395` | `23.817%` | `21.2` | `772.0` |
| `hf_granite_embed_125m.safetensors` | `zipnn:inplace_mutating:T1` | `166,213,003` | `33.332%` | `1868.1` | `4257.0` |
| `hf_granite_embed_125m.safetensors` | `zipnn:copy_nonmutating:T1` | `166,213,003` | `33.332%` | `1980.0` | `4234.0` |
| `hf_granite_embed_125m.safetensors` | `zipnn:copy_nonmutating:T8` | `166,213,003` | `33.332%` | `9797.0` | `30296.2` |
| `hf_granite_embed_125m.safetensors` | `zipnn:copy_nonmutating:T16` | `166,213,003` | `33.332%` | `13706.7` | `57489.2` |
| `hf_granite_embed_125m.safetensors` | `zipnn:copy_plus_crc32:T16` | `166,213,003` | `33.332%` | `10528.9` | `25289.1` |
| `hf_granite_embed_125m.safetensors` | `openzl:BF16_exp_fse_raw_sign` | `165,609,553` | `33.574%` | `1381.7` | `1761.8` |
| `hf_granite_embed_125m.safetensors` | `openzl:BF16_fse` | `165,612,676` | `33.573%` | `1163.2` | `1747.3` |
| `hf_granite_embed_125m.safetensors` | `openzl:BF16_huff` | `166,363,454` | `33.272%` | `2030.1` | `2848.6` |
| `hf_mxbai_embed_large.safetensors` | `zstd:L1:T1` | `615,517,923` | `8.177%` | `1632.1` | `1751.6` |
| `hf_mxbai_embed_large.safetensors` | `zstd:L1:T16` | `615,523,362` | `8.176%` | `20855.8` | `1730.0` |
| `hf_mxbai_embed_large.safetensors` | `zstd:L3:T1` | `616,038,850` | `8.099%` | `1240.8` | `1678.2` |
| `hf_mxbai_embed_large.safetensors` | `zstd:L3:T8` | `615,834,141` | `8.130%` | `8243.2` | `1703.3` |
| `hf_mxbai_embed_large.safetensors` | `zstd:L3:T16` | `615,834,141` | `8.130%` | `12131.7` | `1702.9` |
| `hf_mxbai_embed_large.safetensors` | `zipnn:inplace_mutating:T1` | `566,560,448` | `15.480%` | `2332.4` | `4323.0` |
| `hf_mxbai_embed_large.safetensors` | `zipnn:copy_nonmutating:T1` | `566,560,448` | `15.480%` | `2375.7` | `4290.5` |
| `hf_mxbai_embed_large.safetensors` | `zipnn:copy_nonmutating:T8` | `566,560,448` | `15.480%` | `10539.9` | `31615.1` |
| `hf_mxbai_embed_large.safetensors` | `zipnn:copy_nonmutating:T16` | `566,560,448` | `15.480%` | `14469.0` | `61709.7` |
| `hf_mxbai_embed_large.safetensors` | `openzl:F16_huff_both` | `569,932,204` | `14.977%` | `773.7` | `1112.1` |
| `hf_mxbai_embed_large.safetensors` | `openzl:F16_fse_both` | `647,288,978` | `3.437%` | `518.1` | `727.3` |
| `hf_mxbai_embed_large.safetensors` | `openzl:F16_compress` | `608,249,044` | `9.261%` | `32.2` | `623.7` |
| `hf_gte_small.safetensors` | `zstd:L1:T1` | `61,472,865` | `7.901%` | `1663.1` | `1736.0` |
| `hf_gte_small.safetensors` | `zstd:L1:T16` | `61,477,992` | `7.893%` | `15060.2` | `1725.9` |
| `hf_gte_small.safetensors` | `zstd:L3:T1` | `61,526,795` | `7.820%` | `1216.2` | `1657.3` |
| `hf_gte_small.safetensors` | `zstd:L3:T8` | `61,505,514` | `7.852%` | `6004.9` | `1685.0` |
| `hf_gte_small.safetensors` | `zstd:L3:T16` | `61,505,514` | `7.852%` | `6773.8` | `1670.2` |
| `hf_gte_small.safetensors` | `zstd:L19:T1` | `61,506,037` | `7.851%` | `10.2` | `1650.0` |
| `hf_gte_small.safetensors` | `zstd:L19:T16` | `61,503,120` | `7.855%` | `15.5` | `1640.1` |
| `hf_gte_small.safetensors` | `zipnn:inplace_mutating:T1` | `56,727,764` | `15.010%` | `2236.6` | `4080.0` |
| `hf_gte_small.safetensors` | `zipnn:copy_nonmutating:T1` | `56,727,764` | `15.010%` | `2315.9` | `4148.5` |
| `hf_gte_small.safetensors` | `zipnn:copy_nonmutating:T8` | `56,727,764` | `15.010%` | `10132.0` | `28781.8` |
| `hf_gte_small.safetensors` | `zipnn:copy_nonmutating:T16` | `56,727,764` | `15.010%` | `12876.8` | `51462.0` |
| `hf_gte_small.safetensors` | `openzl:F16_huff_both` | `56,947,947` | `14.680%` | `670.5` | `953.5` |
| `hf_gte_small.safetensors` | `openzl:F16_fse_both` | `64,683,816` | `3.090%` | `437.9` | `609.4` |
| `hf_gte_small.safetensors` | `openzl:F16_compress` | `60,712,353` | `9.040%` | `33.9` | `663.1` |
| `hf_pythia_70m.safetensors` | `zstd:L1:T1` | `126,068,836` | `24.069%` | `1965.6` | `2003.0` |
| `hf_pythia_70m.safetensors` | `zstd:L1:T16` | `126,088,670` | `24.057%` | `20940.6` | `1952.9` |
| `hf_pythia_70m.safetensors` | `zstd:L3:T1` | `126,059,137` | `24.074%` | `1478.5` | `1913.4` |
| `hf_pythia_70m.safetensors` | `zstd:L3:T8` | `126,053,190` | `24.078%` | `7536.6` | `1898.0` |
| `hf_pythia_70m.safetensors` | `zstd:L3:T16` | `126,053,190` | `24.078%` | `12089.8` | `1909.8` |
| `hf_pythia_70m.safetensors` | `zipnn:inplace_mutating:T1` | `118,023,556` | `28.914%` | `2060.8` | `4364.9` |
| `hf_pythia_70m.safetensors` | `zipnn:copy_nonmutating:T1` | `118,023,556` | `28.914%` | `2050.9` | `4383.4` |
| `hf_pythia_70m.safetensors` | `zipnn:copy_nonmutating:T8` | `118,023,556` | `28.914%` | `9819.6` | `31581.5` |
| `hf_pythia_70m.safetensors` | `zipnn:copy_nonmutating:T16` | `118,023,556` | `28.914%` | `13385.2` | `53610.6` |
| `hf_pythia_70m.safetensors` | `openzl:F16_huff_both` | `116,964,292` | `29.552%` | `743.9` | `1165.0` |
| `hf_pythia_70m.safetensors` | `openzl:F16_fse_both` | `132,911,769` | `19.947%` | `519.0` | `732.7` |
| `hf_pythia_70m.safetensors` | `openzl:F16_compress` | `124,469,518` | `25.032%` | `41.1` | `926.4` |
| `hf_t5_base.safetensors` | `zstd:L1:T1` | `427,715,276` | `52.031%` | `565.4` | `1714.9` |
| `hf_t5_base.safetensors` | `zstd:L1:T16` | `427,764,158` | `52.025%` | `6592.9` | `1711.1` |
| `hf_t5_base.safetensors` | `zstd:L3:T1` | `410,168,240` | `53.999%` | `318.3` | `1382.8` |
| `hf_t5_base.safetensors` | `zstd:L3:T8` | `409,736,306` | `54.047%` | `1931.4` | `1389.4` |
| `hf_t5_base.safetensors` | `zstd:L3:T16` | `409,736,306` | `54.047%` | `3175.4` | `1402.9` |
| `hf_t5_base.safetensors` | `zipnn:inplace_mutating:T1` | `300,221,401` | `66.329%` | `1946.3` | `6824.6` |
| `hf_t5_base.safetensors` | `zipnn:copy_nonmutating:T1` | `300,221,401` | `66.329%` | `1943.0` | `6849.7` |
| `hf_t5_base.safetensors` | `zipnn:copy_nonmutating:T8` | `300,221,401` | `66.329%` | `9108.9` | `44019.8` |
| `hf_t5_base.safetensors` | `zipnn:copy_nonmutating:T16` | `300,221,401` | `66.329%` | `12036.9` | `63220.5` |
| `hf_t5_base.safetensors` | `openzl:F32_fse` | `363,537,210` | `59.228%` | `130.8` | `956.4` |
| `hf_t5_base.safetensors` | `openzl:F32_zstd` | `377,566,071` | `57.655%` | `98.6` | `971.3` |
| `hf_t5_base.safetensors` | `openzl:F32_compress` | `377,566,071` | `57.655%` | `96.2` | `1082.9` |
| `hf_bart_base.safetensors` | `zstd:L1:T1` | `361,270,550` | `35.222%` | `1046.7` | `2063.4` |
| `hf_bart_base.safetensors` | `zstd:L1:T16` | `361,274,307` | `35.222%` | `13272.0` | `2014.1` |
| `hf_bart_base.safetensors` | `zstd:L3:T1` | `330,252,144` | `40.784%` | `289.2` | `1339.3` |
| `hf_bart_base.safetensors` | `zstd:L3:T8` | `330,263,628` | `40.782%` | `1776.3` | `1332.0` |
| `hf_bart_base.safetensors` | `zstd:L3:T16` | `330,263,628` | `40.782%` | `2789.7` | `1306.7` |
| `hf_bart_base.safetensors` | `zipnn:inplace_mutating:T1` | `240,130,512` | `56.944%` | `1465.7` | `3878.5` |
| `hf_bart_base.safetensors` | `zipnn:copy_nonmutating:T1` | `240,130,512` | `56.944%` | `1419.4` | `3893.4` |
| `hf_bart_base.safetensors` | `zipnn:copy_nonmutating:T8` | `240,130,512` | `56.944%` | `6856.5` | `25618.9` |
| `hf_bart_base.safetensors` | `zipnn:copy_nonmutating:T16` | `240,130,512` | `56.944%` | `9704.0` | `47011.3` |
| `hf_bart_base.safetensors` | `openzl:F32_fse` | `276,005,939` | `50.511%` | `152.6` | `936.7` |
| `hf_bart_base.safetensors` | `openzl:F32_zstd` | `284,822,333` | `48.930%` | `116.2` | `1030.5` |
| `hf_bart_base.safetensors` | `openzl:F32_compress` | `284,822,333` | `48.930%` | `119.5` | `1051.6` |
| `hf_gpt2.safetensors` | `zstd:L1:T1` | `461,899,558` | `15.728%` | `1701.5` | `1782.3` |
| `hf_gpt2.safetensors` | `zstd:L1:T16` | `461,913,852` | `15.725%` | `16235.4` | `1659.3` |
| `hf_gpt2.safetensors` | `zstd:L3:T1` | `462,376,539` | `15.641%` | `876.8` | `1442.3` |
| `hf_gpt2.safetensors` | `zstd:L3:T8` | `462,257,869` | `15.663%` | `6116.8` | `1500.7` |
| `hf_gpt2.safetensors` | `zstd:L3:T16` | `462,257,869` | `15.663%` | `9279.7` | `1546.9` |
| `hf_gpt2.safetensors` | `zipnn:inplace_mutating:T1` | `420,468,954` | `23.287%` | `2148.6` | `6009.2` |
| `hf_gpt2.safetensors` | `zipnn:copy_nonmutating:T1` | `420,468,954` | `23.287%` | `2230.6` | `6091.9` |
| `hf_gpt2.safetensors` | `zipnn:copy_nonmutating:T8` | `420,468,954` | `23.287%` | `9412.7` | `42021.7` |
| `hf_gpt2.safetensors` | `zipnn:copy_nonmutating:T16` | `420,468,954` | `23.287%` | `12161.5` | `73990.8` |
| `hf_gpt2.safetensors` | `openzl:F32_fse` | `415,312,907` | `24.227%` | `1679.7` | `2673.6` |
| `hf_gpt2.safetensors` | `openzl:F32_zstd` | `421,980,251` | `23.011%` | `365.7` | `2901.4` |
| `hf_gpt2.safetensors` | `openzl:F32_compress` | `421,980,251` | `23.011%` | `369.8` | `2978.9` |

### 2.3 Raw Safetensors (mmap / `safe_open` / `os.pread` Warm Baseline)

| File | Size (MB) | `safe_open` (ms) | Largest Tensor | Largest `pread` MB/s | Small Slice (ms) | Warm `read_bytes` MB/s |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `hf_bert_base_uncased.safetensors` | `440.4` | `0.186` | `bert.embeddings.word_embeddings.weight` (`93.8` MB) | `21309.9` | `0.0043` | `23183.8` |
| `hf_e5_small_v2.safetensors` | `133.5` | `0.133` | `embeddings.word_embeddings.weight` (`46.9` MB) | `27128.4` | `0.0045` | `25420.9` |
| `hf_flan_t5_small.safetensors` | `307.9` | `0.132` | `lm_head.weight` (`65.8` MB) | `21362.2` | `0.0039` | `21333.9` |
| `hf_gte_small.safetensors` | `66.7` | `0.145` | `embeddings.word_embeddings.weight` (`23.4` MB) | `23843.7` | `0.0043` | `24471.2` |
| `hf_qwen25_05b.safetensors` | `988.1` | `0.163` | `model.embed_tokens.weight` (`272.3` MB) | `20014.9` | `0.0041` | `19485.2` |
| `hf_resnet50.safetensors` | `102.5` | `0.191` | `resnet.encoder.stages.3.layers.0.layer.1.convolution.weight` (`9.4` MB) | `26913.7` | `0.0040` | `25779.1` |
| `hf_roberta_base.safetensors` | `498.8` | `0.171` | `roberta.embeddings.word_embeddings.weight` (`154.4` MB) | `23014.0` | `0.0043` | `24827.4` |
| `hf_snowflake_arctic_xs.safetensors` | `90.3` | `0.135` | `embeddings.word_embeddings.weight` (`46.9` MB) | `20406.9` | `0.0040` | `20278.3` |
| `hf_swin_tiny.safetensors` | `113.4` | `0.155` | `swin.encoder.layers.3.blocks.0.intermediate.dense.weight` (`9.4` MB) | `31407.1` | `0.0045` | `25520.3` |
| `hf_vit_base_p16.safetensors` | `346.3` | `0.144` | `vit.encoder.layer.0.intermediate.dense.weight` (`9.4` MB) | `26065.1` | `0.0048` | `25619.5` |

## 3. Track 2 — Apple Silicon Compressed-Inference Competitors (M5 Max `applegpu_g17s`)

### 3.1 `binade==0.1.4` (`mlx==0.32.2`)
- Detected arch: `binade._device() = [17, 's']`. Dispatch flags: `use_matvec = True`, `use_wide = True`, **`use_mma = False`** (fused GEMM disabled on gen 17 M5 Max -> rebuild+matmul for `M>=8`!).
- **Exactness surprise:** Even though Binade's README only claims M3/M4 verified for GEMM, ALL shapes (including `CSPRNG 4096×4096`), **all 2,430,976 Qwen2.5-0.5B logits**, and **all 786,432 SmolLM2-135M logits** matched stock MLX `0.32.2` BF16 with **`0` bit diffs / `0` ULP**!
- **Granite-Embed-125M**: Rice `10.7933` bpw, R4 `12.1006` bpw (`rt_exact=True`).
- **SmolLM2-135M**: Rice `10.8238` bpw (`-32.34%`), R4 `12.4791` bpw (`-22.00%`; higher due to `576 % 128 = 64` row padding!).

| Shape | M | Route | Rice bpw | R4 bpw | Bit Diffs vs MLX | MLX µs | Binade µs | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_tiled_14336x4096` | `1` | `matvec` | `10.725` | `12.073` | `0` | `462.2` | `393.1` | `1.18×` |
| `qwen_tiled_14336x4096` | `4` | `wide` | `10.725` | `12.073` | `0` | `392.6` | `474.5` | `0.83×` |
| `qwen_tiled_14336x4096` | `8` | `rebuild+matmul` | `10.725` | `12.073` | `0` | `411.0` | `816.6` | `0.50×` |
| `qwen_tiled_14336x4096` | `16` | `rebuild+matmul` | `10.725` | `12.073` | `0` | `682.9` | `1003.6` | `0.68×` |
| `qwen_tiled_14336x4096` | `32` | `rebuild+matmul` | `10.725` | `12.073` | `0` | `572.1` | `983.6` | `0.58×` |
| `qwen_tiled_14336x4096` | `128` | `rebuild+matmul` | `10.725` | `12.073` | `0` | `648.8` | `1092.0` | `0.59×` |
| `qwen_l0_gate_4864x896` | `1` | `matvec` | `10.773` | `12.101` | `0` | `193.7` | `222.7` | `0.87×` |
| `qwen_l0_gate_4864x896` | `8` | `rebuild+matmul` | `10.773` | `12.101` | `0` | `219.4` | `286.3` | `0.77×` |
| `qwen_l0_gate_4864x896` | `32` | `rebuild+matmul` | `10.773` | `12.101` | `0` | `261.1` | `328.9` | `0.79×` |
| `qwen_l0_down_896x4864` | `1` | `matvec` | `10.740` | `12.072` | `0` | `232.4` | `238.3` | `0.98×` |
| `qwen_l0_down_896x4864` | `8` | `rebuild+matmul` | `10.740` | `12.072` | `0` | `221.2` | `334.0` | `0.66×` |
| `qwen_l0_down_896x4864` | `32` | `rebuild+matmul` | `10.740` | `12.072` | `0` | `384.1` | `310.6` | `1.24×` |
| `qwen_l0_q_896x896` | `1` | `matvec` | `10.994` | `12.106` | `0` | `170.7` | `172.5` | `0.99×` |
| `qwen_l0_q_896x896` | `8` | `rebuild+matmul` | `10.994` | `12.106` | `0` | `170.5` | `208.6` | `0.82×` |
| `qwen_l0_q_896x896` | `32` | `rebuild+matmul` | `10.994` | `12.106` | `0` | `229.1` | `265.5` | `0.86×` |
| `qwen_embed_151936x896` | `1` | `matvec` | `10.761` | `12.100` | `0` | `758.4` | `573.2` | `1.32×` |
| `qwen_embed_151936x896` | `8` | `rebuild+matmul` | `10.761` | `12.100` | `0` | `801.2` | `1901.1` | `0.42×` |
| `qwen_embed_151936x896` | `32` | `rebuild+matmul` | `10.761` | `12.100` | `0` | `847.9` | `1901.3` | `0.45×` |
| `csprng_control_4096x4096` | `1` | `matvec` | `27.507` | `19.598` | `0` | `297.3` | `427.4` | `0.70×` |
| `csprng_control_4096x4096` | `8` | `rebuild+matmul` | `27.507` | `19.598` | `0` | `350.3` | `424.6` | `0.82×` |
| `csprng_control_4096x4096` | `32` | `rebuild+matmul` | `27.507` | `19.598` | `0` | `302.7` | `490.9` | `0.62×` |

### 3.2 `dphnAI/nf12` (`nf12==1.1.0` repo, `mlx==0.32.4`, `nanobind==3.1.0`, `torch==2.10.0`)
- Built natively with `xcrun metal` + `cmake/Metal.cmake` (both `nf12_metallib`, `libnf12_mps.dylib`, and MLX `_mlx_ext` compiled cleanly).
- **NOTE on ULP metric:** `nf12_results.json` originally ran before the monotonic BF16 ULP patch (`abs(r_u - c_u)` inflates `+0.0` vs `-0.0` by `32768`); SmolLM2-135M was re-verified with monotonic signed-magnitude ULP (`max_ulp=32559` confirmed genuine sign-flip outlier drift, NOT `-0.0` inflation — `embed` is `0` diffs, drift starts at L0 `max_abs=0.25`, amplifies through **L11 activation outliers `max_abs=832.0`**, producing final logit `max_abs=8.6094` vs ref max `28.25`, flipping `top1` on `15/16`!).
- **NOTE on memory:** `nf12_results.json` and `binade_dfloat_results.json` held raw BF16 alongside compressed weights during comparative validation; compare standalone weight byte counts (`total_bytes`) rather than `peak_mlx_bytes_confounded`.
- **Ring `48×(4864×896) = 418.4 MB`**: BF16 `1.199` ms vs NF12 **`0.901` ms (`1.33×`)**.
- **SmolLM2-135M**: `12.0214` bpw (`-24.86%`), `top1=15/16`, `max_abs=8.6094`, `399.93` vs `439.1` tok/s (`0.91×`).

| Shape (MLX) | M | bpw | Escapes | `== bf16t` | MLX µs | NF12 µs | vs MLX |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `qwen_tiled_14336x4096` | `1` | `12.028` | `12766` | `True` | `449.3` | `463.0` | `0.97×` |
| `qwen_tiled_14336x4096` | `4` | `12.028` | `12766` | `True` | `433.6` | `548.0` | `0.79×` |
| `qwen_tiled_14336x4096` | `8` | `12.028` | `12766` | `True` | `408.7` | `382.6` | `1.07×` |
| `qwen_tiled_14336x4096` | `16` | `12.028` | `12766` | `True` | `548.7` | `459.2` | `1.20×` |
| `qwen_tiled_14336x4096` | `32` | `12.028` | `12766` | `False` | `441.9` | `1016.8` | `0.43×` |
| `qwen_tiled_14336x4096` | `128` | `12.028` | `12766` | `False` | `647.2` | `1216.2` | `0.53×` |
| `qwen_l0_gate_4864x896` | `1` | `12.024` | `831` | `True` | `152.0` | `140.9` | `1.08×` |
| `qwen_l0_gate_4864x896` | `8` | `12.024` | `831` | `True` | `141.5` | `147.7` | `0.96×` |
| `qwen_l0_gate_4864x896` | `32` | `12.024` | `831` | `False` | `144.5` | `179.1` | `0.81×` |
| `qwen_l0_down_896x4864` | `1` | `12.026` | `871` | `True` | `140.4` | `138.5` | `1.01×` |
| `qwen_l0_down_896x4864` | `8` | `12.026` | `871` | `True` | `143.5` | `155.1` | `0.93×` |
| `qwen_l0_down_896x4864` | `32` | `12.026` | `871` | `False` | `151.8` | `179.8` | `0.84×` |
| `qwen_l0_q_896x896` | `1` | `12.084` | `529` | `True` | `133.4` | `131.1` | `1.02×` |
| `qwen_l0_q_896x896` | `8` | `12.084` | `529` | `True` | `131.2` | `137.4` | `0.95×` |
| `qwen_l0_q_896x896` | `32` | `12.084` | `529` | `False` | `144.7` | `146.2` | `0.99×` |
| `qwen_embed_151936x896` | `1` | `12.013` | `13527` | `True` | `677.3` | `558.1` | `1.21×` |
| `qwen_embed_151936x896` | `8` | `12.013` | `13527` | `True` | `776.2` | `589.5` | `1.32×` |
| `qwen_embed_151936x896` | `32` | `12.013` | `13527` | `False` | `701.4` | `1796.6` | `0.39×` |
| `csprng_control_4096x4096` | `1` | `28.000` | `2097152` | `True` | `186.1` | `259.9` | `0.72×` |
| `csprng_control_4096x4096` | `8` | `28.000` | `2097152` | `True` | `193.6` | `293.9` | `0.66×` |
| `csprng_control_4096x4096` | `32` | `28.000` | `2097152` | `True` | `176.6` | `467.1` | `0.38×` |

| Shape (PyTorch MPS) | M | bpw | `== bf16t` | Torch BF16 µs | NF12 µs | vs Torch |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `qwen_tiled_14336x4096` | `1` | `12.028` | `True` | `310.5` | `223.2` | `1.39×` |
| `qwen_tiled_14336x4096` | `4` | `12.028` | `True` | `292.0` | `238.9` | `1.22×` |
| `qwen_tiled_14336x4096` | `8` | `12.028` | `True` | `320.8` | `392.3` | `0.82×` |
| `qwen_tiled_14336x4096` | `16` | `12.028` | `True` | `292.5` | `377.7` | `0.77×` |
| `qwen_tiled_14336x4096` | `32` | `12.028` | `False` | `330.0` | `733.9` | `0.45×` |
| `qwen_tiled_14336x4096` | `128` | `12.028` | `False` | `406.5` | `961.8` | `0.42×` |

### 3.3 `mlx-dfloat==0.2.2` (DFloat11 Level-A Decode-Only)
- Packaged Qwen3-4B layer0 canary `selftest()`: **`True`** (`6/6` checks across `staged`, `direct`, `reference`).
- Note: `mlx-dfloat` ships **no encoder and no fused GEMV/GEMM**. We wrote a faithful canonical Huffman + hierarchical 256-entry LUT + 5-bit gap encoder verified bit-exact by `mlx_dfloat.decode.check(res)` on real Qwen2.5-0.5B weights:

| Shape | DF11 bpw | Saved % | Bit-Exact | Metal Decode µs | Out GB/s | Level-A dec+matmul µs | MLX BF16 µs | vs BF16 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen_l0_q_896x896` | `11.130` | `30.44%` | `True` | `293.5` | `5.5` | `326.1` | `170.6` | **`0.52×`** |
| `qwen_l0_gate_4864x896` | `10.864` | `32.10%` | `True` | `667.3` | `13.1` | `666.2` | `210.4` | **`0.32×`** |
| `qwen_l0_down_896x4864` | `10.853` | `32.17%` | `True` | `584.8` | `14.9` | `630.5` | `200.4` | **`0.32×`** |
| `qwen_tiled_14336x4096` | `10.843` | `32.23%` | `True` | `1361.1` | `86.3` | `1411.8` | `394.5` | **`0.28×`** |

## 4. Recent Frontier Survey (Primary Sources & Hardware Classification)

> **Strict honesty rule:** Never claim a win on M5 Max over any rival classified as **Hardware-incompatible** or **Paper-only**.

| System | Classification | Source / License | Format & Hardware | Key Verified Notes |
| --- | --- | --- | --- | --- |
| **Binade** | Runnable on M5 Max (benchmarked) | github.com/GuyShafir/binade (b8a0afa, 2026-12-03); PyPI binade==0.1.4 (`Apache-2.0`) | Format 2 Rice on-disk (~10.78-10.82 bpw); R4 4-bit rank + escape runtime (~12.09-12.48 bpw); lossless BF16 — Apple Silicon Metal/MLX (gen 15-16 full; gen 17 M5 Max: matvec+wide only, use_mma=False) & NVIDIA CUDA (MLX backend) | Reproduces MLX 0.32.2 BF16 summation order (0 bit diffs / 0 ULP verified on M5 Max). CSPRNG 4096x4096 blows up to 27.51 bpw Rice / 19.60 bpw R4 (no raw fallback). |
| **NyoomFloat12 (NF12)** | Runnable on M5 Max (benchmarked) | github.com/dphnAI/nf12 (97c4101, 2026-11-14); NeurIPS 2026 (Liberman, Fang, Zhang, Dao, Fu) (`Apache-2.0`) | Fixed-length 12-bit BF16 (per-matrix power-of-2 exp_base + upper-4-bit strip) + 8x int16 verbatim escape table (~12.02 bpw); lossless BF16 — NVIDIA CUDA (Ampere-Blackwell), AMD RDNA4 HIP, Apple Silicon Metal (PyTorch MPS & MLX) | No LUT, zero warp divergence for M<=16; decode-then-GEMM for M>=32. NOT bit-identical to stock MLX BF16 (SmolLM2 M=16 drift max_abs=8.6094, top1=15/16). CSPRNG blows up to 28.00 bpw (no raw fallback). Paper claims 1.26-1.35x GEMV & 2.54-2.67x RL rollout throughput on CUDA. |
| **mlx-dfloat** | Runnable on M5 Max (benchmarked) | github.com/IonDen/mlx-dfloat (17e8738, 2026-11-13); PyPI mlx-dfloat==0.2.2 (`Apache-2.0`) | DFloat11 (canonical Huffman exponents + hierarchical 256-entry LUT + 5-bit gaps); ~10.84-11.13 bpw lossless BF16 — Apple Silicon Metal/MLX (decode-only Level-A; no encoder or fused GEMV/GEMM) | Selftest 6/6 PASS on M5 Max. Verified bit-exact on real Qwen2.5-0.5B weights encoded by our DF11 packer (86.3 GB/s out on 14336x4096, Level-A dec+matmul 0.28x vs BF16). |
| **ZipNN** | Runnable on M5 Max (benchmarked) | arXiv:2411.05239 (Hershcovitch et al., 2024; paper CC BY 4.0); github.com/zipnn/zipnn; PyPI zipnn==0.5.4 (`CC BY 4.0 (paper) / Apache-2.0 (repo check: IBM zipnn)`) | Byte-reordered exponent/float lossless storage codec (CPU/GPU storage & network transfer) — CPU x86_64/arm64 (benchmarked ST/MT on M5 Max) & optional CUDA plugins | CRITICAL HAZARD: public byte compress() mutates caller buffer in-place (74.99% of BF16, 37.49% of FP32, 0.00% of FP16 bytes). Incompatible with torch==2.16.0 (removed torch.jit.script); requires torch<=2.10.x. |
| **OpenZL** | Runnable on M5 Max (benchmarked) | github.com/facebook/openzl (4205864, 2026-12-18); PyPI openzl==0.3.0 (`BSD License`) | Graph-based structured lossless compressor with BFloat16Deconstruct, Float16Deconstruct, Float32Deconstruct nodes -> Zstd/Fse/Huffman — CPU (builds/runs natively on macOS arm64) | No GPU execution kernel; CPU storage/loading competitor. |
| **Zstandard (libzstd 1.6.0)** | Runnable on M5 Max (benchmarked) | Homebrew zstd 1.6.0 / PyPI zstandard==0.26.0 (`BSD / GPLv2 dual`) | General-purpose LZ77 + FSE/Huffman lossless byte compressor — CPU (ST & MT) | Baseline general-purpose storage codec (levels 1, 3, 19; threads 1, 8, 16). |
| **DFloat11** | Hardware-incompatible (open comparison, CUDA-only) | arXiv:2504.11651 (Zhang et al., 2025); github.com/LeanModels/DFloat11 (`Apache-2.0`) | Dynamic-length canonical Huffman on BF16 exponents (~10.8-11.1 bpw, ~70% size); hierarchical SRAM LUT + two-phase kernel — NVIDIA CUDA only (no Metal/Apple Silicon backend; Apple port tested via mlx-dfloat above) | Rebuilds BF16 weights per transformer block before matmul (Level-A). Paper claims 1.9-46.2x over CPU offload and 5.7-14.9x longer context when VRAM-bound; Binade README measures 0.38x PyTorch BF16 at batch=1 on RTX PRO 6000. |
| **ZipServ** | Hardware-incompatible (open comparison, CUDA-only) | arXiv:2603.17435 (ASPLOS '26; Fan et al., 2026); github.com/HPMLL/ZipServ_ASPLOS26 (`Apache-2.0`) | Fixed-length Tensor-Core-Aware Triple Bitmap Encoding (TCA-TBE), up to 30% size reduction; fused ZipGEMM decompresses into Tensor Core registers — NVIDIA CUDA Tensor Cores only (vLLM integration) | Paper claims up to 2.21x kernel speedup vs cuBLAS and 1.22x avg (up to 1.66x) end-to-end vLLM throughput. Do NOT claim a win over ZipServ on M5 Max. |
| **DietGPU** | Hardware-incompatible (open comparison, CUDA-only) | github.com/facebookresearch/dietgpu (`MIT`) | GPU-parallel generalized ANS (rANS) entropy codec for floating-point/numeric arrays (storage/transport, non-fused) — NVIDIA CUDA only | General GPU tensor compression; no fused GEMV/GEMM and no Metal backend. |
| **NVIDIA nvCOMP** | Hardware-incompatible (open comparison, CUDA-only) | github.com/NVIDIA/nvcomp (`NVIDIA SDK License Agreement (proprietary)`) | GPU LZ4/Snappy/Zstd/Deflate/Bitcomp/GDeflate/Cascaded (hardware Decompression Engine on Blackwell) — NVIDIA CUDA GPUs only | General-purpose GPU decompression engine; no Metal backend. |
| **HF Xet (xet-core)** | Storage/network protocol (not single-file GPU/CPU weight codec) | github.com/huggingface/xet-core (PyPI hf-xet==1.8.2 installed in .venv-comp, unused offline) (`Apache-2.0`) | Content-defined chunking (Gearhash <=128 KiB) + BLAKE3 dedup into 64 MiB Xorbs + per-chunk LZ4 / BG4 byte grouping — CPU + cloud CAS (Hugging Face Hub distribution) | Complementary distribution/dedup layer rather than in-RAM compressed execution; BG4+LZ4 concept overlaps byte-grouping. |
| **Huff-LLM** | Paper-only (literature comparison) | arXiv:2502.00922 (Yubeaton et al., NYU, 2025) (`Not formally released as standalone public repo with pinned OSS license`) | End-to-end lossless Huffman compression of targeted parameter subsets (~up to 32% memory reduction) — Custom ASIC / FPGA systolic array decoder architecture (not commodity GPU/Metal) | Hardware-decoder co-design study; not runnable on M5 Max. |
| **Tiled ANS (Approaching Shannon Bound)** | Paper-only (literature comparison) | arXiv:2606.15789 (Tan, Chen, Alonso, Wong, He, June 2026; ISCA) (`Preprint; no widely indexed standalone public repo/license found`) | GEMM-tile-aligned on-the-fly ANS lossless weight decompression (BF16, INT4, AWQ, SQ8) — NVIDIA GPU / SGLang integration (literature only) | Near-Shannon-bound lossless weight execution across float and quantized formats; no public Metal code. |
| **LMC (Incremental Checkpoints)** | Paper-only (literature comparison) | arXiv:2505.09810 (Waddington & Constantinescu, IBM Research, May 2025) (`CC BY-SA 4.0 (paper); no standalone public repo pinned`) | Language Model Compressor: byte-grouping + RLE + Huffman for training-time incremental tensor snapshots/deltas — CPU/storage checkpointing (literature only) | Direct literature comparison for Prism Track E (`PLW\x01` delta checkpoints). |

