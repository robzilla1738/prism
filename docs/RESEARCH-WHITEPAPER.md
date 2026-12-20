# Prism Technical Whitepaper (Draft — Post-Phase 9 `phase9-checkpoint`)

**Version:** `phase9-checkpoint` (`8928447`, Breakthrough Level 1 — Competitive)  
**License:** Apache-2.0 · **Core Workspace:** Pure Rust, zero external crates

## Abstract

Prism is an open-source lossless compression engine and content-addressed storage workspace investigating whether a single zero-hint, self-contained format (`PZS\x07`) can combine domain-aware reversible transforms with modern LZ/tANS/BWT-rANS coding and fast parallel decoding. Evaluated after freeze on **sealed `holdout-v4` (`227` unseen real files, `4.187 GiB`, `22` categories, `2,267/2,267` `0` failures, `8928447`)** and cross-architecture GitHub CI (`50691468399`: Intel Xeon 8573C, Intel Xeon 6975P-C, ARM Neoverse-N2; plus AMD EPYC 9V74 from `f188785`/`b1837e7`), Prism achieves bit-exact cross-architecture determinism (`310/310` pairs) and beats `zstd-3` on **all three aggregate axes**: **`-12.30%` bytes (eq `-4.92%`), `+42.0%` faster encode (`1,042.45 > 733.97 MB/s`), and `+16.1%` faster decode (`2,029.34 > 1,748.50 MB/s`)**, including **`9/10` unseen HF `safetensors` strict joint wins (`-14.03%`, `-351.1 MB`)**. Against `lzfse-1` it wins all three axes (`-13.33%`, `5.63×` enc, `1.64×` dec, `47/227` joint); `prism-vault` (`PVM3+WAL` + optional `PVAE` RFC 8439 AEAD at `+0.047%`) shrinks a 15-commit repo **`-16.5%` below total `.git/`** (`14.24 ms` in-process full-walk, `7.67–9.12 ms` warm `VaultSession`). **Equally important, Prism has not yet achieved unconditional general-purpose superiority (Level 2):** excluding `ml_tensors` (`217` files), `v7:auto` trails `zstd-3` on speed (`668.79 < 818.52` enc, `2,347.29 < 2,728.04` dec, `3/217` j, `p50 = +0.26%`), `difft_x64_archive.tar.gz` regresses `+670 KB (+7.07%)`, `hf_qwen25_05b` hits `7.89 GiB` RSS, and dense `v7:ultra` flips to `+0.30%` ex-`audio_pcm` at `190.3` vs `456.5 MB/s` dec.

## 1. Original Contributions vs Established Techniques

Maintaining strict attribution per [`docs/MOONSHOT.md`](MOONSHOT.md) §11:

- **Established techniques (original pure-Rust implementations):** LZ77/lazy match finding, FSE/tANS/rANS/canonical Huffman entropy coding, Burrows–Wheeler Transform (BWT) + LZP + exponential moving-average context mixing, Paeth/MED/sub/up image row predictors, linear predictive coding (LPC) + mid-side stereo for PCM audio, ARM64/x86-64/RISC-V BCJ branch filtering, ALP-style float-to-integer decomposition, Castagnoli CRC32C (PMULL/PCLMUL), content-defined chunking (CDC), ChaCha20-Poly1305 (RFC 8439), Argon2id (RFC 9106).
- **Prism engineering & architectural synthesis:**
  - Unified zero-hint `PZS\x07` frame format multiplexing general-purpose LZ, optimal-parse context-tANS, BWT-CM, typed columnar CSV/TSV (`TableV2`), schema-grouped JSONL/logs (`Records`), numeric vectors, raster, audio, and BCJ behind a single checksummed streaming/segmented container (`frame.rs`, `router.rs`).
  - Non-power-of-2 non-aliasing BWT block sizing (`1/2/4 MiB - 1021`) + 4-way interleaved alias-table `rANS` with pure-integer `log2_q8` and `u64` Viterbi DP (`bwt_cm` v3/v4).
  - `TableV2` fused row-major parsing + repeat-tail memoization (`rain-*` dev files reaching `6.8–7.9 GB/s` enc / `11.6–13.2 GB/s` dec) with strict anti-aliasing bounds (`EqMask`/`CopyPrev` `row_ranges` invariants).
  - `prism-vault` `PV7P\x01` solid v7 packs + `PVSC\x01` stat-cache (Phase 7: `-18.7%` packs vs `git gc` on a 15-commit dev history).

## 2. Mathematical & Systems Model

Every compressor output must satisfy exact invertibility $D(E(x)) = x$ with zero side channels, zero hidden static dictionaries, and all model/table/dictionary/frame/checksum bytes charged inside $|E(x)|$. Resource budgets are bounded via `MAX_WLOG = 27`, `BLOCK_RAW_MAX = 16 MiB`, `MAX_SEGMENTS = 65,536`, canonical LEB128 varints, and explicit caller `max_output` caps.

## 3. Experimental Methodology

- Baselines: native optimized builds of `zstd` (`1.6.0` macOS / `1.5.5` Ubuntu 24.04 / `1.4.8` Ubuntu 22.04), `brotli` (`1.2.1` / `1.1.0` / `1.0.9`), `lz4` (`1.11.1` / `1.9.4` / `1.9.3`), `xz` (`5.8.5` / `5.4.5` / `5.2.5`).
- Strict separation of **dev/regression**, **reclassified validation** (`holdout-v1`, `holdout-v2`), and **strictly sealed future holdout** (`holdout-v3`).
- Full raw recalculation via [`lab/realworld/v7_bench/audit_frontier.py`](../lab/realworld/v7_bench/audit_frontier.py) → [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md), including byte-weighted, equal-weight category, excl-largest, excl-each-category ablations, tail percentiles (p10/p50/p90/worst), and worst-10 regressions.

## 4. Verified Results (Sealed `holdout-v4`, `8928447`, & Cross-Arch CI)

See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v4/scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md), and [`phase9/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase9/cross_arch/README.md):

| Evaluation | Comparison | Byte-Wtd Δ% | Eq-Cat Δ% | Excl. `audio_pcm` | Strict Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| **Sealed `holdout-v4` (227, `4.187 GiB`, `0` fail)** | `v7:auto` vs `zstd:3` | **`-12.30%`** | **`-4.92%`** | `-12.30%` | **`12/227`** (`9` ml, `3` ex-ml) |
| **Sealed `holdout-v4` (227, `4.187 GiB`, `0` fail)** | `v7:auto` vs `lzfse:1` | **`-13.33%`** | **`-7.65%`** | — | **`47/227`** (`5.63×` enc, `1.64×` dec) |
| **Sealed `holdout-v4` (194 `<= 8 MiB`, `#320`)** | `v7:l8` vs `br:11` | `+1.92%` | `+4.82%` | `+2.97%` | `12/194` (**`669.5 > 456.5` dec**) |
| **Sealed `holdout-v4` (194 `<= 8 MiB`)** | `v7:ultra` vs `br:11` | **`-0.53%`** | `+0.06%` | **`+0.30%`** | `12/194` (`8/177` ex-audio) |
| **Sealed `holdout-v4` (194 `<= 8 MiB`)** | `v7:l10` vs `br:11` | **`-0.65%`** | **`-0.52%`** | `+0.17%` | `11/194` (`7/177` ex-audio) |
| **Sealed `holdout-v4` (194 `<= 8 MiB`)** | `v7:ultra` vs `zstd:22` | **`-5.34%`** | `-6.79%` | — | `0/194` (`107/194` sm) |
| Cross-arch CI `holdout-v1` (40, `8928447`) | `v7:ultra` vs `br:11` | **`-4.39%`** | — | — | `1/40` (`18/40` s+e, `3.80–3.96×` enc) |

*(Prior Phase 8 `holdout-v3` and Phase 7 `holdout-v2` archives remain under [`evidence/phase8/holdout_v3/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md) and [`evidence/phase7/holdout_v2/scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md).)*

## 5. Negative Results, Failures & Open Questions (Phase 10)

All failures remain publicly archived in [`docs/FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md) and [`docs/KNOWN-LIMITATIONS.md`](KNOWN-LIMITATIONS.md):
- Historical bugs: `owid_co2_data.csv` `EqMask` crash (`effd225`), `usgs_eq_2025_01.csv` `CopyPrev` crash (`f188785`), `router.rs` `opts.level >= 9` leak into `v7:l7`/`v7:l8` (`#320`).
- Sealed `holdout-v4` targets (`holdout-v5` required before evaluating Phase 10): `difft_x64_archive.tar.gz` (`+670 KB`, `+7.07%` raw bailout), `hf_qwen25_05b` peak RSS (`7.89 GiB`), `excl. ml_tensors` fast speed (`668.8 / 2,347.3` vs `z3 818.5 / 2,728.0`), dense `excl. audio_pcm` (`+0.30%` @ `190.3` vs `456.5 MB/s`), `skimg_astronaut_GRAY_hog_*.npy` (`+347 KB` dense), `sakila_master.db` (`+130.5 KB`), `pillow_16_bit_binary.pgm` (`+167.4%`), and `oiio_g08*.bmp` (`+52.6%–106.8%`).

## 6. Reproduction

Follow [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (`bash lab/realworld/v7_bench/reproduce_anywhere.sh`). External replication by unrelated researchers remains an open Level 3 milestone.
