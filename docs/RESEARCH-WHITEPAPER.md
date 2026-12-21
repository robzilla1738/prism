# Prism Technical Whitepaper (Draft — Post-Phase 11 `phase11-checkpoint`)

**Version:** `phase11-checkpoint` (`ede8292`, Breakthrough Level 1 — Competitive)  
**License:** Apache-2.0 · **Core Workspace:** Pure Rust, zero external crates

## Abstract

Prism is an open-source lossless compression, content-addressed revision storage, and natively searchable archive platform investigating whether a single zero-hint, self-contained format (`PZS\x07`) can combine domain-aware reversible transforms with modern LZ/tANS/BWT-rANS coding, `PVAE`-encrypted compressed search (`prism search`), and parallel decoding. Evaluated after freeze on **sealed 50/50 `holdout-v6` (`234` unseen real files, `5.251 GiB`, `50.1%` ML / `49.9%` ex-ML, `22` categories, `103` fresh providers, `2,206/2,206` `0` failures, `ede8292`)** and cross-architecture GitHub CI (`50704244020`: AMD EPYC 9V45, Intel Xeon 6975P-C, ARM Neoverse-N2 — **7 cumulative CPU gens**), Prism achieves bit-exact cross-architecture determinism (`310/310` strict `out_bytes` pairs) and beats `zstd-3` on **all three `ALL234` aggregate axes (`-13.70%`, `-401.1 MB`, eq `-4.94%`, `p50=-0.14%`, `840.35 > 553.75` enc `+51.8%`, `2,755.42 > 1,800.69` dec `+53.0%`, `132/234` sm, `15/234` j)**, excl. largest (`-11.46%`), and excl. ANY of `21/22` categories. Against `lzfse-1` it wins all three axes even **excl. `ml_tensors` (`-8.78%`, `3.19×` e, `+5.7%` d)**; dense **`v7:ultra` beats `br:11` even ex-`audio_pcm` (`-0.83%`, first unseen!)**; `prism-vault` beats both `.git/` and **`restic 0.20.0`** (`--ultra -23.9%` vs `.git/` / **`-53.6%` vs `restic`**; `--v7 PVAE +0.033%` enc ovh, **`24.5×` `--changed` vs `restic`**); **`prism search` `PSFM\x01` v2 shrinks text `-13.51%` below `zstd:3` (`4.14%` pure ovh) while counting `3.25×` faster than `rg`, `TableV2` matches `53,940`-row joins (`-30.44%` < `Parquet`), and `UnifiedFmIndex` searches 15 commits `58.4×` faster than `git grep`**. **Prism has not yet earned unconditional Level 2 superiority:** excl. `ml_tensors` (`228` files) trails `zstd-3` on speed (`616.6/2,231.1` vs `731.1/2,306.7`), `<= 4 MiB` trails `-44.6%/-52.9%`, unseen `holdout-v6` exposed an urgent **`pdfjs_issue19517.pdf` `153.6 s` `L8+` encode bug**, `v7:ultra` ST dec trails `-20.8%`, and `gt4m` `ru_maxrss` sits at `5.124 GB`.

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
- Strict separation of **dev/regression**, **reclassified validation** (`holdout-v1` through `holdout-v6`), and **strictly sealed future holdout** (`holdout-v7`).
- Full raw recalculation via [`lab/realworld/v7_bench/audit_frontier.py`](../lab/realworld/v7_bench/audit_frontier.py) → [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md), including byte-weighted, equal-weight category, excl-largest, excl-each-category ablations, tail percentiles (p10/p50/p90/worst), and worst-10 regressions.

## 4. Verified Results (Sealed 50/50 `holdout-v6`, `ede8292`, & Cross-Arch CI)

See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v6/scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md), [`phase11/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase11/cross_arch/README.md), and [`docs/PRISM-SEARCH.md`](PRISM-SEARCH.md):

| Evaluation | Comparison | Byte-Wtd Δ% | Eq-Cat Δ% | Excl. `audio_pcm` | Strict Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| **Sealed 50/50 `holdout-v6` (234, `5.251 GiB`, `0` fail)** | `v7:auto` vs `zstd:3` | **`-13.70%`** | **`-4.94%`** | `-13.71%` | **`15/234`** (all 3 axes won) |
| **Sealed 50/50 `holdout-v6` (228, ex-`ml_tensors`)** | `v7:auto` vs `zstd:3` | **`-5.73%`** | **`-4.57%`** | — | `9/228` (`-15.7%` e / `-3.3%` d) |
| **Sealed 50/50 `holdout-v6` (228, ex-`ml_tensors`)** | `v7:auto` vs `lzfse:1` | **`-8.78%`** | **`-5.07%`** | — | **`51/228`** (all 3 axes won) |
| **Sealed 50/50 `holdout-v6` (182 `<= 8 MiB`)** | `v7:l8` vs `br:11` | `+0.23%` | `+10.38%` | `+0.21%` | `5/182` (**`971.7 > 496.1` dec**) |
| **Sealed 50/50 `holdout-v6` (182 `<= 8 MiB`)** | `v7:ultra` vs `br:11` | **`-0.77%`** | `+4.62%` | **`-0.83%`** | `5/182` (first unseen ex-audio win) |
| **Sealed 50/50 `holdout-v6` (182 `<= 8 MiB`)** | `v7:l10` vs `br:11` | **`-1.24%`** | `+3.84%` | **`-1.32%`** | `5/182` |
| **Sealed 50/50 `holdout-v6` (182 `<= 8 MiB`)** | `v7:ultra` vs `zstd:22` | **`-2.69%`** | `-3.26%` | `-2.64%` | `0/182` (`113/182` sm) |
| Cross-arch CI `holdout-v1` (40, `ede8292`) | `v7:ultra` vs `br:11` | **`-7.37%`** | — | — | `1/40` (`-217,738 B` vs P10) |

*(Prior Phase 10 `holdout-v5`, Phase 9 `holdout-v4`, Phase 8 `holdout-v3`, and Phase 7 `holdout-v2` archives remain under [`evidence/phase10/`](../lab/realworld/v7_bench/evidence/phase10/) through [`evidence/phase7/`](../lab/realworld/v7_bench/evidence/phase7/).)*

## 5. Negative Results, Failures & Open Questions (Phase 12)

All failures remain publicly archived in [`docs/FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md) and [`docs/KNOWN-LIMITATIONS.md`](KNOWN-LIMITATIONS.md):
- Historical bugs: `owid_co2_data.csv` `EqMask` (`effd225`), `usgs_eq_2025_01.csv` `CopyPrev` (`f188785`), `router.rs` `opts.level >= 9` leak (`#320`), **`pdfjs_issue19517.pdf` `153.6 s` `L8+` encode blowup (BUG-008, `ede8292`)**.
- Sealed `holdout-v6` targets (`holdout-v7` required before evaluating Phase 12): BUG-008 (`pdfjs_issue19517.pdf` + `libsql_fuzzdata5.db` `5.9 s` + `ol_ufo_sighting.csv` `1.7 s`), ex-ML `zstd:3` speed (`-15.7%` e / `-3.3%` d), `<= 4 MiB` speed, `bin_wasm` (`+1.66%`), `ol_ch_bw.tif` (`+51 KB`), `sunpy_go15.fits` (`+38 KB`), `pqjava_nocolidx.parquet` (`+65.68%`), `v7:ultra` ST dec (`-20.8%`), and `gt4m` `ru_maxrss` (`5.124 GB`).

## 6. Reproduction

Follow [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (`bash lab/realworld/v7_bench/reproduce_anywhere.sh`). External replication by unrelated researchers remains an open Level 3 milestone.
