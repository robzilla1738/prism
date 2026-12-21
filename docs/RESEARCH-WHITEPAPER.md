# Prism Technical Whitepaper (Draft — Post-Phase 10 `phase10-checkpoint`)

**Version:** `phase10-checkpoint` (`cf63f4a`, Breakthrough Level 1 — Competitive)  
**License:** Apache-2.0 · **Core Workspace:** Pure Rust, zero external crates

## Abstract

Prism is an open-source lossless compression, content-addressed revision storage, and natively searchable archive platform investigating whether a single zero-hint, self-contained format (`PZS\x07`) can combine domain-aware reversible transforms with modern LZ/tANS/BWT-rANS coding, compressed search (`prism-search`), and parallel decoding. Evaluated after freeze on **sealed `holdout-v5` (`230` unseen real files, `5.363 GiB`, `22` categories, `2.197 GiB` ex-ML, `2,067/2,067` `0` failures, `cf63f4a`, glass-quiet)** and cross-architecture GitHub CI (`50697467895`: AMD EPYC 7763, AMD EPYC 9V74, ARM Neoverse-V3; plus Intel Xeon 8573C/6975P-C & Neoverse-N2 archived in Phase 9), Prism achieves bit-exact cross-architecture determinism (`310/310` pairs) and beats `zstd-3` on `ALL230` size (`-9.22%`, eq `-5.33%`) and encode (`893.79 > 847.93 MB/s`, `+5.4%`), beating **all three axes excl. largest `hf_mxbai` (`-9.55%`, `875.44 > 811.19`, `1,999.50 > 1,957.60`, `14` j / `8` non-ML)**. Against `lzfse-1` it wins all three axes (`-10.33%`, `4.03×` enc, `+24.9%` dec, `50/230` j); `prism-vault` beats total `.git/` across all 3 modern modes (`--ultra -18.9%`, `32.6 ms` = `2.55×` vs Git, `PVAE +0.041%`, `12.74 ms` in-proc / `1.34 ms` min `DeferredFlush`); **`prism-search` `PSFM\x01` shrinks text `-17.47%` below `zstd:3` (`7.87×` below `SQLite FTS5`) while counting `2.09×` faster than `rg`, `TableV2` shrinks `seaborn_diamonds.csv` `-30.44%` below `Parquet zstd`, and `UnifiedFmIndex` searches 15 commits `31.0×` faster than `git grep`**. **Prism has not yet earned unconditional Level 2 superiority:** `ALL230` decode trails `zstd-3` `-3.1%` (`1,872.75 < 1,933.42`), excl. `ml_tensors` (`222` files) trails `zstd-3` on speed (`619.8/2,175.8` vs `795.2/2,673.3`, `p50=+0.09%`), `foundry_v111.tar.gz` regresses `+5.68 MB`, `hf_mxbai` hits `6.02 GB` RSS, and dense `v7:ultra` ex-audio sits at `+0.16%` (`v7:l10` wins `-0.13%`).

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
- Strict separation of **dev/regression**, **reclassified validation** (`holdout-v1` through `holdout-v5`), and **strictly sealed future holdout** (`holdout-v6`).
- Full raw recalculation via [`lab/realworld/v7_bench/audit_frontier.py`](../lab/realworld/v7_bench/audit_frontier.py) → [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md), including byte-weighted, equal-weight category, excl-largest, excl-each-category ablations, tail percentiles (p10/p50/p90/worst), and worst-10 regressions.

## 4. Verified Results (Sealed `holdout-v5`, `cf63f4a`, & Cross-Arch CI)

See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v5/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md), [`phase10/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase10/cross_arch/README.md), and [`docs/PRISM-SEARCH.md`](PRISM-SEARCH.md):

| Evaluation | Comparison | Byte-Wtd Δ% | Eq-Cat Δ% | Excl. `audio_pcm` | Strict Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| **Sealed `holdout-v5` (230, `5.363 GiB`, `0` fail)** | `v7:auto` vs `zstd:3` | **`-9.22%`** | **`-5.33%`** | `-9.19%` | **`14/230`** (`6` ml, `8` ex-ml) |
| **Sealed `holdout-v5` (229, ex-largest `hf_mxbai`)** | `v7:auto` vs `zstd:3` | **`-9.55%`** | **`-5.37%`** | — | **`14/229` (all 3 axes won)** |
| **Sealed `holdout-v5` (230, `5.363 GiB`, `0` fail)** | `v7:auto` vs `lzfse:1` | **`-10.33%`** | **`-7.37%`** | — | **`50/230`** (`4.03×` enc, `+24.9%` dec) |
| **Sealed `holdout-v5` (166 `<= 8 MiB`)** | `v7:l8` vs `br:11` | `+1.03%` | `+4.51%` | `+2.78%` | `10/166` (**`686.6 > 509.5` dec**) |
| **Sealed `holdout-v5` (166 `<= 8 MiB`)** | `v7:ultra` vs `br:11` | **`-1.26%`** | `+0.34%` | `+0.16%` | **`14/166`** (`9/154` ex-audio) |
| **Sealed `holdout-v5` (166 `<= 8 MiB`)** | `v7:l10` vs `br:11` | **`-1.51%`** | **`-0.03%`** | **`-0.13%`** | `14/166` (`9/154` ex-audio) |
| **Sealed `holdout-v5` (166 `<= 8 MiB`)** | `v7:ultra` vs `zstd:22` | **`-7.36%`** | `-5.90%` | — | `0/166` (`115/166` sm) |
| Cross-arch CI `holdout-v1` (40, `cf63f4a`) | `v7:ultra` vs `br:11` | **`-4.37%`** | — | — | `1/40` (`17/40` s+e) |

*(Prior Phase 9 `holdout-v4`, Phase 8 `holdout-v3`, and Phase 7 `holdout-v2` archives remain under [`evidence/phase9/`](../lab/realworld/v7_bench/evidence/phase9/), [`evidence/phase8/`](../lab/realworld/v7_bench/evidence/phase8/), and [`evidence/phase7/`](../lab/realworld/v7_bench/evidence/phase7/).)*

## 5. Negative Results, Failures & Open Questions (Phase 11)

All failures remain publicly archived in [`docs/FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md) and [`docs/KNOWN-LIMITATIONS.md`](KNOWN-LIMITATIONS.md):
- Historical bugs: `owid_co2_data.csv` `EqMask` (`effd225`), `usgs_eq_2025_01.csv` `CopyPrev` (`f188785`), `router.rs` `opts.level >= 9` leak (`#320`).
- Sealed `holdout-v5` targets (`holdout-v6` required before evaluating Phase 11): `foundry_v111_linux_amd64.tar.gz` (`+5.68 MB`, `+4.42%`) + `orc_test_seek.orc`, `orc_date2038.jsonl` (`+419 KB`, `+225%`), `tensor::compress_stream` wiring (`6.02 GB` RSS on `670 MB`), wide CSVs (`oa_runways.csv +207 KB`), `raylib_*.wav` (`+176–294%`), `pb_auxiliary.db` (`+180%`), `foundry_forge_x86_64` (`+567 KB`), `excl. ml_tensors` speed (`620/2,176` vs `795/2,673`), and AEAD-encrypted `.prism/search/` sidecars.

## 6. Reproduction

Follow [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (`bash lab/realworld/v7_bench/reproduce_anywhere.sh`). External replication by unrelated researchers remains an open Level 3 milestone.
