# Prism Technical Whitepaper (Draft — Phase 8 Baseline)

**Version:** Post-Phase 7.2 baseline (`42b1bf8`, Breakthrough Level 1 — Competitive)  
**License:** Apache-2.0 · **Core Workspace:** Pure Rust, zero external crates

## Abstract

Prism is an open-source lossless compression engine and content-addressed storage workspace investigating whether a single zero-hint, self-contained format (`PZS\x07`) can combine domain-aware reversible transforms with modern LZ/tANS/BWT-rANS coding and fast parallel decoding. Evaluated on frozen `holdout-v2` (`124` real files, `1.284 GiB`, 17 categories, `bcc4d33`) and cross-architecture GitHub CI (`f188785`: Intel Xeon Platinum 8573C, AMD EPYC 9V74, ARM Neoverse-N2), Prism achieves bit-exact cross-architecture determinism (`310/310` pairs), `98.11×` on control time-series tables, `-3.09%` aggregate bytes vs `brotli-11` (`5.56×` faster encode) and `-9.05%` vs `zstd-22` on `<= 8 MiB` files, and `5.75 GB/s` 8-thread decode on `silesia.raw` (`3.23×` faster than `zstd-3 -T8`). **Equally important, Prism has not yet achieved general-purpose superiority (Level 2):** `v7:auto` scored `0/124` strict joint wins vs `zstd-3` on `holdout-v2`, and `v7:l8`'s `-1.97%` aggregate lead over `brotli-11` flips to `+0.82%` when `audio_pcm` is excluded.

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

## 4. Verified Results (Phase 7 Baseline `bcc4d33` / `f188785`)

See [`docs/BENCHMARKS.md`](BENCHMARKS.md) and [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md):

| Evaluation | Comparison | Byte-Wtd Δ% | Eq-Cat Δ% | Excl. `audio_pcm` | Strict Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| `holdout-v2` (124, 123 pass / 1 fail) | `v7:auto` vs `zstd:3` | `-1.04%` | `-3.63%` | `-0.72%` | **`0/124`** |
| `holdout-v2` (99 `<= 8 MiB`) | `v7:l8` vs `br:11` | `-1.97%` | `+0.66%` | **`+0.82%`** | `15/99` (`7/91` ex-audio) |
| `holdout-v2` (99 `<= 8 MiB`) | `v7:ultra` vs `br:11` | `-3.09%` | `-1.20%` | `-0.63%` | `15/99` (`7/91` ex-audio) |
| `holdout-v2` (99 `<= 8 MiB`) | `v7:ultra` vs `zstd:22` | `-9.05%` | `-7.64%` | — | `0/99` (`54/99` s+e) |
| Cross-arch CI `holdout-v1` (40) | `v7:ultra` vs `br:11` | `-3.65%` | — | — | `1/40` (`14/40` s+e, `6.1–6.4×` enc) |

## 5. Negative Results, Failures & Open Questions

All failures remain publicly archived in [`docs/FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md) and [`docs/KNOWN-LIMITATIONS.md`](KNOWN-LIMITATIONS.md):
- `owid_co2_data.csv` `EqMask` dispatch crash on `bcc4d33` (fixed `effd225`).
- `usgs_eq_2025_01.csv` streaming `records.rs` `CopyPrev` crash caught by cross-arch CI `50675057800` (fixed `f188785`).
- Key open questions for Phase 8+:
  1. Can a single-pass L1-hot fast LZ + calibrated speed-aware router close the `0/124` strict-joint gap vs `zstd-3`?
  2. Can self-contained input-learned grammar/phrase induction + reversible UTF-8 codepoint planes close the `+2.4%` to `+10.9%` gap vs `brotli-11` without static dictionaries?
  3. Can k-way parallel sub-block BWT LF-walking hide L2/DRAM latency to surpass `450+ MB/s` single-thread decode?
  4. Can `prism-vault` sustain `< 2 ms` incremental snapshots with full crash recovery and similarity delta compression?
  5. Can an autonomous MDL-guided discovery engine (`lab/prism_research/`) find generalizable reversible transform compositions that survive strict validation?

## 6. Reproduction

Follow [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (`bash lab/realworld/v7_bench/reproduce_anywhere.sh`). External replication by unrelated researchers remains an open Level 3 milestone.
