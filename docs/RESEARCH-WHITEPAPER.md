# Prism Technical Whitepaper (Draft — Post-Phase 12 `phase12-checkpoint`)

> **Scope:** Historical research draft covering **`PZS\x07` single-stream compression**, multi-commit **`prism-vault`**, and **`prism search`** — **not** `.pzm` archive scores. [`docs/MOONSHOT.md`](MOONSHOT.md) is superseded; **Living Weights** is suspended on separate branches. See [`docs/RESEARCH-INDEX.md`](RESEARCH-INDEX.md).

**Version:** `phase12-checkpoint` (`497a83d`, Breakthrough Level 1 — Competitive)  
**License:** Apache-2.0 · **Core Workspace:** Pure Rust, zero external crates

## Abstract

Prism is an open-source lossless compression, content-addressed revision storage, and natively searchable archive platform investigating whether a single zero-hint, self-contained format (`PZS\x07`) can combine domain-aware reversible transforms with modern LZ/tANS/BWT-rANS coding, `PVAE`-encrypted compressed search (`prism search`), and parallel decoding. Evaluated after freeze on **sealed 51/49 `holdout-v7` (`233` unseen real files, `5.258 GiB`, `51.0%` ML / `49.0%` ex-ML, `22` categories, `113` providers, `2,155/2,155` `0` failures, `497a83d`)** and cross-architecture GitHub CI (`50712410950`: AMD EPYC 9V74 ×2, ARM Neoverse-N2 — **7 cumulative CPU gens**), Prism achieves bit-exact cross-architecture determinism (`310/310` strict `out_bytes` pairs) and beats `zstd-3` on **all three `ALL233` aggregate axes (`-10.40%`, `-355.4 MB`, `p50=-1.30%`, eq `+47.72%*` / `-6.93%` ex-`raster_raw`, `906.94 > 718.71` enc `+26.2%`, `2,823.06 > 1,823.00` dec `+54.9%`, `154/233` sm, `25/233` j)**, excl. largest (`-8.62%`), and excl. ANY of `21/22` categories. Dense **`v7:l8` achieves the first unseen all-3-axis win over `br:11` (`-4.73%` ALL / `-0.13%` ex-audio, `3.46×`/`3.09×` e, `+22.9%`/`+30.8%` d)**, and `v7:ultra` hits `-6.78%` / `-2.49%` ex-audio (`3.17×` e) with `BUG-008` absent (max `5.78 s`). `prism-vault` (`PV7P\x02`) beats both `.git/` and **`restic 0.20.0`** (`--ultra -19.3%` vs `.git/` / **`-52.6%` vs `restic`**, `sel_restore 48.7 ms`); **`prism search` `PSFM\x01` v2 shrinks text `-13.51%` below `zstd:3` (`3.15×` `rg`), `TableV2 (hash_join_agg)` beats `PyArrow/Parquet zstd` on all 3 axes (`-30.44%`, `1.44×` build, `2.300 ms = 1.78×`), and `sync_changed_at` hits `50 µs` med**. **Prism has not yet earned unconditional Level 2 superiority:** `holdout-v7` exposed `BUG-009` (`piston_utc*.tga` `+6,064%`), `BUG-010` (`pydub_test-192khz-24bit.wav` `+33.91%`), and `ghost_world-states.json` (`+52.76%` ultra); excl. `ml_tensors` (`226`) trails `zstd-3` on speed (`-17.2%` e / `-1.4%` d); `<= 4 MiB` trails `-25.2%/-21.8%`; `v7:ultra` ST dec trails `-56.6%`; and `gt4m` `ru_maxrss` sits at `7.609 GB`.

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
- Strict separation of **dev/regression**, **reclassified validation** (`holdout-v1` through `holdout-v7`), and **strictly sealed future holdout** (`holdout-v8`).
- Full raw recalculation via [`lab/realworld/v7_bench/audit_frontier.py`](../lab/realworld/v7_bench/audit_frontier.py) → [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md), including byte-weighted, equal-weight category, excl-largest, excl-each-category ablations, tail percentiles (p10/p50/p90/worst), and worst-10 regressions.

## 4. Verified Results (Sealed 51/49 `holdout-v7`, `497a83d`, & Cross-Arch CI)

See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v7/scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md), [`phase12/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase12/cross_arch/README.md), and [`docs/PRISM-SEARCH.md`](PRISM-SEARCH.md):

| Evaluation | Comparison | Byte-Wtd Δ% | Eq-Cat Δ% | Excl. `audio_pcm` | Strict Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| **Sealed 51/49 `holdout-v7` (233, `5.258 GiB`, `0` fail)** | `v7:auto` vs `zstd:3` | **`-10.40%`** | `+47.72%*` (`-6.93%` ex-`raster_raw`) | `-10.40%` | **`25/233`** (all 3 axes won) |
| **Sealed 51/49 `holdout-v7` (226, ex-`ml_tensors`)** | `v7:auto` vs `zstd:3` | **`-6.74%`** | `+49.56%*` | — | `18/226` (`-17.2%` e / `-1.4%` d) |
| **Sealed 51/49 `holdout-v7` (233)** | `v7:auto` vs `lzfse:1` | **`-11.77%`** | `+1.04%*` | — | **`63/233`** (all 3 axes won) |
| **Sealed 51/49 `holdout-v7` (176 `<= 8 MiB`)** | `v7:l8` vs `br:11` | **`-4.73%`** | `+86.73%*` | **`-0.13%`** | **`19/176`** (first all-3-axis win!) |
| **Sealed 51/49 `holdout-v7` (176 `<= 8 MiB`)** | `v7:ultra` vs `br:11` | **`-6.78%`** | `+79.91%*` | **`-2.49%`** | `17/176` (`3.17×` e) |
| **Sealed 51/49 `holdout-v7` (176 `<= 8 MiB`)** | `v7:l10` vs `br:11` | **`-7.17%`** | `+79.39%*` | **`-2.94%`** | `17/176` |
| **Sealed 51/49 `holdout-v7` (176 `<= 8 MiB`)** | `v7:ultra` vs `zstd:22` | **`-10.17%`** | `+69.47%*` | **`-4.75%`** | `0/176` (`143/176` sm) |
| Cross-arch CI `holdout-v1` (40, `497a83d`) | `v7:ultra` vs `br:11` | **`-7.35%`** | — | — | `1/40` (`310/310` bit-exact) |

*\*Equal-weight mean inflated solely by `BUG-009` (`piston_utc{16,24,32}.tga`). Prior Phase 11 `holdout-v6`, Phase 10 `holdout-v5`, Phase 9 `holdout-v4`, Phase 8 `holdout-v3`, and Phase 7 `holdout-v2` archives remain under [`evidence/phase11/`](../lab/realworld/v7_bench/evidence/phase11/) through [`evidence/phase7/`](../lab/realworld/v7_bench/evidence/phase7/).*

## 5. Negative Results, Failures & Open Questions (Phase 13)

All failures remain publicly archived in [`docs/FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md) and [`docs/KNOWN-LIMITATIONS.md`](KNOWN-LIMITATIONS.md):
- Resolved historical bugs: `owid_co2_data.csv` `EqMask` (`effd225`), `usgs_eq_2025_01.csv` `CopyPrev` (`f188785`), `router.rs` `opts.level >= 9` leak (`#320`), `pdfjs_issue19517.pdf` `153.6 s` `L8+` encode blowup (**`BUG-008`, fixed in `497a83d`, `336.7×` faster!**).
- Open `holdout-v7` targets (`holdout-v8` required before evaluating Phase 13): **`BUG-009` (`piston_utc{32,24,16}.tga` `+6,064%/+4,634%/+1,994%` vs `z3`)**, **`BUG-010` (`pydub_test-192khz-24bit.wav` `+33.91%`, `+1.15 MB`)**, **`ghost_world-states.json` (`+52.76%` vs `br:11` at `v7:ultra`)**, ex-ML `zstd:3` speed (`-17.2%` e / `-1.4%` d), `<= 4 MiB` speed, `bin_wasm` (`+0.80%`), `prose` (`+0.68%`), `v7:ultra` ST dec (`-56.6%`), and `gt4m` `ru_maxrss` (`7.609 GB`).

## 6. Reproduction

Follow [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (`bash lab/realworld/v7_bench/reproduce_anywhere.sh`). External replication by unrelated researchers remains an open Level 3 milestone.
