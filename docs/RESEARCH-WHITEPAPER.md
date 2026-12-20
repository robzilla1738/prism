# Prism Technical Whitepaper (Draft — Post-Phase 8 `phase8-checkpoint`)

**Version:** `phase8-checkpoint` (`b1837e7`, Breakthrough Level 1 — Competitive)  
**License:** Apache-2.0 · **Core Workspace:** Pure Rust, zero external crates

## Abstract

Prism is an open-source lossless compression engine and content-addressed storage workspace investigating whether a single zero-hint, self-contained format (`PZS\x07`) can combine domain-aware reversible transforms with modern LZ/tANS/BWT-rANS coding and fast parallel decoding. Evaluated after freeze on **sealed `holdout-v3` (`207` unseen real files, `2.547 GiB`, `21` categories, `0` failures, `b1837e7`)** and cross-architecture GitHub CI (`50684747489`: AMD EPYC 9V74, ARM Neoverse-N2; plus `f188785` Intel Xeon Platinum 8573C), Prism achieves bit-exact cross-architecture determinism (`310/310` pairs), **`-8.81%` bytes and faster aggregate encode (`592.71 > 589.32 MB/s`) vs `zstd-3` with `16/207` unseen strict joint wins** (up from `0/124` on `holdout-v2`, incl. `10/10` unseen HF `safetensors` at `-13.61%` / `6` joint), **`-9.82%` / `3.58×` enc / `+17.3%` dec vs `lzfse-1`**, **`-4.62%` (`-3.04%` ex-`audio_pcm`) `v7:l10` vs `brotli-11`**, `6.56 GB/s` 8-thread decode on `silesia.raw` (`3.40×` vs `zstd-3 -T8`), and `prism-vault` **`-11.2%` total physical bytes vs `.git/`** (ALL metadata charged). **Equally important, Prism has not yet achieved general-purpose superiority (Level 2):** `v7:auto` won `16/207` strict joint wins (far below `>= 90%`) and regressed severely on `fastapi_src.tar` (`+1.72 MB`), `scipy_test_44k_i32_le.wav` (`+346.1%`), and `jxl_grayscale_patches_on_splines.pfm` (`+298.1%`), while `v7:l8` (`+0.26%`) and `v7:ultra` (`+0.05%`) still depend on `audio_pcm` against `brotli-11` (and `v7:ultra` exhibits an `L9` vs `L10` regression on `tailwind_2219.min.css` and `ne_10m_time_zones.geojson`).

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

## 4. Verified Results (Sealed `holdout-v3`, `b1837e7`, & Cross-Arch CI)

See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v3/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md), and [`phase8/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase8/cross_arch/README.md):

| Evaluation | Comparison | Byte-Wtd Δ% | Eq-Cat Δ% | Excl. `audio_pcm` | Strict Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| **Sealed `holdout-v3` (207, `2.547 GiB`, `0` fail)** | `v7:auto` vs `zstd:3` | **`-8.81%`** | **`-7.55%`** | `-8.78%` | **`16/207`** (`10` ex-ml, `10` ex-audio) |
| **Sealed `holdout-v3` (207, `2.547 GiB`, `0` fail)** | `v7:auto` vs `lzfse:1` | **`-9.82%`** | **`-9.82%`** | — | **`37/207`** (`3.58×` enc, `+17.3%` dec) |
| **Sealed `holdout-v3` (165 `<= 8 MiB`)** | `v7:l10` vs `br:11` | **`-4.62%`** | **`-5.88%`** | **`-3.04%`** | `18/165` (`10/151` ex-audio) |
| **Sealed `holdout-v3` (165 `<= 8 MiB`)** | `v7:ultra` vs `br:11` | **`-1.68%`** | **`-4.30%`** | **`+0.05%`** | `18/165` (`-5.79%` ex-`geojson_gis`) |
| **Sealed `holdout-v3` (165 `<= 8 MiB`)** | `v7:l8` vs `br:11` | `-1.48%` | `-0.42%` | **`+0.26%`** | `17/165` (`780.9 > 597.2` dec) |
| **Sealed `holdout-v3` (165 `<= 8 MiB`)** | `v7:ultra` vs `zstd:22` | **`-6.62%`** | `-10.01%` | — | `0/165` (`115/165` sm) |
| Cross-arch CI `holdout-v1` (40, `b1837e7`) | `v7:ultra` vs `br:11` | **`-4.25%`** | `-2.01%` | — | `1/40` (`16/40` s+e, `3.09–3.43×` enc) |

*(Prior Phase 7 `holdout-v2` figures remain archived under [`evidence/phase7/holdout_v2/scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md) and [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md).)*

## 5. Negative Results, Failures & Open Questions (Phase 9)

All failures remain publicly archived in [`docs/FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md) and [`docs/KNOWN-LIMITATIONS.md`](KNOWN-LIMITATIONS.md):
- Historical bugs: `owid_co2_data.csv` `EqMask` crash on `bcc4d33` (fixed `effd225`), `usgs_eq_2025_01.csv` streaming `records.rs` `CopyPrev` crash caught by CI `50675057800` (fixed `f188785`).
- Sealed `holdout-v3` regressions: `scipy_test_44k_i32_le.wav` (`+346.1%`), `jxl_grayscale_patches_on_splines.pfm` (`+298.1%`), `fastapi_src.tar` (`+1.72 MB`, `+11.34%`), `tiktoken_bg.wasm` (`+8.79%`), and `L9` vs `L10` gaps on `tailwind_2219.min.css` (`+36.3%` vs `-4.5%`) and `ne_10m_time_zones.geojson` (`+42.6%` vs `+1.5%`).
- Key open questions for Phase 9 (on freshly sealed `holdout-v4`):
  1. Why do `fastapi_src.tar`, `i32` WAV, `pfm`, and `wasm` regress, and how cheaply can guardrails eliminate worst-tail losses?
  2. Can aligning `L9` (`v7:ultra`) with `L10` (`v7:l10`) plus fixing tiny-file `source_code` framing erase `audio_pcm` dependence vs `brotli-11`?
  3. Can single-pass L1-hot coding + faster table transforms lift strict joint wins vs `zstd-3` broadly beyond `16/207`?
  4. Can k-way parallel sub-block BWT LF-walking push `v7:ultra` ST decode from `233.7` to `450+ MB/s` and cover files `> 8 MiB`?
  5. Can `prism-vault` cut cold-CLI 1-file commit latency from `32.7 ms` to `< 15 ms` / `< 2 ms`, and can independent third-party researchers replicate on unrelated hardware (`Level 3`)?

## 6. Reproduction

Follow [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (`bash lab/realworld/v7_bench/reproduce_anywhere.sh`). External replication by unrelated researchers remains an open Level 3 milestone.
