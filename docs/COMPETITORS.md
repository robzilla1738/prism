# Competitive Analysis & Baseline Matrix

Prism compares against native, optimized builds of established compressors on identical inputs, identical thread counts, and charged framing/checksums. Library-vs-library benchmarks (`inmem_bench`) and CLI-vs-CLI benchmarks (`bench_v7.py`) are always kept separate.

## Installed Baseline Versions

| Environment | `zstd` / `libzstd` | `brotli` / `libbrotlienc` | `lz4` / `liblz4` | `xz` / `liblzma` | Notes |
| --- | --- | --- | --- | --- | --- |
| Apple M5 Max (`arm64`, macOS `27.2.1`) | `1.6.0` / `1.6.0` | `1.2.1` / `1.2.1` | `1.11.1` / `1.11.1` | `5.8.5` / `5.8.5` | Also Apple `lzfse`, `gzip 487.40.2`, `rg 16.0.0`, `sqlite3 3.54/3.55 FTS5`, `pyarrow 26.0.1`, **`restic 0.20.0`** (wired in Phase 11B.2); missing `borg`, `kopia`, `duckdb`, `java`/Lucene, `tantivy`, `7z`, `zpaq`, `flac`, `wavpack` |
| GitHub CI `ubuntu-22.04` (`x86_64`, EPYC 9V45 P11 / EPYC 7763 P10 / Xeon 8573C P7,P9 / EPYC 9V74 P8) | `cli 1.6.0` / `lib 1.4.8` | `lib 1.0.9` | `lib 1.9.3` | `lib 5.2.5` | `libzstd 1.4.8` lacks MT (`status=skipped_no_mt` on `-T4`) |
| GitHub CI `ubuntu-24.04` (`x86_64`, Xeon 6975P-C P9,P11 / EPYC 9V74 P7,P8,P10) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |
| GitHub CI `ubuntu-24.04-arm` (`aarch64`, Neoverse-N2 P7–P9,P11 / Neoverse-V3 P10) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |

## Why Each Competitor Wins Where It Does (`holdout-v6`, `ede8292`, `234` files / `5.251 GiB`)

- **`zstd-3` (wlog 21):** On sealed 50/50 `holdout-v6`, `v7:auto` beats `zstd-3` on **all 3 aggregate axes** (`-13.70%`, eq `-4.94%`, `p50=-0.14%`, `840.35 > 553.75 MB/s` enc `+51.8%`, `2,755.42 > 1,800.69 MB/s` dec `+53.0%`, `132/234` sm, `15/234` j), excl. largest (`-11.46%`), and excl. any of `21/22` cats. Excl. `ml_tensors` (`228` files, `2.620 GiB`), `zstd-3` stays faster (`731.06/2,306.70` vs `616.63/2,231.08 MB/s`) and beats `bin_wasm` (`+1.66%`), `ol_ch_bw.tif`, `sunpy_go15.fits`, and `pqjava_nocolidx.parquet`.
- **`lzfse:1` (Apple native):** On sealed `holdout-v6`, `v7:auto` beats `lzfse:1` on all 3 axes overall (**`-14.76%`, `5.02×` e, `+69.8%` d, `57` j**) **and excluding `ml_tensors` (`-8.78%`, `3.19×` e, `+5.7%` d, `51` j)**.
- **`zlib:6` (`<= 4 MiB` subset, `171` files):** `v7:auto` saves `-5.80%` at **`6.51×` faster encode** (`404.61` vs `62.12 MB/s`, `38` j) while trailing decode `-9.6%`.
- **`brotli-11` (wlog 24):** On `holdout-v6` (`182` `<= 8 MiB`, `br:11` dec normal `496.05 MB/s`), **`v7:ultra` beats `br:11` even ex-`audio_pcm` (`-0.83%`, `-0.77%` ALL)** and **`v7:l10` hits `-1.32%` ex-audio (`-1.24%` ALL)**; `v7:l8` decodes **`971.65 > 496.05 MB/s` (`+95.9%`)**. `br:11` wins `v7:ultra` ST dec (`496.05` vs `392.92`), avoids BUG-008 (`pdfjs_issue19517.pdf` `1.92 s` vs `153.6 s`), and wins `ol_meteorite_landings.csv` (`+81 KB`).
- **`zstd-19` / `zstd-22 --ultra` (wlog 23/27):** Decode `~7.6×` faster than `v7:ultra` (`2,967.8`/`3,015.0` vs `392.9 MB/s`), while `v7:ultra` beats `zstd-22` by **`-2.69%` (`113/182` sm)** and `v7:l10` by **`-3.15%` (`125/182` sm)**.
- **`lz4-1` (wlog 16):** Fastest speed floor (`1,280.2 / 8,105.7 MB/s` on `holdout-v6`) while `v7:auto` saves **`-33.59%`** bytes (`228/234` smaller).
- **`git gc` / `restic 0.20.0` (Vault, 15 commits, `128.15 MiB` logical, Phase 11B.2):** **All 3 modern Vault modes beat both `.git/` (`4,427,503 B`) and `restic` (`7,267,078 B` repo; isolated `RESTIC_CACHE_DIR=407,749 B` separate)**: `--ultra` **`-23.9%` vs `.git/` (`-53.6%` vs `restic`, `2.17×` vs Git `--changed`)**; `--v7 PVAE` **`-2.49%` vs `.git/` (`-40.6%` vs `restic`, `+0.033%` enc ovh, `24.5×` `--changed/FullFsync` vs `restic`)**.
- **`rg 16.0.0` / `SQLite FTS5` / `PyArrow Parquet` / `git grep` (Prism Search v2, official uncontended dev):** `PSFM\x01` v2 **`-13.51%` < `zstd:3`**, **`7.51×` < `SQLite FTS5`**, `4.14%` pure ovh, `exact_rare 3.62 ms` (**`3.25×` `rg`**), `locate+snippets 19.14 ms` (`8.26×`); `TableV2` **`-30.44%` < `Parquet zstd`** (`53,940`-row join parity, materialization vs Arrow/GROUP BY disclosed); `UnifiedFmIndex` **`4.18 ms` (`58.4×` `git grep`, `436.2×` `checkout+rg`)**.

*See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v6/scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md), and [`docs/PRISM-SEARCH.md`](PRISM-SEARCH.md).*
