# Competitive Analysis & Baseline Matrix

Prism compares against native, optimized builds of established compressors on identical inputs, identical thread counts, and charged framing/checksums. Library-vs-library benchmarks (`inmem_bench`) and CLI-vs-CLI benchmarks (`bench_v7.py`) are always kept separate.

## Installed Baseline Versions

| Environment | `zstd` / `libzstd` | `brotli` / `libbrotlienc` | `lz4` / `liblz4` | `xz` / `liblzma` | Notes |
| --- | --- | --- | --- | --- | --- |
| Apple M5 Max (`arm64`, macOS `27.2.1`) | `1.6.0` / `1.6.0` | `1.2.1` / `1.2.1` | `1.11.1` / `1.11.1` | `5.8.5` / `5.8.5` | Also Apple `lzfse`, `gzip 487.40.2`, `rg 16.0.0`, `sqlite3 3.54/3.55 FTS5`, `pyarrow 26.0.1`, `restic` (unwired); missing `borg`, `kopia`, `duckdb`, `java`/Lucene, `tantivy`, `7z`, `zpaq`, `flac`, `wavpack` |
| GitHub CI `ubuntu-22.04` (`x86_64`, AMD EPYC 7763 P10 / Xeon 8573C P7,P9 / EPYC 9V74 P8) | `cli 1.6.0` / `lib 1.4.8` | `lib 1.0.9` | `lib 1.9.3` | `lib 5.2.5` | `libzstd 1.4.8` lacks MT (`status=skipped_no_mt` on `-T4`) |
| GitHub CI `ubuntu-24.04` (`x86_64`, AMD EPYC 9V74 P7,P8,P10 / Xeon 6975P-C P9) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |
| GitHub CI `ubuntu-24.04-arm` (`aarch64`, Neoverse-V3 P10 / Neoverse-N2 P7–P9) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |

## Why Each Competitor Wins Where It Does (`holdout-v5`, `cf63f4a`, `230` files / `5.363 GiB`)

- **`zstd-3` (wlog 21):** On sealed `holdout-v5`, `v7:auto` beats `zstd-3` on size (`-9.22%`, eq `-5.33%`) and encode (`893.79 > 847.93 MB/s`, `+5.4%`), and wins all 3 axes excl. largest `hf_mxbai` (`-9.55%`, `875.44 > 811.19`, `1,999.50 > 1,957.60`, `14` j / `8` non-ML). On full `ALL230` decode (`1,933.42` vs `1,872.75 MB/s`) and excl. `ml_tensors` (`795.18 / 2,673.31` vs `619.77 / 2,175.78`), `zstd-3` stays faster and avoids Prism's raw-bailout miss on `foundry_v111.tar.gz` (`+5.68 MB`).
- **`lzfse:1` (Apple native):** On sealed `holdout-v5`, `v7:auto` beats `lzfse:1` across all 3 axes: **`-10.33%` (eq `-7.37%`, `p50=-0.70%`), `4.03×` encode, `+24.9%` decode, `50/230` strict joint wins** (`4 MiB` CSPRNG: `lzfse:1` expands `+41,595 B` vs `v7:auto` `+18 B`).
- **`zlib:6` (`<= 4 MiB` subset, `144` files):** `v7:auto` saves `-6.70%` (eq `-6.91%`) at **`6.02×` faster encode** (`318.43` vs `52.91 MB/s`) and faster decode (`1,114.64 > 1,107.02 MB/s`, `29/144` j).
- **`brotli-11` (wlog 24):** On `holdout-v5` (`166` `<= 8 MiB`), `v7:l8` decodes **`+34.8%` faster (`686.64 > 509.53 MB/s`)** at `3.38×` encode (`+1.03%` size); `v7:ultra` beats `br:11` aggregate (`-1.26%`, **`14` j / `9` non-audio**, `+0.16%` ex-audio) and **`v7:l10` wins even ex-`audio_pcm` (`-0.13%`, `-1.51%` overall)**. `br:11` wins `oa_runways.csv` (`+206.9 KB`), `gpd_qgis_union.shp`, `pypdf_fontsampler.pdf`, and `v7:ultra` ST decode (`509.53` vs `262.37 MB/s`).
- **`zstd-19` / `zstd-22 --ultra` (wlog 23/27):** Decode `~6.9×` faster than `v7:ultra` on `holdout-v5` (`1,814.5` / `1,809.9` vs `262.4 MB/s`), while `v7:ultra` beats `zstd-22` by **`-7.36%` (`115/166` sm)** and `v7:l10` by **`-7.60%` (`116/166` sm)**.
- **`lz4-1` (wlog 16):** Fastest speed floor (`2,534.2 / 15,443.9 MB/s` on `holdout-v5`) while `v7:auto` saves **`-22.47%`** bytes (`212/230` smaller).
- **`git gc` / `tar+zstd` (Vault, 15 commits, `106.2 MB` logical, Phase 10B.2):** **All 3 modern Vault modes beat total `.git/` (`3,668,749 B`)**: `--ultra` **`2,975,613 B` (`-18.9%`, `-26.1%` packs, `32.6 ms` = `2.55×` vs Git)**; `--v7` `-0.52%`; `--v7 PVAE` `-0.48%` (**`+0.041%`**).
- **`rg 16.0.0` / `SQLite FTS5` / `PyArrow Parquet` / `git grep` (Prism Search, official uncontended dev):** `PSFM\x01` **`-17.47%` < `zstd:3`**, **`7.87×` < `SQLite FTS5`**, `4.82 ms` (`2.09×` vs `rg`); `TableV2` **`-30.44%` < `Parquet zstd`**, **`1.87 vs 2.09 ms`** (`join_rows=0` caveat); `UnifiedFmIndex` **`7.75 ms` (`31.0×` vs `git grep`, `239.6×` vs `git checkout+rg`)**.

*See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v5/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md), and [`docs/PRISM-SEARCH.md`](PRISM-SEARCH.md).*
