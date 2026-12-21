# Competitive Analysis & Baseline Matrix

> **Scope:** Single-stream **`PZS\x07`**, multi-commit **`prism-vault`**, and **`prism search`** baselines — **not** `.pzm` archive scores. See [`docs/RESEARCH-INDEX.md`](RESEARCH-INDEX.md).

Prism compares against native, optimized builds of established compressors on identical inputs, identical thread counts, and charged framing/checksums. Library-vs-library benchmarks (`inmem_bench`) and CLI-vs-CLI benchmarks (`bench_v7.py`) are always kept separate.

## Installed Baseline Versions

| Environment | `zstd` / `libzstd` | `brotli` / `libbrotlienc` | `lz4` / `liblz4` | `xz` / `liblzma` | Notes |
| --- | --- | --- | --- | --- | --- |
| Apple M5 Max (`arm64`, macOS `27.2.1`) | `1.6.0` / `1.6.0` | `1.2.1` / `1.2.1` | `1.11.1` / `1.11.1` | `5.8.5` / `5.8.5` | Also Apple `lzfse`, `gzip 487.40.2`, `rg 16.0.0`, `sqlite3 3.54/3.55 FTS5`, `pyarrow 26.0.1`, `restic 0.20.0`; missing `borg`, `kopia`, `duckdb`, `java`/Lucene, `tantivy`, `7z`, `zpaq`, `flac`, `wavpack` |
| GitHub CI `ubuntu-22.04` (`x86_64`, EPYC 9V74 P8,P12 / EPYC 9V45 P11 / EPYC 7763 P10 / Xeon 8573C P7,P9) | `cli 1.6.0` / `lib 1.4.8` | `lib 1.0.9` | `lib 1.9.3` | `lib 5.2.5` | `libzstd 1.4.8` lacks MT (`status=skipped_no_mt` on `-T4`) |
| GitHub CI `ubuntu-24.04` (`x86_64`, EPYC 9V74 P7,P8,P10,P12 / Xeon 6975P-C P9,P11) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |
| GitHub CI `ubuntu-24.04-arm` (`aarch64`, Neoverse-N2 P7–P9,P11,P12 / Neoverse-V3 P10) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |

## Why Each Competitor Wins Where It Does (`holdout-v7`, `497a83d`, `233` files / `5.258 GiB`)

- **`zstd-3` (wlog 21):** On sealed 51/49 `holdout-v7`, `v7:auto` beats `zstd-3` on **all 3 aggregate axes** (`-10.40%`, `p50=-1.30%`, eq `+47.72%*` / `-6.93%` ex-`raster_raw`, `906.94 > 718.71 MB/s` enc `+26.2%`, `2,823.06 > 1,823.00 MB/s` dec `+54.9%`, `154/233` sm, `25/233` j), excl. largest (`-8.62%`), and excl. any of `21/22` cats. Excl. `ml_tensors` (`226`, `2.575 GiB`), `zstd-3` stays faster (`722.49/2,223.58` vs `597.98/2,192.46 MB/s`) and wins `BUG-009` (`piston_utc*.tga` `+1,994%` to `+6,064%`), `BUG-010` (`pydub_test-192khz-24bit.wav` `+33.91%`), `bin_wasm` (`+0.80%`), and `prose` (`+0.68%`).
- **`lzfse:1` (Apple native):** On sealed `holdout-v7`, `v7:auto` beats `lzfse:1` on all 3 axes overall (**`-11.77%`, `4.49×` e, `+75.4%` d, `63` j**); excl. `ml_tensors`: `-10.92%`, `3.02×` e, `-4.3%` d (`56` j).
- **`zlib:6` (`<= 4 MiB` subset, `160` files):** `v7:auto` saves `-4.88%` at **`8.75×` faster encode** (`642.74` vs `73.47 MB/s`, **`+44.1%` dec**, `48` j).
- **`brotli-11` (wlog 24):** On `holdout-v7` (`176` `<= 8 MiB`, `BUG-008` absent, max `5.78 s` vs `br:11 8.55 s`), **`v7:l8` beats `br:11` on ALL 3 axes** (`-4.73%` ALL / **`-0.13%` ex-audio**, `3.46×` / `3.09×` e, `+22.9%` / `+30.8%` d, `19/12` j); **`v7:ultra` hits `-6.78%` / `-2.49%` ex-audio** (`3.17×` e) and `v7:l10` `-7.17%` / `-2.94%` ex-audio. `br:11` wins `v7:ultra` ST dec (`701.65` vs `304.35`), `BUG-009` (`piston_utc32.tga` `204` vs `17,033 B`), and `ghost_world-states.json` (`296,302` vs `452,621 B`, `+52.76%`).
- **`zstd-19` / `zstd-22 --ultra` (wlog 23/27):** `zstd-22` decodes `~8.0×` faster than `v7:ultra` (`2,435.50` vs `304.35 MB/s`), while `v7:ultra` beats `zstd-22` by **`-10.17%` (`143/176` sm) / `-4.75%` ex-audio** and `v7:l10` by **`-10.56%` (`144/176` sm) / `-5.20%` ex-audio**.
- **`lz4-1` (wlog 16):** Fastest speed floor (`1,963.55 / 10,696.01 MB/s` on `holdout-v7`) while `v7:auto` saves **`-26.56%`** bytes (`223/233` smaller).
- **`git gc` / `restic 0.20.0` (Vault Phase 12B.2, 15 commits, `159.42 MiB` logical):** **All 3 modern Vault modes beat both `.git/` (`5,039,333 B`) and `restic` (`8,572,336 B` repo; isolated `RESTIC_CACHE_DIR=438,552 B` separate)**: `--ultra` (`PV7P\x02` lazy) **`-19.3%` vs `.git/` (`-52.6%` vs `restic`, `sel_restore 48.7 ms` = `15.8×` `restic`, `1-file 51.7 ms`)**; `--v7 PVAE` **`-2.22%` vs `.git/` (`-42.5%` vs `restic`, `+0.025%` enc ovh, `23.9×` `--changed/FullFsync` vs `restic`)**.
- **`rg 16.0.0` / `SQLite FTS5` / `PyArrow Parquet` / `git grep` (Prism Search v3, official uncontended dev):** `PSFM\x01` v2 **`-13.51%` < `zstd:3`**, **`7.51×` < `SQLite FTS5`**, `4.14%` pure ovh, `exact_rare 3.65 ms` (**`3.15×` `rg`**), `locate+snippets 19.04 ms` (`8.31×`); **`TableV2 (hash_join_agg)` beats `PyArrow/Parquet zstd` on ALL 3 axes (`294,201 B -30.44%`, `16.06 ms = 1.44×` build, `2.300 ms = 1.78×`, join `0.303 ms`, `9.02×` vs `SQLite3 20.746 ms`; materialized `hash_join 6.506 ms` kept side-by-side)**; `UnifiedFmIndex` **`4.19 ms` (`57.0×` `git grep`, `436.1×` `checkout+rg`)**; **`sync_changed_at` `50 µs` med**.

*See [`docs/BENCHMARKS.md`](BENCHMARKS.md), [`holdout_v7/scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md), and [`docs/PRISM-SEARCH.md`](PRISM-SEARCH.md).*
