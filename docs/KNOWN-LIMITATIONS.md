# Known Limitations

Honest inventory of current Prism gaps as of `ede8292` (`phase11-checkpoint` + sealed 50/50 `5.251 GiB` `holdout-v6`). Every item links to measured evidence rather than speculation.

## 1. General-Purpose Speed, Peak RSS & Regressions vs `zstd-3` (Primary Barrier to Level 2)

- **Sealed 50/50 `holdout-v6` (`ede8292`, `234` files, `5.251 GiB`, `2.620 GiB` ex-ML, `2,206/2,206` `0` fail, load `3.13→3.55`, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md)):** `v7:auto` beats `zstd:3` on **all 3 aggregate axes** (`-13.70%`, eq `-4.94%`, `p50=-0.14%`, `840.35 > 553.75 MB/s` enc, `2,755.42 > 1,800.69 MB/s` dec, `132/234` sm, `15/234` j), excl. largest (`-11.46%`), and excl. ANY of `21/22` cats — **but** excluding `ml_tensors` (`228` files, `49.9%`), `v7:auto` still trails `zstd:3` on encode (`616.63 < 731.06 MB/s`, `-15.7%`) and narrowly trails on decode (`2,231.08 < 2,306.70 MB/s`, `-3.3%`), with `9/228` non-ML strict joint wins. `<= 4 MiB` (`171` files) trails `-44.6%` enc / `-52.9%` dec.
- **Strongest `holdout-v6` byte regressions (`v7:auto` vs `zstd:3`):** `ol_ch_bw.tif` **`+51,168 B` (`+7.60%`)**, `ruff_web.wasm` **`+47,267 B` (`+1.63%`)**, `sunpy_go15.fits` **`+38,334 B` (`+22.25%`)**, `pdflib_copy_pages.pdf` `+38,008 B`, `rclone_v176_linux_amd64.zip` `+10,897 B`, `pdfjs_issue19517.pdf` `+10,680 B`, `mdn_rnb_lofi_loop.wav` `+9,869 B`.
- **Strongest `holdout-v6` `%` regressions:** `pqjava_nocolidx.parquet` **`+65.68%` (`10,870` vs `6,561 B`)**, `sunpy_go15.fits` `+22.25%`, `torchvision_masks.tiff` `+13.85%`, `ol_de_bw.tif` `+10.48%`, `ol_ch_bw.tif` `+7.60%`, `mitt_301.umd.js` `+7.31%`, `df_q02_plan.json` `+4.73%`.
- **Multi-file sequential peak RSS:** Standalone `hf_mxbai` (`670 MB`) dropped from `6.02 GB → 2.586 GB`, yet multi-file sequential `fast_h6_gt4m` `ru_maxrss` still hit **`5.124 GB`** (`v7` peak `5.033 GB`) across macOS `libmalloc` `MADV_FREE` page retention.
- **Fast category gaps (`holdout-v6`):** `bin_wasm` (`0/4` sm, **`+1.66%`**), `scientific_med_ind` (`+2.24%`), `raster_raw` (`+0.81%`), `multilingual_utf8` (`+0.62%`), `web_css_js_min` (`+0.27%`), `tables_csv_tsv` (`223.9/470.2` vs `644.8/1,987.0 MB/s`), `financial_ts` (`260.1/691.3` vs `436.7/1,623.4 MB/s`).

## 2. Ultra-Mode Pathological Encode Bug, Decode Speed & `> 8 MiB` Coverage

- **URGENT `L8+` encode bug (`pdfjs_issue19517.pdf`, `6.26 MiB`):** `v7:l8` **`153,302.5 ms`**, `v7:ultra` **`153,608.5 ms` (`86.0%` of the entire `178.6 s` `182`-file suite!)**, and `v7:l10` **`153,340.4 ms`** — all emitting identical `2,915,498 B` — vs `1.439 ms` in `v7:auto` and `1,916.3 ms` in `br:11` (BUG-008). Also inspect `libsql_fuzzdata5.db` (`l8=5,932 ms`) and `ol_ufo_sighting.csv` (`u=1,704 ms`).
- **Sealed `holdout-v6` (`182` files `<= 8 MiB`, `131.9 MB`, `br:11` dec normal `496.05 MB/s`):** `v7:ultra` beats `br:11` even **excluding `audio_pcm` (`-0.83%`, `-0.77%` ALL)**, and `v7:l10` hits **`-1.32%` ex-audio (`-1.24%` ALL)**, while `v7:ultra` ST decode trails `br:11` (`392.92` vs `496.05 MB/s`, **`-20.8%`**). `v7:l8` decodes **`971.65 > 496.05 MB/s` (`+95.9%`)** at `+0.23%` size.
- **Top `holdout-v6` dense losses vs `br:11`:** `mitt_301.umd.js` `+73.71%`, `pqjava_nocolidx.parquet` `+67.85%`, `h5py_vlen_utc.h5` `+51.19%`, `ol_de_bw.tif` `+48.91%`, `sunpy_go15.fits` `+39.35%`, `ol_meteorite_landings.csv` `+27.52%` (`+81,408 B`).
- *(Historical `holdout-v5`..`v2` gaps preserved under [`evidence/phase10/`](../lab/realworld/v7_bench/evidence/phase10/) through [`evidence/phase7/`](../lab/realworld/v7_bench/evidence/phase7/).)*

## 3. Streaming, Format & Hardware Gaps

- **Streaming size penalty:** CLI `stdin -> stdout` `--v7` measured `+1.89%` overhead vs file mode after Phase 5 (north-star target: `< 1%` breakthrough, `< 0.1%` moonshot).
- **No independent third-party human replication yet:** `bench_v7.yml` runs on GitHub Actions CI are **project-run CI**, not unrelated human replication.
- **No `cargo-fuzz` / nightly libFuzzer run locally:** `rustup` has stable `1.100.0` only; fuzzing relies on deterministic in-process mutation harnesses (`crates/prism-lzx/tests/v7_adversarial.rs`, `prism-isa` 50k suite).
- **Legacy PZS v3–v6 have no embedded checksums.** Only `PZS\x01` (CRC32) and `PZS\x07` (CRC32C when `HAS_CHECKSUM` is set) verify payload integrity.
- **No `libzstd` version parity across CI OSes:** Ubuntu 22.04 ships `libzstd 1.4.8` (no MT), Ubuntu 24.04 ships `1.5.5`, macOS M5 Max runs `1.6.0`.

## 4. Vault, Security & Ecosystem Gaps

- **Vault & Prism Search privacy:** Optional RFC 8439 ChaCha20-Poly1305 (`PVAE\x01`) protects packs, manifests, **and** `.prism/search/{index.pvsi,index.wal,fm_chunks.psfs}` (`PS-VSI-V1\0`, `PS-VSL-V1\0 || seq`, `PS-FM-V1\0 || sha256`) via `--key-file` (no passphrase prompt UX yet). Ciphertext lengths, file counts, and WAL record counts remain visible metadata. In `replay_wal`, an auth failure after `>= 1` valid prior record is treated as a torn trailing record on this derived WAL anchored to Vault `HEAD` (first-record auth failure fails loudly as `KeyError`).
- **Vault incremental latency & competitors:** Phase 11B.2 (`PVM3+WAL`, `128.15 MiB` logical) reached **`16.84 ms` cold CLI `--changed` `FullFsync` / `13.56 ms` `DeferredFlush` (non-durable until `flush()`)**, **`13.02 ms` in-proc full-walk**, and **`8.07 ms` warm `FullFsync` / `3.36 ms` deferred (`min 2.12`)**. `restic 0.20.0` is now wired and benchmarked; `borg`/`kopia`/`duckdb`/`java`/Lucene/`tantivy` are not installed.
- **Prism Search caveats:** `TableV2::hash_join` (`53,940` rows parity) materializes rows while PyArrow retains Arrow columns and SQLite aggregates `GROUP BY`; `inc600` `VaultSearchSession::sync_changed` quiet median is **`2.204 ms` (`min 1.640 ms`)**; `LocalRetriever` `Hybrid` uses hashed char-3gram `i8` sketches (non-neural); `PSFM\x01` `count()` still decodes targeted 16 KiB BWT mini-blocks (`bytes_read` and `bwt_chunks_decoded` always reported separately).
- **Prism Drive:** Pure-Rust temp-fixture prototype (`drive.rs`, zero-clone hot read median **`+4.4%`**) and read-only `inspector.rs` only; not yet a mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp remain future work).
- **No independent professional security audit** of `.pzm` cryptography, `prism-lzx` `unsafe` hot loops, or `prism-ffi` C ABI.
- **Ecosystem adoption:** `prism-ffi` v7 C ABI (`PRISM_V7_ABI_VERSION=1`), `prism search` CLI, and `bindings/{c,python,go,lzbench,wasm}` now exist, with no stable `1.0` wire freeze for `PZS\x07` yet.
