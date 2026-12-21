# Known Limitations

Honest inventory of current Prism gaps as of `497a83d` (`phase12-checkpoint` + sealed 51/49 `5.258 GiB` `holdout-v7`). Every item links to measured evidence rather than speculation.

## 1. General-Purpose Speed, New Regressions & Peak RSS (Primary Barrier to Level 2)

- **Sealed 51/49 `holdout-v7` (`497a83d`, `233` files, `5.258 GiB`, `2.575 GiB` ex-ML, `2,155/2,155` `0` fail, load `3.09→3.47`, `le4m` BW probe jitter `36.3 GB/s` disclosed, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md)):** `v7:auto` beats `zstd:3` on **all 3 aggregate axes** (`-10.40%`, `-355.4 MB`, `p50=-1.30%`, `906.94 > 718.71 MB/s` enc `+26.2%`, `2,823.06 > 1,823.00 MB/s` dec `+54.9%`, **`154/233` sm (`66.1%`), `25/233` j**), excl. largest (`-8.62%`), and excl. ANY of `21/22` cats — **but** excluding `ml_tensors` (`226` files, `49.0%`), `v7:auto` still trails `zstd:3` on encode (`597.98 < 722.49 MB/s`, **`-17.2%`**) and narrowly trails on decode (`2,192.46 < 2,223.58 MB/s`, **`-1.4%`**!), with `18/226` non-ML strict joint wins. `<= 4 MiB` (`160` files) trails `-25.2%` enc / `-21.8%` dec.
- **BUG-009 (NEW, critical `raster_v2.rs` `.tga` bug):** **`piston_utc32.tga` (`17,074` vs `z3 277 B`, `+6,063.9%` / `br:11 204 B`, `+8,249.5%`), `piston_utc24.tga` (`12,972` vs `274 B`, `+4,634.3%`), `piston_utc16.tga` (`5,047` vs `241 B`, `+1,994.2%`)** — single-handedly inflated `ALL 233` equal-weight mean from **`-6.93%` (excl. `raster_raw`) to `+47.72%`**!
- **BUG-010 (NEW `audio.rs` 24-bit `192 kHz` WAV regression):** `pydub_test-192khz-24bit.wav`: `v7:auto` **`4,541,718` vs `z3 3,391,602 B` (`+33.91%`, `+1,150,116 B`)**.
- **Strongest remaining `holdout-v7` byte regressions (`v7:auto` vs `zstd:3`):** `cloudflared_darwin_arm64.tgz` `+13,820 B` (`+0.07%`), `jq-web_jq.wasm` `+12,975 B` (`+1.34%`), `tesseract_js-core_tesseract-core-simd.wasm` `+12,082 B`, `gum_linux_x86_64.tar.gz` `+9,391 B`, `libarchive_js_libarchive.wasm` `+7,484 B`, `or_doaj-article-sample.csv` `+5,592 B`.
- **Multi-file sequential peak RSS:** `fast_h7_gt4m` `ru_maxrss` hit **`7.609 GB`** (`hf_gte_base_en_v15` `547.1 MB` → `7.55 GB` across shuffled `MADV_FREE` page retention).
- **Fast category gaps (`holdout-v7`):** `bin_wasm` (`1/6` sm, `+0.80%`), `prose` (`0/8` sm, `+0.68%`), `multilingual_utf8` (`+0.48%`), `tables_csv_tsv` (`232.1/622.1` vs `506.0/1,843.6 MB/s`), `financial_ts` (`282.0/770.9` vs `1,749.8/4,289.6 MB/s`).

## 2. Ultra-Mode Decode Speed, `ghost_world-states.json` & `> 8 MiB` Coverage

- **`BUG-008` resolved:** `pdfjs_issue19517.pdf` dropped `153,302.5 → 455.3 ms` (`336.7×`!) in Phase 12B.1; on unseen `holdout-v7`, max single dense encode across `176` files was **`5.78 s`** (`br:11` max `8.55 s`).
- **Sealed `holdout-v7` (`176` files `<= 8 MiB`, `222.1 MB`):** **`v7:l8` wins ALL 3 axes vs `br:11` both overall (`-4.73%`, `3.46×` e, `+22.9%` d) AND ex-`audio_pcm` (`-0.13%`, `3.09×` e, `+30.8%` d `992.7 > 758.8`)**; `v7:ultra` hits **`-6.78%` ALL / `-2.49%` ex-audio** (`92/176` sm), while `v7:ultra` ST decode trails `br:11` (`304.35` vs `701.65 MB/s`, **`-56.6%`**).
- **Top `holdout-v7` dense losses vs `br:11`:** `piston_utc32.tga` `+8,249.5%`, `piston_utc24.tga` `+6,365.5%`, `piston_utc16.tga` `+87.1%`, **`ghost_world-states.json` `452,621` vs `296,302 B` (`+52.76%`, `+156,319 B`)**, `photutils_nircam_*.fits` `+29.59%`.
- *(Historical `holdout-v6`..`v2` gaps preserved under [`evidence/phase11/`](../lab/realworld/v7_bench/evidence/phase11/) through [`evidence/phase7/`](../lab/realworld/v7_bench/evidence/phase7/).)*

## 3. Streaming, Format & Hardware Gaps

- **Streaming size penalty:** CLI `stdin -> stdout` `--v7` measured `+1.89%` overhead vs file mode after Phase 5 (north-star target: `< 1%` breakthrough, `< 0.1%` moonshot).
- **No independent third-party human replication yet:** `bench_v7.yml` runs on GitHub Actions CI are **project-run CI**, not unrelated human replication.
- **No `cargo-fuzz` / nightly libFuzzer run locally:** `rustup` has stable `1.100.0` only; fuzzing relies on deterministic in-process mutation harnesses (`crates/prism-lzx/tests/v7_adversarial.rs`, `prism-isa` 50k suite).
- **Legacy PZS v3–v6 have no embedded checksums.** Only `PZS\x01` (CRC32) and `PZS\x07` (CRC32C when `HAS_CHECKSUM` is set) verify payload integrity.
- **No `libzstd` version parity across CI OSes:** Ubuntu 22.04 ships `libzstd 1.4.8` (no MT), Ubuntu 24.04 ships `1.5.5`, macOS M5 Max runs `1.6.0`.

## 4. Vault, Security & Ecosystem Gaps

- **Vault & Prism Search privacy:** Optional RFC 8439 ChaCha20-Poly1305 (`PVAE\x01`) protects packs (`PV7P\x01`/`PV7P\x02`), manifests, **and** `.prism/search/{index.pvsi,index.wal,fm_chunks.psfs}` (`PS-VSI-V1\0`, `PS-VSL-V1\0 || seq`, `PS-FM-V1\0 || sha256`) via `--key-file` (no passphrase prompt UX yet). Ciphertext lengths, file counts, and WAL record counts remain visible metadata. In `replay_wal`, an auth failure after `>= 1` valid prior record is treated as a torn trailing record on this derived WAL anchored to Vault `HEAD` (first-record auth failure fails loudly as `KeyError`).
- **Vault incremental latency & competitors:** Phase 12B.2 (`PV7P\x02`/`PV7I\x01`, `159.42 MiB` logical) reached **`16.90 ms` cold CLI `--changed` `FullFsync` / `15.83 ms` `SyncData` (`min 14.98`) / `12.14 ms` `DeferredFlush` (non-durable until `flush()`)**, **`13.34 ms` in-proc full-walk**, and **`7.83 ms` warm `FullFsync` / `3.19 ms` deferred** (macOS `F_FULLFSYNC` `~4.04 ms` + `4.72 ms` spawn floor). `restic 0.20.0` is benchmarked; `borg`/`kopia`/`duckdb`/`java`/Lucene/`tantivy` are not installed.
- **Prism Search v3 caveats:** `hash_join` (materialized, `6.506 ms`) and `hash_join_agg` (zero-materialization streaming, **`2.300 ms`**, `0.303 ms` join alone) are reported side-by-side (`PyArrow` retains Arrow columns, `SQLite3` aggregates `GROUP BY`); **`VaultSearchSession::sync_changed_at`** (`50 µs` med) trusts caller-supplied post-commit `SnapshotId` (use `sync()`/`sync_with_changed_bytes()` for independent `HEAD`/pack verification); `LocalRetriever` `Hybrid` uses hashed char-3gram `i8` sketches (non-neural); `PSFM\x01` `count()` decodes targeted 16 KiB BWT mini-blocks (`bytes_read` and `bwt_chunks_decoded` always reported separately).
- **Prism Drive:** Pure-Rust temp-fixture prototype (`drive.rs`, zero-clone hot read median **`-2.9%`**) and read-only `inspector.rs` only; not yet a mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp remain future work).
- **No independent professional security audit** of `.pzm` cryptography, `prism-lzx` `unsafe` hot loops, or `prism-ffi` C ABI.
- **Ecosystem adoption:** `prism-ffi` v7 C ABI (`PRISM_V7_ABI_VERSION=1`), `prism search` CLI, and `bindings/{c,python,go,lzbench,wasm}` now exist, with no stable `1.0` wire freeze for `PZS\x07` yet.
