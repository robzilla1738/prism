# Known Limitations

Honest inventory of current Prism gaps as of `8928447` (`phase9-checkpoint` + sealed `holdout-v4`). Every item links to measured evidence rather than speculation.

## 1. General-Purpose Speed, Peak RSS & Regressions vs `zstd-3` (Primary Barrier to Level 2)

- **Sealed `holdout-v4` (`8928447`, `227` files, `4.187 GiB`, `2,267/2,267` `0` fail, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md)):** `v7:auto` beat `zstd:3` on **all 3 aggregate axes** (`-12.30%`, `1,042.45 > 733.97 MB/s` enc, `2,029.34 > 1,748.50 MB/s` dec), **but** excluding `ml_tensors` (`217` files), `v7:auto` trails `zstd:3` on both encode (`668.79 < 818.52 MB/s`) and decode (`2,347.29 < 2,728.04 MB/s`), with `3/217` strict joint wins (`12/227` overall) and median per-file size delta **`+0.26%`**. *(Note: `load_after` spiked `{ 6.57 } → { 28.01 }` near end of run; raw timings preserved.)*
- **Strongest `holdout-v4` byte regressions (`v7:auto` vs `zstd:3`):** `incompressible/difft_x64_archive.tar.gz` **`+670,208 B` (`+7.07%` — raw bailout skipped a partially compressible `tar.gz`)**, `zellij_x64_archive.tar.gz` `+184 KB`, `skimg_astronaut_GRAY_hog_L2-Hys.npy` `+153 KB` (`+7.72%`), `skimg_astronaut_GRAY_hog_L1.npy` `+71 KB` (`+3.44%`), `canvaskit_040.wasm` `+26 KB`.
- **Strongest `holdout-v4` `%` regressions:** `pillow_16_bit_binary.pgm` **`+167.43%` (`+437 B`)**, `oiio_g08.bmp` `+106.83%`, `oiio_g08p256.bmp` `+106.36%`, `oiio_g08offs.bmp` `+68.39%`, `oiio_g08os2.bmp` `+52.57%`, `oiio_g01p1.bmp` `+51.72%`, `oiio_g04rle.bmp` `+37.50%`, `fpq_empty.parquet` `+21.15%`.
- **Peak RSS on large ML tensors:** `fast_gt4m` hit **`8.472 GB` (`7.89 GiB` on `988 MB` `hf_qwen25_05b.safetensors` — ~8.6× raw)**; Phase 10 should target `<= 2–3×` raw.
- **Cross-arch CI `holdout-v1` (`8928447`, [`phase9/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase9/cross_arch/README.md)):** `v7:auto` ST scored `0/40` joint vs `zstd:3` (`21–27/40` smaller; `-T4` gave **`1/40` j on ARM64**).
- **Fast category gaps (`holdout-v4`):** `tables_csv_tsv` (`626/2,356` vs `1,259/3,782 MB/s`), `logs_jsonl` (`+4.90%`, `301/492` vs `695/1,663`), `source_code` (`+4.00%`, `296/596` vs `514/1,334`), `bin_wasm` (`+0.45%`, `1/7` sm), `numeric_arrays` (`+5.52%`, `0/4` sm).

## 2. Ultra-Mode Category Dependence, Decode Speed & `> 8 MiB` Coverage

- **Sealed `holdout-v4` (`194` files `<= 8 MiB`, `#320` fix verified):** `v7:l8` regained fast decode (**`669.50 > 456.54 MB/s`, `+46.6%` vs `br:11`**), while `v7:ultra` (`-0.53%`) and `v7:l10` (`-0.65%`) flip to **`+0.30%`** and **`+0.17%`** (eq `-0.06%`) excluding `audio_pcm` (`177` files).
- **Unseen dense gaps (`v7:ultra` vs `br:11`):** `databases +12.22%` (`sakila_master.db +130.5 KB`), `source_code +10.84%`, `numeric_arrays +8.81%` (`skimg_astronaut_GRAY_hog_*.npy` **`+347 KB` combined**), `prose +6.86%`, `logs_jsonl +5.97%`, `archives_tar +2.91%`, `financial_ts +2.79%`, `web_css_js_min +1.56%`.
- **Ultra ST decode & `> 8 MiB` coverage:** `v7:ultra` ST decode (`190.28 MB/s` on `holdout-v4`; `126.7–146.6 MB/s` on `holdout-v1`) trails `br:11` (`456.54` / `349.3–430.2 MB/s`) and `zstd:22` (`1,637.0` / `1,145.1–1,310.2 MB/s`). `33` `holdout-v4` files `> 8 MiB` (`4.411 GB`) ran fast-only.
- *(Historical `holdout-v3` and `holdout-v2` gaps preserved in [`phase8/holdout_v3/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md) and [`phase7/holdout_v2/scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md).)*

## 3. Streaming, Format & Hardware Gaps

- **Streaming size penalty:** CLI `stdin -> stdout` `--v7` measured `+1.89%` overhead vs file mode after Phase 5 (north-star target: `< 1%` breakthrough, `< 0.1%` moonshot).
- **No independent third-party human replication yet:** `bench_v7.yml` runs on GitHub Actions CI are **project-run CI**, not unrelated human replication.
- **No `cargo-fuzz` / nightly libFuzzer run locally:** `rustup` has stable `1.100.0` only; fuzzing relies on deterministic in-process mutation harnesses (`crates/prism-lzx/tests/v7_adversarial.rs`, `prism-isa` 50k suite).
- **Legacy PZS v3–v6 have no embedded checksums.** Only `PZS\x01` (CRC32) and `PZS\x07` (CRC32C when `HAS_CHECKSUM` is set) verify payload integrity.
- **No `libzstd` version parity across CI OSes:** Ubuntu 22.04 ships `libzstd 1.4.8` (no MT), Ubuntu 24.04 ships `1.5.5`, macOS M5 Max runs `1.6.0`.

## 4. Vault, Security & Ecosystem Gaps

- **Vault encryption at rest:** Optional RFC 8439 ChaCha20-Poly1305 (`PVAE\x01`) is now implemented via `--key-file` (no built-in passphrase prompt CLI UX yet; unencrypted vaults remain unprotected).
- **Vault incremental latency:** Phase 9B.2 (`PVM3+WAL`) reached **`14.24 ms` in-process full-walk** (`< 15 ms`!) and **`7.67–9.12 ms` warm `VaultSession::snapshot_changed`** (cold CLI `--changed` `17.09 ms`, `min 15.73 ms`). Rust std `File::sync_data()` still invokes `F_FULLFSYNC` (`~4.04 ms` floor) on macOS (`#![forbid(unsafe_code)]` forbids raw `extern "C" { fn fsync }`), limiting warm snapshots above `< 2 ms`.
- **Vault competitors:** `restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` are not installed on the primary dev host; only `git gc` and `tar+zstd` have been measured locally so far.
- **Prism Drive:** Pure-Rust temp-fixture prototype (`drive.rs`) and read-only `inspector.rs` only; not yet a mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp remain future work).
- **No independent professional security audit** of `.pzm` cryptography, `prism-lzx` `unsafe` hot loops, or `prism-ffi` C ABI.
- **Ecosystem adoption:** `prism-ffi` v7 C ABI (`PRISM_V7_ABI_VERSION=1`) and `bindings/{c,python,go,lzbench,wasm}` now exist, with no stable `1.0` wire freeze for `PZS\x07` yet.
