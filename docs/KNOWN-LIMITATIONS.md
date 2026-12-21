# Known Limitations

Honest inventory of current Prism gaps as of `cf63f4a` (`phase10-checkpoint` + sealed `5.363 GiB` `holdout-v5`). Every item links to measured evidence rather than speculation.

## 1. General-Purpose Speed, Peak RSS & Regressions vs `zstd-3` (Primary Barrier to Level 2)

- **Sealed `holdout-v5` (`cf63f4a`, `230` files, `5.363 GiB`, `2.197 GiB` ex-ML, `2,067/2,067` `0` fail, glass-quiet `{2.97}→{3.04}`, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md)):** `v7:auto` beats `zstd:3` on size (`-9.22%`, eq `-5.33%`) and encode (`893.79 > 847.93 MB/s`, `+5.4%`), and beats all 3 axes excl. largest `hf_mxbai` (`-9.55%`), **but** trails `zstd:3` on `ALL230` decode (`1,872.75 < 1,933.42 MB/s`, `-3.1%`); excluding `ml_tensors` (`222` files), `v7:auto` trails on both encode (`619.77 < 795.18 MB/s`) and decode (`2,175.78 < 2,673.31 MB/s`), with `8/222` non-ML strict joint wins (`14/230` overall) and median per-file size delta **`+0.09%`**. *(Note: 4 `incompressible` `.tar.gz` release archives share URLs with extracted `bin_x86_64` members within `holdout-v5`; `0` cross-split leakage.)*
- **Strongest `holdout-v5` byte regressions (`v7:auto` vs `zstd:3`):** `incompressible/foundry_v111_linux_amd64.tar.gz` **`+5,681,999 B` (`+4.42%` — raw bailout missed compressible region)**, `bin_x86_64/foundry_forge_x86_64` `+567 KB`, `logs_jsonl/orc_date2038.jsonl` **`+419 KB` (`+225.44%` — >256 KiB window)**, `qdrant_x86_64_linux.tar.gz` `+191 KB`, `ffmpeg_core.wasm` `+109 KB`, `vite_src.tar` `+80 KB`, `orc_nulls_snappy.jsonl` `+66 KB`, `orc_test_seek.orc` `+64 KB`.
- **Strongest `holdout-v5` `%` regressions:** `raylib_coin.wav` **`+294.47%`**, `orc_date2038.jsonl` `+225.44%`, `pb_auxiliary.db` `+179.53%`, `raylib_weird.wav` `+176.72%`, `raylib_boom.wav` `+176.04%`, `sfml_sidebar.bmp` `+103.76%`, `sqlpage.db` `+54.05%`, `assimp_duckCM.tga` `+44.22%`, `sfml_header.bmp` `+21.74%`, `hive_apache_access_2.log` `+18.88%`.
- **Peak RSS on large ML tensors:** `fast_gt4m` hit **`6.016 GB`** on `670 MB` `hf_mxbai_embed_large.safetensors` (~9.0× raw) and `8.886 GB` on `988 MB` `Qwen2.5-0.5B` (`h4_devretro`); `tensor::compress_stream` is implemented (`4.3/4.6 MiB` scratch) but **not yet wired into `router.rs`**.
- **Cross-arch CI `holdout-v1` (`cf63f4a`, [`phase10/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase10/cross_arch/README.md)):** `v7:auto` ST regressed `+63,245 B` (`+0.76%`) vs Phase 9 (`8,270,817 → 8,334,062 B`), while ARM Neoverse-V3 reached **`4/40` joint** (`-T1` & `-T4`).
- **Fast category gaps (`holdout-v5`):** `tables_csv_tsv` (`154/476` vs `381/1,528 MB/s`), `logs_jsonl` (`+9.79%`, `542/1,695` vs `1,212/3,641`), `databases` (`+8.59%`), `multilingual_utf8` (`+1.94%`), `bin_wasm` (`+0.89%`).

## 2. Ultra-Mode Category Dependence, Decode Speed & `> 8 MiB` Coverage

- **Sealed `holdout-v5` (`166` files `<= 8 MiB`, `202.7 MB`):** `v7:l8` decodes **`+34.8%` faster (`686.64 > 509.53 MB/s`)** at `+1.03%` size (`+2.78%` ex-audio); `v7:l10` beats `br:11` even **excluding `audio_pcm` (`-0.13%` byte-weighted, eq `+0.58%`)**; `v7:ultra` (`-1.26%`, `14` j / `9` non-audio) sits at **`+0.16%`** ex-`audio_pcm` @ `262.37` vs `509.53 MB/s` dec.
- **Top `holdout-v5` dense losses vs `br:11`:** `oa_runways.csv` **`+206.9 KB` (`+20.25%`)**, `gpd_qgis_union.shp` `+114.2 KB`, `pypdf_fontsampler.pdf` `+112.0 KB`, `orc_test_seek.orc` `+98.4 KB`, `oa_navaids.csv` `+66.7 KB`, `pd_drxfcd_g.csv` `+53.4 KB`, `sfml_logo_big.bmp` `+49.1 KB`, `plotly_2352.min.js` `+44.8 KB`.
- *(Historical `holdout-v4`, `holdout-v3`, and `holdout-v2` gaps preserved under [`evidence/phase9/`](../lab/realworld/v7_bench/evidence/phase9/), [`evidence/phase8/`](../lab/realworld/v7_bench/evidence/phase8/), and [`evidence/phase7/`](../lab/realworld/v7_bench/evidence/phase7/).)*

## 3. Streaming, Format & Hardware Gaps

- **Streaming size penalty:** CLI `stdin -> stdout` `--v7` measured `+1.89%` overhead vs file mode after Phase 5 (north-star target: `< 1%` breakthrough, `< 0.1%` moonshot).
- **No independent third-party human replication yet:** `bench_v7.yml` runs on GitHub Actions CI are **project-run CI**, not unrelated human replication.
- **No `cargo-fuzz` / nightly libFuzzer run locally:** `rustup` has stable `1.100.0` only; fuzzing relies on deterministic in-process mutation harnesses (`crates/prism-lzx/tests/v7_adversarial.rs`, `prism-isa` 50k suite).
- **Legacy PZS v3–v6 have no embedded checksums.** Only `PZS\x01` (CRC32) and `PZS\x07` (CRC32C when `HAS_CHECKSUM` is set) verify payload integrity.
- **No `libzstd` version parity across CI OSes:** Ubuntu 22.04 ships `libzstd 1.4.8` (no MT), Ubuntu 24.04 ships `1.5.5`, macOS M5 Max runs `1.6.0`.

## 4. Vault, Security & Ecosystem Gaps

- **Vault & Prism Search privacy:** Optional RFC 8439 ChaCha20-Poly1305 (`PVAE\x01`) is implemented via `--key-file` (no passphrase prompt UX yet). **`.prism/search/{index.pvsi,index.wal,fm_chunks.psfs}` are currently plaintext/unencrypted** — do not enable Vault Search on encrypted `PVAE` vaults expecting encrypted search indices.
- **Vault incremental latency & competitors:** Phase 10B.2 (`PVM3+WAL`) reached **`12.74 ms` in-proc full-walk**, **`7.92 ms` warm `FullFsync`**, and **`3.73 ms` med / `1.34 ms` min `DeferredFlush`** (non-durable until `flush()`); cold CLI `--changed` `20.12 ms` (`min 15.74`). `restic` is present at `/opt/homebrew/bin/restic` (not yet wired into `vault_bench.py`); `borg`/`kopia`/`duckdb`/`java`/Lucene/`tantivy` are not installed.
- **Prism Search caveats:** `search_bench` `hash_join` slot recorded `join_rows=0` (`dim_csv` below `table_v2` threshold); `inc600` sits at `7.96–11.02 ms` (`> 2 ms` target); `LocalRetriever` `Hybrid` uses hashed char-3gram `i8` sketches (non-neural).
- **Prism Drive:** Pure-Rust temp-fixture prototype (`drive.rs`) and read-only `inspector.rs` only; not yet a mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp remain future work).
- **No independent professional security audit** of `.pzm` cryptography, `prism-lzx` `unsafe` hot loops, or `prism-ffi` C ABI.
- **Ecosystem adoption:** `prism-ffi` v7 C ABI (`PRISM_V7_ABI_VERSION=1`) and `bindings/{c,python,go,lzbench,wasm}` now exist, with no stable `1.0` wire freeze for `PZS\x07` yet.
