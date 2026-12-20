# Known Limitations

Honest inventory of current Prism gaps as of `b1837e7` (`phase8-checkpoint` + sealed `holdout-v3`). Every item links to measured evidence rather than speculation.

## 1. General-Purpose Speed & Regressions vs `zstd-3` (Primary Barrier to Level 2)

- **Sealed `holdout-v3` (`b1837e7`, `207` files, `2.547 GiB`, `0` fail, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md)):** `v7:auto` beat `zstd:3` in aggregate bytes (`-8.81%`, `1,474.56` vs `1,617.07 MB`), aggregate encode (`592.71 > 589.32 MB/s`), and jumped from `0/124` (`holdout-v2`) to **`16/207` strict joint wins** (`79/207` smaller). **Still far below the `>= 90%` Level 2 target**, and excluding `ml_tensors` (`197` files) drops encode to `491.3` vs `566.7 MB/s` (`-1.70%` bytes, `10` j).
- **Strongest `holdout-v3` `%` regressions (`v7:auto` vs `zstd:3`):**
  - `scipy_test_44k_i32_le.wav`: **`+346.1%`** (`11,912` vs `2,670 B`; **`+359.4%`** vs `br:11` `2,593 B`)
  - `jxl_grayscale_patches_on_splines.pfm`: **`+298.1%`** (`88,226` vs `22,164 B`)
  - `pq_alp_extended.zstd.parquet`: `+78.9%` (`+94.6 KB`)
  - `scipy_test_44k_i32_be.wav`: `+67.7%`, `imgrs_black_white.tga`: `+46.4%`, `elastic_auth.log`: `+39.7%`, `imgrs_cbw8.tga`: `+35.7%`
- **Strongest `holdout-v3` byte regressions (`v7:auto` vs `zstd:3`):**
  - `fastapi_src.tar`: **`+1,720,745 B` (`+11.34%`)** (#1 byte regression across `2.547 GiB`)
  - `typst_x86_64`: `+656 KB` (`+2.80%`), `nushell_x86_64_archive.tar.gz`: `+392 KB` (`+0.34%`), `quickdraw_house.npy`: `+237 KB` (`+0.63%`), `tiktoken_bg.wasm`: `+192 KB` (`+8.79%`), `nga_ianFlooding.gpkg`: `+131 KB`, `duckdb_mvp.wasm`: `+122 KB`
- **Cross-arch CI `holdout-v1` (`b1837e7`, [`phase8/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase8/cross_arch/README.md)):** `v7:auto` ST scored `0/40` joint vs `zstd:3` (`21–24/40` smaller; `-T4` gave `2/40` s+e on 24.04/ARM).
- **Specific fast-mode bottlenecks (`holdout-v3`):** `tables_csv_tsv` (`165/570` vs `650/2,193 MB/s`), `financial_ts` (`65/419` vs `434/1,403 MB/s`), `source_code` (`316/1,047` vs `536/1,562 MB/s`), `multilingual_utf8` (`286/1,102` vs `626/1,736 MB/s`), incompressible CSPRNG `4 MiB` decode (`44.7` vs `71.1 GB/s`, though encode is `22.8` vs `8.2 GB/s`).

## 2. Ultra-Mode Category Dependence, `L9` vs `L10` Anomaly & `> 8 MiB` Coverage

- **Sealed `holdout-v3` (`165` files `<= 8 MiB`):** `v7:l10` beat `br:11` by **`-4.62%`** (`-3.04%` ex-`audio_pcm`, `61/165` sm, `18` j), while **`v7:l8` flips to `+0.26%` (`eq +1.66%`)** and **`v7:ultra` moves to `+0.05%` (`eq -2.45%`)** excluding `audio_pcm` (`151` files).
- **Categories where `v7:ultra` (`<= 8 MiB`) lost on size to `br:11`:** `geojson_gis` **`+13.73%`** (excl. `geojson_gis`, `v7:ultra` drops to **`-5.79%`** @ `397.4 MB/s` dec), `source_code` **`+8.21%`**, `web_css_js_min` **`+7.98%`**, `databases` `+4.24%`, `archives_tar` `+3.12%`, `bin_wasm` `+2.28%`.
- **Specific `L9` (`v7:ultra`) vs `L10` (`v7:l10`) gaps:** `tailwind_2219.min.css` is `99,250 B` (**`+36.3%`** vs `br:11`) at `v7:ultra` vs **`69,521 B` (`-4.5%` smaller than `br:11`!)** at `v7:l10`; `ne_10m_time_zones.geojson` is `937,036 B` (**`+42.6%`**) at `v7:ultra` vs `666,950 B` (`+1.5%`) at `v7:l10`.
- **Ultra ST decode & `> 8 MiB` coverage:** `v7:ultra` ST decode (`233.7 MB/s` on `holdout-v3`; `166.5–170.6 MB/s` on `holdout-v1`) trails `br:11` (`597.2` / `404.5–420.4 MB/s`) and `zstd:22` (`1,881.6` / `1,156.2–1,293.0 MB/s`). `42` `holdout-v3` files `> 8 MiB` (`2.603 GB`, incl. all `ml_tensors` and `numeric_arrays`) ran fast-only.
- **Cross-arch `v7:ultra` encode tradeoff:** `holdout-v1` `v7:ultra` encode shifted from `3.67–4.22 MB/s` (Phase 7) to `2.11–2.32 MB/s` (Phase 8, still `3.09–3.43×` faster than `br:11`) for deeper `BLK_LZRC` density (`-3.65% → -4.25%` vs `br:11`).
- *(Historical `holdout-v2` gaps preserved in [`phase7/holdout_v2/scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md) and [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md).)*

## 3. Streaming, Format & Hardware Gaps

- **Streaming size penalty:** CLI `stdin -> stdout` `--v7` measured `+1.89%` overhead vs file mode after Phase 5 (north-star target: `< 1%` breakthrough, `< 0.1%` moonshot).
- **No independent third-party human replication yet:** `bench_v7.yml` runs on GitHub Actions CI are **project-run CI**, not unrelated human replication.
- **No `cargo-fuzz` / nightly libFuzzer run locally:** `rustup` has stable `1.100.0` only; fuzzing relies on deterministic in-process mutation harnesses (`crates/prism-lzx/tests/v7_adversarial.rs`, `prism-isa` 50k suite).
- **Legacy PZS v3–v6 have no embedded checksums.** Only `PZS\x01` (CRC32) and `PZS\x07` (CRC32C when `HAS_CHECKSUM` is set) verify payload integrity.
- **No `libzstd` version parity across CI OSes:** Ubuntu 22.04 ships `libzstd 1.4.8` (no MT), Ubuntu 24.04 ships `1.5.5`, macOS M5 Max runs `1.6.0`.

## 4. Vault, Security & Ecosystem Gaps

- **Vault encryption at rest:** Not implemented yet. Protect snapshot directories with OS/disk encryption.
- **Vault incremental latency:** Phase 8B.2 (`PVM3+WAL`) measured **`32.7 ms`** for a 1-file edit on a cold CLI run with `F_FULLFSYNC` (`2.0×` vs `git` `64.1 ms`, `4.4×` vs legacy `143.2 ms`), still above the `< 15 ms` / `< 2 ms` target due to APFS `lstat` walk + `F_FULLFSYNC`.
- **Vault competitors:** `restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` are not installed on the primary dev host; only `git gc` and `tar+zstd` have been measured locally so far.
- **Prism Drive:** Pure-Rust temp-fixture prototype (`drive.rs`) and read-only `inspector.rs` only; not yet a mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp remain future work).
- **No independent professional security audit** of `.pzm` cryptography, `prism-lzx` `unsafe` hot loops, or `prism-ffi` C ABI.
- **Ecosystem adoption:** `prism-ffi` v7 C ABI (`PRISM_V7_ABI_VERSION=1`) and `bindings/{c,python,go,lzbench,wasm}` now exist, with no stable `1.0` wire freeze for `PZS\x07` yet.
