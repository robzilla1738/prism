# Known Limitations

Honest inventory of current Prism gaps as of `42b1bf8` (post-Phase 7.2). Every item links to measured evidence rather than speculation.

## 1. General-Purpose Speed vs `zstd-3` (Primary Barrier to Level 2)

- **Sealed `holdout-v2` (`bcc4d33`, [`scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md)):** `v7:auto` beat `zstd:3` in aggregate bytes (`-1.04%`, `807.01 MB` vs `815.47 MB` on 123 passing files) and on `53/124` individual sizes, **but scored `0/124` strict joint wins** (`10/124` size+enc). Aggregate throughput trailed `zstd:3` (`620.85 / 1,671.53 MB/s` vs `714.57 / 2,487.73 MB/s`).
- **Cross-arch CI `holdout-v1` (`f188785`, [`cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase7/cross_arch/README.md)):** `v7:auto` ST scored `0/40` joint vs `zstd:3` on Intel Xeon 8573C, AMD EPYC 9V74, and ARM Neoverse-N2 (`19–22/40` smaller, `0/40` size+enc; `-T4` gave `2/40` size+enc on AMD/ARM).
- **Specific fast-mode bottlenecks (`holdout-v2`):**
  - `audio_pcm` decode: `690.2` vs `1,552.2 MB/s`
  - `raster_raw` decode: `447.6` vs `1,900.8 MB/s`
  - `tables_csv_tsv`: `149.8 / 464.4` vs `390.6 / 1,582.6 MB/s`
  - `logs_jsonl` encode: `185.7` vs `986.6 MB/s`
  - `large_mixed`: `+3.2%` larger than `zstd:3`
  - Incompressible CSPRNG (`4 MiB`): `v7:auto` decode `42.2 GB/s` vs `zstd:3` `68.1 GB/s` (though encode is `18.3` vs `8.2 GB/s`).

## 2. Ultra-Mode Category Dependence & Web/Text Gaps

- On `holdout-v2` (`99` files `<= 8 MiB`), `v7:ultra` beat `brotli-11` by `-3.09%` in aggregate bytes (`43.00` vs `44.37 MB`, `5.56×` faster encode), **but won only `36/99` individual sizes and `15/99` strict joint wins** (`v7:l8`: `21/99` size, `15/99` joint). **Excluding `audio_pcm` (`91` files), `v7:l8` flips from `-1.97%` to `+0.82%` (eq-cat `+1.54%`, `13/91` smaller, `7/91` joint)** and `v7:ultra` narrows to `-0.63%` (eq-cat `-0.45%`, `28/91` smaller, `7/91` joint; excluding `tables_csv_tsv` flips `v7:ultra` eq-cat to `+0.89%`) — see [`frontier_baseline.md`](../lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md).
- Categories where `v7:ultra` (`<= 8 MiB`) **lost on size to `brotli-11`**: `logs_jsonl` (`+10.9%`), `web_html` (`+8.6%`), `bin_wasm` (`+8.1%`), `web_css_js_min` (`+6.9%`), `web_json` (`+4.5%`), `docs_compressed` (`+3.9%`), non-Latin `multilingual_utf8` (`+2.4%`, though `7/8` beat `zstd:22`), `source_code` (`+1.2%`), `numeric_arrays` (`+1.2%`).
- `v7:ultra` ST decode (`307.1 MB/s` on `holdout-v2`; `129.2–162.7 MB/s` on `holdout-v1` across Intel/AMD/ARM) trails `brotli-11` (`413.1` / `300.5–406.2 MB/s`) and `zstd-22` (`1,662.9` / `1,052.2–1,254.8 MB/s`).
- `v7:ultra` `holdout-v2` coverage only includes files `<= 8 MiB` (`99/124`); the 25 files `> 8 MiB` (`1.281 GB`) ran fast-only.

## 3. Streaming, Format & Hardware Gaps

- **Streaming size penalty:** CLI `stdin -> stdout` `--v7` measured `+1.89%` overhead vs file mode after Phase 5 (north-star target: `< 1%` breakthrough, `< 0.1%` moonshot).
- **No independent third-party human replication yet:** `bench_v7.yml` runs on GitHub Actions CI are **project-run CI**, not unrelated human replication.
- **No `cargo-fuzz` / nightly libFuzzer run locally:** `rustup` has stable `1.100.0` only; fuzzing relies on deterministic in-process mutation harnesses (`crates/prism-lzx/tests/v7_adversarial.rs`, `prism-isa` 50k suite).
- **Legacy PZS v3–v6 have no embedded checksums.** Only `PZS\x01` (CRC32) and `PZS\x07` (CRC32C when `HAS_CHECKSUM` is set) verify payload integrity.
- **No `libzstd` version parity across CI OSes:** Ubuntu 22.04 ships `libzstd 1.4.8` (no MT), Ubuntu 24.04 ships `1.5.5`, macOS M5 Max runs `1.6.0`.

## 4. Vault, Security & Ecosystem Gaps

- **Vault encryption at rest:** Not implemented yet. Protect snapshot directories with OS/disk encryption.
- **Vault incremental latency:** Phase 7 measured `91.4 ms` for a 1-file edit on a 526-file tree (Phase 8 targets `< 15 ms` / `< 2 ms`).
- **Vault competitors:** `restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` are not installed on the primary dev host; only `git gc` and `tar+zstd` have been measured locally so far.
- **Prism Drive:** Not yet a mounted OS kernel filesystem (macOS FileProvider / FUSE-T, Linux FUSE3, Windows ProjFS/WinFsp remain architectural/prototype work).
- **No independent professional security audit** of `.pzm` cryptography, `prism-lzx` `unsafe` hot loops, or `prism-ffi` C ABI.
- **Ecosystem adoption:** C ABI (`prism-ffi`), Python/Go bindings, and `lzbench` adapter are Phase 8 targets; no stable `1.0` wire freeze for `PZS\x07` yet.
