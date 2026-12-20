# Competitive Analysis & Baseline Matrix

Prism compares against native, optimized builds of established compressors on identical inputs, identical thread counts, and charged framing/checksums. Library-vs-library benchmarks (`inmem_bench`) and CLI-vs-CLI benchmarks (`bench_v7.py`) are always kept separate.

## Installed Baseline Versions

| Environment | `zstd` / `libzstd` | `brotli` / `libbrotlienc` | `lz4` / `liblz4` | `xz` / `liblzma` | Notes |
| --- | --- | --- | --- | --- | --- |
| Apple M5 Max (`arm64`, macOS `27.2.1`) | `1.6.0` / `1.6.0` | `1.2.1` / `1.2.1` | `1.11.1` / `1.11.1` | `5.8.5` / `5.8.5` | Also Apple `gzip 487.40.2`, `bzip2 1.0.8`; missing `restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` *(Phase 8 host audit pending from `baseline-bench`)* |
| GitHub CI `ubuntu-22.04` (`x86_64`, Intel Xeon 8573C) | `cli 1.6.0` / `lib 1.4.8` | `lib 1.0.9` | `lib 1.9.3` | `lib 5.2.5` | `libzstd 1.4.8` lacks MT (`status=skipped_no_mt` on `-T4`) |
| GitHub CI `ubuntu-24.04` (`x86_64`, AMD EPYC 9V74) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |
| GitHub CI `ubuntu-24.04-arm` (`aarch64`, Neoverse-N2) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |

## Why Each Competitor Wins Where It Does (`holdout-v2`, `bcc4d33`)

- **`zstd-3` (wlog 21):** Still beats `v7:auto` on strict joint wins (`0/124` unseen on `holdout-v2`) via consistently fast single-pass FSE/Huff encoding (`714.6` vs `620.9 MB/s`), faster branchless decode (`2,487.7` vs `1,671.5 MB/s`), and faster raw incompressible memcpy decode (`68.1` vs `42.2 GB/s`). Note `v7:auto` already beats `zstd-3` in aggregate bytes (`-1.04%`), on `53/124` individual sizes, and on `silesia.raw` `-T8` MT decode (`5,748.9` vs `1,780.0 MB/s`, `3.23×`).
- **`brotli-11` (wlog 24):** Beats `v7:ultra` on `logs_jsonl` (`+10.9%`), `web_html` (`+8.6%`), `bin_wasm` (`+8.1%`), `web_css_js_min` (`+6.9%`), `web_json` (`+4.5%`), `docs_compressed` (`+3.9%`), `multilingual_utf8` (`+2.4%`), `source_code` (`+1.2%`), and `numeric_arrays` (`+1.2%`) — largely via static dictionary + context-modeled canonical coding and faster ST decode (`413.1` vs `307.1 MB/s`). Prism refuses hidden/hardcoded web dictionaries; Phase 8 explores self-contained input-learned grammar/phrase coding + UTF-8 planes instead.
- **`zstd-19` / `zstd-22 --ultra` (wlog 23/27):** Decodes `~5×` faster than `v7:ultra` (`1,663` vs `307 MB/s` on `holdout-v2`), while `v7:ultra` beats `zstd-22` by `-9.05%` aggregate bytes (`73/99` smaller, `54/99` size+enc).
- **`brotli-5` (wlog 24):** Beats `v7:auto` on aggregate size (`782.5` vs `807.0 MB` on 123 `holdout-v2` files) at `4.5×` slower encode (`138.1` vs `620.9 MB/s`) and `3.0×` slower decode (`555.2` vs `1,671.5 MB/s`).
- **`lz4-1` (wlog 16):** Fastest uncompressed-speed floor (`1,571.4 / 9,364.1 MB/s` on `holdout-v2`) at `1.45×` ratio vs `v7:auto` `1.69×`.
- **`git gc` / `tar+zstd` (Vault, 15 commits, `51.02 MB` logical):** `prism-vault --ultra` solid `PV7P\x01` packs beat `git gc` (`1,342,938` vs `1,651,139 B`, `-18.7%`) and `tar+zstd -19` (`11,013,272 B`, `8.2×` smaller), while `git gc` retains smaller total metadata overhead when counting uncompressed `stat_cache.bin` (Phase 8 redesigns metadata + similarity delta + crash recovery).

*See [`docs/BENCHMARKS.md`](BENCHMARKS.md) for direct links to raw CSV scorecards. Extended competitors (`lzfse`, `snappy`, `libdeflate`, `ppmd`, `zpaq`, `restic`, `borg`, `kopia`) will be appended after `@baseline-bench`'s Phase 8 host audit.*
