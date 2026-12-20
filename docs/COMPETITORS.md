# Competitive Analysis & Baseline Matrix

Prism compares against native, optimized builds of established compressors on identical inputs, identical thread counts, and charged framing/checksums. Library-vs-library benchmarks (`inmem_bench`) and CLI-vs-CLI benchmarks (`bench_v7.py`) are always kept separate.

## Installed Baseline Versions

| Environment | `zstd` / `libzstd` | `brotli` / `libbrotlienc` | `lz4` / `liblz4` | `xz` / `liblzma` | Notes |
| --- | --- | --- | --- | --- | --- |
| Apple M5 Max (`arm64`, macOS `27.2.1`) | `1.6.0` / `1.6.0` | `1.2.1` / `1.2.1` | `1.11.1` / `1.11.1` | `5.8.5` / `5.8.5` | Also Apple `lzfse`, `gzip 487.40.2`, `bzip2 1.0.8`; missing `restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` |
| GitHub CI `ubuntu-22.04` (`x86_64`, Xeon 8573C in P7 / EPYC 9V74 in P8) | `cli 1.6.0` / `lib 1.4.8` | `lib 1.0.9` | `lib 1.9.3` | `lib 5.2.5` | `libzstd 1.4.8` lacks MT (`status=skipped_no_mt` on `-T4`) |
| GitHub CI `ubuntu-24.04` (`x86_64`, AMD EPYC 9V74) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |
| GitHub CI `ubuntu-24.04-arm` (`aarch64`, Neoverse-N2) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |

## Why Each Competitor Wins Where It Does (`holdout-v3`, `b1837e7`, `207` files / `2.547 GiB`)

- **`zstd-3` (wlog 21):** On sealed `holdout-v3`, `v7:auto` now beats `zstd-3` in aggregate bytes (`-8.81%`), aggregate encode (`592.71 > 589.32 MB/s`), and scores **`16/207` strict joint wins** (up from `0/124` on `holdout-v2`), largely carried by `ml_tensors` (`10/10` `-13.61%`, `6` j), `audio_pcm` (`-41.20%`, `6` j), and `raster_raw` (`-36.45%`, `3` j). Outside `ml_tensors`, `zstd-3` still encodes faster (`566.7` vs `491.3 MB/s`) and wins raw CSPRNG decode (`71.1` vs `44.7 GB/s`), plus avoids Prism's worst regressions (`fastapi_src.tar +11.34%`, `scipy_test_44k_i32_le.wav +346.1%`, `pfm +298.1%`).
- **`lzfse:1` (Apple native):** On sealed `holdout-v3`, `v7:auto` beats `lzfse:1` across the board: **`-9.82%` bytes (eq-cat `-9.82%`), `3.58×` encode (`592.71/165.69`), `+17.3%` decode (`1,704.2/1,453.0`), `37/207` strict joint wins**; on `4 MiB` CSPRNG, `lzfse:1` expands `+41,595 B @ 320.8 / 1,209.1 MB/s` vs `v7:auto` `+18 B @ 22,846.8 / 44,659.7 MB/s`.
- **`brotli-11` (wlog 24):** On `holdout-v3` (`165` `<= 8 MiB`), `v7:l10` beats `br:11` by **`-4.62%` (`-3.04%` ex-`audio_pcm`, `61/165` sm, `18` j)** and `v7:ultra` by `-1.68%` (`-5.79%` ex-`geojson_gis`, `+0.05%` ex-audio). `br:11` still wins `geojson_gis +13.73%`, `source_code +8.21%`, `web_css_js_min +7.98%` (though `v7:l10` beats `br:11` on `tailwind_2219.min.css` by `-4.5%`!), `databases +4.24%`, `archives_tar +3.12%`, `bin_wasm +2.28%`, and ST decode (`597.2` vs `233.7 MB/s`).
- **`zstd-19` / `zstd-22 --ultra` (wlog 23/27):** Decode `~8×` faster than `v7:ultra` on `holdout-v3` (`1,881.6` / `1,910.7` vs `233.7 MB/s`), while `v7:ultra` beats `zstd-22` by **`-6.62%` (`115/165` sm)** and `zstd-19` by **`-6.66%` (`116/165` sm)** (`0` j).
- **`lz4-1` (wlog 16):** Fastest speed floor (`1,636.1 / 8,941.4 MB/s` on `holdout-v3`) while `v7:auto` saves **`-26.92%`** bytes (`197/207` smaller).
- **`git gc` / `tar+zstd` (Vault, 15 commits, `66.40 MB` logical, Phase 8B.2):** `prism-vault --ultra` (`PVM3+WAL`) hits **`1,764,133 B` total physical (`-11.2%` vs total `.git/` `1,985,869 B`, ALL metadata charged; packs `-19.2%`)**; `--v7` `1-file = 32.7 ms` (`2.0×` vs `git` `64.1 ms`), `restore = 275.5 ms` (`9.5×` vs `tar+zstd -3`, `15/15` verified).

*See [`docs/BENCHMARKS.md`](BENCHMARKS.md) and [`holdout_v3/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md) for direct links to raw CSV scorecards. (`restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` remain uninstalled on the primary dev host.)*
