# Competitive Analysis & Baseline Matrix

Prism compares against native, optimized builds of established compressors on identical inputs, identical thread counts, and charged framing/checksums. Library-vs-library benchmarks (`inmem_bench`) and CLI-vs-CLI benchmarks (`bench_v7.py`) are always kept separate.

## Installed Baseline Versions

| Environment | `zstd` / `libzstd` | `brotli` / `libbrotlienc` | `lz4` / `liblz4` | `xz` / `liblzma` | Notes |
| --- | --- | --- | --- | --- | --- |
| Apple M5 Max (`arm64`, macOS `27.2.1`) | `1.6.0` / `1.6.0` | `1.2.1` / `1.2.1` | `1.11.1` / `1.11.1` | `5.8.5` / `5.8.5` | Also Apple `lzfse`, `gzip 487.40.2`, `bzip2 1.0.8`; missing `restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` |
| GitHub CI `ubuntu-22.04` (`x86_64`, Intel Xeon Platinum 8573C in P7/P9, EPYC 9V74 in P8) | `cli 1.6.0` / `lib 1.4.8` | `lib 1.0.9` | `lib 1.9.3` | `lib 5.2.5` | `libzstd 1.4.8` lacks MT (`status=skipped_no_mt` on `-T4`) |
| GitHub CI `ubuntu-24.04` (`x86_64`, Intel Xeon 6975P-C in P9, AMD EPYC 9V74 in P7/P8) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |
| GitHub CI `ubuntu-24.04-arm` (`aarch64`, Neoverse-N2) | `cli 1.6.0` / `lib 1.5.5` | `lib 1.1.0` | `lib 1.9.4` | `lib 5.4.5` | Full ST & MT parity |

## Why Each Competitor Wins Where It Does (`holdout-v4`, `8928447`, `227` files / `4.187 GiB`)

- **`zstd-3` (wlog 21):** On sealed `holdout-v4`, `v7:auto` beat `zstd-3` on **all 3 aggregate axes** (`-12.30%`, eq `-4.92%`, `1,042.45 > 733.97 MB/s` enc `+42.0%`, `2,029.34 > 1,748.50 MB/s` dec `+16.1%`, `96/227` sm, `12/227` j — `9/10` unseen HF `safetensors`!). Excluding `ml_tensors` (`217` files), `zstd-3` still encodes/decodes faster (`818.52 / 2,728.04` vs `668.79 / 2,347.29 MB/s`), wins raw CSPRNG decode (`66.2` vs `40.2 GB/s`), and avoids Prism's raw-bailout regression on `difft_x64_archive.tar.gz` (`+670 KB`).
- **`lzfse:1` (Apple native):** On sealed `holdout-v4`, `v7:auto` beats `lzfse:1` across all 3 axes: **`-13.33%` (eq `-7.65%`), `5.63×` encode, `1.64×` decode, `47/227` strict joint wins** (`4 MiB` CSPRNG: `lzfse:1` expands `+41,595 B` vs `v7:auto` `+18 B`).
- **`zlib:6` (`<= 4 MiB` subset, `188` files):** `v7:auto` saves `-3.17%` (eq `-4.53%`) at **`7.97×` faster encode** (`473.85` vs `59.46 MB/s`) and `+57.3%` faster decode (`1,748.26` vs `1,111.35 MB/s`, `27/188` j).
- **`brotli-11` (wlog 24):** On `holdout-v4` (`194` `<= 8 MiB`), `v7:l8` decodes **`+46.6%` faster (`669.50 > 456.54 MB/s`)** at `3.36×` encode (`+1.92%` size); `v7:ultra` beats `br:11` aggregate (`-0.53%`, `3.07×` enc) and `v7:l10` (`-0.65%`, eq `-0.52%`), though both flip slightly positive excluding `audio_pcm` (`+0.30%` / `+0.17%`). `br:11` wins `databases +12.22%`, `source_code +10.84%`, `numeric_arrays +8.81%`, `prose +6.86%`, `logs_jsonl +5.97%`, and `v7:ultra` ST decode (`456.54` vs `190.28 MB/s`).
- **`zstd-19` / `zstd-22 --ultra` (wlog 23/27):** Decode `~8.6–8.8×` faster than `v7:ultra` on `holdout-v4` (`1,671.1` / `1,637.0` vs `190.3 MB/s`), while `v7:ultra` beats `zstd-22` by **`-5.34%` (`107/194` sm)** and `zstd-19` by **`-5.33%` (`108/194` sm)**.
- **`lz4-1` (wlog 16):** Fastest speed floor (`2,446.3 / 15,539.1 MB/s` on `holdout-v4`) while `v7:auto` saves **`-29.42%`** bytes (`214/227` smaller).
- **`git gc` / `tar+zstd` (Vault, 15 commits, `83.8 MB` logical, Phase 9B.2):** `prism-vault --ultra` (`PVM3+WAL`) hits **`2,488,551 B` total physical (`-16.5%` vs total `.git/` `2,982,003 B`, `-24.8%` packs)**; `--v7 PVAE` RFC 8439 encrypted overhead **`+0.047%` (`+1,413 B`)**; `restore = 353.8 ms` (`9.2×` vs `tar+zstd -3`, `15/15` verified).

*See [`docs/BENCHMARKS.md`](BENCHMARKS.md) and [`holdout_v4/scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md). (`restic`, `borg`, `kopia`, `7z`, `zpaq`, `flac`, `wavpack` remain uninstalled on the primary dev host.)*
