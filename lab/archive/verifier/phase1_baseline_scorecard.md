# Phase 1 Locked Starter Trio Baseline Scorecard

- **Date (UTC):** `2026-12-21T15:35:14Z`
- **Lock Owner:** `arch-verifier` (`BENCHMARK LOCK` held exclusively throughout run)
- **Git HEAD:** `7449e62` (`prism 1.1.0`, `target/release/prism`)
- **Host:** Apple M5 Max, 18 cores, 128 GiB RAM, free disk start `177.38 GiB`
- **Host Load Notice:** start `loadavg1=4.788`, end `loadavg1=30.139` — **CONTENDED (`loadavg1 > 4.0` flagged transparently; byte counts are deterministic, wall times may reflect background host load!)**
- **Offline / Zero Weights:** `HF_HUB_OFFLINE=1` enforced on every run.
- **Independent Verification:** Every single archive restored in a fresh subprocess and checked strictly against frozen manifests in `lab/archive/verifier/manifests/`.

## ordinary_folder (`25,028,232 B`, `59` file(s), `sha256:e8a395b66392`)

- **Best `prism pack`:** `prism-pack-dense` = **`5,398,100 B`** (21.57%)
- **Best tuned solid `7zz`:** `7zz-solid-256m-extsort-fb273` = `4,871,435 B` (19.46%) → `prism pack` delta: **`+10.81%`**
- **Best single rival:** `zpaq-m5` = `4,074,816 B` (16.28%) → `prism pack` delta: **`+32.47%`**
- **Best composite/precomp rival:** `composite-flac+7zz-256m-fb273` = **`4,752,125 B`** (18.99%) → `prism pack` delta: **`+13.59%`**
- **Internal `PZS v7` control:** `ctrl-prism-tar+compress-v7-l22` = `5,162,005 B` (20.62%) → vs `prism pack`: **`-4.37%`**

| Rival | Tier | Bytes | Ratio % | Enc s | Dec s | Rnd s | Enc RSS MiB | Dec RSS MiB | Scratch B | Load1 | Exact? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `zip` | practical | 6,856,164 | 27.39% | 1.25 | 0.14 | 0.010 | 2.0 | 2.4 | 0 | 4.6* | PASS |
| `zip-9` | practical | 6,777,470 | 27.08% | 0.85 | 0.13 | 0.010 | 1.9 | 2.4 | 0 | 4.6* | PASS |
| `7zz-ms-off` | practical | 4,951,842 | 19.79% | 1.80 | 0.15 | 0.015 | 47.5 | 13.7 | 0 | 5.4* | PASS |
| `7zz-solid-64m` | practical | 4,902,240 | 19.59% | 2.14 | 0.15 | 0.082 | 269.8 | 30.9 | 0 | 5.4* | PASS |
| `7zz-solid-64m-extsort` | practical | 4,902,213 | 19.59% | 1.96 | 0.14 | 0.025 | 269.8 | 30.9 | 0 | 5.1* | PASS |
| `7zz-solid-256m` | overnight | 4,902,240 | 19.59% | 2.06 | 0.15 | 0.085 | 269.8 | 30.9 | 0 | 4.9* | PASS |
| `7zz-solid-256m-extsort` | overnight | 4,902,213 | 19.59% | 1.91 | 0.15 | 0.027 | 269.8 | 30.9 | 0 | 4.9* | PASS |
| `tar+7zz-256m-name` | overnight | 5,256,321 | 21.00% | 2.08 | 0.14 | - | 288.5 | 32.9 | 25,077,760 | 4.6* | PASS |
| `tar+7zz-256m-extsort` | overnight | 5,258,608 | 21.01% | 2.06 | 0.14 | - | 288.4 | 32.9 | 25,077,760 | 5.1* | PASS |
| `tar+7zz-256m-sizesort` | overnight | 5,267,649 | 21.05% | 2.94 | 0.15 | - | 288.4 | 33.0 | 25,077,760 | 5.1* | PASS |
| `tar+7zz-256m-mimesort` | overnight | 5,258,245 | 21.01% | 2.33 | 0.16 | - | 288.5 | 33.0 | 25,077,760 | 5.2* | PASS |
| `tar+xz-6` | practical | 5,266,092 | 21.04% | 3.19 | 0.20 | - | 124.2 | 39.1 | 25,077,760 | 5.0* | PASS |
| `tar+xz-9e` | overnight | 5,238,660 | 20.93% | 4.40 | 0.21 | - | 310.9 | 55.0 | 25,077,760 | 5.0* | PASS |
| `tar+xz-9e-extsort` | overnight | 5,242,848 | 20.95% | 4.45 | 0.19 | - | 310.9 | 55.0 | 25,077,760 | 5.0* | PASS |
| `tar+zstd-19` | practical | 5,673,993 | 22.67% | 3.45 | 0.03 | - | 114.5 | 13.9 | 25,077,760 | 5.0* | PASS |
| `tar+zstd-ultra22-long31` | overnight | 5,670,240 | 22.66% | 4.37 | 0.03 | - | 435.4 | 29.5 | 25,077,760 | 4.9* | PASS |
| `tar+brotli-11` | overnight | 5,164,440 | 20.63% | 24.41 | 0.06 | - | 314.7 | 22.6 | 25,077,760 | 4.3* | PASS |
| `tar+bzip2-9` | practical | 5,533,531 | 22.11% | 1.11 | 0.43 | - | 7.5 | 4.7 | 25,077,760 | 4.4* | PASS |
| `tar+lz4-9` | practical | 7,949,157 | 31.76% | 0.15 | 0.02 | - | 43.6 | 23.0 | 25,077,760 | 4.4* | PASS |
| `lrzip-z` | overnight | 4,720,764 | 18.86% | 5.95 | 6.73 | - | 565.4 | 273.8 | 25,077,760 | 4.3* | PASS |
| `zpaq-m5` | overnight | 4,074,816 | 16.28% | 37.00 | 38.11 | - | 489.7 | 485.0 | 0 | 6.2* | PASS |
| `dwarfs-l9` | practical | 5,272,419 | 21.07% | 4.89 | 0.37 | - | 338.4 | 55.9 | 0 | 6.1* | PASS |
| `borg-zstd22` | practical | 5,782,117 | 23.10% | 7.12 | 0.47 | - | 199.5 | 84.3 | 0 | 7.9* | PASS |
| `restic-max` | practical | 6,353,451 | 25.39% | 0.89 | 0.82 | - | 768.3 | 65.9 | 0 | 8.6* | PASS |
| `flac+7zz-256m` | overnight | 4,782,224 | 19.11% | 4.88 | 0.26 | - | 281.7 | 31.9 | 24,297,472 | 10.0* | PASS |
| `7zz-solid-256m-extsort-fb273` | overnight | 4,871,435 | 19.46% | 5.17 | 0.22 | 0.029 | 270.4 | 33.0 | 0 | 10.8* | PASS |
| `composite-flac+7zz-256m-fb273` | composite_rival | 4,752,125 | 18.99% | 6.12 | 0.28 | - | 281.7 | 31.9 | 24,297,472 | 11.1* | PASS |
| `prism-pack-fast` | practical | 6,994,857 | 27.95% | 0.36 | 4.73 | 0.072 | 117.3 | 49.8 | 0 | 13.0* | PASS |
| `prism-pack-seekable` | practical | 5,871,976 | 23.46% | 3.21 | 5.35 | 0.031 | 129.2 | 25.9 | 0 | 24.9* | PASS |
| `prism-pack-balanced` | practical | 5,664,292 | 22.63% | 1.89 | 5.35 | 0.017 | 279.4 | 48.7 | 0 | 26.1* | PASS |
| `prism-pack-dense` | overnight | 5,398,100 | 21.57% | 8.08 | 6.30 | 0.014 | 399.1 | 47.9 | 0 | 42.9* | PASS |
| `ctrl-prism-tar+compress-ultra` | engineering_control | 5,168,045 | 20.65% | 8.42 | 0.26 | - | 147.8 | 68.8 | 25,077,760 | 97.3* | PASS |
| `ctrl-prism-tar+compress-v7-l22` | engineering_control | 5,162,005 | 20.62% | 9.11 | 0.36 | - | 145.5 | 69.1 | 25,077,760 | 89.9* | PASS |

## hard_single_file (`2,490,992 B`, `1` file(s), `sha256:0350f2e7910c`)

- **Best `prism pack`:** `prism-pack-dense` = **`2,039,455 B`** (81.87%)
- **Best tuned solid `7zz`:** `7zz-solid-256m-extsort-fb273` = `2,003,309 B` (80.42%) → `prism pack` delta: **`+1.80%`**
- **Best single rival:** `zpaq-m5` = `1,881,289 B` (75.52%) → `prism pack` delta: **`+8.41%`**
- **Internal `PZS v7` control:** `ctrl-prism-compress-v7-l3` = `1,941,411 B` (77.94%) → vs `prism pack`: **`-4.81%`**

| Rival | Tier | Bytes | Ratio % | Enc s | Dec s | Rnd s | Enc RSS MiB | Dec RSS MiB | Scratch B | Load1 | Exact? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `zip` | practical | 2,074,460 | 83.28% | 0.10 | 0.05 | - | 1.8 | 2.3 | 0 | 89.9* | PASS |
| `zip-9` | practical | 2,073,436 | 83.24% | 0.12 | 0.04 | - | 1.7 | 2.3 | 0 | 89.9* | PASS |
| `7zz-ms-off` | practical | 2,004,161 | 80.46% | 0.16 | 0.09 | - | 38.6 | 8.1 | 0 | 89.9* | PASS |
| `7zz-solid-64m` | practical | 2,004,161 | 80.46% | 0.14 | 0.07 | - | 38.6 | 8.1 | 0 | 89.9* | PASS |
| `7zz-solid-256m` | overnight | 2,004,161 | 80.46% | 0.13 | 0.05 | - | 38.7 | 8.1 | 0 | 89.9* | PASS |
| `tar+xz-6` | practical | 2,008,220 | 80.62% | 0.28 | 0.09 | - | 44.3 | 8.9 | 0 | 83.3* | PASS |
| `tar+xz-9e` | overnight | 2,000,184 | 80.30% | 0.38 | 0.09 | - | 92.3 | 8.9 | 0 | 83.3* | PASS |
| `tar+zstd-19` | practical | 2,060,524 | 82.72% | 0.23 | 0.08 | - | 57.2 | 7.7 | 0 | 83.3* | PASS |
| `tar+zstd-ultra22-long31` | overnight | 2,060,310 | 82.71% | 0.17 | 0.02 | - | 75.3 | 7.7 | 0 | 83.3* | PASS |
| `tar+brotli-11` | overnight | 2,016,884 | 80.97% | 4.67 | 0.04 | - | 54.6 | 6.9 | 0 | 76.9* | PASS |
| `tar+bzip2-9` | practical | 2,124,079 | 85.27% | 0.30 | 0.17 | - | 7.5 | 4.7 | 0 | 76.9* | PASS |
| `tar+lz4-9` | practical | 2,195,925 | 88.15% | 0.08 | 0.02 | - | 6.8 | 6.8 | 0 | 76.9* | PASS |
| `lrzip-z` | overnight | 2,034,301 | 81.67% | 2.88 | 3.00 | - | 316.8 | 117.8 | 0 | 73.3* | PASS |
| `zpaq-m5` | overnight | 1,881,289 | 75.52% | 7.12 | 6.97 | - | 137.4 | 137.1 | 0 | 64.3* | PASS |
| `dwarfs-l9` | practical | 2,009,622 | 80.68% | 0.50 | 0.14 | - | 104.3 | 12.8 | 0 | 64.3* | PASS |
| `borg-zstd22` | practical | 2,104,362 | 84.48% | 0.55 | 0.24 | - | 140.9 | 80.4 | 0 | 61.9* | PASS |
| `restic-max` | practical | 2,185,141 | 87.72% | 1.10 | 0.96 | - | 282.6 | 65.9 | 0 | 67.3* | PASS |
| `7zz-solid-256m-extsort-fb273` | overnight | 2,003,309 | 80.42% | 0.20 | 0.07 | - | 38.6 | 8.1 | 0 | 67.3* | PASS |
| `prism-pack-fast` | practical | 2,080,690 | 83.53% | 0.13 | 0.06 | - | 21.9 | 14.2 | 0 | 67.3* | PASS |
| `prism-pack-seekable` | practical | 2,046,387 | 82.15% | 0.10 | 0.03 | - | 68.4 | 14.2 | 0 | 67.3* | PASS |
| `prism-pack-balanced` | practical | 2,048,232 | 82.23% | 1.02 | 0.03 | - | 63.3 | 14.0 | 0 | 67.3* | PASS |
| `prism-pack-dense` | overnight | 2,039,455 | 81.87% | 1.67 | 0.04 | - | 83.3 | 16.2 | 0 | 67.3* | PASS |
| `ctrl-prism-compress-v7-l3` | engineering_control | 1,941,411 | 77.94% | 0.01 | 0.02 | - | 10.6 | 12.8 | 0 | 64.9* | PASS |
| `ctrl-prism-compress-ultra` | engineering_control | 1,941,411 | 77.94% | 0.01 | 0.02 | - | 10.6 | 12.8 | 0 | 64.9* | PASS |

## already_compressed (`26,794,249 B`, `30` file(s), `sha256:5e313122c81c`)

- **Best `prism pack`:** `prism-pack-dense` = **`23,360,861 B`** (87.19%)
- **Best tuned solid `7zz`:** `7zz-solid-256m-extsort-fb273` = `25,023,207 B` (93.39%) → `prism pack` delta: **`-6.64%`**
- **Best single rival:** `zpaq-m5` = `24,928,620 B` (93.04%) → `prism pack` delta: **`-6.29%`**
- **Best composite/precomp rival:** `composite-precomp+cjxl+7zz-256m-fb273` = **`19,739,064 B`** (73.67%) → `prism pack` delta: **`+18.35%`**

| Rival | Tier | Bytes | Ratio % | Enc s | Dec s | Rnd s | Enc RSS MiB | Dec RSS MiB | Scratch B | Load1 | Exact? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `zip` | practical | 25,386,037 | 94.74% | 0.72 | 0.18 | 0.016 | 1.9 | 2.4 | 0 | 64.9* | PASS |
| `zip-9` | practical | 25,270,489 | 94.31% | 0.60 | 0.19 | 0.017 | 1.9 | 2.4 | 0 | 64.9* | PASS |
| `7zz-ms-off` | practical | 25,080,623 | 93.60% | 1.05 | 0.22 | 0.019 | 69.9 | 19.8 | 0 | 64.9* | PASS |
| `7zz-solid-64m` | practical | 25,024,981 | 93.40% | 1.00 | 0.27 | 0.115 | 303.7 | 55.0 | 0 | 61.7* | PASS |
| `7zz-solid-64m-extsort` | practical | 25,025,833 | 93.40% | 0.88 | 0.22 | 0.224 | 303.8 | 54.9 | 0 | 61.7* | PASS |
| `7zz-solid-256m` | overnight | 25,024,981 | 93.40% | 0.84 | 0.20 | 0.090 | 303.8 | 54.9 | 0 | 61.7* | PASS |
| `7zz-solid-256m-extsort` | overnight | 25,025,833 | 93.40% | 0.85 | 0.21 | 0.188 | 303.7 | 54.9 | 0 | 58.3* | PASS |
| `tar+7zz-256m-extsort` | overnight | 25,028,195 | 93.41% | 0.84 | 0.21 | - | 303.5 | 54.7 | 26,828,800 | 58.3* | PASS |
| `tar+7zz-256m-mimesort` | overnight | 25,029,614 | 93.41% | 0.82 | 0.23 | - | 303.5 | 54.7 | 26,828,800 | 58.3* | PASS |
| `tar+xz-6` | practical | 25,038,984 | 93.45% | 3.54 | 0.30 | - | 175.7 | 61.4 | 26,828,800 | 55.3* | PASS |
| `tar+xz-9e` | overnight | 25,039,144 | 93.45% | 2.93 | 0.31 | - | 346.5 | 77.2 | 26,828,800 | 57.2* | PASS |
| `tar+xz-9e-extsort` | overnight | 25,038,908 | 93.45% | 2.83 | 0.31 | - | 346.5 | 77.2 | 26,828,800 | 59.0* | PASS |
| `tar+zstd-19` | practical | 25,037,245 | 93.44% | 2.11 | 0.02 | - | 134.6 | 14.4 | 26,828,800 | 59.0* | PASS |
| `tar+zstd-ultra22-long31` | overnight | 25,037,200 | 93.44% | 1.83 | 0.02 | - | 454.7 | 31.6 | 26,828,800 | 57.9* | PASS |
| `tar+brotli-11` | overnight | 24,998,014 | 93.30% | 47.20 | 0.10 | - | 218.3 | 28.7 | 26,828,800 | 40.8* | PASS |
| `tar+bzip2-9` | practical | 25,507,019 | 95.20% | 1.72 | 0.89 | - | 7.5 | 4.7 | 26,828,800 | 38.1* | PASS |
| `tar+lz4-9` | practical | 25,357,325 | 94.64% | 0.08 | 0.03 | - | 59.9 | 38.1 | 26,828,800 | 38.1* | PASS |
| `lrzip-z` | overnight | 25,743,542 | 96.08% | 0.45 | 0.04 | - | 308.9 | 52.4 | 26,828,800 | 38.1* | PASS |
| `zpaq-m5` | overnight | 24,928,620 | 93.04% | 75.63 | 84.24 | - | 512.8 | 487.5 | 0 | 26.7* | PASS |
| `dwarfs-l9` | practical | 25,036,586 | 93.44% | 3.63 | 0.47 | - | 370.0 | 81.1 | 0 | 25.6* | PASS |
| `borg-zstd22` | practical | 25,142,106 | 93.83% | 1.47 | 0.35 | - | 200.7 | 95.2 | 0 | 24.5* | PASS |
| `restic-max` | practical | 25,230,192 | 94.16% | 1.01 | 0.76 | - | 820.1 | 73.4 | 0 | 24.3* | PASS |
| `precomp+7zz-256m` | overnight | 19,848,949 | 74.08% | 22.39 | 6.11 | - | 2397.0 | 260.9 | 264,720,384 | 20.5* | PASS |
| `preflate-rs+7zz-256m` | overnight | 25,013,169 | 93.35% | 6.71 | 2.85 | - | 291.4 | 189.0 | 25,423,872 | 19.3* | PASS |
| `preflate-rs-zstd22` | overnight | 21,333,332 | 79.62% | 35.59 | 2.34 | - | 1033.0 | 317.7 | 21,413,888 | 18.5* | PASS |
| `cjxl+7zz-256m` | overnight | 24,793,939 | 92.53% | 1.11 | 0.34 | - | 301.7 | 54.5 | 26,619,904 | 17.7* | PASS |
| `7zz-solid-256m-extsort-fb273` | overnight | 25,023,207 | 93.39% | 0.84 | 0.22 | 0.204 | 303.7 | 54.9 | 0 | 17.7* | PASS |
| `composite-precomp+cjxl+7zz-256m-fb273` | composite_rival | 19,739,064 | 73.67% | 26.00 | 5.49 | - | 2397.0 | 260.8 | 264,273,920 | 15.6* | PASS |
| `prism-pack-fast` | practical | 25,891,097 | 96.63% | 4.12 | 0.91 | 0.079 | 634.2 | 212.1 | 0 | 15.6* | PASS |
| `prism-pack-seekable` | practical | 25,438,575 | 94.94% | 0.36 | 0.21 | 0.013 | 95.2 | 21.4 | 0 | 15.6* | PASS |
| `prism-pack-balanced` | practical | 24,180,389 | 90.24% | 16.90 | 2.00 | 0.124 | 843.0 | 382.9 | 0 | 14.0* | PASS |
| `prism-pack-dense` | overnight | 23,360,861 | 87.19% | 58.94 | 2.65 | 0.108 | 995.8 | 385.5 | 0 | 30.3* | PASS |
| `ctrl-prism-tar+compress-ultra` |  | ERROR | n/a | - | - | - | - | - | 0 | 30.1* | FAIL(ERROR) |

## Footnotes & Unavailable Rivals

- `*` next to `Load1` denotes `loadavg1 > 4.0` (contended host; byte counts are unaffected, timings are upper-bound observations).
- **`OPEN_UNAVAILABLE` rivals (never scored as Prism wins):** `rar` (proprietary), `freearc` (no native arm64 macOS port), `lepton_standalone` (covered via `preflate-rs` / `lepton_jpeg 0.5.9` + `cjxl --lossless_jpeg=1`), `nncp_ts_zip` (zero-model-weight Phase 1 scope), `xtool` (Windows/Delphi).
- **Extreme research tier (`cmix-v21`, `paq8px-l8`):** Deferred from Phase 1 locked baseline loop due to ~10–25 min single-thread runtime / ~32 GiB RSS on `cmix`; `paq8px-l5` run only where within budget.
- **`preflate-rs-zstd22` vs `preflate-rs+7zz-256m`:** `preflate-wrap` compresses preflated containers internally with Zstd (`zstd=22` vs `zstd=1`). Thus `preflate-rs+7zz-256m` (`25,013,169 B`) suffers double-compression of `zstd=1` output by `7zz`, while `preflate-rs-zstd22` (`21,333,332 B`) uses `zstd=22` inside preflate and `7zz -mx=0` outside. For maximum single-stream deflate peeling + solid LZMA2, `precomp+7zz-256m` (`19,848,949 B`) and `composite-precomp+cjxl+7zz-256m-fb273` (`19,739,064 B`) are the true strong controls.
- **Verification Tally (`89/90` PASS):** `ordinary_folder` **`33/33` PASS**, `hard_single_file` **`24/24` PASS**, `already_compressed` **`32/33` PASS**. Single failure (100% reproducible Prism `dense` codec bug, NOT verifier error): on ext-sorted `already_compressed` tar (`26,828,800 B`), `prism compress --ultra` exits `0` (`25,088,457 B`), then **`prism decompress` fails `rc=1: error: decompress failed: dense sequence out of bounds`**! (Reported to authors; zero `crates/` edits by verifier.)
- **Key Baseline Takeaways:**
  - `ordinary_folder`: `prism-pack-dense` (`5.40 MB`) loses to **`zpaq-m5` (`4.07 MB`, Prism `+32.47%`)**, `lrzip-z` (`4.72 MB`), `composite-flac+7zz-256m-fb273` (`4.75 MB`, Prism `+13.59%`), `7zz-solid-256m-extsort-fb273` (`4.87 MB`, Prism `+10.81%`), and even `7zz-ms-off` (`4.95 MB`).
  - `hard_single_file`: `prism-pack-dense` (`2.04 MB`) loses to **`zpaq-m5` (`1.88 MB`, Prism `+8.41%`)**, `prism compress --v7` (`1.94 MB`), and `7zz-fb273` (`2.00 MB`, Prism `+1.80%`).
  - `already_compressed`: `prism-pack-dense` (`23.36 MB`) beats all single-tool rivals (`zpaq-m5` `24.93 MB`, `7zz-fb273` `25.02 MB`), yet loses to **`composite-precomp+cjxl+7zz-256m-fb273` (`19.74 MB`, Prism `+18.35%`)**, `precomp+7zz-256m` (`19.85 MB`), and `preflate-rs-zstd22` (`21.33 MB`).
- **`prism pack` metadata scope:** See [mac_fidelity_matrix.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/verifier/mac_fidelity_matrix.md) — Starter Trio contains no xattrs/rforks/ACLs/hardlinks/symlinks/empty dirs (only OS `com.apple.provenance` and non-empty dir mtimes).
