# Phase 10B.1 Clean Uncontended Dev & `dev-retrospective` Scorecard

> **Anti-leakage notice:** `holdout-v1..v4` informed Phase 10 engineering and are **formally reclassified as `dev-retrospective` (development/validation data)** — NEVER cite these numbers as "unseen holdout". Sealed **`holdout-v5`** (`230` real files, `5,758,324,690 B` = `5.363 GiB`, `22` categories, `201` `source_group`s, `95` providers; raw bytes in `target/holdout-v5-data/`) remains **strictly untouched** until `phase10-checkpoint` is committed, tagged, and pushed.

## Environment & Hardware Ceiling

- **Source state:** `eff465108b946a35e0ce065165d552115f86a24a` + Phase 10A working tree (uncommitted; `@verifier` `#365` `54/54` suites, `345` passed, `0` failed, `0` real warnings).
- **Binary:** `target/w-inmem/inmem_bench` (`v7=1 bwt=0 mt=1 opt=[-lz -lbz2 -lcompression]`).
- **Host:** Apple M5 Max (`arm64`, `18` cores, `128 GiB` RAM, macOS `27.2.1`).
- **Load average:** `{ 4.00 6.93 9.02 }` → `{ 5.45 5.21 7.60 }` (`active_rustc_cargo: 0`, before and after).
- **64 MiB DRAM ceiling (`--bw-probe-mb 64`):** `h4` runs ST `memcpy` **`64,357.58–70,674.98 MB/s`**, write `138,309.48–141,754.23 MB/s`; `mt_silesia_t8_mtdec` MT(8) `memcpy` **`108,254.6 MB/s`**, write `215,552.6 MB/s` (`rss_floor ≈ 136.8–137.2 MB`; note brief initial OS jitter `40.9 GB/s` on `fast_tables_prod`).
- **Integrity:** **`0` failures** (`roundtrip_ok=true`) across all suites (`dev 57`, `silesia` ST/MT, `227/227` `h4_devretro` fast, `194/194` `h4_devretro` dense).

## 1. Dev 57 / RW 47 Fast & `silesia.raw` (`P9 8928447 → P10A`)

| Suite / Pair | Files | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / se / sd / j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_all57` `v7:auto` vs `zstd:3` (P9) | 57 | 82,834,884 | 95,830,631 | -13.56% | -36.06% | 549.46 / 651.61 | 2,287.59 / 2,239.36 | 52 / 24 / 31 / 21 |
| **`dev_all57` `v7:auto` vs `zstd:3` (P10)** | 57 | **82,834,703** | 95,830,631 | -13.56% | -36.06% | **557.01** / 648.77 | **2,294.41** / 2,240.80 | 52 / 24 / 31 / 21 |
| `dev_rw47` `v7:auto` vs `zstd:3` (P9) | 47 | 70,378,276 | 75,887,463 | -7.26% | -31.60% | 537.44 / 644.19 | 2,294.18 / 2,253.28 | 43 / 19 / 26 / 17 |
| **`dev_rw47` `v7:auto` vs `zstd:3` (P10)** | 47 | **70,378,095** | 75,887,463 | -7.26% | -31.60% | **545.70** / 641.64 | **2,303.66** / 2,251.93 | 43 / 19 / 26 / 17 |
| **`silesia.raw` ST `v7:auto` vs `zstd:3` (P10)** | 1 | **64,237,301** | 66,123,601 | **-2.85%** | — | **499.57** / 533.47 | **2,466.93** / 1,952.27 | `0.72% / 3.54%` ST BW (RSS `986.6 MB`) |
| **`silesia.raw` `-T8 --mt-dec` (P10)** | 1 | **66,032,534** | 66,209,343 | **-0.27%** | — | 2,741.13 / 2,813.40 | **6,320.42** / 1,889.90 | **`3.34×` dec (`2.53% / 5.84%` MT8 BW)** |

- `silesia.raw` ST baselines (P10): `lzfse:1` `67,627,302 B` @ `173.28 / 2,273.28 MB/s`; `lz4:1` `100,320,469 B` @ `1,042.46 / 6,665.37 MB/s`.

## 2. Reclassified `holdout-v4` (`dev-retrospective` — NOT Unseen!)

### 2A. Fast `227/227` (`4,496,165,914 B`, `22` cats, `0` failures)

| Subset / Pair | Files | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / se / sd / j | p50 / worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P9 `ALL227` vs `zstd:3` | 227 | 2,590,088,183 | 2,953,305,992 | -12.30% | -4.92% | 1,042.45 / 733.97 | 2,029.34 / 1,748.50 | 96 / 15 / 43 / 12 | +0.26% / +167.43% |
| **P10 `ALL227` vs `zstd:3`** | 227 | **2,589,012,181** | 2,953,305,992 | **-12.34%** | **-5.74%** | **1,057.14 > 766.61** | **2,020.80 > 1,799.38** | **106 / 18 / 46 / 14** | **+0.10% / +39.66%** |
| P10 excl. largest (`Qwen2.5-0.5B`) | 226 | 1,930,562,238 | 2,184,337,754 | -11.62% | -5.73% | 973.30 > 684.96 | 2,146.62 > 1,816.54 | 105 / 17 / 46 / 14 | +0.10% / +39.66% |
| P9 excl. `ml_tensors` | 217 | 438,483,830 | 450,609,390 | -2.69% | -4.48% | 668.79 / 818.52 | 2,347.29 / 2,728.04 | 86 / 6 / 34 / 3 | +0.34% / +167.43% |
| **P10 excl. `ml_tensors`** | 217 | **437,417,206** | 450,609,390 | **-2.93%** | **-5.35%** | **739.30** / 861.86 | **2,634.81** / 2,833.90 | **96 / 9 / 38 / 6** | **+0.11% / +39.66%** |
| P10 excl. `audio_pcm` | 210 | 2,586,693,219 | 2,950,591,072 | -12.33% | -5.32% | 1,057.35 > 766.53 | 2,021.08 > 1,799.44 | 99 / 15 / 43 / 12 | +0.07% / +39.66% |
| P10 `ALL227` vs `lzfse:1` | 227 | 2,589,012,181 | 2,988,301,298 | **-13.36%** | **-8.46%** | **1,057.14 / 192.63 (`5.49×`)** | **2,020.80 / 1,432.00 (`1.41×`)** | 146 / 129 / 59 / 52 | **-1.33%** / +19.62% |
| P10 `ALL227` vs `lz4:1` | 227 | 2,589,012,181 | 3,669,768,025 | -29.45% | -33.73% | 1,057.14 / 2,465.27 | 2,020.80 / 13,554.72 | 218 / 1 / 0 / 0 | -31.36% / +8.00% |

#### Targeted Fast File Deltas (`P9 → P10` vs `zstd:3`)

| File | P9 B | P10 B | `zstd:3` B | P10 Δ% | Enc MB/s (`P9 → P10`, `z3`) | Dec MB/s (`P9 → P10`, `z3`) |
|---|---:|---:|---:|---:|---:|---:|
| `difft_x64_archive.tar.gz` | 10,151,814 | **9,515,490** | 9,481,606 | +0.36% | 41,142 → 963.3 (`758.5`) | 44,202 → 3,230.9 (`4,614.3`) |
| `bun_x86_64` | 68,155,207 | 68,154,751 | 70,998,691 | -4.01% | 312.2 → **395.5** (`468.4`) | 1,211.8 → **1,467.5** (`1,550.1`) |
| `biome_x86_64` | 28,085,404 | 28,085,395 | 30,348,818 | -7.46% | 398.4 → **432.9** (`543.9`) | 1,339.5 → **1,543.2** (`1,634.4`) |
| `zellij_x86_64` | 33,080,020 | 33,079,811 | 33,874,733 | -2.35% | 462.1 → **505.8** (`582.4`) | 1,399.8 → **1,771.6** (`1,954.0`) |
| `zellij_arm64` | 29,791,684 | 29,791,518 | 31,736,172 | -6.13% | 459.1 → **506.8** (`574.3`) | 1,765.3 → 1,749.5 (`1,989.0`) |
| `difft_arm64` | 8,670,861 | 8,670,201 | 8,997,289 | -3.64% | 1,072.6 → **1,122.8** (`1,501.3`) | 2,529.0 → **3,665.9** (`3,888.6`) |
| `skimg_astronaut_GRAY_hog_L1.npy` | 2,148,138 | **1,941,411** | 2,076,677 | **-6.51%** | 877.8 → **1,328.0** (`508.3`) | 1,843.4 → 1,818.2 (`1,515.1`) |
| `skimg_astronaut_GRAY_hog_L2-Hys.npy` | 2,135,299 | **1,926,534** | 1,982,276 | **-2.81%** | 848.7 → **1,256.0** (`440.8`) | 1,775.5 → 1,844.4 (`1,441.4`) |
| `oiio_g08.bmp` | 1,818 | **580** | 879 | **-34.02%** | 437.1 → 237.9 (`764.5`) | 1,146.8 → 482.6 (`2,392.3`) |
| `oiio_g08p256.bmp` | 1,818 | **580** | 881 | **-34.17%** | 283.4 → 243.2 (`812.0`) | 1,090.6 → 482.6 (`2,341.5`) |
| `oiio_g08offs.bmp` | 1,918 | **586** | 1,139 | **-48.55%** | 278.0 → 242.8 (`749.6`) | 1,159.1 → 480.5 (`2,183.1`) |
| `oiio_g08os2.bmp` | 1,216 | **546** | 797 | **-31.49%** | 456.9 → 191.4 (`714.1`) | 764.8 → 357.1 (`1,711.6`) |
| `pillow_16_bit_binary.pgm` | 698 | **237** | 261 | **-9.20%** | 405.0 → 318.1 (`1,357.2`) | 456.8 → 452.5 (`3,321.8`) |
| `tt_nhl_rosters.csv` | 713,219 | 713,219 | 774,480 | -7.91% | 163.3 → **210.9** (`1,382.2`) | 571.3 → **611.0** (`3,623.3`) |
| `tt_polling_places.csv` | 6,061,221 | 6,061,128 | 6,420,570 | -5.60% | 1,060.7 → **1,109.0** (`1,338.9`) | 4,182.1 → **4,415.1** (`4,009.3`) |
| `hf_qwen25_05b.safetensors` | 658,449,943 | 658,449,943 | 768,968,238 | -14.37% | 1,437.0 → **1,522.9** (`1,329.0`) | 1,782.4 → 1,672.7 (`1,741.0`) |

- Category highlights (`P9 → P10` vs `z3`): `numeric_arrays` **`+5.52% → -4.70%` (`2/2` j)**; `raster_raw` **`-22.53% → -24.88%` (`7 → 12` sm)**; `logs_jsonl` **`+4.90% → +2.29%`**; `source_code` **`+4.00% → +1.65%`**; `incompressible` **`+0.60% → +0.15%`**; `ml_tensors` `-14.03%` (`10/10` sm, `8/10` j — `hf_qwen25_05b` 1r+0w dec jittered `1,782.4 → 1,672.7` vs `z3 1,741.0`).

### 2B. Dense `<= 8 MiB` (`194/194`, `85,098,872 B`, `20` cats, `0` failures)

| Pair | All 194 Δ% / Eq-Cat | sm / se / sd / j | **EXCL `audio_pcm` (177) Δ% / Eq-Cat** | Ex-aud sm / j | Enc / Dec MB/s (194) |
|---|---:|---:|---:|---:|---:|
| P9 `v7:l8` vs `br:11` | +1.92% / +4.82% | 20 / 20 / 12 / 12 | +2.97% / +5.56% | 16 / 8 | 2.86 / 669.50 (`br` 0.85 / 456.54) |
| **P10 `v7:l8` vs `br:11`** | **+0.37% / +3.88%** | **25 / 25 / 17 / 17** | **+1.27% / +4.57%** | **21 / 13** | **3.16 / 713.75** (`br` 0.91 / 485.49) |
| P9 `v7:ultra` vs `br:11` | -0.53% / +0.06% | 50 / 50 / 12 / 12 | +0.30% / +0.56% | 46 / 8 | 2.61 / 190.28 |
| **P10 `v7:ultra` vs `br:11`** | **-2.11% / -1.00%** | **57 / 57 / 12 / 12** | **`-1.43% / -0.56%`** | **53 / 8** | **2.86 / 241.51** |
| P9 `v7:l10` vs `br:11` | -0.65% / -0.52% | 51 / 51 / 11 / 11 | +0.17% / -0.06% | 47 / 7 | 2.51 / 187.44 |
| **P10 `v7:l10` vs `br:11`** | **-2.23% / -1.60%** | **57 / 57 / 11 / 11** | **`-1.56% / -1.20%`** | **53 / 7** | **2.82 / 236.61** |
| P10 `v7:l8` vs `zstd:22` | -4.49% / -3.25% | 60 / 23 / 6 / 2 | — | — | 3.16 / 713.75 (`z22` 7.38 / 1,756.16) |
| **P10 `v7:ultra` vs `zstd:22`** | **-6.85% / -7.79%** | **112 / 25 / 5 / 3** | — | — | 2.86 / 241.51 |
| **P10 `v7:l10` vs `zstd:22`** | **-6.96% / -8.32%** | **115 / 23 / 3 / 0** | — | — | 2.82 / 236.61 |

- Targeted dense flips (`v7:ultra` vs `br:11`): `skimg_astronaut_GRAY_hog_L1.npy` `2,148,138 → 1,941,411` (`-3.72% < br:11`), `hog_L2-Hys.npy` `2,135,299 → 1,926,534`, `tt_english_education.csv` `117,668 → 90,549` (`-4.96% < br:11`), `oiio_g08{,p256,offs,os2}.bmp` `580/580/586/546 B` (ALL 4 `< br:11`), `pillow_16_bit_binary.pgm` `237 B < br:11 300`, `de_geo_1_deutschland_3_mittel.geo.json` `36,626 → 33,452 < br:11 34,003`, `semantic_25.min.css` dec `67.3 → 201.1 MB/s` (`3.0×`), `canvaskit_040.wasm` dec `63.5 → 82.0 MB/s`, `mediainfo.wasm` dec `56.6 → 87.5 MB/s`.

## 3. Honest Items Flagged Before `phase10-checkpoint` Freeze

1. **Peak RSS (`fast_gt4m`) is `8.886 GB` (up from `8.472 GB` in P9):** `tensor::compress_stream` was implemented and unit-tested at `4.3 / 4.6 MiB` (`#348`), **but is not yet wired into `router.rs`/`frame.rs`**, so in-memory `compress()` on `988 MB` `Qwen2.5-0.5B` still peaks ~`8.9×` raw (incl. harness buffers).
2. **`excl. ml_tensors` fast speed:** huge jump (`668.8 → 739.3 MB/s` enc, `2,347.3 → 2,634.8 MB/s` dec), **still slightly behind `zstd:3` (`861.9 / 2,833.9 MB/s`)**; `p50` improved `+0.26% → +0.10%` (just shy of `< 0%`).
3. **Dense gaps remaining:** `v7:l8` `+0.37%` (`+1.27%` ex-audio) vs `br:11` (dominated by `sakila_master.db` `1,217,561` vs `br:11 1,069,613`), and `v7:ultra` dec `241.51 MB/s` (`+26.9%` vs P9, still below `br:11 485.49` because `bin_wasm` `BLK_LZRC` decodes at `82–87.5 MB/s`).
4. **Generalization caveat:** All numbers above are `dev` / `dev-retrospective`. Only the upcoming one-shot frozen **`phase10-checkpoint` → sealed `holdout-v5` (`230` files, `5.363 GiB`, `2.197 GiB` ex-ML, `22` cats)** evaluation measures unseen performance.

## Raw Artifacts

All CSVs, MD summaries, Section 7 JSONs, and `environment.txt` live in `lab/realworld/v7_bench/evidence/phase10/dev_val/`.
