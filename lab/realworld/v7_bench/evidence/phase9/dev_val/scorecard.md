# Phase 9B.1 Clean Uncontended Dev & `dev-retrospective` Scorecard

> **Anti-leakage notice:** `holdout-v1`, `holdout-v2`, and **`holdout-v3`** informed Phase 9 engineering and are **formally reclassified as `dev-retrospective` (development/validation data)** — NEVER cite these numbers as "unseen holdout". Sealed **`holdout-v4`** (`227` files, `4,496,165,914 B` = `4.187 GiB`, `22` categories, `208` `source_group`s, `81` providers; raw bytes in `target/holdout-v4-data/`) remains **strictly untouched** until `phase9-checkpoint` is committed and tagged.

## Environment & Hardware Ceiling

- **Source state:** `a42bc4b95440d18a7915b6e8dbf91ddfb5fed8db` + Phase 9A working tree (uncommitted; `@verifier` `#312` `50/50` suites, `329` passed, `0` failed).
- **Binary:** `target/w-inmem/inmem_bench` (`--cfg v7 --cfg v7_mt --cfg has_zlib --cfg has_bzip2 --cfg has_lzfse`).
- **Host:** Apple M5 Max (`arm64`, `18` cores, `128 GiB` RAM, macOS `27.2.1`).
- **Load average:** `{ 3.52 5.37 5.78 }` → `{ 3.11 3.71 4.80 }` (`active_rustc_cargo: 0`, before and after).
- **64 MiB DRAM ceiling (`inmem_bench --bw-probe-mb 64`):**
  - ST (`h3_devretro_fast_le4m`): `memcpy` **`64,641.68 MB/s`**, write **`144,592.22 MB/s`** (`rss_floor=137.1 MB`).
  - ST range across suites: `memcpy` `54,524.99–72,432.66 MB/s`, write `106,932.25–144,592.22 MB/s` (`rss_floor ≈ 136.8–137.2 MB`).
  - MT(8) (`mt_silesia_t8_mtdec`): `memcpy` **`111,956.89 MB/s`**, write **`217,856.92 MB/s`**.
- **Libraries:** `libzstd 1.6.0` (MT), `libbrotli 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`, `zlib 1.2.12`, `bzip2 1.0.8`, macOS `libcompression` (`LZFSE`).
- **Integrity:** **`0` failures** (`roundtrip_ok=true`) across all suites and codecs (`fast_*`, `mt_silesia_t8_mtdec`, `207/207` `h3_devretro` fast, `165/165` `h3_devretro` dense).
- **Note:** Phase 9B.1 fast runs executed `v7:auto,zstd:3,lz4:1,lzfse:1` (no `zlib:6`). OS `ru_maxrss` includes the 64 MiB BW probe floor (`rss_after_bw_probe_bytes` logged in every JSON `meta`).

## 1. Dev 57 / RW 47 Fast & `silesia.raw` (`P8 b1837e7 → P9A`)

| Suite / Pair | Files | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / ef / df / s+e / j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_all57` `v7:auto` vs `zstd:3` (P8) | 57 | 83,484,457 | 95,830,631 | -12.88% | -35.87% | 493.89 / 634.35 | 2,201.98 / 2,221.55 | 52 / 24 / 36 / 24 / 22 |
| **`dev_all57` `v7:auto` vs `zstd:3` (P9)** | 57 | **82,834,884** | 95,830,631 | **-13.56%** | **-36.06%** | **549.46** / 651.61 | **2,287.59** / 2,239.36 | 52 / 25 / 34 / 24 / 21 |
| `dev_rw47` `v7:auto` vs `zstd:3` (P8) | 47 | 71,025,421 | 75,887,463 | -6.41% | -31.25% | 481.22 / 628.71 | 2,206.05 / 2,239.03 | 42 / 19 / 30 / 19 / 18 |
| **`dev_rw47` `v7:auto` vs `zstd:3` (P9)** | 47 | **70,378,276** | 75,887,463 | **-7.26%** | **-31.60%** | **537.44** / 644.19 | **2,294.18** / 2,253.28 | 43 / 20 / 28 / 19 / 17 |
| `dev_all57` `v7:auto` vs `lzfse:1` (P9) | 57 | 82,834,884 | 98,233,799 | -15.68% | -36.11% | 549.46 / 199.53 | 2,287.59 / 2,523.74 | 50 / 52 / 22 / 45 / 19 |
| `dev_all57` `v7:auto` vs `lz4:1` (P9) | 57 | 82,834,884 | 142,268,605 | -41.78% | -54.03% | 549.46 / 1,233.93 | 2,287.59 / 7,507.73 | 57 / 9 / 0 / 9 / 0 |
| `silesia.raw` ST `v7:auto` vs `zstd:3` (P8) | 1 | 64,858,842 | 66,123,601 | -1.91% | — | 470.28 / 521.99 | 2,331.66 / 1,939.28 | — |
| **`silesia.raw` ST `v7:auto` vs `zstd:3` (P9)** | 1 | **64,237,410** | 66,123,601 | **-2.85%** | — | **499.45** / 535.69 | **2,466.52** / 1,952.78 | `0.77% / 3.81%` ST BW (peak RSS 986.5 MB) |
| **`silesia.raw` `-T8 --mt-dec` vs `zstd:3` (P9)** | 1 | **66,032,635** | 66,209,343 | **-0.27%** | — | 2,750.25 / 2,856.99 | **6,776.85** / 1,936.82 | **`3.50×` dec vs `z3` (`2.46% / 6.05%` MT8 BW)** |

- `silesia.raw` ST baselines (P9): `lzfse:1` `67,627,302 B` @ `173.42 / 2,272.90 MB/s`; `lz4:1` `100,320,469 B` @ `1,043.33 / 6,643.02 MB/s`.
- Dev subset `v7:auto` vs `zstd:3` (P9): `tables_prod` (18) `-82.85%` (`10` j); `tables_ctrl` (6) `-94.16%` (`6` j); `nontable` (8) `-6.32%` (`1` j); `web_dev` (8) `-2.24%` (`0` j); `web_hold` (6) `-1.18%` (`0` j); `dev_extra` (10) `-37.54%` (`4` j).

## 2. Reclassified `holdout-v3` (`dev-retrospective` — NOT Unseen!)

### 2A. Fast `207/207` (`2,735,102,925 B` = `2.547 GiB`, `21` cats, `0` failures)

Splits: `<= 4 MiB` (`151` files, `3r+1w`, shuffled; peak RSS `187.7 MB`), `> 4 MiB` (`56` files, `1r+0w`, shuffled; peak RSS `3.973 GB`).

| Subset / Pair | Files (Cats) | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / ef / df / s+e / s+d / j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P8 `b1837e7` all vs `zstd:3` | 207 (21) | 1,474,556,663 | 1,617,072,996 | -8.81% | -7.55% | 592.71 / 589.32 | 1,704.20 / 1,706.70 | 79 / 30 / 62 / 20 / 39 / 16 |
| **P9 all vs `zstd:3`** | **207 (21)** | **1,471,563,271** | **1,617,072,996** | **-9.00%** | **-8.72%** | **770.19 > 656.72** | **2,093.31 > 1,808.18** | **93 / 37 / 70 / 31 / 50 / 26** |
| P9 excl. largest (`hf_smollm2_135m`) | 206 (21) | 1,292,174,722 | 1,406,633,248 | -8.14% | -8.70% | 731.43 > 620.71 | 2,133.20 > 1,830.22 | 92 / 36 / 69 / 30 / 49 / 25 |
| **P9 excl. `ml_tensors`** | 197 (20) | 633,797,048 | 651,295,441 | **-2.69%** | **-8.49%** | 564.98 / 631.83 | **2,220.15 > 2,121.14** | 83 / 28 / 61 / 22 / 41 / 17 |
| **P9 excl. `audio_pcm`** | 193 (20) | 1,470,516,881 | 1,615,206,444 | **-8.96%** | **-6.96%** | **769.98 > 656.89** | **2,092.73 > 1,808.70** | 82 / 31 / 62 / 25 / 42 / 20 |
| P9 `<= 4 MiB` vs `zstd:3` | 151 (17) | 16,156,237 | 18,206,643 | -11.26% | -7.92% | 549.14 / 662.87 | 1,707.11 / 2,194.97 | 49 / 15 / 34 / 13 / 21 / 11 |
| P9 `> 4 MiB` vs `zstd:3` | 56 (14) | 1,455,407,034 | 1,598,866,353 | -8.97% | -9.84% | 776.11 > 656.61 | 2,102.32 > 1,802.16 | 44 / 22 / 36 / 18 / 29 / 15 |
| P9 all vs `lzfse:1` | 207 (21) | 1,471,563,271 | 1,635,057,591 | -10.00% | -10.92% | 770.19 / 180.13 (`4.28×`) | 2,093.31 / 1,539.39 (`+36.0%`) | 116 / 183 / 53 / 103 / 44 / 44 |
| P9 all vs `lz4:1` | 207 (21) | 1,471,563,271 | 2,017,842,995 | -27.07% | -37.03% | 770.19 / 1,718.75 | 2,093.31 / 9,261.28 | 203 / 2 / 0 / 1 / 0 / 0 |

- Strict joint wins (`26/207`): `ml_tensors` `9`, `audio_pcm` `6`, `geojson_gis` `5`, `raster_raw` `3`, `bin_wasm` `2`, `prose` `1`.
- Worst % regression slashed **`+346.14% → +46.43%`** (`imgrs_black_white.tga`, `82 B` vs `z3 56 B`, `+26 B`).
- Worst by bytes (P9 vs `zstd:3`): `nushell_x86_64_archive.tar.gz` `+232,786 B` (`+0.20%`), `quickdraw_cat.npy` `+85,184 B` (`+0.22%`), `quickdraw_bicycle.npy` `+61,556 B` (`+0.18%`), `quickdraw_house.npy` `+53,272 B` (`+0.14%`), `uv_x86_64_archive.tar.gz` `+47,291 B` (`+0.25%`), `quickdraw_airplane.npy` `+40,771 B` (`+0.11%`), `ne_10m_urban_areas.geojson` `+28,173 B` (`+0.36%`), `nga_rivers.gpkg` `+27,187 B` (`+0.62%`), `duckdb_osx_archive.tar.gz` `+20,389 B` (`+0.05%`), `ne_10m_railroads.geojson` `+18,841 B` (`+0.17%`).

#### Fast Per-Category (`v7:auto` vs `zstd:3`, P8 → P9)

| Category | n | Raw B | P8 Δ% | P9 Δ% | P9 Enc (C/B) | P9 Dec (C/B) | sm / j |
|---|---:|---:|---:|---:|---:|---:|---:|
| `archives_tar` | 4 | 86,282,240 | +7.45% | **-0.42%** | 786.4 / 771.2 | 3,459.6 / 3,111.2 | 4 / 0 |
| `audio_pcm` | 14 | 3,224,486 | -41.20% | -43.94% | 996.1 / 538.0 | 2,742.6 / 1,453.6 | 11 / 6 |
| `bin_arm64` | 6 | 172,382,112 | -8.98% | **-11.71%** | 463.0 / 580.2 | 1,538.6 / 1,752.7 | 6 / 0 |
| `bin_wasm` | 8 | 60,439,493 | +2.05% | **-0.60%** | 565.1 / 647.1 | 2,326.4 / 1,927.8 | 4 / 2 |
| `bin_x86_64` | 7 | 249,224,120 | -2.20% | **-4.10%** | 436.4 / 552.0 | 1,529.2 / 1,652.4 | 7 / 0 |
| `databases` | 6 | 51,919,872 | -2.49% | -2.00% | 591.5 / 627.6 | 1,981.3 / 2,302.4 | 3 / 0 |
| `docs_compressed` | 11 | 5,552,507 | +2.01% | **-0.34%** | 858.9 / 771.1 | 1,960.0 / 2,507.0 | 3 / 0 |
| `financial_ts` | 4 | 125,594 | -25.34% | -25.37% | 82.3 / 473.6 | 423.2 / 1,445.3 | 3 / 0 |
| `geojson_gis` | 13 | 168,174,457 | +0.25% | **-0.37%** | 403.3 / 405.0 | 2,076.9 / 1,535.4 | 10 / 5 |
| `incompressible` | 5 | 208,695,399 | +0.22% | +0.15% | 2,605.5 / 1,775.7 | 9,145.6 / 28,441.1 | 1 / 0 |
| `logs_jsonl` | 13 | 31,452,243 | -0.80% | **-2.29%** | 857.7 / 1,031.1 | 3,150.9 / 3,062.5 | 1 / 0 |
| `ml_tensors` | 10 | 1,221,837,916 | -13.61% | -13.25% | 1,400.0 / 690.4 | 1,955.0 / 1,528.8 | 10 / 9 |
| `multilingual_utf8` | 23 | 496,512 | +1.37% | +1.31% | 350.9 / 705.8 | 1,213.1 / 1,880.7 | 1 / 0 |
| `numeric_arrays` | 4 | 420,829,568 | +0.29% | +0.16% | 540.8 / 607.0 | 2,367.8 / 1,865.2 | 0 / 0 |
| `prose` | 7 | 5,695,833 | -0.38% | **-1.26%** | 434.7 / 416.2 | 2,587.1 / 1,671.1 | 1 / 1 |
| `raster_raw` | 9 | 15,567,265 | -36.45% | -37.07% | 597.2 / 391.1 | 1,668.0 / 1,582.6 | 4 / 3 |
| `source_code` | 11 | 261,958 | +1.20% | +1.13% | 413.6 / 565.2 | 1,222.4 / 1,676.0 | 1 / 0 |
| `tables_csv_tsv` | 15 | 8,900,971 | -37.97% | -37.92% | 213.4 / 700.6 | 618.0 / 2,288.5 | 8 / 0 |
| `web_css_js_min` | 22 | 5,546,552 | +0.22% | +0.22% | 840.1 / 1,011.6 | 2,488.9 / 2,693.2 | 4 / 0 |
| `web_html` | 7 | 5,340,760 | -1.29% | -1.66% | 816.3 / 949.8 | 3,203.0 / 3,017.5 | 5 / 0 |
| `web_json` | 8 | 13,153,067 | -2.88% | -3.71% | 1,149.8 / 1,314.6 | 4,106.9 / 3,342.8 | 6 / 0 |

#### Key Phase 9 Fast Target Files (`v7:auto` vs `zstd:3`)

| File | Raw B | P8 B | P9 B | `zstd:3` B | P9 Δ% | Enc (C/B) | Dec (C/B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fastapi_src.tar` | 38,737,920 | 16,901,452 | **15,177,849** | 15,180,707 | -0.02% | 778.9 / 718.0 | 3,296.0 / 3,441.2 |
| `scipy_test_44k_i32_le.wav` | 17,720 | 11,912 | **2,709** | 2,670 | +1.46% | 523.7 / 1,667.8 | 2,203.4 / 32,693.7 |
| `scipy_test_44k_i32_be.wav` | 17,720 | 4,478 | **2,714** | 2,671 | +1.61% | 567.8 / 1,764.6 | 1,714.7 / 30,394.5 |
| `pq_alp_extended.zstd.parquet` | 218,992 | 214,491 | **116,811** | 119,898 | -2.57% | 528.8 / 1,325.5 | 2,312.3 / 11,525.9 |
| `elastic_auth.log` | 797,637 | 82,718 | **60,381** | 59,221 | +1.96% | 1,066.4 / 1,531.8 | 3,252.3 / 3,626.3 |
| `typst_x86_64` | 55,739,488 | 24,059,640 | **23,098,002** | 23,403,605 | -1.31% | 436.6 / 525.1 | 1,559.2 / 1,610.8 |
| `nushell_x86_64_archive.tar.gz` | 115,858,611 | 115,693,721 | 115,534,131 | 115,301,345 | +0.20% | 2,204.7 / 1,392.6 | 8,620.1 / 21,940.7 |
| `jxl_grayscale_patches_on_splines.pfm` | 1,228,816 | 88,226 | **19,070** | 22,164 | -13.96% | 2,584.7 / 6,356.0 | 9,170.3 / 14,879.8 |
| `imgrs_black_white.tga` | 28,844 | 82 | 82 | 56 | +46.43% | 246.4 / 7,525.2 | 2,693.4 / 8,991.3 |
| `hf_bge_small_en_v15.safetensors` | 133,466,304 | 56,138,094 | 56,988,018 | 78,240,208 | -27.16% | 1,114.8 / 290.6 | 1,929.6 / 1,205.5 |
| `hf_whisper_tiny.safetensors` | 151,061,672 | 63,891,709 | 64,684,441 | 88,178,014 | -26.64% | 1,068.6 / 285.5 | 2,017.0 / 1,304.1 |
| `hf_smollm2_135m.safetensors` | 269,060,552 | 178,781,822 | 179,388,549 | 210,439,748 | -14.76% | 1,497.5 / 1,402.3 | 1,787.0 / 1,628.5 |
| `hf_pythia_70m.safetensors` | 166,029,852 | 119,587,196 | 120,142,845 | 126,059,137 | -4.69% | 1,102.3 / 1,542.6 | 1,527.1 / 2,023.4 |
| `tiktoken_bg.wasm` | 5,579,396 | 2,374,050 | **2,148,827** | 2,182,190 | -1.53% | 360.3 / 371.1 | 2,116.4 / 1,448.9 |
| `ne_10m_time_zones.geojson` | 3,527,701 | 1,228,050 | **1,158,730** | 1,218,238 | -4.88% | 373.1 / 354.8 | 1,940.2 / 1,521.8 |
| `tailwind_2219.min.css` | 2,934,019 | 178,215 | 178,113 | 177,141 | +0.55% | 1,585.1 / 1,920.9 | 3,321.1 / 4,121.3 |

### 2B. Dense `<= 8 MiB` (`165/165`, `132,225,630 B`, `18` cats, `0` failures, `1r+0w`, peak RSS `680.2 MB`)

| Pair | All 165 Δ% / Eq-Cat | All 165 sm / ef / df / j | **EXCL `audio_pcm` (151) Δ% / Eq-Cat** | **EXCL `audio_pcm` sm / j** | EXCL `geojson_gis` (157) Δ% | Enc / Dec MB/s (165) |
|---|---:|---:|---:|---:|---:|---:|
| P8 `v7:l8` vs `br:11` | -1.48% / -0.42% | 28 / 138 / 95 / 17 | `+0.26% / +1.66%` | 19 / 9 | — | 2.47 / 780.92 (`br` 1.00 / 597.23) |
| **P9 `v7:l8` vs `br:11`** | **-2.36% / -1.08%** | **35 / 136 / 99 / 20** | **`-0.49%` / +1.17%** | **25 / 10** | -4.93% | **2.79 / 398.88** (`br` 1.07 / 634.41) |
| P8 `v7:ultra` vs `br:11` | -1.68% / -4.30% | 50 / 157 / 45 / 18 | `+0.05% / -2.45%` | 41 / 10 | -5.79% | 2.28 / 233.65 |
| **P9 `v7:ultra` vs `br:11`** | **-5.01% / -6.17%** | **68 / 157 / 46 / 21** | **`-3.27% / -4.22%`** | **58 / 11** | **-6.92%** | **2.96 / 182.62** |
| P8 `v7:l10` vs `br:11` | -4.62% / -5.88% | 61 / 151 / 44 / 18 | -3.04% / -4.12% | 52 / 10 | — | 1.56 / 173.55 |
| **P9 `v7:l10` vs `br:11`** | **-5.48% / -6.49%** | **69 / 157 / 44 / 19** | **`-3.77% / -4.55%`** | **59 / 9** | **-7.43%** | **2.85 / 169.99** |
| P9 `v7:l8` vs `zstd:22` | -7.27% / -6.97% | 52 / 35 / 1 / 0 | -5.06% / -4.61% | 41 / 0 | — | 2.79 / 398.88 (`z22` 5.27 / 1,996.94) |
| P9 `v7:ultra` vs `zstd:22` | **-9.79% / -11.73%** | **126 / 45 / 0 / 0** | **-7.72% / -9.64%** | **115 / 0** | — | 2.96 / 182.62 |
| P9 `v7:l10` vs `zstd:22` | **-10.23% / -12.03%** | **126 / 38 / 0 / 0** | **-8.19% / -9.96%** | **115 / 0** | — | 2.85 / 169.99 |

- Key dense flips (`v7:ultra` vs `br:11`, P8 → P9):
  - `bin_wasm` `+2.28% → -4.41%` (**`6/6` WIN**; `tiktoken_bg.wasm`: `1,678,103 → 1,585,680 B` vs `br:11 1,659,425 B`).
  - `geojson_gis` `+13.73% → +2.13%` (`ne_10m_time_zones.geojson`: `937,036 → 659,136 B`, `L10 650,495 B < br:11 657,234 B`).
  - `web_css_js_min` `+7.98% → +1.11%` (`tailwind_2219.min.css`: `99,250 → 69,521 B < br:11 72,803 B`).
  - `multilingual_utf8` `-0.31% → -1.97%` (`14/23` WIN); `logs_jsonl` `-4.19% → -5.57%`; `audio_pcm` `-35.85% → -39.38%` (`10/14` j); `prose` `-12.08% → -12.69%`; `tables_csv_tsv` `-11.27% → -11.31%`; `web_json` `-10.19% → -10.20%`; `web_html` `-7.12% → -7.15%`.
  - Worst % vs `br:11` slashed `+359.39% → +93.65%` (`+96.77%` vs `zstd:22`).

## 3. Honest Tradeoffs & Open Gaps Before Freeze / `holdout-v4`

1. **Dense decode speed regressed materially (`EMA16` / `BwtCm`):** `v7:l8` dec dropped `780.92 → 398.88 MB/s` (now below `br:11 634.41`), and `v7:ultra` dec dropped `233.65 → 182.62 MB/s` (`multilingual_utf8 61.3`, `source_code 80.6`, `geojson_gis 92.0`, `bin_wasm 92.8`, `prose 122.9`, `web_css_js_min 152.8 MB/s`). *(Post-9B.1 pre-freeze fix `#320`: `router.rs` mistakenly gated `INNER_BWT_FLAG` on `opts.level >= 9` instead of `user_level >= 9`, sending `v7:l7`/`v7:l8` `.wasm` into `bwt_cm(17)`. Fixed before `phase9-checkpoint` tag so sealed `holdout-v4` evaluates the fixed `v7:l8`.)*
2. **Dense `source_code` (`+7.12%`, `0/11` sm), `databases` (`+4.24%`, `0/3`), `archives_tar` (`+3.12%`, `0/2`)** remain behind `br:11`.
3. **Fast `excl. ml_tensors` (`197` files)** is `-2.69%` size and `2,220.15 > 2,121.14 MB/s` dec, but still slower on encode (`564.98` vs `631.83 MB/s`). `numeric_arrays` (`+0.16%`, `0/4` sm), `multilingual_utf8` (`+1.31%`), and `source_code` (`+1.13%`) remain slightly larger than `zstd:3`; `tables_csv_tsv` (`213.4/618.0` vs `700.6/2,288.5`) and `logs_jsonl` (`857.7` vs `1,031.1` enc) still lose speed.
4. **Generalization caveat:** All numbers above are on `dev` / `dev-retrospective` data. Only the upcoming one-shot frozen **`phase9-checkpoint` → sealed `holdout-v4` (`227` files, `4.187 GiB`, `22` cats)** evaluation measures unseen performance.

## Raw Artifacts

All CSVs, MD summaries, Section 7 JSONs, and `environment.txt` live in `lab/realworld/v7_bench/evidence/phase9/dev_val/`.
