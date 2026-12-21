# Phase 12B.1 Dev + Reclassified `holdout-v6` (`dev-retrospective`) Scorecard

> **Anti-leakage status:** `holdout-v6` (originally frozen & evaluated once at `phase11-checkpoint` `ede8292`) is **reclassified as `dev-retrospective`** in Phase 12. Nothing on `holdout-v6` below may be cited as "unseen". Sealed **`holdout-v7`** (`233` files, `5.258 GiB`, `51.0%` ML / `49.0%` ex-ML, `dup_urls=0`) was **NOT touched** during this run.

## Environment & Integrity
- **Binary:** `target/w-inmem/inmem_bench` built from `HEAD` `f107868bccb711ee3fd0aa6ea61a342b7d04bbc6` + uncommitted Phase 12A working tree (`v7=1 bwt=0 mt=1 opt=[-lz -lbz2 -lcompression]`, `rustc 1.100.0`).
- **Host:** Apple M5 Max (`18` cores, `128 GiB` RAM, macOS `27.2.1`).
- **Load & Contention:** `load_before={ 3.01 4.97 5.57 }` → `load_after={ 3.58 4.03 4.93 }`, `active_rustc_cargo=0` before & after.
- **BW Ceiling (`--bw-probe-mb 64`):** ST `memcpy` `65.6–71.6 GB/s`, MT(8) `114.5 GB/s`, `rss_floor ≈ 137.0–137.2 MB`.
- **Competitor sanity (`br:11` dense decode):** **`265.2 ms` (`497.37 MB/s`)** vs P11 `265.9 ms` (`496.05 MB/s`) — 100% consistent!
- **Integrity:** **`0` failures** across all dev CSVs (`57` + Silesia MT), `h6_devretro_fast_all234.csv` (`936/936` `roundtrip_ok=true`), and `h6_devretro_ultra_le8m.csv` (`1,092/1,092` `roundtrip_ok=true`).

## 1. Dev 57 + Silesia (`v7:auto` vs `zstd:3`)

| Suite | n | P11 → P12A Size vs `zstd:3` | P11 → P12A Enc MB/s (vs `z3`) | P11 → P12A Dec MB/s (vs `z3`) | sm | j |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: |
| `dev_all57` | 57 | `-13.56%` → `-13.56%` (`82,834,703` vs `95,830,631`, eq `-46.46%`) | `561.79` → `568.03` (`-13.5%` vs `656.34`) | `2,298.53` → `2,340.85` (`+3.4%` vs `2,263.37`) | 52 | `23 → 22` |
| `silesia -T8 --mt-dec` | 1 | `-0.27%` → `-0.27%` (`66,032,534` vs `66,209,343`) | `2,587.34` → `2,770.75` (`-1.2%` vs `2,804.01`) | `6,201.10` → **`7,052.07`** (`+263.5%`, **`3.64×`** vs `1,939.78`) | 1 | 0 |

## 2. Reclassified `holdout-v6` (`dev-retrospective`, `234` files, `5.251 GiB`) — FAST

| Slice | n | Out Bytes P11 → P12A (vs `zstd:3`) | Eq-wt % | Enc MB/s (vs `z3`) | Dec MB/s (vs `z3`) | sm | j | p50 | Worst |
| :--- | ---: | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| **ALL 234** | 234 | `2,526,669,589` → `2,526,676,262` (`-13.70%`) | `-4.94%` → **`-5.43%`** | `840.35` → **`878.69`** (`+59.5%` vs `551.01`) | `2,755.42` → **`2,829.84`** (`+56.3%` vs `1,810.67`) | 132 | `15→16` | `-0.14%→-0.16%` | `+65.68%→+35.07%` |
| excl. largest (`hf_t5_base`) | 233 | `2,229,024,424` → `2,229,031,097` (`-11.46%`) | `-4.84%` → **`-5.33%`** | `807.17` → **`828.31`** (`+30.4%` vs `635.10`) | `2,723.46` → **`2,806.93`** (`+47.1%` vs `1,908.22`) | 131 | `14→15` | `-0.13%→-0.15%` | `+65.68%→+35.07%` |
| excl. `ml_tensors` (`2.620 GiB`) | 228 | `966,716,671` → `966,723,344` (`-5.73%`) | `-4.57%` → **`-5.07%`** | `616.63` → `620.76` (`-15.5%` vs `734.70`) | `2,231.08` → `2,269.99` (`-3.3%` vs `2,347.04`) | 126 | `9→10` | `-0.11%→-0.12%` | `+65.68%→+35.07%` |
| excl. `audio_pcm` | 223 | `2,523,693,100` → `2,523,699,773` (`-13.71%`) | `-4.90%` → **`-5.41%`** | `840.37` → **`878.72`** (`+59.5%`) | `2,756.20` → **`2,830.67`** (`+56.3%`) | 127 | `13→14` | `-0.15%→-0.18%` | `+65.68%→+35.07%` |
| `ml_tensors` | 6 | `1,559,952,918` (`-18.00%`) | `-18.85%` | `1,315.67` → **`1,498.80`** (`+239.7%` vs `441.18`) | `3,597.24` → **`3,751.06`** (`+154.3%` vs `1,475.01`) | 6 | **6** | `-18.82%` | `-10.06%` |
| `<= 4 MiB` | 171 | `27,350,053` → **`27,254,904`** (`-6.24%→-6.56%`) | `-4.07%` → **`-4.75%`** | `404.61` → `432.75` (`-41.1%` vs `734.74`) | `1,159.45` → `1,183.51` (`-52.3%` vs `2,481.92`) | `75→76` | 8 | `+0.10%` | `+65.68%→+35.07%` |
| `> 4 MiB` | 63 | `2,499,319,536` → `2,499,421,358` (`-13.77%`) | `-7.27%` | `851.27` → `889.60` (`+61.9%` vs `549.38`) | `2,801.34` → `2,877.51` (`+59.4%` vs `1,804.86`) | `57→56` | `7→8` | `-4.61%` | `+1.63%` |
| **vs `lzfse:1` ALL** | 234 | `-14.76%` (`2,964,079,834`) | `-5.94%` | `878.69` / `167.11` (**`5.26×`**) | `2,829.84` / `1,657.51` (**`+70.7%`**) | 140 | 61 | `-0.83%` | `+34.11%` |
| **vs `lzfse:1` ex-ML** | 228 | `-8.78%` (`1,059,796,132`) | `-5.60%` | `620.76` / `192.55` (**`3.22×`**) | `2,269.99` / `2,115.80` (**`+7.3%`**) | 134 | 55 | `-0.77%` | `+34.11%` |

- **Peak RSS:** `h6_le4m` = `195.6 MB`, `h6_ultra` = `564.1 MB`, **`h6_gt4m` `ru_maxrss` = `7.989 GB`** (vs P11 `5.124 GB`): ramp shows `hf_t5_base.safetensors` (`891.6M`) jumped `3.820 → 7.314 GB` (`+3.494 GB` = `3.92×` raw, matching `hf_mxbai` standalone `3.86×`) on top of retained macOS `MADV_FREE` pages from `hf_bart_base`/`hf_colbert_v2` earlier in the shuffled order.
- **FAST spotlights (`P11 → P12A`):**
  - `sunpy_go15.fits`: `210,599 →` **`138,311 B` (`-19.71% < z3`)**; `pqjava_nocolidx.parquet`: `10,870 →` **`6,712 B` (`+2.30%`, `e 75→715 MB/s`)**; `h5py_vlen_utc.h5`: `27,846 → 27,217 B` (`d 575→2,375 MB/s`); `sunpy_aia171.fits`: `32,793 → 30,027 B` (`-22.68% < z3`).
  - `min_gain` `.tar.gz` wins: `goreleaser_darwin_arm64.tar.gz` `d 3,497→` **`16,880 MB/s` (`4.8×`)**, `e 1,216→1,773` (`+20,002 B`, still `-0.03% < z3`); `trivy_v077_linux_arm64.tar.gz` `d 5,254→` **`18,038 MB/s` (`3.4×`)**, `e 1,754→2,193` (`+23,744 B`); `pnpm_v1230_linux_arm64.tar.gz` `d 3,915→` **`19,382 MB/s` (`5.0×`)**, `e 1,808→2,366` (`+9,878 B`).
  - `FAST` worst-3 % vs `zstd:3`: `astropy_o4sp.fits` `+35.07%` (`14,511` vs `10,743`), `torchvision_masks.tiff` `+13.85%`, `ol_ch_bw.tif` `+7.60%`.
  - *(Note: `sharp_uncompressed.tiff` belongs to `holdout-v5`, not `holdout-v6`.)*

## 3. Reclassified `holdout-v6` (`dev-retrospective`, `182` files `<= 8 MiB`) — DENSE & `BUG-008`

### Total Suite Runtime (`BUG-008` Killed!)
| Codec | P11 Enc ms → P12A Enc ms | P11 Dec ms → P12A Dec ms |
| :--- | :--- | :--- |
| **`v7:l8`** | `185,136.1` → **`27,020.4 ms`** (`6.85×` faster, **`4.42×` < `br:11`**) | `135.8` → **`130.8 ms`** (**`1,008.8 MB/s`**, **`2.03×` > `br:11`**) |
| **`v7:ultra`** | `178,600.5` → **`29,114.9 ms`** (`6.13×` faster, **`4.10×` < `br:11`**) | `335.7` → **`286.3 ms`** (**`460.7 MB/s`**, `-7.4%` vs `br:11`) |
| **`v7:l10`** | `179,929.0` → **`29,891.4 ms`** (`6.02×` faster, **`3.99×` < `br:11`**) | `461.9` → **`392.2 ms`** (`336.3 MB/s`) |
| `br:11` | `121,890.5` → `119,323.6 ms` | `265.9` → `265.2 ms` (`497.4 MB/s`) |
| `zstd:19` / `zstd:22` | `15,236.9 → 14,879.2` / `20,696.8 → 20,198.2` | `44.5 → 43.2` / `43.8 → 43.5` |

### Size & Speed Comparisons (WITH and WITHOUT `audio_pcm`)
| Pair & Slice | n | P11 → P12A Size % (Eq %) | P12A Out B vs Base | Enc MB/s (vs Base) | Dec MB/s (vs Base) | sm | j | Worst % |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `v7:l8` vs `br:11` ALL | 182 | `+0.23% → +0.16%` (`+9.55%`) | `58,531,864` vs `58,435,557` | **`4.88`** / `1.11` (`+341.6%`) | **`1,008.80`** / `497.37` (`+102.8%`) | `20→23` | `5→9` | `+73.71%` |
| `v7:l8` vs `br:11` ex-audio | 171 | `+0.21% → +0.13%` (`+10.02%`) | `55,601,805` vs `55,527,245` | **`4.87`** / `1.11` (`+336.5%`) | **`1,032.67`** / `526.34` (`+96.2%`) | `18→21` | `3→7` | `+73.71%` |
| **`v7:ultra` vs `br:11` ALL** | 182 | `-0.77% →` **`-1.29%`** (`+2.88%`) | `57,679,682` vs `58,435,557` | **`4.53`** / `1.11` (`+309.8%`) | `460.72` / `497.37` (`-7.4%`) | `46→54` | `5→8` | `+77.11%` |
| **`v7:ultra` vs `br:11` ex-audio** | 171 | `-0.83% →` **`-1.38%`** (`+3.04%`) | `54,758,831` vs `55,527,245` | **`4.52`** / `1.11` (`+305.4%`) | `466.16` / `526.34` (`-11.4%`) | `43→51` | `3→6` | `+77.11%` |
| **`v7:l10` vs `br:11` ALL** | 182 | `-1.24% →` **`-1.37%`** (`+2.51%`) | `57,636,727` vs `58,435,557` | **`4.41`** / `1.11` (`+299.2%`) | `336.34` / `497.37` (`-32.4%`) | `53→60` | `5→8` | `+77.11%` |
| **`v7:l10` vs `br:11` ex-audio** | 171 | `-1.32% →` **`-1.46%`** (`+2.65%`) | `54,715,583` vs `55,527,245` | **`4.40`** / `1.11` (`+294.6%`) | `339.49` / `526.34` (`-35.5%`) | `50→57` | `3→6` | `+77.11%` |
| `v7:ultra` vs `zstd:22` ALL | 182 | `-2.69% →` **`-3.20%`** (`-4.77%`) | `57,679,682` vs `59,588,987` | `4.53` / `6.53` (`-30.6%`) | `460.72` / `3,029.94` (`-84.8%`) | `113→123` | 0 | `+57.97%` |
| `v7:l10` vs `zstd:22` ALL | 182 | `-3.15% →` **`-3.28%`** (`-5.11%`) | `57,636,727` vs `59,588,987` | `4.41` / `6.53` (`-32.4%`) | `336.34` / `3,029.94` (`-88.9%`) | `125→130` | 0 | `+57.97%` |

- **Dense spotlights (`P11 → P12A`):**
  - **`pdfjs_issue19517.pdf` (`BUG-008`):** `v7:l8` `153,302.5 ms →` **`455.3 ms` (`336.7×` faster!)**; `v7:ultra` `0.04 →` **`12.47 MB/s`** (`8,885.7 MB/s` dec).
  - **`libsql_fuzzdata5.db`:** `v7:l8` `5,932.0 →` **`3,461.5 ms` (`1.71×` faster)**; `v7:ultra` `276,961 B` (`-0.85% < br:11`).
  - **`ol_umbra.tif`:** `v7:ultra` `2,958,789 →` **`2,867,139 B` (`-91.7 KB`)**, **`dec 59.8 → 454.6 MB/s` (`7.6×` faster!)**.
  - **`ol_meteorite_landings.csv`:** `v7:ultra` `377,173 →` **`282,677 B` (`-94.5 KB`, `-4.43% < br:11`)**.
  - **`pqjava_nocolidx.parquet`:** `v7:ultra` `7,476 →` **`3,546 B` (`-20.39% < br:11`)**.
  - **`ol_de_bw.tif`:** `v7:ultra` `29,196 →` **`17,007 B` (`-13.26% < br:11`)**.
  - **`h5py_vlen_utc.h5`:** `v7:ultra` `24,434 →` **`13,928 B` (`-13.82% < br:11`)**.
  - **`astropy_m13_plio.fits`:** `v7:ultra` `57,040 →` **`49,286 B` (`-4.59% < br:11`)**.
  - **`ol_countries.geojson`:** `v7:ultra` `82,215 →` **`67,960 B` (`-1.43% < br:11`)**.
  - **`sunpy_go15.fits`:** `v7:ultra` `153,580 → 135,734 B` (`+23.15%` vs `br:11`).
- **Minor regressions flagged honestly (no freeze blockers):**
  - `ULTRA` (`19` tiny worse / `33` better): `astropy_o4sp.fits` `+6,038 B` (`14,511 B` vs `br:11 8,193`, new worst `+77.11%`, `FMT_FITS_BE` on tiny file), `sunpy_hsi.fits` `+3,693 B`, `astropy_m13.fits` `+2,251 B`, `ext_aud_2_speech.wav` `+473 B`, `pdfjs_plans.pdf` `+349 B`.
  - `FAST` (`18` worse / `8` better): expected small `min_gain` literal-only Raw bypass trades on `.tar.gz`/binaries (`trivy +23,744 B`, `goreleaser +20,002 B`, `rclone +16,963 B`, `pnpm +9,878 B`, `argocd +5,933/+6,255 B`) yielding `3.4–5.0×` faster decode.

## 4. Phase 12B.1 Freeze Verdict
- **Zero blockers / zero integrity failures.** `BUG-008` is completely eliminated (`v7:ultra` suite `178.6 s → 29.1 s`, **`4.10×` faster than `br:11`!**), `v7:ultra` beats `br:11` **`-1.29%` ALL / `-1.38%` ex-audio** at **`460.7 MB/s`** dec (just `-7.4%` off `br:11`!), `v7:l8` hits **`4.88 MB/s` enc (`4.42×`) / `1,008.8 MB/s` dec (`2.03×`)** at `+0.16%`, and `ALL 234` FAST widens to **`+59.5%` enc / `+56.3%` dec** (`eq -5.43%`, `p50 -0.16%`, worst `+35.07%`). Ready for Phase 12B.2 (`@vault-drive`), Phase 12B.3 (`@search-vault-bench`), `phase12-checkpoint` freeze, and one-shot sealed **`holdout-v7`**!
