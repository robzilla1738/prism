# `holdout-v2` One-Shot Sealed Multi-GB Evaluation (`phase7-checkpoint`)

- **Frozen binary:** `target/w-holdout2/inmem_bench_p7` compiled from `git archive phase7-checkpoint crates/prism-lzx/src` (`bcc4d333689d449174c665d2c75ecf624c4c30b2`, tag `phase7-checkpoint`).
- **Corpus:** [`lab/realworld/holdout-v2/manifest.tsv`](../../../../holdout-v2/manifest.tsv) — **124 real files, `1,378,384,720 B` (`1.284 GiB`), 17 categories, 90 `source_group`s, 50 providers**, permissive/PD only, **0 SHA-256/URL collisions** vs all dev sets and `holdout-v1`. Raw data kept out of git in `target/holdout-v2-data/`.
- **Raw CSVs:** [`fast_holdout_v2.csv`](fast_holdout_v2.csv) (all 124 files: 93 `<= 4 MiB` @ `3r+1w`, 31 `> 4 MiB` @ `1r+0w`; 123 pass + 1 explicit `roundtrip_ok=false`), [`ultra_holdout_v2.csv`](ultra_holdout_v2.csv) (99/124 files `<= 8 MiB` = `97,794,736 B`, 15/17 categories, `1r+0w`), [`csprng_control.csv`](csprng_control.csv) (separate 4 MiB BLAKE2b control, `seed=20261298`, `5r+1w`).
- **Host condition:** Apple M5 Max (`arm64`), `active_rustc_cargo: 0`, external non-cargo `load_before: { 8.81 9.40 10.52 } -> load_after: { 10.25 9.46 10.22 }`, `libzstd 1.6.0`, `libbrotli 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`. Byte counts and ratios are 100% deterministic.

## Critical Bug Caught on Unseen Real Data

- **`owid_co2_data.csv` (`15,242,657 B`, CC-BY-4.0, `tables_csv_tsv`):** Both `v7:auto` and `v7:l6` failed `decompress()` with:
  ```text
  table_v2.rs:2952: DecodedCol::EqMask { .. } => Err("eq mask dispatch".to_string())
  ```
  The row is explicitly retained in `fast_holdout_v2.csv` as `roundtrip_ok=false` alongside its passing competitor baselines. Fixing this transitive `EqMask` dispatch bug (with a regression test) is a required blocker before production claims.
- All other **123/124** fast runs, **99/99** ultra `<= 8 MiB` runs, and **9/9** `csprng_4m` runs passed 100% byte-exact roundtrip verification.

## Grand Totals

### Fast / Auto (`123` passing real files = `1,363,142,063 B`; ex-largest `cifar10_binary_archive.tar.gz` `170,052,171 B`)

| Codec | Total B (123) | Ratio | Ex-Largest B (122) | Enc MB/s | Dec MB/s |
|---|---:|---:|---:|---:|---:|
| **`v7:auto`** | **807,005,986** | **1.69×** | **636,953,637** | 620.85 | 1,671.53 |
| `v7:l6` | **800,244,861** | **1.70×** | **630,192,512** | 416.86 | 1,640.96 |
| `zstd:3` | 815,471,759 | 1.67× | 645,415,684 | 714.57 | 2,487.73 |
| `br:5` | 782,471,035 | 1.74× | 612,418,559 | 138.09 | 555.17 |
| `lzx:3` | 818,422,199 | 1.67× | 648,366,125 | 591.70 | 2,765.96 |
| `lz4:1` | 939,705,296 | 1.45× | 769,642,734 | 1,571.43 | 9,364.12 |

### Ultra `<= 8 MiB` (`99/124` real files = `97,794,736 B`, 15 categories; ex-largest `stripe_openapi3.json`)

| Codec | Total B (99) | Ratio | Ex-Largest B (98) | Enc MB/s | Dec MB/s |
|---|---:|---:|---:|---:|---:|
| **`v7:ultra` (L9)** | **42,998,005** | **2.27×** | **42,661,699** | **4.73** | 307.06 |
| **`v7:l8`** | **43,496,487** | **2.25×** | **43,203,326** | **3.64** | **625.23** |
| `br:11` | 44,369,194 | 2.20× | 44,064,678 | 0.85 | 413.14 |
| `zstd:19` | 47,285,255 | 2.07× | 46,968,441 | 7.92 | 1,671.85 |
| `zstd:22` | 47,275,969 | 2.07× | 46,962,901 | 6.76 | 1,662.92 |

## Per-File Win Counts

| Comparison | Smaller | Size + Enc | Strict Joint (s+e+d) | `10×(s+e)` |
|---|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` (124 incl. 1 FAIL) | 53/124 | 10/124 | **0/124** | 0/124 |
| `v7:l6` vs `zstd:3` (124 incl. 1 FAIL) | 63/124 | 3/124 | 1/124 | 0/124 |
| **`v7:l8` vs `br:11` (99 `<= 8 MiB`)** | 21/99 | 21/99 | **15/99** | 0/99 |
| **`v7:ultra` vs `br:11` (99 `<= 8 MiB`)** | **36/99** | **36/99** | **15/99** | 0/99 |
| **`v7:ultra` vs `zstd:22` / `zstd:19` (99 `<= 8 MiB`)** | **73/99** | **54/99** | 0/99 | 0/99 |

## Per-Category Summary — Fast (`v7:auto` vs `zstd:3`, 17 Categories)

| Category (n, raw B) | `v7:auto` B | `zstd:3` B | Size Δ | sm / se / j | `auto` / `z3` Enc MB/s | `auto` / `z3` Dec MB/s |
|---|---:|---:|---:|---:|---:|---:|
| `audio_pcm` (8, 12,837,092) | 8,931,949 | 11,605,274 | **-23.0%** | 8/8 / 8 / 0 | 1,284.0 / 966.5 | 690.2 / 1,552.2 |
| `bin_arm64` (5, 237,811,832) | 71,698,273 | 77,029,890 | **-6.9%** | 5/5 / 0 / 0 | 468.8 / 564.8 | 1,456.3 / 1,805.1 |
| `bin_wasm` (3, 933,285) | 329,938 | 324,506 | +1.7% | 0/3 / 0 / 0 | 353.4 / 503.0 | 1,657.7 / 1,484.5 |
| `bin_x86_64` (5, 276,032,064) | 88,815,277 | 92,164,885 | **-3.6%** | 5/5 / 0 / 0 | 376.1 / 528.0 | 978.8 / 1,658.5 |
| `docs_compressed` (7, 48,292,239) | 47,560,316 | 47,467,020 | +0.2% | 1/7 / 0 / 0 | 1,660.7 / 2,151.7 | 3,126.1 / 18,660.1 |
| `incompressible` (4, 277,966,025) | 277,966,353 | 277,610,783 | +0.1% | 2/4 / 2 / 0 | 15,516.3 / 3,000.5 | 24,477.7 / 44,838.3 |
| `large_mixed` (1, 132,650,496) | 25,923,878 | 25,109,537 | +3.2% | 0/1 / 0 / 0 | 568.4 / 679.1 | 2,672.0 / 2,319.1 |
| `logs_jsonl` (7, 1,676,573) | 207,998 | 209,197 | **-0.6%** | 5/7 / 0 / 0 | 185.7 / 986.6 | 2,463.0 / 2,494.2 |
| `multilingual_utf8` (8, 1,291,687) | 482,508 | 476,464 | +1.3% | 0/8 / 0 / 0 | 287.0 / 386.0 | 1,700.9 / 1,455.3 |
| `numeric_arrays` (14, 302,069,341) | 270,678,263 | 267,609,685 | +1.1% | 7/14 / 0 / 0 | 757.2 / 601.6 | 1,520.3 / 2,160.9 |
| `prose` (8, 10,229,864) | 3,757,967 | 3,747,916 | +0.3% | 0/8 / 0 / 0 | 277.8 / 305.0 | 1,473.5 / 1,454.9 |
| `raster_raw` (9, 1,579,779) | 459,772 | 553,213 | **-16.9%** | 7/9 / 0 / 0 | 341.6 / 821.0 | 447.6 / 1,900.8 |
| `source_code` (12, 1,529,250) | 294,018 | 293,411 | +0.2% | 2/12 / 0 / 0 | 494.5 / 658.1 | 2,150.2 / 2,068.2 |
| `tables_csv_tsv` (8 + **1 FAIL**, 25,355,118) | 6,457,337 | 7,793,226 | **-17.1%** | 6/9 / 0 / 0 | 149.8 / 390.6 | 464.4 / 1,582.6 |
| `web_css_js_min` (12, 5,540,173) | 1,638,668 | 1,631,428 | +0.4% | 0/12 / 0 / 0 | 375.0 / 467.3 | 1,958.7 / 1,683.9 |
| `web_html` (5, 726,879) | 139,567 | 139,101 | +0.3% | 1/5 / 0 / 0 | 466.4 / 635.2 | 1,881.6 / 1,940.4 |
| `web_json` (7, 26,620,366) | 1,663,904 | 1,706,223 | **-2.5%** | 4/7 / 0 / 0 | 1,416.2 / 1,734.3 | 4,879.1 / 5,072.4 |

## Per-Category Summary — Ultra `<= 8 MiB` (`v7:ultra` vs `br:11` & `zstd:22`, 15 Categories)

| Category (n, raw B) | `v7:ultra` B | `br:11` B (Δ) | `zstd:22` B | `u<br` / `j` / `u<z22` | `u` / `br` Enc MB/s | `u` / `br` Dec MB/s |
|---|---:|---:|---:|---:|---:|---:|
| `audio_pcm` (8, 12,837,092) | 8,719,660 | 9,873,842 (**-11.7%**) | 11,408,359 | **8/8 / 8 / 8/8** | 81.7 / 0.63 | 279.2 / 173.8 |
| `bin_arm64` (3, 4,661,336) | 1,436,297 | 1,502,885 (**-4.4%**) | 1,645,393 | **3/3 / 3 / 3/3** | 2.7 / 0.79 | 477.2 / 369.0 |
| `bin_wasm` (3, 933,285) | 274,506 | 253,928 (+8.1%) | 271,309 | 0/3 / 0 / 0/3 | 2.5 / 0.81 | 533.5 / 407.8 |
| `bin_x86_64` (3, 11,326,120) | 4,280,966 | 4,276,849 (+0.1%) | 4,502,041 | 1/3 / 0 / 3/3 | 2.5 / 0.68 | 389.2 / 359.2 |
| `docs_compressed` (6, 5,455,492) | 4,599,330 | 4,425,595 (+3.9%) | 4,598,505 | 0/6 / 0 / 2/6 | 5.2 / 0.58 | 767.2 / 207.0 |
| `logs_jsonl` (7, 1,676,573) | 153,358 | 138,231 (+10.9%) | 150,074 | 0/7 / 0 / 3/7 | 7.6 / 1.25 | 354.3 / 1,108.8 |
| `multilingual_utf8` (8, 1,291,687) | 386,380 | 377,346 (+2.4%) | 397,377 | 2/8 / 0 / 7/8 | 3.2 / 1.18 | 317.9 / 471.2 |
| `numeric_arrays` (3, 20,803,794) | 16,997,768 | 16,791,223 (+1.2%) | 17,204,486 | 2/3 / 0 / 2/3 | 2.0 / 0.72 | 868.5 / 562.2 |
| `prose` (8, 10,229,864) | 2,722,969 | 3,046,943 (**-10.6%**) | 3,118,181 | **8/8 / 0 / 8/8** | 13.8 / 1.10 | 124.4 / 598.3 |
| `raster_raw` (9, 1,579,779) | 398,548 | 436,591 (**-8.7%**) | 471,449 | **5/9 / 4 / 7/9** | 7.3 / 1.01 | 378.2 / 391.0 |
| `source_code` (12, 1,529,250) | 224,644 | 221,886 (+1.2%) | 237,838 | 2/12 / 0 / 10/12 | 21.5 / 1.29 | 155.0 / 822.8 |
| `tables_csv_tsv` (6, 7,276,989) | 778,730 | 1,120,224 (**-30.5%**) | 1,262,918 | 2/6 / 0 / 4/6 | 81.9 / 1.02 | 486.6 / 656.6 |
| `web_css_js_min` (12, 5,540,173) | 1,383,664 | 1,294,284 (+6.9%) | 1,368,129 | 1/12 / 0 / 9/12 | 15.0 / 0.99 | 109.2 / 572.0 |
| `web_html` (5, 726,879) | 114,820 | 105,740 (+8.6%) | 118,242 | 0/5 / 0 / 3/5 | 17.9 / 1.42 | 147.2 / 702.6 |
| `web_json` (6, 11,926,423) | 526,365 | 503,627 (+4.5%) | 521,668 | 2/6 / 0 / 4/6 | 51.6 / 2.23 | 474.6 / 2,991.3 |

## Separate 4 MiB CSPRNG Control (`seed=20261298`, BLAKE2b counter, `5r+1w`)

| Codec | Bytes | Enc MB/s | Dec MB/s |
|---|---:|---:|---:|
| `v7:auto` | 4,194,322 (+18 B) | 18,265.9 | **42,242.1** |
| `v7:l8` | 4,194,322 (+18 B) | 18,183.4 | **45,059.8** |
| `v7:ultra` | 4,194,322 (+18 B) | 17,328.8 | **41,908.3** |
| `zstd:3` | 4,194,410 (+106 B) | 8,217.4 | 68,107.0 |
| `br:11` | 4,194,313 (+9 B) | 2.8 | 33,026.0 |

*(Note: tiled 64 KiB CRC32C raw-block decoding jumped raw CSPRNG decode to `41.9–45.1 GB/s`, faster than `br:5`/`br:11` and `2.2×` faster encode than `zstd:3`, while trailing `zstd:3` decode `68.1 GB/s`.)*

## Strongest Unseen Counterexamples

1. **Production roundtrip bug:** `owid_co2_data.csv` (`15.2 MB`) failed `v7:auto` and `v7:l6` decode (`table_v2.rs:2952: Err("eq mask dispatch")`).
2. **`v7:auto` vs `zstd:3` strict joint wins:** `0/124` (`53/124` smaller, `10/124` s+e; aggregate enc `620.9` vs `714.6 MB/s`, dec `1,671.5` vs `2,487.7 MB/s`).
3. **`v7:ultra` (`<= 8 MiB`) trailing `br:11` on size:** `logs_jsonl` (`+10.9%`), `web_html` (`+8.6%`), `bin_wasm` (`+8.1%`), `web_css_js_min` (`+6.9%`), `web_json` (`+4.5%`), `docs_compressed` (`+3.9%`), non-Latin `multilingual_utf8` (`+2.4%`, though `7/8` beat `zstd:22`), `source_code` (`+1.2%`), `numeric_arrays` (`+1.2%`).
4. **Fast-mode speed gaps:** `audio_pcm` dec (`690` vs `1,552`), `raster_raw` dec (`448` vs `1,901`), `tables_csv_tsv` (`150/464` vs `391/1,583`), `logs_jsonl` enc (`186` vs `987`), `large_mixed` (`+3.2%` size vs `z3`).
5. **Coverage caveat:** 25 files `> 8 MiB` (`1.281 GB`) ran in `fast_holdout_v2.csv` only (`ultra_holdout_v2.csv` covers `99/124` files `<= 8 MiB`).
