# `holdout-v3` One-Shot Sealed Multi-GB Evaluation (`phase8-checkpoint`)

- **Frozen binary:** `target/w-holdout3/inmem_bench_p8` compiled strictly from `git archive phase8-checkpoint crates/prism-lzx/src` (`b1837e74b49de7d3ecd305486c67eddc71665297`, annotated tag `00ae3d2fbd04e1708d039bea56ba83f44a84c9b0`).
- **Corpus:** [`lab/realworld/holdout-v3/manifest.tsv`](../../../../holdout-v3/manifest.tsv) — **`207` genuinely independent real-world files, `2,735,102,925 B` (`2.547 GiB`), `21` categories, `198` `source_group`s, `83` providers**, permissive/PD/CC-BY-4.0/Unicode-3.0 only, **`0` SHA-256/URL/repo/provider collisions** vs all prior dev corpora, `holdout-v1`, and `holdout-v2`. Raw bytes stay out of git in `target/holdout-v3-data/`.
- **Anti-leakage integrity:** First-ever access to `holdout-v3` by Prism. Never exposed to any codec worker or `lab/prism_research/*`.
- **Host condition:** Apple M5 Max (`arm64`, `18` cores, `128 GiB` RAM, macOS `27.2.1`), `active_rustc_cargo: 0`, `load_before: { 8.67 6.72 6.70 }` → `load_after: { 6.29 7.42 7.21 }`.
- **64 MiB DRAM ceiling (`--bw-probe-mb 64`):** `memcpy` ST `59,321–63,683 MB/s`, write ST `117,761–134,960 MB/s` (`rss_floor ≈ 137 MB`).
- **Peak RSS (process high-water mark incl. input/output buffers + 137 MB BW probe floor):** `fast_h3_le4m` `194.6 MB`, `fast_h3_gt4m` `3,457.7 MB`, `ultra_holdout_v3` `621.7 MB`.
- **Integrity / failures:** **`0` failures across ALL runs** — `207/207` fast (`2.547 GiB`, 151 `<= 4 MiB` @ `3r+1w` + 56 `> 4 MiB` @ `1r+0w`), `165/165` dense `<= 8 MiB` (`132.2 MB`, `18` cats, `1r+0w`), `7/7` CSPRNG `4 MiB` (`5r+1w`). All byte counts are deterministic.

## 1. Grand Totals & Mandatory Ablations

### Fast / Auto (`207/207` unseen files = `2,735,102,925 B`, `21` categories, `0` failures)

| Comparison | Files (pass/fail) | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / ef / df / se / sd / **joint** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v7:auto` vs `zstd:3`** | 207 (207/0) | **1,474,556,663** | 1,617,072,996 | **`-8.81%`** | **`-7.55%`** | **592.71** / 589.32 | 1,704.2 / 1,706.7 | 79 / 30 / 62 / 20 / 39 / **`16`** |
| **`v7:auto` vs `lzfse:1`** | 207 (207/0) | **1,474,556,663** | 1,635,057,591 | **`-9.82%`** | **`-9.82%`** | **592.71** / 165.69 | **1,704.2** / 1,453.0 | 107 / 178 / 50 / 91 / 37 / **`37`** |
| `v7:auto` vs `lz4:1` | 207 (207/0) | 1,474,556,663 | 2,017,842,995 | -26.92% | -36.26% | 592.71 / 1,636.1 | 1,704.2 / 8,941.4 | 197 / 2 / 0 / 1 / 0 / 0 |

- **`v7:auto` vs `zstd:3` tails:** Size Δ p10/p50/p90/worst = `-21.39% / +0.50% / +9.01% / +346.14%`.
- **Mandatory ablations (`v7:auto` vs `zstd:3`):**
  - Excl. largest (`hf_smollm2_135m.safetensors`, `269,060,552 B`): `206` files, **`-7.88%`**, eq-cat **`-7.53%`**, enc **`573.1 / 556.9`**, dec `1,735.8 / 1,739.4`, `78` sm, `20` s+e, **`16` joint**.
  - Excl. `ml_tensors` (`197` files): **`-1.70%`**, eq-cat **`-7.25%`**, enc `491.3 / 566.7`, dec **`2,012.0 / 1,988.9`**, `69` sm, `12` s+e, **`10` joint**.
  - Excl. `audio_pcm` (`193` files): **`-8.78%`**, eq-cat **`-5.87%`**, `70` sm, `14` s+e, **`10` joint**.
  - Excl. `numeric_arrays` (`203`): `-9.72%`, eq-cat `-7.94%`, `16` joint.
  - Excl. `incompressible` (`202`): `-10.15%`, eq-cat `-7.94%`, `16` joint.
  - Excl. `geojson_gis` (`194`): `-9.10%`, eq-cat `-7.94%`, `16` joint.
  - Excl. `bin_x86_64` (`200`): `-9.20%`, eq-cat `-7.82%`, `16` joint.
  - Excl. `bin_arm64` (`201`): `-8.81%`, eq-cat `-7.48%`, `16` joint.

*(Note: `zlib:6` ran on the `151 <= 4 MiB` subset only; `56 > 4 MiB` files ran `v7:auto,zstd:3,lz4:1,lzfse:1`.)*

### Dense `<= 8 MiB` (`165/207` unseen files = `132,225,630 B`, `18` categories, `0` failures)

| Pair | All 165 Byte-Wtd Δ% / Eq-Cat | All 165 sm / ef / df / se / **joint** | **EXCL `audio_pcm` (151)** Δ% / Eq-Cat / sm / j | **EXCL `geojson_gis` (157)** Δ% / Eq-Cat / sm / j | Enc / Dec MB/s (165) |
|---|---:|---:|---:|---:|---:|
| `v7:l8` vs `br:11` | **`-1.48%` / `-0.42%`** | 28 / 138 / 95 / 28 / **`17`** | **`+0.26%` / `+1.66%`** / `19` / `9` | `-3.81%` / `-0.88%` / `27` / `17` | 2.47 / **`780.9`** (`br` 1.00 / 597.2) |
| **`v7:ultra` vs `br:11`** | **`-1.68%` / `-4.30%`** | **50 / 157 / 45 / 48 / `18`** | **`+0.05%` / `-2.45%`** / `41` / `10` | **`-5.79%` / `-5.36%`** / `48` / `18` | **2.28** / 233.7 |
| **`v7:l10` vs `br:11`** | **`-4.62%` / `-5.88%`** | **61 / 151 / 44 / 57 / `18`** | **`-3.04%` / `-4.12%`** / `52` / `10` | **`-6.50%` / `-6.37%`** / `58` / `18` | **1.56** / 173.6 |
| `v7:ultra` vs `zstd:22` | **`-6.62%` / `-10.01%`** | **115** / 33 / 2 / 22 / 0 | — | — | 2.28 / 233.7 (`z22` 4.31 / 1,881.6) |
| `v7:ultra` vs `zstd:19` | **`-6.66%` / `-10.09%`** | **116** / 34 / 1 / 22 / 0 | — | — | 2.28 / 233.7 (`z19` 5.16 / 1,910.7) |

- Excl. largest (`ne_10m_admin_2_counties_lakes.geojson`, `8,013,383 B`): `v7:ultra` `-2.23%` (`-4.29%` eq-cat, `50/164` sm, `18` j); `v7:l10` **`-5.16%`** (`-5.97%` eq-cat, `61/164` sm, `18` j).
- Excl. `tables_csv_tsv` (`150`): `v7:ultra` `-1.30%` (`-3.89%` eq-cat, `44/150` sm, `16` j); `v7:l10` **`-4.35%`** (`-5.56%` eq-cat, `54/150` sm, `15` j).
- **Coverage caveat:** `42` files `> 8 MiB` (`2.603 GB`, incl. all `ml_tensors` and `numeric_arrays`) ran in `fast_holdout_v3.csv` only.

## 2. All `10/10` Unseen Real ML `safetensors` Models (`ml_tensors`, 100% Bit-Exact)

| Model | Raw B | `v7:auto` B | `zstd:3` B | Size Δ% | `v7` / `z3` Enc MB/s | `v7` / `z3` Dec MB/s | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hf_bge_small_en_v15.safetensors` | 133,466,304 | **56,138,094** | 78,240,208 | **`-28.25%`** | **531.7** / 283.9 | 1,173.8 / 1,323.5 | no |
| `hf_whisper_tiny.safetensors` | 151,061,672 | **63,891,709** | 88,178,014 | **`-27.54%`** | **578.7** / 278.3 | 1,167.2 / 1,279.1 | no |
| `hf_smollm2_135m.safetensors` | 269,060,552 | **178,781,822** | 210,439,748 | **`-15.04%`** | 862.8 / 1,263.7 | **1,460.4** / 1,455.7 | no |
| `hf_all_minilm_l6_v2.safetensors` | 90,868,376 | **74,419,661** | 83,123,446 | **`-10.47%`** | **1,248.6** / 457.4 | **1,731.1** / 1,468.8 | **YES** |
| `hf_albert_base_v2.safetensors` | 47,372,894 | **39,346,434** | 43,849,548 | **`-10.27%`** | **1,273.0** / 922.7 | **2,015.8** / 1,488.7 | **YES** |
| `hf_vit_tiny_p16.safetensors` | 38,974,140 | **32,410,228** | 36,112,365 | **`-10.25%`** | **1,091.4** / 996.4 | **1,872.0** / 1,424.5 | **YES** |
| `hf_resnet18_a1.safetensors` | 46,807,446 | **39,044,494** | 43,472,402 | **`-10.19%`** | **1,228.7** / 905.2 | **1,888.5** / 1,296.6 | **YES** |
| `hf_mobilenetv3_small.safetensors` | 10,241,912 | **8,523,147** | 9,479,768 | **`-10.09%`** | **992.7** / 949.8 | **1,880.6** / 1,361.5 | **YES** |
| `hf_distilbert_base_uncased.safetensors` | 267,954,768 | **222,190,280** | 246,822,919 | **`-9.98%`** | **1,264.6** / 1,049.0 | **2,009.7** / 1,521.4 | **YES** |
| `hf_pythia_70m.safetensors` | 166,029,852 | **119,587,196** | 126,059,137 | **`-5.13%`** | 545.0 / 1,206.2 | 1,006.0 / 1,709.0 | no |

## 3. All `16` Unseen Strict Joint Wins (`v7:auto` vs `zstd:3`)

- **`ml_tensors` (`6`):** `hf_resnet18_a1`, `hf_albert_base_v2`, `hf_vit_tiny_p16`, `hf_all_minilm_l6_v2`, `hf_mobilenetv3_small`, `hf_distilbert_base_uncased`
- **`audio_pcm` (`6`):** `gcl_4OP-FM_{kick,hihat,tom1,tom2,tom3}.wav`, `gcl_sound_matrix-reverb6.wav` (`706.6 KB` vs `1,028.2 KB` @ `1,002.7 / 3,218.1 MB/s`)
- **`raster_raw` (`3`):** `jxl_flower.pgm`, `jxl_flower_small.g.depth12.pgm`, `jxl_flower.pnm`
- **`prose` (`1`):** `kjv_bible.txt` (`4.64 MB` English prose: **`1,332,348` vs `1,342,178 B` @ `362.8 / 2,240.7 MB/s`** vs `z3 355.7 / 1,604.9 MB/s`)

## 4. Per-Category Breakdown (`21` Fast / `18` Dense Categories)

| Category | Fast `n` | `v7:auto` vs `zstd:3` Δ% | `auto`/`z3` Enc | `auto`/`z3` Dec | `sm/se/j` | Dense `n` | `v7:ultra` vs `br:11` Δ% | `sm/j` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `archives_tar` | 4 | +7.45% | 659 / 705 | 2,932 / 2,983 | 3 / 0 / 0 | 2 | +3.12% | 0 / 0 |
| `audio_pcm` | 14 | **-41.20%** | 924 / 504 | 2,489 / 1,412 | 9 / 6 / **6** | 14 | **-35.85%** | 9 / **8** |
| `bin_arm64` | 6 | **-8.98%** | 432 / 548 | 1,479 / 1,679 | 6 / 0 / 0 | 2 | **-2.23%** | 2 / **2** |
| `bin_wasm` | 8 | +2.05% | 441 / 571 | 2,039 / 1,790 | 3 / 0 / 0 | 6 | +2.28% | 0 / 0 |
| `bin_x86_64` | 7 | **-2.20%** | 378 / 506 | 1,365 / 1,583 | 6 / 0 / 0 | 2 | **-1.71%** | 2 / **2** |
| `databases` | 6 | **-2.49%** | 497 / 577 | 1,752 / 2,130 | 1 / 0 / 0 | 3 | +4.24% | 0 / 0 |
| `docs_compressed` | 11 | +2.01% | 791 / 684 | 1,656 / 2,287 | 2 / 1 / 0 | 11 | -0.25% | 1 / 1 |
| `financial_ts` | 4 | **-25.34%** | 65 / 434 | 419 / 1,403 | 3 / 0 / 0 | 4 | **-6.36%** | 2 / **2** |
| `geojson_gis` | 13 | +0.25% | 331 / 363 | 1,808 / 1,442 | 5 / 0 / 0 | 8 | **+13.73%** | 2 / 0 |
| `incompressible` | 5 | +0.22% | 3,088 / 1,665 | 8,510 / 23,526 | 1 / 1 / 0 | — | — | — |
| `logs_jsonl` | 13 | **-0.80%** | 592 / 791 | 2,608 / 2,462 | 1 / 0 / 0 | 12 | **-4.19%** | 4 / 0 |
| `ml_tensors` | 10 | **-13.61%** | **796** / 620 | 1,433 / 1,452 | **10 / 8 / 6** | — | — | — |
| `multilingual_utf8` | 23 | +1.37% | 286 / 626 | 1,102 / 1,736 | 1 / 0 / 0 | 23 | -0.31% | 6 / 0 |
| `numeric_arrays` | 4 | +0.29% | 478 / 521 | 2,177 / 1,721 | 0 / 0 / 0 | — | — | — |
| `prose` | 7 | **-0.38%** | 358 / 371 | 2,144 / 1,619 | 1 / 1 / **1** | 7 | **-12.08%** | 5 / 0 |
| `raster_raw` | 9 | **-36.45%** | 569 / 377 | 1,532 / 1,535 | 3 / 3 / **3** | 8 | **-25.45%** | 2 / 1 |
| `source_code` | 11 | +1.20% | 316 / 536 | 1,047 / 1,562 | 0 / 0 / 0 | 11 | **+8.21%** | 0 / 0 |
| `tables_csv_tsv` | 15 | **-37.97%** | 165 / 650 | 570 / 2,193 | 8 / 0 / 0 | 15 | **-11.27%** | 6 / 2 |
| `web_css_js_min` | 22 | +0.22% | 715 / 991 | 2,620 / 2,684 | 5 / 0 / 0 | 22 | **+7.98%** | 2 / 0 |
| `web_html` | 7 | **-1.29%** | 750 / 939 | 3,148 / 2,982 | 5 / 0 / 0 | 7 | **-7.12%** | 3 / 0 |
| `web_json` | 8 | **-2.88%** | 995 / 1,130 | 3,872 / 3,304 | 6 / 0 / 0 | 8 | **-10.19%** | 4 / 0 |

## 5. Separate 4 MiB CSPRNG Control (`seed=20261298`, `5r+1w`)

| Codec | Out B | Overhead | Enc MB/s | Dec MB/s |
|---|---:|---:|---:|---:|
| `v7:auto` | 4,194,322 | +18 B | **22,846.8** | 44,659.7 |
| `v7:l8` | 4,194,322 | +18 B | 20,397.8 | 43,314.8 |
| `v7:ultra` | 4,194,322 | +18 B | 21,032.9 | 45,797.3 |
| `zstd:3` | 4,194,410 | +106 B | 8,243.6 | 71,140.5 |
| `br:11` | 4,194,313 | +9 B | 2.7 | 33,376.6 |
| `lz4:1` | 4,194,571 | +267 B | 5,952.5 | 69,807.3 |
| `lzfse:1` | 4,235,899 | +41,595 B | 320.8 | 1,209.1 |

## 6. Strongest Unseen Counterexamples & Phase 9 Targets

1. **Worst `%` regressions (`v7:auto` vs `zstd:3`):** `scipy_test_44k_i32_le.wav` (**`+346.1%`**, `11,912` vs `2,670 B`; also **`+359.4%` vs `br:11`!**), `jxl_grayscale_patches_on_splines.pfm` (**`+298.1%`**, `88,226` vs `22,164 B`), `pq_alp_extended.zstd.parquet` (`+78.9%`, `+94.6 KB`), `scipy_test_44k_i32_be.wav` (`+67.7%`), `imgrs_black_white.tga` (`+46.4%`), `elastic_auth.log` (`+39.7%`), `imgrs_cbw8.tga` (`+35.7%`).
2. **Worst byte regressions (`v7:auto` vs `zstd:3`):** `fastapi_src.tar` (**`+1,720,745 B`, `+11.34%`** — #1 byte regression across 2.55 GiB!), `typst_x86_64` (`+656 KB`, `+2.80%`), `nushell_x86_64_archive.tar.gz` (`+392 KB`, `+0.34%`), `quickdraw_house.npy` (`+237 KB`, `+0.63%`), `tiktoken_bg.wasm` (`+192 KB`, `+8.79%`), `nga_ianFlooding.gpkg` (`+131 KB`, `+1.09%`), `duckdb_mvp.wasm` (`+122 KB`, `+1.68%`).
3. **Ultra `br:11` gaps (`<= 8 MiB`):** `geojson_gis` **`+13.73%`** (`ne_10m_time_zones.geojson +42.6%`; excluding `geojson_gis` drops `v7:ultra` to **`-5.79%`** @ `397.4 MB/s` dec!), `source_code` **`+8.21%`** (tiny `< 100 KB` files), `web_css_js_min` **`+7.98%`** (`tailwind_2219.min.css +36.3%`), `databases` `+4.24%`, `archives_tar` `+3.12%`, `bin_wasm` `+2.28%`.
4. **Audio dependence at L8 & L9 (`<= 8 MiB`):** Excluding `audio_pcm` (`151` files), `v7:l8` flips `-1.48% → +0.26%` (`eq +1.66%`) and `v7:ultra` moves `-1.68% → +0.05%` (`eq -2.45%`), while **`v7:l10` stays `-3.04%` (`eq -4.12%`, `52/151` sm, `10/151` j)!**
5. **Honest Breakthrough Level (`docs/MOONSHOT.md` Section 14):** **Level 1 — Competitive.** Aggregate unseen `-8.81%` + faster encode (`592.7 > 589.3`) vs `zstd:3` with `0` failures across `2.547 GiB` is a major advance, and `16/207` strict joint wins breaks out of `0/124`, but Level 2 requires broad unseen strict joint victories without category dependence.

Raw evidence files: `fast_holdout_v3.csv`, `fast_h3_{le4m,gt4m}.{csv,md,json}`, `ultra_holdout_v3.{csv,md,json}`, `csprng_control.{csv,md,json}`, `holdout_v3_audit.json`, `environment.txt`.
