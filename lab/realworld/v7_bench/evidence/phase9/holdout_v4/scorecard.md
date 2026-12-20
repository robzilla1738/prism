# Sealed One-Shot `holdout-v4` Scorecard (`phase9-checkpoint`)

> **UNSEEN SEALED EVALUATION — ONE-SHOT.** Zero Prism runs ever touched `holdout-v4` prior to this frozen evaluation. `inmem_bench_p9` was compiled strictly from `git archive phase9-checkpoint` (`892844768f38d2ac1ea0ce59e9da480772d8c278`, annotated tag `1c2bd7b907f5bb9cc767c9619441ea516a7c9cfd`). After this run, `holdout-v4` follows the anti-leakage lifecycle and is retired from future "unseen" claims (future engineering requires `holdout-v5`).

## 1. Environment, Provenance & Integrity

- **Frozen commit / tag:** `892844768f38d2ac1ea0ce59e9da480772d8c278` / `phase9-checkpoint` (`1c2bd7b907f5bb9cc767c9619441ea516a7c9cfd`).
- **Corpus:** `lab/realworld/holdout-v4/manifest.tsv` — **`227` real files, `4,496,165,914 B` (`4.187 GiB`), `22` categories, `208` `source_group`s, `81` providers** (incl. new `scientific_med_ind` category; 0 collisions vs all prior manifests/dirs).
- **Host:** Apple M5 Max (`arm64`, `18` cores, `128 GiB` RAM, macOS `27.2.1`).
- **Load average (honest caveat):** `{ 6.57 7.03 5.76 }` before → **`{ 28.01 13.35 8.44 }`** after (`active_rustc_cargo: 0` before and after; likely macOS background daemon activity near end of run — raw timings preserved unmodified, no re-runs or cherry-picking).
- **64 MiB DRAM ceiling (`--bw-probe-mb 64`):** ST `memcpy` **`64,652.08–67,912.47 MB/s`**, write **`128,704.79–131,876.91 MB/s`** (`rss_floor ≈ 136.8–137.1 MB`).
- **Peak RSS (incl. BW probe floor):** `fast_le4m` `203.5 MB`, `fast_gt4m` **`8.472 GB`** (`7.89 GiB` on `988 MB` `hf_qwen25_05b.safetensors` — ~8.6× raw, worth auditing in Phase 10), `ultra_le8m` `712.8 MB`, `csprng` `194.0 MB`.
- **Integrity:** **`0` failures** across every row: `227/227` fast (`1,096` rows), `194/194` dense (`1,164` rows), `1/1` CSPRNG (`7` rows) — **`2,267/2,267` `roundtrip_ok=true`**.
- **Libraries:** `libzstd 1.6.0` (MT), `libbrotli 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`, `zlib 1.2.12`, `bzip2 1.0.8`, macOS `libcompression` (`LZFSE`).

## 2. Breakthrough Level Verdict (`docs/MOONSHOT.md` Section 14)

**Honest classification: `Level 1 — Competitive` (approaching Level 2, NOT yet earned unconditionally vs `zstd:3`).**

- **What IS proven on unseen 4.187 GiB data:**
  - `v7:auto` beats `zstd:3` on **all 3 aggregate axes** (`-12.30%` byte-weighted, `-4.92%` eq-cat, **`1,042.45 > 733.97 MB/s` enc `+42.0%`**, **`2,029.34 > 1,748.50 MB/s` dec `+16.1%`**), and still wins all 3 axes excluding the largest file (`hf_qwen25_05b.safetensors`, `988 MB`).
  - `v7:auto` beats `lzfse:1` on **all 3 aggregate axes** (`-13.33%`, eq `-7.65%`, **`5.63×` enc**, **`1.64×` dec**, `47/227` strict joint).
  - Byte-weighted & equal-category size beat `zstd:3` excluding **any** single category (`-2.69%` to `-12.94%`, eq `-3.49%` to `-5.42%`).
- **Why Level 2 is NOT claimed yet:** Excluding `ml_tensors` (`217` files, `21` cats), `v7:auto` remains smaller (`-2.69%`, eq `-4.48%`), **but trails `zstd:3` on both encode (`668.79 < 818.52 MB/s`) and decode (`2,347.29 < 2,728.04 MB/s`)**, with only `3/217` strict joint wins (`9/12` joint wins are `ml_tensors`) and median per-file size delta **`+0.26%`**.

## 3. Fast Suite (`227/227`, `4,496,165,914 B`, `22` cats, `0` failures)

Splits: `<= 4 MiB` (`188` files, `50.1 MB`, `3r+1w`, shuffled, incl. `zlib:6`), `> 4 MiB` (`39` files, `4.446 GB`, `1r+0w`, shuffled).

| Subset / Pair | Files (Cats) | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / ef / df / s+e / s+d / j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v7:auto` vs `zstd:3` ALL** | **227 (22)** | **2,590,088,183** | **2,953,305,992** | **-12.30%** | **-4.92%** | **1,042.45 > 733.97** | **2,029.34 > 1,748.50** | **96 / 23 / 71 / 15 / 43 / 12** |
| Excl. largest (`hf_qwen25_05b`) | 226 (22) | 1,931,638,240 | 2,184,337,754 | -11.57% | -4.91% | 967.63 > 658.97 | 2,111.75 > 1,771.98 | 95 / 22 / 70 / 14 / 42 / 11 |
| **Excl. `ml_tensors`** | 217 (21) | 438,483,830 | 450,609,390 | **-2.69%** | **-4.48%** | 668.79 / 818.52 | 2,347.29 / 2,728.04 | 86 / 14 / 62 / 6 / 34 / 3 |
| Excl. `audio_pcm` | 210 (21) | 2,587,769,221 | 2,950,591,072 | -12.30% | -4.46% | 1,042.73 > 733.90 | 2,029.77 > 1,748.59 | 89 / 18 / 66 / 12 / 40 / 10 |
| Excl. `tables_csv_tsv` | 214 (21) | 2,583,011,244 | 2,945,748,574 | -12.31% | -4.85% | 1,055.66 > 728.25 | 2,024.05 > 1,730.98 | 91 / 23 / 70 / 15 / 42 / 12 |
| Excl. `ml_tensors` + `audio_pcm` | 200 (20) | 436,164,868 | 447,894,470 | -2.62% | -3.98% | 668.63 / 818.44 | 2,349.93 / 2,732.12 | 79 / 9 / 57 / 3 / 31 / 1 |
| `<= 4 MiB` vs `zstd:3` | 188 (19) | 18,966,859 | 19,564,351 | -3.05% | -4.66% | 473.85 / 579.68 | 1,748.26 / 1,950.06 | 61 / 10 / 52 / 4 / 27 / 3 |
| **`<= 4 MiB` vs `zlib:6`** | 188 (19) | 18,966,859 | 19,588,640 | **-3.17%** | **-4.53%** | **473.85 / 59.46 (`7.97×`)** | **1,748.26 / 1,111.35** | 46 / 165 / 98 / 41 / 31 / 27 |
| `> 4 MiB` vs `zstd:3` | 39 (10) | 2,571,121,324 | 2,933,741,641 | -12.36% | -3.58% | 1,056.75 > 736.18 | 2,033.02 > 1,746.46 | 35 / 13 / 19 / 11 / 16 / 9 |
| **`v7:auto` vs `lzfse:1` ALL** | **227 (22)** | 2,590,088,183 | 2,988,301,298 | **-13.33%** | **-7.65%** | **1,042.45 / 185.23 (`5.63×`)** | **2,029.34 / 1,236.35 (`1.64×`)** | **128 / 209 / 62 / 114 / 53 / 47** |
| `v7:auto` vs `lz4:1` ALL | 227 (22) | 2,590,088,183 | 3,669,768,025 | -29.42% | -33.04% | 1,042.45 / 2,446.33 | 2,029.34 / 15,539.06 | 214 / 3 / 1 / 1 / 0 / 0 |

- Per-file deltas vs `zstd:3`: `p10/p50/p90/worst` = **`-9.92% / +0.26% / +11.06% / +167.43%`**; `enc_speedup_p50` / `dec_speedup_p50` in `holdout_v4_audit.json`; `10×` size+enc = `0`.
- Strict joint wins (`12/227`): `ml_tensors` `9`, `audio_pcm` `2`, `raster_raw` `1`.
- **Excl.-each-category range:** all `22` exclusions stay `-2.69%` to `-12.94%` byte-weighted and `-3.49%` to `-5.42%` eq-cat (full table in `holdout_v4_audit.json`).

### Fast Per-Category (`v7:auto` vs `zstd:3`)

| Category | n | Raw B | `v7:auto` B | `zstd:3` B | Δ% | Enc (C/B) | Dec (C/B) | sm / j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `archives_tar` | 5 | 399,452,160 | 36,475,410 | 36,952,441 | -1.29% | 1,408.5 / 1,501.5 | 5,016.9 / 4,865.5 | 4 / 0 |
| `audio_pcm` | 17 | 3,083,678 | 2,318,962 | 2,714,920 | -14.58% | 749.4 / 853.0 | 1,550.9 / 1,624.9 | 7 / 2 |
| `bin_arm64` | 6 | 219,658,338 | 58,458,954 | 63,017,202 | -7.23% | 584.9 / 744.8 | 1,886.3 / 2,210.9 | 6 / 0 |
| `bin_wasm` | 7 | 32,474,822 | 8,286,891 | 8,249,579 | +0.45% | 521.3 / 589.6 | 2,180.5 / 1,735.5 | 1 / 0 |
| `bin_x86_64` | 8 | 452,279,496 | 156,717,812 | 163,524,127 | -4.16% | 423.1 / 556.6 | 1,462.4 / 1,807.0 | 8 / 0 |
| `databases` | 2 | 6,012,928 | 1,693,805 | 1,723,934 | -1.75% | 455.0 / 607.3 | 1,929.7 / 1,715.7 | 1 / 0 |
| `docs_compressed` | 11 | 32,443,956 | 13,967,919 | 14,063,201 | -0.68% | 572.4 / 583.2 | 2,223.2 / 2,159.8 | 2 / 0 |
| `financial_ts` | 4 | 984,154 | 212,939 | 326,752 | -34.83% | 223.2 / 377.4 | 505.6 / 1,399.1 | 4 / 0 |
| `geojson_gis` | 16 | 9,631,378 | 1,858,931 | 1,882,376 | -1.25% | 555.4 / 619.4 | 2,495.6 / 2,256.6 | 11 / 0 |
| `incompressible` | 4 | 141,582,708 | 141,512,792 | 140,666,384 | +0.60% | 3,910.5 / 1,536.0 | 26,248.7 / 29,044.4 | 1 / 0 |
| `logs_jsonl` | 10 | 57,221 | 16,217 | 15,460 | +4.90% | 301.2 / 695.3 | 491.6 / 1,663.4 | 0 / 0 |
| `ml_tensors` | 10 | 3,087,907,296 | 2,151,604,353 | 2,502,696,602 | **-14.03%** | **1,398.9 / 700.9 (`2.00×`)** | **1,911.3 / 1,502.5** | **10 / 9** |
| `multilingual_utf8` | 20 | 8,859,888 | 2,325,604 | 2,333,333 | -0.33% | 441.0 / 480.3 | 2,333.4 / 1,841.6 | 12 / 0 |
| `numeric_arrays` | 4 | 5,193,972 | 4,291,201 | 4,066,647 | +5.52% | 862.3 / 477.1 | 1,837.8 / 1,454.0 | 0 / 0 |
| `prose` | 6 | 226,714 | 74,867 | 74,006 | +1.16% | 382.1 / 499.3 | 1,214.3 / 1,603.4 | 0 / 0 |
| `raster_raw` | 21 | 390,350 | 166,232 | 214,574 | -22.53% | 204.5 / 402.0 | 1,100.2 / 1,324.1 | 7 / 1 |
| `scientific_med_ind` | 10 | 2,120,006 | 1,307,606 | 1,495,748 | **-12.58%** | 307.3 / 720.7 | 935.7 / 3,178.9 | 6 / 0 |
| `source_code` | 17 | 128,336 | 37,617 | 36,170 | +4.00% | 295.7 / 514.4 | 596.1 / 1,334.1 | 0 / 0 |
| `tables_csv_tsv` | 13 | 83,057,914 | 7,076,939 | 7,557,418 | -6.36% | 626.2 / 1,258.6 | 2,356.3 / 3,782.0 | 5 / 0 |
| `web_css_js_min` | 22 | 3,627,155 | 975,145 | 972,200 | +0.30% | 479.8 / 553.9 | 1,913.9 / 1,816.8 | 3 / 0 |
| `web_html` | 7 | 1,634,999 | 212,990 | 215,201 | -1.03% | 764.6 / 1,012.1 | 2,802.5 / 2,906.7 | 4 / 0 |
| `web_json` | 7 | 5,358,445 | 494,997 | 507,717 | -2.51% | 1,094.9 / 1,286.1 | 4,033.8 / 3,955.2 | 4 / 0 |

### Fast `ml_tensors` Per-File (`10/10` smaller, `9/10` strict joint, `-351.1 MB`)

- `hf_qwen25_05b.safetensors` (`988 MB`): `658,449,943` vs `768,968,238` (`-14.37%`, `1,437.0/1,782.4` vs `1,231.6/1,669.9`, **`j=yes`**)
- `hf_roberta_base.safetensors` (`499 MB`): `213,558,253` vs `295,655,145` (`-27.77%`, `1,038.9/2,086.2` vs `293.9/1,345.9`, **`j=yes`**)
- `hf_e5_small_v2.safetensors` (`133 MB`): `57,029,029` vs `79,124,716` (`-27.93%`, `902.5/1,650.6` vs `269.8/1,210.3`, **`j=yes`**)
- `hf_bert_base_uncased.safetensors` (`440 MB`): `-10.10%` (`j=yes`); `hf_flan_t5_small` (`308 MB`): `-10.24%` (`j=yes`); `hf_vit_base_p16` (`346 MB`): `-10.23%` (`j=yes`); `hf_swin_tiny` (`113 MB`): `-10.13%` (`j=yes`); `hf_resnet50` (`102 MB`): `-10.04%` (`j=yes`); `hf_snowflake_arctic_xs` (`90 MB`): `-10.01%` (`j=yes`).
- Only miss: `hf_gte_small.safetensors` (`67 MB`): `-7.47%` (`996.1/1,335.8` vs `1,210.5/1,670.8`, `j=no`).

### Fast Worst 10 Regressions vs `zstd:3`

- **By bytes:** `incompressible/difft_x64_archive.tar.gz` **`+670,208 B` (`+7.07%` — raw bailout skipped a partially compressible `tar.gz`)**, `incompressible/zellij_x64_archive.tar.gz` `+184,313 B` (`+0.50%`), `numeric_arrays/skimg_astronaut_GRAY_hog_L2-Hys.npy` `+153,023 B` (`+7.72%`), `skimg_astronaut_GRAY_hog_L1.npy` `+71,461 B` (`+3.44%`), `bin_wasm/canvaskit_040.wasm` `+25,926 B` (`+0.91%`), `mediainfo.wasm` `+4,527 B` (`+0.51%`), `census_p60_282.pdf` `+3,717 B` (`+0.28%`), `jsquash_png.wasm` `+3,017 B` (`+3.58%`), `torchaudio_kaldi_file_8000.wav` `+2,411 B` (`+20.44%`), `jsquash_webp.wasm` `+1,757 B` (`+1.57%`).
- **By %:** `raster_raw/pillow_16_bit_binary.pgm` `+167.43%` (`+437 B`), `oiio_g08.bmp` `+106.83%` (`+939 B`), `oiio_g08p256.bmp` `+106.36%` (`+937 B`), `oiio_g08offs.bmp` `+68.39%` (`+779 B`), `oiio_g08os2.bmp` `+52.57%` (`+419 B`), `oiio_g01p1.bmp` `+51.72%`, `oiio_g04rle.bmp` `+37.50%`, `oiio_g04.bmp` `+34.86%`, `oiio_g04p4.bmp` `+23.63%`, `fpq_empty.parquet` `+21.15%`.

## 4. Dense Suite `<= 8 MiB` (`194/194`, `85,098,872 B`, `20` cats, `0` failures)

Includes `#320` `router.rs` `user_level` fix (`v7:l7`/`v7:l8` no longer trigger `INNER_BWT_FLAG`).

| Pair | All 194 Δ% / Eq-Cat | All 194 sm / ef / df / j | **EXCL `audio_pcm` (177) Δ% / Eq-Cat** | EXCL `audio_pcm` sm / j | Enc / Dec MB/s (194) |
|---|---:|---:|---:|---:|---:|
| `v7:l8` vs `br:11` | +1.92% / +4.82% | 20 / 182 / 118 / 12 | +2.97% / +5.56% | 16 / 8 | **2.86 / 669.50** (`br` 0.85 / 456.54) |
| **`v7:ultra` vs `br:11`** | **-0.53%** / +0.06% | **50 / 186 / 61 / 12** | **`+0.30%` / +0.56%** | 46 / 8 | **2.61** / 190.28 (`br` 0.85 / 456.54) |
| **`v7:l10` vs `br:11`** | **-0.65% / -0.52%** | **51 / 185 / 59 / 11** | `+0.17%` / **-0.06%** | 47 / 7 | **2.51** / 187.44 (`br` 0.85 / 456.54) |
| `v7:l8` vs `zstd:22` | -3.02% / -2.36% | 53 / 32 / 9 / 0 | — | — | 2.86 / 669.50 (`z22` 6.09 / 1,637.02) |
| **`v7:ultra` vs `zstd:22`** | **-5.34% / -6.79%** | **107 / 39 / 11 / 0** | — | — | 2.61 / 190.28 |
| **`v7:l10` vs `zstd:22`** | **-5.46% / -7.30%** | **108 / 33 / 9 / 0** | — | — | 2.51 / 187.44 |
| `v7:ultra` vs `zstd:19` | -5.33% / -6.80% | 108 / 28 / 9 / 0 | — | — | 2.61 / 190.28 (`z19` 7.07 / 1,671.13) |

- **`#320` fix verified on unseen data:** `v7:l8` decode jumped to **`669.50 MB/s` vs `br:11 456.54 MB/s` (`+46.6%` faster)** at `3.36×` encode speed.
- **Unseen dense wins (`v7:ultra` vs `br:11`):** `raster_raw` `-10.44%` (`4` j), `audio_pcm` `-9.30%` (`4` j), `web_json` **`-7.02%`**, `scientific_med_ind` **`-6.94%`** (`2` j), `multilingual_utf8` **`-5.69%` (`19/20` WIN)**, `bin_arm64` `-5.14%` (`1` j), `bin_wasm` **`-3.60%` (`5/6` WIN)**, `geojson_gis` **`-2.94%`**, `web_html` `-0.62%`.
- **Unseen dense gaps (`v7:ultra` vs `br:11`):** `databases` `+12.22%` (`sakila_master.db` `+130.5 KB`), `source_code` `+10.84%`, `numeric_arrays` `+8.81%` (`skimg_astronaut_GRAY_hog_L2-Hys.npy` `+215.2 KB`, `L1.npy` `+131.8 KB` = **`+347 KB` combined**), `prose` `+6.86%`, `logs_jsonl` `+5.97%`, `archives_tar` `+2.91%`, `financial_ts` `+2.79%`, `web_css_js_min` `+1.56%`. Decode speed gap persists (`190.28` vs `456.54 MB/s`; `source_code 42.5`, `logs 60.4`, `wasm 62.5`, `web_css_js_min 84.5`, `prose 88.2 MB/s`).

## 5. Separate `4 MiB` CSPRNG Control (`seed=20261298`, `5r+1w`)

| Codec | Output B (`Δ`) | Enc MB/s (`% ST BW`) | Dec MB/s (`% ST BW`) | OK |
|---|---:|---:|---:|---|
| `v7:auto` | `4,194,322` (`+18 B`) | `19,429.3` (`29.58%`) | `40,201.1` (`61.19%`) | `true` |
| `v7:l8` | `4,194,322` (`+18 B`) | `18,082.2` (`27.52%`) | `34,485.5` (`52.49%`) | `true` |
| `v7:ultra` | `4,194,322` (`+18 B`) | `17,552.4` (`26.72%`) | `40,136.9` (`61.10%`) | `true` |
| `zstd:3` | `4,194,410` (`+106 B`) | `7,703.0` (`11.73%`) | `66,182.3` (`100.74%`) | `true` |
| `br:11` | `4,194,313` (`+9 B`) | `2.4` (`0.00%`) | `32,212.1` (`49.03%`) | `true` |
| `lz4:1` | `4,194,571` (`+267 B`) | `5,386.8` (`8.20%`) | `62,329.9` (`94.88%`) | `true` |
| `lzfse:1` | `4,235,899` (`+41,595 B`) | `294.7` (`0.45%`) | `1,132.4` (`1.72%`) | `true` |

## 6. Top Phase 10 Research Targets Revealed by `holdout-v4`

1. **`difft_x64_archive.tar.gz` (`+670 KB`, `+7.07%`) & raw-bailout heuristic:** Why did `v7:auto` pass through raw when `zstd:3` compressed `10.15 → 9.48 MB`?
2. **`excl. ml_tensors` fast speed gap (`668.8/2,347.3` vs `z3 818.5/2,728.0`) & median file `+0.26%`:** Small text (`logs_jsonl`, `source_code`, `prose`), `tables_csv_tsv` (`626/2,356` vs `1,259/3,782`), and `bin_wasm` (`+0.45%`, `1/7`).
3. **Dense `excl. audio_pcm` gap (`+0.30%` at `v7:ultra`) & decode speed (`190.3` vs `456.5 MB/s`):** `skimg_astronaut_GRAY_hog_*.npy` (`+347 KB`!), `sakila_master.db` (`+131 KB`), small-file `BwtCm` penalty (`source_code +10.8%`), and `BwtCm` decode throughput.
4. **Small raster headers (`oiio_g08*.bmp`, `pillow_16_bit_binary.pgm`)** & **peak RSS on `988 MB` tensors (`7.89 GiB` in-memory)**.

## Raw Artifacts

All raw CSVs, MD summaries, Section 7 JSONs, `holdout_v4_audit.json`, and `environment.txt` are archived in `lab/realworld/v7_bench/evidence/phase9/holdout_v4/`.
