# Prism Scientific Frontier Baseline (`PZS\x07`, Phases 4–7 Audited from Raw CSVs)

> Generated solely by `lab/realworld/v7_bench/audit_frontier.py` directly from committed raw CSV/JSON artifacts under `lab/realworld/v7_bench/evidence/phase{4,5,6,7}/`. Zero prose-copied numbers.
> **Reclassification notice (Phase 8):** `holdout-v1` (Phase 5, `92ee1ec`) and `holdout-v2` (Phase 7, `bcc4d33`) are preserved here as historical frozen evaluations, and their corpora are now **development/validation data** for Phase 8+. Future unseen claims require fresh sealed `holdout-v3`.

## 1. Phase 4 → 7 Dev Progression (`realworld_only`, ex-`dev_extra`)

| Phase | Fast `v7:auto` vs `zstd:3` (B, Δ%, sm / se / j) | Fast `v7:auto` enc/dec MB/s | Ultra `v7:ultra` vs `br:11` (B, Δ%, sm / se / j) | Ultra `v7:ultra` vs `zstd:22` (sm / se / j) | `v7:l8` vs `br:11` (Δ%, sm / j) |
|---|---|---|---|---|---|
| `phase4` | 71,867,723 (-5.30%), 32/47 / 12 / 6 | 386.32 / 1,502.40 | 4,994,005 (-27.20%), 32/46 / 32 / 20 | 40/46 / 32 / 5 | - |
| `phase5` | 72,040,288 (-5.07%), 32/47 / 14 / 13 | 418.02 / 1,873.29 | 4,866,740 (-29.06%), 42/46 / 42 / 20 | 46/46 / 45 / 8 | -26.60%, 31/46 / 21 |
| `phase6` | 72,064,308 (-5.04%), 32/47 / 19 / 14 | 402.91 / 1,816.92 | 4,918,275 (-28.31%), 41/46 / 41 / 20 | 46/46 / 45 / 8 | -26.60%, 32/46 / 21 |
| `phase7` | 71,553,106 (-5.71%), 42/47 / 19 / 15 | 423.45 / 1,936.42 | 4,907,186 (-28.47%), 42/46 / 42 / 20 | 46/46 / 45 / 10 | -26.52%, 32/46 / 21 |

## 2. Historical Frozen Unseen Evaluations (`holdout-v1` & `holdout-v2`)

| Corpus / Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Wt Cat Δ% | Cand Enc / Dec MB/s | Base Enc / Dec MB/s | sm / se / joint / 10× |
|---|---:|---:|---:|---:|---:|---:|
| `holdout-v1` `v7:auto` vs `zstd:3` | 40 (40/0) | -9.03% | -2.67% | 192.72 / 775.09 | 439.33 / 1,710.79 | 9/40 / 0 / 0 / 0 |
| `holdout-v1` `v7:ultra` vs `br:11` | 40 (40/0) | -3.83% | -0.76% | 6.97 / 104.63 | 0.88 / 493.63 | 12/40 / 12 / 1 / 0 |
| `holdout-v1` `v7:ultra` vs `zstd:22` | 40 (40/0) | -8.52% | -6.13% | 6.97 / 104.63 | 4.48 / 1,571.09 | 30/40 / 26 / 0 / 0 |
| `holdout-v2` `v7:auto` vs `zstd:3` | 124 (123/1) | -1.04% | -3.63% | 620.85 / 1,671.53 | 714.57 / 2,487.73 | 53/124 / 10 / 0 / 0 |
| `holdout-v2` `v7:l6` vs `zstd:3` | 124 (123/1) | -1.87% | -4.75% | 416.86 / 1,640.96 | 714.57 / 2,487.73 | 63/124 / 3 / 1 / 0 |
| `holdout-v2` `v7:l8` vs `br:11` | 99 (99/0) | -1.97% | +0.66% | 3.64 / 625.23 | 0.85 / 413.14 | 21/99 / 21 / 15 / 0 |
| `holdout-v2` `v7:ultra` vs `br:11` | 99 (99/0) | -3.09% | -1.20% | 4.73 / 307.06 | 0.85 / 413.14 | 36/99 / 36 / 15 / 0 |
| `holdout-v2` `v7:ultra` vs `zstd:22` | 99 (99/0) | -9.05% | -7.64% | 4.73 / 307.06 | 6.76 / 1,662.92 | 73/99 / 54 / 0 / 0 |

## 3. Diagnostic Deep-Dive (Section 2 Mandatory Checks)

- **Why `v7:auto` scored `0/124` strict joint wins vs `zstd:3` on `holdout-v2`:** `smaller=53`, `enc_faster=20`, `dec_faster=42`, `size_enc=10`, `size_dec=9`, `enc_dec=4`, `strict_joint=0`, `n_fail=1` (`owid_co2_data.csv`).
- **Dev-vs-Unseen gap (`v7:auto` vs `zstd:3`):** Phase 7 dev RW `47` files: `15/47` joint (`42/47` smaller, `-5.71%`) vs `holdout-v1` `0/40` joint vs `holdout-v2` `0/124` joint.
- **Dev-vs-Unseen gap (`v7:ultra` vs `br:11`):** Phase 7 dev RW `46` files: `42/46` smaller / `20/46` joint vs `holdout-v1` `12/40` / `1/40` vs `holdout-v2` `36/99` / `15/99`.
- **`v7:l8` vs `br:11` audio dependence (`holdout-v2`, 99 files):** WITH `audio_pcm` = -1.97% byte-weighted (`21/99` smaller, `15/99` joint); **EXCLUDING `audio_pcm` (`91` files)** = **`+0.82%`** (eq-cat `+1.54%`), **`13/91` smaller, `7/91` joint**!
- **`v7:ultra` vs `br:11` audio dependence (`holdout-v2`, 99 files):** WITH `audio_pcm` = -3.09% (`36/99` smaller, `15/99` joint); **EXCLUDING `audio_pcm` (`91` files)** = **`-0.63%`** (eq-cat `-0.45%`), **`28/91` smaller, `7/91` joint**!
- **Historical decoder failures:**
  1. `owid_co2_data.csv` (`15,242,657 B`, `fast_holdout_v2.csv`): BOTH `v7:auto` and `v7:l6` recorded `roundtrip_ok=false` on frozen `phase7-checkpoint` (`bcc4d33`, `table_v2.rs:2952 EqMask dispatch`). Subsequently fixed in `effd225` (plus 2 latent `table_v2` bugs).
  2. `usgs_eq_2025_01.csv` (CI-provenance historical bug from `bench_v7.yml` run `50675057800`, not present in `phase5` in-mem CSV): stdin `--v7` streaming decode failed (`truncated varint`) due to `records.rs` `DecCol::CopyPrev` double-advancing `DecCol::Raw::pos`. Fixed in `f188785` and verified `92/92` CLI SHA-256 on all 3 cross-arch runners (`bench_v7.yml` `50676185142`).

## 4. `holdout-v2` Ablations (Excl. Largest File & Excl. Each Category)

### `v7:auto` vs `zstd:3` (124 files)
- Excl. largest (`cifar10_binary_archive.tar.gz`, 170,052,171 B, `incompressible`): Δ `-1.31%`, eq-cat `-3.62%`, sm `52/123`, se `9/123`, joint `0/123`.

| Excluded Category | Files Left | Byte-Wtd Δ% | Eq-Cat Δ% | Smaller | Size+Enc | Joint |
|---|---:|---:|---:|---:|---:|---:|
| `audio_pcm` (-8) | 116 | -0.72% | -2.42% | 45/116 | 2/116 | 0/116 |
| `bin_arm64` (-5) | 119 | -0.42% | -3.43% | 48/119 | 10/119 | 0/119 |
| `bin_wasm` (-3) | 121 | -1.04% | -3.97% | 53/121 | 10/121 | 0/121 |
| `bin_x86_64` (-5) | 119 | -0.71% | -3.63% | 48/119 | 10/119 | 0/119 |
| `docs_compressed` (-7) | 117 | -1.11% | -3.87% | 52/117 | 10/117 | 0/117 |
| `incompressible` (-4) | 120 | -1.64% | -3.87% | 51/120 | 8/120 | 0/120 |
| `large_mixed` (-1) | 123 | -1.17% | -4.06% | 53/123 | 10/123 | 0/123 |
| `logs_jsonl` (-7) | 117 | -1.04% | -3.82% | 48/117 | 10/117 | 0/117 |
| `multilingual_utf8` (-8) | 116 | -1.04% | -3.94% | 53/116 | 10/116 | 0/116 |
| `numeric_arrays` (-14) | 110 | -2.11% | -3.93% | 46/110 | 10/110 | 0/110 |
| `prose` (-8) | 116 | -1.04% | -3.88% | 53/116 | 10/116 | 0/116 |
| `raster_raw` (-9) | 115 | -1.03% | -2.80% | 46/115 | 10/115 | 0/115 |
| `source_code` (-12) | 112 | -1.04% | -3.87% | 51/112 | 10/112 | 0/112 |
| `tables_csv_tsv` (-9) | 115 | -0.88% | -2.79% | 47/115 | 10/115 | 0/115 |
| `web_css_js_min` (-12) | 112 | -1.04% | -3.89% | 53/112 | 10/112 | 0/112 |
| `web_html` (-5) | 119 | -1.04% | -3.88% | 52/119 | 10/119 | 0/119 |
| `web_json` (-7) | 117 | -1.04% | -3.71% | 49/117 | 10/117 | 0/117 |

### `v7:l8` vs `br:11` (99 files `<= 8 MiB`)
- Excl. largest (`stripe_openapi3.json`, 8,317,513 B, `web_json`): Δ `-1.95%`, eq-cat `+0.92%`, sm `20/98`, se `20/98`, joint `15/98`.

| Excluded Category | Files Left | Byte-Wtd Δ% | Eq-Cat Δ% | Smaller | Size+Enc | Joint |
|---|---:|---:|---:|---:|---:|---:|
| `audio_pcm` (-8) | 91 | +0.82% | +1.54% | 13/91 | 13/91 | 7/91 |
| `bin_arm64` (-3) | 96 | -1.91% | +0.96% | 18/96 | 18/96 | 12/96 |
| `bin_wasm` (-3) | 96 | -2.03% | +0.04% | 21/96 | 21/96 | 15/96 |
| `bin_x86_64` (-3) | 96 | -2.33% | +0.60% | 21/96 | 21/96 | 15/96 |
| `docs_compressed` (-6) | 93 | -2.63% | +0.42% | 21/93 | 21/93 | 15/93 |
| `logs_jsonl` (-7) | 92 | -2.01% | -0.08% | 21/92 | 21/92 | 15/92 |
| `multilingual_utf8` (-8) | 91 | -2.02% | +0.42% | 21/91 | 21/91 | 15/91 |
| `numeric_arrays` (-3) | 96 | -3.97% | +0.61% | 19/96 | 19/96 | 15/96 |
| `prose` (-8) | 91 | -2.35% | +0.47% | 21/91 | 21/91 | 15/91 |
| `raster_raw` (-9) | 90 | -1.90% | +1.31% | 16/90 | 16/90 | 11/90 |
| `source_code` (-12) | 87 | -2.02% | +0.05% | 21/87 | 21/87 | 15/87 |
| `tables_csv_tsv` (-6) | 93 | -1.23% | +2.88% | 19/93 | 19/93 | 15/93 |
| `web_css_js_min` (-12) | 87 | -2.19% | +0.31% | 21/87 | 21/87 | 15/87 |
| `web_html` (-5) | 94 | -2.01% | -0.48% | 21/94 | 21/94 | 15/94 |
| `web_json` (-6) | 93 | -1.98% | +0.78% | 20/93 | 20/93 | 15/93 |

### `v7:ultra` vs `br:11` (99 files `<= 8 MiB`)
- Excl. largest (`stripe_openapi3.json`, 8,317,513 B, `web_json`): Δ `-3.18%`, eq-cat `-1.80%`, sm `36/98`, se `36/98`, joint `15/98`.

| Excluded Category | Files Left | Byte-Wtd Δ% | Eq-Cat Δ% | Smaller | Size+Enc | Joint |
|---|---:|---:|---:|---:|---:|---:|
| `audio_pcm` (-8) | 91 | -0.63% | -0.45% | 28/91 | 28/91 | 7/91 |
| `bin_arm64` (-3) | 96 | -3.04% | -0.97% | 33/96 | 33/96 | 12/96 |
| `bin_wasm` (-3) | 96 | -3.15% | -1.87% | 36/96 | 36/96 | 15/96 |
| `bin_x86_64` (-3) | 96 | -3.43% | -1.29% | 35/96 | 35/96 | 15/96 |
| `docs_compressed` (-6) | 93 | -3.87% | -1.57% | 36/93 | 36/93 | 15/93 |
| `logs_jsonl` (-7) | 92 | -3.13% | -2.07% | 36/92 | 36/92 | 15/92 |
| `multilingual_utf8` (-8) | 91 | -3.14% | -1.46% | 34/91 | 34/91 | 15/91 |
| `numeric_arrays` (-3) | 96 | -5.72% | -1.37% | 34/96 | 34/96 | 15/96 |
| `prose` (-8) | 91 | -2.53% | -0.53% | 28/91 | 28/91 | 15/91 |
| `raster_raw` (-9) | 90 | -3.03% | -0.66% | 31/90 | 31/90 | 11/90 |
| `source_code` (-12) | 87 | -3.11% | -1.37% | 34/87 | 34/87 | 15/87 |
| `tables_csv_tsv` (-6) | 93 | -2.38% | +0.89% | 34/93 | 34/93 | 15/93 |
| `web_css_js_min` (-12) | 87 | -3.39% | -1.78% | 35/87 | 35/87 | 15/87 |
| `web_html` (-5) | 94 | -3.12% | -1.90% | 36/94 | 36/94 | 15/94 |
| `web_json` (-6) | 93 | -3.18% | -1.61% | 34/93 | 34/93 | 15/93 |

## 5. Tail Percentiles & Worst 10 Regressions (`holdout-v2`)

| Comparison | Size Δ% p10 / p50 / p90 / worst | Enc × p10 / p50 / p90 / worst | Dec × p10 / p50 / p90 / worst |
|---|---:|---:|---:|
| `v7:auto` vs `zstd:3` | -14.45% / +0.14% / +2.90% / +30.81% | 0.34 / 0.76 / 1.46 / 0.05 | 0.29 / 0.87 / 1.22 / 0.01 |
| `v7:l8` vs `br:11` | -10.69% / +6.46% / +18.77% / +63.91% | 1.11 / 3.47 / 111.5 / 0.18 | 0.67 / 1.11 / 1.88 / 0.42 |
| `v7:ultra` vs `br:11` | -12.00% / +2.70% / +16.19% / +63.91% | 2.56 / 11.01 / 109.91 / 0.18 | 0.19 / 0.54 / 1.65 / 0.14 |

### Worst 10 Regressions — `v7:auto` vs `zstd:3` (by bytes)

| File | Category | Cand B | Base B | Delta B | Delta % |
|---|---|---:|---:|---:|---:|
| `cifar10_batch_5.bin` | `numeric_arrays` | 29,914,655 | 28,954,619 | +960,036 | +3.32% |
| `cifar10_batch_1.bin` | `numeric_arrays` | 29,856,904 | 28,921,971 | +934,933 | +3.23% |
| `cifar10_batch_3.bin` | `numeric_arrays` | 29,872,588 | 28,969,403 | +903,185 | +3.12% |
| `cifar10_batch_2.bin` | `numeric_arrays` | 29,854,671 | 28,967,514 | +887,157 | +3.06% |
| `cifar10_test_batch.bin` | `numeric_arrays` | 29,801,557 | 28,944,077 | +857,480 | +2.96% |
| `go_1_23_4_src.tar` | `large_mixed` | 25,923,878 | 25,109,537 | +814,341 | +3.24% |
| `go_1_23_4_src_archive.tar.gz` | `incompressible` | 28,177,230 | 27,953,043 | +224,187 | +0.80% |
| `deno_x86_64_archive.zip` | `incompressible` | 50,002,480 | 49,866,726 | +135,754 | +0.27% |
| `fmnist_train_images.idx3` | `numeric_arrays` | 26,661,432 | 26,625,261 | +36,171 | +0.14% |
| `nist_fips_186_5.pdf` | `docs_compressed` | 1,603,274 | 1,569,855 | +33,419 | +2.13% |

### Worst 10 Regressions — `v7:ultra` vs `br:11` (by %)

| File | Category | Cand B | Base B | Delta B | Delta % |
|---|---|---:|---:|---:|---:|
| `f538_avengers.csv` | `tables_csv_tsv` | 11,082 | 6,761 | +4,321 | +63.91% |
| `f538_airline_safety.csv` | `tables_csv_tsv` | 1,505 | 1,019 | +486 | +47.69% |
| `vega_barley.json` | `web_json` | 1,037 | 778 | +259 | +33.29% |
| `normalize.css` | `web_css_js_min` | 1,803 | 1,398 | +405 | +28.97% |
| `apache_license_2.html` | `web_html` | 8,824 | 7,083 | +1,741 | +24.58% |
| `imazen_core_4bit.bmp` | `raster_raw` | 709 | 570 | +139 | +24.39% |
| `loghub_healthapp_2k.log` | `logs_jsonl` | 14,644 | 12,099 | +2,545 | +21.03% |
| `imazen_core_8bit.bmp` | `raster_raw` | 1,275 | 1,059 | +216 | +20.40% |
| `flac_cc0_15.flac` | `docs_compressed` | 729,940 | 613,936 | +116,004 | +18.90% |
| `loghub_hpc_2k.log` | `logs_jsonl` | 21,492 | 18,432 | +3,060 | +16.60% |

## 6. Cross-Arch Determinism (`bench_v7.yml`, Project-Run CI)

- Bit-exact `v7:*` pairs across Intel Xeon 8573C / AMD EPYC 9V74 / ARM Neoverse-N2: **`310/310`** (`0` mismatches).
- CLI fresh-process SHA-256 passes: `ubuntu-22.04-x86_64` `92/92`, `ubuntu-24.04-x86_64` `92/92`, `ubuntu-24.04-arm64` `92/92`.
- Ubuntu 22.04 `holdout_v1_fast_t4` `zstd:3` skipped (no MT in `libzstd 1.4.8`): `True`.

## 7. Equal-Transform Control (`phase4-checkpoint`) & Statistical Caveats

- **Equal-transform control:** Full per-(group, transform, backend) recomputation is in `frontier_baseline.json` under `equal_transform_control`.
- **Sampling caveat:** `fast_holdout_v2.csv` ran `3r+1w` (`<= 4 MiB`) and `1r+0w` (`> 4 MiB`); `ultra_holdout_v2.csv` ran `1r+0w`; Phase 7 runs carried non-cargo host load (`9–12`). Byte counts and win ratios on sizes are exact and deterministic; throughput metrics on `1r+0w` rows carry single-sample uncertainty.
- **Full machine-readable JSON:** [`frontier_baseline.json`](frontier_baseline.json).
