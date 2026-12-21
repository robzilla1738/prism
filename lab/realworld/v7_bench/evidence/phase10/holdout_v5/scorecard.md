# Sealed One-Shot `holdout-v5` Scorecard (`phase10-checkpoint`)

> **UNSEEN SEALED EVALUATION — ONE-SHOT.** Zero Prism runs ever touched `holdout-v5` prior to this frozen evaluation. `inmem_bench_p10` was compiled strictly from `git archive phase10-checkpoint` (`cf63f4a2230190a03e6f65ac9cc511fd78bee1a9`, annotated tag `142df1224ba688c05f50be9936f4d35d6921b8ea`). After this run, `holdout-v5` follows the anti-leakage lifecycle and is retired from future "unseen" claims (future engineering requires `holdout-v6`).

## 1. Environment, Provenance & Integrity

- **Frozen commit / tag:** `cf63f4a2230190a03e6f65ac9cc511fd78bee1a9` / `phase10-checkpoint` (`142df1224ba688c05f50be9936f4d35d6921b8ea`).
- **Corpus:** `lab/realworld/holdout-v5/manifest.tsv` — **`230` real files, `5,758,324,690 B` (`5.363 GiB`), `22` categories, `201` `source_group`s, `95` providers, `2.197 GiB` `excl. ml_tensors`** (`0` collisions vs all 9 prior manifests + 7 local dirs; `230/230` SHA-256 verified).
- **Intra-split overlap note (verbatim from `#351`):** 4 `incompressible` `.tar.gz` release archives share URLs with their extracted `bin_x86_64` members within `holdout-v5` (zero cross-split leakage).
- **Host:** Apple M5 Max (`arm64`, `18` cores, `128 GiB` RAM, macOS `27.2.1`).
- **Load average (uncontended, glass-quiet):** **`{ 2.97 4.27 5.97 }` → `{ 3.04 3.53 4.80 }`** (`active_rustc_cargo: 0`, before and after).
- **64 MiB DRAM ceiling (`--bw-probe-mb 64`):** `fast_le4m` `51,411.3 / 99,765.4 MB/s`, `fast_gt4m` **`67,989.95 / 143,612.58 MB/s`**, `ultra_le8m` `62,599.16 / 108,247.44 MB/s`, `csprng` `65,533.31 / 141,829.43 MB/s` (`rss_floor ≈ 136.8–137.1 MB`).
- **Peak RSS (incl. BW probe floor):** `fast_le4m` `222.1 MB`, `fast_gt4m` **`6.016 GB`** (`670 MB` `hf_mxbai_embed_large.safetensors`, ~9.0× raw — `tensor::compress_stream` still unwired in `router.rs`), `ultra_le8m` `760.8 MB`, `csprng` `191.8 MB`.
- **Integrity:** **`0` failures** (`2,067/2,067` `roundtrip_ok=true`: `230/230` fast = `1,064` rows, `166/166` dense = `996` rows, `1/1` CSPRNG = `7` rows).

## 2. Breakthrough Level Verdict (`docs/MOONSHOT.md` Section 14)

**Honest classification: `Level 1 — Competitive` (strong multi-holdout Level 1; Level 2 NOT yet earned unconditionally vs `zstd:3`).**

- **What IS proven on unseen `5.363 GiB` data (`2.197 GiB` ex-ML):**
  - `v7:auto` beats `zstd:3` on **all 3 axes excluding the largest file** (`-9.55%`, `875.44 > 811.19` enc, `1,999.50 > 1,957.60` dec, `14` j) and on full `ALL230` size (`-9.22%`, eq `-5.33%`) + encode (`893.79 > 847.93`).
  - `v7:auto` beats `lzfse:1` on **all 3 axes** (`-10.33%`, eq `-7.37%`, `p50=-0.70%`, **`4.03×` enc**, **`+24.9%` dec**, `50/230` strict joint).
  - Non-ML joint wins vs `zstd:3` jumped **`3 → 8`** (`8/14` total joint wins are non-ML: `4` `audio_pcm`, `2` `geojson_gis`, `1` `tables_csv_tsv`, `1` `web_json`). Every single-category exclusion stays `-3.36%` to `-10.13%` byte-weighted and `-3.67%` to `-6.05%` eq-cat.
  - Dense `v7:l10` beats `br:11` even **excluding `audio_pcm`** (`-0.13%` byte-weighted, eq `+0.58%`), and beats `zstd:22` by **`-7.60%`** (`116/166` sm).
- **Why Level 2 is NOT claimed yet:** On `ALL230`, `v7:auto` decode trailed `zstd:3` by `3.1%` (`1,872.75` vs `1,933.42 MB/s`); `excl. ml_tensors` (`222` files, `2.197 GiB`) trailed `zstd:3` on speed (`619.77 / 2,175.78` vs `795.18 / 2,673.31`); `p50 = +0.09%`; `v7:ultra` ex-audio is `+0.16%` vs `br:11` @ `260.79` vs `558.85 MB/s` dec.

## 3. Fast Suite (`230/230`, `5,758,324,690 B`, `22` cats, `0` failures)

Splits: `<= 4 MiB` (`144` files, `65.8 MB`, `3r+1w`, shuffled, incl. `zlib:6`), `> 4 MiB` (`86` files, `5.693 GB`, `1r+0w`, shuffled).

| Subset / Pair | Files (Cats) | Cand B | Base B | Byte-Wtd Δ% | Eq-Cat Δ% | Enc MB/s (C/B) | Dec MB/s (C/B) | sm / ef / df / s+e / s+d / j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v7:auto` vs `zstd:3` ALL** | **230 (22)** | **3,491,407,726** | **3,845,859,941** | **-9.22%** | **-5.33%** | **893.79 > 847.93** | 1,872.75 / 1,933.42 | **105 / 39 / 78 / 14 / 48 / 14** |
| **Excl. largest (`hf_mxbai_embed_large`)** | 229 (22) | 2,921,495,174 | 3,229,821,091 | **-9.55%** | **-5.37%** | **875.44 > 811.19** | **1,999.50 > 1,957.60** | 104 / 39 / 78 / 14 / 48 / 14 |
| **Excl. `ml_tensors`** | 222 (21) | 880,723,405 | 911,308,760 | **-3.36%** | **-5.06%** | 619.77 / 795.18 | 2,175.78 / 2,673.31 | 97 / 33 / 72 / 8 / 42 / **8** |
| Excl. `audio_pcm` | 218 (21) | 3,484,296,032 | 3,837,116,167 | -9.19% | -4.70% | 893.51 > 848.60 | 1,871.71 / 1,934.81 | 97 / 35 / 73 / 10 / 43 / 10 |
| Excl. `ml_tensors` + `audio_pcm` | 210 (20) | 873,611,711 | 902,564,986 | -3.21% | -4.38% | 618.56 / 796.40 | 2,173.95 / 2,684.52 | 89 / 29 / 67 / 4 / 37 / 4 |
| `<= 4 MiB` vs `zstd:3` | 144 (17) | 28,063,605 | 29,817,833 | -5.88% | -5.45% | 318.43 / 622.56 | 1,114.64 / 1,921.54 | 52 / 9 / 35 / 3 / 21 / 3 |
| **`<= 4 MiB` vs `zlib:6`** | 144 (17) | 28,063,605 | 30,079,154 | **-6.70%** | **-6.91%** | **318.43 / 52.91 (`6.02×`)** | **1,114.64 / 1,107.02** | 47 / 124 / 81 / 46 / 30 / 29 |
| `> 4 MiB` vs `zstd:3` | 86 (15) | 3,463,344,121 | 3,816,042,108 | -9.24% | -6.21% | 912.86 > 851.49 | 1,887.59 / 1,933.56 | 53 / 30 / 43 / 11 / 27 / 11 |
| **`v7:auto` vs `lzfse:1` ALL** | **230 (22)** | 3,491,407,726 | 3,893,435,066 | **-10.33%** | **-7.37%** | **893.79 / 221.90 (`4.03×`)** | **1,872.75 / 1,499.39 (`+24.9%`)** | **135 / 207 / 64 / 120 / 51 / 50** |
| `v7:auto` vs `lz4:1` ALL | 230 (22) | 3,491,407,726 | 4,503,327,400 | -22.47% | -32.72% | 893.79 / 2,534.23 | 1,872.75 / 15,443.88 | 212 / 3 / 0 / 0 / 0 / 0 |

- Per-file deltas vs `zstd:3`: `p10/p50/p90/worst` = **`-13.30% / +0.09% / +4.57% / +294.47%`** (`10×` = `0`).
- Strict joint wins (`14/230`): `ml_tensors` `6`, `audio_pcm` `4`, `geojson_gis` `2`, `tables_csv_tsv` `1`, `web_json` `1`.
- Excl.-each-category range: `-3.36%` to `-10.13%` byte-weighted, `-3.67%` to `-6.05%` eq-cat (full map in `holdout_v5_audit.json`).

### Fast Per-Category (`v7:auto` vs `zstd:3`)

| Category | n | Raw B | `v7:auto` B | `zstd:3` B | Δ% | Enc (C/B) | Dec (C/B) | sm / j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `archives_tar` | 6 | 340,336,640 | 58,857,267 | 59,270,811 | -0.70% | 854.1 / 900.4 | 3,632.4 / 3,062.5 | 5 / 0 |
| `audio_pcm` | 12 | 10,782,737 | 7,111,694 | 8,743,774 | -18.67% | 1,077.7 / 596.2 | 2,667.1 / 1,400.2 | 8 / 4 |
| `bin_arm64` | 11 | 471,534,096 | 155,731,807 | 175,686,854 | -11.36% | 471.0 / 590.2 | 1,664.5 / 1,790.9 | 11 / 0 |
| `bin_wasm` | 5 | 67,316,192 | 20,075,119 | 19,897,671 | +0.89% | 522.0 / 586.4 | 2,195.6 / 1,686.0 | 1 / 0 |
| `bin_x86_64` | 12 | 451,232,810 | 159,333,748 | 163,913,107 | -2.79% | 453.2 / 554.6 | 1,647.5 / 1,704.4 | 11 / 0 |
| `databases` | 3 | 397,312 | 26,317 | 24,236 | +8.59% | 1,407.9 / 2,249.8 | 4,551.1 / 6,610.8 | 1 / 0 |
| `docs_compressed` | 12 | 23,408,967 | 9,117,095 | 8,988,845 | +1.43% | 1,034.9 / 1,220.3 | 3,948.5 / 3,959.5 | 5 / 0 |
| `financial_ts` | 4 | 649,450 | 42,906 | 69,010 | -37.83% | 266.3 / 1,298.4 | 666.9 / 3,223.1 | 4 / 0 |
| `geojson_gis` | 15 | 119,280,423 | 25,552,777 | 25,799,890 | -0.96% | 538.5 / 577.7 | 2,481.2 / 2,191.3 | 5 / 2 |
| `incompressible` | 5 | 295,019,427 | 294,390,245 | 288,548,090 | +2.02% | 2,975.6 / 1,991.0 | 9,828.0 / 29,731.2 | 2 / 0 |
| `logs_jsonl` | 11 | 40,047,096 | 4,334,975 | 3,948,568 | +9.79% | 541.6 / 1,212.1 | 1,695.4 / 3,641.1 | 2 / 0 |
| `ml_tensors` | 8 | 3,399,154,724 | 2,610,684,321 | 2,934,551,181 | **-11.04%** | **1,289.5 / 888.8** | **1,707.7 / 1,621.9** | **8 / 6** |
| `multilingual_utf8` | 21 | 137,347 | 51,936 | 50,946 | +1.94% | 151.6 / 412.6 | 462.6 / 1,128.6 | 0 / 0 |
| `numeric_arrays` | 2 | 3,087,611 | 2,149,007 | 2,123,115 | +1.22% | 659.5 / 493.1 | 1,872.2 / 1,676.4 | 1 / 0 |
| `prose` | 6 | 813,765 | 197,021 | 197,149 | -0.06% | 549.4 / 680.5 | 1,999.9 / 2,184.6 | 2 / 0 |
| `raster_raw` | 12 | 5,833,194 | 3,211,092 | 3,245,398 | -1.06% | 530.2 / 854.3 | 1,814.3 / 2,023.4 | 3 / 0 |
| `scientific_med_ind` | 10 | 110,853,591 | 109,907,348 | 109,809,163 | +0.09% | 1,716.6 / 1,346.5 | 6,273.3 / 44,892.7 | 0 / 0 |
| `source_code` | 17 | 17,964,629 | 1,265,609 | 1,288,856 | -1.80% | 1,141.9 / 1,418.4 | 3,462.0 / 3,958.9 | 12 / 0 |
| `tables_csv_tsv` | 16 | 44,866,709 | 13,656,797 | 16,029,074 | -14.80% | 154.0 / 380.6 | 476.3 / 1,527.5 | 11 / 1 |
| `web_css_js_min` | 24 | 14,629,359 | 3,626,552 | 3,662,859 | -0.99% | 472.8 / 533.1 | 2,268.6 / 1,921.0 | 5 / 0 |
| `web_html` | 9 | 1,794,138 | 315,456 | 318,449 | -0.94% | 673.4 / 781.1 | 2,577.0 / 2,419.3 | 3 / 0 |
| `web_json` | 9 | 339,184,473 | 11,768,637 | 19,692,895 | -40.24% | 790.9 / 1,898.2 | 2,116.7 / 5,282.8 | 5 / 1 |

### Fast `ml_tensors` Per-File (`8/8` smaller, `6/8` strict joint, `-323.9 MB`)

- `hf_wav2vec2_base_960h.safetensors` (`378 MB`): `-27.93%` (`893.0/1,764.8` vs `298.9/1,359.1`, **`j=yes`**)
- `hf_granite_embed_125m.safetensors` (`249 MB`): `-14.77%` (`1,507.0/1,952.9` vs `1,280.0/1,662.5`, **`j=yes`**)
- `hf_gpt2.safetensors` (`548 MB`): `-10.26%` (`1,628.1/2,107.8` vs `1,197.8/1,736.7`, **`j=yes`**)
- `hf_modernbert_base.safetensors` (`599 MB`): `-10.26%` (`1,611.2/2,037.5` vs `1,109.2/1,637.8`, **`j=yes`**)
- `hf_nomic_embed_v15.safetensors` (`547 MB`): `-10.06%` (`1,512.4/1,897.4` vs `1,081.4/1,514.8`, **`j=yes`**)
- `hf_msmarco_minilm_l12.safetensors` (`133 MB`): `-9.91%` (`1,511.9/1,979.3` vs `1,033.1/1,452.3`, **`j=yes`**)
- Misses on speed only: `hf_mxbai_embed_large.safetensors` (`670 MB`, `-7.49%`, `1,063.0/1,264.4` vs `1,292.1/1,767.7`), `hf_jina_embed_v2_base.safetensors` (`275 MB`, `-7.43%`, `1,060.9/1,313.4` vs `1,277.9/1,775.8`).

### Fast Worst 10 Regressions vs `zstd:3`

- **By bytes:** `incompressible/foundry_v111_linux_amd64.tar.gz` **`+5,681,999 B` (`+4.42%`!)**, `bin_x86_64/foundry_forge_x86_64` `+567,245 B` (`+1.35%`), `logs_jsonl/orc_date2038.jsonl` **`+419,279 B` (`+225.44%`!)**, `qdrant_x86_64_linux.tar.gz` `+190,712 B` (`+0.54%`), `ffmpeg_core.wasm` `+108,620 B` (`+1.15%`), `vite_src.tar` `+79,757 B` (`+0.62%`), `orc_nulls_snappy.jsonl` `+65,634 B` (`+17.09%`), `orc_test_seek.orc` `+64,325 B` (`+3.51%`), `cth_san_diego.geojson` `+35,334 B` (`+2.60%`), `cth_cuba.geojson` `+34,915 B` (`+2.16%`).
- **By %:** `raylib_coin.wav` `+294.47%` (`+8,254 B`), `orc_date2038.jsonl` `+225.44%`, `pb_auxiliary.db` `+179.53%`, `raylib_weird.wav` `+176.72%`, `raylib_boom.wav` `+176.04%`, `sfml_sidebar.bmp` `+103.76%`, `sqlpage.db` `+54.05%`, `assimp_duckCM.tga` `+44.22%`, `sfml_header.bmp` `+21.74%`, `hive_apache_access_2.log` `+18.88%`.

## 4. Dense Suite `<= 8 MiB` (`166/166`, `202,672,866 B`, `19` cats, `0` failures)

| Pair | All 166 Δ% / Eq-Cat | sm / ef / df / j | **EXCL `audio_pcm` (154) Δ% / Eq-Cat** | Ex-aud sm / j | Enc / Dec MB/s (166) |
|---|---:|---:|---:|---:|---:|
| `v7:l8` vs `br:11` | +1.03% / +4.51% | 22 / 155 / 107 / 10 | +2.78% / +5.37% | 16 / 6 | **3.45 / 686.64** (`br` 1.02 / 509.53) |
| **`v7:ultra` vs `br:11`** | **-1.26%** / +0.34% | **54 / 163 / 51 / 14** | `+0.16%` / +0.98% | 48 / 9 | **3.48** / 262.37 (`br` 1.02 / 509.53) |
| **`v7:l10` vs `br:11`** | **-1.51% / -0.03%** | **56 / 163 / 50 / 14** | **`-0.13%`** / +0.58% | 50 / 9 | **3.24** / 189.20 (`br` 1.02 / 509.53) |
| `v7:l8` vs `zstd:22` | -5.21% / -2.02% | 54 / 46 / 5 / 0 | — | — | 3.45 / 686.64 (`z22` 5.54 / 1,809.86) |
| **`v7:ultra` vs `zstd:22`** | **-7.36% / -5.90%** | **115 / 50 / 2 / 0** | — | — | 3.48 / 262.37 |
| **`v7:l10` vs `zstd:22`** | **-7.60% / -6.26%** | **116 / 46 / 3 / 0** | — | — | 3.24 / 189.20 |
| `v7:ultra` vs `zstd:19` | -7.38% / -5.95% | 116 / 39 / 2 / 0 | — | — | 3.48 / 262.37 (`z19` 6.70 / 1,814.52) |

- Dense strict joint wins (`v7:ultra` vs `br:11`, `14/166`): `audio_pcm` `5`, **`bin_x86_64` `4`**, **`bin_arm64` `2`**, `numeric_arrays` `1`, `raster_raw` `1`, `tables_csv_tsv` `1`.
- Unseen dense wins: `financial_ts` `-27.23%`, `audio_pcm` `-11.06%`, `source_code` `-5.53%`, `web_json` `-2.90%` (`5/5`), `tables_csv_tsv` `-2.66%` (`9/15`), `bin_arm64` `-2.21%`, `bin_wasm` `-1.81%` (`2/2`), `bin_x86_64` `-0.84%` (`4/4`), `numeric_arrays` `-0.44%`.
- Top dense losses vs `br:11`: `oa_runways.csv` **`+206.9 KB` (`+20.25%`)**, `gpd_qgis_union.shp` `+114.2 KB`, `pypdf_fontsampler.pdf` `+112.0 KB`, `orc_test_seek.orc` `+98.4 KB` (`raw` bailout), `oa_navaids.csv` `+66.7 KB`, `pd_drxfcd_g.csv` `+53.4 KB`, `sfml_logo_big.bmp` `+49.1 KB`, `plotly_2352.min.js` `+44.8 KB`, `oa_regions.csv` `+43.0 KB`, `sharp_fogra.tif` `+40.0 KB`.

## 5. Separate `4 MiB` CSPRNG Control (`seed=20261298`, `5r+1w`)

| Codec | Output B (`Δ`) | Enc MB/s (`% ST BW`) | Dec MB/s (`% ST BW`) | OK |
|---|---:|---:|---:|---|
| `v7:auto` | `4,194,322` (`+18 B`) | `22,555.0` (`34.42%`) | `49,103.9` (`74.93%`) | `true` |
| `v7:l8` | `4,194,322` (`+18 B`) | `20,307.3` (`30.99%`) | `44,131.1` (`67.34%`) | `true` |
| `v7:ultra` | `4,194,322` (`+18 B`) | `21,085.7` (`32.18%`) | `47,617.6` (`72.66%`) | `true` |
| `zstd:3` | `4,194,410` (`+106 B`) | `7,976.5` (`12.17%`) | `69,042.0` (`105.35%`) | `true` |
| `br:11` | `4,194,313` (`+9 B`) | `3.1` (`0.00%`) | `34,989.0` (`53.39%`) | `true` |
| `lz4:1` | `4,194,571` (`+267 B`) | `5,944.4` (`9.07%`) | `69,952.9` (`106.74%`) | `true` |
| `lzfse:1` | `4,235,899` (`+41,595 B`) | `323.4` (`0.49%`) | `1,240.0` (`1.89%`) | `true` |

## 6. Top Phase 11 Research Targets Revealed by `holdout-v5`

1. **`foundry_v111_linux_amd64.tar.gz` (`+5.68 MB`, `+4.42%`) & `orc_test_seek.orc` (`+64 KB` L3 / `+98 KB` L9):** audit remaining raw-bailout misses on partially compressible containers!
2. **Long-distance repetition in `LzFast` (`orc_date2038.jsonl` `+419 KB` / `+225%`, `orc_nulls_snappy.jsonl` `+66 KB` / `+17%`):** investigate larger cross-chunk / LzFast window beyond 256 KiB!
3. **Wire `tensor::compress_stream` / bounded scratch into `router.rs`** (`6.02 GB` RSS on `670 MB` `mxbai` tensor; `8.89 GB` on `988 MB` `Qwen2.5-0.5B`) + close `hf_mxbai`/`hf_jina` (`FP16`/`FP32` non-BF16?) speed gap vs `zstd:3`.
4. **Wide CSVs (`oa_runways.csv` `+207 KB`, `oa_navaids.csv` `+67 KB`, `pd_drxfcd_g.csv` `+53 KB`, `oa_regions.csv` `+43 KB`) at L9/L10** + `tables_csv_tsv` L3 speed (`154/476` vs `381/1,528 MB/s`).
5. **Short WAVs (`raylib_{coin,weird,boom}.wav` `+176%–294%`), small SQLite (`pb_auxiliary.db` `+180%`), `sfml_sidebar.bmp` / `assimp_duckCM.tga`, `foundry_forge_x86_64` (`+567 KB`), and `excl. ml_tensors` L3 speed (`620/2,176` vs `795/2,673`).**

## Raw Artifacts

All raw CSVs, MD summaries, Section 7 JSONs, `holdout_v5_audit.json`, and `environment.txt` are archived in `lab/realworld/v7_bench/evidence/phase10/holdout_v5/`.
