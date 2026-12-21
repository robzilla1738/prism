# `holdout-v7` Sealed Real-World Evaluation Corpus

> **QUARANTINE / SEAL RULE:** `holdout-v7` is **100% SEALED** until `phase12-checkpoint` is committed, tagged, and pushed. Zero Prism binaries, CLI tools, or automated research scripts may read `target/holdout-v7-data/` prior to the one-shot frozen checkpoint evaluation.

## Summary
- **Files:** `233` unique real files (`<= 4 MiB`: `160`, `> 4 MiB`: `73`, `<= 8 MiB`: `176`), **`dup_urls = 0`**, **`extra_files = 0`**, **`233/233` SHA-256 + byte-size verified** in `target/holdout-v7-data/`.
- **Total bytes:** `5,645,211,122 B` (**`5.258 GiB`**)
  - **`ml_tensors` (`7` models):** `2,880,854,344 B` (**`2.683 GiB`**, **`51.0%`**)
  - **excl. `ml_tensors` (`226` files):** `2,764,356,778 B` (**`2.575 GiB`**, **`49.0%`**)
- **Diversity:** **`22` categories**, **`228` `source_group`s**, **`113` fresh providers**, permissive/PD licenses only (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `CC-BY-4.0`, `CC0-1.0`, `Unlicense`).
- **Anti-leakage validation (`lab/realworld/v7_bench/fetch_holdout_v7.py --validate-manifest`):**
  - **`0` collisions** against **`14` prior manifests** (all dev suites + `holdout-v1..v6`) and **`12` local directories** (`1,272` SHA-256s, `1,074` URLs, `464` repos, `431` providers), plus manual cross-host slug deduplication dropping older-version npm/GitHub overlaps (`d3`, `katex`, `marked`, `sql.js`, `echarts`, `pdfjs-dist`, `esbuild-wasm`, `prismjs`, `highlight.js`, `onnxruntime-web`, `vega-lite`, `click_that_hood`, `opentelemetry`, `leaflet`, `dayjs`, `normalize.css`, `rxjs`, `animate.css`, `js-yaml`, `luxon`, `materialize-css`, `purecss`, `tachyons`, `immer`, `quill`, `foundation-sites`, `reveal.js`).
- **Note on `databases`:** Contains `2` large SQL dump files (`empdb_load_salary{1,2}.sql`, `75.9 MiB`, MIT `bytebase/employee-sample-database`); fresh permissive binary `.sqlite`/`.db` fixtures not already consumed in `holdout-v1..v6` were unavailable without reusing `chinook`/`northwind`/`sakila` forks.

## Category Breakdown

| Category | Files |
| :--- | ---: |
| `archives_tar` | 6 |
| `audio_pcm` | 12 |
| `bin_arm64` | 21 |
| `bin_wasm` | 6 |
| `bin_x86_64` | 20 |
| `databases` | 2 |
| `docs_compressed` | 14 |
| `financial_ts` | 6 |
| `geojson_gis` | 9 |
| `incompressible` | 5 |
| `logs_jsonl` | 8 |
| `ml_tensors` | 7 |
| `multilingual_utf8` | 8 |
| `numeric_arrays` | 7 |
| `prose` | 8 |
| `raster_raw` | 8 |
| `scientific_med_ind` | 10 |
| `source_code` | 16 |
| `tables_csv_tsv` | 14 |
| `web_css_js_min` | 29 |
| `web_html` | 8 |
| `web_json` | 9 |

## Acquisition & Validation
```bash
python3 lab/realworld/v7_bench/fetch_holdout_v7.py \
  --manifest lab/realworld/holdout-v7/manifest.tsv \
  --out-dir target/holdout-v7-data
```
