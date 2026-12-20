# Phase 8 First-Principles MDL & Information-Theoretic Gap Report

- Generated: `2026-12-20T21:07:38Z` in `63.0s`
- Sources: Phase 7 committed CSVs (`dev` suites + reclassified `holdout-v2` failure categories; **zero `holdout-v3` access**)
- Files analyzed: `181` (`<= 256 KiB` exact, larger stratified `4 x 64 KiB`)
- Cross-entropy `mdl_o1/o2/o3` uses a 50/50 interleaved 4 KiB block split with hierarchical Dirichlet backoff so finite-sample bias does not fabricate Order-3 gains.

## Category Summary — Residual Gaps vs `br:11`, `zstd:3`, `zstd:22`

| Category | n | `v7:ultra` vs `br:11` | `v7:l8` vs `br:11` | `v7:auto` vs `zstd:3` | `mdl_o1→o2→o3` bpb | UTF-8 plane Δ bpb | Best Stride Δ bpb | Phrase MDL % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `web_html` | 7 | -0.85% (-0.009 bpb, 2/7) | +1.03% (+0.011 bpb, 1/7) | -1.51% (-0.022 bpb, 3/7) | `3.59→2.59→2.18` | — | +0.028 (s=64) | 27.3% (len 6.8) |
| `web_css_js_min` | 21 | +4.24% (+0.066 bpb, 7/21) | +5.99% (+0.093 bpb, 0/21) | +0.24% (+0.005 bpb, 6/21) | `4.11→3.00→2.74` | — | +0.028 (s=64) | 25.6% (len 7.0) |
| `web_json` | 10 | +1.32% (+0.004 bpb, 5/9) | -0.62% (-0.002 bpb, 2/9) | -2.35% (-0.012 bpb, 6/10) | `2.43→1.56→1.23` | -0.012 | +0.016 (s=64) | 23.0% (len 8.2) |
| `logs_jsonl` | 9 | -39.72% (-0.224 bpb, 2/9) | -39.73% (-0.224 bpb, 2/9) | -59.41% (-0.557 bpb, 7/9) | `2.79→1.25→0.81` | — | +0.015 (s=64) | 35.0% (len 7.5) |
| `source_code` | 13 | -1.20% (-0.017 bpb, 3/13) | +4.37% (+0.060 bpb, 0/13) | +0.04% (+0.001 bpb, 3/13) | `3.47→2.65→2.42` | — | +0.088 (s=64) | 21.6% (len 6.8) |
| `multilingual_utf8` | 8 | +2.39% (+0.056 bpb, 2/8) | +3.95% (+0.092 bpb, 0/8) | +1.27% (+0.037 bpb, 0/8) | `3.06→2.53→2.47` | -0.302 | +0.052 (s=64) | 3.5% (len 6.7) |
| `bin_wasm` | 3 | +8.10% (+0.176 bpb, 0/3) | +9.32% (+0.203 bpb, 0/3) | +1.67% (+0.047 bpb, 0/3) | `4.77→4.51→4.72` | -0.159 | +0.087 (s=64) | 1.9% (len 6.8) |
| `tables_csv_tsv` | 33 | -60.55% (-0.239 bpb, 26/30) | -60.55% (-0.239 bpb, 26/30) | -56.92% (-0.720 bpb, 31/33) | `2.45→1.50→1.08` | -0.022 | +0.008 (s=64) | 2.5% (len 5.8) |
| `audio_pcm` | 10 | -24.23% (-1.372 bpb, 10/10) | -24.23% (-1.372 bpb, 10/10) | -34.66% (-2.353 bpb, 10/10) | `7.29→8.47→9.02` | -0.261 | +0.186 (s=64) | 0.0% (len 2.0) |
| `bin_arm64` | 6 | -4.15% (-0.114 bpb, 4/4) | -3.32% (-0.091 bpb, 4/4) | -6.92% (-0.180 bpb, 6/6) | `5.94→5.84→5.90` | -0.681 | +0.481 (s=64) | 12.8% (len 13.9) |
| `bin_x86_64` | 5 | +0.10% (+0.003 bpb, 1/3) | +1.40% (+0.042 bpb, 0/3) | -3.63% (-0.097 bpb, 5/5) | `4.93→4.67→4.69` | -0.674 | +0.186 (s=64) | 16.6% (len 6.0) |
| `docs_compressed` | 7 | +3.93% (+0.255 bpb, 0/6) | +3.98% (+0.258 bpb, 0/6) | +0.20% (+0.015 bpb, 1/7) | `8.75→9.77→9.83` | -0.210 | +0.045 (s=64) | 2.7% (len 11.1) |
| `incompressible` | 5 | +0.00% (+0.000 bpb, 0/1) | +0.00% (+0.000 bpb, 0/1) | +0.13% (+0.010 bpb, 3/5) | `9.35→10.89→10.90` | -0.117 | +0.045 (s=64) | 0.0% (len 0.0) |
| `large_mixed` | 1 | — | — | +3.24% (+0.049 bpb, 0/1) | `3.50→2.71→2.43` | — | +0.027 (s=64) | 35.8% (len 8.3) |
| `nontable` | 8 | -5.42% (-0.182 bpb, 7/8) | -3.43% (-0.115 bpb, 6/8) | -7.10% (-0.278 bpb, 7/8) | `4.37→4.53→4.73` | -0.084 | +0.069 (s=64) | 5.8% (len 9.2) |
| `numeric_arrays` | 14 | +1.23% (+0.079 bpb, 2/3) | +1.32% (+0.085 bpb, 2/3) | +1.15% (+0.081 bpb, 7/14) | `6.77→8.57→8.83` | -0.186 | +0.045 (s=64) | 0.0% (len 5.4) |
| `numeric_float` | 2 | -33.83% (-1.571 bpb, 2/2) | -33.83% (-1.571 bpb, 2/2) | -42.81% (-2.311 bpb, 2/2) | `6.70→7.73→8.11` | -0.904 | +1.033 (s=64) | 0.1% (len 2.2) |
| `numeric_int` | 1 | -58.68% (-1.353 bpb, 1/1) | -58.68% (-1.353 bpb, 1/1) | -80.78% (-4.005 bpb, 1/1) | `8.07→9.43→10.65` | -0.121 | +1.405 (s=64) | 0.0% (len 0.0) |
| `prose` | 8 | -10.63% (-0.253 bpb, 8/8) | +3.29% (+0.078 bpb, 0/8) | +0.27% (+0.008 bpb, 0/8) | `3.47→2.85→2.49` | -0.029 | +0.015 (s=64) | 20.2% (len 5.4) |
| `raster_raw` | 9 | -8.71% (-0.193 bpb, 5/9) | -8.54% (-0.189 bpb, 5/9) | -16.89% (-0.473 bpb, 7/9) | `5.18→3.20→3.20` | -0.112 | +0.304 (s=64) | 0.0% (len 6.0) |
| `silesia` | 1 | — | — | -1.07% (-0.027 bpb, 1/1) | `4.44→3.67→3.98` | -0.056 | +0.312 (s=64) | 16.2% (len 7.2) |

## Actionable Signals by Team

### Focus Failure Categories (Per-File Worst `v7:ultra` vs `br:11` Gaps)

| File | Category | Split | Raw B | `v7:ultra` - `br:11` | `mdl_o1→o2→o3` | `o2→o3` gain | UTF-8 O1 gain | Stride plane gain | Phrase MDL % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mermaid.min.js` | `web_css_js_min` | `hv2_reclass` | 2,571,838 | +76,073 B (+13.4%, +0.237 bpb) | `4.76→4.04→3.83` | +0.212 | — | +0.016 (s=64) | 22.0% |
| `stripe_openapi3.json` | `web_json` | `hv2_reclass` | 8,317,513 | +31,790 B (+10.4%, +0.031 bpb) | `1.96→1.28→0.98` | +0.300 | — | +0.015 (s=64) | 18.6% |
| `swagger_ui_bundle.js` | `web_css_js_min` | `hv2_reclass` | 1,452,753 | +12,314 B (+3.8%, +0.068 bpb) | `4.32→3.22→2.81` | +0.411 | — | +0.017 (s=64) | 34.0% |
| `onig.wasm` | `bin_wasm` | `hv2_reclass` | 473,151 | +9,675 B (+9.1%, +0.164 bpb) | `4.77→4.51→4.72` | -0.208 | -0.159 | +0.087 (s=64) | 0.8% |
| `harfbuzz_hb.wasm` | `bin_wasm` | `hv2_reclass` | 371,476 | +8,388 B (+6.8%, +0.181 bpb) | `5.08→4.59→4.72` | -0.130 | -0.159 | +0.051 (s=64) | 1.9% |
| `sqlite_lang_expr.html` | `web_html` | `hv2_reclass` | 379,232 | +5,576 B (+12.7%, +0.118 bpb) | `3.16→2.10→1.78` | +0.322 | — | +0.014 (s=64) | 22.3% |
| `f538_avengers.csv` | `tables_csv_tsv` | `hv2_reclass` | 27,638 | +4,321 B (+63.9%, +1.251 bpb) | `3.24→2.82→2.83` | -0.014 | — | +0.121 (s=64) | 16.3% |
| `loghub_bgl_2k.log` | `logs_jsonl` | `hv2_reclass` | 317,150 | +3,438 B (+8.6%, +0.087 bpb) | `3.16→2.00→1.53` | +0.467 | — | +0.011 (s=64) | 28.1% |
| `loghub_hpc_2k.log` | `logs_jsonl` | `hv2_reclass` | 151,178 | +3,060 B (+16.6%, +0.162 bpb) | `3.06→1.85→1.53` | +0.322 | — | +0.036 (s=64) | 39.8% |
| `loghub_mac_2k.log` | `logs_jsonl` | `hv2_reclass` | 319,414 | +3,051 B (+9.2%, +0.076 bpb) | `3.78→2.31→1.43` | +0.879 | — | +0.015 (s=64) | 42.0% |
| `loghub_healthapp_2k.log` | `logs_jsonl` | `hv2_reclass` | 187,456 | +2,545 B (+21.0%, +0.109 bpb) | `2.81→1.44→1.07` | +0.373 | — | +0.027 (s=64) | 33.6% |
| `yoga.wasm` | `bin_wasm` | `hv2_reclass` | 88,658 | +2,515 B (+10.5%, +0.227 bpb) | `4.50→4.19→4.27` | -0.087 | -0.399 | +0.118 (s=64) | 1.9% |
| `pg24225_zh_journey_west.txt` | `multilingual_utf8` | `hv2_reclass` | 81,302 | +2,446 B (+8.1%, +0.241 bpb) | `3.72→3.15→3.18` | -0.027 | -0.538 | +0.077 (s=64) | 5.0% |
| `f538_police_killings.csv` | `tables_csv_tsv` | `hv2_reclass` | 128,942 | +2,133 B (+5.1%, +0.132 bpb) | `3.47→2.98→3.03` | -0.056 | — | +0.026 (s=64) | 15.9% |
| `pg1982_ja_rashomon.txt` | `multilingual_utf8` | `hv2_reclass` | 38,473 | +1,918 B (+16.0%, +0.399 bpb) | `3.63→3.12→3.06` | +0.067 | -0.090 | +0.170 (s=64) | 10.7% |
| `pg43007_ar_arabic_1.txt` | `multilingual_utf8` | `hv2_reclass` | 40,940 | +1,875 B (+16.1%, +0.366 bpb) | `3.20→2.65→2.59` | +0.059 | -0.348 | +0.128 (s=64) | 10.1% |
| `apache_license_2.html` | `web_html` | `hv2_reclass` | 37,486 | +1,741 B (+24.6%, +0.372 bpb) | `3.59→2.72→2.47` | +0.249 | — | +0.099 (s=64) | 21.1% |
| `handlebars.min.js` | `web_css_js_min` | `hv2_reclass` | 88,426 | +1,461 B (+6.5%, +0.132 bpb) | `4.20→3.35→3.25` | +0.104 | — | +0.051 (s=64) | 24.4% |
| `loghub_zookeeper_2k.log` | `logs_jsonl` | `hv2_reclass` | 279,891 | +1,438 B (+9.6%, +0.041 bpb) | `2.79→1.25→0.78` | +0.470 | — | +0.013 (s=64) | 35.0% |
| `pg30774_ru_text_1.txt` | `multilingual_utf8` | `hv2_reclass` | 102,381 | +1,405 B (+5.1%, +0.110 bpb) | `2.92→2.41→2.35` | +0.054 | -0.270 | +0.066 (s=64) | 4.3% |
| `sqlite_json1.html` | `web_html` | `hv2_reclass` | 71,776 | +1,116 B (+7.3%, +0.124 bpb) | `3.71→2.59→2.18` | +0.407 | — | +0.057 (s=64) | 25.9% |
| `loghub_spark_2k.log` | `logs_jsonl` | `hv2_reclass` | 196,268 | +1,104 B (+11.9%, +0.045 bpb) | `2.67→1.13→0.65` | +0.475 | — | +0.017 (s=64) | 35.5% |
| `pg39536_el_greek_1.txt` | `multilingual_utf8` | `hv2_reclass` | 155,734 | +1,081 B (+2.8%, +0.056 bpb) | `2.70→2.13→2.04` | +0.089 | -0.248 | +0.038 (s=64) | 2.6% |
| `pg25328_zh_three_kingdoms_1.txt` | `multilingual_utf8` | `hv2_reclass` | 284,878 | +741 B (+0.6%, +0.021 bpb) | `4.02→3.35→3.48` | -0.132 | -0.542 | +0.024 (s=64) | 1.6% |
| `gin_context.go` | `source_code` | `hv2_reclass` | 38,997 | +735 B (+8.3%, +0.151 bpb) | `3.69→2.81→2.52` | +0.287 | — | +0.103 (s=64) | 22.9% |

## Methodology Limits

- `mdl_o1/o2/o3` measures stationary fixed-order backoff cross-entropy inside 4 KiB interleaved blocks; it captures local Markov predictability, NOT long-range LZ/grammar matches.
- `phrase_net_saved_pct` charges `2 B` per emitted token + `len + 2 B` per dictionary entry, without downstream entropy-coder synergy (BWT/rANS compression of phrase tokens typically amplifies gains further).
- `holdout-v2` rows are formally reclassified as dev-retrospective; future unseen validation must use sealed `holdout-v3`.
