# Phase 12A Targeted MDL & Real-`ede8292` Discovery Report

- Generated: `2026-12-21T01:19:46Z` (`19.3s`)
- Codec: `ede8292` (`phase11-checkpoint`) via `target/w-research/release/libprism_ffi.dylib`
- Corpus: formally reclassified `holdout-v6` dev/val split (**zero `holdout-v7` access**)

## 1. Periodic Match-Chain Pathology (`BUG-008`)

- **`pdfjs_issue19517.pdf`** (6,262,577 B): `p1=0.21%`, **`p2=53.52%`**, `p4=53.51%`, longest period-2 run = **`3,336,850 B`** @ offset `2,924,747` (`82ff82ff82ff`)
- **`libsql_fuzzdata5.db`** (7,197,696 B): `p1=47.37%`, **`p2=44.53%`**, `p4=38.38%`, longest period-2 run = **`1,018 B`** @ offset `1,030` (`000000000000`)

## 2. Real-`ede8292` Transform Experiments (100% Headers Charged, SHA-256 Exact)

| Category | Backend | Transform | Status | Dev B (Δ) | Val B (Δ) | Ref (`z3`/`br11`) |
|---|---|---|---|---:|---:|---:|
| `parquet_uncomp` | `prism_v7_l3` | `identity` | `baseline` | 10,870 (+0.00%) | 347,902 (+0.00%) | 6,561 / 361,938 |
| `parquet_uncomp` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 10,922 (+0.48%) | 347,962 (+0.02%) | 6,561 / 361,938 |
| `parquet_uncomp` | `prism_v7_l3` | `stride8_plane` | `rejected_overfit` | 4,451 (-59.05%) | 361,663 (+3.96%) | 6,561 / 361,938 |
| `parquet_uncomp` | `prism_v7_l3` | `stride8_delta_plane` | `rejected_overfit` | 4,813 (-55.72%) | 370,154 (+6.40%) | 6,561 / 361,938 |
| `parquet_uncomp` | `prism_v7_l9` | `identity` | `baseline` | 7,476 (+0.00%) | 347,515 (+0.00%) | 4,454 / 343,941 |
| `parquet_uncomp` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 7,554 (+1.04%) | 347,554 (+0.01%) | 4,454 / 343,941 |
| `parquet_uncomp` | `prism_v7_l9` | `stride8_plane` | `rejected_overfit` | 4,088 (-45.32%) | 353,549 (+1.74%) | 4,454 / 343,941 |
| `parquet_uncomp` | `prism_v7_l9` | `stride8_delta_plane` | `rejected_overfit` | 3,974 (-46.84%) | 364,669 (+4.94%) | 4,454 / 343,941 |
| `fits_scientific` | `prism_v7_l3` | `identity` | `baseline` | 274,837 (+0.00%) | 192,507 (+0.00%) | 239,016 / 205,584 |
| `fits_scientific` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 275,156 (+0.12%) | 192,696 (+0.10%) | 239,016 / 205,584 |
| `fits_scientific` | `prism_v7_l3` | `fits_be_plane` | `kept` | 184,892 (-32.73%) | 179,402 (-6.81%) | 239,016 / 205,584 |
| `fits_scientific` | `prism_v7_l3` | `fits_be_delta_plane` | `kept` | 182,354 (-33.65%) | 184,641 (-4.09%) | 239,016 / 205,584 |
| `fits_scientific` | `prism_v7_l9` | `identity` | `baseline` | 210,558 (+0.00%) | 188,311 (+0.00%) | 161,597 / 180,058 |
| `fits_scientific` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 210,818 (+0.12%) | 188,327 (+0.01%) | 161,597 / 180,058 |
| `fits_scientific` | `prism_v7_l9` | `fits_be_plane` | `kept` | 154,461 (-26.64%) | 167,808 (-10.89%) | 161,597 / 180,058 |
| `fits_scientific` | `prism_v7_l9` | `fits_be_delta_plane` | `kept` | 153,754 (-26.98%) | 174,672 (-7.24%) | 161,597 / 180,058 |
| `tiff_cog_jpeg` | `prism_v7_l3` | `identity` | `baseline` | 724,131 (+0.00%) | 407,173 (+0.00%) | 672,963 / 403,341 |
| `tiff_cog_jpeg` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 724,132 (+0.00%) | 407,329 (+0.04%) | 672,963 / 403,341 |
| `tiff_cog_jpeg` | `prism_v7_l9` | `identity` | `baseline` | 668,342 (+0.00%) | 403,230 (+0.00%) | 661,459 / 388,164 |
| `tiff_cog_jpeg` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 668,365 (+0.00%) | 403,433 (+0.05%) | 661,459 / 388,164 |
| `bin_wasm` | `prism_v7_l3` | `identity` | `baseline` | 265,279 (+0.00%) | 3,081,268 (+0.00%) | 259,890 / 3,032,080 |
| `bin_wasm` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 265,355 (+0.03%) | 3,081,955 (+0.02%) | 259,890 / 3,032,080 |
| `bin_wasm` | `prism_v7_l3` | `wasm_section_split` | `rejected_dominated` | 265,208 (-0.03%) | 3,081,649 (+0.01%) | 259,890 / 3,032,080 |
| `databases_sqlite` | `prism_v7_l3` | `identity` | `baseline` | 477,928 (+0.00%) | 658,380 (+0.00%) | 501,046 / 670,501 |
| `databases_sqlite` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 477,918 (-0.00%) | 658,802 (+0.06%) | 501,046 / 670,501 |
| `databases_sqlite` | `prism_v7_l9` | `identity` | `baseline` | 276,961 (+0.00%) | 436,532 (+0.00%) | 279,342 / 435,170 |
| `databases_sqlite` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 277,183 (+0.08%) | 436,446 (-0.02%) | 279,342 / 435,170 |
| `tables_csv_tsv` | `prism_v7_l3` | `identity` | `baseline` | 916,968 (+0.00%) | 377,627 (+0.00%) | 1,045,641 / 435,417 |
| `tables_csv_tsv` | `prism_v7_l3` | `csv_col_transpose` | `rejected_dominated` | 929,537 (+1.37%) | 354,763 (-6.05%) | 1,045,641 / 435,417 |
| `tables_csv_tsv` | `prism_v7_l9` | `identity` | `baseline` | 619,427 (+0.00%) | 377,173 (+0.00%) | 720,259 / 295,765 |
| `tables_csv_tsv` | `prism_v7_l9` | `csv_col_transpose` | `rejected_dominated` | 680,067 (+9.79%) | 236,157 (-37.39%) | 720,259 / 295,765 |
