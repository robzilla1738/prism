# Phase 11A Targeted MDL & Real-`cf63f4a` Discovery Report

- Generated: `2026-12-21T00:13:25Z` (`33.1s`)
- Codec: `cf63f4a` (`phase10-checkpoint`) via `target/w-research/release/libprism_ffi.dylib`
- Corpus: formally reclassified `holdout-v5` dev/val split (**zero `holdout-v6` access**)

## 1. Raw-Bailout Container Compressibility Maps (`zlib -3` chunks)

- **`foundry_v111_linux_amd64.tar.gz`** (134,706,136 B, `256 KiB` chunks): `<0.95`: **9**, `0.95..0.99`: **22**, `>=0.99`: 483 | `zlib:3` total saved: **381,051 B** | `h0` min/med/max = `7.6727 / 7.9982 / 7.9994`
- **`orc_test_seek.orc`** (1,898,095 B, `64 KiB` chunks): `<0.95`: **1**, `0.95..0.99`: **5**, `>=0.99`: 23 | `zlib:3` total saved: **11,828 B** | `h0` min/med/max = `7.986 / 7.9931 / 7.9974`

## 2. Real-`cf63f4a` Transform Experiments (100% Headers Charged, SHA-256 Exact)

| Category | Backend | Transform | Status | Dev B (Δ) | Val B (Δ) | Ref (`z3`/`br11`) |
|---|---|---|---|---:|---:|---:|
| `logs_jsonl` | `prism_v7_l3` | `identity` | `baseline` | 605,262 (+0.00%) | 449,721 (+0.00%) | 185,983 / 384,087 |
| `logs_jsonl` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 1,342 (-99.78%) | 421,583 (-6.26%) | 185,983 / 384,087 |
| `logs_jsonl` | `prism_v7_l3` | `jsonl_col_transpose` | `kept` | 233,115 (-61.49%) | 141,048 (-68.64%) | 185,983 / 384,087 |
| `logs_jsonl` | `prism_v7_l9` | `identity` | `baseline` | 604,533 (+0.00%) | 449,721 (+0.00%) | 0 / 0 |
| `logs_jsonl` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 3,668 (-99.39%) | 421,583 (-6.26%) | 0 / 0 |
| `logs_jsonl` | `prism_v7_l9` | `jsonl_col_transpose` | `kept` | 179,947 (-70.23%) | 92,178 (-79.50%) | 0 / 0 |
| `tables_csv_tsv` | `prism_v7_l3` | `identity` | `baseline` | 1,409,105 (+0.00%) | 575,964 (+0.00%) | 1,590,066 / 620,160 |
| `tables_csv_tsv` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 1,409,233 (+0.01%) | 576,093 (+0.02%) | 1,590,066 / 620,160 |
| `tables_csv_tsv` | `prism_v7_l3` | `csv_col_transpose` | `rejected_dominated` | 1,402,390 (-0.48%) | 548,791 (-4.72%) | 1,590,066 / 620,160 |
| `tables_csv_tsv` | `prism_v7_l9` | `identity` | `baseline` | 1,391,668 (+0.00%) | 568,989 (+0.00%) | 1,131,424 / 459,233 |
| `tables_csv_tsv` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 1,391,796 (+0.01%) | 569,118 (+0.02%) | 1,131,424 / 459,233 |
| `tables_csv_tsv` | `prism_v7_l9` | `csv_col_transpose` | `kept` | 1,027,727 (-26.15%) | 432,489 (-23.99%) | 1,131,424 / 459,233 |
| `geojson_gis_shp` | `prism_v7_l3` | `identity` | `baseline` | 652,663 (+0.00%) | 915,870 (+0.00%) | 738,299 / 1,109,717 |
| `geojson_gis_shp` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 652,652 (-0.00%) | 915,592 (-0.03%) | 738,299 / 1,109,717 |
| `geojson_gis_shp` | `prism_v7_l3` | `stride8_delta_plane` | `rejected_dominated` | 671,089 (+2.82%) | 988,651 (+7.95%) | 738,299 / 1,109,717 |
| `geojson_gis_shp` | `prism_v7_l3` | `shp_vertex_delta_plane` | `kept` | 638,440 (-2.18%) | 915,409 (-0.05%) | 738,299 / 1,109,717 |
| `geojson_gis_shp` | `prism_v7_l9` | `identity` | `baseline` | 653,765 (+0.00%) | 923,977 (+0.00%) | 539,524 / 884,734 |
| `geojson_gis_shp` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 653,797 (+0.00%) | 923,996 (+0.00%) | 539,524 / 884,734 |
| `geojson_gis_shp` | `prism_v7_l9` | `stride8_delta_plane` | `kept` | 634,074 (-3.01%) | 909,494 (-1.57%) | 539,524 / 884,734 |
| `geojson_gis_shp` | `prism_v7_l9` | `shp_vertex_delta_plane` | `kept` | 574,676 (-12.10%) | 841,814 (-8.89%) | 539,524 / 884,734 |
| `databases_sqlite` | `prism_v7_l3` | `identity` | `baseline` | 3,592 (+0.00%) | 22,725 (+0.00%) | 1,285 / 22,951 |
| `databases_sqlite` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 3,158 (-12.08%) | 22,842 (+0.51%) | 1,285 / 22,951 |
| `databases_sqlite` | `prism_v7_l3` | `sqlite_page_group` | `rejected_dominated` | 3,671 (+2.20%) | 22,934 (+0.92%) | 1,285 / 22,951 |
| `databases_sqlite` | `prism_v7_l9` | `identity` | `baseline` | 3,592 (+0.00%) | 20,318 (+0.00%) | 1,088 / 18,301 |
| `databases_sqlite` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 3,158 (-12.08%) | 20,433 (+0.57%) | 1,088 / 18,301 |
| `databases_sqlite` | `prism_v7_l9` | `sqlite_page_group` | `rejected_dominated` | 3,671 (+2.20%) | 20,940 (+3.06%) | 1,088 / 18,301 |
| `docs_pdf` | `prism_v7_l3` | `identity` | `baseline` | 1,583,127 (+0.00%) | 0 (+0.00%) | 1,550,244 / 0 |
| `docs_pdf` | `prism_v7_l3` | `pdf_stream_split` | `rejected_dominated` | 1,576,925 (-0.39%) | 0 (+0.00%) | 1,550,244 / 0 |
| `docs_pdf` | `prism_v7_l9` | `identity` | `baseline` | 1,372,312 (+0.00%) | 0 (+0.00%) | 1,260,339 / 0 |
| `docs_pdf` | `prism_v7_l9` | `pdf_stream_split` | `rejected_dominated` | 1,367,764 (-0.33%) | 0 (+0.00%) | 1,260,339 / 0 |
| `audio_wav_u8` | `prism_v7_l3` | `identity` | `baseline` | 11,057 (+0.00%) | 20,671 (+0.00%) | 2,803 / 7,475 |
| `audio_wav_u8` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 2,095 (-81.05%) | 7,346 (-64.46%) | 2,803 / 7,475 |
| `audio_wav_u8` | `prism_v7_l3` | `wav_u8_delta` | `kept` | 2,191 (-80.18%) | 7,822 (-62.16%) | 2,803 / 7,475 |
| `audio_wav_u8` | `prism_v7_l9` | `identity` | `baseline` | 7,514 (+0.00%) | 20,498 (+0.00%) | 2,183 / 6,229 |
| `audio_wav_u8` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 2,903 (-61.37%) | 6,905 (-66.31%) | 2,183 / 6,229 |
| `audio_wav_u8` | `prism_v7_l9` | `wav_u8_delta` | `kept` | 2,751 (-63.39%) | 7,153 (-65.10%) | 2,183 / 6,229 |
| `raster_bmp_idx` | `prism_v7_l3` | `identity` | `baseline` | 34,762 (+0.00%) | 5,958 (+0.00%) | 17,060 / 4,894 |
| `raster_bmp_idx` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 16,425 (-52.75%) | 4,591 (-22.94%) | 17,060 / 4,894 |
| `raster_bmp_idx` | `prism_v7_l9` | `identity` | `baseline` | 22,554 (+0.00%) | 5,958 (+0.00%) | 12,452 / 3,839 |
| `raster_bmp_idx` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 13,272 (-41.15%) | 4,208 (-29.37%) | 12,452 / 3,839 |
| `raster_tga` | `prism_v7_l3` | `identity` | `baseline` | 56,970 (+0.00%) | 146,558 (+0.00%) | 39,502 / 164,232 |
| `raster_tga` | `prism_v7_l3` | `diag_bypass_router` | `diagnostic_probe` | 33,852 (-40.58%) | 146,611 (+0.04%) | 39,502 / 164,232 |
| `raster_tga` | `prism_v7_l3` | `tga_bgr_sub_plane` | `rejected_overfit` | 29,694 (-47.88%) | 209,193 (+42.74%) | 39,502 / 164,232 |
| `raster_tga` | `prism_v7_l9` | `identity` | `baseline` | 38,440 (+0.00%) | 110,499 (+0.00%) | 23,257 / 108,348 |
| `raster_tga` | `prism_v7_l9` | `diag_bypass_router` | `diagnostic_probe` | 23,412 (-39.09%) | 110,545 (+0.04%) | 23,257 / 108,348 |
| `raster_tga` | `prism_v7_l9` | `tga_bgr_sub_plane` | `rejected_overfit` | 23,060 (-40.01%) | 191,747 (+73.53%) | 23,257 / 108,348 |
