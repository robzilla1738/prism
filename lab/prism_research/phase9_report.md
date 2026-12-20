# Phase 9 Targeted MDL & Real-`b1837e7` Discovery Report

- Generated: `2026-12-20T22:09:21Z` (`49.8s`)
- Codec: `b1837e7` (`phase8-checkpoint`) via `libprism_ffi.dylib`; reclassified `holdout-v3` **dev/val split** (**zero `holdout-v4` access**)

## L9 (`v7:ultra`) vs L10 (`v7:l10`) Cliff Files (from `evidence/phase8/holdout_v3/`)

| File | Raw B | `L9` B (`vs br:11`) | `L10` B (`vs br:11`) | `L9` - `L10` |
|---|---:|---:|---:|---:|
| `ne_10m_lakes.geojson` | 5,043,554 | 1,330,101 (+30.7%) | 1,043,653 (+2.5%) | **+286,448 B (+27.4%)** |
| `ne_10m_time_zones.geojson` | 3,527,701 | 937,036 (+42.6%) | 666,950 (+1.5%) | **+270,086 B (+40.5%)** |
| `jxl_flower.pgm` | 3,429,233 | 1,472,219 (-27.7%) | 1,357,317 (-33.3%) | **+114,902 B (+8.5%)** |
| `ne_10m_glaciated_areas.geojson` | 5,876,193 | 1,409,238 (+7.4%) | 1,324,340 (+1.0%) | **+84,898 B (+6.4%)** |
| `tailwind_2219.min.css` | 2,934,019 | 99,250 (+36.3%) | 69,521 (-4.5%) | **+29,729 B (+42.8%)** |
| `elastic_state-change.log` | 705,551 | 13,048 (-9.7%) | 12,307 (-14.8%) | **+741 B (+6.0%)** |
| `animate_411.min.css` | 71,750 | 4,012 (-4.9%) | 3,800 (-9.9%) | **+212 B (+5.6%)** |
| `tokio_fs.rs` | 2,824 | 970 (+33.8%) | 789 (+8.8%) | **+181 B (+22.9%)** |
| `elastic_log-cleaner.log` | 1,248 | 345 (+101.8%) | 204 (+19.3%) | **+141 B (+69.1%)** |
| `polars_bin_ffi.rs` | 1,856 | 796 (+33.1%) | 664 (+11.0%) | **+132 B (+19.9%)** |
| `cldr_fi_ca-gregorian.json` | 20,602 | 2,182 (+8.3%) | 2,060 (+2.3%) | **+122 B (+5.9%)** |
| `cldr_he_ca-gregorian.json` | 19,892 | 2,022 (+2.4%) | 1,902 (-3.6%) | **+120 B (+6.3%)** |

## Real-`b1837e7` Transform Experiments (All Headers/Tables Charged, SHA-256 Exact)

| Category | Level | Transform | Status | Dev B (Δ) | Val B (Δ) | Enc/Dec MB/s |
|---|---:|---|---|---:|---:|---:|
| `geojson_gis` | `prism_v7_l3` | `identity` | `kept` | 220,651 (+0.00%) | 155,885 (+0.00%) | 371.6/1409.0 |
| `geojson_gis` | `prism_v7_l3` | `json_key_hoist` | `rejected_dominated` | 220,758 (+0.05%) | 156,752 (+0.56%) | 82.2/34.8 |
| `geojson_gis` | `prism_v7_l3` | `phrase_dict_64` | `kept` | 218,906 (-0.79%) | 150,201 (-3.65%) | 34.4/44.3 |
| `geojson_gis` | `prism_v7_l3` | `geojson_coord_delta` | `kept` | 174,317 (-21.00%) | 141,814 (-9.03%) | 24.8/38.8 |
| `geojson_gis` | `prism_v7_l9` | `identity` | `kept` | 145,828 (+0.00%) | 105,737 (+0.00%) | 2.5/104.4 |
| `geojson_gis` | `prism_v7_l9` | `json_key_hoist` | `rejected_dominated` | 146,250 (+0.29%) | 106,024 (+0.27%) | 2.4/28.3 |
| `geojson_gis` | `prism_v7_l9` | `phrase_dict_64` | `rejected_dominated` | 163,237 (+11.94%) | 112,393 (+6.29%) | 3.9/39.8 |
| `geojson_gis` | `prism_v7_l9` | `geojson_coord_delta` | `rejected_dominated` | 147,332 (+1.03%) | 116,553 (+10.23%) | 2.3/38.7 |
| `geojson_gis` | `prism_v7_l10` | `identity` | `kept` | 144,756 (+0.00%) | 105,121 (+0.00%) | 2.0/81.3 |
| `geojson_gis` | `prism_v7_l10` | `json_key_hoist` | `rejected_dominated` | 144,954 (+0.14%) | 105,447 (+0.31%) | 1.9/26.3 |
| `geojson_gis` | `prism_v7_l10` | `phrase_dict_64` | `rejected_dominated` | 147,278 (+1.74%) | 112,393 (+6.92%) | 3.2/39.1 |
| `geojson_gis` | `prism_v7_l10` | `geojson_coord_delta` | `rejected_dominated` | 147,332 (+1.78%) | 116,553 (+10.88%) | 2.4/39.6 |
| `source_code` | `prism_v7_l3` | `identity` | `kept` | 2,955 (+0.00%) | 4,058 (+0.00%) | 74.2/149.5 |
| `source_code` | `prism_v7_l3` | `phrase_dict_64` | `rejected_dominated` | 3,121 (+5.62%) | 4,350 (+7.20%) | 18.3/37.1 |
| `source_code` | `prism_v7_l3` | `phrase_dict_128` | `rejected_dominated` | 3,121 (+5.62%) | 4,350 (+7.20%) | 21.1/41.0 |
| `source_code` | `prism_v7_l9` | `identity` | `kept` | 2,887 (+0.00%) | 3,925 (+0.00%) | 4.6/60.0 |
| `source_code` | `prism_v7_l9` | `phrase_dict_64` | `rejected_dominated` | 3,298 (+14.24%) | 4,529 (+15.39%) | 2.2/36.7 |
| `source_code` | `prism_v7_l9` | `phrase_dict_128` | `rejected_dominated` | 3,298 (+14.24%) | 4,529 (+15.39%) | 2.3/41.0 |
| `source_code` | `prism_v7_l10` | `identity` | `kept` | 2,764 (+0.00%) | 3,598 (+0.00%) | 3.5/35.7 |
| `source_code` | `prism_v7_l10` | `phrase_dict_64` | `rejected_dominated` | 3,298 (+19.32%) | 4,529 (+25.88%) | 2.3/38.8 |
| `source_code` | `prism_v7_l10` | `phrase_dict_128` | `rejected_dominated` | 3,298 (+19.32%) | 4,529 (+25.88%) | 2.3/40.2 |
| `web_css_js_min` | `prism_v7_l3` | `identity` | `kept` | 19,008 (+0.00%) | 19,342 (+0.00%) | 196.8/572.5 |
| `web_css_js_min` | `prism_v7_l3` | `css_tok_128` | `rejected_dominated` | 19,523 (+2.71%) | 19,948 (+3.13%) | 17.3/42.0 |
| `web_css_js_min` | `prism_v7_l3` | `phrase_dict_64` | `rejected_dominated` | 19,611 (+3.17%) | 19,653 (+1.61%) | 23.6/46.1 |
| `web_css_js_min` | `prism_v7_l3` | `phrase_dict_128` | `rejected_dominated` | 19,787 (+4.10%) | 19,910 (+2.94%) | 22.8/47.2 |
| `web_css_js_min` | `prism_v7_l9` | `identity` | `kept` | 16,882 (+0.00%) | 17,321 (+0.00%) | 4.3/64.1 |
| `web_css_js_min` | `prism_v7_l9` | `css_tok_128` | `rejected_dominated` | 17,923 (+6.17%) | 18,997 (+9.68%) | 3.0/35.8 |
| `web_css_js_min` | `prism_v7_l9` | `phrase_dict_64` | `rejected_dominated` | 18,453 (+9.31%) | 18,617 (+7.48%) | 3.2/40.1 |
| `web_css_js_min` | `prism_v7_l9` | `phrase_dict_128` | `rejected_dominated` | 18,653 (+10.49%) | 18,788 (+8.47%) | 3.0/45.6 |
| `web_css_js_min` | `prism_v7_l10` | `identity` | `kept` | 16,828 (+0.00%) | 17,270 (+0.00%) | 3.6/48.6 |
| `web_css_js_min` | `prism_v7_l10` | `css_tok_128` | `rejected_dominated` | 17,912 (+6.44%) | 18,997 (+10.00%) | 2.9/35.8 |
| `web_css_js_min` | `prism_v7_l10` | `phrase_dict_64` | `rejected_dominated` | 18,453 (+9.66%) | 18,617 (+7.80%) | 3.2/45.2 |
| `web_css_js_min` | `prism_v7_l10` | `phrase_dict_128` | `rejected_dominated` | 18,653 (+10.85%) | 18,788 (+8.79%) | 3.0/48.1 |
| `databases` | `prism_v7_l3` | `identity` | `kept` | 1,878,145 (+0.00%) | 4,794,895 (+0.00%) | 848.0/2032.7 |
| `databases` | `prism_v7_l3` | `sqlite_page_group` | `rejected_dominated` | 2,122,283 (+13.00%) | 4,062,213 (-15.28%) | 572.8/1110.5 |
| `databases` | `prism_v7_l9` | `identity` | `kept` | 1,824,014 (+0.00%) | 3,273,017 (+0.00%) | 1.3/1599.0 |
| `databases` | `prism_v7_l9` | `sqlite_page_group` | `rejected_dominated` | 1,825,402 (+0.08%) | 3,247,411 (-0.78%) | 1.3/832.5 |
| `databases` | `prism_v7_l10` | `identity` | `kept` | 1,824,014 (+0.00%) | 3,273,017 (+0.00%) | 1.2/1671.2 |
| `databases` | `prism_v7_l10` | `sqlite_page_group` | `rejected_dominated` | 1,825,402 (+0.08%) | 3,247,411 (-0.78%) | 1.3/736.8 |
| `archives_tar` | `prism_v7_l3` | `identity` | `kept` | 6,020,152 (+0.00%) | 18,189,475 (+0.00%) | 638.8/2473.6 |
| `archives_tar` | `prism_v7_l3` | `tar_group_by_ext` | `kept` | 5,939,974 (-1.33%) | 17,653,446 (-2.95%) | 555.7/1526.8 |
| `numeric_arrays` | `prism_v7_l3` | `identity` | `kept` | 241,220 (+0.00%) | 201,827 (+0.00%) | 335.3/1537.5 |
| `numeric_arrays` | `prism_v7_l3` | `npy_row_delta_2d` | `rejected_dominated` | 284,941 (+18.12%) | 243,559 (+20.68%) | 21.8/24.1 |
| `bin_wasm` | `prism_v7_l3` | `identity` | `kept` | 188,497 (+0.00%) | 122,972 (+0.00%) | 338.3/1289.6 |
| `bin_wasm` | `prism_v7_l3` | `phrase_dict_64` | `rejected_dominated` | 188,719 (+0.12%) | 128,256 (+4.30%) | 48.6/52.8 |
| `bin_wasm` | `prism_v7_l9` | `identity` | `kept` | 154,854 (+0.00%) | 103,041 (+0.00%) | 2.5/339.7 |
| `bin_wasm` | `prism_v7_l9` | `phrase_dict_64` | `rejected_dominated` | 161,101 (+4.03%) | 105,098 (+2.00%) | 2.8/48.8 |
| `bin_wasm` | `prism_v7_l10` | `identity` | `kept` | 154,854 (+0.00%) | 103,041 (+0.00%) | 2.5/343.5 |
| `bin_wasm` | `prism_v7_l10` | `phrase_dict_64` | `rejected_dominated` | 161,101 (+4.03%) | 105,098 (+2.00%) | 2.8/48.2 |

## Stride & Entropy Signals

- **`geojson_gis`** (`ne_10m_ports.geojson`): `H0=5.0183`, `H1=2.7611`, strides=`{'2': {'plane_gain_bpb': 0.0016, 'delta_gain_bpb': -1.2165}, '4': {'plane_gain_bpb': 0.0035, 'delta_gain_bpb': -1.5118}, '8': {'plane_gain_bpb': 0.0067, 'delta_gain_bpb': -1.6026}, '16': {'plane_gain_bpb': 0.0136, 'delta_gain_bpb': -1.7293}}`
- **`source_code`** (`nvim_minimal.lua`): `H0=5.2287`, `H1=2.5446`, strides=`{'2': {'plane_gain_bpb': 0.0608, 'delta_gain_bpb': -1.3125}, '4': {'plane_gain_bpb': 0.2048, 'delta_gain_bpb': -1.3892}, '8': {'plane_gain_bpb': 0.5975, 'delta_gain_bpb': -1.3485}, '16': {'plane_gain_bpb': 1.0747, 'delta_gain_bpb': -1.5612}}`
- **`web_css_js_min`** (`preact_10.mjs`): `H0=5.2988`, `H1=3.7875`, strides=`{'2': {'plane_gain_bpb': 0.0046, 'delta_gain_bpb': -1.4566}, '4': {'plane_gain_bpb': 0.0164, 'delta_gain_bpb': -1.7038}, '8': {'plane_gain_bpb': 0.036, 'delta_gain_bpb': -1.7058}, '16': {'plane_gain_bpb': 0.0757, 'delta_gain_bpb': -1.7331}}`
- **`databases`** (`nga_NGA_DGIWG_Example_Ft_Belvoir_15_16_v1_0_20SEP2023.gpkg`): `H0=4.0484`, `H1=1.795`, strides=`{'2': {'plane_gain_bpb': 0.0023, 'delta_gain_bpb': -0.3625}, '4': {'plane_gain_bpb': 0.0064, 'delta_gain_bpb': -0.5718}, '8': {'plane_gain_bpb': 0.0129, 'delta_gain_bpb': -0.8981}, '28': {'plane_gain_bpb': 0.0394, 'delta_gain_bpb': -0.8445}, '784': {'plane_gain_bpb': 0.5729, 'delta_gain_bpb': -1.5863}, '4096': {'plane_gain_bpb': 1.5015, 'delta_gain_bpb': -1.9804}}`
- **`archives_tar`** (`caddy_src.tar`): `H0=4.7087`, `H1=3.0419`, strides=`{'2': {'plane_gain_bpb': 0.0024, 'delta_gain_bpb': -1.1684}, '4': {'plane_gain_bpb': 0.0085, 'delta_gain_bpb': -1.2475}, '8': {'plane_gain_bpb': 0.0183, 'delta_gain_bpb': -1.361}, '16': {'plane_gain_bpb': 0.0352, 'delta_gain_bpb': -1.5455}}`
- **`numeric_arrays`** (`quickdraw_cat.npy`): `H0=3.3262`, `H1=2.3569`, strides=`{'2': {'plane_gain_bpb': 0.003, 'delta_gain_bpb': -0.9658}, '4': {'plane_gain_bpb': 0.0089, 'delta_gain_bpb': -1.3934}, '8': {'plane_gain_bpb': 0.0211, 'delta_gain_bpb': -1.5679}, '28': {'plane_gain_bpb': 0.1615, 'delta_gain_bpb': -0.6195}, '784': {'plane_gain_bpb': 1.0723, 'delta_gain_bpb': -1.4645}, '4096': {'plane_gain_bpb': 1.6629, 'delta_gain_bpb': -1.8227}}`
- **`bin_wasm`** (`blake3_js_bg.wasm`): `H0=5.3645`, `H1=3.5133`, strides=`{'2': {'plane_gain_bpb': 0.0062, 'delta_gain_bpb': -1.603}, '4': {'plane_gain_bpb': 0.0206, 'delta_gain_bpb': -1.9573}, '8': {'plane_gain_bpb': 0.046, 'delta_gain_bpb': -1.7576}, '16': {'plane_gain_bpb': 0.0774, 'delta_gain_bpb': -1.7762}}`
