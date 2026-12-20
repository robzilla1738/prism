# Prism Research — Phase 8 Autonomous Discovery Report

- Generated: `2026-12-20T21:08:19Z` (`42.4s`)
- Split hygiene: DEV `17` files (`2,228,224` B) | VAL `16` files (`1,703,392` B) | **zero `holdout-v3` access**
- Backend: `Self-contained Python reversible transforms + zlib:6 proxy coder (every dict/header byte charged); NOT shipped PZS v7 numbers.`
- Status counts: `{'kept': 6, 'rejected_dominated': 19, 'rejected_overfit': 1}`
- Pareto frontier (`kept`): `identity, phrase_dict_128, phrase_dict_255, json_key_hoist, json_key_hoist+phrase_dict_128`

## Per-Category Generalizable Winners (Improved BOTH Dev AND Validation)

| Category | Winning Composition | Dev Δ | Val Δ | Dev `out / base` B | Val `out / base` B |
|---|---|---:|---:|---:|---:|
| `logs_jsonl` | `json_key_hoist+phrase_dict_128` | -8.06% | -4.63% | 24,412 / 26,553 | 31,182 / 32,696 |
| `web_css_js_min` | `phrase_dict_128` | -1.85% | -1.67% | 43,512 / 44,332 | 231,429 / 235,370 |
| `web_html` | `phrase_dict_128` | -3.09% | -2.50% | 25,837 / 26,660 | 25,274 / 25,923 |
| `web_json` | `json_key_hoist` | -4.78% | -1.35% | 14,293 / 15,011 | 15,615 / 15,828 |

## All Experiments (Dev vs Validation Overfit Gate)

| R | Transform | Status | Dev B (ratio) | Val B (ratio) | Exact | Reason |
|---:|---|---|---:|---:|:---:|---|
| 1 | `identity` | `kept` | 706,113 (3.156×) | 418,586 (4.069×) | YES | baseline |
| 1 | `byte_plane_2` | `rejected_dominated` | 838,787 (2.656×) | 594,206 (2.867×) | YES | no aggregate or category win (dev +18.79%, val +41.96%) |
| 1 | `byte_plane_4` | `rejected_dominated` | 973,124 (2.290×) | 765,752 (2.224×) | YES | no aggregate or category win (dev +37.81%, val +82.94%) |
| 1 | `byte_plane_8` | `rejected_dominated` | 1,059,229 (2.104×) | 887,131 (1.920×) | YES | no aggregate or category win (dev +50.01%, val +111.94%) |
| 1 | `delta_1` | `rejected_dominated` | 850,776 (2.619×) | 517,010 (3.295×) | YES | no aggregate or category win (dev +20.49%, val +23.51%) |
| 1 | `delta_2` | `rejected_dominated` | 931,078 (2.393×) | 593,493 (2.870×) | YES | no aggregate or category win (dev +31.86%, val +41.79%) |
| 1 | `delta_4` | `rejected_dominated` | 961,938 (2.316×) | 713,135 (2.389×) | YES | no aggregate or category win (dev +36.23%, val +70.37%) |
| 1 | `xor_4` | `rejected_dominated` | 962,645 (2.315×) | 674,392 (2.526×) | YES | no aggregate or category win (dev +36.33%, val +61.11%) |
| 1 | `nibble_plane` | `rejected_dominated` | 904,712 (2.463×) | 632,583 (2.693×) | YES | no aggregate or category win (dev +28.13%, val +51.12%) |
| 1 | `utf8_plane` | `rejected_dominated` | 804,317 (2.770×) | 436,681 (3.901×) | YES | no aggregate or category win (dev +13.91%, val +4.32%) |
| 1 | `phrase_dict_128` | `kept` | 701,940 (3.174×) | 411,714 (4.137×) | YES | dev -0.59%, val -1.64% (generalizes) |
| 1 | `phrase_dict_255` | `kept` | 703,214 (3.169×) | 415,437 (4.100×) | YES | dev -0.41%, val -0.75% (generalizes) |
| 1 | `json_key_hoist` | `kept` | 704,534 (3.163×) | 418,435 (4.071×) | YES | dev -0.22%, val -0.04% (generalizes) |
| 1 | `bwt32k_mtf` | `rejected_dominated` | 783,138 (2.845×) | 505,782 (3.368×) | YES | no aggregate or category win (dev +10.91%, val +20.83%) |
| 2 | `phrase_dict_255+bwt32k_mtf` | `rejected_overfit` | 759,832 (2.933×) | 473,335 (3.599×) | YES | logs_jsonl overfit (dev -7.8%, val +5.7%) |
| 2 | `utf8_plane+bwt32k_mtf` | `rejected_dominated` | 876,581 (2.542×) | 528,265 (3.224×) | YES | no aggregate or category win (dev +24.14%, val +26.20%) |
| 2 | `utf8_plane+phrase_dict_255` | `kept` | 801,524 (2.780×) | 433,747 (3.927×) | YES | category specialist: logs_jsonl: dev -6.4%/val -4.6%; web_html: dev -1.8%/val -1.5% |
| 2 | `json_key_hoist+phrase_dict_128` | `kept` | 701,320 (3.177×) | 412,016 (4.134×) | YES | dev -0.68%, val -1.57% (generalizes) |
| 2 | `json_key_hoist+bwt32k_mtf` | `rejected_dominated` | 776,136 (2.871×) | 504,309 (3.378×) | YES | no aggregate or category win (dev +9.92%, val +20.48%) |
| 2 | `delta_1+byte_plane_4` | `rejected_dominated` | 1,189,054 (1.874×) | 940,307 (1.812×) | YES | no aggregate or category win (dev +68.39%, val +124.64%) |
| 2 | `delta_2+byte_plane_2` | `rejected_dominated` | 964,354 (2.311×) | 751,023 (2.268×) | YES | no aggregate or category win (dev +36.57%, val +79.42%) |
| 2 | `byte_plane_4+delta_1` | `rejected_dominated` | 1,120,350 (1.989×) | 975,205 (1.747×) | YES | no aggregate or category win (dev +58.66%, val +132.98%) |
| 2 | `byte_plane_8+delta_1` | `rejected_dominated` | 1,225,002 (1.819×) | 1,125,773 (1.513×) | YES | no aggregate or category win (dev +73.49%, val +168.95%) |
| 2 | `xor_4+byte_plane_4` | `rejected_dominated` | 1,109,023 (2.009×) | 922,298 (1.847×) | YES | no aggregate or category win (dev +57.06%, val +120.34%) |
| 2 | `delta_4+byte_plane_4` | `rejected_dominated` | 1,120,388 (1.989×) | 975,257 (1.747×) | YES | no aggregate or category win (dev +58.67%, val +132.99%) |
| 2 | `delta_1+bwt32k_mtf` | `rejected_dominated` | 940,820 (2.368×) | 613,236 (2.778×) | YES | no aggregate or category win (dev +33.24%, val +46.50%) |
