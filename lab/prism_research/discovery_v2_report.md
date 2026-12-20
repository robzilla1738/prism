# Prism Research — Phase 8 Round 2 Discovery Report (Real PZS v7)

- Generated: `2026-12-20T21:14:17Z` (`35.1s`)
- Split hygiene: DEV `23` files (`2,895,833` B) | VAL `16` files (`1,835,722` B) | **zero `holdout-v3` access**
- Real refs: `zstd:3` dev `1,010,883` / val `505,263` | `br:11` dev `771,928` / val `402,356`
- Status counts: `{'kept': 22, 'rejected_dominated': 12, 'rejected_overfit': 3}`
- Pareto (`L3`): `identity`
- Pareto (`L8`): `identity`
- Pareto (`L9`): `identity`

## Generalizable Category Winners (Improved BOTH Dev AND Validation on Real PZS v7)

### `prism_v7_l3`
| Category | Transform | Dev Δ | Val Δ | Dev `new / base` B | Val `new / base` B |
|---|---|---:|---:|---:|---:|
| `multilingual_utf8` | `utf8_cp_id+json_key_hoist` | -11.03% | -5.85% | 143,492 / 161,288 | 133,067 / 141,337 |
| `web_css_js_min` | `phrase_dict_128+utf8_cp_id` | -3.34% | -0.83% | 47,070 / 48,696 | 134,531 / 135,663 |
| `web_html` | `phrase_dict_128` | -5.12% | -3.76% | 27,813 / 29,313 | 26,866 / 27,917 |
| `web_json` | `utf8_cp_id+phrase_dict_64` | -0.91% | -0.92% | 13,789 / 13,915 | 17,951 / 18,118 |

### `prism_v7_l8`
| Category | Transform | Dev Δ | Val Δ | Dev `new / base` B | Val `new / base` B |
|---|---|---:|---:|---:|---:|
| `multilingual_utf8` | `utf8_cp_id` | -1.23% | -0.33% | 132,128 / 133,770 | 114,168 / 114,551 |
| `web_css_js_min` | `utf8_cp_id` | -2.14% | -0.42% | 40,774 / 41,667 | 120,798 / 121,304 |
| `web_html` | `phrase_dict_64+utf8_cp_id` | -0.52% | -1.70% | 24,862 / 24,993 | 23,571 / 23,978 |

### `prism_v7_l9`
- None exceeded both dev (`<-0.5%`) and val (`<-0.2%`) thresholds beyond built-in PZS v7.

## All Experiments

| Gen | Backend | Transform | Status | Dev B | Val B | Enc/Dec MB/s | Reason |
|---:|---|---|---|---:|---:|---:|---|
| G0 | `prism_v7_l3` | `identity` | `kept` | 834,799 | 509,576 | 239.8/1034.7 | baseline |
| G0 | `prism_v7_l3` | `byte_plane_2` | `rejected_dominated` | 1,215,885 | 690,608 | 248.6/809.5 | dev +45.65%, val +35.53% |
| G0 | `prism_v7_l3` | `byte_plane_4` | `rejected_dominated` | 1,297,113 | 852,435 | 287.4/804.0 | dev +55.38%, val +67.28% |
| G0 | `prism_v7_l3` | `byte_plane_8` | `rejected_dominated` | 1,441,750 | 931,865 | 293.0/766.2 | dev +72.71%, val +82.87% |
| G0 | `prism_v7_l3` | `delta_1` | `rejected_dominated` | 1,140,977 | 633,684 | 29.9/26.9 | dev +36.68%, val +24.36% |
| G0 | `prism_v7_l3` | `delta_2` | `rejected_dominated` | 1,217,029 | 712,808 | 30.5/27.5 | dev +45.79%, val +39.88% |
| G0 | `prism_v7_l3` | `delta_4` | `rejected_dominated` | 1,347,828 | 862,019 | 30.5/27.4 | dev +61.46%, val +69.16% |
| G0 | `prism_v7_l3` | `xor_4` | `rejected_dominated` | 1,325,436 | 812,125 | 39.6/26.1 | dev +58.77%, val +59.37% |
| G0 | `prism_v7_l3` | `utf8_plane` | `rejected_dominated` | 1,233,272 | 574,592 | 14.9/58.5 | dev +47.73%, val +12.76% |
| G0 | `prism_v7_l3` | `utf8_cp_id` | `kept` | 887,079 | 502,843 | 15.7/192.2 | specialist: multilingual_utf8: -11.0%/-4.8% |
| G0 | `prism_v7_l3` | `phrase_dict_64` | `kept` | 899,603 | 505,717 | 39.4/71.1 | specialist: web_css_js_min: -2.6%/-0.8%; web_html: -4.8%/-3.6%; web_json: -0.7%/-0.9% |
| G0 | `prism_v7_l3` | `phrase_dict_128` | `kept` | 899,651 | 506,282 | 40.0/73.9 | specialist: web_css_js_min: -3.3%/-0.9%; web_html: -5.1%/-3.8% |
| G0 | `prism_v7_l3` | `phrase_dict_255` | `kept` | 902,374 | 511,495 | 38.4/72.4 | specialist: web_html: -3.9%/-2.5% |
| G0 | `prism_v7_l3` | `json_key_hoist` | `rejected_dominated` | 903,616 | 509,700 | 150.0/255.3 | dev +8.24%, val +0.02% |
| G0 | `prism_v7_l3` | `entropy_split_16k` | `rejected_dominated` | 905,067 | 509,532 | 58.3/1112.2 | dev +8.42%, val -0.01% |
| G1 | `prism_v7_l3` | `utf8_cp_id+phrase_dict_64` | `kept` | 885,031 | 491,910 | 11.6/55.8 | specialist: multilingual_utf8: -10.5%/-9.2%; web_css_js_min: -2.6%/-0.8%; web_html: -4.8%/-3.6%; web_json: -0.9%/-0.9% |
| G1 | `prism_v7_l3` | `utf8_cp_id+phrase_dict_128` | `kept` | 885,083 | 495,150 | 11.7/57.1 | specialist: multilingual_utf8: -10.2%/-7.0%; web_css_js_min: -3.3%/-0.9%; web_html: -5.1%/-3.8% |
| G1 | `prism_v7_l3` | `utf8_cp_id+phrase_dict_255` | `kept` | 887,812 | 500,161 | 11.6/58.8 | specialist: multilingual_utf8: -10.1%/-7.0%; web_html: -3.9%/-2.4% |
| G1 | `prism_v7_l3` | `utf8_cp_id+json_key_hoist` | `kept` | 888,646 | 501,536 | 14.7/127.2 | specialist: multilingual_utf8: -11.0%/-5.9% |
| G1 | `prism_v7_l3` | `phrase_dict_64+utf8_cp_id` | `kept` | 885,485 | 490,602 | 9.6/53.2 | specialist: multilingual_utf8: -10.3%/-10.2%; web_css_js_min: -2.6%/-0.7%; web_html: -4.8%/-3.6% |
| G1 | `prism_v7_l3` | `phrase_dict_64+phrase_dict_128` | `kept` | 905,299 | 510,020 | 24.4/46.1 | specialist: web_html: -2.5%/-1.6% |
| G1 | `prism_v7_l3` | `phrase_dict_64+phrase_dict_255` | `kept` | 907,941 | 514,806 | 24.9/48.3 | specialist: web_html: -1.0%/-0.3% |
| G1 | `prism_v7_l3` | `phrase_dict_64+json_key_hoist` | `kept` | 902,368 | 506,061 | 36.6/63.4 | specialist: web_css_js_min: -2.6%/-0.7%; web_html: -4.8%/-3.6% |
| G1 | `prism_v7_l3` | `phrase_dict_128+utf8_cp_id` | `kept` | 885,765 | 497,730 | 9.7/56.2 | specialist: multilingual_utf8: -10.0%/-5.2%; web_css_js_min: -3.3%/-0.8%; web_html: -5.1%/-3.8% |
| G1 | `prism_v7_l3` | `phrase_dict_128+phrase_dict_64` | `kept` | 902,841 | 506,340 | 29.1/69.9 | specialist: web_css_js_min: -2.7%/-0.8%; web_html: -5.1%/-3.8% |
| G2 | `prism_v7_l8` | `identity` | `kept` | 698,443 | 435,130 | 4.2/521.1 | baseline |
| G2 | `prism_v7_l8` | `utf8_cp_id+phrase_dict_64` | `kept` | 735,255 | 433,550 | 2.9/52.6 | specialist: web_css_js_min: -2.0%/-1.3% |
| G2 | `prism_v7_l8` | `utf8_cp_id+phrase_dict_128` | `kept` | 736,644 | 435,038 | 2.6/44.8 | specialist: web_css_js_min: -1.5%/-1.2% |
| G2 | `prism_v7_l8` | `phrase_dict_64+utf8_cp_id` | `kept` | 735,340 | 433,612 | 2.4/44.3 | specialist: web_css_js_min: -2.0%/-1.3%; web_html: -0.5%/-1.7% |
| G2 | `prism_v7_l8` | `phrase_dict_128+utf8_cp_id` | `kept` | 736,824 | 435,137 | 2.4/45.1 | specialist: web_css_js_min: -1.5%/-1.2% |
| G2 | `prism_v7_l8` | `utf8_cp_id` | `kept` | 736,496 | 433,574 | 2.3/140.4 | specialist: multilingual_utf8: -1.2%/-0.3%; web_css_js_min: -2.1%/-0.4% |
| G2 | `prism_v7_l9` | `identity` | `kept` | 678,360 | 415,006 | 5.7/199.9 | baseline |
| G2 | `prism_v7_l9` | `utf8_cp_id+phrase_dict_64` | `rejected_overfit` | 725,880 | 428,970 | 2.5/42.9 | category overfit multilingual_utf8: -1.2%/+0.6% |
| G2 | `prism_v7_l9` | `utf8_cp_id+phrase_dict_128` | `rejected_overfit` | 728,258 | 430,588 | 2.4/43.0 | category overfit multilingual_utf8: -1.0%/+1.0% |
| G2 | `prism_v7_l9` | `phrase_dict_64+utf8_cp_id` | `rejected_overfit` | 727,454 | 429,146 | 2.3/42.0 | category overfit multilingual_utf8: -1.1%/+0.8% |
| G2 | `prism_v7_l9` | `phrase_dict_128+utf8_cp_id` | `rejected_dominated` | 728,474 | 430,843 | 2.3/41.5 | dev +7.39%, val +3.82% |
| G2 | `prism_v7_l9` | `utf8_cp_id` | `rejected_dominated` | 729,996 | 429,916 | 2.4/142.2 | dev +7.61%, val +3.59% |
