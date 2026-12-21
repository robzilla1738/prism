# Complete Request Profile Summary (`profile_request.py`)

**Timestamp (UTC):** `2026-12-21T12:42:47Z`  
**Device:** `Apple M5 Max` (`applegpu_g17s`, `137.4 GB` unified RAM, `mlx==0.33.0`)  

> Note: `forward_mlx` computes `lm_head` across all `M` tokens during prefill; `lm_head_last_token_f_time_adjusted` reports the realistic serving fraction where only the final prompt token passes through `lm_head`.

## smollm2-135m (`smollm`, `0.269 GB` BF16, `vocab=49152`, `h=576`, `L=30`, tied=True)

### `prefill_m14` (e2e=`2.91 ms`, sum_comp=`4.26 ms`, ratio=`1.47x`, eff_BW=`100 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.136 | 3.2% | 1.033x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 1.153 | 27.0% | 1.370x | 53.1 MB | 19.7% | 56.3 MB | 19.4% |
| `sdpa_kv` | 0.213 | 5.0% | 1.053x | 0.0 MB | 0.0% | 1.6 MB | 0.6% |
| `mlp_gate_up_down` | 1.174 | 27.5% | 1.380x | 159.3 MB | 59.2% | 164.6 MB | 56.6% |
| `elem_norm_rope_silu_add` | 1.108 | 26.0% | 1.351x | 0.1 MB | 0.0% | 10.1 MB | 3.5% |
| `lm_head` | 0.316 | 7.4% | 1.080x | 56.6 MB | 21.0% | 58.0 MB | 20.0% |
| `argmax` | 0.165 | 3.9% | 1.040x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.284 | 6.7% | 1.072x | — | — | — | — |

### `prefill_m128` (e2e=`4.18 ms`, sum_comp=`5.28 ms`, ratio=`1.26x`, eff_BW=`112 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.140 | 2.6% | 1.027x | 0.1 MB | 0.1% | 0.3 MB | 0.1% |
| `qkv_o` | 1.440 | 27.3% | 1.375x | 53.1 MB | 19.7% | 82.6 MB | 17.7% |
| `sdpa_kv` | 0.236 | 4.5% | 1.047x | 0.0 MB | 0.0% | 14.7 MB | 3.2% |
| `mlp_gate_up_down` | 1.813 | 34.3% | 1.523x | 159.3 MB | 59.2% | 207.9 MB | 44.5% |
| `elem_norm_rope_silu_add` | 1.146 | 21.7% | 1.277x | 0.1 MB | 0.0% | 91.8 MB | 19.7% |
| `lm_head` | 0.352 | 6.7% | 1.071x | 56.6 MB | 21.0% | 69.4 MB | 14.9% |
| `argmax` | 0.154 | 2.9% | 1.030x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.241 | 4.7% | 1.049x | — | — | — | — |

### `prefill_m2048` (e2e=`16.94 ms`, sum_comp=`18.22 ms`, ratio=`1.08x`, eff_BW=`203 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.150 | 0.8% | 1.008x | 2.4 MB | 0.9% | 4.7 MB | 0.1% |
| `qkv_o` | 3.003 | 16.5% | 1.197x | 53.1 MB | 19.6% | 524.9 MB | 15.3% |
| `sdpa_kv` | 2.793 | 15.3% | 1.181x | 0.0 MB | 0.0% | 235.9 MB | 6.9% |
| `mlp_gate_up_down` | 6.314 | 34.6% | 1.530x | 159.3 MB | 58.7% | 937.8 MB | 27.3% |
| `elem_norm_rope_silu_add` | 3.696 | 20.3% | 1.254x | 0.1 MB | 0.0% | 1467.6 MB | 42.8% |
| `lm_head` | 2.116 | 11.6% | 1.131x | 56.6 MB | 20.9% | 260.3 MB | 7.6% |
| `argmax` | 0.152 | 0.8% | 1.008x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.230 | 1.4% | 1.014x | — | — | — | — |

### `decode_b1_c128` (e2e=`2.04 ms`, sum_comp=`3.46 ms`, ratio=`1.69x`, eff_BW=`134 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.135 | 3.9% | 1.041x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 0.930 | 26.8% | 1.367x | 53.1 MB | 19.7% | 53.3 MB | 19.5% |
| `sdpa_kv` | 0.292 | 8.4% | 1.092x | 0.0 MB | 0.0% | 3.1 MB | 1.1% |
| `mlp_gate_up_down` | 0.838 | 24.2% | 1.319x | 159.3 MB | 59.2% | 159.6 MB | 58.3% |
| `elem_norm_rope_silu_add` | 0.906 | 26.2% | 1.354x | 0.1 MB | 0.0% | 0.8 MB | 0.3% |
| `lm_head` | 0.214 | 6.2% | 1.066x | 56.6 MB | 21.0% | 56.7 MB | 20.7% |
| `argmax` | 0.148 | 4.3% | 1.045x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.219 | 6.3% | 1.068x | — | — | — | — |

### `decode_b4_c128` (e2e=`2.14 ms`, sum_comp=`3.69 ms`, ratio=`1.72x`, eff_BW=`134 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.144 | 3.9% | 1.041x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 0.995 | 26.9% | 1.369x | 53.1 MB | 19.7% | 54.0 MB | 18.8% |
| `sdpa_kv` | 0.312 | 8.4% | 1.092x | 0.0 MB | 0.0% | 12.3 MB | 4.3% |
| `mlp_gate_up_down` | 0.930 | 25.2% | 1.337x | 159.3 MB | 59.2% | 160.8 MB | 55.9% |
| `elem_norm_rope_silu_add` | 0.865 | 23.4% | 1.306x | 0.1 MB | 0.0% | 2.9 MB | 1.0% |
| `lm_head` | 0.285 | 7.7% | 1.084x | 56.6 MB | 21.0% | 57.0 MB | 19.8% |
| `argmax` | 0.162 | 4.4% | 1.046x | 0.0 MB | 0.0% | 0.4 MB | 0.1% |
| *(serving last-tok `lm_head`)* | 0.264 | 7.2% | 1.077x | — | — | — | — |

## qwen2.5-0.5b (`qwen`, `0.988 GB` BF16, `vocab=151936`, `h=896`, `L=24`, tied=True)

### `prefill_m14` (e2e=`4.00 ms`, sum_comp=`6.55 ms`, ratio=`1.64x`, eff_BW=`257 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.145 | 2.2% | 1.023x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| `qkv_o` | 1.224 | 18.7% | 1.230x | 88.1 MB | 8.9% | 91.9 MB | 9.0% |
| `sdpa_kv` | 0.198 | 3.0% | 1.031x | 0.0 MB | 0.0% | 1.5 MB | 0.2% |
| `mlp_gate_up_down` | 3.004 | 45.9% | 1.848x | 627.6 MB | 63.5% | 639.2 MB | 62.2% |
| `elem_norm_rope_silu_add` | 0.904 | 13.8% | 1.160x | 0.1 MB | 0.0% | 17.3 MB | 1.7% |
| `lm_head` | 0.893 | 13.7% | 1.158x | 272.3 MB | 27.6% | 276.5 MB | 26.9% |
| `argmax` | 0.177 | 2.7% | 1.028x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.718 | 11.3% | 1.127x | — | — | — | — |

### `prefill_m128` (e2e=`8.07 ms`, sum_comp=`8.07 ms`, ratio=`1.00x`, eff_BW=`166 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.145 | 1.8% | 1.018x | 0.2 MB | 0.0% | 0.5 MB | 0.0% |
| `qkv_o` | 1.774 | 22.0% | 1.282x | 88.1 MB | 8.9% | 122.7 MB | 9.2% |
| `sdpa_kv` | 0.218 | 2.7% | 1.028x | 0.0 MB | 0.0% | 14.2 MB | 1.1% |
| `mlp_gate_up_down` | 3.542 | 43.9% | 1.783x | 627.6 MB | 63.5% | 733.7 MB | 54.7% |
| `elem_norm_rope_silu_add` | 1.141 | 14.2% | 1.165x | 0.1 MB | 0.0% | 157.8 MB | 11.8% |
| `lm_head` | 1.059 | 13.1% | 1.151x | 272.3 MB | 27.5% | 311.4 MB | 23.2% |
| `argmax` | 0.185 | 2.3% | 1.023x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.702 | 9.1% | 1.100x | — | — | — | — |

### `prefill_m2048` (e2e=`46.80 ms`, sum_comp=`51.13 ms`, ratio=`1.09x`, eff_BW=`142 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.154 | 0.3% | 1.003x | 3.7 MB | 0.4% | 7.3 MB | 0.1% |
| `qkv_o` | 4.679 | 9.2% | 1.101x | 88.1 MB | 8.9% | 641.8 MB | 9.7% |
| `sdpa_kv` | 3.262 | 6.4% | 1.068x | 0.0 MB | 0.0% | 226.5 MB | 3.4% |
| `mlp_gate_up_down` | 22.844 | 44.7% | 1.808x | 627.6 MB | 63.3% | 2326.3 MB | 35.1% |
| `elem_norm_rope_silu_add` | 8.077 | 15.8% | 1.188x | 0.1 MB | 0.0% | 2524.0 MB | 38.1% |
| `lm_head` | 11.933 | 23.3% | 1.304x | 272.3 MB | 27.5% | 898.3 MB | 13.6% |
| `argmax` | 0.183 | 0.4% | 1.004x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.663 | 1.7% | 1.017x | — | — | — | — |

### `decode_b1_c128` (e2e=`3.10 ms`, sum_comp=`4.90 ms`, ratio=`1.58x`, eff_BW=`320 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.145 | 2.9% | 1.030x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 1.012 | 20.6% | 1.260x | 88.1 MB | 8.9% | 88.4 MB | 8.9% |
| `sdpa_kv` | 0.234 | 4.8% | 1.050x | 0.0 MB | 0.0% | 1.7 MB | 0.2% |
| `mlp_gate_up_down` | 1.744 | 35.6% | 1.552x | 627.6 MB | 63.5% | 628.4 MB | 63.3% |
| `elem_norm_rope_silu_add` | 0.846 | 17.3% | 1.209x | 0.1 MB | 0.0% | 1.3 MB | 0.1% |
| `lm_head` | 0.738 | 15.1% | 1.177x | 272.3 MB | 27.6% | 272.6 MB | 27.5% |
| `argmax` | 0.183 | 3.7% | 1.039x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.700 | 14.4% | 1.168x | — | — | — | — |

### `decode_b4_c128` (e2e=`3.30 ms`, sum_comp=`5.03 ms`, ratio=`1.53x`, eff_BW=`305 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.140 | 2.8% | 1.029x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 1.088 | 21.6% | 1.276x | 88.1 MB | 8.9% | 89.2 MB | 8.9% |
| `sdpa_kv` | 0.290 | 5.8% | 1.061x | 0.0 MB | 0.0% | 6.7 MB | 0.7% |
| `mlp_gate_up_down` | 1.776 | 35.3% | 1.546x | 627.6 MB | 63.5% | 630.9 MB | 62.7% |
| `elem_norm_rope_silu_add` | 0.840 | 16.7% | 1.201x | 0.1 MB | 0.0% | 5.0 MB | 0.5% |
| `lm_head` | 0.720 | 14.3% | 1.167x | 272.3 MB | 27.6% | 273.5 MB | 27.2% |
| `argmax` | 0.174 | 3.5% | 1.036x | 0.0 MB | 0.0% | 1.2 MB | 0.1% |
| *(serving last-tok `lm_head`)* | 0.742 | 14.7% | 1.172x | — | — | — | — |

## smollm2-1.7b (`smollm17b`, `3.423 GB` BF16, `vocab=49152`, `h=2048`, `L=24`, tied=True)

### `prefill_m14` (e2e=`8.96 ms`, sum_comp=`18.42 ms`, ratio=`2.06x`, eff_BW=`391 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.173 | 0.9% | 1.009x | 0.1 MB | 0.0% | 0.1 MB | 0.0% |
| `qkv_o` | 4.281 | 23.2% | 1.303x | 805.3 MB | 23.5% | 816.3 MB | 23.3% |
| `sdpa_kv` | 0.212 | 1.2% | 1.012x | 0.0 MB | 0.0% | 8.3 MB | 0.2% |
| `mlp_gate_up_down` | 12.035 | 65.3% | 2.885x | 2415.9 MB | 70.6% | 2436.6 MB | 69.6% |
| `elem_norm_rope_silu_add` | 0.957 | 5.2% | 1.055x | 0.2 MB | 0.0% | 36.1 MB | 1.0% |
| `lm_head` | 0.598 | 3.2% | 1.034x | 201.3 MB | 5.9% | 202.8 MB | 5.8% |
| `argmax` | 0.162 | 0.9% | 1.009x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.570 | 3.1% | 1.032x | — | — | — | — |

### `prefill_m128` (e2e=`14.57 ms`, sum_comp=`16.41 ms`, ratio=`1.13x`, eff_BW=`284 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.143 | 0.9% | 1.009x | 0.5 MB | 0.0% | 1.0 MB | 0.0% |
| `qkv_o` | 3.449 | 21.0% | 1.266x | 805.3 MB | 23.5% | 906.0 MB | 21.9% |
| `sdpa_kv` | 0.235 | 1.4% | 1.015x | 0.0 MB | 0.0% | 75.5 MB | 1.8% |
| `mlp_gate_up_down` | 10.164 | 61.9% | 2.626x | 2415.9 MB | 70.6% | 2604.7 MB | 63.1% |
| `elem_norm_rope_silu_add` | 1.346 | 8.2% | 1.089x | 0.2 MB | 0.0% | 328.4 MB | 8.0% |
| `lm_head` | 0.919 | 5.6% | 1.059x | 201.3 MB | 5.9% | 214.4 MB | 5.2% |
| `argmax` | 0.157 | 1.0% | 1.010x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.539 | 3.4% | 1.035x | — | — | — | — |

### `prefill_m2048` (e2e=`142.63 ms`, sum_comp=`145.12 ms`, ratio=`1.02x`, eff_BW=`103 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.170 | 0.1% | 1.001x | 8.4 MB | 0.2% | 16.8 MB | 0.1% |
| `qkv_o` | 28.175 | 19.4% | 1.241x | 805.3 MB | 23.5% | 2415.9 MB | 16.4% |
| `sdpa_kv` | 7.529 | 5.2% | 1.055x | 0.0 MB | 0.0% | 1208.0 MB | 8.2% |
| `mlp_gate_up_down` | 88.076 | 60.7% | 2.544x | 2415.9 MB | 70.4% | 5435.8 MB | 36.9% |
| `elem_norm_rope_silu_add` | 14.253 | 9.8% | 1.109x | 0.2 MB | 0.0% | 5251.5 MB | 35.6% |
| `lm_head` | 6.753 | 4.7% | 1.049x | 201.3 MB | 5.9% | 411.0 MB | 2.8% |
| `argmax` | 0.161 | 0.1% | 1.001x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.607 | 0.4% | 1.004x | — | — | — | — |

### `decode_b1_c128` (e2e=`7.94 ms`, sum_comp=`10.34 ms`, ratio=`1.30x`, eff_BW=`435 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.159 | 1.5% | 1.016x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 2.253 | 21.8% | 1.279x | 805.3 MB | 23.5% | 806.1 MB | 23.3% |
| `sdpa_kv` | 0.331 | 3.2% | 1.033x | 0.0 MB | 0.0% | 25.8 MB | 0.7% |
| `mlp_gate_up_down` | 5.989 | 57.9% | 2.378x | 2415.9 MB | 70.6% | 2417.4 MB | 70.0% |
| `elem_norm_rope_silu_add` | 0.926 | 9.0% | 1.098x | 0.2 MB | 0.0% | 2.8 MB | 0.1% |
| `lm_head` | 0.518 | 5.0% | 1.053x | 201.3 MB | 5.9% | 201.4 MB | 5.8% |
| `argmax` | 0.160 | 1.5% | 1.016x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.550 | 5.3% | 1.056x | — | — | — | — |

### `decode_b4_c128` (e2e=`8.35 ms`, sum_comp=`9.79 ms`, ratio=`1.17x`, eff_BW=`425 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.156 | 1.6% | 1.016x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 2.260 | 23.1% | 1.300x | 805.3 MB | 23.5% | 808.5 MB | 22.8% |
| `sdpa_kv` | 0.785 | 8.0% | 1.087x | 0.0 MB | 0.0% | 103.0 MB | 2.9% |
| `mlp_gate_up_down` | 4.986 | 50.9% | 2.038x | 2415.9 MB | 70.6% | 2421.8 MB | 68.3% |
| `elem_norm_rope_silu_add` | 0.908 | 9.3% | 1.102x | 0.2 MB | 0.0% | 10.5 MB | 0.3% |
| `lm_head` | 0.535 | 5.5% | 1.058x | 201.3 MB | 5.9% | 201.7 MB | 5.7% |
| `argmax` | 0.161 | 1.6% | 1.017x | 0.0 MB | 0.0% | 0.4 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 0.522 | 5.3% | 1.056x | — | — | — | — |

## qwen2.5-7b (`qwen7b`, `15.231 GB` BF16, `vocab=152064`, `h=3584`, `L=28`, tied=False)

### `prefill_m14` (e2e=`33.38 ms`, sum_comp=`73.91 ms`, ratio=`2.21x`, eff_BW=`428 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.145 | 0.2% | 1.002x | 0.1 MB | 0.0% | 0.2 MB | 0.0% |
| `qkv_o` | 8.290 | 11.2% | 1.126x | 1644.4 MB | 11.6% | 1662.1 MB | 11.6% |
| `sdpa_kv` | 0.233 | 0.3% | 1.003x | 0.0 MB | 0.0% | 7.2 MB | 0.1% |
| `mlp_gate_up_down` | 61.136 | 82.7% | 5.785x | 11406.4 MB | 80.7% | 11459.4 MB | 80.1% |
| `elem_norm_rope_silu_add` | 1.069 | 1.4% | 1.015x | 0.4 MB | 0.0% | 79.7 MB | 0.6% |
| `lm_head` | 2.836 | 3.8% | 1.040x | 1090.0 MB | 7.7% | 1094.4 MB | 7.7% |
| `argmax` | 0.205 | 0.3% | 1.003x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 2.517 | 3.4% | 1.035x | — | — | — | — |

### `prefill_m128` (e2e=`56.98 ms`, sum_comp=`55.83 ms`, ratio=`0.98x`, eff_BW=`274 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.149 | 0.3% | 1.003x | 0.9 MB | 0.0% | 1.8 MB | 0.0% |
| `qkv_o` | 8.018 | 14.4% | 1.168x | 1644.4 MB | 11.6% | 1805.9 MB | 11.6% |
| `sdpa_kv` | 0.307 | 0.5% | 1.006x | 0.0 MB | 0.0% | 66.1 MB | 0.4% |
| `mlp_gate_up_down` | 40.675 | 72.9% | 3.684x | 11406.4 MB | 80.7% | 11890.9 MB | 76.1% |
| `elem_norm_rope_silu_add` | 2.543 | 4.6% | 1.048x | 0.4 MB | 0.0% | 725.2 MB | 4.6% |
| `lm_head` | 3.933 | 7.0% | 1.076x | 1090.0 MB | 7.7% | 1129.8 MB | 7.2% |
| `argmax` | 0.206 | 0.4% | 1.004x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 2.267 | 4.2% | 1.044x | — | — | — | — |

### `prefill_m2048` (e2e=`545.52 ms`, sum_comp=`599.57 ms`, ratio=`1.10x`, eff_BW=`69 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.185 | 0.0% | 1.000x | 14.7 MB | 0.1% | 29.4 MB | 0.1% |
| `qkv_o` | 59.626 | 9.9% | 1.110x | 1644.4 MB | 11.6% | 4228.1 MB | 11.2% |
| `sdpa_kv` | 16.395 | 2.7% | 1.028x | 0.0 MB | 0.0% | 1057.0 MB | 2.8% |
| `mlp_gate_up_down` | 450.980 | 75.2% | 4.035x | 11406.4 MB | 80.6% | 19157.5 MB | 50.7% |
| `elem_norm_rope_silu_add` | 35.545 | 5.9% | 1.063x | 0.4 MB | 0.0% | 11597.7 MB | 30.7% |
| `lm_head` | 36.632 | 6.1% | 1.065x | 1090.0 MB | 7.7% | 1727.5 MB | 4.6% |
| `argmax` | 0.207 | 0.0% | 1.000x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 2.545 | 0.5% | 1.005x | — | — | — | — |

### `decode_b1_c128` (e2e=`29.55 ms`, sum_comp=`32.75 ms`, ratio=`1.11x`, eff_BW=`479 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.203 | 0.6% | 1.006x | 0.0 MB | 0.0% | 0.0 MB | 0.0% |
| `qkv_o` | 4.095 | 12.5% | 1.143x | 1644.4 MB | 11.6% | 1645.7 MB | 11.6% |
| `sdpa_kv` | 0.359 | 1.1% | 1.011x | 0.0 MB | 0.0% | 7.9 MB | 0.1% |
| `mlp_gate_up_down` | 24.051 | 73.4% | 3.765x | 11406.4 MB | 80.7% | 11410.2 MB | 80.6% |
| `elem_norm_rope_silu_add` | 0.942 | 2.9% | 1.030x | 0.4 MB | 0.0% | 6.1 MB | 0.0% |
| `lm_head` | 2.869 | 8.8% | 1.096x | 1090.0 MB | 7.7% | 1090.3 MB | 7.7% |
| `argmax` | 0.230 | 0.7% | 1.007x | 0.0 MB | 0.0% | 0.3 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 2.486 | 7.7% | 1.083x | — | — | — | — |

### `decode_b4_c128` (e2e=`29.45 ms`, sum_comp=`30.78 ms`, ratio=`1.05x`, eff_BW=`483 GB/s`)

| Stage | Time (ms) | `f_time` | Amdahl `1/(1-f_t)` | Weight Bytes | `f_wbytes` | Total R/W Bytes | `f_rwbytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` | 0.183 | 0.6% | 1.006x | 0.0 MB | 0.0% | 0.1 MB | 0.0% |
| `qkv_o` | 4.138 | 13.4% | 1.155x | 1644.4 MB | 11.6% | 1649.5 MB | 11.6% |
| `sdpa_kv` | 0.492 | 1.6% | 1.016x | 0.0 MB | 0.0% | 31.4 MB | 0.2% |
| `mlp_gate_up_down` | 22.386 | 72.7% | 3.665x | 11406.4 MB | 80.7% | 11421.5 MB | 80.3% |
| `elem_norm_rope_silu_add` | 1.005 | 3.3% | 1.034x | 0.4 MB | 0.0% | 23.1 MB | 0.2% |
| `lm_head` | 2.391 | 7.8% | 1.084x | 1090.0 MB | 7.7% | 1091.2 MB | 7.7% |
| `argmax` | 0.191 | 0.6% | 1.006x | 0.0 MB | 0.0% | 1.2 MB | 0.0% |
| *(serving last-tok `lm_head`)* | 2.241 | 7.3% | 1.079x | — | — | — | — |
