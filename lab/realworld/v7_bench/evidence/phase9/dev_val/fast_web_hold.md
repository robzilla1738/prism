
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `67372.8` MB/s, write ST `142418.8` MB/s, `memcpy` MT(1) `67372.8` MB/s, write MT `142418.8` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| web_hold | `lz4:1` | 6 | 4063262 | 1026379 | 3.959 | 1159.12 | 6111.72 | 9.1% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `lzfse:1` | 6 | 4063262 | 625243 | 6.499 | 226.37 | 3415.94 | 5.1% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `v7:auto` | 6 | 4063262 | 622532 | 6.527 | 763.41 | 2931.38 | 4.4% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `zstd:3` | 6 | 4063262 | 629987 | 6.450 | 866.97 | 2671.88 | 4.0% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 6 (6/0) | -1.18% | -1.18% | 3/6 / 0 / 0 | -2.19% / -0.28% / +0.82% / +1.02% | -0.59% |
