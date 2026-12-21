
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `65413.5` MB/s, write ST `135642.0` MB/s, `memcpy` MT(1) `65413.5` MB/s, write MT `135642.0` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| web_dev | `lz4:1` | 8 | 12842521 | 3261739 | 3.937 | 1109.47 | 6599.87 | 10.1% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| web_dev | `lzfse:1` | 8 | 12842521 | 2006126 | 6.402 | 216.15 | 3323.63 | 5.1% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| web_dev | `v7:auto` | 8 | 12842521 | 1990019 | 6.453 | 763.17 | 3356.02 | 5.1% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| web_dev | `zstd:3` | 8 | 12842521 | 2035610 | 6.309 | 811.71 | 2771.52 | 4.2% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 8 (8/0) | -2.24% | -2.24% | 7/8 / 0 / 0 | -1.92% / -0.49% / +1.03% / +3.64% | -0.55% |
