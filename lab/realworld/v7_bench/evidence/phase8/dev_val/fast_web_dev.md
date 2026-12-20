
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `67875.2` MB/s, write ST `135585.0` MB/s, `memcpy` MT(1) `67875.2` MB/s, write MT `135585.0` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| web_dev | `lz4:1` | 8 | 12842521 | 3261739 | 3.937 | 1104.57 | 6803.23 | 10.0% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| web_dev | `lzfse:1` | 8 | 12842521 | 2006126 | 6.402 | 217.78 | 3357.92 | 4.9% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| web_dev | `v7:auto` | 8 | 12842521 | 2001708 | 6.416 | 709.07 | 3435.28 | 5.1% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| web_dev | `zlib:6` | 8 | 12842521 | 2000642 | 6.419 | 96.70 | 2368.34 | 3.5% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| web_dev | `zstd:3` | 8 | 12842521 | 2035610 | 6.309 | 806.09 | 2845.75 | 4.2% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 8 (8/0) | -1.67% | -1.67% | 7/8 / 0 / 0 | -2.05% / -0.37% / +0.56% / +2.31% | -0.55% |
