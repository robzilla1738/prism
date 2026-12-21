
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `68452.2` MB/s, write ST `139592.0` MB/s, `memcpy` MT(1) `68452.2` MB/s, write MT `139592.0` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| web_hold | `lz4:1` | 6 | 4063262 | 1026379 | 3.959 | 1147.77 | 6001.86 | 8.8% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `lzfse:1` | 6 | 4063262 | 625243 | 6.499 | 228.59 | 3344.48 | 4.9% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `v7:auto` | 6 | 4063262 | 622512 | 6.527 | 752.73 | 2878.85 | 4.2% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `zstd:3` | 6 | 4063262 | 629987 | 6.450 | 876.50 | 2665.60 | 3.9% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 6 (6/0) | -1.19% | -1.19% | 3/6 / 0 / 0 | -2.19% / -0.28% / +0.81% / +1.01% | -0.59% |
