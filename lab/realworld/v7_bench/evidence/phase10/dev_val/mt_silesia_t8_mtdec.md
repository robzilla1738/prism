
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `71662.4` MB/s, write ST `136805.5` MB/s, `memcpy` MT(8) `108254.6` MB/s, write MT `215552.6` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| silesia | `v7:auto` | 1 | 211938580 | 66032534 | 3.210 | 2741.13 | 6320.42 | 5.8% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `zstd:3` | 1 | 211938580 | 66209343 | 3.201 | 2813.40 | 1889.90 | 1.7% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 1 (1/0) | -0.27% | -0.27% | 1/1 / 0 / 0 | -0.27% / -0.27% / -0.27% / -0.27% | - |
