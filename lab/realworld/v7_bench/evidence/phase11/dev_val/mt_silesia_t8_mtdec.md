
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `70761.9` MB/s, write ST `138857.8` MB/s, `memcpy` MT(8) `112756.4` MB/s, write MT `214662.5` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| silesia | `v7:auto` | 1 | 211938580 | 66032534 | 3.210 | 2587.34 | 6201.09 | 5.5% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `zstd:3` | 1 | 211938580 | 66209343 | 3.201 | 2606.66 | 1877.57 | 1.7% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 1 (1/0) | -0.27% | -0.27% | 1/1 / 0 / 0 | -0.27% / -0.27% / -0.27% / -0.27% | - |
