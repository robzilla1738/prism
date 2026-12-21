
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `39774.1` MB/s, write ST `89131.9` MB/s, `memcpy` MT(1) `39774.1` MB/s, write MT `89131.9` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tables_prod | `lz4:1` | 18 | 59230826 | 7665852 | 7.727 | 2538.81 | 12092.24 | 30.4% | 0 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| tables_prod | `lzfse:1` | 18 | 59230826 | 4096684 | 14.458 | 362.86 | 6901.45 | 17.4% | 0 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| tables_prod | `v7:auto` | 18 | 59230826 | 563984 | 105.022 | 695.10 | 1744.70 | 4.4% | 0 | 10/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| tables_prod | `zstd:3` | 18 | 59230826 | 3289115 | 18.008 | 1894.22 | 4760.01 | 12.0% | 0 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 18 (18/0) | -82.85% | -82.85% | 18/18 / 10 / 10 | -96.69% / -84.68% / -74.70% / -69.00% | -82.53% |
