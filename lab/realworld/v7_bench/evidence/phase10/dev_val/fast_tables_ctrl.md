
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `65143.7` MB/s, write ST `144631.2` MB/s, `memcpy` MT(1) `65143.7` MB/s, write MT `144631.2` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tables_ctrl | `lz4:1` | 6 | 3938825 | 1273373 | 3.093 | 1002.09 | 5667.72 | 8.7% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| tables_ctrl | `lzfse:1` | 6 | 3938825 | 760414 | 5.180 | 248.20 | 2748.26 | 4.2% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| tables_ctrl | `v7:auto` | 6 | 3938825 | 40148 | 98.108 | 1319.30 | 2996.06 | 4.6% | 0 | 6/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| tables_ctrl | `zstd:3` | 6 | 3938825 | 687813 | 5.727 | 736.96 | 1847.59 | 2.8% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 6 (6/0) | -94.16% | -94.16% | 6/6 / 6 / 6 | -97.05% / -90.85% / -82.85% / -82.79% | -92.94% |
