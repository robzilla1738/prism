
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `67752.5` MB/s, write ST `139870.7` MB/s, `memcpy` MT(1) `67752.5` MB/s, write MT `139870.7` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tables_ctrl | `lz4:1` | 6 | 3938825 | 1273373 | 3.093 | 987.26 | 5465.85 | 8.1% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| tables_ctrl | `lzfse:1` | 6 | 3938825 | 760414 | 5.180 | 245.13 | 2743.71 | 4.0% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| tables_ctrl | `v7:auto` | 6 | 3938825 | 40148 | 98.108 | 1305.96 | 2997.49 | 4.4% | 0 | 6/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| tables_ctrl | `zlib:6` | 6 | 3938825 | 722471 | 5.452 | 56.74 | 2091.41 | 3.1% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| tables_ctrl | `zstd:3` | 6 | 3938825 | 687813 | 5.727 | 726.57 | 1767.64 | 2.6% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 6 (6/0) | -94.16% | -94.16% | 6/6 / 6 / 6 | -97.05% / -90.85% / -82.85% / -82.79% | -92.94% |
