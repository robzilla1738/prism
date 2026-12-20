
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `67921.1` MB/s, write ST `133174.7` MB/s, `memcpy` MT(1) `67921.1` MB/s, write MT `133174.7` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| silesia | `lz4:1` | 1 | 211938580 | 100320469 | 2.113 | 1025.77 | 6522.50 | 9.6% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `lzfse:1` | 1 | 211938580 | 67627302 | 3.134 | 171.41 | 2266.04 | 3.3% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `v7:auto` | 1 | 211938580 | 64858842 | 3.268 | 470.28 | 2331.66 | 3.4% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `zlib:6` | 1 | 211938580 | 68227864 | 3.106 | 56.89 | 1283.29 | 1.9% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `zstd:3` | 1 | 211938580 | 66123601 | 3.205 | 521.99 | 1939.28 | 2.9% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 1 (1/0) | -1.91% | -1.91% | 1/1 / 0 / 0 | -1.91% / -1.91% / -1.91% / -1.91% | - |
