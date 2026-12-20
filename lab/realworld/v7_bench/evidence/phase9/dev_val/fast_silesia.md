
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `64805.6` MB/s, write ST `144527.1` MB/s, `memcpy` MT(1) `64805.6` MB/s, write MT `144527.1` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| silesia | `lz4:1` | 1 | 211938580 | 100320469 | 2.113 | 1043.33 | 6643.02 | 10.3% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `lzfse:1` | 1 | 211938580 | 67627302 | 3.134 | 173.42 | 2272.90 | 3.5% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `v7:auto` | 1 | 211938580 | 64237410 | 3.299 | 499.45 | 2466.52 | 3.8% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia | `zstd:3` | 1 | 211938580 | 66123601 | 3.205 | 535.69 | 1952.78 | 3.0% | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 1 (1/0) | -2.85% | -2.85% | 1/1 / 0 / 0 | -2.85% / -2.85% / -2.85% / -2.85% | - |
