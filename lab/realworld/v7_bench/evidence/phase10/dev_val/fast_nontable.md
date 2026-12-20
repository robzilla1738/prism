
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `67277.1` MB/s, write ST `144566.1` MB/s, `memcpy` MT(1) `67277.1` MB/s, write MT `144566.1` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nontable | `lz4:1` | 8 | 6381581 | 3965511 | 1.609 | 1329.46 | 6189.95 | 9.2% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| nontable | `lzfse:1` | 8 | 6381581 | 3106128 | 2.055 | 164.32 | 1798.07 | 2.7% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| nontable | `v7:auto` | 8 | 6381581 | 2924131 | 2.182 | 521.06 | 1884.35 | 2.8% | 0 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| nontable | `zstd:3` | 8 | 6381581 | 3121337 | 2.045 | 605.63 | 1942.91 | 2.9% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 8 (8/0) | -6.32% | -6.32% | 8/8 / 3 / 1 | -30.83% / -15.11% / -0.45% / -0.00% | -8.58% |
