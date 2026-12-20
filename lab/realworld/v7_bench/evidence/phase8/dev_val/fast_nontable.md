
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `67310.8` MB/s, write ST `144358.9` MB/s, `memcpy` MT(1) `67310.8` MB/s, write MT `144358.9` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nontable | `lz4:1` | 8 | 6381581 | 3965511 | 1.609 | 1334.51 | 7428.36 | 11.0% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| nontable | `lzfse:1` | 8 | 6381581 | 3106128 | 2.055 | 161.96 | 1801.24 | 2.7% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| nontable | `v7:auto` | 8 | 6381581 | 2937269 | 2.173 | 481.41 | 1722.77 | 2.6% | 0 | 2/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| nontable | `zlib:6` | 8 | 6381581 | 3091378 | 2.064 | 53.84 | 1077.41 | 1.6% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| nontable | `zstd:3` | 8 | 6381581 | 3121337 | 2.045 | 595.66 | 1998.85 | 3.0% | 0 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 8 (8/0) | -5.90% | -5.90% | 7/8 / 3 / 2 | -30.83% / -15.11% / +0.08% / +0.27% | -8.42% |
