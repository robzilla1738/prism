
_Bandwidth ceiling (64 MiB DRAM probe): `memcpy` ST `68243.4` MB/s, write ST `141380.9` MB/s, `memcpy` MT(1) `68243.4` MB/s, write MT `141380.9` MB/s._

| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| web_hold | `lz4:1` | 6 | 4063262 | 1026379 | 3.959 | 1135.68 | 5961.87 | 8.7% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `lzfse:1` | 6 | 4063262 | 625243 | 6.499 | 225.72 | 3295.98 | 4.8% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `v7:auto` | 6 | 4063262 | 623470 | 6.517 | 697.66 | 2816.66 | 4.1% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `zlib:6` | 6 | 4063262 | 618713 | 6.567 | 101.68 | 2302.40 | 3.4% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| web_hold | `zstd:3` | 6 | 4063262 | 629987 | 6.450 | 851.32 | 2607.02 | 3.8% | 0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |

### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)

| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `v7:auto` vs `zstd:3` | 6 (6/0) | -1.03% | -1.03% | 3/6 / 0 / 0 | -2.02% / -0.07% / +0.63% / +0.72% | -0.39% |
