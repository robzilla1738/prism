
| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| silesia_t8_mtdec | `v7:auto` | 1 | 211938580 | 65138821 | 3.254 | 2278.56 | 5748.90 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| silesia_t8_mtdec | `zstd:3` | 1 | 211938580 | 66209343 | 3.201 | 2433.62 | 1780.01 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
