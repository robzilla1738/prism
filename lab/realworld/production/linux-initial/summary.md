# Prism table:6 on public data

One row per baseline counts files where table:6 wins. Files from the same provider can share a schema.
Both means smaller and faster to encode on the same file. Both 10× requires at most one tenth
the bytes and one tenth the median encode time. All 10× also requires one tenth the median decode time.
Counts use unrounded values. Ties at 1× are excluded.

| Baseline | Files | Smaller | Faster encode | Faster decode | Both | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|
| lzx:6 | 3 | 3 | 3 | 0 | 3 | 0 | 0 |
| br:5 | 3 | 3 | 3 | 0 | 3 | 0 | 0 |
| br:11 | 3 | 3 | 3 | 0 | 3 | 3 | 0 |
| zstd:3 | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| zstd:19 | 3 | 3 | 3 | 0 | 3 | 3 | 0 |
| zstd:22 | 3 | 3 | 3 | 0 | 3 | 3 | 0 |

## Simultaneous comparisons

Each ratio is the least favorable one for Prism across Brotli 11 and Zstandard 19 and 22.
For example, size uses the smallest baseline output and encode uses the fastest baseline encoder.
The totals count files that pass against every one of these presets.

| Input | Prism bytes | Size × | Encode × | Decode × | Both | Both 10× |
|---|---:|---:|---:|---:|---:|---:|
| `rain-603111.csv` | 4,128 | 13.915 | 349.980 | 0.172 | yes | yes |
| `rain-376412.csv` | 4,594 | 12.037 | 238.662 | 0.392 | yes | yes |
| `rain-031555.csv` | 2,873 | 19.214 | 262.615 | 0.181 | yes | yes |
| Total | | | | | 3/3 | 3/3 |

## Per file

Speeds use original decimal MB divided by median seconds over rounds 1–3. Round 0 is warmup.
Size × divides baseline output bytes by table:6 bytes. Speed × divides table:6 throughput by
baseline throughput. Values above 1 favor table:6. Ratios are rounded for display.

### `rain-603111.csv` (6,641,199 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| table:6 | 4,128 | 534.01 | 1431.26 | — | — | — | — | — |
| lzx:6 | 73,510 | 433.00 | 6476.69 | 17.808 | 1.233 | 0.221 | no | no |
| br:5 | 60,305 | 197.37 | 4022.66 | 14.609 | 2.706 | 0.356 | no | no |
| br:11 | 57,441 | 0.33 | 3931.70 | 13.915 | 1607.811 | 0.364 | yes | no |
| zstd:3 | 69,009 | 2104.90 | 6410.49 | 16.717 | 0.254 | 0.223 | no | no |
| zstd:19 | 60,334 | 1.53 | 8250.49 | 14.616 | 349.980 | 0.173 | yes | no |
| zstd:22 | 60,334 | 1.34 | 8310.28 | 14.616 | 398.898 | 0.172 | yes | no |

### `rain-376412.csv` (6,641,328 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| table:6 | 4,594 | 509.86 | 1844.21 | — | — | — | — | — |
| lzx:6 | 75,070 | 382.74 | 4708.21 | 16.341 | 1.332 | 0.392 | no | no |
| br:5 | 62,369 | 216.88 | 3166.64 | 13.576 | 2.351 | 0.582 | no | no |
| br:11 | 58,731 | 0.39 | 2934.11 | 12.784 | 1305.160 | 0.629 | yes | no |
| zstd:3 | 70,078 | 2019.01 | 6439.78 | 15.254 | 0.253 | 0.286 | no | no |
| zstd:19 | 55,299 | 2.14 | 4709.06 | 12.037 | 238.662 | 0.392 | yes | no |
| zstd:22 | 55,299 | 1.77 | 4565.64 | 12.037 | 287.860 | 0.404 | yes | no |

### `rain-031555.csv` (6,660,313 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| table:6 | 2,873 | 693.71 | 1940.61 | — | — | — | — | — |
| lzx:6 | 69,405 | 570.99 | 7844.27 | 24.158 | 1.215 | 0.247 | no | no |
| br:5 | 57,470 | 262.48 | 5791.52 | 20.003 | 2.643 | 0.335 | no | no |
| br:11 | 55,202 | 0.50 | 5582.61 | 19.214 | 1377.986 | 0.348 | yes | no |
| zstd:3 | 64,414 | 2844.91 | 8481.97 | 22.420 | 0.244 | 0.229 | no | no |
| zstd:19 | 56,734 | 2.64 | 10637.32 | 19.747 | 262.615 | 0.182 | yes | no |
| zstd:22 | 56,730 | 2.16 | 10749.06 | 19.746 | 321.657 | 0.181 | yes | no |
