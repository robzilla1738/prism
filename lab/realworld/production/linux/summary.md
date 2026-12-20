# Prism table:6 on public data

One row per baseline counts files where table:6 wins. Files from the same provider can share a schema.
Both means smaller and faster to encode on the same file. Both 10× requires at most one tenth
the bytes and one tenth the median encode time. All 10× also requires one tenth the median decode time.
Counts use unrounded values. Ties at 1× are excluded.

| Baseline | Files | Smaller | Faster encode | Faster decode | Both | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|
| lzx:6 | 3 | 3 | 2 | 0 | 2 | 0 | 0 |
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
| `rain-603111.csv` | 4,128 | 13.915 | 370.242 | 0.179 | yes | yes |
| `rain-376412.csv` | 4,594 | 12.037 | 283.082 | 0.254 | yes | yes |
| `rain-031555.csv` | 2,873 | 19.214 | 250.541 | 0.275 | yes | yes |
| Total | | | | | 3/3 | 3/3 |

## Per file

Speeds use original decimal MB divided by median seconds over rounds 1–3. Round 0 is warmup.
Size × divides baseline output bytes by table:6 bytes. Speed × divides table:6 throughput by
baseline throughput. Values above 1 favor table:6. Ratios are rounded for display.

### `rain-603111.csv` (6,641,199 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| table:6 | 4,128 | 565.52 | 1495.79 | — | — | — | — | — |
| lzx:6 | 73,510 | 440.37 | 6426.73 | 17.808 | 1.284 | 0.233 | no | no |
| br:5 | 60,305 | 188.91 | 4003.59 | 14.609 | 2.994 | 0.374 | no | no |
| br:11 | 57,441 | 0.33 | 3927.70 | 13.915 | 1700.768 | 0.381 | yes | no |
| zstd:3 | 69,009 | 2115.08 | 6464.02 | 16.717 | 0.267 | 0.231 | no | no |
| zstd:19 | 60,334 | 1.53 | 8349.96 | 14.616 | 370.242 | 0.179 | yes | no |
| zstd:22 | 60,334 | 1.33 | 8321.76 | 14.616 | 424.934 | 0.180 | yes | no |

### `rain-376412.csv` (6,641,328 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| table:6 | 4,594 | 742.97 | 1858.06 | — | — | — | — | — |
| lzx:6 | 75,070 | 488.83 | 7504.13 | 16.341 | 1.520 | 0.248 | no | no |
| br:5 | 62,369 | 256.25 | 5713.32 | 13.576 | 2.899 | 0.325 | no | no |
| br:11 | 58,731 | 0.50 | 5302.01 | 12.784 | 1480.816 | 0.350 | yes | no |
| zstd:3 | 70,078 | 2724.15 | 7985.79 | 15.254 | 0.273 | 0.233 | no | no |
| zstd:19 | 55,299 | 2.62 | 7292.95 | 12.037 | 283.082 | 0.255 | yes | no |
| zstd:22 | 55,299 | 2.27 | 7327.36 | 12.037 | 326.696 | 0.254 | yes | no |

### `rain-031555.csv` (6,660,313 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| table:6 | 2,873 | 542.87 | 1514.82 | — | — | — | — | — |
| lzx:6 | 69,405 | 549.38 | 5507.13 | 24.158 | 0.988 | 0.275 | no | no |
| br:5 | 57,470 | 231.46 | 3198.13 | 20.003 | 2.345 | 0.474 | no | no |
| br:11 | 55,202 | 0.40 | 3000.09 | 19.214 | 1365.160 | 0.505 | yes | no |
| zstd:3 | 64,414 | 2004.18 | 6625.04 | 22.420 | 0.271 | 0.229 | no | no |
| zstd:19 | 56,734 | 2.17 | 5516.09 | 19.747 | 250.541 | 0.275 | yes | no |
| zstd:22 | 56,730 | 1.68 | 5456.69 | 19.746 | 323.598 | 0.278 | yes | no |
