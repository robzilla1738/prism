# Prism raster:6 on public data

One row per baseline counts files where raster:6 wins. Files from the same provider can share a schema.
Both means smaller and faster to encode on the same file. Both 10× requires at most one tenth
the bytes and one tenth the median encode time. All 10× also requires one tenth the median decode time.
Counts use unrounded values. Ties at 1× are excluded.

| Baseline | Files | Smaller | Faster encode | Faster decode | Both | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|
| lzx:6 | 8 | 4 | 1 | 1 | 0 | 0 | 0 |
| br:5 | 8 | 5 | 2 | 6 | 1 | 0 | 0 |
| br:11 | 8 | 3 | 8 | 7 | 3 | 0 | 0 |
| zstd:3 | 8 | 7 | 0 | 3 | 0 | 0 | 0 |
| zstd:19 | 8 | 4 | 8 | 2 | 4 | 0 | 0 |
| zstd:22 | 8 | 4 | 8 | 2 | 4 | 0 | 0 |

## Simultaneous comparisons

Each ratio is the least favorable one for Prism across Brotli 11 and Zstandard 19 and 22.
For example, size uses the smallest baseline output and encode uses the fastest baseline encoder.
The totals count files that pass against every one of these presets.

| Input | Prism bytes | Size × | Encode × | Decode × | Both | Both 10× |
|---|---:|---:|---:|---:|---:|---:|
| `tulips.pgm` | 131,171 | 1.125 | 4.267 | 0.358 | yes | no |
| `ordinary.bmp` | 7,946 | 0.680 | 16.463 | 0.752 | no | no |
| `pg1342.txt` | 251,877 | 0.871 | 17.372 | 1.030 | no | no |
| `group.pgm` | 218,185 | 1.093 | 2.422 | 0.330 | yes | no |
| `testorig.ppm` | 44,636 | 1.475 | 2.635 | 0.295 | yes | no |
| `QCIF_00.bmp` | 3,283 | 0.903 | 16.665 | 0.108 | no | no |
| `sqlite3.exe` | 1,461,613 | 0.861 | 16.525 | 1.242 | no | no |
| `kodim01.png` | 736,528 | 1.000 | 10.930 | 0.958 | no | no |
| Total | | | | | 3/8 | 0/8 |

## Per file

Speeds use original decimal MB divided by median seconds over rounds 1–3. Round 0 is warmup.
Size × divides baseline output bytes by raster:6 bytes. Speed × divides raster:6 throughput by
baseline throughput. Values above 1 favor raster:6. Ratios are rounded for display.

### `tulips.pgm` (262,159 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 131,171 | 36.02 | 258.58 | — | — | — | — | — |
| lzx:6 | 171,854 | 79.99 | 1167.10 | 1.310 | 0.450 | 0.222 | no | no |
| br:5 | 162,704 | 44.39 | 229.21 | 1.240 | 0.811 | 1.128 | no | no |
| br:11 | 147,587 | 0.61 | 230.43 | 1.125 | 58.652 | 1.122 | no | no |
| zstd:3 | 180,157 | 280.85 | 1154.68 | 1.373 | 0.128 | 0.224 | no | no |
| zstd:19 | 158,765 | 8.30 | 712.63 | 1.210 | 4.340 | 0.363 | no | no |
| zstd:22 | 158,765 | 8.44 | 721.29 | 1.210 | 4.267 | 0.358 | no | no |

### `ordinary.bmp` (391,734 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 7,946 | 113.15 | 4858.72 | — | — | — | — | — |
| lzx:6 | 7,946 | 343.69 | 5338.79 | 1.000 | 0.329 | 0.910 | no | no |
| br:5 | 7,129 | 297.19 | 2469.56 | 0.897 | 0.381 | 1.967 | no | no |
| br:11 | 5,407 | 1.14 | 3665.35 | 0.680 | 99.635 | 1.326 | no | no |
| zstd:3 | 11,220 | 2423.72 | 3955.27 | 1.412 | 0.047 | 1.228 | no | no |
| zstd:19 | 5,555 | 6.87 | 6322.57 | 0.699 | 16.463 | 0.768 | no | no |
| zstd:22 | 5,442 | 4.47 | 6461.59 | 0.685 | 25.285 | 0.752 | no | no |

### `pg1342.txt` (772,386 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 251,877 | 93.22 | 1610.40 | — | — | — | — | — |
| lzx:6 | 251,877 | 90.24 | 1581.68 | 1.000 | 1.033 | 1.018 | no | no |
| br:5 | 259,752 | 58.54 | 597.30 | 1.031 | 1.593 | 2.696 | no | no |
| br:11 | 219,371 | 1.12 | 574.91 | 0.871 | 83.592 | 2.801 | no | no |
| zstd:3 | 267,188 | 275.99 | 1383.27 | 1.061 | 0.338 | 1.164 | no | no |
| zstd:19 | 226,028 | 5.37 | 1523.69 | 0.897 | 17.372 | 1.057 | no | no |
| zstd:22 | 226,028 | 4.88 | 1563.80 | 0.897 | 19.094 | 1.030 | no | no |

### `group.pgm` (307,215 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 218,185 | 44.00 | 275.26 | — | — | — | — | — |
| lzx:6 | 283,652 | 133.51 | 1318.76 | 1.300 | 0.330 | 0.209 | no | no |
| br:5 | 274,306 | 88.86 | 264.25 | 1.257 | 0.495 | 1.042 | no | no |
| br:11 | 238,569 | 0.60 | 173.96 | 1.093 | 72.976 | 1.582 | no | no |
| zstd:3 | 287,089 | 693.10 | 1517.42 | 1.316 | 0.063 | 0.181 | no | no |
| zstd:19 | 259,701 | 18.17 | 833.50 | 1.190 | 2.422 | 0.330 | no | no |
| zstd:22 | 259,701 | 15.82 | 776.69 | 1.190 | 2.781 | 0.354 | no | no |

### `testorig.ppm` (101,484 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 44,636 | 33.24 | 217.43 | — | — | — | — | — |
| lzx:6 | 70,414 | 95.25 | 874.86 | 1.578 | 0.349 | 0.249 | no | no |
| br:5 | 78,821 | 69.20 | 278.07 | 1.766 | 0.480 | 0.782 | no | no |
| br:11 | 65,847 | 0.39 | 180.06 | 1.475 | 86.260 | 1.208 | no | no |
| zstd:3 | 81,352 | 342.13 | 1217.80 | 1.823 | 0.097 | 0.179 | no | no |
| zstd:19 | 76,120 | 10.18 | 714.89 | 1.705 | 3.265 | 0.304 | no | no |
| zstd:22 | 76,120 | 12.62 | 737.61 | 1.705 | 2.635 | 0.295 | no | no |

### `QCIF_00.bmp` (76,086 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 3,283 | 126.26 | 419.30 | — | — | — | — | — |
| lzx:6 | 4,528 | 263.16 | 2862.21 | 1.379 | 0.480 | 0.146 | no | no |
| br:5 | 4,298 | 223.43 | 1242.22 | 1.309 | 0.565 | 0.338 | no | no |
| br:11 | 2,965 | 1.23 | 1047.05 | 0.903 | 102.768 | 0.400 | no | no |
| zstd:3 | 4,749 | 1351.65 | 4022.10 | 1.447 | 0.093 | 0.104 | no | no |
| zstd:19 | 3,893 | 7.58 | 3780.67 | 1.186 | 16.665 | 0.111 | no | no |
| zstd:22 | 3,830 | 2.88 | 3885.31 | 1.167 | 43.914 | 0.108 | no | no |

### `sqlite3.exe` (3,734,016 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 1,461,613 | 110.55 | 1444.28 | — | — | — | — | — |
| lzx:6 | 1,461,613 | 113.24 | 1452.38 | 1.000 | 0.976 | 0.994 | no | no |
| br:5 | 1,424,184 | 78.45 | 433.48 | 0.974 | 1.409 | 3.332 | no | no |
| br:11 | 1,257,975 | 0.72 | 349.47 | 0.861 | 152.823 | 4.133 | no | no |
| zstd:3 | 1,553,054 | 414.25 | 1437.84 | 1.063 | 0.267 | 1.004 | no | no |
| zstd:19 | 1,319,594 | 6.69 | 1088.12 | 0.903 | 16.525 | 1.327 | no | no |
| zstd:22 | 1,318,809 | 5.71 | 1163.03 | 0.902 | 19.365 | 1.242 | no | no |

### `kodim01.png` (736,501 bytes)

| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raster:6 | 736,528 | 479.41 | 49790.49 | — | — | — | — | — |
| lzx:6 | 736,528 | 490.44 | 52449.86 | 1.000 | 0.978 | 0.949 | no | no |
| br:5 | 736,506 | 1233.84 | 30848.21 | 1.000 | 0.389 | 1.614 | no | no |
| br:11 | 736,506 | 3.42 | 28510.08 | 1.000 | 140.304 | 1.746 | no | no |
| zstd:3 | 736,528 | 2931.35 | 58531.43 | 1.000 | 0.164 | 0.851 | no | no |
| zstd:19 | 736,528 | 39.99 | 51684.28 | 1.000 | 11.987 | 0.963 | no | no |
| zstd:22 | 736,528 | 43.86 | 51990.75 | 1.000 | 10.930 | 0.958 | no | no |
