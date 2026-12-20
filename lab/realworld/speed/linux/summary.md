# Prism table:6 speed

Each count is a strict win for current table:6 on one file. The 10× test requires
at most one tenth the bytes and one tenth the median encode time on the same file.
Counts use unrounded values. Both Prism builds must emit identical frames.

Throughput uses original decimal MB and median time over rounds 1–9, excluding warmup.
Size × divides baseline bytes by current bytes. Encode × and decode × divide current
throughput by baseline throughput. Values above 1 favor current table:6.

## Production (18 files)

| Baseline | Smaller | Faster encode | Faster decode | Both faster | Smaller + faster encode | Both size and encode ≥10× |
|---|---:|---:|---:|---:|---:|---:|
| 97c02a8 | 0 | 15 | 18 | 15 | 0 | 0 |
| zstd:3 | 18 | 3 | 3 | 3 | 3 | 0 |

| Input | Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × |
|---|---|---:|---:|---:|---:|---:|---:|
| `nancy.csv` | current | 39,070 | 186.37 | 414.72 | — | — | — |
| `nancy.csv` | 97c02a8 | 39,070 | 195.51 | 397.13 | 1.000 | 0.953 | 1.044 |
| `nancy.csv` | zstd:3 | 302,168 | 994.18 | 1278.68 | 7.734 | 0.187 | 0.324 |
| `yceo.csv` | current | 69,501 | 145.63 | 341.38 | — | — | — |
| `yceo.csv` | 97c02a8 | 69,501 | 141.87 | 319.74 | 1.000 | 1.027 | 1.068 |
| `yceo.csv` | zstd:3 | 480,205 | 519.09 | 1633.48 | 6.909 | 0.281 | 0.209 |
| `hour.csv` | current | 97,351 | 103.65 | 246.71 | — | — | — |
| `hour.csv` | 97c02a8 | 97,351 | 89.61 | 233.44 | 1.000 | 1.157 | 1.057 |
| `hour.csv` | zstd:3 | 283,910 | 226.27 | 954.94 | 2.916 | 0.458 | 0.258 |
| `PRSA_data_2010.1.1-2014.12.31.csv` | current | 164,434 | 65.78 | 198.45 | — | — | — |
| `PRSA_data_2010.1.1-2014.12.31.csv` | 97c02a8 | 164,434 | 65.89 | 190.62 | 1.000 | 0.998 | 1.041 |
| `PRSA_data_2010.1.1-2014.12.31.csv` | zstd:3 | 585,302 | 186.74 | 664.31 | 3.559 | 0.352 | 0.299 |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | current | 118,569 | 85.40 | 526.64 | — | — | — |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | 97c02a8 | 118,569 | 85.05 | 469.23 | 1.000 | 1.004 | 1.122 |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | zstd:3 | 238,009 | 518.53 | 1608.99 | 2.007 | 0.165 | 0.327 |
| `8518750-predictions.csv` | current | 6,622 | 402.91 | 973.01 | — | — | — |
| `8518750-predictions.csv` | 97c02a8 | 6,622 | 209.91 | 480.85 | 1.000 | 1.919 | 2.024 |
| `8518750-predictions.csv` | zstd:3 | 185,158 | 284.73 | 895.37 | 27.961 | 1.415 | 1.087 |
| `8518750-water_level.csv` | current | 10,525 | 213.31 | 957.48 | — | — | — |
| `8518750-water_level.csv` | 97c02a8 | 10,525 | 198.94 | 407.82 | 1.000 | 1.072 | 2.348 |
| `8518750-water_level.csv` | zstd:3 | 51,193 | 323.86 | 1171.49 | 4.864 | 0.659 | 0.817 |
| `9414290-predictions.csv` | current | 6,511 | 395.65 | 963.05 | — | — | — |
| `9414290-predictions.csv` | 97c02a8 | 6,511 | 209.42 | 486.36 | 1.000 | 1.889 | 1.980 |
| `9414290-predictions.csv` | zstd:3 | 185,083 | 288.74 | 898.27 | 28.426 | 1.370 | 1.072 |
| `9414290-water_level.csv` | current | 12,004 | 188.89 | 789.13 | — | — | — |
| `9414290-water_level.csv` | 97c02a8 | 12,004 | 177.34 | 378.56 | 1.000 | 1.065 | 2.085 |
| `9414290-water_level.csv` | zstd:3 | 52,572 | 314.43 | 1180.29 | 4.380 | 0.601 | 0.669 |
| `8771450-predictions.csv` | current | 4,918 | 453.08 | 983.50 | — | — | — |
| `8771450-predictions.csv` | 97c02a8 | 4,918 | 236.72 | 418.73 | 1.000 | 1.914 | 2.349 |
| `8771450-predictions.csv` | zstd:3 | 129,417 | 385.40 | 982.30 | 26.315 | 1.176 | 1.001 |
| `8771450-water_level.csv` | current | 9,212 | 197.44 | 453.12 | — | — | — |
| `8771450-water_level.csv` | 97c02a8 | 9,212 | 183.71 | 366.20 | 1.000 | 1.075 | 1.237 |
| `8771450-water_level.csv` | zstd:3 | 42,741 | 375.43 | 1173.67 | 4.640 | 0.526 | 0.386 |
| `rain-589359.csv` | current | 4,263 | 525.62 | 1748.55 | — | — | — |
| `rain-589359.csv` | 97c02a8 | 4,263 | 507.75 | 1573.65 | 1.000 | 1.035 | 1.111 |
| `rain-589359.csv` | zstd:3 | 74,183 | 2201.37 | 6574.84 | 17.402 | 0.239 | 0.266 |
| `rain-435510.csv` | current | 2,820 | 548.12 | 1858.56 | — | — | — |
| `rain-435510.csv` | 97c02a8 | 2,820 | 533.83 | 1649.15 | 1.000 | 1.027 | 1.127 |
| `rain-435510.csv` | zstd:3 | 65,488 | 2306.77 | 6057.43 | 23.223 | 0.238 | 0.307 |
| `rain-603111.csv` | current | 4,128 | 529.30 | 1735.85 | — | — | — |
| `rain-603111.csv` | 97c02a8 | 4,128 | 513.46 | 1560.58 | 1.000 | 1.031 | 1.112 |
| `rain-603111.csv` | zstd:3 | 69,009 | 2167.11 | 6356.02 | 16.717 | 0.244 | 0.273 |
| `rain-376412.csv` | current | 4,594 | 521.67 | 1737.22 | — | — | — |
| `rain-376412.csv` | 97c02a8 | 4,594 | 504.55 | 1550.50 | 1.000 | 1.034 | 1.120 |
| `rain-376412.csv` | zstd:3 | 70,078 | 2206.56 | 6492.92 | 15.254 | 0.236 | 0.268 |
| `rain-031555.csv` | current | 2,873 | 526.23 | 1735.80 | — | — | — |
| `rain-031555.csv` | 97c02a8 | 2,873 | 509.87 | 1544.52 | 1.000 | 1.032 | 1.124 |
| `rain-031555.csv` | zstd:3 | 64,414 | 2267.75 | 6656.15 | 22.420 | 0.232 | 0.261 |
| `eccc-6158731.csv` | current | 58,865 | 124.71 | 556.42 | — | — | — |
| `eccc-6158731.csv` | 97c02a8 | 58,865 | 128.91 | 420.07 | 1.000 | 0.967 | 1.325 |
| `eccc-6158731.csv` | zstd:3 | 202,402 | 540.26 | 1883.87 | 3.438 | 0.231 | 0.295 |
| `eccc-7025251.csv` | current | 61,933 | 139.59 | 554.60 | — | — | — |
| `eccc-7025251.csv` | 97c02a8 | 61,933 | 137.38 | 495.93 | 1.000 | 1.016 | 1.118 |
| `eccc-7025251.csv` | zstd:3 | 207,783 | 543.34 | 1908.79 | 3.355 | 0.257 | 0.291 |

## Controls (6 files)

| Baseline | Smaller | Faster encode | Faster decode | Both faster | Smaller + faster encode | Both size and encode ≥10× |
|---|---:|---:|---:|---:|---:|---:|
| 97c02a8 | 0 | 6 | 6 | 6 | 0 | 0 |
| zstd:3 | 6 | 3 | 2 | 2 | 3 | 0 |

| Input | Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × |
|---|---|---:|---:|---:|---:|---:|---:|
| `9447130-predictions.csv` | current | 6,939 | 395.96 | 973.47 | — | — | — |
| `9447130-predictions.csv` | 97c02a8 | 6,939 | 206.49 | 476.01 | 1.000 | 1.918 | 2.045 |
| `9447130-predictions.csv` | zstd:3 | 200,908 | 267.05 | 896.43 | 28.953 | 1.483 | 1.086 |
| `9447130-water_level.csv` | current | 8,041 | 187.03 | 769.14 | — | — | — |
| `9447130-water_level.csv` | 97c02a8 | 8,041 | 177.94 | 372.23 | 1.000 | 1.051 | 2.066 |
| `9447130-water_level.csv` | zstd:3 | 49,738 | 324.68 | 1182.09 | 6.186 | 0.576 | 0.651 |
| `8443970-predictions.csv` | current | 7,207 | 390.56 | 967.86 | — | — | — |
| `8443970-predictions.csv` | 97c02a8 | 7,207 | 206.90 | 479.10 | 1.000 | 1.888 | 2.020 |
| `8443970-predictions.csv` | zstd:3 | 198,022 | 267.67 | 867.11 | 27.476 | 1.459 | 1.116 |
| `8443970-water_level.csv` | current | 9,180 | 209.66 | 802.08 | — | — | — |
| `8443970-water_level.csv` | 97c02a8 | 9,180 | 193.01 | 382.27 | 1.000 | 1.086 | 2.098 |
| `8443970-water_level.csv` | zstd:3 | 50,979 | 315.15 | 1194.83 | 5.553 | 0.665 | 0.671 |
| `8724580-predictions.csv` | current | 5,577 | 428.00 | 968.77 | — | — | — |
| `8724580-predictions.csv` | 97c02a8 | 5,577 | 234.14 | 415.40 | 1.000 | 1.828 | 2.332 |
| `8724580-predictions.csv` | zstd:3 | 147,242 | 348.79 | 982.82 | 26.402 | 1.227 | 0.986 |
| `8724580-water_level.csv` | current | 7,529 | 199.22 | 917.33 | — | — | — |
| `8724580-water_level.csv` | 97c02a8 | 7,529 | 190.25 | 413.14 | 1.000 | 1.047 | 2.220 |
| `8724580-water_level.csv` | zstd:3 | 40,924 | 385.22 | 1248.54 | 5.436 | 0.517 | 0.735 |
