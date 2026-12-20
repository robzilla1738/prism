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
| 97c02a8 | 0 | 16 | 18 | 16 | 0 | 0 |
| zstd:3 | 18 | 3 | 3 | 3 | 3 | 0 |

| Input | Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × |
|---|---|---:|---:|---:|---:|---:|---:|
| `nancy.csv` | current | 39,070 | 414.71 | 976.44 | — | — | — |
| `nancy.csv` | 97c02a8 | 39,070 | 385.26 | 931.55 | 1.000 | 1.076 | 1.048 |
| `nancy.csv` | zstd:3 | 302,168 | 1794.28 | 4007.02 | 7.734 | 0.231 | 0.244 |
| `yceo.csv` | current | 69,501 | 338.35 | 815.03 | — | — | — |
| `yceo.csv` | 97c02a8 | 69,501 | 318.87 | 732.36 | 1.000 | 1.061 | 1.113 |
| `yceo.csv` | zstd:3 | 480,205 | 904.49 | 2295.91 | 6.909 | 0.374 | 0.355 |
| `hour.csv` | current | 97,351 | 225.07 | 537.93 | — | — | — |
| `hour.csv` | 97c02a8 | 97,351 | 196.99 | 466.40 | 1.000 | 1.143 | 1.153 |
| `hour.csv` | zstd:3 | 283,910 | 403.59 | 1361.87 | 2.916 | 0.558 | 0.395 |
| `PRSA_data_2010.1.1-2014.12.31.csv` | current | 164,434 | 135.93 | 382.89 | — | — | — |
| `PRSA_data_2010.1.1-2014.12.31.csv` | 97c02a8 | 164,434 | 130.93 | 359.61 | 1.000 | 1.038 | 1.065 |
| `PRSA_data_2010.1.1-2014.12.31.csv` | zstd:3 | 585,302 | 292.35 | 1348.00 | 3.559 | 0.465 | 0.284 |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | current | 118,569 | 148.71 | 873.33 | — | — | — |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | 97c02a8 | 118,569 | 145.99 | 827.16 | 1.000 | 1.019 | 1.056 |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | zstd:3 | 238,009 | 908.79 | 2268.84 | 2.007 | 0.164 | 0.385 |
| `8518750-predictions.csv` | current | 6,622 | 822.83 | 1870.99 | — | — | — |
| `8518750-predictions.csv` | 97c02a8 | 6,622 | 460.97 | 994.28 | 1.000 | 1.785 | 1.882 |
| `8518750-predictions.csv` | zstd:3 | 185,158 | 529.83 | 1456.00 | 27.961 | 1.553 | 1.285 |
| `8518750-water_level.csv` | current | 10,525 | 423.27 | 1650.27 | — | — | — |
| `8518750-water_level.csv` | 97c02a8 | 10,525 | 369.30 | 765.21 | 1.000 | 1.146 | 2.157 |
| `8518750-water_level.csv` | zstd:3 | 51,193 | 527.49 | 1767.66 | 4.864 | 0.802 | 0.934 |
| `9414290-predictions.csv` | current | 6,511 | 825.83 | 1903.99 | — | — | — |
| `9414290-predictions.csv` | 97c02a8 | 6,511 | 466.27 | 1046.31 | 1.000 | 1.771 | 1.820 |
| `9414290-predictions.csv` | zstd:3 | 185,083 | 533.73 | 1398.43 | 28.426 | 1.547 | 1.362 |
| `9414290-water_level.csv` | current | 12,004 | 395.37 | 1556.28 | — | — | — |
| `9414290-water_level.csv` | 97c02a8 | 12,004 | 357.64 | 807.22 | 1.000 | 1.105 | 1.928 |
| `9414290-water_level.csv` | zstd:3 | 52,572 | 635.67 | 1889.16 | 4.380 | 0.622 | 0.824 |
| `8771450-predictions.csv` | current | 4,918 | 920.07 | 1920.92 | — | — | — |
| `8771450-predictions.csv` | 97c02a8 | 4,918 | 490.86 | 1012.49 | 1.000 | 1.874 | 1.897 |
| `8771450-predictions.csv` | zstd:3 | 129,417 | 682.09 | 1636.12 | 26.315 | 1.349 | 1.174 |
| `8771450-water_level.csv` | current | 9,212 | 384.86 | 941.09 | — | — | — |
| `8771450-water_level.csv` | 97c02a8 | 9,212 | 340.22 | 717.71 | 1.000 | 1.131 | 1.311 |
| `8771450-water_level.csv` | zstd:3 | 42,741 | 716.67 | 1800.29 | 4.640 | 0.537 | 0.523 |
| `rain-589359.csv` | current | 4,263 | 957.71 | 3878.16 | — | — | — |
| `rain-589359.csv` | 97c02a8 | 4,263 | 916.93 | 2955.00 | 1.000 | 1.044 | 1.312 |
| `rain-589359.csv` | zstd:3 | 74,183 | 3788.17 | 10050.23 | 17.402 | 0.253 | 0.386 |
| `rain-435510.csv` | current | 2,820 | 963.01 | 4149.20 | — | — | — |
| `rain-435510.csv` | 97c02a8 | 2,820 | 980.14 | 3697.12 | 1.000 | 0.983 | 1.122 |
| `rain-435510.csv` | zstd:3 | 65,488 | 4072.33 | 11572.68 | 23.223 | 0.236 | 0.359 |
| `rain-603111.csv` | current | 4,128 | 943.86 | 3906.20 | — | — | — |
| `rain-603111.csv` | 97c02a8 | 4,128 | 947.10 | 3192.31 | 1.000 | 0.997 | 1.224 |
| `rain-603111.csv` | zstd:3 | 69,009 | 3676.03 | 9698.14 | 16.717 | 0.257 | 0.403 |
| `rain-376412.csv` | current | 4,594 | 952.94 | 3846.98 | — | — | — |
| `rain-376412.csv` | 97c02a8 | 4,594 | 904.34 | 3055.36 | 1.000 | 1.054 | 1.259 |
| `rain-376412.csv` | zstd:3 | 70,078 | 3942.03 | 10179.58 | 15.254 | 0.242 | 0.378 |
| `rain-031555.csv` | current | 2,873 | 973.51 | 3686.44 | — | — | — |
| `rain-031555.csv` | 97c02a8 | 2,873 | 926.35 | 3283.50 | 1.000 | 1.051 | 1.123 |
| `rain-031555.csv` | zstd:3 | 64,414 | 3785.34 | 11430.74 | 22.420 | 0.257 | 0.323 |
| `eccc-6158731.csv` | current | 58,865 | 269.72 | 1045.77 | — | — | — |
| `eccc-6158731.csv` | 97c02a8 | 58,865 | 265.43 | 940.88 | 1.000 | 1.016 | 1.111 |
| `eccc-6158731.csv` | zstd:3 | 202,402 | 970.37 | 2621.82 | 3.438 | 0.278 | 0.399 |
| `eccc-7025251.csv` | current | 61,933 | 267.05 | 1008.07 | — | — | — |
| `eccc-7025251.csv` | 97c02a8 | 61,933 | 255.59 | 901.72 | 1.000 | 1.045 | 1.118 |
| `eccc-7025251.csv` | zstd:3 | 207,783 | 965.10 | 2592.15 | 3.355 | 0.277 | 0.389 |

## Controls (6 files)

| Baseline | Smaller | Faster encode | Faster decode | Both faster | Smaller + faster encode | Both size and encode ≥10× |
|---|---:|---:|---:|---:|---:|---:|
| 97c02a8 | 0 | 6 | 6 | 6 | 0 | 0 |
| zstd:3 | 6 | 3 | 3 | 3 | 3 | 0 |

| Input | Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × |
|---|---|---:|---:|---:|---:|---:|---:|
| `9447130-predictions.csv` | current | 6,939 | 788.54 | 1911.45 | — | — | — |
| `9447130-predictions.csv` | 97c02a8 | 6,939 | 446.05 | 1076.25 | 1.000 | 1.768 | 1.776 |
| `9447130-predictions.csv` | zstd:3 | 200,908 | 476.98 | 1408.61 | 28.953 | 1.653 | 1.357 |
| `9447130-water_level.csv` | current | 8,041 | 368.06 | 1398.77 | — | — | — |
| `9447130-water_level.csv` | 97c02a8 | 8,041 | 330.79 | 722.52 | 1.000 | 1.113 | 1.936 |
| `9447130-water_level.csv` | zstd:3 | 49,738 | 565.61 | 1761.00 | 6.186 | 0.651 | 0.794 |
| `8443970-predictions.csv` | current | 7,207 | 785.47 | 1858.65 | — | — | — |
| `8443970-predictions.csv` | 97c02a8 | 7,207 | 446.46 | 993.47 | 1.000 | 1.759 | 1.871 |
| `8443970-predictions.csv` | zstd:3 | 198,022 | 477.61 | 1379.72 | 27.476 | 1.645 | 1.347 |
| `8443970-water_level.csv` | current | 9,180 | 424.13 | 1485.86 | — | — | — |
| `8443970-water_level.csv` | 97c02a8 | 9,180 | 348.25 | 741.42 | 1.000 | 1.218 | 2.004 |
| `8443970-water_level.csv` | zstd:3 | 50,979 | 549.69 | 1733.32 | 5.553 | 0.772 | 0.857 |
| `8724580-predictions.csv` | current | 5,577 | 856.06 | 1871.47 | — | — | — |
| `8724580-predictions.csv` | 97c02a8 | 5,577 | 489.43 | 1205.27 | 1.000 | 1.749 | 1.553 |
| `8724580-predictions.csv` | zstd:3 | 147,242 | 609.01 | 1563.92 | 26.402 | 1.406 | 1.197 |
| `8724580-water_level.csv` | current | 7,529 | 404.65 | 1714.23 | — | — | — |
| `8724580-water_level.csv` | 97c02a8 | 7,529 | 356.93 | 784.30 | 1.000 | 1.134 | 2.186 |
| `8724580-water_level.csv` | zstd:3 | 40,924 | 699.23 | 1918.40 | 5.436 | 0.579 | 0.894 |
