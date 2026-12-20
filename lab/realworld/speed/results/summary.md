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
| `nancy.csv` | current | 39,070 | 421.33 | 965.51 | — | — | — |
| `nancy.csv` | 97c02a8 | 39,070 | 393.09 | 942.93 | 1.000 | 1.072 | 1.024 |
| `nancy.csv` | zstd:3 | 302,168 | 1692.85 | 3996.86 | 7.734 | 0.249 | 0.242 |
| `yceo.csv` | current | 69,501 | 341.69 | 821.29 | — | — | — |
| `yceo.csv` | 97c02a8 | 69,501 | 329.16 | 754.10 | 1.000 | 1.038 | 1.089 |
| `yceo.csv` | zstd:3 | 480,205 | 865.01 | 2174.59 | 6.909 | 0.395 | 0.378 |
| `hour.csv` | current | 97,351 | 205.10 | 498.93 | — | — | — |
| `hour.csv` | 97c02a8 | 97,351 | 192.29 | 453.73 | 1.000 | 1.067 | 1.100 |
| `hour.csv` | zstd:3 | 283,910 | 405.81 | 1357.27 | 2.916 | 0.505 | 0.368 |
| `PRSA_data_2010.1.1-2014.12.31.csv` | current | 164,434 | 150.85 | 406.53 | — | — | — |
| `PRSA_data_2010.1.1-2014.12.31.csv` | 97c02a8 | 164,434 | 136.01 | 368.99 | 1.000 | 1.109 | 1.102 |
| `PRSA_data_2010.1.1-2014.12.31.csv` | zstd:3 | 585,302 | 305.16 | 1329.03 | 3.559 | 0.494 | 0.306 |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | current | 118,569 | 158.57 | 859.75 | — | — | — |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | 97c02a8 | 118,569 | 154.01 | 812.74 | 1.000 | 1.030 | 1.058 |
| `CRNH0203-2023-AK_Aleknagik_1_NNE.txt` | zstd:3 | 238,009 | 1011.15 | 2338.77 | 2.007 | 0.157 | 0.368 |
| `8518750-predictions.csv` | current | 6,622 | 945.56 | 1896.52 | — | — | — |
| `8518750-predictions.csv` | 97c02a8 | 6,622 | 489.62 | 1207.36 | 1.000 | 1.931 | 1.571 |
| `8518750-predictions.csv` | zstd:3 | 185,158 | 539.08 | 1408.17 | 27.961 | 1.754 | 1.347 |
| `8518750-water_level.csv` | current | 10,525 | 428.69 | 1669.34 | — | — | — |
| `8518750-water_level.csv` | 97c02a8 | 10,525 | 411.49 | 784.96 | 1.000 | 1.042 | 2.127 |
| `8518750-water_level.csv` | zstd:3 | 51,193 | 565.30 | 1840.88 | 4.864 | 0.758 | 0.907 |
| `9414290-predictions.csv` | current | 6,511 | 814.51 | 1900.45 | — | — | — |
| `9414290-predictions.csv` | 97c02a8 | 6,511 | 468.62 | 984.54 | 1.000 | 1.738 | 1.930 |
| `9414290-predictions.csv` | zstd:3 | 185,083 | 529.38 | 1463.33 | 28.426 | 1.539 | 1.299 |
| `9414290-water_level.csv` | current | 12,004 | 368.46 | 1472.96 | — | — | — |
| `9414290-water_level.csv` | 97c02a8 | 12,004 | 328.23 | 732.20 | 1.000 | 1.123 | 2.012 |
| `9414290-water_level.csv` | zstd:3 | 52,572 | 542.85 | 1754.36 | 4.380 | 0.679 | 0.840 |
| `8771450-predictions.csv` | current | 4,918 | 907.07 | 1917.50 | — | — | — |
| `8771450-predictions.csv` | 97c02a8 | 4,918 | 489.94 | 1052.92 | 1.000 | 1.851 | 1.821 |
| `8771450-predictions.csv` | zstd:3 | 129,417 | 658.02 | 1642.85 | 26.315 | 1.378 | 1.167 |
| `8771450-water_level.csv` | current | 9,212 | 403.88 | 935.41 | — | — | — |
| `8771450-water_level.csv` | 97c02a8 | 9,212 | 320.00 | 712.79 | 1.000 | 1.262 | 1.312 |
| `8771450-water_level.csv` | zstd:3 | 42,741 | 649.45 | 1748.82 | 4.640 | 0.622 | 0.535 |
| `rain-589359.csv` | current | 4,263 | 905.87 | 3403.09 | — | — | — |
| `rain-589359.csv` | 97c02a8 | 4,263 | 868.64 | 2866.99 | 1.000 | 1.043 | 1.187 |
| `rain-589359.csv` | zstd:3 | 74,183 | 3672.35 | 10020.64 | 17.402 | 0.247 | 0.340 |
| `rain-435510.csv` | current | 2,820 | 973.65 | 3972.46 | — | — | — |
| `rain-435510.csv` | 97c02a8 | 2,820 | 948.93 | 3232.90 | 1.000 | 1.026 | 1.229 |
| `rain-435510.csv` | zstd:3 | 65,488 | 3673.26 | 10477.88 | 23.223 | 0.265 | 0.379 |
| `rain-603111.csv` | current | 4,128 | 941.79 | 3681.29 | — | — | — |
| `rain-603111.csv` | 97c02a8 | 4,128 | 904.95 | 2936.80 | 1.000 | 1.041 | 1.254 |
| `rain-603111.csv` | zstd:3 | 69,009 | 3683.76 | 9904.23 | 16.717 | 0.256 | 0.372 |
| `rain-376412.csv` | current | 4,594 | 922.85 | 3656.95 | — | — | — |
| `rain-376412.csv` | 97c02a8 | 4,594 | 916.40 | 3012.40 | 1.000 | 1.007 | 1.214 |
| `rain-376412.csv` | zstd:3 | 70,078 | 3754.20 | 10036.01 | 15.254 | 0.246 | 0.364 |
| `rain-031555.csv` | current | 2,873 | 959.96 | 4121.37 | — | — | — |
| `rain-031555.csv` | 97c02a8 | 2,873 | 970.19 | 3052.80 | 1.000 | 0.989 | 1.350 |
| `rain-031555.csv` | zstd:3 | 64,414 | 3860.87 | 10725.87 | 22.420 | 0.249 | 0.384 |
| `eccc-6158731.csv` | current | 58,865 | 299.05 | 1057.09 | — | — | — |
| `eccc-6158731.csv` | 97c02a8 | 58,865 | 306.91 | 959.83 | 1.000 | 0.974 | 1.101 |
| `eccc-6158731.csv` | zstd:3 | 202,402 | 978.76 | 2629.47 | 3.438 | 0.306 | 0.402 |
| `eccc-7025251.csv` | current | 61,933 | 274.31 | 1067.34 | — | — | — |
| `eccc-7025251.csv` | 97c02a8 | 61,933 | 289.97 | 922.86 | 1.000 | 0.946 | 1.157 |
| `eccc-7025251.csv` | zstd:3 | 207,783 | 1018.08 | 2712.98 | 3.355 | 0.269 | 0.393 |

## Controls (6 files)

| Baseline | Smaller | Faster encode | Faster decode | Both faster | Smaller + faster encode | Both size and encode ≥10× |
|---|---:|---:|---:|---:|---:|---:|
| 97c02a8 | 0 | 6 | 6 | 6 | 0 | 0 |
| zstd:3 | 6 | 3 | 3 | 3 | 3 | 0 |

| Input | Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × |
|---|---|---:|---:|---:|---:|---:|---:|
| `9447130-predictions.csv` | current | 6,939 | 925.70 | 2149.96 | — | — | — |
| `9447130-predictions.csv` | 97c02a8 | 6,939 | 451.41 | 1337.04 | 1.000 | 2.051 | 1.608 |
| `9447130-predictions.csv` | zstd:3 | 200,908 | 491.38 | 1400.19 | 28.953 | 1.884 | 1.535 |
| `9447130-water_level.csv` | current | 8,041 | 409.69 | 1636.52 | — | — | — |
| `9447130-water_level.csv` | 97c02a8 | 8,041 | 384.52 | 825.38 | 1.000 | 1.065 | 1.983 |
| `9447130-water_level.csv` | zstd:3 | 49,738 | 709.13 | 1932.03 | 6.186 | 0.578 | 0.847 |
| `8443970-predictions.csv` | current | 7,207 | 851.45 | 1964.91 | — | — | — |
| `8443970-predictions.csv` | 97c02a8 | 7,207 | 451.04 | 988.03 | 1.000 | 1.888 | 1.989 |
| `8443970-predictions.csv` | zstd:3 | 198,022 | 477.23 | 1366.36 | 27.476 | 1.784 | 1.438 |
| `8443970-water_level.csv` | current | 9,180 | 423.95 | 1563.63 | — | — | — |
| `8443970-water_level.csv` | 97c02a8 | 9,180 | 391.30 | 846.86 | 1.000 | 1.083 | 1.846 |
| `8443970-water_level.csv` | zstd:3 | 50,979 | 606.75 | 1751.27 | 5.553 | 0.699 | 0.893 |
| `8724580-predictions.csv` | current | 5,577 | 942.08 | 1891.92 | — | — | — |
| `8724580-predictions.csv` | 97c02a8 | 5,577 | 475.30 | 996.97 | 1.000 | 1.982 | 1.898 |
| `8724580-predictions.csv` | zstd:3 | 147,242 | 626.40 | 1530.82 | 26.402 | 1.504 | 1.236 |
| `8724580-water_level.csv` | current | 7,529 | 391.58 | 1684.29 | — | — | — |
| `8724580-water_level.csv` | 97c02a8 | 7,529 | 357.48 | 886.67 | 1.000 | 1.095 | 1.900 |
| `8724580-water_level.csv` | zstd:3 | 40,924 | 721.16 | 1931.19 | 5.436 | 0.543 | 0.872 |
