# Separate Lossy Quality / Cost / Speed Chart (Apple M5 Max, `mlx==0.33.0`)

> **Strict separation (§7):** Lossy quantized baselines (`mlx_q8`, `mlx_q4`, `mlx_mxfp4`) **fail Contract A & Contract B** and are NEVER ranked on exact leaderboards. Shown strictly for quality/memory/cost/speed context.
> **Energy & Contention disclosure:** `gpu_rail_only_ioreport_nj` (`raw / above_idle` + `GPUPH P13%`); `whole_system_power = UNVERIFIED_UNPRIVILEGED`. `HF_HUB_OFFLINE=1`, `0 B` downloaded. Units: decimal `MB = 10^6 B`, binary `GiB = 2^30 B`. Run occurred under elevated external host load (`loadavg1 = 19.6–25.1`, `loadavg5 = 30.3–38.3`); treat `tok/s`, `ms`, and `mJ/t` as contended single fresh-process exploratory measurements (rerun at `loadavg1 <= 4.0` for publication timing). Note `dt_s` fix verified (`above_idle < raw` on all rows); `qwen7b mlx_bf16` caught a transient GPU spike during its `0.25s` idle probe (`141.81 raw / 9.48 >idle`).

## `smollm17b` (6 prompts × 64 tok, single fresh-process runs)

| Arm | `b/w` | `fp_peak` (MB / GiB) | Load / Conv (`s`) | BE reqs | Cold / Warm TTFT (`ms`) | `pf14/128/2k` (`ms`) | `b=1` / `b=4` (`t/s`) | GPU `mJ/t` raw / >idle (`P13%`) | `top1%` / `cos` / `max_abs` | Greedy % | `la1` pre/post |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlx_bf16` | 16.000 | 5059.9 / 4.71 | 0.27 / 0.00 | — | 35.5 / 10.2 | 9.61 / 15.38 / 304.36 | 107.6 / 361.7 | 62.91 / 53.02 (1.7%) | 100.0% / 1.0000 / 0.00 | 100.00% | 25.1 / 24.5 |
| `mlx_q8` | 8.500 | 5398.1 / 5.03 | 0.61 / 0.59 | 2.5 | 21.3 / 13.0 | 7.11 / 19.86 / 737.48 | 180.4 / 447.5 | 68.67 / 64.69 (1.9%) | 97.9% / 0.8797 / 6.40 | 82.03% | 22.9 / 22.9 |
| `mlx_q4` | 4.501 | 4542.2 / 4.23 | 0.61 / 0.59 | 1.7 | 23.6 / 11.2 | 5.17 / 16.78 / 685.51 | 259.1 / 690.0 | 81.25 / 78.72 (9.0%) | 97.9% / 0.1044 / 33.88 | 24.48% | 21.9 / 21.9 |
| `mlx_mxfp4` | 4.251 | 4488.1 / 4.18 | 0.55 / 0.54 | 1.6 | 23.8 / 10.1 | 6.36 / 22.28 / 723.4 | 250.2 / 551.7 | 83.44 / 80.72 (17.5%) | 87.5% / -0.1438 / 35.75 | 11.46% | 21.0 / 20.6 |

## `qwen7b` (6 prompts × 64 tok, single fresh-process runs)

| Arm | `b/w` | `fp_peak` (MB / GiB) | Load / Conv (`s`) | BE reqs | Cold / Warm TTFT (`ms`) | `pf14/128/2k` (`ms`) | `b=1` / `b=4` (`t/s`) | GPU `mJ/t` raw / >idle (`P13%`) | `top1%` / `cos` / `max_abs` | Greedy % | `la1` pre/post |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlx_bf16` | 16.000 | 17273.5 / 16.09 | 1.85 / 0.00 | — | 238.6 / 34.0 | 103.24 / 168.87 / 1660.12 | 27.5 / 76.2 | 141.81 / 9.48* (0.2%) | 100.0% / 1.0000 / 0.00 | 100.00% | 19.6 / 19.8 |
| `mlx_q8` | 8.500 | 11808.7 / 11.00 | 2.02 / 1.98 | 2.5 | 82.4 / 28.4 | 28.17 / 115.06 / 1608.02 | 41.9 / 107.8 | 139.71 / 109.94 (0.2%) | 100.0% / 0.9988 / 0.81 | 72.40% | 23.4 / 22.9 |
| `mlx_q4` | 4.500 | 8000.6 / 7.45 | 2.35 / 2.27 | 1.8 | 70.7 / 21.6 | 22.7 / 109.75 / 1561.61 | 62.5 / 168.7 | 140.01 / 124.06 (0.8%) | 95.3% / 0.8488 / 6.39 | 48.96% | 21.4 / 21.6 |
| `mlx_mxfp4` | 4.250 | 7761.2 / 7.23 | 2.16 / 2.10 | 2.0 | 111.4 / 23.9 | 26.69 / 100.03 / 1782.71 | 50.1 / 125.3 | 160.27 / 152.71 (1.4%) | 93.0% / 0.7103 / 14.19 | 33.07% | 21.9 / 21.7 |

*\*`qwen7b mlx_bf16` idle-probe spike (`141.81 raw / 9.48 >idle`) due to `loadavg=19.6–35.2` during the `0.25s` idle window.*

### Reference Exact Context (`@auditor #123`, `pairs=10`, separate run)
- `Qwen2.5-7B`: `ba12_g4_lex` (Contract B, `12.028 b/w`, `11.78 GiB`, `42.95 t/s`, `284.8/266.3 mJ/t`, `P13=3.0%`), `prism_spec_e1m7` (Contract B, `13.007 b/w`, `11.86 GiB`, `54.38 t/s`, `849.8/833.2 mJ/t`, `P13=8.9%`), `binade_r4_official` (`0.32.2`, `12.072 b/w`, `13.75 GB`, `40.19 t/s`).
- `SmolLM2-1.7B`: `ba12_g4_lex` (`136.87 t/s`, `3.41 GiB`, `91.0/88.8 mJ/t`), `prism_spec_e1m7` (`147.71 t/s`, `3.36 GiB`, `347.6/345.6 mJ/t`).
