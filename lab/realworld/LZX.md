# Historical PZS v3 LZX measurements on Apple M5 Max

December 20, 2026 · macOS 27.2.1 · Rust 1.100.0 · Zstandard 1.6.0 · Brotli 1.2.1

These results were published in [3a3e260](https://github.com/robzilla1738/prism/tree/3a3e260). They measure the standalone LZX codec exposed by `prism compress --lzx`. Separate studies cover [web text](text/README.md), [table speed](speed/METHOD.md) and [raster prediction](nontable/SOURCES.md).

## What changed

The previous LZX encoder required x86 features even on ARM. The new build
keeps x86 feature selection inside the runtime dispatch and uses NEON to
compare match tags on ARM64. It also prefetches upcoming hash rows and match
candidates. The PZS v3 wire format is unchanged.

On Silesia the [first paired run](results/paired.txt) took a median 5.865 s
with the portable level 9 baseline and 3.309 s with the optimized encoder,
a 1.77× increase in throughput. The baseline was b0dcbaf with the two
unguarded x86 attributes removed so it could compile. Each pair used a
fresh process per build, one warmup and one measured run. Order was AB,
BA, AB. Both encoders and the release CLI produced the same 57,041,983
bytes, SHA-256 `a87fbd4815839ca1c7e7fead9ec2923ff173cc986954015087fbdac45985c177`.
The [fresh build repeat](results/confirmation.txt) took 5.176 s and 3.135 s respectively (1.65×).
The earlier [NEON-only Silesia](m5/silesia.csv) and [web](m5/web.csv)
runs precede ARM prefetching and are excluded from the tables below.

## How to read the results

Each row measures one thread in memory, including output allocation and
excluding disk I/O and verification. The harness rotates codec order,
discards round 0, and uses the median elapsed time of rounds 1–3.
MB/s refers to original bytes divided by elapsed time in decimal units.
Every invocation decoded and compared the entire input before recording
a sample. Zstandard uses the native one-shot API. Brotli uses generic mode
with a 24-bit window. Memory budgets differ between settings.

The machine was shared. Several benchmark processes ran concurrently,
without CPU pinning. Treat rates as local observations. Small differences
in speed need isolated replication. Settings are sampled, not exhaustive.
These measurements establish neither a universal ranking nor a speed
advantage at every matched size. No peak memory or energy claim is made.

## Silesia

The [12 original files](https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip)
are concatenated in ZIP order into one 211,938,580-byte input. This differs
from the 211,957,760-byte tar in PR 5. The previous speed ratio cannot be
directly transferred to this machine or input.

[Primary samples](results/silesia.csv) · [Nearby settings](results/nearby.csv)

LZX 8 saved 115,822 bytes (0.20%) versus Zstandard 10 at 82.4 versus
69.8 MB/s encoding. Their decode speeds were close enough to warrant a
repeat on an isolated machine. LZX 9 saved 0.41% versus Zstandard 14.
Its median encoding rate was 5.4× that of Zstandard 14, while its
decoding rate was 17% lower. Brotli 9 saved another 608,887 bytes
compared with LZX 9.

| Codec | Bytes | Encode MB/s | Decode MB/s |
|---|---:|---:|---:|
| LZX 9 | 57,041,983 | 67.7 | 1,629.2 |
| Zstandard 12 | 57,908,700 | 51.9 | 1,964.4 |
| Zstandard 14 | 57,275,020 | 12.6 | 1,967.1 |
| Brotli 9 | 56,433,096 | 7.2 | 683.6 |
| LZX 8 | 58,262,923 | 82.4 | 1,807.3 |
| Zstandard 10 | 58,378,745 | 69.8 | 1,740.2 |
| Zstandard 11 | 57,964,552 | 49.5 | 1,859.1 |
| LZX 10 | 56,898,717 | 54.3 | 1,578.9 |
| Brotli 6 | 58,573,058 | 70.8 | 673.3 |

## Web assets

[Eight pinned files](web_assets_sources.txt) were compressed separately.
Totals include every frame header. A single 8.18 MB HTML source accounts
for nearly two thirds of the input. This sample cannot predict site-wide
bandwidth or browser page load times.

[Web samples](results/web.csv) · [Maximum levels](results/web-max.csv)

LZX 9 saved 8,997 bytes over Zstandard 9 but encoded more slowly. At level
19 Zstandard beat LZX on both size and encoding speed. Raising LZX from
19 to 22 saved only 719 bytes. LZX 22 was still 4.60% larger than Brotli 11.
The subsequent [text preset](text/README.md) cut total bytes below Brotli 11 on this development set but used more on a six-file holdout.

| Codec | Bytes | Encode MB/s | Decode MB/s |
|---|---:|---:|---:|
| LZX 5 | 1,831,927 | 199.9 | 2,780.8 |
| Zstandard 5 | 1,836,681 | 304.0 | 2,752.3 |
| Brotli 5 | 1,707,067 | 135.6 | 1,238.6 |
| LZX 9 | 1,664,208 | 84.2 | 2,673.9 |
| Zstandard 9 | 1,673,205 | 141.9 | 2,978.8 |
| Brotli 9 | 1,564,103 | 40.1 | 1,309.4 |
| LZX 12 | 1,621,752 | 48.6 | 2,761.7 |
| Zstandard 12 | 1,622,404 | 75.8 | 2,950.9 |
| Zstandard 14 | 1,591,845 | 15.3 | 2,764.4 |
| LZX 19 | 1,452,864 | 3.4 | 2,880.5 |
| Zstandard 19 | 1,437,979 | 5.0 | 2,924.9 |
| Brotli 11 | 1,388,294 | 1.2 | 1,239.8 |
| LZX 22 | 1,452,145 | 2.3 | 2,739.2 |
| Zstandard 22 | 1,437,175 | 4.3 | 2,367.7 |

## Reproduce

Use Bash with Rust, Python 3.9+, curl, unzip, shasum, pkg-config and the
native Zstandard and Brotli development libraries. Run from the repo root. The script builds the local checkout. Use the linked revision for the original study.

```sh
bash lab/realworld/run_lzx.sh
```

The script prints its directory under target, verifies input hashes and
saves all rounds there. On ARM64, pass that directory as the argument to
`bash lab/realworld/arm_pair.sh` with commit b0dcbaf available locally.
To recompute the tables from the recorded data, run
`python3 lab/realworld/summarize_lzx.py lab/realworld/results/*.csv`.
