# Public table benchmark

Prism's experimental `--table` preset is designed for regular tables. See the [Mac results](final/summary.md), [raw timings](final/raw/), [Linux holdouts](linux/summary.md), [CLI frame hashes](final/cli.csv) and [column control](final/control.csv). All comparisons use [the same encoder](https://github.com/robzilla1738/prism/tree/4c3b609). The earlier experiment below records a failure that led to a change.

## Mac results

On the 18 public tables (59,230,826 original bytes), Prism produced smaller files and encoded faster than Brotli 5, Brotli 11, Zstandard 19 and Zstandard 22 on every input. Eight files met both 10× thresholds against Brotli 11 and Zstandard 19 and 22 simultaneously. Five were actual rainfall exports from one provider. Three were generated NOAA tide predictions. The three observed water-level files achieved size factors of 2.74–2.83 against the smallest of these baselines. The [per-file report](final/summary.md) includes every setting.

Zstandard 3 encoded and decoded faster on all 18 inputs. Prism decoded faster than Brotli 11 on three. None reached 10× across size, encoding and decoding. These 18 files include development data and shared schemas. They are not 18 independent trials. The [web asset results](../text/README.md) cover a different preset and show losses outside this workload.

The [final Mac run](final/environment.txt) measured Montréal separately with the runner's single-file option. All 18 inputs used PZS v5. A second download matched every input digest. The release CLI produced the same frame lengths as the benchmark and restored every original byte.

## Linux replication

Three held-out Environment Agency gauges passed both 10× thresholds on [GitHub Actions](https://github.com/robzilla1738/prism/actions/runs/50634939254). These were complete 2024 exports of recorded rainfall. For each row below, the denominator for size is the smallest baseline file, and the denominator for time is the fastest baseline encode time, across Brotli 11 and Zstandard 19 and 22.

| Gauge | Prism bytes | % of smallest baseline | % of fastest encode time |
|---|---:|---:|---:|
| Coalburn Whitehill | 4,128 | 7.19% | 0.27% |
| Colliford | 4,594 | 8.31% | 0.35% |
| Easby | 2,873 | 5.20% | 0.40% |

Zstandard 3 encoded all three faster than Prism. Every tested baseline decoded all three faster. The input format matters. The files repeat a long station identifier, have regular timestamps and contain many zero readings. The result applies to the complete exports. These three stations test one schema, and the Linux jobs used [different CPUs](linux/environment.txt). We have no independent third-party replication.

## Reproduce

Run from the repository root with Bash, rustc, Python 3, pkg-config and development libraries for Brotli and Zstandard. Use a fresh output directory. The optional second argument sets the input cache and the third selects one filename from the manifest.

```sh
bash lab/realworld/production/run.sh target/public-run
bash lab/realworld/production/run.sh target/one-run target/field-fresh rain-603111.csv
python3 lab/realworld/production/summary.py target/public-run
```

The runner verifies [input hashes](manifest.tsv), builds the codec and [comparison program](../compare.rs) with optimization, then runs each file independently. See [sources](SOURCES.md) and [rain gauge selection](RAIN.md). Upstream revisions can change the bytes. The runner rejects a mismatch.

Each codec gets the same unmodified bytes in memory on one thread. Brotli uses the native generic encoder with window log 24. Zstandard uses the native one-shot API. No shared dictionary or information from other files is available. The timer includes Prism's column detection, transform, compression and framing. Decode includes full reconstruction. File I/O and the byte comparison are outside the timers. Every sample must round-trip exactly. Round 0 warms up, then the runner takes three measurements with rotating order and reports medians. All frame bytes count. A simultaneous 10× result requires both compressed bytes and median encoding time at most one tenth of the same baseline on the same file. Decode is a separate metric.

The [manual Linux workflow](../../../.github/workflows/rain.yml) repeats the three held-out gauges on GitHub-hosted x86-64 runners. Its job logs include the tool versions and raw samples.

## Format and scope

The experimental PZS v5 frame contains the original length followed by a PZS v3 LZX level 6 frame. Its payload records the first line verbatim, separator, line ending, dimensions and length-prefixed columns. Constant fields are stored once. Numeric and calendar fields use reversible integer representations and a choice of values, differences or second differences, encoded as signed zigzag varints. Other columns retain the cell bytes. Splitting is byte-based. A second pass on irregular CSV skips commas inside quoted fields. Irregular layouts can fall back to ordinary LZX 6. This is a whole-file preset with no embedded checksum.

We used New York tides and observations, Saint-Nazaire schedules, Beijing air data and the first two rain files during development. San Francisco and Galveston were inspected in advance. The other schedules, weather and rental files were available for format inspection. The last three rain gauges were reserved as station holdouts. All five share one provider and schema. Tide predictions and schedules are generated or planned products. They must be distinguished from observed measurements.

## First run and follow-up

The [first Mac run](results/summary.md) used the codec in [3953e40](https://github.com/robzilla1738/prism/tree/3953e40). It includes Toronto, a new provider chosen after the initial codec was frozen, measured separately with the same runner. Rebuild that revision with the [17-file manifest](results/manifest.tsv) to reproduce the first comparison. Its [Linux replication](linux-initial/summary.md) covers the three held-out rain files. These [GitHub Actions jobs](https://github.com/robzilla1738/prism/actions/runs/50634452394) used separate x86-64 runners. The first setup attempt failed during package installation. The successful jobs built the same library versions as the Mac from verified sources.

The first Toronto test fell back to PZS v3 because quoted descriptions such as `"Drizzle,Fog"` changed the apparent number of fields. It used 181,184 bytes versus 135,975 for Brotli 11. The subsequent encoder retries irregular CSV with a quote-aware scan. Toronto became development data when we used it to debug that failure. We reserved Montréal for validation of the fix. Both airports share one Canadian schema. See [source notes](SOURCES.md) for the hours absent from the original data.

Apple M5 Max times are single-thread measurements on a shared machine. Some of the first run, rebuilds, and follow-up overlapped on separate cores. Expect timing variation. Each Linux job measures one gauge. No benchmark measures networking, disk throughput or peak memory.

## What explains the gain?

The [size control](final/control.csv) gives every compressor the same byte stream of predicted columns. It takes the PZS v5 frame apart, decompresses its inner LZX stream, then compresses the resulting columns with each native library. The program verifies the original frame against the input and every alternative decoder against those same column bytes. It counts the original version and size prefix for every variant. Only the LZX column is a supported PZS v5 stream. This diagnostic measures size only.

**Brotli 11 and Zstandard 19 and 22 each beat LZX 6 on all 18 transformed inputs.** For example, Coalburn Whitehill takes 4,128 bytes with Prism. Given Prism's transformed columns, Brotli 11 would need 3,346 bytes and Zstandard 22 would need 3,586 bytes including the same prefix. The large win on raw CSV comes from the column transform. There is no evidence here of a general 10× advantage for the underlying LZX codec.

Reproduce the control and check the release CLI separately. The CLI verifier checks each input digest, compares the actual frame length with the library benchmark and decodes the frame in a separate process. It emits the version, size and SHA-256 of each frame.

```sh
bash lab/realworld/production/control.sh target/field-fresh > target/control.csv
cargo build --release --locked --offline -p prism-cli
python3 -B lab/realworld/production/verify_cli.py target/public-run target/field-fresh
```
