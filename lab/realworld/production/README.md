# Public table benchmark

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
