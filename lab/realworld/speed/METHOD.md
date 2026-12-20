# Measuring changes to Prism table:6

From the repository root, use Bash, Python 3, rustc, git, tar, shasum and pkg-config with Brotli and Zstandard development libraries. The checkout must include commit `97c02a866a24b74c6cbd38dd9e3031f22cbdf7c5`. Pick a fresh output directory for each run.

```sh
bash lab/realworld/speed/run.sh target/speed-run
python3 lab/realworld/speed/summary.py target/speed-run
```

The first command builds, measures and generates the report. The second regenerates just the report from the saved CSVs. The optional second and third parameters specify cache directories for the original tables and new stations.

The runner verifies the [production manifest](../production/manifest.tsv) and [new station manifest](manifest.tsv) against the exact bytes sent to each benchmark process. The second suite uses the same two [NOAA CO-OPS products](https://api.tidesandcurrents.noaa.gov/api/prod/) as the original benchmark, with Seattle, Boston and Key West for July 2025. We chose these stations before timing the new codec on them. These are same-format replications. They share a provider with the original prediction files. The one-minute predictions are generated, and the six-minute water levels are measurements.

The runner records the name, SHA-256 and byte count of each input in manifest order in `inputs.csv`. The first file corresponds to `001.csv`, the second to `002.csv` and so on.

Both Prism builds use the same compiler, crate name and optimization flags. Distinct Rust metadata tags let the driver link both versions into one executable. The baseline comes from a git archive. The candidate comes from a copy of the working tree, including any local edits. `environment.txt` records its source hashes, host and tool versions. Zstandard uses the [production harness](../compare.rs) at level 3.

Each file gets a fresh process. The three codecs run in memory on one thread. The order rotates one slot per round, placing each codec first, second and third three times apiece across nine measured rounds. Round zero warms up every codec. Separate clocks cover encode and decode including output allocation. Input reads, verification and logging fall outside both clocks. Every decode must reproduce the original bytes, and both Prism versions must reproduce the baseline warmup frame byte for byte in every round.

The report compares per-file medians and counts strict wins with no tolerance. Tiny timing differences can change sign across runs. Repeat on an idle host before interpreting small gains. The production and control counts are separate. A file contributes one vote regardless of size, and multiple files can share a provider and format.

## Results on Apple M5 Max

In the [first run](results/summary.md) and [repeat](repeat/summary.md), all 24 Prism outputs matched the previous build byte for byte. Prism decoded faster than the previous build on all 24 in both runs. It encoded faster on 21 and 22 respectively. Small regressions differed by file between runs. The first run overlapped part of a release test build. The second used a fresh benchmark build on the same machine.

Prism produced smaller output than Zstandard 3 on 24 of 24 tables. It also encoded and decoded faster on the same six of 24 in both runs. These were all six prediction files. For those files, dividing Zstandard 3 bytes by Prism bytes gave 26.31–28.96. Across the two runs the per-file encoding speedups ranged from 1.34× to 1.89× and decoding from 1.16× to 1.54×, with bounds rounded outward. Zstandard 3 won both speed comparisons on every other file, including all recorded water levels. No file cleared 10× on size and encoding speed together against Zstandard 3.

The fast path parses timestamp and decimal pairs directly into the existing predictors. The decoder reuses the date when it stays unchanged and formats time from a minute-of-day lookup. Other tables can use faster field splitting, single-byte varint reads and numeric formatting. No input names or station identifiers are available to either codec.

## Linux x86-64 replication

The [GitHub Actions job](https://github.com/robzilla1738/prism/actions/runs/50637068144) ran [commit 3333554](https://github.com/robzilla1738/prism/tree/33335548e5ba56474d783919e542db241191e12b) on an AMD EPYC 7763. The [Linux report](linux/summary.md) uses the same script and input hashes as the Mac runs. The [environment](linux/environment.txt), [original suite](linux/production/) and [new stations](linux/controls/) are transcribed from the job log. Rebuild the report with `python3 lab/realworld/speed/summary.py lab/realworld/speed/linux` or rerun the [manual workflow](../../../.github/workflows/speed.yml) with full Git history.

Prism matched all 24 previous frames and produced smaller outputs than Zstandard 3 on all 24. It encoded faster on six and decoded faster on five. All five joint speed wins were predictions. The Galveston prediction decode ratio was 1.001× and Key West was 0.986×. The strict count includes the first and excludes the second. Neither difference establishes a robust speed advantage. All six observed water-level files lost on both speeds. No input reached 10× on both size and encoding speed against Zstandard 3.

These are two architectures tested by the project. Independent third-party reproduction remains open. For the same compressor settings on new data, record a new input manifest and keep the published one unchanged.
