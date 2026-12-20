# Prism v7 Benchmark Harness

Stdlib-only multi-competitor harness (`bench_v7.py`) enforcing the frozen evaluation protocol in [docs/RESEARCH-JOURNAL.md](../../../docs/RESEARCH-JOURNAL.md).

## Commands

Smoke test over `samples/` (fast, development only):

```sh
python3 lab/realworld/v7_bench/bench_v7.py \
  --inputs samples \
  --prism target/release/prism \
  --warmup 1 --rounds 3 --small-rounds 5 \
  --out-dir target/w-bench-smoke
```

Pinned manifest run (single-thread baseline; full 9/15 rounds):

```sh
python3 lab/realworld/v7_bench/bench_v7.py \
  --manifest lab/realworld/production/manifest.tsv \
  --data-dir target/field-fresh \
  --prism target/release/prism \
  --threads 1 --warmup 1 --rounds 9 --small-rounds 15 \
  --out-dir target/v7-dev-tables
```

Pin to one core on Linux with `--pin-cpu 0`. Run multi-thread comparisons separately with `--threads 4` (single-thread-only presets are marked `skipped_single_thread_only`).

Optional modes:

- `--prism-modes prism-v1-6,prism-v7,prism-v7-ultra,zstd-3,zstd-19,zstd-22,brotli-5,brotli-11,gzip-6,lz4-1`: restrict codecs.
- `--codec-bin PATH --codec-bin-specs v7:3,v7:9,zstd:3,zstd:19,zstd:22,br:5,br:11`: run an in-memory driver emitting CSV columns `round,codec,input_bytes,output_bytes,enc_ns,dec_ns,ttfb_ns,frame_sha256,ok` (kept separate from CLI scorecard).
- `--equal-transform-control "CMD"`: diagnostic hook calling `CMD <input_path> <transformed_out_path>`, then compressing that exact transformed stream with every non-Prism baseline into `equal_transform.csv`.
- `--v7-flag` / `--v7-ultra-flag`: override CLI flags once PZS v7 lands (auto-detected from `prism compress --help`; reported `unavailable_flag_not_in_cli` until present).

## Outputs

- `raw_samples.csv`: every measured round (size, `enc_ns`, `dec_ns`, frame SHA-256, `PZS-vN` magic, verification flag).
- `scorecard.json`: machine-readable environment, versions, window logs, medians, IQRs, 95% bootstrap CIs vs `zstd-3`, peak RSS, streaming TTFB, category win counts, totals with/without largest file, `strongest_counterexample`, and `honest_losses`.
- `scorecard.md`: human-readable summary tables.

## Anti-Cheat Rules

1. **Zero `--verify` asymmetry**: timed encode never runs `--verify`; every decode runs in a fresh child process and checks full SHA-256 against the input.
2. **All costs charged**: CLI encode covers startup, I/O, auto-detection, transforms, retries, fallback re-encodes, headers, and checksums.
3. **Separate probes**: peak RSS (`VmHWM` on Linux, `/usr/bin/time -l` bytes÷1024 on macOS) and unknown-size `stdin -> stdout` streaming decode/TTFB run outside timing rounds.
4. **Equal-transform control**: any domain transform claiming >1.5× gain must also report non-Prism encoders on the identical transformed bytes.
5. **No holdout peeking**: all existing `lab/realworld/` manifests are dev/regression data. Do not download or inspect unseen holdout files until the candidate commit is frozen and logged in `docs/RESEARCH-JOURNAL.md`.
6. **Report every loss**: never drop timeouts, fallbacks, outliers, or incompressible expansions.

## Category Definitions

Manifest TSV accepts `file`, `sha256`, and optional `category`, `bytes`, `url`, `member`, `license`, `source_group`, `split`. Standard categories: `prose`, `web`, `multilingual`, `source_code`, `logs`, `jsonl`, `tables`, `database`, `binaries`, `documents`, `raw_images`, `audio`, `scientific`, `small`, `large`, `incompressible`.

For `incompressible`, the predeclared expansion gate is `packed <= floor(raw * 1.001) + 64` for inputs ≥64 KiB and `packed <= raw + 64` for smaller inputs.
