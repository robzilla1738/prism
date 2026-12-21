# Contributing to Prism

Prism welcomes compression results, format feedback, independent decoder
work, portable fixtures, and small patches with reproducible tests. See
the [roadmap](ROADMAP.md) for what has shipped and what remains open.

## Build and test

Run the workspace tests from the repository root with Rust and Cargo installed.
The separate `fuzz/` project is outside this workspace.

```bash
cargo test --workspace --release --locked --offline
```

For the full set of preview checks, use a Linux machine with Bash, Rust via
rustup, Node.js (for example, 22), Python 3 and a C99 compiler.

```bash
rustup target add wasm32-unknown-unknown
bash lab/verify.sh
```

This runs the Rust workspace tests (`--locked --offline`), checks the synthetic golden archive
against regenerated payloads, and runs the pure JS decoder tests,
Rust/JS/WASM differential matrix, and C/Python FFI smoke tests. It requires
the WASM binary and performs **zero AI model-weight downloads**. The
[GitHub Actions workflow](.github/workflows/verify.yml) runs the same command
on Ubuntu 24.04 for pull requests and pushes to `main`. Its separate ARM64
job runs the following subset on an ARM64 runner (also `--locked --offline`):

```sh
cargo test --release --locked --offline -p prism-lzx
cargo test --release --locked --offline -p prism-cli --test stream_cli
```

## Benchmark changes

Conformance CI does not time codecs. The [cross-arch PZS v7 benchmark](.github/workflows/bench_v7.yml),
[rain gauge](.github/workflows/rain.yml), and [table speed](.github/workflows/speed.yml)
workflows run on manual `workflow_dispatch` only. `bench_v7.yml` installs native
codec libraries via `apt-get` and fetches SHA-256-pinned public non-model datasets
(`dev` and `holdout-v1`); `rain.yml` and `speed.yml` fetch NOAA CSV datasets. None
of the workflows download AI model weights. The speed workflow needs Git history
for the baseline encoder. Follow the
[public table protocol](lab/realworld/production/README.md) or
[speed comparison](lab/realworld/speed/METHOD.md) to reproduce those runs.
Keep tuning inputs separate from held-out evaluations. Record the corpus,
commands, tool versions, input hashes, full frame sizes, raw timings, thread
counts and competitor settings. Check each decoded output against its original.
Report size, encode time and decode time separately, including regressions
and fallbacks. [Prism Lab](lab/README.md) also provides synthetic fixtures.

## What makes a useful contribution

- For correctness changes, add a small test that verifies restored bytes,
  including the expected length. Explain versioning and reader compatibility
  for [archive](SPEC.md) or [stream](docs/STREAMS.md) changes.
- Keep fixtures synthetic or document where they came from and what permits
  redistribution. Don't submit customer data, credentials, or archives that
  you aren't allowed to share.
- Follow [SECURITY.md](SECURITY.md) for a private report if a bug could affect
  security. Limit ordinary bug reports to non-sensitive data.

Submit contributions you are authorized to share under the
[Apache License 2.0](LICENSE).
