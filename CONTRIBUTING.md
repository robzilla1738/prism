# Contributing to Prism

Prism welcomes compression results, format feedback, independent decoder
work, portable fixtures, and small patches with reproducible tests. See
the [roadmap](ROADMAP.md) for what has shipped and what remains open.

## Build and test

From the repository root, with Rust and Cargo installed:

```bash
cargo test --workspace --release --locked --offline
```

For the full set of preview checks, use a Linux machine with Bash, Rust via
rustup, Node.js 22, Python 3, and a C99 compiler:

```bash
rustup target add wasm32-unknown-unknown
bash lab/verify.sh
```

This runs the Rust workspace tests, checks the synthetic golden archive
against regenerated payloads, and runs the pure JS decoder tests,
Rust/JS/WASM differential matrix, and C/Python FFI smoke tests. It requires
the WASM leg instead of silently skipping it. The
[GitHub Actions workflow](.github/workflows/verify.yml) runs the same command
on pull requests and pushes to `main`.

## What makes a useful contribution

- For correctness changes, add a small test that verifies restored bytes,
  not just that extraction returns successfully. Changes to the wire format
  should explain their versioning and compatibility impact in [SPEC.md](SPEC.md).
- For performance claims, include the corpus, command, tool versions, archive
  size, and encode/decode results. Compare equivalent work and report losses
  too. See [Prism Lab](lab/README.md) for a reproducible starting point.
- Keep fixtures synthetic or document where they came from and what permits
  redistribution. Don't submit customer data, credentials, or archives that
  you aren't allowed to share.
- Follow [SECURITY.md](SECURITY.md) for a private report if a bug could affect
  security. Limit ordinary bug reports to non-sensitive data.

Submit contributions you are authorized to share under the
[Apache License 2.0](LICENSE).
