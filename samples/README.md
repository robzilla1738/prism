# Synthetic v1.0 showcase

`demo_showcase.pzm` contains 12 original fixtures made by
[`generate_showcase.py`](generate_showcase.py). The generator uses only its own
formulas, literals, and the Python standard library. No imported payloads,
artwork, external assets, or extracted bytes from another archive are inputs.
[`demo_showcase.sha256`](demo_showcase.sha256) records the digests of the
generated source payloads independently of the archive index.

The corpus includes a four-stream vector PDF with distinct DEFLATE block
boundaries, baseline and multi-scan progressive JPEGs of the same coefficient
grid, interlaced indexed and RGB PNGs of the same raster (the latter exercises
the v1 Paeth spatial transform), two small Office document
revisions, an OBJ mesh, little-endian float readings, a 65,536-byte JSONL trace,
and TAR and GZIP containers that share the trace. The archive has no optional
header flags: this is a frozen v1.0 compatibility sample, not a fixture written
by the current writer on each test run. Tests use it to cover both direct
partial reads and strict rejection/full reconstruction for peeled entries.

## Validate from a source snapshot

Run from the root of this project. This works without `.git`, network access,
or a copy of the historical writer:

```sh
cargo build --release --locked --offline -p prism-cli
python3 samples/generate_showcase.py --verify-payloads --prism-bin target/release/prism
```

The script regenerates the source payloads in memory, uses the current CLI
to verify and unpack the checked-in archive into a temporary directory, then
compares the exact set of paths, all bytes, and the checked-in source digests.
This tests payload fidelity and reader compatibility, not writer reproducibility.

## Reproduce the exact archive

This is a maintainer-only check: the public repository starts from a
source snapshot and does not include the historical writer. In a checkout
that includes the historical v1.0 writer commit
`ecb3893db865f4ba8a82f0944684ee18bd56a8be`, use Python 3.12+ and a native Rust
toolchain (verified with Rust 1.83.0):

```sh
python3 samples/generate_showcase.py --check
```

This exports and builds only the historical writer's `Cargo.toml`,
`Cargo.lock`, and `crates/` in a temporary directory, packs the synthetic
inputs at level 6, and compares the resulting archive and manifest
byte-for-byte. The historical sample is never exported or read. Omit
`--check` to regenerate the two committed files, or pass `--prism-bin` to
reuse a CLI built from that exact historical commit.
