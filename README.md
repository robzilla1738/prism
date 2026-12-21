# Prism

Prism is an archiver that can compress supported formats from the inside and
restore the original bytes exactly. It can unpack the structure of files such
as PDFs, ZIP/Office documents, and gzip streams, compress the underlying data,
and record what it needs to reconstruct the original container. Other files
can be stored and compressed without interpreting their format.

**Public source preview.** Try it on copies of your data. The
archive encryption has not been independently audited, Vault does not encrypt
snapshots at rest, and neither should be your only way to recover important
data. Prism uses its own `.pzm` format; export TAR or ZIP when recipients do
not have a Prism reader.

The CLI reports `prism 1.1.0 (PZM v1)`. This is the software version and archive family. [Format 1.2](SPEC.md) describes additional archive features in this source tree. Individual stream versions are separate. Use a build that supports the features a file actually uses.

## Choose a command

| Goal | Command | Output |
|---|---|---|
| Preserve files, names and metadata | `prism pack` | A `.pzm` archive for `verify`, `cat`, `unpack` or `export` |
| Compress one byte stream or a pipe | `prism compress` | `PZS\x01` (default, CRC32) or **`PZS\x07` (`--v7` fast / `--ultra` dense, CRC32C)** |
| Try a legacy specialized encoder | `prism compress` with `--lzx`, `--text`, `--table`, `--raster` | Experimental PZS v3–v6 whole-file frame without a content checksum |
| Retain revisions | `prism vault` | A local snapshot store (`PVM3+WAL`, `PV7P\x01`, `PVSC\x01`, warm `VaultSession`, optional `PVAE\x01` `--key-file`) with archive export |
| Query compressed CSVs | `prism query` | Column-filtered aggregations over `PZS\x07` tables without full materialization |
| Native compressed search | `crates/prism-search` | `PSFM\x01` FM-index, `PSGS\x01` grammar search, SQL compute, `PSDC\x01` docs, `PVSI\x01` Vault search ([`docs/PRISM-SEARCH.md`](docs/PRISM-SEARCH.md)) |

See [`docs/FORMAT-SPEC.md`](docs/FORMAT-SPEC.md) for the `PZS\x07` wire format and the [stream guide](docs/STREAMS.md) for `PZS\x01` limits and examples. Prism is currently rated **Breakthrough Level 1 — Competitive** ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)); it does **not** yet claim general-purpose superiority over Zstandard or Brotli.

## Try it

From the repository root with Rust and Cargo installed, build the CLI and check a byte-exact round trip:

```bash
cargo build --release --locked --offline -p prism-cli
prism="$PWD/target/release/prism"
demo="$(mktemp -d)"
mkdir "$demo/input"
printf 'Keep this file byte for byte.\n' > "$demo/input/hello.txt"

"$prism" pack "$demo/input" "$demo/demo.pzm" --profile balanced
"$prism" verify "$demo/demo.pzm"
"$prism" unpack "$demo/demo.pzm" "$demo/recovered"
cmp "$demo/input/hello.txt" "$demo/recovered/hello.txt"

# Optional: make an archive anyone with a TAR reader can open.
"$prism" export "$demo/demo.pzm" "$demo/demo.tar"
```

See `target/release/prism --help` for profiles and commands. The Rust workspace has no
external crates. The [contribution guide](CONTRIBUTING.md) explains how to
run the full Rust, JavaScript, WASM, C, and Python checks.

- [Moonshot directive](docs/MOONSHOT.md), [architecture](docs/ARCHITECTURE.md), [format specs & `PZS\x07`](docs/FORMAT-SPEC.md), [conformance vectors](docs/conformance-vectors.json)
- [Benchmarks](docs/BENCHMARKS.md), [reproducibility](docs/REPRODUCIBILITY.md), [competitors](docs/COMPETITORS.md), [research journal](docs/RESEARCH-JOURNAL.md), [whitepaper](docs/RESEARCH-WHITEPAPER.md)
- [Breakthrough rating](docs/BREAKTHROUGHS.md), [known limitations](docs/KNOWN-LIMITATIONS.md), [failed experiments](docs/FAILED-EXPERIMENTS.md)
- [Vault](crates/prism-vault/README.md), [C/Python embedding](crates/prism-ffi/README.md), [web/JS decoder](web/README.md)
- [Security and `unsafe` audit](SECURITY.md), [roadmap](ROADMAP.md), [release checklist](docs/RELEASING.md)

Prism is licensed under [Apache License 2.0](LICENSE).

## What the benchmarks show

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`bindings/dashboard/index.html`](bindings/dashboard/index.html) for complete raw-CSV-backed results (incl. excl-largest, excl-category, tail percentiles, and worst regressions). Key verified figures as of `cf63f4a` (`phase10-checkpoint`):

| Workload | Measured result | Evidence |
|---|---|---|
| **Sealed one-shot `holdout-v5` (230 unseen real files, `5.363 GiB`, 22 categories, `2,067/2,067` `0` fail)** | `v7:auto` vs `zstd:3`: **`-9.22%`** (eq `-5.33%`), **`893.79 > 847.93 MB/s` enc (`+5.4%`)**, `1,872.75 < 1,933.42` dec (`-3.1%`), `105/230` sm, **`14/230` j (`8/14` non-ML)**; **excl. largest (`hf_mxbai`) wins all 3 axes** (`-9.55%`, `875.4 > 811.2`, `1,999.5 > 1,957.6`). ex-`ml_tensors` (`2.197 GiB`): `-3.36%`, `8` j, `619.8 < 795.2` enc. vs `lzfse:1`: **`-10.33%`, `4.03×` enc, `+24.9%` dec, `50/230` j**. Dense `166` `<= 8 MiB`: `v7:l8` **`686.6 > 509.5` dec (`+34.8%`)**; `v7:ultra` **`-1.26%`** (`+0.16%` ex-audio, **`14` j / `9` non-audio**, `-7.36%` vs `z22`); `v7:l10` **`-1.51%`** (**`-0.13%` ex-audio**). | [`scorecard.md`](lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md) |
| **Phase 10 Cross-arch CI (`bench_v7.yml` `50697467895`, AMD EPYC 7763 / AMD EPYC 9V74 / ARM Neoverse-V3)** | **`310/310`** `v7:*` pairs bit-exact identical; **`276/276`** CLI SHA-256 passes; `nontable` **`8/8` smaller all 3** (`2/8` j on V3); `holdout-v1` `v7:auto` `4/40` j on V3 (`+0.76%` vs P9), `v7:ultra` **`-4.37%` vs `br:11` (`17/40` s+e)**, `v7:l10` **`-4.73%`**. *Project-run GitHub CI, not third-party replication.* | [`cross_arch/README.md`](lab/realworld/v7_bench/evidence/phase10/cross_arch/README.md) |
| **Prism Search (official uncontended, dev)** | `PSFM\x01` (`18.71 MB`): **`-17.47%` < `zstd:3`**, **`7.87×` < `SQLite FTS5`**, `exact_rare` **`4.82 ms` (`2.09×` vs `rg`)**; `TableV2` (`seaborn_diamonds.csv`): **`-30.44%` < `Parquet zstd`**, **`1.87` vs `2.09 ms`**; 15-commit `UnifiedFmIndex`: **`7.75 ms` (`31.0×` vs `git grep`, `239.6×` vs `git checkout+rg`)**. *Sidecars currently plaintext; see disclosures.* | [`PRISM-SEARCH.md`](docs/PRISM-SEARCH.md) |
| **`prism-vault` `PVM3+WAL` + `PVAE` (15 real commits, `106.2 MB` logical, dev)** | **All 3 modern modes beat total `.git/`**: `--ultra` **`-18.9%`** (`-26.1%` packs, `32.6 ms` `--changed` = **`2.55×` vs Git**), `--v7` `-0.52%`, `--v7 PVAE` `-0.48%` (**`+0.041%`** overhead); 600-file latency **`12.74 ms` in-proc full-walk / `7.92 ms` warm `FullFsync` / `1.34 ms` min `DeferredFlush`** (non-durable until `flush()`). | [`vault/scorecard.md`](lab/realworld/v7_bench/evidence/phase10/vault/scorecard.md) |

Reproduce across Intel/AMD/ARM with `bash lab/realworld/v7_bench/reproduce_anywhere.sh` ([`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)). Legacy PZS v3–v6 results remain archived in [`lab/README.md`](lab/README.md).

## Experimental streams

Choose one preset explicitly. The current CLI detects the stream version during decompression. Each experimental encoder buffers the input and accepts up to 1 GiB raw. Keep the originals and compare the restored bytes.

```bash
./target/release/prism compress --table readings.csv readings.pzs
./target/release/prism decompress readings.pzs restored.csv
cmp readings.csv restored.csv
```

| Mode | Example input | Implementation |
|---|---|---|
| `--lzx -9` | General binary data | [LZX v3](crates/prism-lzx/src/lib.rs) |
| `--text` | HTML or long text | [Text v4](crates/prism-lzx/src/text.rs) |
| `--table` | CSV, TSV, regular time series | [Table v5](crates/prism-lzx/src/table.rs) |
| `--raster` | Binary PGM/PPM or uncompressed BMP | [Raster v6](crates/prism-lzx/src/raster.rs) |

## More CLI examples

These are separate examples. Substitute your own input paths and use fresh destinations. The server runs until stopped.

```bash
# Pack using named profiles (fast | balanced | dense | seekable) or explicit --level 1..9
./target/release/prism pack ./my_folder ./my_folder.pzm --profile balanced
./target/release/prism compare ./my_folder --json --redact-paths

# Universal zero-dep export for recipients without Prism
./target/release/prism export ./my_folder.pzm ./my_folder.tar
./target/release/prism export ./my_folder.pzm ./my_folder.zip

# Persistent canonical chunk-level Vault snapshots
./target/release/prism vault init ./my_vault
./target/release/prism vault snapshot ./my_vault ./my_folder --label v1
./target/release/prism vault stats ./my_vault
./target/release/prism vault verify ./my_vault HEAD
./target/release/prism vault export ./my_vault HEAD ./snapshot_v1.pzm

# With a telemetry.jsonl entry, use Seekable for strict partial reads.
./target/release/prism pack ./my_folder ./seekable.pzm --profile seekable
./target/release/prism cat ./seekable.pzm telemetry.jsonl --range 0:4096 --strict -o ./head.bin

# Serve an archive locally over WebDAV and HTTP
./target/release/prism serve ./my_folder.pzm --addr 127.0.0.1:7960 --strict-range

# Single-stream codec, like gzip/zstd (levels 1..9, stdin/stdout with -)
./target/release/prism compress big.log big.log.pzs -6 -T 4
./target/release/prism decompress big.log.pzs big.log.out
tar cf - ./my_folder | ./target/release/prism compress - - -3 > my_folder.tar.pzs
```

## Implementation map

- [Archive reader and packer](crates/prism-archive) use the [instruction model](crates/prism-isa), [virtual machine](crates/prism-vm), [structured data transforms](crates/prism-lift) and [container handling](crates/prism-peel).
- [The CLI](crates/prism-cli) exposes archive commands, the default stream, [experimental codecs](crates/prism-lzx) and [Vault](crates/prism-vault).
- [C bindings](crates/prism-ffi), [WebAssembly](crates/prism-wasm) and [JavaScript](web) expose different subsets. Consult each interface before choosing a target.
- [The original preview README](https://github.com/robzilla1738/prism/blob/33335548e5ba56474d783919e542db241191e12b/README.md) preserves the detailed change history and legacy tables. The early wild-corpus figures lack a reproducible input set and are excluded from the current comparisons.
