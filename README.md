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
| Native compressed search | `prism search` | `PSFM\x01` FM-index, `PSGS\x01` grammar search, SQL compute, `PSDC\x01` docs, `PVAE`-encrypted `PVSI\x01` Vault search ([`docs/PRISM-SEARCH.md`](docs/PRISM-SEARCH.md)) |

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

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`bindings/dashboard/index.html`](bindings/dashboard/index.html) for complete raw-CSV-backed results (incl. excl-largest, excl-category, tail percentiles, and worst regressions). Key verified figures as of `497a83d` (`phase12-checkpoint`):

| Workload | Measured result | Evidence |
|---|---|---|
| **Sealed 51/49 one-shot `holdout-v7` (233 unseen real files, `5.258 GiB`, 22 categories, `113` providers, `2,155/2,155` `0` fail)** | `v7:auto` vs `zstd:3`: **`-10.40%` (`-355.4 MB`, `p50=-1.30%`, eq `+47.72%*` / `-6.93%` ex-`raster_raw`), `906.94 > 718.71 MB/s` enc (`+26.2%`), `2,823.06 > 1,823.00` dec (`+54.9%`), `154/233` (`66.1%`) sm, `25` j (`7` ML + `18` non-ML)**; wins all 3 axes excl. largest (`-8.62%`) and excl. any of **`21/22` cats**. ex-`ml_tensors` (`2.575 GiB`): **`-6.74%` (`-1.4%` d, `-17.2%` e, `18` j)**. Dense `176` `<= 8 MiB` (`BUG-008` absent, max `5.78 s`): **`v7:l8` wins all 3 axes vs `br:11` (first unseen! `-4.73%` / `-0.13%` ex-audio, `3.46×`/`3.09×` e, `+22.9%`/`+30.8%` d)**; `v7:ultra` **`-6.78%` / `-2.49%` ex-audio** (`3.17×` e). *Caught Phase 13 bugs: `BUG-009` (`piston_utc*.tga` `+6,064%`), `BUG-010` (`pydub_test-192khz-24bit.wav` `+33.91%`), `ghost_world-states.json` (`+52.76%` ultra).* | [`scorecard.md`](lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md) |
| **Phase 12 Cross-arch CI (`bench_v7.yml` `50712410950`, `AMD EPYC 9V74` ×2, `ARM Neoverse-N2`)** | **`310/310`** strict `out_bytes` bit-exact (`0` mismatches); **`276/276`** CLI SHA-256 passes; `holdout-v1` `v7:auto` **`8,323,587 B` (`-9.54%` vs `zstd:3`)**, `v7:ultra` **`6,722,904 B` (`-7.35%` vs `br:11`, `1/40` j)**, `v7:l10` **`-7.81%`**, `v7:l8` `+0.18%`. *Project-run GitHub CI (7 cumulative CPU gens), not third-party replication.* | [`cross_arch/README.md`](lab/realworld/v7_bench/evidence/phase12/cross_arch/README.md) |
| **Prism Search v3 (`prism search`, official uncontended dev)** | `PSFM\x01` v2 (`18.71 MB`): **`-13.51%` < `zstd:3`**, **`7.51×` < `SQLite FTS5`**, `4.14%` pure ovh, `exact_rare` **`3.65 ms` (`3.15×` vs `rg`)**, `locate+snippets` **`19.04 ms` (`8.31×`)**; **`TableV2` (`hash_join_agg`, `53,940`-row parity): `-30.44%` < `Parquet zstd`, `1.44×` build, `2.300 ms` (`1.78×` vs `PyArrow 4.092 ms`; join `0.303 ms`)**; 15-commit `UnifiedFmIndex`: **`4.19 ms` (`57.0×` vs `git grep`, `chunks_decompressed=0`)**; **`sync_changed_at` `50 µs` med** (`flush=4.20 ms`). | [`PRISM-SEARCH.md`](docs/PRISM-SEARCH.md) |
| **`prism-vault` Phase 12B.2 vs `git gc` vs `restic 0.20.0` (15 real commits, `159.42 MiB` logical, dev)** | **All 3 modern modes beat both `.git/` & `restic`**: `--ultra` (`PV7P\x02` lazy) **`-19.3%` vs `.git/` (`-52.6%` vs `restic`, `sel_restore 48.7 ms` = `15.8×` `restic`, `1-file 51.7 ms`)**; `--v7` `-2.25%` (`--changed 28.3 ms` = `2.42×` Git / `30.4×` `restic`); `--v7 PVAE` `-2.22%` (**`+0.025%`** enc ovh, **`23.9×` `--changed/FullFsync` vs `restic`**); 600-file cold `--changed` `16.90 ms` / `15.83 ms` `SyncData` / `12.14 ms` deferred (non-durable until `flush()`); `PrismDrive` hot read median **`-2.9%`**. | [`vault/scorecard.md`](lab/realworld/v7_bench/evidence/phase12/vault/scorecard.md) |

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
