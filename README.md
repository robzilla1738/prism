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
| Compress one byte stream or a pipe | `prism compress` | A block-based `.pzs` stream with CRC32 |
| Try a specialized encoder | `prism compress` with one of `--lzx`, `--text`, `--table`, `--raster` | An experimental whole-file `.pzs` frame without a content checksum |
| Retain revisions | `prism vault` | A local snapshot store with standalone archive export |

The [stream guide](docs/STREAMS.md) covers input limits, decoder compatibility, fallback behavior and examples. Experimental flags leave the default stream and archive modes unchanged.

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

- [Format specification](SPEC.md), [conformance vectors](docs/conformance-vectors.json), and [synthetic demo fixtures](samples/README.md)
- [Vault](crates/prism-vault/README.md), [C/Python embedding](crates/prism-ffi/README.md), and [web/JS decoder](web/README.md)
- [Security and private reporting](SECURITY.md), [roadmap](ROADMAP.md), and [release checklist](docs/RELEASING.md)

Prism is licensed under [Apache License 2.0](LICENSE).

## What the benchmarks show

The [benchmark index](lab/README.md) separates archive size, stream throughput and revision storage. These workloads measure different things. A smaller revision history says little about the speed of compressing a single file.

| Workload | Measured result | Evidence |
|---|---|---|
| 24 tables against Zstandard 3 | Prism Table produced smaller files on all 24. It also encoded and decoded faster on 6 on Apple M5 Max and 5 on Linux x86-64. Only NOAA tide predictions won on both speeds. | [Protocol and results](lab/realworld/speed/METHOD.md) |
| 18 tables against Brotli 11 and Zstandard 19 and 22 | Eight met both 10× thresholds against all three. Five were observed rainfall exports sharing one schema and three were predictions. The threshold covers bytes and encoding time. | [Results and column control](lab/realworld/production/README.md) |
| Five raw images and three fallback controls | Raster produced smaller output than Zstandard 3 on seven of eight files. Zstandard 3 encoded all eight faster. | [Files and measurements](lab/realworld/nontable/SOURCES.md) |
| Web assets | Prism Text used 0.96% fewer total bytes than Brotli 11 on the development set and 1.82% more on the holdout. | [Per-file results](lab/realworld/text/README.md) |
| Default streams, JPEG, PDF and Vault | The earlier format study includes default stream losses on Silesia, byte-exact image reconstruction and revision storage comparisons. | [Format 1.2 measurements](lab/RESULTS-1.2.md) |

The results support specialized use cases. They do not establish a general replacement for Brotli or Zstandard. The [roadmap](ROADMAP.md) identifies the open performance and adoption questions.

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
