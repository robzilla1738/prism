# Prism

Prism is an archiver that can compress supported formats from the inside and
restore the original bytes exactly. It can unpack the structure of files such
as PDFs, ZIP/Office documents, and gzip streams, compress the underlying data,
and record what it needs to reconstruct the original container. Other files
can be stored and compressed without interpreting their format.

**Status: developer preview, v1.1.0.** Try it on copies of your data. The
archive encryption has not been independently audited, Vault does not encrypt
snapshots at rest, and neither should be your only way to recover important
data. Prism uses its own `.pzm` format; export TAR or ZIP when recipients do
not have a Prism reader.

Prism is pursuing two goals: competitive general-purpose compression for
standalone archives, and smaller revision histories through **Prism Vault**.
The [benchmark report](lab/REPORT.md) includes both size wins and speed/size
losses on small synthetic workloads, and the [1.2 results](lab/RESULTS-1.2.md)
add real-world corpora (Silesia, web assets, JPEGs, PDFs, revision histories).
The reported gains depend on the file type and revision history. The default
stream codec trails Zstandard and Brotli in the 1.2 measurements.

## Experimental table compression

Use `target/release/prism compress --table readings.csv readings.pzs` and
`target/release/prism decompress readings.pzs restored.csv`. Verify with
`cmp readings.csv restored.csv`. This opt-in single-thread preset predicts
numeric and timestamp columns, preserves original field spelling and stores
all metadata in the frame. It buffers the file in memory (1 GiB input limit).
PZS v5 requires the new reader. Unsupported layouts use PZS v3. Neither
format includes a content checksum. Keep the original data.

In the [original 18-file public table benchmark](lab/realworld/production/README.md),
this preset produced smaller files and encoded faster than Brotli 11 and
Zstandard 19 and 22 on every input. Zstandard 3 encoded and decoded faster
on every input. The [Linux replication](lab/realworld/production/linux/summary.md)
covers three held-out rainfall CSVs from one provider.

The [updated speed comparison](lab/realworld/speed/METHOD.md) checks
the previous encoder byte for byte. On Apple M5 Max, Prism beat Zstandard 3
on size and both speeds for six NOAA prediction files. Zstandard 3 won both
speed comparisons on the other 18 tables.

## Experimental raster compression

Use `target/release/prism compress --raster image.ppm image.pzs` and
`target/release/prism decompress image.pzs restored.ppm`. Compare with
`cmp image.ppm restored.ppm`. The new PZS v6 reader supports prediction
on single-image 8-bit P5/P6 and uncompressed 8/24/32-bit Windows BMP.
The preset keeps the smaller of the filtered frame and ordinary LZX 6.
It buffers the file (1 GiB input limit) and has no content checksum.
See the [non-table benchmark](lab/realworld/nontable/SOURCES.md) for
the encoding cost and individual losses.

## Experimental text compression

Use `target/release/prism compress --text input.html output.pzs` and
`target/release/prism decompress output.pzs restored.html`. Verify with
`cmp input.html restored.html`. The preset learns short byte sequences
per file and records line wraps separately when useful. Its single-thread
PZS v4 frames require the new reader. It may fall back to PZS v3.
Both formats buffer the file in memory and lack a content checksum.
The CLI accepts up to 1 GiB raw. Existing archive and stream defaults
remain unchanged.

See the [web results and per-file losses](lab/realworld/text/README.md)
and the [separate structured JSONL experiment](lab/realworld/TEN.md).

## Experimental LZX stream codec

With a current CLI build, try the opt-in PZS v3 codec on a copy of a file.

```sh
target/release/prism compress --lzx -9 input.bin sample.pzs
target/release/prism decompress sample.pzs restored.bin
cmp input.bin restored.bin
```

LZX accepts levels 1–22 (default 6). Encoding defaults to one thread.
Use `--threads 0` for all available cores. Segmented output can change the
compressed size. The CLI detects v1, v3 and v4 automatically. Existing v1
readers cannot read v3. The default encoder still writes v1.

The CLI buffers a complete LZX frame and limits it to 1 GiB of raw data
and 1,025 MiB encoded. Working memory can exceed those limits. PZS v3
has no content checksum. Keep the original and compare restored bytes.
See the [native codec measurements and reproduction steps](lab/realworld/LZX.md).

## Try it

From the repository root with Rust and Cargo installed (tested with Rust 1.83
on Linux), build the CLI and check a byte-exact round trip:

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

See `prism --help` for profiles and commands. The Rust workspace has no
external crates. The [contribution guide](CONTRIBUTING.md) explains how to
run the full Rust, JavaScript, WASM, C, and Python checks.

- [Format specification](SPEC.md), [conformance vectors](docs/conformance-vectors.json), and [synthetic demo fixtures](samples/README.md)
- [Vault](crates/prism-vault/README.md), [C/Python embedding](crates/prism-ffi/README.md), and [web/JS decoder](web/README.md)
- [Security and private reporting](SECURITY.md), [roadmap](ROADMAP.md), and [release checklist](docs/RELEASING.md)

Prism is licensed under [Apache License 2.0](LICENSE).

<details>
<summary>Workspace architecture</summary>

| Crate | Attributes | Responsibility |
| :--- | :--- | :--- |
| `crates/prism-isa` | `#![no_std]`, `#![forbid(unsafe_code)]` | Frozen 21-opcode DAG model, `<5 µs` acyclic/memory verifier (`128 MiB` cap), RFC 8439 `ChaCha20-Poly1305` AEAD, `Argon2id` (RFC 9106) and legacy `PBKDF2-HMAC-SHA256` passphrase keys, LEB128/ZigZag, CRC32, Adler32, SHA-256 |
| `crates/prism-vm` | `#![no_std]`, `#![forbid(unsafe_code)]` | Universal 21-opcode DAG executor, 4-way unrolled L1-LUT rANS, `ContextRans` (`0x12`), 2D `DctSpatial` (`0x13` MED + Lakhani AC-slope predictor), `DctAdaptive` (`0x14` range-coded JPEG coefficient model), Optimal DP `FieldLz` (Modes 0/1/2), `FloatPlane`, `YCoCgR`, `Paeth2D`, `BCJ`, `StitchMask`, 11-profile `O(1)`-reset `ReplayDeflate`, and Multi-Scan `SOF0`/`SOF1`/`SOF2` JPEG bit-exact replay |
| `crates/prism-lift` | `#![forbid(unsafe_code)]` | Zero-schema Skeleton-Value structural lifter with 8-context line-prefix x 16-column delta predictors for JSON/JSONL, CSV, XML/SVG, and 3D `.obj`/STEP geometry |
| `crates/prism-peel` | `#![forbid(unsafe_code)]` | 11-profile DEFLATE predictor, multi-stream PDF `/FlateDecode` peeler, multi-scan Baseline & Progressive (`SOF0`/`SOF1`/`SOF2`) JPEG peeler, POSIX `.tar` peeler, cross-filter PNG peeler, and `.zip`/`.docx`/`.xlsx` peeler with exact Never-Bloat Cost Guards |
| `crates/prism-archive` | `#![forbid(unsafe_code)]` | Bounded-RAM `StreamingPackEngine`, multi-core parallel pre-peel & parallel cluster/PDF extraction, `<30 µs` analytical router (`--level 1..3`) + two-stage Optimal DP tournament (`--level 7..9`), AEAD + striped `PZMPAR01` XOR parity self-healing, and seek-based LRU `StreamArchiveReader` |
| `crates/prism-cli` | `#![forbid(unsafe_code)]` | Standalone `prism` CLI (`pack [--level 1..9] [--password-env <VAR> \| --password <pw>] [--parity] [--verify]`, `unpack`, streaming `cat [--range]` with O(1) path lookup, `inspect --json`, `verify`, `--version` with 0/1/2 exit codes, and `serve` WebDAV + HTTP `206 Range` server with true partial reads for `DirectChunks`) |
| `crates/prism-wasm` | `#![deny(unsafe_op_in_unsafe_fn)]` | Exported C-ABI WebAssembly universal decoder (`wasm32-unknown-unknown`, incl. `prism_read_range`), paired with the clean-room JS decoder (`web/pzm_decoder.js`) — cross-verified by `web/test_matrix.mjs` (12/12 cells) |
| `crates/prism-vault` | `#![forbid(unsafe_code)]` | Persistent incremental snapshot store over `.pzm` packs: deterministic FastCDC + post-peel canonical chunking (`PVCR\x01`), manifest v2 (+ v1 compat), rebuildable index, legal-hold pins, mark-and-sweep GC with quarantine, offline export |
| `crates/prism-ffi` | `#![deny(unsafe_op_in_unsafe_fn)]` | Minimal C ABI library (`cdylib`/`staticlib`/`rlib`, 14 `prism_*` exports, panic-catching boundary), `include/prism.h`, C99 smoke test, and zero-dep Python `ctypes` wrapper |
| `lab/` | Python stdlib only | Reproducible 4-dimension benchmark suite (`bench.py`, `REPORT.md`), bounded-window streaming generator (`scale_stream.py`), never-skip conformance fixtures, seeded mutation fuzzer — no downloads |

</details>

## More CLI examples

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

## What changed in format 1.2 (branch `headline-improvements`)

Full numbers, losses and reproduction steps: [`lab/RESULTS-1.2.md`](lab/RESULTS-1.2.md).
Archives that use the new features need a 1.2 reader; 1.1 archives still open.

- **Vault stores edits as deltas.** The peel guard now trial-compresses
  instead of guessing, changed chunks are stored as deltas against the
  parent snapshot, and manifests and the index are compressed. A 20-revision
  Office/PDF history (20.4 MB) takes **2.48 MB**, against 18.9 MB for
  restic at maximum compression and 4.07 MB for `tar | xz -9e`.
- **JPEG recompression, 6.3% → 17.9%.** New opcode `DctAdaptive` (`0x14`)
  on the 28 Lepton test images (`jpegtran -optimize`: 9.5%). Camera photos
  shrink 21–31%. A few tiny or malformed JPEGs grow slightly or are stored.
- **JPEGs inside PDFs** are recompressed through the new `Spliced` formula
  (tag 8): 44 pdf.js test PDFs with photos come out 6.2% smaller.
- **`prism compress` / `decompress`**: a `.pzs` single-stream codec with
  levels 1–9, parallel blocks, bounded decode memory and CRC32 checks. On
  Silesia it beats gzip at every level on size and decode speed (`-3` is
  smaller and faster than `gzip -9`). **zstd is smaller and faster at every
  comparable level and decodes about 4× faster; Brotli -11 wins on web
  files.** See the chart in the results page.
- **Argon2id passphrase keys** (64 MiB, t=3, p=4) for new encrypted
  archives; PBKDF2 archives from 1.1 still open.
- **Trust:** format 1.2 frozen in `SPEC.md` §6, six cargo-fuzz targets plus
  a seeded mutation suite (100,000 cases per target, clean), and a browser
  decoder (`web/pzm_decoder.js`) that reads every 1.2 feature. Clear
  "needs a newer Prism" errors for unknown flags, opcodes and formulas.
- **Speed:** slice-by-16 CRC32 and 16-byte match copies; lab-suite encodes
  are up to 41% faster with identical output.

## What changed in v1.1.0

Wire-compatible with v1.0.0 archives (see `SPEC.md` §5); the moonshot status
ledger is `ROADMAP.md`, the threat model is `SECURITY.md`.

- **Security fix (C-1):** AEAD salt is now fresh OS entropy per archive
  (fail-closed). v1.0.0 derived it deterministically from the input path,
  reusing PBKDF2 key + ChaCha20 keystream across archives under one
  passphrase. Old archives still decrypt; re-pack old encrypted archives.
- **Speed:** DP-parser LCP cache (level-9 pack on the repeated-pattern lab
  corpus: 13.6 s → 0.073 s, byte-identical output), rANS/replay/JPEG-replay
  and peeler table/predictor reuse, clone-free reader with O(1) path lookup
  and streaming extraction. Demo pack L6: 83.6 ms → 58.6 ms (peel side).
- **Encoder:** per-file measured Never-Bloat decisions (peel only when the
  estimated encoded cost beats raw), replacing the all-or-nothing rebuild.
- **Partial reads:** verified `read_file_range` + true HTTP 206 partials for
  `DirectChunks` files (`X-Prism-Range: partial`), honest
  `full-reconstruction` fallback otherwise; WASM `prism_read_range`.
- **Filesystem fidelity:** real mode/mtime preserved; empty dirs and
  symlinks carried behind header flag `0x04` (v1.0 readers degrade
  gracefully); traversal/symlink-safe unpack.
- **CLI:** streaming `cat` (+ `--range`), `--password-env` (argv passwords
  warn), strict argument validation, exit codes 0/1/2, `--version`.
- **Verification:** `lab/` reproducible benchmarks and conformance fixtures; seeded
  adversarial/mutation suites (914 archive mutations, ~30k peel variants:
  0 panics, 0 silent-wrong); Rust↔JS↔WASM differential matrix 12/12 cells
  (`web/test_matrix.mjs`).
- **Crypto verified:** RFC 8439 AEAD/ChaCha20/Poly1305, PBKDF2, HMAC, SHA-256
  pinned by published test vectors; ISA verifier hardened (canonical
  varints, overflow-safe lengths, per-opcode param/arity checks).

- **Cross-implementation & ecosystem:** `prism-ffi` C ABI (`libprism_ffi.so`/`.a`, 14 `prism_*` exports, `include/prism.h`, C99 smoke test, Python `ctypes` wrapper); hardened `web/pzm_decoder.js` + `web/prism_sdk.mjs` + offline `web/extractor.html` (CSP `connect-src 'none'`); Rust↔JS↔WASM matrix **147/147 checks** (`12/12` cells, flag `0x04` metadata, `readRange` parity, limit checks).
- **Vault v2 & CLI:** canonical FastCDC chunk-level dedup wired into `prism vault` (12 subcommands), named profiles (`--profile fast|balanced|dense|seekable`), `prism compare`, zero-dep `prism export` (`.tar`/`.zip`), strict range mode (`--strict` / `X-Prism-Strict-Range: 1`), and default no-overwrite collision-checking unpack.
- **Trust & spec v2:** M-2 `PZM_INDEX_FRAME_ID` guard, `DecodeLimits` API, exhaustive opcode/container/lift/peel bounds (+ 50k ISA, 6k lift, and 24k peel seeded mutation suites with 0 panics), `docs/V2-SPEC.md` normative draft, and machine-generated `docs/conformance-vectors.json`.

## Reproducible benchmarks (`lab/REPORT.md`, this tree)

Run `./lab/bench.sh` or `python3 lab/bench.py` (Python stdlib + installed CLI tools, seeded `20261218`, reps `5`, zero downloads). Missing optional tools (`zstd`, `lz4`, `brotli`, `7z`, `restic`, `borg`) are reported as `missing` and never extrapolated. 3,968,700 raw bytes across 11 corpora; every run SHA-256-verified on unpack (`bestΔ%` negative = Prism smaller):

| Family | Corpus | Raw | Best Prism | Best Competitor | bestΔ% |
| --- | --- | ---: | ---: | ---: | ---: |
| `single_file_codec` | `text_prose` | 287,914 | `prism-L9` 94,113 | `xz-6 (cli)` 91,948 | **+2.35% (loss)** |
| `single_file_codec` | `source_like` | 94,908 | `prism-L9` 3,004 | `brotli-6 (cli)` 2,654 | **+13.19% (loss)** |
| `single_file_codec` | `random_binary` | 262,144 | `prism-L1` 262,301 | `brotli-6 (cli)` 262,149 | **+0.06% (loss)** |
| `single_file_codec` | `repeated_pattern` | 524,288 | `prism-L6` 4,472 | `zstd-19 (cli)` 4,487 | −0.33% |
| `single_file_codec` | `mixed_desktop` | 261,423 | `prism-L3` 99,110 | `7z-mx5 (cli)` 110,530 | −10.33% |
| `container_structured` | `jsonl_telemetry` | 415,157 | `prism-L6` 29,504 | `xz-6 (cli)` 47,096 | −37.35% |
| `container_structured` | `csv_numeric` | 285,345 | `prism-L6` 11,302 | `tar+xz-6 (stdlib)` 42,440 | −73.37% |
| `container_structured` | `already_compressed_gz` | 97,880 | `prism-L6` 46,134 | `zstd-19 (cli)` 96,460 | −52.17% |
| `container_structured` | `pdf_flate_bundle` | 87,807 | `prism-L9` 17,581 | `xz-6 (cli)` 54,200 | −67.56% |
| `container_structured` | `zip_container_revisions` | 209,254 | `prism-L6` 48,168 | `tar+xz-6 (stdlib)` 63,712 | −24.40% |
| `history_retention` | `project_history` | 1,442,580 | `prism-L9` 22,042 | `7z-mx5 (cli)` 25,958 | −15.09% |

Weighted geometric mean vs. best detected competitor (this run had `zstd`, `brotli`, `7z` and `restic` installed): `single_file_codec` **0.9923** (`prism-L9`), `container_structured` **0.4814** (`prism-L9`), `history_retention` **0.8491** (`prism-L9`). Full throughput, IQR, peak RSS, range-read latency, and honest losses are in `lab/REPORT.md`. Larger real-world comparisons against gzip, Brotli, zstd, xz and restic are in [`lab/RESULTS-1.2.md`](lab/RESULTS-1.2.md). See `ROADMAP.md` for the remaining open gates (independent crypto/format audit, construction pilot).

<details>
<summary>Historical v1.0.0 numbers (not reproducible; superseded by Prism Lab)</summary>

The tables below are the original v1.0.0 README claims (Intel Xeon
6985P-C, `rustc 1.99.0`, Linux 6.12, 2 vCPUs). The underlying corpus and
benchmark runner were **not** included in the v1.0.0 distribution, so these
numbers could not be independently reproduced during the v1.1.0 audit;
they are retained verbatim for history and superseded by the `lab/` results
above. In particular the v1.0.0 level-9 pack pathologies reported by the
lab (13.6 s on a 512 KiB repeated-pattern corpus) are fixed in this tree.

### 1. Unmodified Wild Linux `/usr` Third-Party Corpus (`19` files, `14,155,093 B`)
Real unmodified system files from `/usr`: TeXLive PDF manuals (`scrguide-de.pdf`, `scrguide-en.pdf`, Beamer vector PDFs), real Baseline JPEGs (`large_image.jpg`, `mwicks.jpeg`), desktop PNGs (`background.png`, `network_printer.png`), `harfbuzz` `.gz` changelog, `freedesktop.org` MIME & XKB `.xml` databases, LibreOffice `emoji.json`, 4 NumPy validation `.csv` datasets, and `/usr/bin/gzip` + `/usr/bin/bzip2` x86-64 ELF binaries.

| Archiver | Compressed Size | % of Original | Ratio | Pack Time | Unpack Time | O(1) Random File Read |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Standard `.zip` (`zlib -6`) | `10,486,597 B` | `74.08%` | `1.35x` | `236.3 ms` | `41.7 ms` | Yes |
| `tar + zstd -3` (`libzstd`) | `10,444,780 B` | `73.79%` | `1.36x` | `50.4 ms` | `12.5 ms` | No (linear tar) |
| `tar + xz -9` (`LZMA2` extreme) | `10,153,208 B` | `71.73%` | `1.39x` | `4,649.9 ms` | `330.6 ms` | No (linear tar) |
| `tar + zstd -19` (`libzstd` ultra) | `10,130,481 B` | `71.57%` | `1.40x` | `2,673.8 ms` | `9.8 ms` | No (linear tar) |
| **Prism `.pzm` v1.0 (`--level 3` Fast)** | **`8,756,664 B`** | **`61.86%`** | **`1.62x`** | **`3,948.0 ms`** | **`1,114.7 ms`** | **Yes (`O(1)` seek)** |
| **Prism `.pzm` v1.0 (`--level 6` Balanced)** | **`8,624,226 B`** | **`60.93%`** | **`1.64x`** | **`7,912.7 ms`** | **`1,134.9 ms`** | **Yes (`O(1)` seek)** |
| **Prism `.pzm` v1.0 (`--level 9` Optimal DP)** | **`7,960,348 B`** | **`56.24%`** | **`1.78x`** | **`33,411.0 ms`** | **`1,144.5 ms`** | **Yes (`13.40 ms`, `5.61%` disk read)** |

### 2. Expanded 19-File Desktop & Developer Project Folder (`3,923,620 B`)
Includes Baseline `SOF0` JPEG (`camera_baseline_sof0.jpg`), Multi-Scan Progressive `SOF2` JPEG (`camera_progressive_sof2.jpg`), POSIX `ustar` `.tar` bundle (`asset_bundle.tar`), `beamer_article.pdf`, 3 `.docx` revisions, 3 cross-filter `.png`s, `.jsonl` + `.jsonl.gz` telemetry shards, financial `.csv`, 3D `.obj`, `.svg`, `f32` LIDAR `.bin`, and `gzip` ELF.

| Archiver | Compressed Size | % of Original | Ratio | Pack Time | Unpack Time | O(1) Random File Read |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Standard `.zip` (`zlib -6`) | `1,503,612 B` | `38.32%` | `2.61x` | `66.1 ms` | `9.4 ms` | Yes |
| `tar + zstd -3` (`libzstd`) | `1,369,305 B` | `34.90%` | `2.87x` | `12.0 ms` | `2.6 ms` | No |
| `tar + zstd -19` (`libzstd` ultra) | `1,197,938 B` | `30.53%` | `3.28x` | `1,041.1 ms` | `3.4 ms` | No |
| `tar + xz -9` (`LZMA2` extreme) | `1,160,500 B` | `29.58%` | `3.38x` | `1,202.5 ms` | `42.5 ms` | No |
| **Prism `.pzm` v1.0 (`--level 3` Fast)** | **`844,470 B`** | **`21.52%`** | **`4.65x`** | **`735.8 ms`** | **`193.1 ms`** | **Yes** |
| **Prism `.pzm` v1.0 (`--level 9` Optimal DP)** | **`819,280 B`** | **`20.88%`** | **`4.79x`** | **`4,202.9 ms`** | **`224.4 ms`** | **Yes (`14.64 ms`, `6.38%` disk read)** |

### 3. Cold Single-File Compression (Zero Cross-File Deduplication)

| Workload | Raw Size | `zstd -19` | `xz -9` | **Prism v1.0 (`L3`)** | **Prism v1.0 (`L9`)** | vs `zstd -19` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wild 484-Stream PDF (`scrguide-de.pdf`) | `3,260,052 B` | `3,094,637 B` | `3,115,176 B` | `2,449,339 B` | **`2,152,932 B`** | **`-30.43%`** |
| Wild Baseline `SOF0` JPEG (`large_image.jpg`) | `499,597 B` | `498,827 B` | `499,636 B` | **`436,531 B`** | `436,541 B` | **`-12.49%`** |
| Progressive `SOF2` Optimized JPEG | `303,546 B` | `301,132 B` | `302,204 B` | `271,771 B` | **`271,760 B`** | **`-9.75%`** |
| POSIX `.tar` Container Bundle | `645,120 B` | `37,014 B` | `31,324 B` | `2,723 B` | **`2,611 B`** | **`-92.95%`** |
| Wild GZIP Changelog (`harfbuzz_changelog.gz`) | `1,542,995 B` | `1,540,247 B` | `1,541,068 B` | `1,463,168 B` | **`1,277,405 B`** | **`-17.06%`** |
| Wild Pure XML Prose (`freedesktop_mime.xml`) | `2,408,297 B` | `250,130 B` | **`234,288 B`** | `291,635 B` | `253,433 B` | `+1.32%` (closed from `+23.4%`!) |
| Office Word Document (`.docx`) | `12,896 B` | `10,369 B` | `10,336 B` | `10,865 B` | **`10,186 B`** | **`-1.76%`** |
| IEEE-754 Float32 Binary (`lidar_depth_f32.bin`) | `160,000 B` | `44,791 B` | `31,828 B` | `18,453 B` | **`14,676 B`** | **`-67.23%`** |
| Structured Telemetry (`.jsonl`) | `631,190 B` | `31,923 B` | `28,544 B` | `872 B` | **`838 B`** | **`-97.37%`** |

## Remaining Physical Trade-Offs (`v1.0.0`)

- **Safe Rust vs Hand-Written C/SIMD Throughput**: Because all core crates enforce `#![forbid(unsafe_code)]` (forbidding `unsafe` AVX2/NEON intrinsics) and bit-exact container extraction must deterministically re-run inner `zlib` LZ77 + Huffman / JPEG multi-scan encoders to restore original SHA-256 container hashes, full 19-file wild corpus extraction runs in `1.11s` (`12.7 MiB/s`, up 31% over `v0.2.0`) vs C `libzstd`'s hundreds of MB/s on raw uncompressed tar streams.
- **Bitwise Arithmetic Coding (`xz -9`) on Pure Non-Numeric Prose**: `FieldLz` Mode 2 True-Output-Context + Optimal DP closes the gap on `freedesktop_mime.xml` to within `1.32%` of `zstd -19` (`253.4 KB` vs `250.1 KB`), while `xz -9`'s bit-level Markov-chain range coder (`LZMA2`) still leads by `~7.5%` (`234.3 KB`) on pure translation XML without numeric columns or containers.

</details>
