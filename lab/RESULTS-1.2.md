# Historical Prism 1.2 measurements

This is the [ae31bef report](https://github.com/robzilla1738/prism/tree/ae31bef) from the `headline-improvements` branch. Its streaming tests use the original block codec. Separate studies cover [LZX](realworld/LZX.md), [web text](realworld/text/README.md), [table speed](realworld/speed/METHOD.md) and [raster prediction](realworld/nontable/SOURCES.md). The version and test counts below describe the historical checkout. Some external inputs and profiling experiments were never archived, so the report cannot be reproduced in full.

The original run used a 4-vCPU
Intel Xeon 2.1 GHz cloud VM, rustc 1.97.0, gzip 1.12, zstd 1.5.5,
Brotli 1.1.0, xz 5.4.5, restic installed from the distribution. Timings
are wall clock including file IO.

## Summary of the historical run

- **Vault** stored edited Office and PDF files as small deltas. On a
  20-revision Office/PDF history it is 7.6× smaller than restic at maximum
  compression and 39% smaller than `tar | xz -9e`.
- **JPEG recompression** went from 6.3% to 17.9% saved on a 28-image test
  set, and JPEGs inside PDFs are now recompressed too.
- **Stream codec** on the Silesia tar. Prism levels 1, 6 and 9 produced smaller files and decoded faster than the matching gzip levels. For each tested single-thread Prism level, at least one Zstandard setting produced a smaller file and encoded faster.
- **Format 1.2** is frozen in `SPEC.md` §6: one new opcode, one new formula
  tag, Argon2id passphrase keys and the `.pzs` stream format. The browser
  decoder reads all of it.

## 1. Prism Vault: revision histories

`lab/realworld/bench_history.sh` on two generated histories
(`make_office_history.py`, `make_history.py`). Every snapshot is verified
and the latest is restored and compared.

| History | Raw | Prism Vault | restic (max) | tar \| xz -9e | tar \| zstd -19 --long | prism pack -9 (all revisions, one archive) |
|---|---:|---:|---:|---:|---:|---:|
| Office/PDF, 20 revisions (`.docx`/`.xlsx`/`.pptx`/`.pdf`) | 20,442,527 | **2,478,234** | 18,949,164 | 4,072,236 | 4,176,882 | 3,152,108 |
| Small project, 5 revisions | 7,314,281 | **746,298** | ~1,760,000 | 851,812 | 859,512 | 485,868 |

In 1.1 the peel guard compared an order-0 entropy estimate with
already-deflated bytes, so it rejected every first-seen PDF and Office file
and the vault stored them as opaque compressed blobs. What changed:

- The guard trial-compresses both sides with Prism's own LZ + rANS frame
  and prices new chunks as the deltas they would become.
- A changed chunk is stored as a `PVDL` delta against the most similar
  chunk of the same path in the parent snapshot (chains capped at depth 8).
- Manifests and the chunk index are stored compressed when that is smaller.
  Old vaults still read, and snapshot ids are unchanged.

Loss: on the small history, a single `prism pack -9` archive of all five
revisions (485,868) is smaller than the vault (746,298). The vault pays for
per-snapshot manifests, an index and independent packs, which a one-shot
archive does not need.

## 2. JPEG recompression and images inside PDFs

New opcode `DctAdaptive` (0x14): a binary adaptive range coder for quantized
JPEG coefficients, with per-block nonzero counts, neighbour magnitudes and
Lakhani-style edge prediction from the north and west blocks.

`lab/realworld/bench_jpeg.sh` at level 9, one file per archive, on the 28
test images from the Lepton repository (github.com/dropbox/lepton
`images/`). Lepton itself was not built or run.

| | Bytes | Saved |
|---|---:|---:|
| Original JPEGs | 48,883,282 | |
| `jpegtran -optimize -copy all` | | 9.54% |
| Prism 1.1 (`main`) | | 6.25% |
| **Prism 1.2** | **40,138,345** | **17.89%** |

Camera photos shrink 21–31% (were 8–18%). The 23.6 MB `hq.jpg` packs in
8.5 s and unpacks in 5.1 s.

Losses on this set:

- `colorswap.jpg` grows from 308 to 368 bytes (archive overhead on a tiny file).
- `trailingrst.jpg` and `trailingrst2.jpg` grow by 0.13% and 0.17%.
- Arithmetic-coded, truncated and malformed JPEGs (`arithmetic`,
  `badzerorun`, `narrowrst`, `roundtripfail`, `trunc`) are stored, not
  recompressed, so they save about 0%.

**JPEGs inside PDFs.** A PDF stream whose only filter is `/DCTDecode` and
whose bytes are a whole JPEG is cut out and recompressed as a JPEG, while
the rest of the PDF keeps its `/FlateDecode` peeling. This is the new
`Spliced` formula (tag 8). On the 44 PDFs in Mozilla pdf.js's test suite
that carry DCT images (40,403,703 bytes, 16.5 MB of it JPEG), level 9:
32,245,212 → **30,254,568** bytes (6.2% smaller), pack 111 s → 98 s.

## 3. The `.pzs` stream codec against gzip, Brotli, zstd and xz

`prism compress [-1..-9] [-T N]` writes a single `.pzs` stream: a 6-byte
header, independent blocks (each with its own CRC32) and an end marker
with the total length and a whole-stream CRC32. Blocks encode in parallel
and decode one at a time, so decode memory is bounded by the block size
(1 MiB at levels 1–3, 4 MiB at 4–6, 8 MiB at 7–9).

### Silesia (one 212 MB tar of the 12 files)

Source: github.com/MiloszKrajewski/SilesiaCorpus @ `3f3fa2c` (the usual
host was unreachable from the test machine). Tar SHA-256
`241f7528…b374`. Raw data: `lab/realworld/silesia_tar_codecs.txt`;
regenerate with `lab/realworld/bench_codecs.sh timed silesia.tar`.

![Ratio against encode and decode speed on Silesia](realworld/silesia_tar_codecs.svg)

Single thread:

| Codec | Size | Ratio | Encode MB/s | Decode MB/s |
|---|---:|---:|---:|---:|
| gzip -1 | 77,379,644 | 2.74 | 63.1 | 126 |
| gzip -6 | 68,220,610 | 3.11 | 22.0 | 139 |
| gzip -9 | 67,646,531 | 3.13 | 9.3 | 135 |
| **prism -1** | 76,098,042 | 2.79 | 56.5 | 163 |
| **prism -3** | 64,124,756 | 3.31 | 17.0 | 153 |
| **prism -6** | 59,205,960 | 3.58 | 2.0 | 159 |
| **prism -9** | 54,942,416 | 3.86 | 0.3 | 160 |
| zstd -1 | 73,453,739 | 2.89 | 269.7 | 657 |
| zstd -3 | 66,591,151 | 3.18 | 179.0 | 693 |
| zstd -6 | 61,639,311 | 3.44 | 65.6 | 762 |
| zstd -9 | 59,412,123 | 3.57 | 44.1 | 658 |
| zstd -12 | 58,258,241 | 3.64 | 20.4 | 724 |
| zstd -15 | 57,240,191 | 3.70 | 4.4 | 740 |
| zstd -19 | 52,972,482 | 4.00 | 1.6 | 623 |
| zstd -22 --ultra --long | 52,449,726 | 4.04 | 1.4 | 473 |
| brotli -1 | 74,289,250 | 2.85 | 212.5 | 234 |
| brotli -5 | 59,656,917 | 3.55 | 29.4 | 282 |
| brotli -9 | 56,436,323 | 3.76 | 2.8 | 284 |
| brotli -11 | 49,607,521 | 4.27 | 0.4 | 256 |
| xz -6 | 49,191,592 | 4.31 | 1.7 | 55 |

With 4 threads: prism -1 encodes at 126 MB/s, -6 at 4.6 MB/s and -9 at
0.8 MB/s (same sizes; the -9 run shared the machine with another job).
zstd -19 -T4 encodes at 4.8 MB/s and xz -9e -T4 reaches 48,457,256 at
1.2 MB/s.

What this shows:

- **Prism beats gzip.** prism -3 is smaller than gzip -9 (64.1 MB against
  67.6 MB), encodes faster (17.0 against 9.3 MB/s) and decodes faster.
  prism -1 is slightly smaller than gzip -1 but encodes a little slower
  (56.5 against 63.1 MB/s).
- **zstd beats Prism at every comparable point.** zstd -6 is smaller than
  prism -3 and encodes 4× faster; zstd -12 is smaller than prism -6 and
  encodes 10× faster; zstd -19 is smaller than prism -9 and encodes 5×
  faster. At levels 1–19 zstd decodes 4–5× faster (623–762 MB/s against
  153–163 MB/s).
- **Brotli -11 and xz -6 are about 10% smaller than prism -9.**
  Brotli also decodes faster; xz decodes 3× slower.

Per file (`lab/realworld/silesia_per_file.txt`; `prism compress -9
--block-log 24` against `xz -9e` and `zstd -19 --long=27`), Prism is the
smallest of the three on `mr`, `ooffice` and `x-ray`, beats zstd but not
xz on `osdb` and `sao`, and loses to both on the other seven, including
`dickens`, `webster` and `xml` (text). Totals: Prism 52,669,843, zstd
52,817,908 (0.3% larger than Prism), xz 48,456,004 (8% smaller).

### Web assets

Eight files from Bootstrap, three.js, simdjson's JSON test data and the
WHATWG HTML spec (`lab/realworld/web_assets_sources.txt` lists commits and
SHA-256s; sizes in `web_assets_sizes.txt`).

| File | Raw | gzip -9 | brotli -11 | zstd -19 | prism -3 | prism -9 |
|---|---:|---:|---:|---:|---:|---:|
| bootstrap.bundle.min.js | 268,398 | 72,053 | **61,226** | 64,378 | 69,356 | 65,284 |
| bootstrap.min.css | 418,457 | 55,603 | **38,921** | 43,076 | 50,082 | 43,097 |
| three.module.js | 675,727 | 134,158 | **106,685** | 111,890 | 124,355 | 113,243 |
| twitter.json | 631,515 | 48,982 | **33,339** | 37,719 | 40,926 | 35,586 |
| citm_catalog.json | 1,727,204 | 28,215 | **9,090** | 9,834 | 15,221 | 10,136 |
| whatwg-html-spec.html | 8,180,039 | 1,484,244 | **1,022,951** | 1,050,353 | 1,359,712 | 1,076,718 |

Brotli -11 is smallest on every web file (its built-in web dictionary
helps on small files). prism -9 beats zstd -19 only on `twitter.json`.
prism -3 beats gzip -9 on every file; **prism -1 is larger than gzip -6 on
seven of the eight files** (all but `citm_catalog.json`).

enwik8 was not measured (it was not fetched in this run).

### Historical engineering hypotheses

The proposed designs and profiling estimates below were not validated by the timing table.

1. **Decode speed (the biggest gap, ~4×).** Prism decodes LZ tokens with
   one rANS symbol at a time through several streams. zstd uses
   table-driven FSE/Huffman with multi-symbol decoding and branch-light
   sequence execution. Prism would need a table-driven multi-symbol entropy
   decoder and a simpler sequence layout. That is a format change (a new
   frame type), not a tuning pass.
2. **Encode speed at the high levels.** About 60% of level-9 time is
   hash-chain match finding. zstd and xz use binary-tree match finders
   (BT4-style) there. Level 9 was *not* sped up on this branch.
3. **Speed at the fast levels.** zstd -3 is only 4% larger than prism -3
   but encodes 10× faster, with cheap greedy/lazy parsers and repeat-offset
   handling. Prism's fast levels reuse the optimal parser with short chains,
   so they would need a separate fast parser.
4. **Ratio at the top end.** An experiment that swapped in an LZMA-style
   adaptive back end gained only about 1.5% on `dickens`
   (patch kept outside the repository, not merged). Closing the 10% gap to xz/Brotli -11 needs an adaptively priced
   optimal parser and context-mixed literals, at xz-like decode speed.

The measurements above apply to the original stream format. The next section covers a different workload, archive packing.

## 4. Lab suite before and after

`python3 lab/bench.py --prism target/release/prism --levels 1,3,6,9 --reps 5
--range-reps 7 --seed 20261218`, run with the `main` binary and with this
branch on the same machine. `lab/REPORT.md` is the full after report.

- **Sizes are identical** on all 11 corpora (none contains a JPEG, and the
  stream codec is a separate command).
- **Encode is faster on almost every run, by up to 41%** (for example
  `text_prose` L6 0.131 → 0.086 s, `mixed_desktop` L9 0.314 → 0.206 s) and
  unchanged on a few. Decode is about the same or slightly faster.
- This run had zstd, Brotli, 7-Zip and restic installed, so the
  competitor set is stronger than in the 1.1 report. Weighted geometric
  mean against the best detected competitor: `single_file_codec` **0.9923**
  (1.1 report: 0.9745 against a weaker set), `container_structured`
  **0.4814**, `history_retention` **0.8491**.
- Losses: `text_prose` +2.35% against xz -6, `source_like` +13.19% against
  brotli -6, `random_binary` +0.06% against brotli -6.

## 5. Trust and format

- **Format 1.2** frozen in `SPEC.md` §6, with conformance vectors in
  `docs/conformance-vectors.json`.
- **Argon2id passphrase keys.** New encrypted archives use Argon2id
  (64 MiB, t=3, p=4; about 0.2 s in Rust). The implementation matches RFC
  7693, RFC 9106 §5.3 and argon2-cffi on 60 random parameter sets. 1.1
  PBKDF2 archives still open. Costs are bounded before any allocation.
- **Fuzzing.** Six cargo-fuzz targets under `fuzz/` (frames, streams,
  archives, formulas, DctAdaptive, peelers) plus `tests/fuzz_formats.rs`,
  a seeded mutation suite. 100,000 cases per target: no panics, hangs or
  wrong output. **The cargo-fuzz targets have not been run under libFuzzer
  yet**; they need the nightly toolchain, which was not installed.
- **Browser decoder.** `web/pzm_decoder.js` reads format 1.2 (DctAdaptive,
  Spliced, Argon2id). It restores all 28 test JPEGs and all 44 pdf.js PDFs
  byte for byte. Argon2id in pure JS takes about 2.5 s in Node and needs
  64 MiB, so run it in a worker.

## 6. Known downsides of 1.2

- **Prism 1.1 cannot read archives that use the 1.2 features** (JPEGs,
  PDFs with JPEGs, Argon2id encryption). 1.2 readers now say an archive may
  need a newer Prism, but 1.1 readers report an unknown opcode, or "wrong
  password or tampered archive" for an Argon2id archive.
- `prism --version` still says 1.1.0; the version bump is left to the
  maintainer.
- The stream codec trails zstd on speed and size and Brotli on web files
  (section 3).
- Level 9 is slow: 0.3 MB/s single-threaded on Silesia.
- The pure-JS Argon2id is about 12× slower than Rust.

## Reproducing the historical tests

Use a checkout at `ae31bef` on Linux with GNU coreutils, bc, the named compressors, Node, Rust and Python. The first block uses local fixtures. Test counts can vary with the environment.

```bash
cargo build --release
cargo test --release --workspace            # 236 pass
node web/test_decoder.mjs                   # 81 pass
node web/test_matrix.mjs                    # 130 pass
python3 lab/bench.py --prism target/release/prism --levels 1,3,6,9 --reps 5 --range-reps 7 --seed 20261218 --out target/phase01.json --markdown target/phase01.md
```

For the stream test, supply the original tar in the repository root and check it against the [saved digest and timings](realworld/silesia_tar_codecs.txt). The [LZX runner](realworld/run_lzx.sh) concatenates the files without tar headers, so that input has a different digest.

```bash
echo '241f75288a36c449aea733ed0c5ff8e0f3527e7cc7fa274555d927fe6311b374  silesia.tar' | sha256sum -c - &&
  bash lab/realworld/bench_codecs.sh timed silesia.tar
```

For the five-revision history, install python-docx, openpyxl, LibreOffice and restic. The history script recreates its work directory, so give it a fresh absolute path. Generated Office documents can differ across environments.

```bash
work=$(mktemp -d)
python3 lab/realworld/make_history.py "$work/history" 5
bash lab/realworld/bench_history.sh "$PWD/target/release/prism" "$work/history" "$work/results"
```

The [Office generator](realworld/make_office_history.py) additionally uses python-pptx, ImageMagick and cjpeg. The [JPEG runner](realworld/bench_jpeg.sh) requires a directory of source JPG files and jpegtran. Its third argument must also be a fresh scratch path.
