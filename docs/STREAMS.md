# Prism single-file compression

Use `prism compress` for one byte stream. Use `prism pack` for an archive with paths and metadata. A `.pzs` file carries its own version in the fourth byte after `PZS`. The [CLI](../crates/prism-cli/src/stream_cmd.rs) detects that version when decompressing. The package version and the [PZM archive specification](../SPEC.md) have separate numbering.

## Choose a mode

| Encoder option | Output version | Controls | Use case |
|---|---|---|---|
| Default | v1 | Levels 1–9, threads, block size | Streaming, pipes, large files and CRC32 checks |
| `--lzx` | v3 | Levels 1–22 and threads | General byte sequences |
| `--text` | v4 or v3 | Fixed, single-thread encoder | Text with repeated phrases or line wraps |
| `--table` | v5 or v3 | Fixed, single-thread encoder | Regular delimited tables, numeric time series |
| `--raster` | v6 or v3 | Fixed, single-thread encoder | Uncompressed PGM, PPM and BMP images |
| `--v7` | v7 | Default L3 (`1–22`), threads, auto-routed | Experimental single-stream codec with CRC32C (fast/auto) |
| `--ultra` | v7 | Default L9 (`1–22`), threads, auto-routed | Experimental single-stream codec with CRC32C (dense/ultra, `BwtCm` at L9+) |

Only one mode can be selected. Default and LZX encoding start at level 6; `--v7` starts at level 3 and `--ultra` starts at level 9 (levels `1–6` select the fast engine, `7–8` select fast-decode `LzDense`, `9–22` enable `BwtCm` for text/web/code at maximum density). The CLI accepts `--level N` or a numeric flag such as `-9`. Use `--threads N` or `-T N` for default/LZX/v7; LZX and v7 default to one encoder thread and `--threads 0` requests available parallelism (`v7` emits deterministic `FrameFlags::SEGMENTED` frames when `threads > 1` and input spans ≥2 segments: `4 MiB` fast / `2 MiB` dense). Only v1 accepts `--block-log` (16–26, base-two logarithm of block bytes). Fixed presets reject level, thread and block overrides.

## Try a round trip

Run in Bash from the repository root. The example uses an existing CSV and writes to a fresh directory.

```bash
set -euo pipefail
cargo build --release --locked --offline -p prism-cli
prism="$PWD/target/release/prism"
work="$(mktemp -d)"
input=lab/realworld/speed/results/production/001.csv
"$prism" compress --table "$input" "$work/data.pzs"
"$prism" decompress "$work/data.pzs" "$work/restored.csv"
cmp "$input" "$work/restored.csv"
"$prism" compress -6 -T 2 - - < "$input" | "$prism" decompress - - > "$work/piped.csv"
cmp "$input" "$work/piped.csv"
```

Omit paths or use `-` for standard streams. With just a named input, compression appends `.pzs` and decompression strips it. Use an explicit second path or `-o` to choose a destination, `-c` for stdout, and `-f` only if overwriting is intended. A failed pipeline may already have written output. Check both exit statuses and the restored bytes before relying on them.

## Limits and compatibility

- [PZS v1](../crates/prism-archive/src/stream.rs) uses independent blocks with per-block and whole-stream CRC32. The decoder checks the final length and the CLI rejects trailing bytes. CRC32 detects accidental corruption and provides no authentication.
- Versions 3–6 are experimental whole-file modes. The CLI limits raw input and decoded output to 1 GiB. Encoded input limits are 1,025 MiB for v3 and 2 GiB for v4–v6. Working memory can exceed these limits. These formats have no content checksum. Keep the originals and verify restored output.
- [PZS v7](../crates/prism-lzx/src/v7/frame.rs) (`PZS\x07`) is experimental and supports single-threaded or deterministic multi-threaded (`-T N` via `FrameFlags::SEGMENTED`) encoding. The CLI caps raw input and decoded output at 1 GiB (`DEFAULT_MAX_OUTPUT`). Every encoder-emitted v7 frame carries a Castagnoli CRC32C footer covering all decoded bytes (including raw, segmented, and domain-transformed blocks; 16-lane PMULL/PCLMULQDQ hardware-accelerated with portable fallback). Decoders validate header flags, window bounds (`10..=27`), segment tables (`MAX_SEGMENTS = 65_536`, rejecting nested `SEGMENTED` or `HAS_CHECKSUM`), canonical varints, block lengths, expansion guards (`BLOCK_RAW_MAX = 16 MiB` per block, capped initial reservations, incremental 64 KiB block reads in `V7Decoder`), CRC32C, and trailing bytes (`ensure_eof()`). CRC32C detects accidental corruption and provides no authentication.
- **File mode vs `stdin -> stdout` streaming in v7**: named-file compression runs full zero-hint routing over `table_v2`, `records`, `numeric_vec` (incl. bit-exact ALP decimal-origin floats), `raster_v2` (incl. 16-bit PGM/PPM and grayscale-in-RGB/RGBA), `audio` (fast L3 Rice + L6+ Levinson-Durbin LPC), `bcj` (x86/x86-64, ARM64 `BL+ADRP`, RISC-V `JAL/AUIPC+JALR`), `text_v2`, and (at L9+) `bwt_cm` (`TransformId = 10`, SA-IS BWT + `EMA16` `RLE0` range coder) plus incompressible raw bail-out. Standard-input streaming (`V7Encoder`) uses bounded rolling sliding-window LZ history (up to 2 MiB fast / 4 MiB dense) plus newline-aligned chunk-level domain transform routing (512 KiB fast / 1 MiB dense, splitting LZ sub-blocks at 256 KiB; keeping `LzDense`/`TextV2Lz` instead of `BwtCm` for streaming responsiveness) with mandatory CRC32C; `V7Decoder` decodes file, segmented, and piped streams sequentially without needing input size upfront. On piped `stdout`, earlier blocks are emitted before the EOF CRC32C check, so always verify exit status on failure.
- A fixed preset can emit a v3 fallback. A reader must support the actual version written. Use a current Rust CLI for all six supported versions (v1 and v3–v7). The CLI has no v2 stream decoder. Do not infer stream support from a library's archive support.
- Changing `compress` flags leaves `pack`, Vault and existing archive readers unchanged. These presets do not add archive metadata, parity or encryption to a stream.

## What each experimental encoder stores

**[LZX v3](../crates/prism-lzx/src/lib.rs)** uses LZ77 matches and Huffman coding. Its header records the window, flags and original length. Segmented frames can decode in parallel.

**[Text v4](../crates/prism-lzx/src/text.rs)** records original and folded lengths, a per-file dictionary, optional line-break data and an LZX token stream. Files below 16 KiB, files with a zero byte in the first 16 KiB and cases where tokenization fails to reduce the input length use LZX 22. The token test does not guarantee a smaller final frame.

**[Table v5](../crates/prism-lzx/src/table.rs)** records the original length and an LZX 6 frame containing the first line, separators, line endings, dimensions and column streams. It stores constants once and uses integer values or first or second differences for reversible decimal and calendar fields. Other fields retain their bytes. The transform requires a final newline, 2–128 columns, 32 to 2,097,152 data rows after the first line and at most 16,777,216 cells. It retries irregular comma-separated rows with quote handling. Unsupported layouts use LZX 6. The transform preserves bytes without validating CSV semantics.

**[Raster v6](../crates/prism-lzx/src/raster.rs)** uses a single LZX 6 frame over the original header, predicted pixel planes, padding and any trailer. It accepts single-image binary P5/P6 with one-byte samples and uncompressed 8-, 24- or 32-bit BMP with a supported information header. It compares the complete filtered frame with ordinary LZX 6 and keeps the latter on ties or unsupported inputs. Both encodes count in the [measurements](../lab/realworld/nontable/SOURCES.md).

**[PZS v7](../crates/prism-lzx/src/v7/mod.rs)** writes `"PZS\x07" flags:u8 wlog:u8 [content_size:varint] block* [crc32c:u32_le]`, where each block header is `(csize << 5) | (last << 4) | transform_id`. Defined flags are `HAS_CONTENT_SIZE` (`0x01`), `HAS_CHECKSUM` (`0x02`), `SEGMENTED` (`0x04`), and advisory `DENSE_HINT` (`0x10`); reserved bits must be 0. When `SEGMENTED` is set, a directory `n_segs:varint (seg_raw_len:varint seg_comp_len:varint)*n_segs` precedes independent inner `PZS\x07` segment frames (each without `SEGMENTED`/`HAS_CHECKSUM`), covered by the outer CRC32C. Transform IDs cover `Raw` (`0`), `LzFast` (`1`, incl. `HuffFast2` 4-way ILP flag `0x04`), `LzDense` (`2`), `TableV2` (`3`), `Records` (`4`, incl. CLF timestamps), `NumericVec` (`5`, incl. ALP `0x84`/`0x88` floats), `RasterV2` (`6`, incl. `MODE_PNM16 = 6` and `CT_GRAY_DUP = 5`), `Audio` (`7`, `VER_V2_FAST = 0x20` + `VER_V2_LPC = 0x10`), `BcjLz` (`8`, x86-64/ARM64/WASM/RISC-V), `TextV2Lz` (`9`), `BwtCm` (`10`, `VERSION = 2` LZP + SA-IS BWT with 32 checkpoints + `EMA16` `RLE0` range coder, enabled at L9+), and `Rle` (`15`). Wrapped transforms (`8`, `9`) store `raw_len:varint + mode:u8 + meta_len:varint + meta + inner_len:varint + inner_frame`, where `inner_frame` is a checksum-free, non-segmented LZ-only `PZS\x07` frame that rejects nested IDs `3..=10`. Zero-hint routing and all codecs live in pure Rust with zero external crates and zero static dictionaries; `table_v2`, `records`, `numeric_vec`, `raster_v2`, `audio`, `bcj`, `text_v2`, and `bwt_cm` use `#![forbid(unsafe_code)]`.

The [CLI tests](../crates/prism-cli/tests/stream_cli.rs) exercise automatic decoding, incompatible flags and fallback. See the [benchmark index](../lab/README.md) and [research journal](RESEARCH-JOURNAL.md) for measurements by workload.
