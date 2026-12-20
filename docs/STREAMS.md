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

Only one mode can be selected. Default and LZX encoding start at level 6. The CLI accepts `--level N` or a numeric flag such as `-9`. Use `--threads N` or `-T N` for those two modes. LZX defaults to one encoder thread and `--threads 0` requests available parallelism. Only v1 accepts `--block-log` (16–26, base-two logarithm of block bytes). Fixed presets reject level, thread and block overrides.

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
- A fixed preset can emit a v3 fallback. A reader must support the actual version written. Use a current Rust CLI for all five versions. The CLI has no v2 stream decoder. Do not infer stream support from a library's archive support.
- Changing `compress` flags leaves `pack`, Vault and existing archive readers unchanged. These presets do not add archive metadata, parity or encryption to a stream.

## What each experimental encoder stores

**[LZX v3](../crates/prism-lzx/src/lib.rs)** uses LZ77 matches and Huffman coding. Its header records the window, flags and original length. Segmented frames can decode in parallel.

**[Text v4](../crates/prism-lzx/src/text.rs)** records original and folded lengths, a per-file dictionary, optional line-break data and an LZX token stream. Files below 16 KiB, files with a zero byte in the first 16 KiB and cases where tokenization fails to reduce the input length use LZX 22. The token test does not guarantee a smaller final frame.

**[Table v5](../crates/prism-lzx/src/table.rs)** records the original length and an LZX 6 frame containing the first line, separators, line endings, dimensions and column streams. It stores constants once and uses integer values or first or second differences for reversible decimal and calendar fields. Other fields retain their bytes. The transform requires a final newline, 2–128 columns, 32 to 2,097,152 data rows after the first line and at most 16,777,216 cells. It retries irregular comma-separated rows with quote handling. Unsupported layouts use LZX 6. The transform preserves bytes without validating CSV semantics.

**[Raster v6](../crates/prism-lzx/src/raster.rs)** uses a single LZX 6 frame over the original header, predicted pixel planes, padding and any trailer. It accepts single-image binary P5/P6 with one-byte samples and uncompressed 8-, 24- or 32-bit BMP with a supported information header. It compares the complete filtered frame with ordinary LZX 6 and keeps the latter on ties or unsupported inputs. Both encodes count in the [measurements](../lab/realworld/nontable/SOURCES.md).

The [CLI tests](../crates/prism-cli/tests/stream_cli.rs) exercise automatic decoding, incompatible flags and fallback. See the [benchmark index](../lab/README.md) for measurements by workload.
