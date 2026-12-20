# Historical Lift experiment on synthetic JSONL

This [3a3e260 experiment](https://github.com/robzilla1738/prism/tree/3a3e260) used a deliberately regular conformance fixture. For complete public exports, see the [table comparison](production/README.md) and the [later speed study](speed/METHOD.md). Those use the separate `--table` preset.

On the 207,012-byte synthetic JSONL fixture, the complete
`prism pack --profile fast` archive was **489 bytes**. Brotli 11 used
6,759 bytes, or **13.82× as many**. Median encoding time was 8.04 ms
versus 162.99 ms, a **20.26× speedup**. CLI decoding took about 7 ms
for both. Zstandard 3 still encoded faster and used 8,912 bytes.

The specialized in-memory Lift frame used 369 bytes versus 6,759 and
encoded in 2.24 ms versus 161.76 ms, with slower decoding. This result
depends on the regularity of this fixture. It does not hold on the
two real JSON controls below.

Previously the same [fast CLI](ten/cli.csv) produced 714 bytes and
[inner frame](ten/memory.csv) produced 550. The [frame builder](../../crates/prism-vm/src/lib.rs)
now uses direct payload references for FieldLz inputs when entropy
coding fails to shrink the bytes. This removes redundant decoder nodes
and their headers while retaining the original archive format.

A [second CLI run](ten/repeat/cli.csv) on the same Mac produced the same
489 bytes, with median 7.66 ms versus 163.28 ms for Brotli (21.30×).
The [second in-memory run](ten/repeat/memory.csv) also reproduced the
369-byte Lift frame. These are separate tests from the PZS v4 web preset.

## What triggers the gain

The [conformance test](../../crates/prism-archive/tests/conformance.rs)
`test_skeleton_value_lifter_edge_cases_and_ratio` constructs 1,500 records
with repeating text, regular timestamps, cyclic prices and coordinates
changing by fixed increments, then appends a NUL and a final record. The
original assertion compares the frame with the raw input. There is no
Brotli comparison in that test.

[Prism Lift](../../crates/prism-lift/src/lib.rs) separates the repeating
structure from the values. It stores numeric changes separately from text,
scale factors and dictionary references. On these records many changes
are identical. `encode_lifted_frame(data, 32)` includes the reconstruction
recipe and all streams. `execute_cluster_frame` restores the original bytes
without a shared dictionary. The 32 is a search limit. The separate
[archive router](../../crates/prism-archive/src/lib.rs) can use this path
when packing structured text.

## In-memory, one frame per codec

[Raw timings](ten/current/memory.csv). The Lift frame includes no file index.
The LZX row uses the PZS v3 encoder.

| Mode | Bytes | Encode ms | Decode ms |
|---|---:|---:|---:|
| lift:32 | 369 | 2.2441 | 0.2177 |
| br:11 | 6,759 | 161.7605 | 0.0742 |
| zstd:19 | 6,351 | 38.0694 | 0.0445 |
| zstd:3 | 8,908 | 0.0915 | 0.0409 |
| lzx:22 | 7,256 | 61.2364 | 0.0765 |

## Complete single-file CLI output

[Raw timings](ten/current/cli.csv). Every encoder starts a new process and writes a
new file. Prism uses `pack` and `cat -o`, including archive metadata.
Brotli and Zstandard encode and decode files. These timings include startup
and filesystem overhead, which can dominate short operations. No compressor
is asked to perform a separate verification during timed encoding.

| Mode | Bytes | Encode ms | Decode ms |
|---|---:|---:|---:|
| fast | 489 | 8.0439 | 6.9614 |
| balanced | 497 | 15.0541 | 5.4879 |
| dense | 497 | 75.6678 | 7.1578 |
| br11 | 6,759 | 162.9937 | 6.9439 |
| zstd19 | 6,355 | 45.5097 | 6.8313 |
| zstd3 | 8,912 | 5.6573 | 8.7889 |

## Web controls

On both [pinned JSON files](web_assets_sources.txt) the result changed.
Lift declined [twitter.json](ten/current/twitter.csv). On
[citm_catalog.json](ten/current/citm_catalog.csv) Lift encoded at 99.8 MB/s but
used 12,116 bytes versus 9,090 bytes for Brotli 11. A general-purpose
encoder needs to account for the cost of deciding which inputs benefit.

## Method

From the source root of the linked revision or a current checkout, run `bash lab/realworld/ten/run.sh --web`. Omit
`--web` for the original offline test alone. The script builds the local CLI with Cargo in offline mode. It requires Rust, Python 3,
shasum, pkg-config, and both the native libraries and command-line tools for
Brotli and Zstandard. The script extracts the original Rust fixture generator,
checks its SHA-256 and prints the directory holding all measurements.
Recompute throughput with `python3 lab/realworld/summarize_lzx.py lab/realworld/ten/current/*.csv`. To recover the milliseconds in the tables, use the recorded nanoseconds directly.

```sh
python3 - <<'PYTHON'
import csv
from pathlib import Path
from statistics import median

for name in ("memory", "cli"):
    with (Path("lab/realworld/ten/current") / (name + ".csv")).open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["round"]) > 0]
    for codec in sorted({r["codec"] for r in rows}):
        group = [r for r in rows if r["codec"] == codec]
        assert len(group) == 3
        ms = [median(int(r[k]) for r in group) / 1_000_000 for k in ("encode_ns", "decode_ns")]
        print(codec, group[0]["output_bytes"], *(f"{t:.4f}" for t in ms))
PYTHON
```

Measured on Apple M5 Max, Rust 1.100.0, Brotli 1.2.1 (quality 11, window 24)
and Zstandard 1.6.0. Each group rotates order, excludes round zero and
reports median time across three measured rounds. Each decode is checked
against every original byte outside the timer. The machine was shared.
The timings are local observations and should be repeated on other hardware.

## Other references in the repository

A search of local and remote-tracking history through b0dcbaf found a
[DEFLATE table comment](../../crates/prism-peel/src/lib.rs) citing 10–60×
lower table construction overhead, and a
[historical report](../RESULTS-1.2.md) comparing Zstandard's encoding speed
favorably to the old Prism stream codec. Commit 6fc6c98 reports a faster
parser that produced identical bytes. None establishes both gains on
general-purpose data. To inspect the history, run
`git log --all -G '10[x×]|ten times' -p -- '*.md' '*.rs'`.
