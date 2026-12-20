# PZS v4 web text measurements

The [published run](https://github.com/robzilla1738/prism/tree/3a3e260) measures `--text` on separate web files. For other workloads see [table speed](../speed/METHOD.md) and [raster prediction](../nontable/SOURCES.md).

The text preset closed the original 4.60% size gap on the eight-file development set. It won on total bytes by 0.96%. **Only the largest file was smaller than Brotli 11.** On a separate six-file set chosen before measuring it, Prism used 1.82% more bytes than Brotli 11.

## Single-thread results

Apple M5 Max, macOS 27.2.1, rustc 1.100.0. Each file is compressed independently. Rates are decimal MB of uncompressed input per second. All frame headers, dictionaries, line breaks, and compressed streams count. No cached dictionary, file names, or information about other inputs is available to the codec.

| Set | Codec | Total bytes | Encode MB/s | Decode MB/s |
|---|---|---:|---:|---:|
| Development | Prism Text | 1,374,967 | 3.6 | 1,546.6 |
| Development | LZX 22 | 1,452,145 | 2.9 | 2,883.4 |
| Development | Brotli 11 | 1,388,294 | 1.3 | 1,323.7 |
| Holdout | Prism Text | 453,262 | 4.7 | 1,954.4 |
| Holdout | LZX 22 | 477,174 | 2.9 | 2,438.1 |
| Holdout | Brotli 11 | 445,167 | 1.2 | 1,142.2 |

The extra expansion pass costs decode speed versus LZX 22. The original LZX mode remains available. The [LZX study](../LZX.md) recorded the same LZX 22 byte count in a separate run. The table above compares both presets in the same build.

[Development times](web.csv) · [Holdout times](hold.csv) · [Development sizes](web-files.csv) · [Holdout sizes](hold-files.csv)

A second run rebuilt the binaries and downloaded both sets again.
The [development repeat](repeat/web.csv) and [holdout repeat](repeat/hold.csv)
reproduced all individual file sizes. Against Brotli 11 the development
encode speedups were 2.78× and 2.78×, and the holdout speedups were
4.05× and 3.91×. Development decode speedups were 1.17× and 1.34×.
Both runs were on the same machine. External replication is still open.

## Where the bytes went

| Set | File | Prism Text | Brotli 11 | Prism minus Brotli |
|---|---|---:|---:|---:|
| Development | bootstrap.bundle.js | 76,145 | 75,339 | +806 |
| Development | bootstrap.bundle.min.js | 64,115 | 61,226 | +2,889 |
| Development | bootstrap.css | 46,084 | 40,743 | +5,341 |
| Development | bootstrap.min.css | 40,700 | 38,921 | +1,779 |
| Development | citm_catalog.json | 9,458 | 9,090 | +368 |
| Development | three.module.js | 110,288 | 106,685 | +3,603 |
| Development | twitter.json | 37,357 | 33,339 | +4,018 |
| Development | whatwg-html-spec.html | 990,820 | 1,022,951 | -32,131 |
| Holdout | bulma.min.css | 37,688 | 36,238 | +1,450 |
| Holdout | countries.json | 96,844 | 103,082 | -6,238 |
| Holdout | html.html | 160,707 | 152,518 | +8,189 |
| Holdout | jquery.min.js | 29,202 | 27,445 | +1,757 |
| Holdout | lodash.js | 74,412 | 74,460 | -48 |
| Holdout | vue.global.prod.js | 54,409 | 51,424 | +2,985 |

The WHATWG source accounts for 8,180,039 of 12,842,521 input bytes in the development set. Its saving of 32,131 bytes offsets 18,804 extra bytes on the other seven files. Countries JSON and Lodash are the only holdout wins. The 48-byte difference on Lodash is tiny. There is no evidence here that the typical site would save bandwidth.

## Reproduce

The script measures the checkout you run it from. To repeat the original build, use the linked revision. From the repository root run `bash lab/realworld/text/run.sh`. The script needs rustc, Python 3.9+, curl, shasum, pkg-config, and the Brotli and Zstandard development libraries. It verifies the [original inputs](../web_assets_sources.txt) and [held-out inputs](holdout.txt) by SHA-256. A changed download fails the run. Results go under target in a fresh directory.

The [harness](../compare.rs) uses native Brotli 1.2.1, quality 11, generic mode, 24-bit window. It rotates order over one warmup and three measured rounds. All three codecs run in memory, including allocation and dictionary construction. Every decode must match every input byte. Verification and disk I/O are outside the timers. Times are medians on a shared machine with no CPU pinning. The preset name `text:22` identifies the internal LZX level. The CLI exposes only `--text`.

Run `python3 lab/realworld/summarize_lzx.py lab/realworld/text/{web,hold}.csv` in Bash to recompute these rates. These are throughput measurements, not browser page timings or peak memory estimates.

## Stream layout

PZS v4 is an experimental whole-file format. The prefix is the bytes PZS followed by 04 hex. Unsigned LEB128 values give original and folded lengths. One byte gives the symbol count (100–255). The first 100 entries are literal bytes, followed by two earlier symbol indices per additional entry. Each expansion is at most 16 bytes. Token 255 escapes the next byte. Training chooses frequent pairs, then tokenization selects the longest available string. All dictionary entries are stored inside the frame.

A varint gives the byte length of the optional line-width frame. It is followed by that many bytes, then the token frame. Both are self-contained PZS v3. Each original line of at least 64 bytes with fewer than 16 leading ASCII spaces consumes one width when the line-width frame exists. A zero preserves the line ending. A nonzero width counts bytes after indentation, where a space is replaced with LF and a copy of the indentation. The encoder folds only lines up to 128 bytes when the following line shares the indentation. It skips sparse folds. No Unicode or whitespace normalization is lost.

Inputs below 16 KiB, files containing a zero byte in the first 16 KiB, and inputs whose token stream does not shrink fall back to PZS v3. This is a heuristic. There is no guarantee of smaller output or a content checksum. Use copies, retain the original and verify the decoded bytes.
