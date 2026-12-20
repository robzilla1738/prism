# Phase 4 Equal-Transform Control Study

Frozen snapshot: `phase4-checkpoint` (`cc4c37df220eeb34a20580d1019f44deb3b99eee`), built offline via `lab/realworld/v7_bench/build_eq_ctrl.sh` against `git archive phase4-checkpoint crates/prism-lzx/src` (zero races with Phase 5 `crates/` edits).
Host: Apple M5 Max (`arm64`), `rustc 1.100.0`, `libzstd 1.6.0` (`10600`), `libbrotlienc/dec 1.2.1` (`0x1002001`).
Raw data: [`equal_transform_control.csv`](equal_transform_control.csv) (263 rows, 100% byte-exact roundtrip verified for every transform inverse and every backend decoder).

## Method & Overhead Accounting

For each file, the **exact same transformed byte stream** is passed to `zstd:3`, `zstd:22`, `br:11` (quality 11, window 24, generic mode), `v7_inner:l3` (`FastEncoder`, no outer checksum), and `v7_inner:l9` (`DenseEncoder`, no outer checksum), plus `lzx:6` on legacy `table:6` and `raster:6` streams.

- **`bcj` and `text_v2` (clean equal-transform controls):** `prefix_bytes = varint(raw_len) + 1 (mode) + varint(meta_len) + meta.len() + varint(tx_payload_len)` (exact `router.rs::emit_wrapped_or_raw` wrapper bytes; excludes outer `PZS\x07` frame header, block header, and 4 B CRC32C footer, which appear in `v7:auto` and `v7:ultra`).
- **`table_v5` and `raster_v6` (cross-comparison):** `v7`'s `table_v2`, `raster_v2`, `audio`, and `numeric_vec` fuse transform and entropy coding, so equal-transform holds fixed the extracted legacy `PZS\x05` column stream (`table:6`, `prefix_bytes = 4 + varint(raw_len)`) and `PZS\x06` pixel-residual stream (`raster:6`, `prefix_bytes = 4`), then compares against end-to-end fused `v7:auto` / `v7:ultra` (which include CRC32C).
- All `tx_gain` values are `raw_backend_bytes - tx_total_bytes` (positive = transform helped that backend). Timings in the CSV are single-shot control timings, not multi-round bench medians (see [`scorecard.md`](scorecard.md) for uncontended medians).

## Aggregate Results (Transform Gain vs Backend Gap)

| Group (n, raw B) | Backend | Raw B | Equal-Tx Total B | Tx Gain B (%) | Note |
|---|---|---:|---:|---:|---|
| `bcj` (2, 5,645,200) | `zstd:3` | 2,536,776 | 2,392,869 | +143,907 (+5.67%) | `v7:auto` = 2,401,135 |
| `bcj` | `zstd:22` | 2,139,229 | 2,017,012 | +122,217 (+5.71%) | |
| `bcj` | `br:11` | 2,006,343 | 1,891,727 | +114,616 (+5.71%) | |
| `bcj` | `v7_inner:l3` | 2,545,606 | 2,401,100 | +144,506 (+5.68%) | |
| `bcj` | `v7_inner:l9` | 2,057,113 | 1,940,306 | +116,807 (+5.68%) | `v7:ultra` = 1,940,341 (-76,706 vs `z22`) |
| `text_web_dev` (8, 12,842,521) | `zstd:3` | 2,035,610 | 1,788,900 | +246,710 (+12.12%) | `v7:auto` = 2,074,014 (no `text_v2`) |
| `text_web_dev` | `zstd:22` | 1,437,175 | 1,378,104 | +59,071 (+4.11%) | |
| `text_web_dev` | `br:11` | 1,388,294 | 1,319,486 | +68,808 (+4.96%) | |
| `text_web_dev` | `v7_inner:l3` | 2,073,982 | 1,819,840 | +254,142 (+12.25%) | |
| `text_web_dev` | `v7_inner:l9` | 1,445,136 | 1,382,379 | +62,757 (+4.34%) | `v7:ultra` = 1,382,511 |
| `text_web_dev` ex-`whatwg` (7) | `zstd:3` | 500,088 | 473,977 | +26,111 (+5.22%) | |
| `text_web_dev` ex-`whatwg` (7) | `zstd:22` | 389,398 | 383,213 | +6,185 (+1.59%) | |
| `text_web_dev` ex-`whatwg` (7) | `br:11` | 365,343 | 357,238 | +8,105 (+2.22%) | |
| `text_web_dev` ex-`whatwg` (7) | `v7_inner:l9` | 392,532 | 385,534 | +6,998 (+1.78%) | `v7:ultra` = 385,648 (+28,296 vs `br:11` on eq tx) |
| `text_web_hold` (6, 4,063,262) | `zstd:3` | 629,987 | 562,002 | +67,985 (+10.79%) | `v7:auto` = 641,103 (no `text_v2`) |
| `text_web_hold` | `zstd:22` | 472,511 | 456,769 | +15,742 (+3.33%) | |
| `text_web_hold` | `br:11` | 445,167 | 427,279 | +17,888 (+4.02%) | |
| `text_web_hold` | `v7_inner:l3` | 641,079 | 571,116 | +69,963 (+10.91%) | |
| `text_web_hold` | `v7_inner:l9` | 471,376 | 456,056 | +15,320 (+3.25%) | `v7:ultra` = 456,155 (-713 vs `z22` on eq tx) |
| `text_nontable` (`pg1342.txt`, 772,386) | `br:11` / `v7_inner:l9` | 219,371 / 228,987 | 207,620 / 218,330 | +11,751 (+5.36%) / +10,657 (+4.65%) | `v7:ultra` = 218,347 |
| `text_dev_extra` (`rust_source.rs`, 2,085,350) | `br:11` / `v7_inner:l9` | 401,534 / 416,985 | 387,131 / 404,439 | +14,403 (+3.59%) / +12,546 (+3.01%) | `v7:ultra` = 404,456 |
| `table_v5_prod` (18, 59,230,826) | `lzx:6` | 2,972,143 | 678,193 | +2,293,950 (+77.18%) | `v7:auto` = 568,011 |
| `table_v5_prod` | `zstd:3` / `zstd:22` | 3,289,115 / 2,124,307 | 763,291 / 572,666 | +76.79% / +73.04% | `v7:ultra` = 551,216 |
| `table_v5_prod` | `br:11` / `v7_inner:l9` | 2,003,307 / 2,055,478 | 551,865 / 600,703 | +72.45% / +70.78% | `v7:ultra` beats `v5+br:11` (-649 B) |
| `table_v5_ctrl` (6, 3,938,825) | `lzx:6` | 564,345 | 44,473 | +519,872 (+92.12%) | `v7:auto` = 40,148 |
| `table_v5_ctrl` | `zstd:3` / `zstd:22` | 687,813 / 368,986 | 46,411 / 37,618 | +93.25% / +89.81% | `v7:ultra` = 40,148 |
| `table_v5_ctrl` | `br:11` / `v7_inner:l9` | 349,277 / 347,306 | 36,319 / 39,992 | +89.60% / +88.49% | |
| `raster_v6` (5, 1,138,678) | `zstd:3` / `zstd:22` | 564,567 / 503,858 | 411,750 / 400,921 | +27.07% / +20.43% | `ordinary.bmp` fell back (`none`) |
| `raster_v6` | `br:11` / `v7_inner:l9` | 460,375 / 490,400 | 373,958 / 405,927 | +18.77% / +17.23% | `v7:auto` = 398,947, `v7:ultra` = 395,502 |

Note on `dev_extra`: `arm64_bin.macho` (in `bcj`) and `rust_source.rs` (`text_dev_extra`) are local development inputs, reported separately from external realworld sets.

## Key Conclusions for Phase 5

1. **`bcj` is a backend-independent ~5.7% win and fast (`1.05–3.22 GB/s`):** All 5 backends gain `+5.67%` to `+5.71%` on `sqlite3.exe` + `arm64_bin.macho`. On identical `bcj` bytes, **`v7_inner:l9` beats `zstd:22` by 76,706 B (-3.80%)**, while trailing `br:11` by 48,579 B (+2.57%).
2. **100% of the `v7:ultra` web gap vs `br:11` is the entropy/LZ backend, not `text_v2`:** `text_v2` helps every ultra backend on every aggregate — including `web_dev` ex-`whatwg` (`br:11` +2.22%, `zstd:22` +1.59%, `v7_inner:l9` +1.78%) and `web_hold` (`br:11` +4.02%, `zstd:22` +3.33%, `v7_inner:l9` +3.25%). Holding `text_v2` fixed, `v7_inner:l9` **beats `zstd:22` on `web_hold` (-713 B)**, yet trails `br:11` by **+62,893 B** (`web_dev`), **+28,296 B** (`web_dev` ex-`whatwg`), and **+28,777 B** (`web_hold`). This directly validates Phase 5's `bwt_cm` entropy-backend track (Track 2).
3. **`text_v2` single-pass commit hurt `citm_catalog.json` slightly on `v7_inner:l9`:** `text_v2` (mode 2) shrunk `citm_catalog.json` for `br:11` (`9,090 -> 8,421`) and `zstd:22` (`9,677 -> 9,153`), but expanded `zstd:3` (`15,377 -> 17,476`), `v7_inner:l3` (`15,644 -> 18,126`), and `v7_inner:l9` (`9,785 -> 9,879`), which `router.rs`'s `>= 128 KiB` single-pass rule committed anyway (`v7:ultra` = `9,895`).
4. **`text_v2` forward speed explains why it is gated to `L7+`:** On `MODE_WORD_DICT`/`MODE_FOLD_DICT` it ran at `96–301 MB/s` (`MODE_UTF8` `twitter.json`: `921 MB/s`). If accelerated 3–5×, `v7_inner:l3` could recover `+12.25%` (`web_dev`, beating raw `zstd:3` by 215,770 B) and `+10.91%` (`web_hold`).
5. **Fused `table_v2` vs `table_v5` column stream:** End-to-end `v7:ultra` beats `table_v5+lzx:6` on `15/18` `prod` + `6/6` `ctrl`, `table_v5+zstd:22` on `12/18` `prod` + `3/6` `ctrl`, and **`table_v5+br:11` on `prod` total (`551,216` vs `551,865`, `-649 B`, `7/18` files)** — crushing `v5+br:11` on `CRNH0203` (`64,384` vs `82,095`), `eccc-*` (`40.1K/41.5K` vs `50.1K/52.6K`), and `4/5` `rain-*`. Conversely, `table_v5+v7_inner:l9` **beats `table_v5+br:11` on all 6/6 `predictions` (`3,239–5,070` vs `3,330–5,119`)**, whereas fused `table_v2` uses `5,099–5,986 B` — a clear `1.1–1.8 KB/file` residual opportunity on `predictions`, alongside `nancy.csv` (`43,002` vs `v5+br:11` `33,030`) and `yceo.csv` (`75,490` vs `56,815`).
6. **Fused `raster_v2` vs `raster_v6` residual stream:** `v7:ultra` (`395,502 B`, incl. `ordinary.bmp` `4,381 B`) beats `raster_v6+v7_inner:l9` (`405,927 B`) and `raster_v6+zstd:22` (`400,921 B`), but trails `raster_v6+br:11` (`373,958 B`, `+21,544 B`), largely from `br:11`'s entropy coder plus `QCIF_00.bmp` (`v7` `4,256 B` vs `raster_v6+br:11` `2,978 B`).
