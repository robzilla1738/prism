# Prism Research Journal

Append-only experimental record for Prism lossless compression research. Negative results, regressions, and strongest counterexamples are always retained.

## Pre-Registered Publication Targets

All targets require byte-exact lossless integrity, bounded memory, embedded checksums on new formats, and clean fallback behavior.

1. **General-purpose auto mode (raw bytes, no user hint)**: beat `zstd-3` on compressed size, encode time, AND decode time jointly on **≥90% of files within each compressible category** on **both ARM64 and x86-64** (frozen unseen holdouts, 95% bootstrap CI excluding `1.0×`), counting full auto-detection cost.
2. **Dense / ultra mode**: beat `brotli-11`, `zstd-19`, and `zstd-22` on size while encoding and decoding faster; expose the full Pareto curve alongside `brotli-5` and `zstd-3`.
3. **10× non-table breakthroughs**: real workloads beyond tables where Prism produces ≤1/10 baseline bytes in ≤1/10 baseline encode time (10× decode tracked separately).
4. **Incompressible / already-compressed gate**: `packed <= floor(raw * 1.001) + 64` (≥64 KiB) or `packed <= raw + 64` (<64 KiB), with cheap raw-store fallback.
5. **External replication**: distinguish project-run ARM64/x86-64 CI from independent third-party replication.

## Frozen Evaluation Methodology

- **Harness**: [lab/realworld/v7_bench/bench_v7.py](../lab/realworld/v7_bench/bench_v7.py) (stdlib-only).
- **Baselines (identical inputs, threads, native optimized builds)**: `zstd-3` (wlog 21), `zstd-19` (wlog 23), `zstd-22 --ultra` (wlog 27), `brotli-5` (wlog 24), `brotli-11` (wlog 24), `gzip-6` (wlog 15), `lz4-1` (wlog 16).
- **Separate tables**: CLI end-to-end vs in-memory library (`--codec-bin`); single-thread (`-T1`) vs multi-thread (`-TN`); dev/regression vs frozen unseen holdout; synthetic stress vs real-world production.
- **Timing & stats**: warmup round 0 discarded; ≥9 measured rounds (≥15 for `<64 KiB`), seeded rotating codec order; median, IQR, min/max, 95% bootstrap CI (1,000 resamples); decimal MB/s.
- **Extra probes**: separate untimed peak RSS (`VmHWM` on Linux, `/usr/bin/time -l` on macOS); unknown-size `stdin -> stdout` streaming decode + TTFB; fresh-process SHA-256 verification on every file and codec.
- **Totals & anti-cheat**: byte-weighted totals **with and without largest file**; strict and noise-robust joint wins; equal-transform controls (`--equal-transform-control`) whenever a transform yields >1.5× gain; zero memorization/hidden dicts/side channels.

### Dev / Regression Data (All Previously Inspected Corpora)

Every dataset below is **development/regression evidence only**, never a holdout:

- `lab/realworld/production/manifest.tsv` (18 tables, 59,230,826 B)
- `lab/realworld/speed/manifest.tsv` (6 NOAA July 2025 tables)
- `lab/realworld/nontable/manifest.tsv` (8 files: PGM/PPM/BMP, `pg1342.txt`, `sqlite3.exe`, `kodim01.png`)
- `lab/realworld/web_assets_sources.txt` (8 web files, 12,842,521 B; `whatwg-html-spec.html` = 63.7%)
- `lab/realworld/text/holdout.txt` (6 web files — **relabeled dev** after inspection)
- `lab/realworld/run_lzx.sh` Silesia concat (`silesia.raw`, 211,938,580 B, SHA-256 `cc3b55db1901a40a0de1c6ad5a3fdd469c487b626a5359279d4e201a552bf45b`)
- Synthetic stress (keep separate): `lab/realworld/ten/`, `lab/bench.py`, `samples/`

## Verified Baseline Environment & Scorecards (`baseline-bench`, 2026-12-20)

- **Git:** branch `main`, HEAD `09e1f9d59570528dbce727b1a595e820db6e3e10` (`robzilla1738/prism.git`), clean tracked tree.
- **Host:** Apple M5 Max (`arm64`, 18 cores), 128 GiB RAM (`137438953472` B), macOS `27.2.1` (`26B131`), Darwin `27.2.0`.
- **Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`, LLVM `23.1.5` (`~/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin`; not in default non-login `PATH`).
- **Competitors installed:** `zstd 1.6.0` (`libzstd 1.6.0`), `brotli 1.2.1` (`libbrotlienc/dec 1.2.1`), `lz4 1.11.1` (`liblz4 1.11.1`), `xz 5.8.5` (`liblzma 5.8.5`), Apple `gzip 487.40.2`, `bzip2 1.0.8`, `/usr/bin/zip` & `unzip`.
- **Competitors missing:** `pigz`, `pbzip2`, `7z`, `7zz`, `zpaq`, `flac`, `wavpack`, `restic`, `borg`.
- **Local dev caches verified:** `target/field-fresh` (18 tables), `target/more-stations` (6 NOAA controls), `target/nontable` (8 files), `target/text.uZhazno8/{web,hold}` (14 web files), `target/evidence/silesia.raw` (211,938,580 B).
- **Artifacts:** `target/baseline-audit/` (all runs overlapped tail of debug `cargo test` or early Phase 2 workers on other cores; byte counts and frame ratios are exact).

| Suite | Commit | Host | Result | Notes |
| --- | --- | --- | --- | --- |
| `cargo test --workspace --offline` | `09e1f9d` | Apple M5 Max | 40 suites: **262 passed, 0 failed, 1 ignored** | Ignored: `tests::print_conformance_vectors_json` |
| `speed/run.sh` — production (18 tables, `table:6` vs `zstd:3`) | `09e1f9d` | Apple M5 Max | **18/18 smaller, 3/18 enc, 3/18 dec, 3/18 joint** | 24/24 frames byte-identical to `97c02a8`; 0/18 at 10×; all 3 joint wins are `*-predictions.csv` |
| `speed/run.sh` — controls (6 NOAA, `table:6` vs `zstd:3`) | `09e1f9d` | Apple M5 Max | **6/6 smaller, 3/6 enc, 4/6 dec, 3/6 joint** | 4th dec win (`8724580-water_level.csv`: 1942.55 vs 1937.13 MB/s = 1.003×) is knife-edge noise vs prior 0.872–0.894× |
| `silesia.raw` (211,938,580 B, `lzx:3` vs `zstd:3`) | `09e1f9d` | Apple M5 Max | `lzx:3` = 65,367,680 B @ 261.5 / 1,466.0 MB/s | vs `zstd:3` = 66,123,601 B @ 367.8 / 1,514.0 MB/s (-1.14% size, 0.71× enc, 0.97× dec) |
| `silesia.raw` (`lzx:9` vs `zstd:14` / `zstd:19` / `br:9`) | `09e1f9d` | Apple M5 Max | `lzx:9` = 57,041,983 B @ 52.9 / 1,100.9 MB/s | Exact match to `LZX.md`; `zstd:19` = 52,836,998 B @ 2.89 / 1,230.4 MB/s; `br:9` = 56,433,096 B @ 4.54 / 505.1 MB/s |
| `nontable` (`raster:6` diagnostic) | `09e1f9d` | Apple M5 Max | Wasted 2nd-encode branch = 36.3%–62.8% of enc | Prior: 7/8 smaller vs `zstd:3`, 0/8 faster enc |
| `web` + relabeled-dev `hold` (`text:22` diagnostic) | `09e1f9d` | Apple M5 Max | Only 1/14 folded (`whatwg-html-spec.html`) | Dev -0.96% (-32,131 B WHATWG vs +18,804 B other 7); Hold +1.82% (+8,095 B net loss) |

### Silesia In-Memory Baseline (`target/baseline-audit/silesia.csv`, 211,938,580 B)

| Codec | Bytes | Enc MB/s | Dec MB/s | Notes |
| --- | ---: | ---: | ---: | --- |
| `lzx:1` | 72,769,023 | 411.54 | 1,819.45 | in-memory |
| `lzx:3` | 65,367,680 | 261.52 | 1,465.98 | -1.14% vs `zstd:3` |
| `lzx:6` | 59,535,968 | 94.41 | 1,437.73 | beats `br:5` on size, enc & dec |
| `lzx:9` | 57,041,983 | 52.85 | 1,100.86 | exact byte match to `LZX.md` |
| `zstd:1` | 73,215,537 | 654.86 | 1,829.52 | in-memory |
| `zstd:3` | 66,123,601 | 367.79 | 1,514.00 | in-memory |
| `zstd:9` | 59,071,755 | 76.86 | 1,417.68 | in-memory |
| `zstd:14` | 57,275,020 | 8.63 | 1,418.85 | in-memory |
| `zstd:19` | 52,836,998 | 2.89 | 1,230.37 | -7.37% vs `lzx:9` |
| `br:5` | 59,661,139 | 73.00 | 560.63 | in-memory |
| `br:9` | 56,433,096 | 4.54 | 505.14 | in-memory |
| `lz4:-1` | 100,340,618 | 2,027.9 | 327.3 | CLI + Python pipe IPC (not in-memory dec) |
| `lz4:-9` | 78,001,087 | 456.2 | 367.0 | CLI + Python pipe IPC |
| `gzip:-1` | 77,258,580 | 135.6 | 468.7 | CLI + Python pipe IPC |
| `gzip:-6` | 68,227,888 | 39.3 | 595.2 | CLI + Python pipe IPC |

### Four Verified Diagnostic Root Causes (`target/baseline-audit/diag`)

1. **Observed `water_level.csv` vs generated `predictions.csv` (`tables.csv`, 9-round medians)**:
   - `predictions` (44,640×2, ~1.025 MB) hit `series` fast path: `xform` 556–650 µs + `lzx:6` 477–652 µs = 972–1,270 µs vs `zstd:3` 1,514–2,095 µs. Decode: `lzx_dec` 38–47 µs + `recon` 343–385 µs (75–81% of dec) vs `zstd:3` 627–739 µs.
   - `water_level` (7,440×8, ~289 KB) miss `series` → `general`: `xform` alone (449–533 µs, 70–78% of enc) beats `zstd:3`'s entire enc on 4/6 files; total 639–735 µs vs 409–553 µs. `8771450-water_level.csv` forces `fast_dec=false` (`varying=7`) → `recon` jumps 2.4× (257 µs; total 301 vs 161 µs).
   - `rain-*.csv` (6.6 MB): `xform` = 6.07–6.18 ms (88–91% of enc), `recon` = 1.53–1.64 ms (91–92% of dec) vs `zstd:3` total 1.74–1.86 ms / 0.63–0.67 ms.
2. **Why competitors beat `lzx:6` on Prism's `col_bytes` (`col_control.csv`)**:
   - `table.rs` cuts raw 4–24× yet leaves redundancy (`rain-603111`: 739 KB intermediate, order-0 ideal 316,861 B vs `lzx:6` 4,128 B / `br:11` 3,346 B).
   - `lzx:6` match-finding trails `lzx:22` (`8518750-predictions`: 6,622 → 4,577 B; `nancy`: 39,070 → 32,282 B beating `br:11`/`zstd:22`; `rain-603111`: 4,128 → 3,624 B). Note `lzx:22` regresses on `eccc-6158731` (61,317 vs 58,865 B; `zstd:22` = 46,718 B).
   - On short numeric residuals, `br:11` wins via fractional-bit/context coding (`8518750-water_level`: 9,985 vs `lzx:22` 10,471 B; `CRNH0203`: 82,095 vs 94,601 B, -13.2%). On identical `col_bytes`, `zstd:3` encodes 4–8× faster than `lzx:6`.
3. **Raster v6 second-encode cost (`raster.csv`, 5-round medians)**:
   - Wasted branch share: `QCIF_00.bmp` 45.5% (0.294 ms), `group.pgm` 40.3% (2.741 ms), `testorig.ppm` 36.3% (1.064 ms), `tulips.pgm` 45.1% (3.742 ms), `ordinary.bmp` 62.8% (2.254 ms).
   - Even at 0% wasted encode, Raster v6 still loses enc & dec to `zstd:3` on all 4 filtered images (`group.pgm`: 4.07 vs 0.47 ms enc, `unfilter` alone 0.894 ms = 76% of dec vs `zstd:3` 0.207 ms total). `br:11` beats `lzx:6` by -9% to -13% on residuals.
4. **Web files reversing Text v4 (`text.csv`)**:
   - Only 1/14 files folded (`whatwg-html-spec.html`: `breaks=67,186 B`, `side_csize=38,081 B`).
   - Dev net -13,327 B (-0.96%): `whatwg` -32,131 B offsets +18,804 B lost across all 7 others (`bootstrap.css` +5,341, `twitter.json` +4,018, `three.module.js` +3,603, `bootstrap.bundle.min.js` +2,889, `bootstrap.min.css` +1,779, `bootstrap.bundle.js` +806, `citm_catalog.json` +368).
   - Relabeled-dev `hold` net +8,095 B (+1.82%): wins `countries.json` (-6,238 B) & `lodash.js` (-48 B); loses +14,381 B on `html.html` (+8,189), `vue.global.prod.js` (+2,985), `jquery.min.js` (+1,757), `bulma.min.css` (+1,450).
   - BPE `train_ms` = 57–78% of enc (`whatwg`: 1,415 ms train vs 99.5 ms tok + 1,301 ms lzx); BPE regresses vs plain `lzx:22` on `citm_catalog.json` (+121 B), `jquery.min.js` (+167 B), `vue.global.prod.js` (+395 B). `twitter.json` emits 12,317 `ESC=255` tokens (UTF-8 > 100-byte base alphabet).

## Experiment Log

| ID | Date (UTC) | Status | Track | Summary | Key Result | Commit / Artifact |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 2026-12-20 | kept | infra | Phase 1 audits + `bench_v7.py` harness & journal setup | Smoke-tested on `samples/`; baselines logged | working tree (`09e1f9d` + untracked) |
| EXP-001 | 2026-12-20 | kept | auto-vs-zstd3 / ultra-vs-br11-zstd22 / 10x-non-table | Phase 2B unified `PZS\x07` scorecard (all 15 `v7/` modules + CLI `--v7`/`--ultra`) | `v7:auto` **0/48** joint vs `zstd:3`; `v7:ultra` **12/24** joint vs `br:11` on tables, **8/18** 10×(s+e), `-4.58%` on `nontable`, `+5.72%` on `web_dev` ex-WHATWG, `+2.34%` on `web_hold` | working tree (`target/w-inmem/v7-p2b/`, `target/w-bench-p2b/`) |
| EXP-002 | 2026-12-20 | kept | auto-vs-zstd3 / ultra-vs-br11-zstd22 / 10x-non-table | Phase 3.5 clean uncontended integrated `PZS\x07` scorecard (57 files / 7 suites incl. `dev-extra`) | `v7:auto` **6/57** joint vs `zstd:3` (`silesia` `65.55M @ 292/1,313`); `v7:ultra` **20/56** joint vs `br:11` (**40/40** smaller also faster enc), **5/56** vs `zstd:22`, **8/18** 10×(s+e); `web_dev` ex-WHATWG `+5.56%`, `web_hold` `+2.47%` vs `br:11` | working tree (`target/w-inmem/v7-p35/`) |
| EXP-003 | 2026-12-20 | kept | auto-vs-zstd3 / ultra-vs-br11-zstd22 / 10x-non-table | Phase 4 clean uncontended integrated `PZS\x07` checkpoint (`parse_fused`, `InlineLitDec` flat, `affix` template, `MODE_ZIG_D1/D2`) | `v7:auto` **6/57** joint (`41/57` smaller, `silesia` `65.66M @ 389/1,521`, `rain-*` `8.2–8.9 GB/s` dec); `v7:ultra` **26/56** joint vs `br:11` (**40/40** smaller+faster enc), **6/56** vs `zstd:22`, **11/24** tables at 10×(s+e) | `cc4c37d` / tag `phase4-checkpoint` (`lab/realworld/v7_bench/evidence/phase4/`) |
| EXP-004 | 2026-12-20 | kept | auto-vs-zstd3 / ultra-vs-br11-zstd22 / 10x-non-table / streaming / mt | Phase 5 integrated breakthroughs (`bwt_cm` v2 `EMA16+RLE0+K=32`, ALP floats, `audio` fast L3 + LPC, `bcj` ARM64/RISC-V, 16-bit PNM, `HuffFast2`, 16-lane PMULL/PCLMUL CRC32C, rolling streaming window, `-T N` MT) | `v7:auto` **16/57** joint vs `zstd:3` (`silesia` `65.83M @ 418/2,064`, `-T8` `2,004 MB/s`); `v7:ultra` **51/56** s/s+e & **26/56** j vs `br:11` (**8/8** `web_dev`), **56/56** s / **54/56** s+e / **10/56** j vs `zstd:22`; CLI stream penalty `+34.2%→+1.89%` (`10/14` joint vs `zstd-3`); sealed `holdout-v1` `-3.83%` vs `br:11` / `-8.52%` vs `zstd:22` | `92ee1ec` / tag `phase5-checkpoint` (`lab/realworld/v7_bench/evidence/phase5/`) |
| EXP-005 | 2026-12-20 | kept | auto-vs-zstd3 / ultra-vs-br11-zstd22 / 10x-non-table / mt | Phase 6 (`bwt_cm` v3 4-way alias `rANS` + non-aliasing blocks + `u64` Viterbi, `FastTok8` + `parse_raw_batched`, CLI `decompress_mt`, `MODE_FAST_HUFF=7` + `MODE_CONT_RAW=8`, `audio` fused stereo, `numeric_vec` 3-sample, `table_v2` repeat-tail memo + JSONL guard, `records` `FastOp`) | `v7:auto` **24/57** s+e (**16/57** j) vs `zstd:3`, **`silesia` `-T8` `5,371 MB/s` MT dec (`3.05×` vs `z3 -T8`)**, `rain` **`6.8–7.9 GB/s` enc**, `QCIF_00.bmp` **`2,579 B` (`-13.0%` vs `br:11`)**, web `v7:ultra` dec **`2.48–3.77×`** (`177–191 MB/s`); `v7:l10` `51/56` s/s+e vs `br:11`, `56/56` s vs `zstd:22` | `e155950` / tag `phase6-checkpoint` (`lab/realworld/v7_bench/evidence/phase6/`) |
| EXP-006 | 2026-12-20 | kept | auto-vs-zstd3 / ultra-vs-br11-zstd22 / vault / cross-arch / holdout-v2 | Phase 7 (`MODE_CTX2_TANS4=6`, `lazy_hl` + size-scaled `DFast2`, `for_level` `L10` fix, tiled 64 KiB `Raw` CRC32C, `bwt_cm` v4 reg `fill_lf_slice` + `off_lut` + `MAX_RANS_TABLES=24` + `decompress_mt`, `audio` 2-way, `text_v2` `2.0–2.5×` fwd, `prism-vault` `PV7P` + `PVSC` stat-cache, `reproduce_anywhere.sh` + `bench_v7.yml`, sealed 1.284 GiB `holdout-v2`) | `v7:auto` **`52/57` smaller** (`18/57` j, `web_dev`/`web_hold`/`rust_source` `< z3`), **`silesia` `-T8` `5,749 MB/s` MT dec (`3.23×` vs `z3 -T8`, `-1.07 MB`)**, `v7:l10` **`52/56` s/s+e vs `br:11`**, `v7:ultra` **`56/56` s / `12/56` j vs `zstd:22`**, **`prism-vault --ultra` packs `-18.7%` vs `git gc`** | `phase7-checkpoint` (`lab/realworld/v7_bench/evidence/phase7/`) |
| EXP-007 | 2026-12-20 | kept | moonshot-p8 / core / web-bwt / media / structured / vault-drive / research / cross-arch / holdout-v3 | Phase 8 (`HUFF_FLAG_SEP_AL`, `lmode=6` byte-delta, `after_barrier` fix, `grammar.rs` `UTF8_CP`/`REPAIR` + `bwt_cm` v5 + `u128` MTF-0, `VER_V4_PFOR`, `MODE_FAST_UP`/`PNM16_FAST`, `MODE_WASM_V2`, `forward_fast`, `tensor.rs` `PLANE_TANS4F`, `query.rs` + `prism query`, `MAX_COLUMNS=255`, `PVM3+WAL`, `inspector.rs`, `drive.rs`, `prism-ffi` v7 C ABI, `lab/prism_research/`, `v7_adversarial.rs`) + sealed `2.547 GiB` `holdout-v3` + cross-arch CI | **Sealed `holdout-v3` (`207` files, `2.547 GiB`, `0` fail):** `v7:auto` vs `z3` **`-8.81%`, enc `592.7 > 589.3`, `16/207` j** (`ml_tensors` `10/10` `-13.61%`, `6` j); `v7:l10` vs `br:11` **`-4.62%` (`-3.04%` ex-audio)**; `v7:ultra` **`-1.68%`** (`+0.05%` ex-audio, `-5.79%` ex-geojson); cross-arch CI `310/310` bit-exact, `276/276` CLI SHA-256; Vault `--ultra` `-11.2%` vs total `.git/` | `b1837e7` / `phase8-checkpoint` (`lab/realworld/v7_bench/evidence/phase8/`) |
| EXP-008 | 2026-12-20 | kept | phase9 / tagged-dfast2 / pack-pal-huff8 / rifx-pfm / bwt-v5-bt4 / inner-bwt / vault-pvae-session / holdout-v4 | Phase 9 (`DFast2` `(tag8<<24)\|stamp24` + `step<=16` + `nseq==0`, `PLANE_HUFF8`/`PLANE_PACK_PAL` + `hmd` guard, `records` all-level `MODE_LOG` bailout, `table_v2` L3 16-col lookback, `RIFX` BE + `CH_HDR_RLE_FLAG` + exact-period bailout, `MODE_PFM=11` + OS/2 `dib=12`/`BI_BITFIELDS`, `bwt_cm` v5 `BT4`/`LzrcPriceCache` + `L9==L10` parity, `INNER_BWT_FLAG` gated on `user_level>=9`, Vault `PVAE` RFC 8439 + `VaultSession` `<15 ms`, dashboard, sealed `4.187 GiB` `holdout-v4`) | **Sealed `holdout-v4` (`227` files, `4.187 GiB`, `22` cats, `2,267/2,267` `0` fail):** `v7:auto` vs `z3` **`-12.30%`, `1,042.5 > 734.0` enc, `2,029.3 > 1,748.5` dec, `12/227` j** (`ml_tensors` `9/10` j `-14.03%`; ex-ml `-2.69%`, `668.8 < 818.5` enc); `v7:l8` **`669.5 > 456.5` dec**; `v7:ultra` **`-0.53%`** (`+0.30%` ex-audio, `-5.34%` vs `z22`); Vault `--ultra` **`-16.5%` vs `.git/`**, `PVAE` **`+0.047%`**, `14.2 ms` in-proc / `7.7 ms` warm; CI `310/310` bit-exact | `8928447` / `phase9-checkpoint` (`lab/realworld/v7_bench/evidence/phase9/`) |
| EXP-009 | 2026-12-20 | kept | phase10 / prism-search / split3-huff1 / zero-strip / bmp-idx / bcj-inplace / lzrc-fast / deferred-flush / holdout-v5 | Phase 10 (`SEQ_CMD_SPLIT=4`/`SPLIT3=5`, `lmode=7` `huff1`, `p5` 5-byte match check, `bcj::inverse_in_place` + 16B dual-SWAR x86-64 / 4-word ARM64, 3-point `has_compressed_magic`, `CHUNK_ZERO_STRIP=0x80` + `compress_stream`, `table_v2` `max_cap=256`/L3/L7+, `MODE_BMP_IDX=12` + small PNM16, `bwt_cm` branchless `RcDec` + `safe_lim` `lzrc_decode` + `L9` `EMA16>=6%`, Vault `DeferredFlush`, brand-new `prism-search`, sealed `5.363 GiB` `holdout-v5`, cross-arch CI) | **Sealed `holdout-v5` (`230` files, `5.363 GiB`, `22` cats, `2.197 GiB` ex-ML, `2,067/2,067` `0` fail, glass-quiet `{2.97}→{3.04}`):** `v7:auto` vs `z3` **`-9.22%`, `893.8 > 847.9` enc, `1,872.8 < 1,933.4` dec, `14/230` j (`8` non-ML)**; **excl. largest wins all 3 axes (`-9.55%`)**; vs `lzfse:1` **`-10.33%`, `4.03×` enc, `+24.9%` dec, `50/230` j**; `v7:l8` **`686.6 > 509.5` dec (`+34.8%`)**; `v7:ultra` **`-1.26%` (`14` j / `9` non-audio)**; **`v7:l10` `-1.51%` (`-0.13%` ex-audio WIN)**; Vault **all 3 `< .git/`** (`--ultra -18.9%`, `12.74 ms` in-proc / `1.34 ms` min deferred); Search **`PSFM -17.47%` < `z3` / `2.09×` `rg`, `TableV2 -30.44%` < `Parquet`, `UnifiedFmIndex 31×` `git grep`**; CI `310/310` bit-exact | `cf63f4a` / `phase10-checkpoint` (`lab/realworld/v7_bench/evidence/phase10/`, `lab/realworld/search_bench/evidence/`) |
| EXP-010 | 2026-12-21 | kept | phase11 / prism-search-v2 / pvae-search / pix-cache / nullable-split / bwt-v6 / restic / holdout-v6 | Phase 11 (`MODE_PIX_CACHE=13`, 8-bit WAV bailout, zero-copy `tensor` 4w/8e decode + streaming RSS fix, `COL_NULLABLE=9`/`COL_SPLIT=10`, SQLite excluded from `numeric_vec`, coprime stride `127` skip-index, `bwt_cm` v6 `BLK_LZRC<=8 MiB`, `PVAE`-encrypted `.prism/search/`, flat-cached SWAR `PSFM`, `prism search` CLI, `restic 0.20.0` bench wiring, 53,940-row `hash_join` parity, sealed 50/50 **`5.251 GiB` `holdout-v6`**, cross-arch CI) | **Sealed `holdout-v6` (`234` files, `5.251 GiB`, 50/50 ML/non-ML, `22` cats, `103` providers, `2,206/2,206` `0` fail):** `v7:auto` vs `z3` **`-13.70%` (`p50=-0.14%`), `+51.8%` e, `+53.0%` d, `15/234` j** (`21/22` leave-one-cat-out!); ex-ML vs `lzfse:1` **all 3 axes (`-8.78%`, `3.19×e`, `+5.7%d`)**; **`v7:ultra` ex-audio `-0.83% < br:11` (first unseen!)**; Vault `--ultra -23.9%` vs `.git/` / **`-53.6%` vs `restic`**; Search `PSFM 3.62 ms`, `UnifiedFmIndex 4.18 ms (58.4× git grep)`. **Bug caught:** `pdfjs_issue19517.pdf` `153.6 s` `L8+` encode! CI `310/310` bit-exact (7th CPU gen `AMD EPYC 9V45`) | `ede8292` / `phase11-checkpoint` (`lab/realworld/v7_bench/evidence/phase11/`, `lab/realworld/search_bench/evidence/`) |
| EXP-011 | 2026-12-21 | kept | phase12 / bug008-fix / prism-search-v3 / hash-join-agg / sync-changed-at / pv7p-v2 / holdout-v7 | Phase 12 (`BUG-008` `4 MiB` period-2 fix `336.7×` faster, `FMT_FITS_BE=0x8C`, baseline 8-bit TIFF, `min_gain` Raw bypass, `PV7P\x02` lazy-segment Vault, `TableV2` streaming `hash_join_agg`, `VaultSearchSession::sync_changed_at`, sealed 51/49 **`5.258 GiB` `holdout-v7`**, cross-arch CI) | **Sealed `holdout-v7` (`233` files, `5.258 GiB`, `51.0%` ML / `49.0%` ex-ML, `22` cats, `113` providers, `2,155/2,155` `0` fail):** `v7:auto` vs `z3` **`-10.40%` (`p50=-1.30%`, eq `+47.72%*` / `-6.93%` ex-`raster_raw`), `+26.2%` e, `+54.9%` d, `154/233` sm, `25` j (`18` non-ML!)** (`21/22` leave-one-cat-out!); ex-ML **`-6.74%`, `-1.4%` d**; **`v7:l8` wins ALL 3 axes vs `br:11` (first unseen! `-4.73%` / `-0.13%` ex-audio, `3.46×`/`3.09×` e, `+22.9%`/`+30.8%` d)**; `v7:ultra` **`-6.78%` / `-2.49%` ex-audio**; Vault `PV7P\x02` `sel_restore 48.7 ms` (**`15.8×` `restic`**); Search `hash_join_agg` **`2.300 ms` (`1.78×` < `Parquet zstd`, `-30.44%`)**, `sync_changed_at` **`50 µs` med**; CI `310/310` bit-exact. **New bugs:** `BUG-009` (`piston_utc*.tga` `+6,064%`), `BUG-010` (`pydub_test-192khz-24bit.wav` `+33.91%`), `ghost_world-states.json` (`+52.76%` ultra) | `497a83d` / `phase12-checkpoint` (`lab/realworld/v7_bench/evidence/phase12/`, `lab/realworld/search_bench/evidence/`) |
| EXP-012 | 2026-12-21 | kept | living-weights / plw-v1 / metal-rex / prism-spec / beyond-exponents / blind-eval | Prism Living Weights (`PLW\x01` pure safe Rust `#![forbid(unsafe_code)]`, `REX-4`/`REX-3` Metal + Metal `4.10` NAX prefill, `PRISM-SPEC MXFP4-E1M7` & `BS8`, `Qwen2.5-7B` 7-stage lifecycle + `2K/8K/32K` long ctx + `IOReport` GPU energy, Beyond-Exponents mantissa/evolutionary audit, sealed 2-family blind eval) | **`Qwen2.5-7B-Instruct` (`15.23 GB`):** `PLW\x01 dense` `10.13 GB` (`5.7 MiB` RSS); `rex4_lex` **`40.33 tok/s` (`1.367×`)**, `12.48 GB` (`<12.5 GiB`, `0` diffs all incl. `M=128/2K`); **`PRISM-SPEC MXFP4-E1M7` `45.73 tok/s` (`1.563× [1.525, 1.618]` — exceeds `1.516×` full-read bound; source entropy unchanged), `code 1.866×`, `11.95 GiB` peak, `0` diffs**; beats `Binade R4` (`36.28`, `13.98 GB` pk) & `NF12` (`38.97`, `15.20 GB` pk, `NON_ID`); Gate 5 7B LoRA `11.06 GiB` S7 OS fp (`13.93 GB` S5 OS fp, `0` post-resume diffs). **Former blind (now dev):** `Phi-4-mini` `rex4_lex` **`74.88 tok/s` (`1.385×` geo, `BIT_ID` ALL)**; `TinyLlama-1.1B` `1.148×` / `SPEC 1.211×`. **Counterexamples:** `3.50–5.59×` 7B raw GPU-rail `mJ/t` (`3.29–7.51×` all models; whole-system `UNVERIFIED_UNPRIVILEGED`); `Phi-4-mini` `SPEC` `1.142×` (`prose 0.954×`); `lbf` greedy flip on `Phi-4-mini`. **Budget:** `28.553 / 100.000 GB` (`71.447 GB` left). | branch `living-weights` (`lab/living_weights/LIVING_WEIGHTS_REPORT.md`; see `2026-12-21` Erratum below) |

## EXP-012: Prism Living Weights — Lossless BF16 Execution, `PRISM-SPEC` (`MXFP4-E1M7`), Beyond-Exponents Audit & Sealed Blind Eval

- **Date (UTC):** 2026-12-21
- **Status:** verified on branch `living-weights` (off `main` `7449e62`, frozen tags `phase4-checkpoint`..`phase12-checkpoint` untouched; general-purpose compression/Vault/Drive/Search frozen per mandate).
- **Download Ceiling Ledger (`.living-weights-state/download_ledger.json`, outside Git):** `28,552,803,648 B` (`28.553 GB`) spent / `0 B` reserved / **`71,447,196,352 B` (`71.447 GB`) remaining** (`18.663 GB` dev `Qwen2.5-7B-Instruct` + `SmolLM2-1.7B-Instruct`; `9.890 GB` private sealed blind eval via 12 `--opaque` reservations; `0` retries; `0` over-ceiling bytes).
- **Core Deliverables:**
  - `crates/prism-lzx/src/v7/living.rs` + `tests/v7_living.rs` (`#![forbid(unsafe_code)]`, 0 external crates, `8/8` tests PASS, `PTN\x01` untouched): `PLW\x01` bounded-memory streaming container (`dense` `10.639 b/w` @ `5.7 MiB` RSS on 15.23 GB 7B; zero-copy `rex4` `12.052 b/w` @ `934 MB/s`; `rex3` `11.273 b/w` @ `690 MB/s`; ARM64 CRC32C `15–22 GB/s`; `100%` SHA-256 restore; `11/11` & `7/7` corruptions rejected).
  - `lab/living_weights/metal/`: `REX-4`/`REX-3` `ILV-512/128/64` exact-reduction `M=1` kernels (`L32_e4_fma` + `simd_shuffle_down(16,8,4,2,1)` + SWAR `0xF` escape scan), Metal `4.10` NAX `mpp::tensor_ops::matmul2d` zero-scratch prefill (`level-b-fused`: `9.2×` faster `M=14`, `5.9×` faster `M=128`), `0`-bit-diff `layer-exact`, Gate 4 `12.5 GiB` capacity audit, and `2K/8K/32K` long-context verification (`0` diffs, `-4.14 GB` OS savings at `32K`).
  - `lab/living_weights/prism_spec/`: **`MXFP4-E1M7`** (`exp = (S-4) + ((0x65544320u >> (q<<2)) & 0xF) + (b>>7)`, `12.74–13.01 b/w`), **`MXFP4-CS`** (`11.2585 b/w`), and **`BS8`** (`12.02–12.05 b/w`) zero-extra-memory self-speculative exact BF16 execution + 19-source prior-art audit.
  - `lab/living_weights/moonshot/`: Beyond-Exponents audit proving the `~10.5 b/w` single-model mantissa wall (matching analytical Gaussian/Laplace binade PDF slope), unseeded evolutionary discovery `em8_csr` + `em3_rc` (`10.5226 b/w` on 7B), 5 real cross-model fine-tune delta families (up to `-20.7%` vs solo), and Track D `Q4` (`-11.6%` to `-13.1%`) / `MXFP4 E8M0` (`-85%` to `-90%`) compression.
  - `lab/living_weights/rust_stream/gate5_qwen7b.py`: 7-stage lifecycle scaled to `Qwen2.5-7B-Instruct` with zero-scratch fused backward Metal kernel (`rex4_512_bwd_dx`, `0.67s/step`, `11.06 GiB` Stage 7 OS footprint, `3/3` crash truncations rejected, `0/152,064` post-resume logit diffs).
  - Full verified scorecards & decision record: [`lab/living_weights/LIVING_WEIGHTS_REPORT.md`](../lab/living_weights/LIVING_WEIGHTS_REPORT.md), [`phase3_final_scorecard.md`](../lab/living_weights/verifier/phase3_final_scorecard.md), [`blind_eval_scorecard.md`](../lab/living_weights/verifier/blind_eval_scorecard.md).
  - **2026-12-21 Audit Erratum (`@auditor`, `lab/living_weights/adaptive/verifier/reality_recheck.md`):** (1) Speculative decoding exceeds the `16 / H(W) = 1.516×` *per-token full-weight-read bandwidth bound* by amortizing full reads across verified tokens — it does **not** break Shannon's source-coding limit. (2) GPU-rail energy comparison mixes fixed scopes (`MXFP4-E1M7` raw is `739.8 mJ/t`, above-idle is `714.1 mJ/t`, vs raw `REX-4` `896.9 mJ/t` and raw `mlx_bf16` `211.5 mJ/t`; 7B raw range `3.50–5.59×`, all-model max `7.51×` on `Phi-4-mini rex3_lex`); **whole-system Joules/request is `UNVERIFIED_UNPRIVILEGED`** (`IOReport` freezes `DRAM0`/`CPU Energy`/`ANE0`; `AppleSmartBattery.PowerTelemetryData` refreshes only every `~60 s` whole-laptop). (3) `LIVING_WEIGHTS_REPORT.md` mixed decimal `GB` (`11.64–12.83 GB`) with binary `GiB` (`10.84–11.95 GiB`; `< 12.5 GiB = 13.42 GB`), paired Stage 5 `mx_peak` (`11,696 MB`) with Stage 7 OS footprint (`11,870.5 MB`; Stage 5 OS footprint was `13,929.8 MB`), and paired `1.385×` geomean beside `74.88/54.35 = 1.378×`. (4) `phase3_final_scorecard.md` cites paired `median_ratio` while `blind_eval_scorecard.md` cites paired `geomean_ratio`; `prism_spec_report.md` single-run `SmolLM2-1.7B bs8` (`158.73 tok/s`) did not replicate (`118.35 tok/s`, `1.152×` cached); `frontier_report.md` §2.1 heading corrected `3,087,892,502 → 3,087,907,296 B`. (5) `TinyLlama-1.1B` & `Phi-4-mini-instruct` are now **development evidence** (never unseen again); physical `16 GB` capacity is **UNVERIFIED**; `vLLM RFC #63626` (`2026-10-25`) predates `REX-4`'s core; `Binade` ships `binade/mlx/draft.py` (`16.57 b/w`, `18.21 GB` peak on `Qwen2.5-7B`, fails `M=1` Contract A/B). Frozen scorecards under `verifier/` and `evidence/` remain untouched as historical records.

## EXP-011: Phase 12 + Prism Search v3 Freeze, `BUG-008` Fix, Cross-Arch CI & Sealed 51/49 `5.258 GiB` `holdout-v7`

- **Date (UTC):** 2026-12-21
- **Status:** frozen & tagged (`phase12-checkpoint` → **`497a83dc0274843a4b0628bcd50a4070b47cb009`**, annotated tag object `dfb78230686d572c5828a51e610e58dd3ba21b2e`); cross-arch CI & one-shot sealed **`holdout-v7`** completed post-freeze with **`2,155/2,155` `roundtrip_ok=true` (`0` failures)**
- **Base SHA:** `f107868bccb711ee3fd0aa6ea61a342b7d04bbc6` (Phase 11 evidence archive)
- **Key Phase 12A Changes:**
  - `crates/prism-lzx/src/v7/`: fixed **`BUG-008`** (`4 MiB` period-2 `L8+` blowup in `bwt_cm` — `pdfjs_issue19517.pdf` **`153,302.5 → 455.3 ms`, `336.7×` faster!**), `FMT_FITS_BE=0x8C`, baseline 8-bit TIFF support, `min_gain` Raw literal-only bypass on compressed containers (`.tar.gz` `3.4–5.0×` faster decode), `ol_umbra.tif` / `ol_meteorite` / `pqjava` / `sunpy_go15.fits` improvements.
  - `crates/prism-vault/src/` & `crates/prism-search/src/`: `PV7P\x02` lazy-segment Vault solid packs (fixing `sel_restore` random-access outlier `96.0 → 48.7 ms`), streaming dictionary-ID `TableV2::hash_join_agg` (zero row materialization, `53,940`-row parity with materialized `hash_join` kept side-by-side), resident `VaultSearchSession::sync_changed_at` (caller-trusted `SnapshotId` + resident WAL).
- **Pre-Freeze Gate (`target/w-verifier`, toolchain `1.100.0`):** **`54/54` suites, `358` passed, `0` failed, `5` ignored, `0` real compiler warnings** (macOS `rust-objcopy` strip notice only) — incl. `prism-search` **`17/17`**, `prism-vault` **`12` suites / `83/83`**, `v7_adversarial.rs` **`7/7`** (`1.04 s`, incl. `BUG-008` `4 MiB` period-2 `< 2 s` at `L8/L9/L10`), `prism-cli` **`43/43`**, `v7_smoke.c` (`-Werror`), `c_smoke.c` (`12`, `0` fail), `prism_py.py`, `bindings/go` (`0.237 s`), `web/test_decoder.mjs` (`81/81`), `generate_showcase.py --verify-payloads` (`12/12` + golden SHA-256).
- **CI Runs (Project-Run GitHub Actions, distinct from independent third-party human replication):**
  - `Verify` [`50710971901`](https://github.com/robzilla1738/prism/actions/runs/50710971901): **PASS** (`arm64-codec` `2m33s`, `conformance` `8m39s`).
  - `bench_v7.yml` [`50712410950`](https://github.com/robzilla1738/prism/actions/runs/50712410950): **PASS** across `AMD EPYC 9V74` (`ubuntu-22.04`, `libzstd=1.4.8` `skipped_no_mt`, `4m39s`), `AMD EPYC 9V74` (`ubuntu-24.04`, `libzstd=1.5.5`, `5m13s`), and `ARM Neoverse-N2` (`ubuntu-24.04-arm`, `libzstd=1.5.5`, `5m01s`): **`310/310` strict `out_bytes` bit-exact (`0` mismatches, `0` bad roundtrips)**, **`276/276` CLI SHA-256 PASS**; `holdout_v1` `v7:auto` **`8,323,587 B` (`-9.54%` vs `z3`)**, `v7:ultra` **`6,722,904 B` (`-7.35%` vs `br:11`, `1/40` j)**, `v7:l10` **`6,689,770 B` (`-7.81%`, `1/40`)**, `v7:l8` `7,269,452 B` (`+0.18%`, `1/40`). *(Initial dispatch `50710971380` wedged `queued` with 0 jobs on GitHub Actions; re-dispatched as `50712410950`.)* Archived at [`phase12/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase12/cross_arch/README.md).
- **Phase 12B.1 Uncontended Dev & `h6_devretro` (reclassified `holdout-v6`, NEVER unseen; [`phase12/dev_val/scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/dev_val/scorecard.md)):**
  - `pdfjs_issue19517.pdf` (`BUG-008`): **`153,302.5 → 455.3 ms` (`336.7×`)**; `libsql_fuzzdata5.db` `5,932.0 → 3,461.5 ms`; 182-file dense `v7:ultra` **`178.6 s → 29.1 s` (`4.10×` < `br:11`)**, **`-1.29%` (`-1.38%` ex-audio)**, `d=392.9 → 460.7 MB/s`; `v7:l8` `d=1,008.8 MB/s`; `ol_umbra.tif` `d=59.8 → 454.6 MB/s (7.6×)`; `ol_meteorite_landings.csv` `-4.43% < br:11`; `sunpy_go15.fits` `-19.71% < z3`; `pqjava_nocolidx.parquet` `+2.30%` L3 / `-20.39%` L9. `h6` ALL `234` **`-13.70%` (`eq -5.43%`, `p50=-0.16%`), `e +59.5%`, `d +56.3%`, `j=16`, worst `+35.07%`**. *(Disclosed: `h6_gt4m` `ru_maxrss=7.989 GB`.)*
- **Phase 12B.2 Uncontended Vault & Drive vs `git gc` vs `restic 0.20.0` (`15` commits, `159.42 MiB` logical; [`phase12/vault/scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/vault/scorecard.md)):**
  - **`--ultra` (`PV7P\x02` lazy):** **`4,065,095 B` (`-19.3%` vs `.git/ 5,039,333`, `-26.9%` packs, `-52.6%` vs `restic 8,572,336`)**, **`sel_restore=48.7 ms`** (down from `96.0 ms`, **`15.8×` vs `restic`**), **`full-walk 1-file=51.7 ms`** (down from `93.3 ms`), RSS `93.4 MiB`.
  - **`--v7` / `--v7 PVAE`:** `4,926,037 B` (`-2.25%` vs `.git/`, `-42.5%` vs `restic`, `--changed/FullFsync=28.3 ms` = `2.42×` Git / `30.4×` `restic`, `10.15×` restore vs `tar+zstd -3`, RSS `38.8 MiB`) / `4,927,252 B` (`-2.22%`, **`+1,215 B` / `+0.025%` enc ovh**, `4.11×` inc / `23.9×` `--changed/FullFsync` vs `restic 159.2 MiB`; isolated `RESTIC_CACHE_DIR=438,552 B` separate).
  - 600-file cold CLI `--changed`: `FullFsync=16.90 ms`, `SyncData=15.83 ms` (`min 14.98`), `DeferredFlush=12.14 ms` (`min 11.39`, **non-durable until `flush=15.50 ms`**). **`PrismDrive` hot 256 KiB read:** median **`-2.9%`** (mean `-2.2%`).
- **Phase 12B.3 Uncontended Prism Search v3 ([`PRISM-SEARCH.md`](PRISM-SEARCH.md), [`scorecard_uncontended_p12b.md`](../lab/realworld/search_bench/evidence/scorecard_uncontended_p12b.md), load `[4.27, 4.87, 4.96]`):**
  - `PSFM\x01` v2 (`18.71 MB`): **`3,563,261 B` (`-13.51%` < `zstd:3`, `7.51×` < `SQLite FTS5`, `4.14%` pure ovh)**, `exact_rare 3.6472 ms` (`3.15×` `rg`), `wildcard 19.34 ms`, `regex 17.1026 ms`, `locate+snippets 19.0357 ms` (`8.31×`), `PSGS\x01` `0.327 ms`.
  - **`TableV2` (`hash_join_agg`, `53,940`-row parity):** **`294,201 B` (`-30.44%` < `Parquet zstd`), `build=16.06 ms` (`1.44×`), `all_queries=2.300 ms` (`1.78×` vs `PyArrow 4.092 ms`; join alone `0.303 ms`; `9.02×` vs `SQLite3 20.746 ms`)** — materialized `hash_join` (`6.506 ms`) retained side-by-side.
  - 15-commit Vault Search: `SidecarTrigram` `28.253 ms` (`8.44×` `git grep`); `UnifiedFmIndex` **`4.188 ms` (`57.0×` `git grep`, `436.1×` `checkout+rg`, `chunks_decompressed=0`, `bytes_decompressed=144 B`)**; `inc600` **`VaultSearchSession::sync_changed_at` `0.05 ms` med (`50 µs`, `min 0.039 ms`, `flush=4.203 ms`, compat `sync_changed 2.004 ms`)**. `PSDC\x01`: `9/9` SHA-256 + `5/5` markers.
- **One-Shot Sealed 51/49 `holdout-v7` (`233` unseen files, `5,645,211,122 B` = `5.258 GiB`, `51.0%` ML / `49.0%` ex-ML, `22` cats, `228` `source_group`s, `113` providers, `dup_urls=0`, `0` collisions vs 14 prior manifests + 12 local dirs, `2,155/2,155` `0` fail, load `3.09→3.47`; [`phase12/holdout_v7/scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md)):**
  - **Fast `v7:auto` vs `zstd:3` (`233`):** **`3,060,265,708` vs `3,415,663,645 B` (`-10.40%`, `-355.4 MB`, `p50=-1.30%`, `eq=+47.72%*` / `-6.93%` excl. `raster_raw`), `e=906.94/718.71 (+26.2%)`, `d=2,823.06/1,823.00 (+54.9%)`, `154/233` (`66.1%`) sm, `25` j (`7` ML + `18` non-ML)**. Excl. largest: `-8.62%`, `+6.6%` e, `+49.3%` d, `24` j. Wins **ALL 3 axes** excl. ANY of **`21/22` cats**.
  - **Ex-`ml_tensors` (`226`, `2.575 GiB`):** **`-6.74%` (`-61.3 MB`, `p50=-1.15%`, `147/226` sm, `18` j)**, `597.98/722.49 (-17.2%)` e, **`2,192.46/2,223.58 (-1.4%)` d**. vs `lzfse:1`: ALL `-11.77%` (`4.49×` e, `+75.4%` d, `63` j); ex-ML `-10.92%` (`3.02×` e, `-4.3%` d). vs `lz4:1`: `-26.56%` (`223/233` sm). `<= 4 MiB` vs `zlib:6`: `-4.88%`, `8.75×` e, `+44.1%` d, `48` j. `le4m` BW probe `36.3 GB/s` jitter disclosed; `gt4m` `ru_maxrss=7.609 GB`. CSPRNG `4 MiB`: `+18 B` @ `13,295.9 / 49,660.8 MB/s` (`71.27%` ST BW).
  - **Dense `<= 8 MiB` (`176`, `222.1 MB`, `BUG-008` absent, max single enc `5.78 s` vs `br:11 8.55 s`):** **`v7:l8` vs `br:11` — FIRST unseen holdout winning ALL 3 axes:** ALL **`-4.73%` (`65,562,462` vs `68,821,071`), `3.46×` e (`3.88/1.12`), `+22.9%` d (`862.12/701.65`), `45` sm, `19` j**; **ex-audio `-0.13%` (`59,570,120` vs `59,648,180`), `3.09×` e, `+30.8%` d (`992.71/758.79`), `34` sm, `12` j!** `v7:ultra` vs `br:11`: **`-6.78%` (`92/176` sm, `p50=-0.29%`, `17` j), `3.17×` e**, `d=304.35 (-56.6%)`; ex-audio `-2.49%` (`81/165` sm). `v7:l10`: `-7.17%` / `-2.94%` ex-audio. `v7:ultra` vs `zstd:22`: `-10.17%` (`143/176` sm) / `-4.75%` ex-audio.
- **Honest Rating:** **`Level 1 — Competitive`** (`holdout-v7` now retired from unseen claims → `dev-retrospective` before Phase 13 tuning!).
- **Phase 13 Backlog & Restart Instructions (`git checkout phase12-checkpoint` / `497a83d`):**
  1. **BUG-009 (`raster_v2.rs`):** fix `piston_utc{32,24,16}.tga` (`+6,063.9%` / `+4,634.3%` / `+1,994.2%` vs `z3`; `v7:ultra +8,249.5%` vs `br:11`).
  2. **BUG-010 (`audio.rs`):** fix `pydub_test-192khz-24bit.wav` (`4,541,718` vs `z3 3,391,602 B`, `+33.91%`, `+1,150,116 B`).
  3. **`ghost_world-states.json`:** `v7:ultra 452,621` vs `br:11 296,302 B` (`+52.76%`).
  4. **Close ex-ML speed gap (`-17.2%` e, `-1.4%` d)** (`bin_arm64`/`bin_x86_64`, `tables_csv_tsv`, `financial_ts`, `<= 4 MiB`), lift `v7:ultra` ST dec (`304.4 < 701.7 MB/s`), cut `gt4m` `ru_maxrss` (`7.609 GB`), fix `bin_wasm` (`+0.80%`) & `prose` (`+0.68%`), then seal **`holdout-v8`** before evaluating Phase 13.

## EXP-010: Phase 11 + Prism Search v2 Freeze, `restic 0.20.0`, Cross-Arch CI & Sealed 50/50 `5.251 GiB` `holdout-v6`

- **Date (UTC):** 2026-12-21
- **Status:** frozen & tagged (`phase11-checkpoint` → **`ede8292afe00640a0d5d41f3f89a7da794f53b1f`**, annotated tag object `2bbf7f489c7b5d670dbc290322313aecae50840b`); cross-arch CI & one-shot sealed **`holdout-v6`** completed post-freeze with **`2,206/2,206` `roundtrip_ok=true` (`0` failures)**
- **Base SHA:** `bd352e5f4a6fa9c317bf208b9433c7ae627e75c9` (Phase 10 evidence archive)
- **Key Phase 11A Changes:**
  - `crates/prism-lzx/src/v7/`: `audio.rs` (`bytes_per_sample >= 2` 8-bit WAV bailout), `raster_v2.rs` (`MODE_BMP_IDX=12` `4×` residual guard + `MODE_PIX_CACHE=13`), `tensor.rs` (zero-copy `decode_plane_view` + 4-wide/8-elem decode), `records.rs` (non-nested `COL_NULLABLE=9` / `COL_SPLIT=10` + `i64::MIN` + single-pass `try_match_schema_at`), `numeric_vec.rs` (excludes `SQLite format 3\0`), `match_finder.rs` (coprime stride `127` incompressible skip-index), `router.rs` + `frame.rs` (zero-copy `emit_standalone`, `L9+` `TableV2` vs `bwt_cm` compete, skip-reserve), `bwt_cm.rs` (pure-content NUL-padded `probe`, local-register `lzrc_decode`, `VERSION_V5=5` / `VERSION=6` `BLK_LZRC <= 8 MiB`).
  - `crates/prism-vault/src/` & `crates/prism-search/src/`: iterative `load_manifest_any_depth` + `apply_pvm3_deltas_in_place`, zero-clone `drive.rs` hot read, `PVAE`-encrypted VaultSearch (`PS-VSI-V1\0`, `PVSE\x01\0\0\0` `PS-VSL-V1\0 || wal_seq_le`, `fm_chunks.psfs` `PS-FM-V1\0 || chunk_sha256`), resident `VaultSearchSession::sync_changed`, flat-cached SWAR `fm_index.rs` + multi-anchor `Nfa` + 8-way ILP `decompress_all` (0 wire delta).
  - `crates/prism-cli/`: wired **`prism search`** (`search_cmd.rs`, `#![forbid(unsafe_code)]`, `+1` local workspace edge in `Cargo.lock`, zero external crates).
- **Pre-Freeze Gate (`target/w-verifier`, toolchain `1.100.0`):** **`54/54` suites, `352` passed, `0` failed, `5` ignored, `0` real compiler warnings** (macOS `rust-objcopy` strip notice only) — incl. `prism-search` **`16/16`**, `prism-vault` **`12` suites / `82/82`**, `v7_adversarial.rs` **`6/6`**, `prism-cli` **`14/14`**, `v7_smoke.c` (`-Werror`), `c_smoke.c` (`12` entries, `0` fail), `prism_py.py`, `bindings/go`, `web/test_decoder.mjs` (`81/81`), `generate_showcase.py --verify-payloads` (`12/12` + golden SHA-256), `prism search` CLI smoke incl. `PVAE` `index.pvsi` (`plaintext_leak=False`, `bad_key=1`, `missing_key=1`, `usage=2`).
- **CI Runs (Project-Run GitHub Actions, distinct from independent third-party human replication):**
  - `Verify` [`50704244084`](https://github.com/robzilla1738/prism/actions/runs/50704244084): **PASS** (`arm64-codec` `2m32s`, `conformance` `7m27s`).
  - `bench_v7.yml` [`50704244020`](https://github.com/robzilla1738/prism/actions/runs/50704244020): **PASS** across `AMD EPYC 9V45` (`ubuntu-22.04`, `libzstd 1.4.8` `skipped_no_mt`, **7th cumulative CPU gen!**), `Intel Xeon 6975P-C` (`ubuntu-24.04`, `libzstd 1.5.5`), and `ARM Neoverse-N2` (`ubuntu-24.04-arm64`, `libzstd 1.5.5`): **`310/310` strict `out_bytes` bit-exact (`0` mismatches, `0` bad roundtrips)**, **`276/276` CLI SHA-256 PASS**; `holdout_v1_fast_t1` **`8,323,587 B` (`-9.54%` vs `zstd:3`, `-10,475 B` vs P10)**; `holdout_v1_ultra` `v7:ultra` **`6,721,431 B` (`-7.37%` vs `br:11`, `-217,738 B` vs P10!)**, `v7:l10` **`6,688,376 B` (`-7.83%`)**, `v7:l8` `7,267,552 B` (`+0.15%`). Archived at [`phase11/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase11/cross_arch/README.md).
- **Phase 11B.1 Uncontended Dev & `h5_devretro` (reclassified `holdout-v5`, NEVER unseen; [`phase11/dev_val/scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/dev_val/scorecard.md)):**
  - `dev_all57`: `-13.56%` (`j=21→23`). `h5_devretro` ALL `230` (`v7:auto` vs `z3`): **wins ALL 3 axes (`-9.51%`, `980.85` vs `838.43` `+17.0%` e, `2,833.17` vs `1,930.65` `+46.7%` d, `sm=116`, `j=18`, `p50=-0.03%`, worst `+33.78%`)**; `ml_tensors` `7/8` j (`hf_mxbai` standalone RSS **`2.586 GB`**, down from P10 `6.02 GB`); `v7:ultra` **`-2.66%` (`-1.42%` ex-audio)** vs `br:11`! *(Disclosed: transient `br:11` dec `251.10 MB/s` anomaly inside `1r+0w` run; A/B confirmed normal `319.2/317.5 MB/s`.)*
- **Phase 11B.2 Uncontended Vault & Drive vs `git gc` vs `restic 0.20.0` (`15` commits, `134,371,664 B` / `128.15 MiB` logical; [`phase11/vault/scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/vault/scorecard.md)):**
  - **`--ultra`:** **`3,369,127 B` (`-23.9%` vs `.git/ 4,427,503`, `-31.1%` packs, `-53.6%` vs `restic 7,267,078`)**, `--changed/FullFsync=36.4 ms` (`2.17×` vs Git `79.0 ms`).
  - **`--v7` / `--v7 PVAE`:** `4,315,754 B` (`-2.52%` vs `.git/`, `-40.6%` vs `restic`, `35.8 MiB` RSS) / `4,317,196 B` (`-2.49%`, **`+1,442 B` / `+0.033%` enc ovh**, `3.74×` inc / `24.5×` `--changed/FullFsync` / `15.5×` sel restore vs `restic 0.20.0` `150.4 MiB` RSS; isolated `RESTIC_CACHE_DIR=407,749 B` reported separately).
  - 600-file latency: cold CLI `--changed` **`16.84 ms` `FullFsync` / `13.56 ms` `DeferredFlush` (`< 15 ms`, non-durable until `flush=17.53 ms`)**, in-proc `full_walk` `13.02 / 7.51 ms`, warm `VaultSession` `8.07 / 3.36 ms` (`min 2.12`). **`PrismDrive` zero-clone hot 256 KiB read:** median **`+4.4%`** (`+3.7% / +9.6% / +4.4%`).
- **Phase 11B.3 Uncontended Prism Search v2 ([`PRISM-SEARCH.md`](PRISM-SEARCH.md), [`scorecard_uncontended_p11b.md`](../lab/realworld/search_bench/evidence/scorecard_uncontended_p11b.md), load `3.81→3.90`):**
  - `PSFM\x01` v2 (`18.71 MB`): **`3,563,261 B` (`-13.51%` < `zstd:3`, `7.51×` < `SQLite FTS5`, pure index ovh `4.14%`)**, `exact_rare` **`3.62 ms` (`3.25×` vs `rg`)**, `wildcard` **`19.33 ms` (`5.51×`)**, `regex` **`17.07 ms` (`5.51×`)**, `locate+snippets` **`19.14 ms` (`8.26×`)**, `PSGS\x01` `0.329 ms`.
  - `TableV2` (`53,940` rows, ALL 3 engines **`join_rows=53,940` exact parity**): **`294,201 B` (`-30.44%` < Parquet `zstd`, `12.88×` < SQLite3)**, `6.692 ms` (`3.12×` vs SQLite3; `TableV2` materializes rows, PyArrow keeps Arrow buffers, SQLite aggregates `GROUP BY`).
  - 15-commit Vault Search (`51.89 MB` logical, `44/44` exact): `SidecarTrigram` **`27.08 ms` (`9.0×` vs `git grep`)**; `UnifiedFmIndex` **`4.18 ms` (`58.4×` vs `git grep`, `436.2×` vs `git checkout+rg`, `chunks_decompressed=0`, `bytes_decompressed=144 B`)**; `inc600` **`VaultSearchSession::sync_changed` `2.204 ms` med (`min 1.640 ms`, `flush=3.315 ms`)**. `PSDC\x01`: `9/9` SHA-256 + `5/5` markers.
- **One-Shot Sealed 50/50 `holdout-v6` (`234` unseen files, `5,638,452,953 B` = `5.251 GiB`, `50.1%` ML / `49.9%` ex-ML, `22` cats, `203` `source_group`s, `103` fresh providers, `dup_urls=0`, `0` collisions across 12 prior manifests, `2,206/2,206` `0` fail, load `3.13→3.55`; [`phase11/holdout_v6/scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md)):**
  - **Fast `v7:auto` vs `zstd:3` (`234`):** **`2,526,669,589` vs `2,927,764,824 B` (`-13.70%`, `-401.1 MB`, eq `-4.94%`, `p50=-0.14%`), enc `840.35 > 553.75` (`+51.8%`), dec `2,755.42 > 1,800.69` (`+53.0%`), `132/234` sm, `15/234` j (`6` ML + `9` non-ML)**, worst `+65.68%` (`pqjava_nocolidx.parquet`). Wins **ALL 3 axes** excl. largest (`-11.46%`, `+27.2%` e, `+45.0%` d) and excl. ANY of **`21/22` cats**.
  - **Ex-`ml_tensors` (`228`, `2.620 GiB`):** **`-5.73%` (eq `-4.57%`, `p50=-0.11%`, `sm=126`, `j=9`)**, `616.63 < 731.06` e (`-15.7%`), `2,231.08 < 2,306.70` d (`-3.3%`). **vs `lzfse:1`:** ALL **`-14.76%` (`5.02×` e, `+69.8%` d, `57` j)**; **ex-ML wins ALL 3 axes (`-8.78%`, `3.19×` e, `+5.7%` d, `51` j)!** `<= 4 MiB` vs `zlib:6`: `-5.80%`, `6.51×` e, `-9.6%` d, `38` j. `gt4m` `ru_maxrss`: **`5.124 GB`**.
  - **Dense `<= 8 MiB` (`182`, `131.9 MB`, `br:11` dec normal `496.05 MB/s`):** **`v7:ultra` `-0.77%` ALL / `-0.83%` ex-audio (FIRST unseen holdout beating `br:11` ex-audio!)**, `-2.69%` vs `z22`, `d=392.92 (-20.8%)`; **`v7:l10` `-1.24%` ALL / `-1.32%` ex-audio**, `-3.15%` vs `z22`; `v7:l8` `+0.23%`, **`d=971.65 > 496.05` (`+95.9%`)**.
  - **CSPRNG `4 MiB`:** `v7:auto` `+18 B` @ `14.18 / 48.98 GB/s` (`78.6%` ST BW).
- **Honest Rating:** **`Level 1 — Competitive`** (`holdout-v6` now retired from unseen claims → `dev-retrospective` before Phase 12 tuning!).
- **Critical Phase 12 Bug & Targets Exposed by Unseen `holdout-v6`:**
  1. **URGENT `L8+` encode blowup:** **`pdfjs_issue19517.pdf` (`6.26 MiB`)** took **`153,302.5 ms` (`v7:l8`), `153,608.5 ms` (`v7:ultra`, `86.0%` of the entire `178.6 s` suite!), `153,340.4 ms` (`v7:l10`)** — all emitting identical `2,915,498 B` — vs `1.439 ms` (`v7:auto`) and `1,916.3 ms` (`br:11`). Also inspect `libsql_fuzzdata5.db` (`l8=5,932 ms`) & `ol_ufo_sighting.csv` (`u=1,704 ms`).
  2. Ex-ML `zstd:3` speed gap (`-15.7%` e / `-3.3%` d), `<= 4 MiB` speed (`-44.6%` e / `-52.9%` d), `bin_wasm` (`0/4` sm, `+1.66%`), `raster_raw` (`ol_ch_bw.tif +51 KB`, `ol_de_bw.tif +10.5%`), `sunpy_go15.fits` (`+38 KB / +22.25%`), `pqjava_nocolidx.parquet` (`+65.68%`), `v7:ultra` ST dec (`-20.8%`), `gt4m` `ru_maxrss` (`5.124 GB`), fresh sealed **`holdout-v7`**.

## EXP-009: Phase 10 Freeze, Prism Search, Vault `DeferredFlush`, Cross-Arch CI & Sealed `5.363 GiB` `holdout-v5`

- **Date (UTC):** 2026-12-20
- **Status:** frozen & tagged (`phase10-checkpoint` → **`cf63f4a2230190a03e6f65ac9cc511fd78bee1a9`**, annotated tag object `142df1224ba688c05f50be9936f4d35d6921b8ea`); cross-arch CI & one-shot sealed **`holdout-v5`** completed post-freeze with **`2,067/2,067` `roundtrip_ok=true` (`0` failures)**
- **Base SHA:** `eff465108b946a35e0ce065165d552115f86a24a` (Phase 9 evidence archive)
- **Pre-Freeze Gate (`target/w-verifier`, toolchain `1.100.0`):** **`54/54` suites, `345` passed, `0` failed, `5` ignored, `0` real compiler warnings** (macOS `rust-objcopy` strip notice only) — incl. `prism-search` **`13/13`**, `prism-vault` **`82/82`**, expanded `v7_adversarial.rs` (**`5/5`**, `1.06s`, 50k fuzz covering `SPLIT3`/`huff1`/`CHUNK_ZERO_STRIP`/`MODE_BMP_IDX`/`bcj::inverse_in_place`); `v7_smoke.c` (`-Werror`), `c_smoke.c` (`12` entries, `0` fail), `prism_py.py`, `bindings/go`, `web/test_decoder.mjs` (`81/81`), `generate_showcase.py --verify-payloads` (`12/12` + golden SHA-256) all PASS.
- **CI Runs (Project-Run GitHub Actions, distinct from independent third-party human replication):**
  - `Verify` [`50697467966`](https://github.com/robzilla1738/prism/actions/runs/50697467966): **PASS** (`arm64-codec` `2m46s`, `conformance` `7m20s`).
  - `bench_v7.yml` [`50697467895`](https://github.com/robzilla1738/prism/actions/runs/50697467895): **PASS** across **3 distinct CPU generations** (`ubuntu-22.04` `AMD EPYC 7763` / `libzstd 1.4.8` `skipped_no_mt`, `ubuntu-24.04` `AMD EPYC 9V74` / `libzstd 1.5.5`, `ubuntu-24.04-arm64` `ARM Neoverse-V3` / `libzstd 1.5.5`): **`310/310` `v7:*` bit-exact (`0` mismatches)**, **`276/276` CLI SHA-256 PASS**; `tables_ctrl` `40,148 B (98.11×)` (`3/6` j all 3), `nontable` `2,924,131 B` (`8/8` s all 3, `2/8` j V3), `holdout-v1` `8,334,062 B` *(honest note: `+63,245 B` / `+0.76%` vs P9 `8,270,817 B`, `4/40` j V3 ST & `-T4`)*, `v7:ultra` **`6,939,169 B (-4.37% vs br:11, 17/40 s+e, -9.28% to -9.60% vs z22)`**, `v7:l8` `7,267,552 B (+0.15%, 426 MB/s dec V3)`, `v7:l10` **`6,913,061 B (-4.73%)`**. Archived at [`phase10/cross_arch/README.md`](../lab/realworld/v7_bench/evidence/phase10/cross_arch/README.md).
- **Phase 10B.1 Uncontended Dev & `h4_devretro` (reclassified `holdout-v4`, NEVER unseen; [`phase10/dev_val/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/dev_val/scorecard.md)):**
  - `silesia.raw` ST `64,237,301 B (-2.85%) @ 499.57/2,466.93`; `-T8 --mt-dec` `66,032,534 B (-0.27% < z3) @ 2,741.13/6,320.42 MB/s (3.34× dec)`.
  - `h4_devretro` fixed targets: `difft_x64_archive.tar.gz` `-636 KB` (`+0.36%`), `hog_L1.npy` `-6.51%` vs `z3` (`j`), `hog_L2-Hys.npy` `-2.81%` (`j`), `oiio_g08*.bmp` `-31%` to `-49%`, `pillow_16_bit_binary.pgm` `-9.20%`, `v7:ultra` ex-audio `+0.30% → -1.43%` (`190 → 241.5 MB/s` dec), `v7:l8` `+1.92% → +0.37%` (`713.75 MB/s` dec).
- **Phase 10B.2 Uncontended Vault & Drive (`15` commits, `106,197,647 B` logical; [`phase10/vault/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/vault/scorecard.md)):**
  - **All 3 modern modes beat total `.git/` (`3,668,749 B`):** `--ultra` **`2,975,613 B (-18.9% vs .git/, -26.1% vs packs, 32.6 ms --changed = 2.55× vs Git)`**; `--v7` `3,649,763 B (-0.52%)`; `--v7 PVAE` `3,651,255 B (-0.48%, +0.041% / +1,492 B)`.
  - 600-file latency: in-proc `full_walk` `12.74 ms`, warm `VaultSession` `FullFsync` `7.92 ms` / `SyncData` `7.54 ms` / `DeferredFlush` `3.73 ms` med (`min 1.34 ms`; **non-durable until `flush()`**); cold CLI `--changed` `20.12 ms` (`min 15.74`) / `15.89 ms` deferred + `21.68 ms` `flush`. `PrismDrive` hot 256 KiB read: median **`+5.6%`** (`+3.7%` mean).
- **Phase 10B.3 Uncontended Prism Search ([`PRISM-SEARCH.md`](PRISM-SEARCH.md), [`scorecard_uncontended_p10b.md`](../lab/realworld/search_bench/evidence/scorecard_uncontended_p10b.md), load `4.65→4.40`):**
  - `PSFM\x01` (`18.71 MB`): **`3,400,141 B (-17.47% < zstd:3, 7.87× < SQLite FTS5, 4.35% pure index ovh)`**, `exact_rare` **`4.82 ms (2.09× vs rg, 2.49× vs v7:l3 scan)`** (`bytes_decompressed=14` doc B, `bwt_chunks_decoded=69`, `bytes_read=764,133`), `PSGS\x01` `0.319 ms` (`0.195%` expanded).
  - `TableV2` (`seaborn_diamonds.csv`, 53,940 rows): **`294,201 B (-30.44% < Parquet zstd)`**, **`1.869 ms` vs `PyArrow 2.090 ms`** (`join_rows=0` caveat: `dim_csv` below `table_v2` threshold).
  - 15-commit Vault Search (`51.89 MB` logical, `44/44` exact): `SidecarTrigram` **`27.61 ms` (`8.7×` vs `git grep`)**; `UnifiedFmIndex` **`7.75 ms` (`31.0×` vs `git grep`, `239.6×` vs `git checkout+rg`, `chunks_decompressed=0`, `bytes_decompressed=144 B`)**. `PSDC\x01`: `9/9` SHA-256 + `5/5` markers.
  - Disclosures: `.prism/search/` sidecars are currently plaintext/unencrypted; `count()` mini-block decodes always reported separately; `LocalRetriever` `Hybrid` uses hashed char-3gram `i8` sketches (non-neural).
- **One-Shot Sealed `holdout-v5` (`230` unseen files, `5,758,324,690 B` = `5.363 GiB`, `22` cats, `2.197 GiB` ex-ML, `201` `source_group`s, `95` providers, `0` collisions vs 11 prior manifests, `2,067/2,067` `0` fail, glass-quiet `{2.97 4.27 5.97} → {3.04 3.53 4.80}`; [`phase10/holdout_v5/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md)):**
  - *Intra-split note (verbatim):* 4 `incompressible` `.tar.gz` archives share URLs with their extracted `bin_x86_64` members (`0` cross-split leakage).
  - **Fast `v7:auto` vs `zstd:3` (`230`):** **`3,491,407,726` vs `3,845,859,941 B` (`-9.22%`, eq `-5.33%`), enc `893.79 > 847.93` (`+5.4%`)**, dec `1,872.75 < 1,933.42` (`-3.1%`), `105` sm, **`14/230` j (`8/14` non-ML)**, `p10/50/90/w = -13.30%/+0.09%/+4.57%/+294.47%`. **Excl. largest (`hf_mxbai`) wins ALL 3 axes (`-9.55%`, `875.44 > 811.19`, `1,999.50 > 1,957.60`, `14` j).** Ex-`ml_tensors` (`222`, `2.197 GiB`): **`-3.36%` (eq `-5.06%`), `97` sm, `8` j**, `619.77 < 795.18` enc, `2,175.78 < 2,673.31` dec. `ml_tensors` (`8`): **`8/8` sm, `6/8` j, `-11.04%` (`-323.9 MB`)**. Peak RSS `fast_gt4m`: **`6.016 GB`** (`670 MB` `hf_mxbai`).
  - **vs `lzfse:1`:** **`-10.33%` (eq `-7.37%`, `p50=-0.70%`), `4.03×` enc, `+24.9%` dec, `50/230` j**. `<= 4 MiB` vs `zlib:6`: `-6.70%`, `6.02×` enc, `1,114.6 > 1,107.0` dec, `29` j.
  - **Dense `<= 8 MiB` (`166`, `202.7 MB`, `19` cats):** `v7:l8` **`686.64 > 509.53 MB/s` dec (`+34.8%`)**, `3.38×` enc, `+1.03%` (`10` j); `v7:ultra` **`-1.26%`** (eq `+0.34%`, ex-audio `+0.16%`, **`14` j / `9` non-audio**, `3.48/262.37`); **`v7:l10` `-1.51%` (eq `-0.03%`, ex-audio `-0.13%` WIN, `56` sm, `14` j)**; vs `zstd:22`: `v7:ultra -7.36% (115 sm)`, `v7:l10 -7.60% (116 sm)`.
  - **CSPRNG `4 MiB`:** `v7:auto` `+18 B` @ `22.6 GB/s` enc, `49.1 GB/s` dec (`74.9%` ST BW).
- **Honest Rating:** **`Level 1 — Competitive`** (`holdout-v5` now retired from unseen claims; Phase 11 requires fresh **`holdout-v6`**).
- **Phase 11 Targets Revealed by `holdout-v5`:** `foundry_v111_linux_amd64.tar.gz` **`+5.68 MB` (`+4.42%`)** + `orc_test_seek.orc` (`+64K`/`+98K` raw bailout), `orc_date2038.jsonl` **`+419 KB` (`+225%`)** + `orc_nulls_snappy.jsonl` (`+66K`, >256 KiB window), wire `tensor::compress_stream` into `router.rs` (`6.02 GB` RSS on `670 MB`), wide CSVs (`oa_runways.csv +207 KB`), `raylib_{coin,weird,boom}.wav` (`+176–294%`), `pb_auxiliary.db` (`+180%`), `foundry_forge_x86_64` (`+567 KB`), `excl. ml_tensors` L3 speed (`620/2,176` vs `795/2,673`), AEAD-encrypted `.prism/search/` sidecars, `restic` bench wiring, and larger `dim_csv` join parity fixture.

## EXP-008: Phase 9 Freeze, Cross-Arch CI, Vault `PVAE` & Sealed `4.187 GiB` `holdout-v4`

- **Date (UTC):** 2026-12-20
- **Status:** frozen & tagged (`phase9-checkpoint` → **`892844768f38d2ac1ea0ce59e9da480772d8c278`**, annotated tag object `1c2bd7b907f5bb9cc767c9619441ea516a7c9cfd`); cross-arch CI & one-shot sealed **`holdout-v4`** completed post-freeze with **`2,267/2,267` `roundtrip_ok=true` (`0` failures)**
- **Base SHA:** `a42bc4b95440d18a7915b6e8dbf91ddfb5fed8db` (Phase 8 evidence archive)
- **Pre-Freeze Gate (`target/w-verifier`, incl. `#320` `router.rs` `user_level` fix):** **`50/50` suites, `329` passed, `0` failed, `5` ignored, `0` real compiler warnings**; `v7_smoke.c`, `c_smoke.c`, `prism_py.py`, `bindings/go`, `web/test_decoder.mjs` (`81/81`), `generate_showcase.py --verify-payloads` (`12/12` + golden SHA-256) all PASS.
- **CI Runs (Project-Run GitHub Actions, distinct from independent third-party human replication):**
  - `Verify`: [`50691461845`](https://github.com/robzilla1738/prism/actions/runs/50691461845) — **PASS** (`arm64-codec` `2m52s`, `conformance` `8m16s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50691468399`](https://github.com/robzilla1738/prism/actions/runs/50691468399) — **PASS** (`ubuntu-22.04` `5m11s`, `ubuntu-24.04` `4m48s`, `ubuntu-24.04-arm64` `4m31s`)
- **Breakthrough Rating (`docs/BREAKTHROUGHS.md`):** **Level 1 — Competitive** (approaching Level 2, NOT yet claimed unconditionally vs `zstd:3`; see honest rationale below)

### Phase 9B.1 Dev & Reclassified `holdout-v3` (`dev-retrospective`, `evidence/phase9/dev_val/scorecard.md`)
- **`silesia.raw` (211.9 MB):** ST `64,237,410 B` (`-2.85%` vs `z3 66,123,601`), `499.45 / 2,466.52 MB/s` vs `z3 535.69 / 1,952.78`. `-T8 --mt-dec`: **`66,032,635 B` (`-0.27% < z3`) @ `2,750.25 / 6,776.85 MB/s` (`3.50×` dec vs `z3`)**.
- **Dev 57 / RW 47 (`v7:auto` vs `z3`):** `all57` `-13.56%` (`52` sm, `21` j, `549.46/2,287.59`); `rw47` `-7.26%` (`43` sm, `17` j).
- **`h3_devretro` (`207/207`, `dev-retrospective`, pre-`#320`):** `v7:auto` vs `z3` **`-9.00%`, `770.19 > 656.72` enc, `2,093.31 > 1,808.18` dec, `26/207` j** (worst % `+346.14% → +46.43%`); `v7:ultra` vs `br:11` **`-5.01%` (`-3.27%` ex-audio, `68` sm, `21` j)**; `v7:l8` dec regressed `780.92 → 398.88 MB/s` due to `opts.level >= 9` bug, **fixed in `#320` prior to `phase9-checkpoint` tag**.

### Phase 9B.2 Vault `PVAE` & Latency Matrix (`evidence/phase9/vault/scorecard.md`, `15/15` verified)
- **15 commits (`dd12725 .. a42bc4b`, `83,762,645 B` logical, `ALL` metadata charged):** `prism vault --ultra (PVM3+WAL)` **`2,488,551 B` (`-16.5%` vs total `.git/` `2,982,003 B`, `-24.8%` vs git packs)**; `--v7 (PVAE encrypted)` **`3,005,335 B` (`+1,413 B` = `+0.047%` vs unencrypted `--v7` `3,003,922 B`)**, `restore = 353.8 ms` (`9.2×` vs `tar+zstd -3`).
- **600-file uncontended latency matrix:** in-process `full_walk` **`14.24 ms` (`FullFsync`) / `14.62 ms` (`SyncData`)** (`< 15 ms`!); warm `VaultSession::snapshot_changed` **`9.12 ms` (`min 6.22 ms`, `FullFsync`) / `7.67 ms` (`min 5.63 ms`, `SyncData`)** (macOS `File::sync_data()` still invokes `F_FULLFSYNC` `~4.04 ms`); cold CLI `--changed` **`17.09 ms` (`min 15.73 ms`, `FullFsync`)**. `PrismDrive` hot 256 KiB read: median **`+1.8%`** overhead (`< 5%` target).

### Sealed One-Shot `holdout-v4` (`evidence/phase9/holdout_v4/scorecard.md`, `8928447`, `2,267/2,267` `0` fail)
- **Anti-leakage & host caveat:** First-ever Prism access (`227` unseen files, `4,496,165,914 B` = `4.187 GiB`, `22` categories, `208` `source_group`s, `81` providers, `0` collisions vs all 6 prior manifests + 9 local dirs). Compiled strictly from `git archive phase9-checkpoint`. M5 Max, `active_rustc_cargo: 0`, ST BW `64.7–67.9 GB/s`, **`load_after` caveat:** `{ 6.57 7.03 5.76 } → { 28.01 13.35 8.44 }` (raw timings kept unmodified). Peak RSS `fast_gt4m`: **`8.472 GB`** (`7.89 GiB` on `988 MB` `hf_qwen25_05b.safetensors`).
- **Fast `v7:auto` (`227/227`):**
  - vs `zstd:3`: **`2,590,088,183` vs `2,953,305,992 B` (`-12.30%`, eq `-4.92%`), enc `1,042.45 > 733.97 MB/s` (`+42.0%`), dec `2,029.34 > 1,748.50 MB/s` (`+16.1%`)**, `96/227` sm, `15` s+e, `43` s+d, **`12/227` strict joint** (`9` `ml_tensors`, `2` `audio_pcm`, `1` `raster_raw`); `p10/p50/p90/worst = -9.92% / +0.26% / +11.06% / +167.43%`.
  - Ex-largest (`hf_qwen25_05b`): **`-11.57%`, `967.63 > 658.97` enc, `2,111.75 > 1,771.98` dec, `11` j**. **Ex-`ml_tensors` (`217`):** `-2.69%` (eq `-4.48%`), **`668.79 < 818.52` enc, `2,347.29 < 2,728.04` dec**, `86` sm, **`3` j**. Ex-any-cat stays `-2.69%` to `-12.94%` (eq `-3.49%` to `-5.42%`).
  - `ml_tensors` (`10/10` sm, **`9/10` j**, `-14.03%`, `-351.1 MB`, `1,398.9/1,911.3` vs `700.9/1,502.5`): `hf_qwen25_05b` (`-14.37%` j), `hf_roberta_base` (`-27.77%` j), `hf_e5_small_v2` (`-27.93%` j), `bert/flan-t5/vit/swin/resnet50/snowflake-arctic-xs` all j (`hf_gte_small` `-7.47%` only miss).
  - vs `lzfse:1`: **`-13.33%` (eq `-7.65%`), `5.63×` enc, `1.64×` dec, `47/227` j**. `<= 4 MiB` vs `zlib:6`: `-3.17%`, `7.97×` enc, `27` j.
- **Dense `<= 8 MiB` (`194/194`, `85,098,872 B`, `20` cats, `#320` fix verified!):**
  - **`v7:l8` vs `br:11`:** **`669.50 > 456.54 MB/s` dec (`+46.6%`), `2.86 > 0.85` enc (`3.36×`)**, `+1.92%` size (eq `+4.82%`, `20` sm, `12` j; ex-audio `+2.97%`).
  - **`v7:ultra` vs `br:11`:** **`-0.53%`** (eq `+0.06%`, `50` sm, `12` j, `2.61 / 190.28` vs `0.85 / 456.54`; **ex-`audio_pcm`: `+0.30%` / `+0.56%` eq**). **`v7:l10`:** `-0.65%` (eq `-0.52%`, ex-audio `+0.17%` / `-0.06%` eq). vs `zstd:22`: `v7:ultra` **`-5.34%` (`107/194` sm)**.
  - Unseen dense category wins: `multilingual_utf8 -5.69% (19/20)`, `bin_wasm -3.60% (5/6)`, `web_json -7.02%`, `scientific_med_ind -6.94%`, `geojson_gis -2.94%`.
- **Strongest Counterexamples / Regressions (Preserved Verbatim):** `incompressible/difft_x64_archive.tar.gz` **`+670,208 B` (`+7.07%` — raw bailout skipped partially compressible `tar.gz`)**, `zellij_x64_archive.tar.gz +184 KB`, `skimg_astronaut_GRAY_hog_L2-Hys.npy` `+153 KB` (`+215 KB` dense; `+347 KB` combined w/ `L1.npy` dense), `sakila_master.db` `+130.5 KB` dense (`databases +12.22%`), `pillow_16_bit_binary.pgm` `+167.43%`, `oiio_g08*.bmp` `+52.6%` to `+106.8%`, `source_code +10.84%` dense, `bin_wasm +0.45%` fast.

### Phase 9 Cross-Arch CI (`evidence/phase9/cross_arch/README.md`, `bench_v7.yml` `50691468399`, `8928447`)
- **3 distinct CPU generations (`rustc 1.100.1`, `zstd_cli v1.6.0`):** `ubuntu-22.04` (`Intel Xeon Platinum 8573C`, `libzstd 1.4.8` `skipped_no_mt`), `ubuntu-24.04` (`Intel Xeon 6975P-C`, `libzstd 1.5.5`), `ubuntu-24.04-arm64` (`ARM Neoverse-N2`, `libzstd 1.5.5`).
- **Determinism & integrity:** **`310/310`** `v7:*` pairs bit-exact (`0` mismatches); **`276/276`** CLI SHA-256 passes (`92/92` per runner).
- **Totals (`8573C / 6975P / ARM`):** `tables_ctrl` `40,148 B (98.11×)` (**`5/6`, `4/6`, `3/6` j**); `nontable` `2,924,123 B` (**`8/8` s all 3**, `1/8` j ARM64); `holdout-v1` ST `8,270,817 B (3.53×)` (`142.8/157.0/138.7` enc; `-T4` **`1/40` j ARM64**); `holdout-v1` `v7:ultra` **`6,938,329 B` (`-4.39%` vs `br:11`, `18/40` s+e, `3.80–3.96×` enc; `-9.29%` to `-9.61%` vs `z22`, `36/40` s)**; `v7:l10` **`6,913,061 B` (`-4.73%` vs `br:11`, `20/40` s+e)**; `v7:l8` `307.5 / 341.6 / 347.3 MB/s` dec.

### Phase 10 Restart Instructions & Priority Research Targets
1. **Checkout & baseline:** `git checkout main && git pull --ff-only && cargo test --workspace --release --locked --offline`. *(Never mutate `phase9-checkpoint` `8928447`; reclassify `holdout-v4` as `dev-retrospective` and seal a fresh **`holdout-v5`** before evaluating Phase 10.)*
2. **Highest-ROI Phase 10 targets (from `holdout-v4`):**
   - **Raw-bailout probe (`difft_x64_archive.tar.gz +670 KB / +7.07%`, `zellij +184 KB`):** sample multiple offsets before bypassing compressed archives to `Raw`.
   - **Peak RSS on large ML tensors (`hf_qwen25_05b.safetensors` `988 MB` → `7.89 GiB` / `8.47 GB` RSS):** audit in-memory buffer cloning/pooling so encoding stays `<= 2–3×` raw.
   - **`excl. ml_tensors` L3 speed (`668.8/2,347.3` vs `z3 818.5/2,728.0`) & `p50=+0.26%`:** speed up `tables_csv_tsv` (`626/2,356` vs `1,259/3,782`), small text (`logs_jsonl`/`source_code`/`prose`), and `bin_wasm` (`+0.45%`).
   - **Dense `excl. audio_pcm` (`+0.30%` at `v7:ultra`) & decode speed (`190.3` vs `456.5 MB/s`):** target `skimg_astronaut_GRAY_hog_*.npy` (`+347 KB` dense / `+224 KB` fast), `sakila_master.db` (`+130.5 KB`), small-file `BwtCm` (`source_code +10.8%`), and parallel/faster `BwtCm` decode.
   - **Small raster headers:** `pillow_16_bit_binary.pgm` (`+167.4%`), `oiio_g08*.bmp` (`+52.6%` to `+106.8%`).
   - **Independent third-party human replication (`Level 3`) & nightly `cargo-fuzz`.**

## EXP-007: Phase 8 Moonshot Freeze, Cross-Arch CI & Sealed `holdout-v3`

- **Date (UTC):** 2026-12-20
- **Status:** frozen & tagged (`phase8-checkpoint` → **`b1837e74b49de7d3ecd305486c67eddc71665297`**, annotated tag object `00ae3d2fbd04e1708d039bea56ba83f44a84c9b0`); cross-arch CI & one-shot sealed **`holdout-v3`** completed post-freeze with **zero failures**
- **Base SHA:** `42b1bf8e99be7b849398242bee5f1d9c53244415` (Phase 7.2 cross-arch archive)
- **CI Runs (Project-Run GitHub Actions, distinct from independent third-party human replication):**
  - `Verify`: [`50684732604`](https://github.com/robzilla1738/prism/actions/runs/50684732604) — **PASS** (`arm64-codec` `3m18s`, `conformance` `5m36s`)
  - `Cross-Arch Benchmark (PZS v7)`: [`50684747489`](https://github.com/robzilla1738/prism/actions/runs/50684747489) — **PASS** (`ubuntu-22.04` `4m38s`, `ubuntu-24.04` `4m40s`, `ubuntu-24.04-arm64` `4m51s`)
- **Breakthrough Rating (`docs/BREAKTHROUGHS.md`):** **Level 1 — Competitive** (NOT yet Level 2; see honest rationale below)
- **Verification Gate (`target/w-verifier`, `#271`):** `cargo test --workspace --release --locked --offline`: **`49/49` suites, `320` passed, `0` failed, `5` ignored** (`0` compiler warnings in all 10 libs/bins and 48/49 targets; 31 `dead_code` warnings solely inside `tests/v7_core.rs` `#[path]` re-include; 48 macOS `rust-objcopy` strip warnings). `prism query` exact vs Python `csv.reader` (`44640` / `29972.695000`); C (`v7_smoke.c`, `c_smoke.c`), Python (`prism_py.py`), Go (`go test`), JS (`81/81`), showcase (`12/12`) all PASS.
- **Reclassification Notice:** `holdout-v1` (Phase 5) and `holdout-v2` (Phase 7) are permanently preserved as historical frozen proofs and reclassified as **`dev-retrospective` (dev/validation)** for Phase 8+.

### Clean Uncontended Phase 8B.1 (`evidence/phase8/dev_val/scorecard.md`, load `5.34→5.38`, `0` failures)
- **64 MiB DRAM ceiling:** `memcpy` ST `67,921.1 MB/s` / write `133,174.7 MB/s`; MT(8) `memcpy` `112,520.0 MB/s` / write `201,679.5 MB/s`.
- **Dev 57 / RW 47 (`v7:auto` vs `zstd:3`):** `all57` **`-12.88%`** (`52/57` sm, `24` s+e, **`22/57` j**, `493.9/2,202.0` vs `634.4/2,221.6`), `rw47` **`-6.41%`** (`42/47` sm, **`18/47` j**). `silesia.raw` ST **`64,858,842 B` (`-1.91%` vs `z3`) @ `470.3 / 2,331.7 MB/s` (`+20.2%` dec, `3.4%` ST BW)**; `-T8 --mt-dec` `66,560,226 B` (`+0.53%` vs `z3 -T8`) @ `2,584.2 /` **`6,556.7 MB/s` (`3.40×` dec, `5.8%` MT8 BW)**.
- **Dev 56 dense:** `v7:ultra` vs `br:11` `51/56` sm, `27` j (`v7:l10` `52/56` sm, `27` j); `v7:ultra` vs `zstd:22` **`56/56` sm, `38` s+e, `16` j**.
- **Reclassified `holdout-v2` (`dev-retrospective`, `124/124` fast & `99/99` dense PASS, `0` failures):**
  - `v7:auto` vs `zstd:3`: **`-5.49%`** (eq-cat `-5.37%`), `59/124` sm, `15` s+e, **`7/124` j** (P7: `0/124`; all 7 `audio_pcm`, `babble3` missed by `1.25 MB/s`). `owid_co2_data.csv` `2,362,812 B` (`-49.0%`, `ok=true`), `owid_energy_data.csv` `1,628,007 B` (`-40.5%`, `ok=true`), `cifar10_batch_1` `23.84` vs `28.92 MB`, `raster_raw` dec `447.6 → 1,824.4 MB/s` (`4.08×`), `bin_x86_64` dec `978.8 → 1,543.3 MB/s`, `incompressible` **`42.6 / 41.7 GB/s` (`62.8% / 61.4%` ST BW)**.
  - `v7:ultra` vs `br:11` (99 `<= 8 MiB`): **`-3.65%`** (eq-cat **`-4.36%`**), **`44/99` sm, `16/99` j** (`3.84 / 336.4` vs `0.92 / 444.4`); **ex-`audio_pcm` (91): `-1.34%` (eq-cat `-3.84%`, `36/91` sm, `8/91` j)**; ex-`tables` (93): eq-cat **`-2.46%`**. `v7:ultra` vs `z22`: **`-9.57%`, `87/99` sm**. Worst % reg: `+63.91% → +24.39%`. `multilingual_utf8` **`-10.93%` (`7/8`)**, `web_json` **`-12.38%`**, `prose` **`-11.65%` (`8/8`)**, `logs_jsonl` `+3.27%`.
  - **Honest anomalies / open gaps:** `v7:l8` vs `br:11` still flips **`+0.79%`** ex-`audio_pcm` (`13/91` sm, `7/91` j); `silesia.raw` `-T8` size rose `65.14 → 66.56 MB` (`+0.53%` vs `z3 -T8`); `bin_wasm` at `v7:ultra` `+7.21%` vs `br:11` (`MODE_WASM_V2` inner stream not routed through `bwt_cm`); `v7:ultra` ST dec `336.4` vs `br:11` `444.4 MB/s`; `tables_csv_tsv` `87/365` vs `407/1,621`.

### Clean Uncontended Phase 8B.2 Vault & Drive (`evidence/phase8/vault/scorecard.md`, load `5.04→5.42`, `15/15` verified)
- **15 commits (`b0dcbaf .. 42b1bf8`, `66,403,104 B` logical):** `prism vault --ultra (PVM3+WAL)` **`1,764,133 B` total physical (`-11.2%` vs `git gc` total `.git/` `1,985,869 B`, ALL metadata charged; packs `-19.2%`)**, `37.64×` dedup, `StAmp=0.26×`, `WrAmp=0.12×`.
- **`prism vault --v7 (PVM3+WAL)`:** `2,087,079 B` total (`manifests=65,066 B`, `6.1×` smaller than legacy `398,443 B`), **`1-file edit = 32.7 ms`** cold CLI w/ `F_FULLFSYNC` (`pack=277 B`, `man=424 B`; **`4.4×`** vs legacy `143.2 ms`, **`2.0×`** vs `git` `64.1 ms`), **`noop = 31.1 ms`**, **`restore = 275.5 ms` (`9.5×` vs `tar+zstd -3`)**, **`RSS = 18.6 MiB`**. (`restic`/`borg`/`kopia` not installed; honest gap vs `<15 ms`/`<2 ms` cold CLI APFS `lstat` walk + `F_FULLFSYNC`.)
- **`PrismDrive` hot 256 KiB read (`200` iters):** `raw=31.1 us`, `drive=27.5 us` (`overhead=-11.8%`, well below `<5%` target).

### Sealed One-Shot `holdout-v3` (`evidence/phase8/holdout_v3/scorecard.md`, `b1837e7`, `0` failures)
- **Anti-leakage & binary provenance:** First-ever Prism access to `holdout-v3` (`207` unseen real files, `2,735,102,925 B` = `2.547 GiB`, `21` categories, `198` `source_group`s, `83` providers, `0` SHA-256/URL/repo/provider collisions vs all prior sets). Binary compiled strictly from `git archive phase8-checkpoint crates/prism-lzx/src`. Host: Apple M5 Max (`arm64`, `active_rustc_cargo: 0`, load `8.67→6.29`, 64 MiB DRAM `memcpy` ST `59.3–63.7 GB/s`). Peak RSS (incl. `137 MB` BW probe floor): `le4m` `194.6 MB`, `gt4m` `3,457.7 MB`, `ultra` `621.7 MB`. **Integrity: `0` failures across `207/207` fast, `165/165` dense `<= 8 MiB`, `7/7` CSPRNG `4 MiB`.**
- **Fast `v7:auto` (`207/207`):**
  - vs `zstd:3`: **`1,474,556,663` vs `1,617,072,996 B` (`-8.81%`, `-142.5 MB`, eq-cat `-7.55%`)**, **enc `592.71 > 589.32 MB/s`**, dec `1,704.2` vs `1,706.7 MB/s`; **`79/207` sm, `30` ef, `62` df, `20` s+e, `39` s+d, `16/207` unseen strict joint wins** (up from `0/40` `holdout-v1` and `0/124` `holdout-v2`!). Tails (p10/p50/p90/worst): `-21.39% / +0.50% / +9.01% / +346.14%`.
  - vs `lzfse:1`: **`-9.82%` (eq-cat `-9.82%`), `3.58×` enc (`592.71/165.69`), `+17.3%` dec (`1,704.2/1,453.0`), `37/207` joint**.
  - vs `lz4:1`: `-26.92%` (eq-cat `-36.26%`), `197/207` smaller (`592.71/1,704.2` vs `1,636.1/8,941.4`).
  - **Mandatory ablations (`v7:auto` vs `zstd:3`):** excl. largest (`hf_smollm2_135m`, `269 MB`): **`-7.88%`** (`573.1 > 556.9` enc, `16` j); excl. `ml_tensors` (`197`): **`-1.70%`** (eq-cat `-7.25%`, dec `2,012.0 > 1,988.9`, **`10` j**); excl. `audio_pcm` (`193`): **`-8.78%`** (eq-cat `-5.87%`, **`10` j**); excl. `incompressible` (`202`): `-10.15%`.
  - **All `10/10` unseen HF `safetensors` (`ml_tensors`):** **`-13.61%` (`-131.4 MB`), `796.2 > 620.0 MB/s` enc, `6/10` strict joint wins** (`bge-small -28.25%`, `whisper-tiny -27.54%`, `smollm2-135m -15.04%`, `minilm/albert/vit/resnet18/mobilenetv3/distilbert` all `-9.98%` to `-10.47%` joint @ `993–1,273 / 1,731–2,016 MB/s`, `pythia-70m -5.13%`).
  - **All `16` unseen strict joint wins:** `6` `ml_tensors`, `6` `audio_pcm` (`-41.20%`, `924/2,489` vs `504/1,412`), `3` `raster_raw` (`-36.45%`), `1` `prose` (`kjv_bible.txt`: `1,332,348` vs `1,342,178 B` @ `362.8/2,240.7` vs `355.7/1,604.9`).
- **Dense `<= 8 MiB` (`165/207` = `132,225,630 B`, `18` cats; `42` files `> 8 MiB` = `2.603 GB` fast-only):**
  - `v7:l10` vs `br:11`: **`-4.62%` (eq-cat `-5.88%`), `61/165` sm, `151` ef, `18` j** (`1.56/173.6` vs `1.00/597.2`); **ex-`audio_pcm` (`151`): `-3.04%` (eq-cat `-4.12%`, `52/151` sm, `10` j)**; ex-`geojson_gis` (`157`): **`-6.50%`**.
  - `v7:ultra` vs `br:11`: **`-1.68%` (eq-cat `-4.30%`), `50/165` sm, `157/165` ef, `18` j** (`2.28/233.7`); ex-`audio_pcm` (`151`): `+0.05%` (eq-cat `-2.45%`, `41` sm, `10` j); **ex-`geojson_gis` (`157`): `-5.79%` @ `397.4 MB/s` dec**.
  - `v7:l8` vs `br:11`: `-1.48%` (eq-cat `-0.42%`), **`780.9 > 597.2 MB/s` dec**, `28/165` sm, `17` j; ex-`audio_pcm`: **`+0.26%`** (eq-cat `+1.66%`, `19` sm, `9` j).
  - `v7:ultra` vs `zstd:22` / `zstd:19`: **`-6.62%` (`115/165` sm) / `-6.66%` (`116/165` sm)**, `0` j.
- **CSPRNG `4 MiB` (`seed=20261298`):** `v7:auto` `+18 B @ 22,846.8 / 44,659.7 MB/s`, `v7:ultra` `45,797.3` dec vs `zstd:3` `+106 B @ 8,243.6 / 71,140.5`, `lzfse:1` `+41,595 B @ 320.8 / 1,209.1`.
- **Strongest Counterexamples / Regressions (Preserved Verbatim):**
  - Worst `%` (`v7:auto` vs `zstd:3`): `scipy_test_44k_i32_le.wav` **`+346.1%`** (`11,912` vs `2,670 B`; **`+359.4%`** vs `br:11` `2,593 B`), `jxl_grayscale_patches_on_splines.pfm` **`+298.1%`** (`88,226` vs `22,164 B`), `pq_alp_extended.zstd.parquet` `+78.9%`, `scipy_test_44k_i32_be.wav` `+67.7%`, `imgrs_black_white.tga` `+46.4%`, `elastic_auth.log` `+39.7%`.
  - Worst byte regs (`v7:auto` vs `zstd:3`): `fastapi_src.tar` **`+1,720,745 B` (`+11.34%`)**, `typst_x86_64` `+656 KB`, `nushell_x86_64_archive.tar.gz` `+392 KB`, `quickdraw_house.npy` `+237 KB`, `tiktoken_bg.wasm` `+192 KB` (`+8.79%`).
  - Ultra `br:11` gaps (`<= 8 MiB`): `geojson_gis +13.73%` (`ne_10m_time_zones.geojson`: `v7:ultra` `937,036 B` `+42.6%` vs `v7:l10` `666,950 B` `+1.5%`!), `source_code +8.21%`, `web_css_js_min +7.98%` (`tailwind_2219.min.css`: `v7:ultra` `99,250 B` `+36.3%` vs `v7:l10` `69,521 B` **`-4.5%`**!), `databases +4.24%`, `archives_tar +3.12%`, `bin_wasm +2.28%`.
- **Note on `holdout-v3` Lifecycle:** Now that `holdout-v3` has been inspected, future Phase 9 tuning MUST reclassify `holdout-v3` as `dev-retrospective` and prepare a fresh sealed **`holdout-v4`** prior to evaluating Phase 9.

### Phase 8 Cross-Arch CI (`evidence/phase8/cross_arch/README.md`, `bench_v7.yml` `50684747489`, `b1837e7`)
- **Runners (`rustc 1.100.1`, `zstd_cli v1.6.0`):** `ubuntu-22.04` (`AMD EPYC 9V74`, `libzstd 1.4.8` `skipped_no_mt`), `ubuntu-24.04` (`AMD EPYC 9V74`, `libzstd 1.5.5`), `ubuntu-24.04-arm64` (`ARM Neoverse-N2`, `libzstd 1.5.5`). *(Both x86-64 runners landed on EPYC 9V74; Intel Xeon 8573C remains archived from `f188785`.)*
- **Determinism & integrity:** **`310/310`** `v7:*` pairs bit-exact across all 3 runners (`0` mismatches); **`276/276`** CLI SHA-256 passes (`92/92` per runner).
- **Totals (`22.04 / 24.04 / ARM64`):** `tables_ctrl` `v7:auto` **`40,148 B (98.11×)`** @ `640.29/1,472.07` / `640.83/1,455.54` / `610.04/1,354.71` (`3/6` j all 3); `nontable` `2,937,269 B` (`1/8` j ARM64); `holdout-v1` ST `8,325,023 B (3.51×)` (`0/40` j; `-T4` `2/40` s+e on 24.04/ARM); `holdout-v1` `v7:ultra` **`6,948,354 B` (`4.20×`, `-4.25%` vs `br:11`, `16/40` s+e, `1/40` j, `3.09–3.43×` enc; `-9.16%` to `-9.48%` vs `z22`, `36/40` sm)**; `v7:l10` **`6,940,056 B` (`-4.36%` vs `br:11`, `17/40` sm)**.

### Phase 9 Restart Instructions & Priority Research Targets
1. **Checkout & baseline verification:**
   ```bash
   git checkout main && git pull --ff-only
   cargo test --workspace --release --locked --offline
   bash lab/realworld/v7_bench/reproduce_anywhere.sh target/repro-local --suite all --threads 4
   ```
   *(Never mutate `phase8-checkpoint` `b1837e7`; branch Phase 9 from `main`, treat `holdout-v1..v3` as `dev-retrospective`, and seal a fresh `holdout-v4` before evaluating Phase 9.)*
2. **Highest-ROI Phase 9 targets (ordered by `holdout-v3` evidence):**
   - **Tar/mixed archive regression (`fastapi_src.tar +1.72 MB / +11.34%`)** and **`bin_wasm` (`tiktoken_bg.wasm +8.79%`, `duckdb_mvp.wasm +1.68%`)** + **`typst_x86_64` (`+656 KB`)** at `v7:auto` / `v7:ultra`.
   - **32-bit PCM & PFM transform guards:** `scipy_test_44k_i32_le.wav` (`+346.1%` vs `z3`, `+359.4%` vs `br:11`), `scipy_test_44k_i32_be.wav` (`+67.7%`), `jxl_grayscale_patches_on_splines.pfm` (`+298.1%`), `imgrs_{black_white,cbw8}.tga` (`+46.4%/+35.7%`).
   - **`L9` (`v7:ultra`) vs `L10` (`v7:l10`) gap:** `tailwind_2219.min.css` (`+36.3%` at `L9` vs **`-4.5%`** at `L10`), `ne_10m_time_zones.geojson` (`+42.6%` at `L9` vs `+1.5%` at `L10`), plus `source_code +8.21%` tiny-file framing overhead and `v7:l8` ex-audio (`+0.26%`).
   - **Broadening strict joint wins vs `zstd:3` (`16/207` → `>= 90%`):** close `v7:auto` encode speed gap outside `ml_tensors` (`491.3` vs `566.7 MB/s`) and `tables_csv_tsv` (`165/570` vs `650/2,193`).
   - **Ultra `> 8 MiB` coverage & decode speed:** extend dense evaluation beyond `8 MiB` and push `bwt_cm` ST decode toward `450+ MB/s` (`v7:ultra` `233.7` vs `br:11` `597.2 MB/s`).
   - **Vault cold-CLI latency:** cut `32.7 ms` 1-file edit toward `<15 ms` / `<2 ms` (persistent daemon / batched `lstat` + reduced `F_FULLFSYNC` overhead).
   - **Independent third-party replication & fuzzing:** recruit unrelated human replicators on distinct hardware (`Level 3`) and add continuous nightly `cargo-fuzz` / libFuzzer targets.

### Ecosystem, Research & Historical Holdout Summary
- **`prism-ffi` v7 C ABI (`PRISM_V7_ABI_VERSION=1`):** one-shot + streaming push handles + `bindings/{c,python,go,lzbench,wasm}`.
- **`lab/prism_research/`:** MDL gap analyzer (181 files), evolutionary discovery engine (`registry.jsonl`, real `PrismV7` + overfit filter), and CDC delta sync prototype (`-60%` to `-96%` wire bytes on real commits).
- **Sealed `holdout-v3` manifest:** [`lab/realworld/holdout-v3/manifest.tsv`](../lab/realworld/holdout-v3/manifest.tsv) (`207` real files, `2.547 GiB`, `21` categories, `0` collisions).

## EXP-006: Phase 7 Clean Integrated `PZS\x07`, `prism-vault` `PV7P`, Cross-Arch CI & Sealed `holdout-v2`

- **Date (UTC):** 2026-12-20
- **Status:** frozen, tagged (`phase7-checkpoint`), ready for cross-arch CI (`verify.yml` + `bench_v7.yml`) and post-freeze one-shot **1.284 GiB / 124-file `holdout-v2`** evaluation
- **Branch / Base SHA / Tag:** `main` / `e155950b5cb04fe48df6d98c40fa2174760df07f` (`phase6-checkpoint`) / **`bcc4d333689d449174c665d2c75ecf624c4c30b2`** (tag `phase7-checkpoint` → `2020a121b2ff126cc59c6b053fc780ec329b9933`)
- **CI Verification:** GitHub Actions `Verify` run [`50673286605`](https://github.com/robzilla1738/prism/actions/runs/50673286605) — **PASS** (`arm64-codec` ARM64 `2m14s`, `conformance` x86-64 `6m24s`)
- **Authors:** `v7-media-bin` (`#187`, approved `#190`), `v7-web-bwt` (`#188`/`#198`, approved `#190`/`#199`), `baseline-bench` (`#191`/`#202`, approved `#194`), `domain-transforms` (`#192`, approved `#194`), `core-arch` (`#195`, approved `#199`), audited & verified by `verifier`
- **Track:** `auto-vs-zstd3` / `ultra-vs-br11-zstd22` / `vault` / `cross-arch` / `holdout-v2`

### Strongest Supported Headlines (Dev / Regression Only — Zero Static Dicts, Zero Hints, CRC32C Charged)
> - **`v7:auto` Size Flip (`41 → 52/57` smaller than `zstd:3`!):** Pipelined `lazy_hl` + input-size-scaled `DFast2Tables` flipped **`web_dev` (`2,005,413 B`, `-30.2 KB` vs `z3`, `3,151 MB/s` dec)**, **`web_hold` (`626,368 B`, `-3.6 KB` vs `z3`, `2,644 MB/s` dec)**, and **`rust_source.rs` (`516,619 B`, `< z3` `516,918`, `2,239 MB/s` dec)** smaller than `zstd:3` while cutting `silesia.raw` to **`65,413,466 B` (`-710 KB` vs `z3`)**. Strict joint wins hit **`18/57 (15/47 RW)` — `3×` Phase 4!**
> - **MT Decode Breakthrough Extended (`silesia.raw`, 211.94 MB):** **`-T8` `decompress_mt` = `65,138,821 B` (`-1.07 MB` vs `zstd:3 -T8`) @ `2,278.56 / 5,748.90 MB/s` (`3.23×` faster decode than `zstd:3 -T8` `1,780.01`)!** (`-T4`: `4,083.48 MB/s`, `2.27×` vs `z3 -T4`.)
> - **`v7:ultra` / `v7:l10` vs `brotli-11` & `zstd-22`:** `L10` `arm64_bin.macho` anomaly **FIXED** (`for_level` `9..=19 => wlog 24, enc_level 19`; `L9 == L10 == 721,559 B`, `-29.1 KB` vs P6 `L10`, `-26.8 KB` vs `br:11`!). `v7:l10` beats `br:11` on **`52/56` sizes (`52/56` s+e, `43/46 RW`)**; `v7:ultra` beats `zstd:22` and `zstd:19` on **`56/56` sizes (100%), `54/56` s+e, and `12/56` strict joint**; **`bwt_cm` v4** lifted `v7:ultra` web decode to **`204.31 / 223.06 MB/s`** (`web_dev` `-0.86%`, `web_hold` `-7.85%` vs `br:11`).
> - **`prism-vault` Returns to Prism's Original Problem (15 Real Commits, `51,022,211 B` Logical):** Solid `PV7P\x01` packs (`--ultra`) hit **`1,342,938 B` packs (`-18.7%` vs `git gc` `1,651,139 B`, `-11.2%` vs legacy PZM, `8.2×` smaller than `tar+zstd -19`)**; `--v7` + `PVSC\x01` stat-cache delivers **`130.1 ms` med incremental** (`460.7 ms` init, **`296.2 ms` restore = `7.3×` faster than `tar+zstd -3`**, `23.1 MiB` peak RSS), **`15/15` verified**.

### Win-Count Progression (`P4 → P5 → P6 → P7`, Verified Directly From `lab/realworld/v7_bench/evidence/phase7/*.csv`)
*(Host load caveat: `active_rustc_cargo: 0`, external non-cargo `load_before: { 10.71 11.99 12.08 } → load_after: { 9.29 10.22 11.06 }`; `zstd:3` on `silesia.raw` = `482.83 / 1,773.50 MB/s`. `dev_extra` separated from 47/46 external RW.)*

| Comparison | **Smaller (ALL / RW)** | **Size + Enc (ALL / RW)** | **Strict Joint (ALL / RW)** | `10×(s+e)` |
| --- | ---: | ---: | ---: | ---: |
| `P4 v7:auto` vs `zstd:3` | 41/57 (32/47) | 13/57 (12/47) | 6/57 (6/47) | — |
| `P5 v7:auto` vs `zstd:3` | 41/57 (32/47) | 18/57 (14/47) | 16/57 (13/47) | — |
| `P6 v7:auto` vs `zstd:3` | 41/57 (32/47) | 24/57 (19/47) | 16/57 (14/47) | 11/57 |
| **`P7 v7:auto` vs `zstd:3`** | **52/57 (42/47)** | **24/57 (19/47)** | **18/57 (15/47)** | 11/57 |
| `P7 v7:l6` vs `zstd:3` | **53/57 (43/47)** | 14/57 (12/47) | 10/57 (9/47) | 11/57 |
| `P7 v7:l8` vs `br:11` | 40/56 (32/46) | 40/56 (32/46) | **27/56 (21/46)** | 11/56 |
| **`P7 v7:ultra` (L9) vs `br:11`** | **51/56 (42/46)** | **51/56 (42/46)** | 26/56 (20/46) | 11/56 |
| **`P7 v7:l10` (min) vs `br:11`** | **52/56 (43/46)** | **52/56 (43/46)** | 25/56 (19/46) | 11/56 |
| **`P7 v7:ultra` vs `zstd:22`** | **56/56 (46/46)** | **54/56 (45/46)** | **12/56 (10/46)** | 11/56 |
| **`P7 v7:ultra` vs `zstd:19`** | **56/56 (46/46)** | **54/56 (45/46)** | **12/56 (11/46)** | 11/56 |

### Suite Aggregates (`evidence/phase7/`, `fast=376/376`, `ultra=414/414` Roundtrips PASS)
| Suite (Raw B) | `v7:auto` B (Enc/Dec MB/s) | `zstd:3` B (Enc/Dec MB/s) | `v7:ultra` (L9) B (Enc/Dec MB/s) | `v7:l10` B (Enc/Dec MB/s) | `br:11` B (Enc/Dec MB/s) | `zstd:22` B (Enc/Dec MB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tables_ctrl` (3,938,825) | **40,148** (1,193.07 / 2,616.15) | 687,813 (681.15 / 1,665.03) | **40,148** (831.77 / 2,604.40) | **40,148** (826.14 / 2,585.52) | 349,277 (1.48 / 968.38) | 368,986 (6.41 / 2,194.74) |
| `tables_prod` (59,230,826) | **568,053** (393.82 / 1,519.32) | 3,289,115 (1,737.41 / 4,420.47) | **551,216** (253.17 / 1,471.92) | **551,216** (257.69 / 1,442.32) | 2,003,307 (0.79 / 2,330.54) | 2,124,307 (2.65 / 4,704.12) |
| `nontable` (6,381,581) | **2,899,658** (379.18 / 933.29) | 3,121,337 (545.91 / 1,825.29) | **2,529,266** (2.34 / 338.23) | **2,515,557** (2.39 / 197.81) | 2,674,227 (0.90 / 435.85) | 2,785,223 (7.94 / 1,437.62) |
| `web_dev` (12,842,521) | **2,005,413** (622.23 / 3,151.34) | 2,035,610 (707.01 / 2,511.64) | **1,376,315** (22.03 / 204.31) | **1,331,525** (18.64 / 175.43) | 1,388,294 (1.29 / 1,326.61) | 1,437,175 (5.02 / 3,046.17) |
| `web_hold` (4,063,262) | **626,368** (635.59 / 2,643.78) | 629,987 (760.65 / 2,439.30) | **410,241** (23.76 / 223.06) | **406,237** (20.13 / 108.16) | 445,167 (1.19 / 1,146.68) | 472,511 (5.24 / 2,696.93) |
| `dev_extra` (37,174,995) | **11,592,173** (548.78 / 1,661.96) | 19,943,168 (628.87 / 1,971.89) | **11,113,376** (39.06 / 625.91) | **11,113,376** (38.11 / 635.03) | 15,985,098 (0.83 / 423.26) | 17,487,632 (5.08 / 1,652.30) |
| `silesia.raw` ST (211,938,580) | **65,413,466** (417.94 / 2,095.17) | 66,123,601 (482.83 / 1,773.50) | — | — | — | — |
| `silesia.raw` `-T4` MT-dec | **65,138,821** (1,364.15 / **4,083.48**) | 66,209,343 (1,633.93 / 1,796.33) | — | — | — | — |
| `silesia.raw` `-T8` MT-dec | **65,138,821** (2,278.56 / **5,748.90**) | 66,209,343 (2,433.62 / 1,780.01) | — | — | — | — |

*(Notable `dev_extra` `v7:auto` joint wins: `quiet_24b.wav` `896,706 B @ 1,517.42/1,803.04`, `sensor_f64.bin` `423,426 B @ 865.34/1,863.57`, `telemetry_i32.bin` `476,604 B @ 404.97/1,615.05`. Tiled 64 KiB `Raw` CRC32C raised `incomp_rand_4m.bin` decode `15.2 → 18.2 GB/s` in `inmem_bench` / `36.0–46.7 GB/s` in `core-arch` isolated microbench.)*

### `prism-vault` 15-Commit Working-Directory Benchmark (`evidence/phase7/vault_bench_results.json`)
Commits `21c1c0f .. e155950` (`51,022,211 B` cumulative logical, macOS `27.2.1` `arm64`, 100% SHA-256 verified):

| Mode | Total Physical B | Packs B | Dedup | Init ms | Med Inc ms | Restore ms | Peak RSS (MiB) | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 1,839,352 | 1,512,151 | 27.74× | 596.2 | 169.7 | 355.0 | 44.0 | 15/15 |
| **`prism vault --v7` (stat-cache)** | 2,035,881 | 1,617,171 | 25.06× | **460.7** | **130.1** | 296.2 | **23.1** | 15/15 |
| **`prism vault --ultra` (stat-cache)** | **1,762,005** | **1,342,938** | **28.96×** | 1,666.5 | 197.8 | **290.2** | 123.8 | 15/15 |
| `tar+zstd -3` | 13,709,482 | 13,709,482 | 3.72× | 561.5 | 420.0 | 2,174.4 | 13.5 | 15/15 |
| `tar+zstd -19` | 11,013,272 | 11,013,272 | 4.63× | 1,057.4 | 976.3 | 1,841.1 | 93.3 | 15/15 |
| `git gc` (packfile) | 1,651,139 | 1,651,139 | 30.90× | 562.2 | 190.1 | 176.1 | 10.9 | 15/15 |

*(Single-file edit on 526-file `e155950` `--v7`: `91.4 ms`, `hashed=1, hits=525, pack=288 B`; 0-file noop: `80.5 ms`, `pack=36 B`. Excluding ~91 KB uncompressed `stat_cache.bin`, `--ultra` = `1,670,825 B` < `.git/` `1,744,694 B`.)*

### Pre-Registered Cross-Arch CI & Sealed `holdout-v2`
- **Cross-Arch Repro (`#191`):** `lab/realworld/v7_bench/reproduce_anywhere.sh` (portable zero-secret, no `-C target-cpu=native`) + `.github/workflows/bench_v7.yml` (`workflow_dispatch`, matrix: `ubuntu-24.04` x86-64, `ubuntu-22.04` x86-64, `ubuntu-24.04-arm` ARM64 Neoverse). Explicitly labeled project-run GitHub CI, distinct from independent human replication.
- **Sealed `holdout-v2` (`lab/realworld/holdout-v2/manifest.tsv`, zero Prism runs before freeze):** **124 real files, `1,378,384,720 B` (`1.284 GiB`), 17 categories, 90 `source_group`s, 50 providers, permissive/PD licenses only, `0` SHA-256 and `0` URL collisions** vs all 72 rows across `holdout-v1`, `production`, `speed`, and `nontable`. Covers all 5 `holdout-v1` gaps (`raster_raw`, `audio_pcm`, `numeric_arrays`, non-Latin `multilingual_utf8`, `100+ MB` `large_mixed`/incompressible).

### Verification
- `cargo test --workspace --release --locked --offline` (`target/w-verifier`, `task-1288`): **45 suites, 294 passed, 0 failed, 5 ignored, 0 compiler warnings** (44 known macOS `rust-objcopy` strip warnings only).
- Debug `audit_regressions_no_oom_or_refill_bugs`: **1 passed, 0 failed** (`task-1266`).
- CLI 24-file parity vs `v7-p7/`: `--v7` **24/24 SHA-256 & byte parity (`14,531,979` B)**; `--ultra` **24/24 SHA-256 & byte parity (`13,682,790` B)**.
- `samples/generate_showcase.py --verify-payloads`: **12/12 + golden SHA-256 match** (`task-1305`).
- `node web/test_decoder.mjs`: **81 passed, 0 failed** (`task-1305`).

### Honest Counterexamples
1. **Only 4/56 NOT `< br:11` at `v7:l10`:** `incomp_rand_4m.bin` (`+9 B`), `kodim01.png` (`+12 B`), `jquery.min.js` (`27,989` vs `27,445`, `+544 B`), `vue.global.prod.js` (`51,719` vs `51,424`, `+295 B`). (`v7:ultra` `L9` adds `bootstrap.min.css` `+18 B`: `38,939` vs `38,921`.)
2. **`v7:auto` vs `zstd:3`:** `silesia` ST enc `-65 MB/s` (`417.9` vs `482.8`), `web_dev`/`web_hold` enc `-85`/`-125 MB/s`, `8771450-water_level` dec `1,751` vs `1,872`, `rain-376412` dec `11,114` vs `11,319`, `harmonic_16b.wav` dec `1,349` vs `1,598`, `jsonl`/`logs` enc `278–519` vs `1,015–1,053`, `incompressible` dec `18.2` vs `68.7 GB/s`.

### Sealed One-Shot `holdout-v2` Results (Frozen `bcc4d33` / `phase7-checkpoint`)
Full raw evidence: [`lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md`](../lab/realworld/v7_bench/evidence/phase7/holdout_v2/scorecard.md) (`fast_holdout_v2.csv`, `ultra_holdout_v2.csv`, `csprng_control.csv`). Host: Apple M5 Max (`arm64`), `active_rustc_cargo: 0`, external non-cargo load `8.81 → 10.25`. **124 real files (`1,378,384,720 B` / `1.284 GiB`), 17 categories, 90 `source_group`s, 50 providers, 0 SHA-256/URL overlaps** vs all dev sets and `holdout-v1`.

- **Pre-fix roundtrip failure preserved honestly:** `owid_co2_data.csv` (`15,242,657 B`, CC-BY-4.0, `tables_csv_tsv`) failed `v7:auto` and `v7:l6` decode on frozen `bcc4d33` with `table_v2.rs:2952: DecodedCol::EqMask { .. } => Err("eq mask dispatch")`. Retained as `roundtrip_ok=false` in `fast_holdout_v2.csv`. All other **123/124** fast runs, **99/99** ultra `<= 8 MiB` runs, and **9/9** `csprng_4m` runs passed byte-exact roundtrip verification.
- **Fast / Auto (`123` passing = `1,363,142,063 B`; ex-largest `cifar10_binary_archive.tar.gz` `170,052,171 B`):** `v7:auto` **`807,005,986 B` (1.69×, `-1.04%` vs `z3` `815,471,759`, ex-largest `636,953,637` vs `645,415,684`)** @ `620.85 / 1,671.53 MB/s` vs `z3` `714.57 / 2,487.73`; `v7:l6` **`800,244,861 B` (1.70×, `-1.87%` vs `z3`)** @ `416.86 / 1,640.96`; `br:5` `782,471,035 @ 138.09 / 555.17`; `lzx:3` `818,422,199 @ 591.70 / 2,765.96`; `lz4:1` `939,705,296 @ 1,571.43 / 9,364.12`.
- **Ultra `<= 8 MiB` (`99/124` = `97,794,736 B`, 15 categories; ex-largest `stripe_openapi3.json`):** `v7:ultra` (L9) **`42,998,005 B` (2.27×, `-3.09%` vs `br:11` `44,369,194`, `-9.05%` vs `z22` `47,275,969`)** @ **`4.73`** `/ 307.06 MB/s` (`5.56×` faster enc than `br:11` `0.85`); **`v7:l8` `43,496,487 B` (2.25×, `-1.97%` vs `br:11`) @ `3.64 / 625.23 MB/s`**, beating `br:11` (`0.85 / 413.14`) on all 3 axes in aggregate.
- **Per-file wins:** `v7:auto` vs `z3`: `53/124` s, `10/124` s+e, **`0/124` j**; `v7:l6` vs `z3`: `63/124` s, `3/124` s+e, `1/124` j; `v7:l8` vs `br:11`: `21/99` s/s+e, **`15/99` j**; `v7:ultra` vs `br:11`: **`36/99` s/s+e, `15/99` j**; `v7:ultra` vs `z22`/`z19`: **`73/99` s, `54/99` s+e, `0/99` j**.
- **Separate 4 MiB CSPRNG control (`seed=20261298`):** `v7:auto` `4,194,322 (+18 B) @ 18,265.9 / 42,242.1 MB/s`; `v7:l8` **`45,059.8 MB/s` dec**; `v7:ultra` `17,328.8 / 41,908.3` vs `z3` `8,217.4 / 68,107.0`, `br:11` `2.8 / 33,026.0`.
- **Strongest unseen categories:** `audio_pcm` (`8/8` j vs `br:11`, `-11.7%`; `8/8` s+e vs `z3`, `-23.0%`), `bin_arm64` (`3/3` j vs `br:11`, `-4.4%`; `5/5 < z3`, `-6.9%`), `prose` (`8/8 < br:11`, `-10.6%`), `raster_raw` (`5/9 < br:11`, `4/9` j, `-8.7%`; `7/9 < z3`, `-16.9%`), `tables_csv_tsv` (`-17.1%` vs `z3`, `-30.5%` ultra vs `br:11`).
- **Strongest unseen counterexamples:** `v7:auto` vs `z3` strict joint `0/124`; `v7:ultra` trailing `br:11` on `logs_jsonl` (`+10.9%`), `web_html` (`+8.6%`), `bin_wasm` (`+8.1%`), `web_css_js_min` (`+6.9%`), `web_json` (`+4.5%`), `docs_compressed` (`+3.9%`), non-Latin `multilingual_utf8` (`+2.4%`, `7/8 < z22`), `source_code` (`+1.2%`), `numeric_arrays` (`+1.2%`); `v7:auto` speed gaps on `audio_pcm` dec (`690.2` vs `1,552.2`), `raster_raw` dec (`447.6` vs `1,900.8`), `tables_csv_tsv` (`149.8/464.4`), `logs_jsonl` enc (`185.7` vs `986.6`), `large_mixed` (`+3.2%`); 25 files `> 8 MiB` (`1.281 GB`) ran fast-only.

### Phase 7.1 Hotfix Addendum (Post-Freeze Bug Fixes)
- **`table_v2.rs` (`#210`, audited `#211`):** Fixed the `owid_co2_data.csv` chained `EqMask`/`Map` dispatch crash by introducing `is_derived_col` and rejecting chained `EqMask`/`Map` references in the decoder (`"chained eq_mask/map reference rejected"`). While auditing, also fixed two latent bugs: `emit_eq_mask_cell` now copies directly from `row_ranges[src]` (preventing double-advance on `Raw`/`NullableTyped` targets), and `COL_TYPED` `IntSeries::Const(v)` preserves `low`/`high` decimal scale. Added transitive/stateful/crafted regression tests in `crates/prism-lzx/tests/v7_structured.rs` (`v7_structured`: **6 passed, 0 failed, 0 warnings**). Post-fix `prism-cli` release verification on `target/holdout-v2-data/owid_co2_data.csv` (`15,242,657 B`): `--v7` **`2,377,401 B` (6.41×), SHA-256=OK**; `--ultra` **`2,330,749 B` (6.54×), SHA-256=OK**. *(Note: `holdout-v2` CSVs remain frozen at `bcc4d33` with `owid_co2_data.csv` marked `roundtrip_ok=false`; `owid_co2_data.csv` is now a regression fixture, not an unseen holdout for future tuning.)*
- **`reproduce_anywhere.sh` (`#209`, audited `#211`):** Initial `bench_v7.yml` run [`50673298486`](https://github.com/robzilla1738/prism/actions/runs/50673298486) compiled cleanly with **0 compiler warnings** on all 3 runners (`ubuntu-24.04-x86_64`: `AMD EPYC 9V74`, `ubuntu-22.04-x86_64`: `libzstd=1.4.8` / `zstd_cli=v1.6.0`, `ubuntu-24.04-arm64`: `ARM Neoverse-V3` / `libzstd=1.5.5` / `zstd_cli=v1.6.0`), then exited `2` at `fetch.py` due to missing `--manifest`. Fixed at lines 161 and 182.
- **Hotfix verification:** `cargo test --workspace --release --locked --offline` (`target/w-verifier`, `task-1378`): **45 suites, 295 passed, 0 failed, 5 ignored, 0 compiler warnings** (44 known macOS `rust-objcopy` strip warnings only). Pushed as `effd22504ea24395fd0f2a46c6545df6563ce480`; `Verify` run [`50675052543`](https://github.com/robzilla1738/prism/actions/runs/50675052543) — **PASS** (`arm64-codec` `2m13s`, `conformance` `5m13s`).

### Cross-Architecture CI & Phase 7.2 Hotfix (`f188785`, Project-Run GitHub CI)
*(Project-run GitHub Actions CI, portable release build without `-C target-cpu=native` — **distinct from independent third-party human replication**. Full per-runner CSV/MD/`environment.txt` archived in [`lab/realworld/v7_bench/evidence/phase7/cross_arch/`](../lab/realworld/v7_bench/evidence/phase7/cross_arch/README.md).)*

- **Real bugs caught & fixed by `bench_v7.yml` [`50675057800`](https://github.com/robzilla1738/prism/actions/runs/50675057800):**
  1. **`records.rs` `CopyPrev -> Raw` double-advance (`#216`/`#217`, `core-arch` + `domain-transforms`):** Streaming `prism compress --v7 -` on `usgs_eq_2025_01.csv` (`512 KiB` chunk hitting `Records`) failed `decompress` with `"truncated varint"` because `emit_dec_col` re-dispatched `CopyPrev(src)` onto `Raw`, double-advancing `Raw::pos`. Fixed by tracking `row_ranges` in the slow loop (copying `out.extend_from_within(rs..re)` with bounds checks) and returning `Err("copy_prev dispatch")` from `emit_dec_col`; added `records_copy_prev_from_raw_roundtrip` in `tests/v7_structured.rs` (**7/7 PASS** + `usgs_eq_2025_01.csv` stdin SHA-256 verified). *(Note: `usgs_eq_2025_01.csv` is now a regression fixture.)*
  2. **`inmem_bench.rs` `libzstd 1.4.8` no-MT panic (`#215`, `baseline-bench`):** Ubuntu 22.04 ships `libzstd=1.4.8` without `ZSTD_c_nbWorkers` support. Added startup probe (`zstd_mt=<bool>`); when `threads > 1 && !zstd_mt`, removes `zstd:*`, prints `status=skipped_no_mt`, and notes it in Markdown (no silent ST fallback).
- **Final commit & CI:** **`f1887858704b064530bf2b8b42859fccca46eb40`** — `Verify` [`50676184098`](https://github.com/robzilla1738/prism/actions/runs/50676184098) **PASS** (`arm64-codec` `2m5s`, `conformance` `6m19s`); `bench_v7.yml` [`50676185142`](https://github.com/robzilla1738/prism/actions/runs/50676185142) **PASS** across all 3 runners (`rustc 1.100.1`, `zstd_cli v1.6.0`, 4 vCPU, 16 GiB RAM):
  - **Intel (`ubuntu-22.04-x86_64`, `4m24s`):** `GenuineIntel — INTEL(R) XEON(R) PLATINUM 8573C` (`libzstd=1.4.8` no-MT, `libbrotli=1.0.9`, `liblz4=1.9.3`, `liblzma=5.2.5`)
  - **AMD (`ubuntu-24.04-x86_64`, `4m11s`):** `AuthenticAMD — AMD EPYC 9V74 80-Core Processor` (`libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5`)
  - **ARM (`ubuntu-24.04-arm64`, `4m5s`):** `ARM — Neoverse-N2` (`libzstd=1.5.5`, `libbrotli=1.1.0`, `liblz4=1.9.4`, `liblzma=5.4.5`)
- **Cross-arch determinism & integrity:** **310/310** `v7:*` file×codec pairs bit-exact identical across Intel, AMD, and ARM; **`276/276`** fresh-process CLI SHA-256 passes (`12/12` `dev_tables_ctrl` + `80/80` `holdout-v1` per runner).
- **Cross-arch headline summary (Intel / AMD / ARM):**
  - `tables_ctrl` (`3,938,825 B`): `v7:auto` **`40,148 B` (`98.11×`)** @ `603.9/1,218.1` / `628.0/1,418.2` / `609.4/1,280.0 MB/s` vs `z3` `696,866`/`686,122`/`686,122 B` (`351.4/962.4` / `411.3/1,226.7` / `364.8/1,212.2`; `6/6` s+e all 3, j `5/6` I, `3/6` A/ARM).
  - `nontable` (`6,381,581 B`): `v7:auto` **`2,899,658 B` (`2.20×`)** @ `180.5/460.3` / `209.6/563.7` / `166.7/588.9` (`7–8/8` s, `2–3/8` s+e, `0/8` j vs `z3`).
  - `holdout-v1` (`29,194,632 B`, 40 files): `v7:auto` ST **`8,319,023 B` (`3.51×`)** @ `103.2/411.2` / `121.4/455.8` / `116.5/482.0` vs `z3` `9,224,502`/`9,201,195`/`9,201,195` (`19–22/40` s, `0/40` s+e/j; `-T4`: `2/40` s+e A/ARM). Ultra: `v7:ultra` **`6,992,027 B` (`4.18×`)** @ `3.67/129.2` / `4.19/160.6` / `4.22/162.7 MB/s` (`-3.65%` vs `br:11` `7,256,566`, **`6.1–6.4×` faster enc**, `14/40` s+e, `1/40` j; `-8.59%` to `-8.91%` vs `z22` `7,675,783`/`7,648,720`, `31–32/40` s, `27–28/40` s+e, `0/40` j; faster enc than `z19` & `z22` on all 3); `v7:l10` `6,975,361 B` (`-3.88%` vs `br:11`, `15/40` s+e, `1/40` j).

## EXP-005: Phase 6 Clean Integrated `PZS\x07` Scorecard & Breakthroughs

- **Date (UTC):** 2026-12-20
- **Status:** frozen, tagged (`phase6-checkpoint`); `holdout-v1` remains strictly sealed as Phase 5's one-shot unseen evaluation
- **Branch / Base SHA / Tag:** `main` / `92ee1ece792773fb4bf190d9db40bcf612d28966` (`phase5-checkpoint`) / **`e155950b5cb04fe48df6d98c40fa2174760df07f`** (tag `phase6-checkpoint` → `76578c9c1d7469d6b578043d03bd60c1e25c83d9`)
- **CI Verification:** GitHub Actions `Verify` run [`50670108978`](https://github.com/robzilla1738/prism/actions/runs/50670108978) — **PASS** (`arm64-codec` ARM64 `1m53s`, `conformance` x86-64 `5m40s`)
- **Authors:** `domain-transforms` (`#164`, approved `#166`), `v7-media-bin` (`#167`, approved `#168`), `core-arch` (`#169`, approved `#170`), `v7-web-bwt` (`#171` + `u64` Viterbi fix `#174`, approved `#175`), `baseline-bench` (`#178`), audited & verified by `verifier`
- **Track:** `auto-vs-zstd3` / `ultra-vs-br11-zstd22` / `10x-non-table` / `mt`

### Strongest Supported Headlines (Dev / Regression Only — Zero Static Dicts, Zero Hints, CRC32C Charged)
> - **MT Decode Breakthrough (`silesia.raw`, 211.94 MB):** Eliminated the `numeric_vec` heterogeneous-segment false positive (`67.57 → 65.55 MB`, **`-663 KB` vs `zstd:3 -T4/-T8`**) and wired `decompress_mt` into `prism decompress` for regular `SEGMENTED` files. **`-T4` `decompress_mt`: `3,842.03 MB/s` (`2.19×` faster than `zstd:3 -T4` `1,756.89`); `-T8` `decompress_mt`: `5,370.94 MB/s` (`3.05×` faster than `zstd:3 -T8` `1,758.33`)!**
> - **Web / Text `bwt_cm` v3 Decode Leap (`2.48–3.77×`):** Non-power-of-2 block sizing (`1/2/4 MiB - 1021`, eliminating 32-way L1D cache-set aliasing) + 4-way interleaved alias-table `rANS` (`RANS_L = 1<<16`, `TLOG = 10`, pure-integer `log2_q8`, `u64` Viterbi DP, `VERSION = 3`) lifted `v7:ultra` aggregate decode on `web_dev` **`69.4 → 177.19 MB/s` (`2.55×`)**, `web_hold` **`76.8 → 190.66 MB/s` (`2.48×`)**, `pg1342.txt` **`37.1 → 139.7 MB/s` (`3.77×`)**, and `rust_source.rs` **`48.2 → 132.0 MB/s` (`2.74×`)**.
> - **5/5 Raw Images Beat `brotli-11`:** `MODE_CONT_RAW = 8` cut `QCIF_00.bmp` `L8/L9/L10` to **`2,579 B` (`-13.0%` vs `br:11` `2,965 B`)**; `MODE_FAST_HUFF = 7` lifted `tulips.pgm`/`group.pgm` L3 decode to **`962.0 / 988.4 MB/s`** (from `583 / 288`).
> - **`v7:auto` Size+Enc Surge (`13 → 18 → 24/57`):** `FastTok8` + `DFast2Tables::parse_raw_batched`, fused stereo `audio.rs` (`harmonic_16b.wav` enc `812 → 1,194.1 MB/s`), `table_v2` 128 B repeat-tail memo (`rain-{031555,435510,603111}` **`6.83–7.86 GB/s` enc / `11.59–13.19 GB/s` dec!**), and `table_v2` JSONL probe guard + `records` `FastOp` (`jsonl_telemetry.jsonl` enc **`230 → 515.9 MB/s`**, `2.24×`).
> - **Ultra vs `zstd-22` / `zstd-19`:** `v7:ultra` (L9) and `v7:l10` (`min(rANS, EMA16)`) are **56/56 smaller (100%)**, **54/56 s+e**, **`10/56` / `11/56` strict joint vs `zstd:22`** (`12/56` at `v7:l8` vs `zstd:19`), and **`11/56` simultaneous `10×(s+e)`** vs `br:11`/`zstd:19`/`zstd:22`.

### Win-Count Progression (`P4 → P5 → P6`, Verified Directly From `lab/realworld/v7_bench/evidence/phase6/*.csv`)
*(Host load caveat: `active_rustc_cargo: 0`, external non-cargo `load_before: { 11.98 11.08 11.93 } → load_after: { 10.00 10.86 11.50 }`; `zstd:3` on `silesia.raw` measured `443.48 MB/s` vs `472.85 MB/s` in P5, `-6.2%`, so raw speeds carry slight shared-host variance while byte counts and within-run ratios are exact. `dev_extra` separated from 47/46 external RW.)*

| Comparison | Smaller (ALL / RW) | **Size + Enc (ALL / RW)** | **Strict Joint (ALL / RW)** | `10×(s+e)` |
| --- | ---: | ---: | ---: | ---: |
| `P4 v7:auto` vs `zstd:3` | 41/57 (32/47) | 13/57 (12/47) | 6/57 (6/47) | — |
| `P5 v7:auto` vs `zstd:3` | 41/57 (32/47) | 18/57 (14/47) | 16/57 (13/47) | — |
| **`P6 v7:auto` vs `zstd:3`** | **41/57 (32/47)** | **24/57 (19/47)** | **16/57 (14/47)** | 11/57 |
| `P6 v7:l6` vs `zstd:3` | 42/57 (33/47) | 14/57 (12/47) | 9/57 (8/47) | — |
| `P6 v7:l8` vs `br:11` | 40/56 (32/46) | 40/56 (32/46) | **27/56 (21/46)** | 11/56 |
| **`P6 v7:ultra` (L9 `rANS`) vs `br:11`** | 50/56 (41/46) | 50/56 (41/46) | 26/56 (20/46) | 11/56 |
| **`P6 v7:l10` (min) vs `br:11`** | **51/56 (43/46)** | **51/56 (43/46)** | **26/56 (21/46)** | 11/56 |
| **`P6 v7:ultra` vs `zstd:22`** | **56/56 (46/46)** | **54/56 (45/46)** | **10/56 (8/46)** | 11/56 |
| **`P6 v7:l10` vs `zstd:22`** | **56/56 (46/46)** | **54/56 (45/46)** | **11/56 (9/46)** | 11/56 |
| `P6 v7:l8` / `l10` vs `zstd:19` | 49 / **56**/56 | 42 / **54**/56 | **12** / 10 /56 | 11/56 |

### Suite Aggregates (`evidence/phase6/`, `fast=376/376`, `ultra=414/414` Roundtrips PASS)
| Suite (Raw B) | `v7:auto` B (Enc/Dec MB/s) | `zstd:3` B (Enc/Dec MB/s) | `v7:ultra` (L9) B (Enc/Dec MB/s) | `v7:l10` B (Enc/Dec MB/s) | `br:11` B (Enc/Dec MB/s) | `zstd:22` B (Enc/Dec MB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tables_ctrl` (3,938,825) | **40,148** (1,064.26 / 2,515.28) | 687,813 (643.65 / 1,665.12) | **40,148** (782.41 / 2,396.91) | **40,148** (777.95 / 2,468.13) | 349,277 (1.50 / 958.17) | 368,986 (5.91 / 2,200.36) |
| `tables_prod` (59,230,826) | **568,053** (389.04 / 1,478.33) | 3,289,115 (1,657.88 / 4,345.35) | **551,216** (253.10 / 1,447.73) | **551,216** (251.82 / 1,425.24) | 2,003,307 (0.77 / 2,336.03) | 2,124,307 (2.60 / 4,623.01) |
| `nontable` (6,381,581) | **2,906,104** (341.25 / 897.53) | 3,121,337 (485.60 / 1,803.56) | **2,533,595** (2.38 / 321.30) | **2,558,209** (5.05 / 187.98) | 2,674,227 (0.86 / 394.23) | 2,785,223 (7.53 / 1,419.04) |
| `web_dev` (12,842,521) | 2,075,840 (600.87 / 2,841.66) | 2,035,610 (687.88 / 2,555.09) | **1,380,742** (23.31 / 177.19) | **1,335,130** (19.22 / 96.01) | 1,388,294 (1.25 / 1,286.94) | 1,437,175 (4.78 / 3,091.54) |
| `web_hold` (4,063,262) | 642,531 (572.40 / 2,332.75) | 629,987 (737.93 / 2,341.88) | **412,574** (25.40 / 190.66) | **406,634** (21.03 / 91.18) | 445,167 (1.13 / 1,130.46) | 472,511 (4.98 / 2,702.24) |
| `dev_extra` (37,174,995) | **11,603,409** (544.82 / 1,673.74) | 19,943,168 (633.47 / 1,964.11) | **11,112,798** (43.10 / 641.71) | **11,143,638** (59.37 / 649.15) | 15,985,098 (0.83 / 418.21) | 17,487,632 (5.16 / 1,665.35) |
| `silesia.raw` ST (211,938,580) | **65,831,632** (394.32 / 1,940.32) | 66,123,601 (443.48 / 1,681.84) | — | — | — | — |
| `silesia.raw` `-T4` MT-dec | **65,546,012** (1,375.09 / **3,842.03**) | 66,209,343 (1,593.76 / 1,756.89) | — | — | — | — |
| `silesia.raw` `-T8` MT-dec | **65,546,012** (2,298.50 / **5,370.94**) | 66,209,343 (2,436.57 / 1,758.33) | — | — | — | — |

*(Notable `dev_extra` fast wins: `quiet_24b.wav` `896,706 B @ 1,387.6/1,979.2` vs `z3` `1,892,807 @ 503.6/1,613.3` joint; `sensor_f64.bin` `423,426 B @ 857.36/1,852.57` vs `z3` `1,706,399 @ 291.44/1,197.58` joint; `tables_prod` `8518750-water_level` `10,308 B @ 1,158.36/2,212.13` & `9414290-water_level` `11,056 B @ 990.75/2,152.50` joint.)*

### Verification
- `cargo test --workspace --release --locked --offline` (`target/w-verifier`, `task-1130`): **44 suites, 287 passed, 0 failed, 5 ignored, 0 compiler warnings** (42 known macOS `rust-objcopy` strip warnings only).
- Debug `audit_regressions_no_oom_or_refill_bugs`: **1 passed, 0 failed** (`task-1092`).
- `samples/generate_showcase.py --verify-payloads`: **12/12 + golden SHA-256 match** (`task-1152`).
- `node web/test_decoder.mjs`: **81 passed, 0 failed** (`task-1152`).
- CLI 24-file parity (`nontable` + `more-stations` + `dev_extra`, `-T 1`): `--v7` **24/24 SHA-256 & byte parity (`14,549,661` B)**; `--ultra` **24/24 SHA-256 & byte parity (`13,686,541` B)**.
- CLI `silesia.raw` `--v7 -T 4`: **`65,546,012` B, `1,046.3 / 2,713.8 MB/s` (`decompress_mt`), SHA-256 MT + `stdin` pipe OK, truncated 5 B header rejected, trailing 1 B rejected**.

### Honest Counterexamples & Real Anomaly Caught
1. **`v7:l10` `dev_extra/arm64_bin.macho` regression (`+30.8 KB`):** `v7:ultra` (L9) hits **`719,867 B`** (`-3.81%` vs `br:11` `748,368`), while `v7:l10` jumps to **`750,707 B`** (`+2,339 B` worse than `br:11`!). Investigate router/dense dispatch difference between L9 and L10 in Phase 7.
2. **Misses vs `br:11`:** `v7:ultra` (6/56): `incomp_rand_4m.bin` (`+9 B`), `kodim01.png` (`+12 B`), `bootstrap.css` (`+63 B`), `bootstrap.min.css` (`+147 B`), `jquery.min.js` (`+571 B`), `vue.global.prod.js` (`+508 B`). `v7:l10` (5/56): `arm64_bin.macho` anomaly + `incomp`/`kodim`/`jquery`/`vue`.
3. **`v7:auto` vs `zstd:3` (Goal 1 still missed — `16/57` joint):** `silesia` ST enc `-49 MB/s` (shared-host load ~11), `8771450-water_level` dec `1,653` vs `1,862`, `rain-376412`/`589359` dec `-46`/`-579 MB/s` (enc `+2.3 GB/s` faster), `harmonic_16b.wav` dec `-46 MB/s`, `telemetry_i32.bin` dec `-8.5 MB/s` (`1,499` vs `1,507`), `jsonl`/`logs` enc `273–516` vs `970–1,132`, `incompressible` dec `15.2` vs `66.3 GB/s`.
4. **Generalization gaps carried forward from sealed `holdout-v1` (`#162`):** `web_css_js_min` (`+6.0%` vs `br:11`), `web_html` (`+7.3%`), `logs_jsonl` (`+5.3%`), `bin_wasm` (`+4.3%`), `source_code` (`+1.9%`), `v7:auto` speed vs `zstd:3` (`0/40`), plus `holdout-v2` category gaps (raw images, PCM WAV, scientific float/int arrays, CJK/Cyrillic/Arabic, incompressible).

### User-Prioritized Phase 7 Objectives
1. **Fix `v7:l10` `arm64_bin.macho` `+30.8 KB` anomaly** and close remaining `holdout-v1` generalization gaps (`web_css_js_min`, `web_html`, `logs_jsonl`, `bin_wasm`, `source_code`).
2. **Push `v7:auto` past `zstd:3` on general data** (`silesia.raw` ST enc `>490 MB/s`, `jsonl`/`logs` enc, `harmonic_16b.wav` dec, `incompressible` dec, and unseen-file speed parity).
3. **Close `v7:ultra` decode gap vs `br:11` / `zstd:22`** (`177–191 → 400+ MB/s` on `bwt_cm` v3 while preserving ratio wins and closing `jquery`/`vue`).
4. **Run real `cargo +nightly fuzz` campaigns** against `fuzz/fuzz_targets/{v7_decode,lzx_decode}.rs` (v3–v7) plus harden `stream_cmd.rs` named-FIFO handling for `SEGMENTED` frames.
5. **Pre-register & execute one-shot unseen `holdout-v2`** after Phase 7 freeze (adding missing categories: raw images, PCM WAV, scientific float/int arrays, CJK/Cyrillic/Arabic, and incompressible data).

## EXP-004: Phase 5 Clean Integrated `PZS\x07` Scorecard & Breakthroughs

- **Date (UTC):** 2026-12-20
- **Status:** frozen, tagged (`phase5-checkpoint`), ready for post-freeze one-shot unseen `holdout-v1`
- **Branch / Base SHA / Tag:** `main` / `cc4c37df220eeb34a20580d1019f44deb3b99eee` (`phase4-checkpoint`) / `phase5-checkpoint`
- **Authors:** `core-arch` (`#146`), `v7-web-bwt` (`#136`/`#144`), `domain-transforms` (`#129`/`#134`), `v7-media-bin` (`#140`), `baseline-bench` (`#130`/`#154`), audited & verified by `verifier`
- **Track:** `auto-vs-zstd3` / `ultra-vs-br11-zstd22` / `10x-non-table` / `streaming` / `mt`

### Strongest Supported Headlines (Dev / Regression Only — Zero Static Dicts, Zero Hints, CRC32C Charged)
> - **Ultra vs `zstd-22` / `zstd-19`:** `v7:ultra` (L9) is **smaller on 56/56 files (100%)**, **smaller AND faster-encoding on 54/56**, and **strictly dominates on all 3 axes on 10/56 vs `zstd-22` (`12/56` vs `zstd-19`)**. On 211.94 MB `silesia.raw`, `v7:ultra` hits **`51,275,123 B` (4.133×, `-2.96%` vs `zstd:19`)**.
> - **Ultra vs `brotli-11`:** `v7:ultra` beats `br:11` on **51/56 sizes (`51/56` S+E — 100% of smaller files encode faster!)** and **26/56 full joint** (`v7:l8` retains `901–984 MB/s` web decode with **27/56** full joint vs `br:11`). **`web_dev` wins 8/8 individual files (`-3.80%` total, ex-WHATWG `-2.70%` at `18.8×` faster enc)**; **`web_hold` wins `-8.55%` at `22.9×` faster enc**; **`pg1342.txt` `-14.16%`**; **`rust_source.rs` `-1.60%`**.
> - **Fast/Auto vs `zstd-3`:** Strict joint wins leaped **+167% (`6/57 → 16/57`; 13/47 realworld ex-`dev_extra`)**, incl. **`6/6` `tables_ctrl`**, **`7/18` `tables_prod`**, and **`3/10` `dev_extra`** (`sensor_f64.bin` **`9.45× @ 852/1,802`**, `telemetry_i32.bin` **`8.39× @ 416/1,588`**, `quiet_24b.wav` **`3.87× @ 965/2,172`**). On `silesia.raw`, `v7:auto` beats `zstd:3` on **size (`-291 KB`) AND decode (`2,063.61` vs `1,720.82 MB/s`, `+343 MB/s`)**; `-T8` scales **`4.79×` (`2,004.31 MB/s`)**.
> - **Streaming `stdin -> stdout` parity:** 14-file CLI stream penalty collapsed from **`+34.2%` / `+24.3%`** (`EXP-003`) to **`+1.89%` / `+2.63%`** vs file mode (`prism-v7` hits **`13/14` sizes & `10/14` strict joint wins vs `zstd-3`** with lower median enc RSS `4,160` vs `4,240 KiB` and lower median TTFB `6.20` vs `6.43 ms`).
> - **`10×(s+e)` simultaneously vs `br:11`, `zstd:19`, and `zstd:22`:** **`11/24` tables** (`8/18` `tables_prod` + `3/6` `tables_ctrl`) for both `v7:l8` and `v7:ultra`.

### Key Changes Since `EXP-003` (All Line-by-Line Audited & Approved)
- **Web / Non-LZ77 (`v7-web-bwt`, `#145`)**: `crates/prism-lzx/src/v7/bwt_cm.rs` (`VERSION=2`, `#![forbid(unsafe_code)]`, zero `OnceLock`/float LUTs): Order-4 LZP pre-pass (raw-BWT fallback on `>90%` collapse), pure-safe `u32` SA-IS BWT with 32 checkpoints (`>=64 KiB`), division-free `EMA16` `RLE0` (`RUNA`/`RUNB`) range coder (`4096`-sum rows mixed to `32768`), early `rc.overread > 4` + capped-`with_capacity` DoS guards.
- **Core / CRC / Streaming / MT (`core-arch`, `#148`)**: 16-lane PMULL/PCLMULQDQ CRC32C (`~27 → 78.5 GB/s`, `synth_rand_1mb` dec `31.3 GB/s`) + L2-hot per-block CRC32C; `HuffFast2` 4-way ILP sequences (`HUFF_FLAG_ILP2 = 0x04`) + pooled `DFast2` + `RawSeq`; bounded rolling streaming windows (`<=2 MiB` fast / `<=4 MiB` dense) + chunk-level domain routing; deterministic `FrameFlags::SEGMENTED` (`-T N`, `4 MiB` fast / `2 MiB` dense, `MAX_SEGMENTS = 65_536`, nested `SEGMENTED|HAS_CHECKSUM` rejected); `TransformId = 10` (`BwtCm`) wired strictly at L9+.
- **Structured & Scientific (`domain-transforms`, `#135`)**: bit-exact ALP decimal-origin floats (`FMT_ALP_F64=0x88`, `FMT_ALP_F32=0x84`, `ch=1/2/4/8`, verbatim exceptions, non-FMA exact IEEE-754 `to_bits()`), pure-int `MODE_FLOAT_P2_OSUB = 7`, `COL_CLF_SERIES = 8` (with `y < 1970` guard), `FastPlan` row-buf decoding, zero-dispatch `(Dec, Dec, Bin*)` `water_level` loop, `affix` zero-memset elimination, and `col_entropy` `write_tans` / flat-hist bailout / `binary01` L3 fast path.
- **Media & Executables (`v7-media-bin`, `#143`)**: `audio.rs` `VER_V2_FAST` (4-quarter lockstep `i32` branchless `u64` Rice) + `VER_V2_LPC` (Levinson-Durbin order `1..=12`, 4-mode stereo, pure-int decoder); `raster_v2.rs` `MODE_PNM16 = 6`, `CT_GRAY_DUP = 5`, `QCIF_00.bmp` L6 restored (`4,237 → 3,016 B`), branchless `med`; `bcj.rs` ARM64 `BL+ADRP` (`4.76/4.71 GB/s`) + `MODE_RISCV = 4` (`JAL`, `AUIPC`, `AUIPC+JALR`).

### Progression (`EXP-001` P2B → `EXP-003` P4 → `EXP-004` P5)
| Metric | `EXP-001` (P2B) | `EXP-003` (P4) | **`EXP-004` (P5)** |
| --- | ---: | ---: | ---: |
| `v7:auto` vs `zstd:3` (s / s+e / **j**) | — / — / 0/48 | 41 / 13 / 6 (57) | **41 / 18 / 16 (57)** *(13/47 RW j)* |
| `silesia.raw` `v7:auto` (211.9 MB) | 66.43M (177 / 885) | 65.66M (389 / 1,521) | **65.83M (418 / 2,064)** *(-T8: 2,004 MB/s)* |
| `v7:ultra` vs `br:11` (s / s+e / **j**) | 12/24 tables | 40 / 40 / 26 (56) | **51 / 51 / 26 (56)** *(`v7:l8`: 27/56 j)* |
| `v7:ultra` vs `zstd:22` (s / s+e / **j**) | 0/18 tables | 50 / 39 / 6 (56) | **56 / 54 / 10 (56)** *(46/46 RW s)* |
| `v7:ultra` vs `zstd:19` (s / s+e / **j**) | — | — | **56 / 54 / 12 (56)** |
| `web_dev` ex-WHATWG vs `br:11` | +5.72% loss | +5.56% loss | **`-2.70%` win (`355,487` vs `365,343`)** |
| `web_hold` vs `br:11` | +2.34% loss | +2.47% loss | **`-8.55%` win (`407,102` vs `445,167`)** |
| 14-file CLI stream vs file (`--v7` / `--ultra`) | +37.2% / +24.9% | +34.2% / +24.3% | **`+1.89%` / `+2.63%` (`10/14` j vs `zstd-3`)** |

### Results (`target/w-inmem/v7-p5/` → `lab/realworld/v7_bench/evidence/phase5/`)

#### `v7:auto` (L3) vs `zstd:3` (57 files, 7 suites)
| Suite (N, Raw B) | `v7:auto` B (Enc/Dec MB/s) | `zstd:3` B (Enc/Dec MB/s) | `s` / `s+e` / **joint** |
| --- | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **568,053** (376.21 / 1,433.56) | 3,289,115 (1,622.77 / 4,250.75) | 18 / 7 / **7** |
| `tables_ctrl` (6, 3,938,825) | **40,148** (**1,086.90 / 2,507.69**) | 687,813 (641.19 / 1,645.02) | 6 / 6 / **6** |
| `nontable` (8, 6,381,581) | **2,883,936** (351.25 / 785.78) | 3,121,337 (514.24 / 1,800.06) | 7 / 1 / 0 |
| `web_dev` (8, 12,842,521) | 2,074,269 (606.61 / **3,203.26**) | **2,035,610** (744.96 / 2,560.92) | 0 / 0 / 0 |
| `web_hold` (6, 4,063,262; dev) | 641,517 (592.68 / **2,590.04**) | **629,987** (789.46 / 2,432.65) | 0 / 0 / 0 |
| `silesia` (1, 211,938,580) | **65,832,365** (418.37 / **2,063.61**) | 66,123,601 (472.85 / 1,720.82) | 1 / 0 / 0 |
| `dev_extra` (10, 37,174,995; synth/local) | **11,592,814** (453.13 / 1,548.73) | 19,943,168 (652.75 / 1,978.39) | 9 / 4 / **3** |
| **TOTAL (57 files / 47 RW)** | — | — | **41/57** (32/47) / **18/57** (14/47) / **16/57** (13/47) |

#### `v7:ultra` (L9 w/ `BwtCm`) & `v7:l8` (fast-decode dense) vs `br:11` & `zstd:22` (56 files, 6 suites)
| Suite (N, Raw B) | `v7:l8` B (Enc/Dec) | `v7:ultra` B (Enc/Dec) | `br:11` B (Enc/Dec) | `zstd:22` B (Enc/Dec) | `ultra` vs `br:11` `s`/`s+e`/**j** | `ultra` vs `z22` `s`/`s+e`/**j** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **551,216** (225.12 / 1,365.40) | **551,216** (232.88 / 1,386.49) | 2,003,307 (0.74 / 2,185.92) | 2,124,307 (2.01 / 4,373.60) | 18 / 18 / **11** (`8/18` 10×*) | 18 / 18 / **3** (`8/18` 10×*) |
| `tables_ctrl` (6, 3,938,825) | **40,148** (770.76 / 2,467.94) | **40,148** (729.39 / **2,376.08**) | 349,277 (1.44 / 945.47) | 368,986 (5.28 / 1,917.45) | 6 / 6 / **6** (`3/6` 10×*) | 6 / 6 / **5** (`3/6` 10×*) |
| `nontable` (8, 6,381,581) | 2,582,310 (2.96 / **459.98**) | **2,532,713** (**2.21** / 181.48) | 2,674,227 (0.81 / 388.22) | 2,785,223 (6.87 / 1,291.37) | 6 / 6 / **2** (`l8`: 4/8 j) | 8 / 7 / 0 |
| `web_dev` (8, 12,842,521) | 1,398,530 (3.93 / 901.03) | **1,335,561** (**21.77** / 69.43) | 1,388,294 (1.16 / 1,182.82) | 1,437,175 (4.29 / 2,669.80) | **8 / 8 / 0** | **8 / 8 / 0** |
| `web_dev` **ex-WHATWG** (7) | — | **355,487** (**`-2.70%`**) | 365,343 | 389,398 | **7 / 7 / 0** | **7 / 7 / 0** |
| `web_hold` (6, 4,063,262; dev) | 463,567 (5.72 / 984.17) | **407,102** (**25.67** / 76.83) | 445,167 (1.12 / 1,074.28) | 472,511 (4.47 / 2,714.63) | 4 / 4 / 0 | **6 / 6 / 0** |
| `dev_extra` (10, 37,174,995) | 11,133,558 (33.99 / 796.86) | **11,110,802** (**40.52 / 408.99**) | 15,985,098 (0.76 / 396.65) | 17,487,632 (3.94 / 1,536.07) | 9 / 9 / **7** | **10 / 9 / 2** |
| **TOTAL (56 / 46 RW)** | `l8`: 39/39/**27** vs `br:11` | **51 / 51 / 26** *(42/42/20 RW)* | — | — | **51 / 51 / 26** | **56 / 54 / 10** |

*(`silesia_l8`, 1r+0w: `v7:l8` `51,806,564 B @ 1.78 / 877.01 MB/s`, `v7:ultra` `51,275,123 B @ 1.44 / 724.08 MB/s` vs `zstd:19` `52,836,998 B @ 3.32 / 1,203.20 MB/s`. `mt_silesia`: `-T4` `67,574,615 B @ 1,102.96 / 1,140.28 MB/s` vs `zstd:3 -T4` `66,209,343 B @ 1,473.10 / 1,638.92`; `-T8` `2,004.31 / 1,143.48 MB/s` vs `zstd:3 -T8` `2,222.39 / 1,634.36`. Erratum: `EXP-002`/`EXP-003` tables misprinted `dev_extra` competitor byte sums; raw `v7-p4` and `v7-p5` CSVs both have identical `zstd:3 = 19,943,168 B`, `br:11 = 15,985,098 B`, `zstd:22 = 17,487,632 B`.)*

### Equal-Transform Control Summary (`#130`, frozen `phase4-checkpoint` `cc4c37d`)
Artifact: [`lab/realworld/v7_bench/evidence/phase4/equal_transform_control.md`](../lab/realworld/v7_bench/evidence/phase4/equal_transform_control.md) (263 rows, 100% roundtrip verified).
- **`bcj` (`sqlite3.exe` + `arm64_bin.macho`):** uniform `+5.67%` to `+5.71%` gain across all 5 backends (`1.05–3.22 GB/s`).
- **`text_v2` (16 files):** helped every ultra backend on every aggregate; proved **100% of Phase 4's `v7:ultra` web deficit vs `br:11` was the entropy/LZ backend** (directly motivating `bwt_cm.rs`).
- **`table_v5` / `raster_v6` cross-comparisons:** fused `v7:ultra` beat `table_v5+br:11` on `prod` total (`-649 B`) and `raster_v6+v7_inner:l9`/`zstd:22` on `raster_v6`, while revealing `1.1–1.8 KB/file` residual upside on `predictions` and `QCIF_00.bmp`.

### Verification
- Full integrated workspace tests (`target/w-verifier`, `cargo test --workspace --release --locked --offline`): **44 suites, 287 passed, 0 failed, 5 ignored, 0 compiler warnings** (44 macOS `rust-objcopy` strip warnings only).
- Showcase & web decoder (`target/w-verifier/release/prism`): `generate_showcase.py --verify-payloads` **12/12 + golden SHA-256 match**; `node web/test_decoder.mjs` **81 passed, 0 failed**.
- File-mode CLI 24-file parity (`nontable` + `more-stations` + `dev-extra`, `-T 1`): `--v7` **24/24 SHA-256 PASS & exact `v7-p5` parity (`14,516,898` B, `-1.06 MB` vs P4)**; `--ultra` **24/24 SHA-256 PASS & exact `v7-p5` parity (`13,683,663` B, `-926 KB` vs P4)**. `stdin -> stdout` trailing-byte rejection: **4/4 PASS** (`9447130-predictions.csv` `207,816 → 5,973 B` `--v7`, `95,487 → 5,779 B` `--ultra`). `--v7 -T 4` on `silesia.raw`: **PASS (`67,574,615` B, `SEGMENTED`, deterministic)**.
- CLI `bench_v7.py` `stdin -> stdout` (`target/w-bench-p5/` → `lab/realworld/v7_bench/evidence/phase5/cli_stream/`, 14 files × 13 codecs, 3r+1w): **182/182 SHA-256 PASS**, **182/182 streaming decode PASS**, **182/182 `size_spread_bytes == 0`**, all `PZS-v7`. Streaming totals (`10,320,406` B raw / `6,586,390` ex-`sqlite3.exe`): `prism-v7` **`2,979,319` B** (`1,446,292` ex-largest; **`+1.89%` vs file mode**, **`13/14` sizes & `10/14` strict joint vs `zstd-3`**); `prism-v7-ultra` **`2,640,446` B** (`1,376,161` ex-largest; **`+2.63%` vs file mode**, **`14/14` sizes & `5/14` strict joint vs `zstd-3`**, beats `brotli-11` `3,023,504` B by `-12.7%` and `zstd-22` `3,154,025` B by `-16.3%`). Peak RSS enc/dec KiB: `prism-v7` `3,024–10,224` (med `4,160`) / `3,104–12,560` (med `4,072`); `prism-v7-ultra` `3,360–130,144` (med `4,552`) / `3,056–13,792` (med `4,088`). TTFB medians: `prism-v7` **`6.20 ms`**, `prism-v7-ultra` **`6.16 ms`**, `zstd-3` `6.43 ms`, `brotli-11` `6.73 ms`, `lz4-1` `5.71 ms`, `gzip-6` `4.62 ms`.
- `fuzz/` coverage added (`fuzz/fuzz_targets/{v7_decode,lzx_decode}.rs`, typechecked & smoke-ran with stub `libfuzzer_sys`).
- **GitHub Actions `Verify` run [`50665962171`](https://github.com/robzilla1738/prism/actions/runs/50665962171) on `92ee1ec` (`phase5-checkpoint`):** **PASS** (`arm64-codec` ARM64 `2m1s`, `conformance` x86-64 `5m7s` — verifies `crc32c_update_x86_pclmul`, `ALP`, `bwt_cm` v2, `HuffFast2`, `VER_V2_FAST`/`VER_V2_LPC`, `MODE_RISCV`, `MODE_PNM16`, `SEGMENTED` MT, and streaming windows on both Linux architectures).
- **One-shot sealed unseen `holdout-v1` (`#162`, frozen `phase5-checkpoint` `92ee1ec`, `lab/realworld/holdout-v1/manifest.tsv` — 40 files, 12 disjoint categories, 28 providers, `29,194,632 B`, 0 SHA-256 dev collisions, 640/640 roundtrips PASS; Phase 6 MUST NOT inspect/tune on `holdout-v1`):**
  - Grand totals: `v7:auto` **`8,338,157 B` (`-9.03%` vs `zstd:3`, ex-largest `-9.24%`)** @ `192.7/775.1` vs `z3` `439.3/1,710.8`; `v7:ultra` **`6,978,999 B` (`-3.83%` vs `br:11`, ex-largest `-3.98%`, `-8.52%` vs `zstd:22`)** @ `6.97/104.63` (`7.9×` faster enc than `br:11`); `v7:l8` `7,275,528 B @ 5.39/496.41`. *(Timing caveat: host load 12.58–15.52 during Phase 6; byte counts exact.)*
  - Win counts (40 unseen files): `v7:auto` vs `zstd:3` = `9/40` s, **`0/40` s+e, `0/40` j**; `v7:ultra` vs `br:11` = **`12/40` s, `12/40` s+e, `1/40` j**; `v7:ultra` vs `zstd:22`/`zstd:19` = **`30/40` s, `26/40` s+e, `0/40` j**; `0/40` `10×(s+e)`.
  - Generalized: `prose` (3/3 `-10.4%`), `multilingual_utf8` FR/DE/ES (3/3 `-11.6%`), `bin_arm64` (1/1 `-3.0%` joint), non-NOAA `tables_csv_tsv` (3/5 `-7.5%` vs `br:11`, `-32.4%` `v7:auto` vs `z3`), `web_json` (`-3.0%`). Did NOT generalize: `web_css_js_min` (`1/9`, `+6.0%` vs `br:11`), `web_html` (`0/3`, `+7.3%`), `logs_jsonl` (`0/3`, `+5.3%`), `bin_wasm` (`0/2`, `+4.3%`), `source_code` (`0/5`, `+1.9%`), and `v7:auto` speed vs `zstd:3` (`0/40`).

### Honest Counterexamples & Remaining Phase 6 Roadmap
1. **Only 5/56 files NOT smaller than `br:11` at `v7:ultra`:** `incomp_rand_4m.bin` (`+9 B`), `kodim01.png` (`+12 B`), `QCIF_00.bmp` (`3,035` vs `2,965`, `+70 B`), `jquery.min.js` (`28,159` vs `27,445`, `+2.60%`), `vue.global.prod.js` (`52,257` vs `51,424`, `+1.62%`).
2. **Only 2/56 `v7:ultra` enc slower than `zstd:22`:** `sqlite3.exe` (`1.32` vs `6.05 MB/s`), `arm64_bin.macho` (`3.29` vs `8.88 MB/s`).
3. **`v7:ultra` `BwtCm` decode speed:** `29–249 MB/s` (`69.4`/`76.8` agg web) vs `br:11` `1,074–1,183 MB/s` (`v7:l8` retains `901–984 MB/s` decode).
4. **`v7:auto` vs `zstd:3` (Goal 1 still missed — `16/57` joint):** `silesia` enc `-54 MB/s` (`418` vs `473`), `8771450-water_level` dec `1,673` vs `1,875`, `harmonic_16b.wav` `812/1,615` vs `888/1,631`, `jsonl`/`logs` enc `230–273` vs `1,009–1,168`, `incompressible` dec `16.1` vs `68.8 GB/s`.
5. **Minor Phase 6 hygiene items:** tighten `numeric_vec::probe` (false-positive on `silesia.raw` `144M..152M` in `-T4`/`-T8` segments), lazy `Vec` growth on sparse/proc files in `stream_cmd.rs:254`, wire `decompress_mt` for regular files in `prism decompress`, run **one-shot unseen `holdout-v1`** (`lab/realworld/v7_bench/fetch_holdout_v1.py`, zero bytes downloaded before freeze!), and run real `cargo +nightly fuzz` campaigns.

## Phase 5 Active Tracks (Branched From `cc4c37d` / `phase4-checkpoint`)

- **Base commit:** `cc4c37df220eeb34a20580d1019f44deb3b99eee` (tag `phase4-checkpoint` → `b0b624d4b5b5a37043fc0c7e34a86e9257ecefab`; GitHub Actions `Verify` run `50660377934` **PASS**: x86-64 `conformance` `3m36s`, ARM64 `arm64-codec` `1m26s`).
- **Track 1 + 3 + 4 (`core-arch`)**: general LZ auto vs `zstd:3` on `silesia.raw` (L2-hot CRC32C, faster literal/seq decode, 4/6-way CRC32C, compact `hash5`/`hash6`), bounded cross-block sliding-window & chunk-level transform routing in `V7Encoder`/`V7Decoder`, `-T N` parallel segments, reserve `TransformId = 10` (`BwtCm`).
- **Track 2 (`v7-web-bwt`)**: non-LZ77 `bwt_cm.rs` (optional LZP + linear-time SA-IS BWT + RLE0/MTF/WFC + adaptive context-modeled range/tANS coder, zero static dicts) targeting individual web/prose/code wins vs `br:11`.
- **Track 5 Structured (`domain-transforms`)**: bit-exact **ALP** (Adaptive Lossless Floating-Point) + multi-channel predictors in `numeric_vec.rs`; row-template decode blasting for `water_level`, `rain-*`, and `records.rs` (`jsonl`/`logs`).
- **Track 5 Media/Bin (`v7-media-bin`)**: Levinson-Durbin LPC (order 1–12) + 4-mode stereo + fast L3 Rice in `audio.rs`; `QCIF_00.bmp` ultra restoration + fast L3 + 16-bit PGM/PPM in `raster_v2.rs`; ARM64 `ADRP+ADD/LDR` pair folding + RISC-V mode in `bcj.rs`.
- **Track 6 (`baseline-bench` + `verifier`)**: equal-transform controls (`lab/realworld/v7_bench/evidence/phase4/equal_transform_control.md`), MT harness, pre-registered `holdout-v1` plan/fetcher (no downloads until Phase 5 freeze), and `fuzz/fuzz_targets/{v7_decode,lzx_decode}.rs` coverage.

## EXP-003: Phase 4 Clean Integrated `PZS\x07` Checkpoint

- **Date (UTC):** 2026-12-20
- **Status:** frozen, tagged, pushed, CI-green (dev/regression checkpoint; `holdout-v1` deferred until Phase 5 freeze)
- **Branch / Base SHA / Candidate SHA:** `main` / `09e1f9d59570528dbce727b1a595e820db6e3e10` / **`cc4c37df220eeb34a20580d1019f44deb3b99eee`** (annotated tag `phase4-checkpoint` → `b0b624d4b5b5a37043fc0c7e34a86e9257ecefab`, 59 files)
- **CI Verification:** GitHub Actions `Verify` run [`50660377934`](https://github.com/robzilla1738/prism/actions/runs/50660377934) — **PASS** (`conformance` x86-64 `3m36s`, `arm64-codec` ARM64 `1m26s`)
- **Author:** `core-arch` (`#103`), `domain-transforms` (`#105`), `v7-media-bin` (Phase 3.5 `#91`), `baseline-bench` (`#110`), verified & logged by `verifier`
- **Track:** `auto-vs-zstd3` / `ultra-vs-br11-zstd22` / `10x-non-table`

### Strongest Supported Headline
> On 56 inspected dev/stress files (zero user hints, zero static dicts, full CRC32C charged), Prism `PZS\x07` `--ultra` beats `brotli-11` jointly on size + encode + decode on **26/56 files** (with **40/40** smaller files also encoding faster), beats `zstd-22` on **50/56 sizes** (**6/56 joint**), hits **10×(size+encode)** simultaneously against `brotli-11`/`zstd-19`/`zstd-22` on **11/24 real-world tables** (`8/18` prod + `3/6` ctrl), and achieves **full 3-axis joint wins** over `brotli-11` on continuous-tone photos (3/3), PCM audio (2/2), float arrays (2/2), `arm64_bin.macho` (1/1), and `telemetry_i32.bin` (1/1, also beating `zstd-22` jointly at **8.40×**).

### Key Changes Since EXP-002 (All Audited & Approved)
- **Core (`core-arch`, `#104`)**: flattened `InlineLitDec` (`flat: Vec<u32>`, zero `Vec<TansDec>` indirection, register-carried `prev_b`), hoisted `sext_lim`/`sext_has_pad` `read_eb`, specialized `run_loop!(true/false)`, and single-pass `DFast2Tables::parse_fused` eliminating the 348 MB `Vec<LzSeq>` roundtrip on Silesia (`enc/mf_only` `0.584 → 0.653`, inline 4 KiB `sub_lits` probe `>=2.5%`).
- **Structured (`domain-transforms`, `#107`)**: branchless `BitReaderRev::read_fast` (`br.bits >= 44`), `mode=10` `binary01` fast 1-bit packing + zero-`Vec<i64>` decode, early `rle_sym_encode`, `try_decode_affix_template` `[u8; 512]` row template blasting (`rain-*` `3.1–3.3 → 8.21–8.91 GB/s` dec in-mem), and `numeric_vec` `MODE_ZIG_D1`/`MODE_ZIG_D2` (`telemetry_i32.bin` `847,462 → 476,604 B`).

### Progression (`EXP-001` P2B → `EXP-002` P3.5 → `EXP-003` P4)
| Metric | `EXP-001` (P2B) | `EXP-002` (P3.5) | **`EXP-003` (P4)** |
| --- | ---: | ---: | ---: |
| `v7:auto` joint vs `zstd:3` | 0/48 | 6/57 | **6/57** *(41/57 smaller, 13/57 S+E)* |
| `silesia.raw` `v7:auto` (211.9 MB) | 66.43M (177 / 885) | 65.55M (292 / 1,313) | **65.66M (389 / 1,521)** *(+11.8% enc vs `lzx:3`)* |
| `v7:ultra` vs `br:11` (s / s+e / **joint**) | 12/24 tables only | 40 / 40 / 20 (56) | **40 / 40 / 26 (56)** |
| `v7:ultra` vs `zstd:22` (s / s+e / **joint**) | 0/18 tables | 50 / 38 / 5 (56) | **50 / 39 / 6 (56)** |
| `tables_prod` `v7:ultra` joint vs `br:11` | 6/18 | 6/18 | **11/18** *(8/18 at 10× s+e)* |
| `tables_ctrl` `v7:ultra` joint vs `br:11` | 6/6 | 6/6 | **6/6** *(3/6 at 10× s+e)* |
| `nontable` `v7:ultra` vs `br:11` agg | 2.55M (0.97 / 228) | 2.56M (2.00 / 375) | **2.56M (2.22 / 431)** *(beats `br:11` 3/3 axes, 3/8 joint)* |

*(Note: all codecs ran ~20–25% faster uncontended in `v7-p4/` than `v7-p35/`; compare within-run only. Round counts: `fast_tables*`/`nontable`/`web_*` = 9r+1w; `fast_dev_extra` = 5r+1w; `fast_silesia`, `ultra_nontable`, `ultra_web_*`, `ultra_tables_ctrl` = 3r+1w; `ultra_tables_prod`/`ultra_dev_extra` = 1r+0w. `dev-extra` is labeled `synth_dev`/`local_dev`, never holdout/production evidence.)*

### Results (`target/w-inmem/v7-p4/`, Cross-Checked Against Raw CSVs)

#### `v7:auto` (L3) vs `zstd:3` (57 files, 7 suites)
| Suite (N, Raw B) | `v7:auto` B (Enc/Dec MB/s) | `zstd:3` B (Enc/Dec MB/s) | `s` / `s+e` / **joint** |
| --- | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **568,011** (341.18 / 1,430.32) | 3,289,115 (1,763 / 4,530) | 18 / 5 / **3** |
| `tables_ctrl` (6, 3,938,825) | **40,148** (**1,007.06 / 2,283.91**) | 687,813 (664 / 1,637) | 6 / 6 / **3** |
| `nontable` (8, 6,381,581) | **2,883,277** (335.86 / 760.24) | 3,121,337 (550 / 1,812) | 7 / 1 / 0 |
| `web_dev` (8, 12,842,521) | 2,074,014 (547.80 / 2,253.67) | **2,035,610** (705 / 2,510) | 0 / 0 / 0 |
| `web_hold` (6, 4,063,262; dev) | 641,103 (523.16 / 1,992.09) | **629,987** (—) | 0 / 0 / 0 |
| `silesia` (1, 211,938,580) | **65,661,170** (389.11 / 1,520.97) | 66,123,601 (467 / 1,767) | 1 / 0 / 0 |
| `dev_extra` (10, 37,174,995; synth/local) | **12,649,426** (295.84 / 886.66) | 18,342,970 | 9 / 1 / 0 |
| **TOTAL (57 files)** | — | — | **41 / 13 / 6** |

#### `v7:ultra` (L9) vs `br:11` & `zstd:22` (56 files, 6 suites)
| Suite (N, Raw B) | `v7:ultra` B (Enc/Dec MB/s) | `br:11` B (Enc/Dec MB/s) | `zstd:22` B (Enc/Dec MB/s) | vs `br:11` `s`/`s+e`/**j** | vs `zstd:22` `s`/`s+e`/**j** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **551,216** (180.06 / 1,262.05) | 2,003,307 (0.66 / 1,986) | 2,124,307 (1.60 / 4,001) | 18 / 18 / **11** (`8/18` 10×*) | 18 / 18 / **2** (`8/18` 10×*) |
| `tables_ctrl` (6, 3,938,825) | **40,148** (542.07 / **1,929.38**) | 349,277 (1.32 / 922) | 368,986 (4.45 / 1,949) | 6 / 6 / **6** (`3/6` 10×*) | 6 / 6 / **3** (`3/6` 10×*) |
| `nontable` (8, 6,381,581) | **2,563,975** (**2.22 / 431.20**) | 2,674,227 (0.88 / 425) | 2,785,223 (7.69 / 1,351) | 6 / 6 / **3** | 7 / 5 / 0 |
| `web_dev` (8, 12,842,521) | **1,382,511** (**3.22** / 799.96) | 1,388,294 (1.23 / 1,096) | 1,437,175 (3.56 / 2,642) | 1 / 1 / 0 | 5 / 1 / 0 |
| `web_dev` **ex-WHATWG** (7, 4,662,482) | 385,648 | **365,343** (+5.56% loss) | 389,398 | 0 / 0 / 0 | — |
| `web_hold` (6, 4,063,262; dev) | 456,155 (**3.88** / 805.42) | **445,167** (1.02 / 1,082) | 472,511 (3.91 / 2,453) | 1 / 1 / 0 | 4 / 2 / 0 |
| `dev_extra` (10, 37,174,995; synth/local) | **12,005,907** (11.97 / 624.05) | 14,794,655 | 16,893,975 | **8 / 8 / 6** | **10 / 7 / 1** |
| **TOTAL (56 files)** | — | — | — | **40 / 40 / 26** | **50 / 39 / 6** |

*(\*`10×(size+enc)` simultaneously vs `br:11`, `zstd:19`, and `zstd:22`: `8/18` `tables_prod` + `3/6` `tables_ctrl` = `11/24`.)*

### Verification
- Full workspace release build & tests (`CARGO_TARGET_DIR=target/w-verifier`, `rustc 1.100.0`, `cargo test --workspace --release --locked --offline`): **43 suites, 283 passed, 0 failed, 4 ignored** (`print_conformance_vectors_json`, `bench_v7_vs_competitors`, `diag_v7_breakdown`, `profile_fast_stages`), **0 compiler warnings** (43 macOS `rust-objcopy` `libLLVM.dylib` strip warnings only).
- GitHub Actions `Verify` run [`50660377934`](https://github.com/robzilla1738/prism/actions/runs/50660377934) on `cc4c37d`: **PASS** (`conformance` x86-64 `3m36s`, `arm64-codec` ARM64 `1m26s`).
- `python3 samples/generate_showcase.py --verify-payloads --prism-bin target/w-verifier/release/prism`: **12/12 payloads + golden SHA-256 manifest match**. `node web/test_decoder.mjs`: **81 passed, 0 failed**.
- File-mode CLI roundtrip over 24 files (`target/nontable` + `target/more-stations` + `target/w-inmem/dev-extra`, `target/w-verifier/release/prism`, `-T 1`): **`--v7` 24/24 SHA-256 PASS (24/24 exact byte parity with `v7-p4`, `15,572,851` B)**; **`--ultra` 24/24 SHA-256 PASS (24/24 exact byte parity with `v7-p4`, `14,610,030` B)**. Unknown-size `stdin -> stdout` roundtrip + trailing-byte rejection (`pg1342.txt`, `9447130-predictions.csv` × `--v7`/`--ultra`): **4/4 PASS** (all `trailing_rc=1`). Usage text lists `--v7 | --ultra` and `PZS v1, v3, v4, v5, v6 and v7` (`prism compress --help` exits 2 with `unknown flag for compress: --help` while printing usage).
- CLI `bench_v7.py` `stdin -> stdout` run (`target/w-bench-p4/`, 14 files = `nontable` + `more-stations`, 13 codecs, 3r+1w, `usr_bin_time_l`; note an unrelated background `AuxReleaseJobs` build overlapped timing): **182/182 SHA-256 PASS**, **182/182 streaming decode PASS**, **182/182 zero-spread determinism (`size_spread_bytes == 0`)**, all `prism-v7`/`prism-v7-ultra` emitted `PZS-v7`. Streaming totals (`10,320,406` B raw / `6,586,390` B ex-`sqlite3.exe`): `prism-v7` `3,923,888` B (`2,306,609` ex-largest; `3/14` sizes vs `zstd-3`, `0/14` joint; `-2.14%` vs `EXP-001` stream `4,009,857` B; `+34.2%` vs P4 file mode `2,923,425` B); `prism-v7-ultra` `3,237,326` B (`1,838,755` ex-largest; `14/14` sizes vs `zstd-3`, `0/14` joint; `0.00%` vs `EXP-001` stream; `+24.3%` vs P4 file mode `2,604,123` B); vs `zstd-3` `3,809,834` B (`2,256,079` ex-largest) and `brotli-11` `3,023,504` B (`1,765,529` ex-largest). Peak RSS (enc / dec KiB): `prism-v7` `3,728–7,088` (med `5,656`) / `2,976–8,896` (med `3,832`), `prism-v7-ultra` `15,264–39,808` (med `31,896`) / `2,928–8,816` (med `3,696`), vs `zstd-3` `3,504–8,864` / `2,544–6,544`, `brotli-11` `6,688–73,712` / `2,384–7,280`, `zstd-19` `85,280–90,576`, `zstd-22` `724,352–729,712`. TTFB medians: `prism-v7` `8.55 ms`, `prism-v7-ultra` `7.97 ms`, `zstd-3` `8.63 ms`, `brotli-11` `9.34 ms`, `lz4-1` `8.92 ms`, `gzip-6` `6.89 ms`.

### Strongest Counterexamples
1. **`web_dev` ex-WHATWG**: `385,648` vs `br:11` `365,343 B` (**`+20,305 B`, `+5.56%`**); `web_hold` is **`+10,988 B` (`+2.47%`)** vs `br:11`.
2. **`v7:auto` vs `zstd:3` (Goal 1 still missed — `6/57` strict joint)**: `5/6` `water_level` win size+enc but trail `137–293 MB/s` on dec; `silesia.raw` wins size (`-462 KB`) and beats `lzx:3` enc (`+11.8%`), yet trails `zstd:3` by `78 MB/s` enc / `246 MB/s` dec; `web` and `source_code` trail `zstd:3` on all 3 axes.
3. **Near-miss `v7:ultra` vs `br:11`**: `sqlite3.exe` (`346.9` vs `366.4 MB/s` dec) and `pg1342.txt` (`571.1` vs `640.9 MB/s` dec).
4. **Incompressible raw decode**: `10.4–16.8 GB/s` vs `zstd:3` `68.7 GB/s` (outer CRC32C overhead).
5. **Streaming `stdin -> stdout` gap**: `V7Encoder` chunks at 256 KiB without cross-chunk LZ history or domain transforms (14-file CLI stream vs file mode: **`+34.2%` `--v7` / `+24.3%` `--ultra`** in `target/w-bench-p4/`; `EXP-001` was `+37.2%` / `+24.9%`).

### Open Phase 5 Hypotheses & Pre-Publication Gates
1. **H9 — General-LZ Auto past `zstd:3`**: replace 2-table `DFast2` (`hl+hs`) with a fused `hash5`/`hash6` single-pass direct-emit encoder + tighter `huff_seqs_loop` to push `silesia.raw` `>470 / >1,800 MB/s` while keeping `<66.0 MB`.
2. **H10 — Minified Web CSS/JS (`web_dev` ex-WHATWG + `web_hold`)**: Order-1 literal-priced DP + static-free phrase modeling to close the `+5.56%` / `+2.47%` gaps vs `br:11` without regressing speed.
3. **H11 — Streaming Domain/Window Parity**: add rolling cross-chunk window and chunk-level `table_v2`/`records`/`numeric_vec` probing to `V7Encoder` so `stdin -> stdout` approaches file-mode ratios.
4. **Required Before Any Publication Claim**: commit freeze; **equal-transform controls** (`--equal-transform-control`) for `table_v2`, `records`, `raster_v2`, `audio`, `numeric_vec`; **libFuzzer targets** for PZS v3–v7; **x86-64 CI run**; and **post-freeze unseen `holdout-v1`** acquisition across all 16 categories.

### Restart Instructions
- Frozen evidence in repo: `lab/realworld/v7_bench/evidence/phase4/` (copied from `target/w-inmem/v7-p4/` and `target/w-bench-p4/`)
- Frozen commit / tag: `cc4c37df220eeb34a20580d1019f44deb3b99eee` (`phase4-checkpoint`)

## EXP-002: Phase 3.5 Clean Integrated `PZS\x07` Scorecard

- **Date (UTC):** 2026-12-20
- **Status:** kept (best integrated dev checkpoint; still uncommitted; publication holdout frozen)
- **Branch / Base SHA / Candidate SHA:** `main` / `09e1f9d59570528dbce727b1a595e820db6e3e10` / uncommitted working tree (`git diff --stat`: `lib.rs` +1, `stream_cmd.rs` +32/-6, `main.rs` +3/-1; `v7/`, `tests/v7_*.rs`, `lab/realworld/v7_bench/`)
- **Author:** `core-arch` (`#77`/`#81`/`#85`), `domain-transforms` (`#64`/`#68`), `v7-media-bin` (`#70`/`#91`), `baseline-bench` (`#97`), verified & logged by `verifier`
- **Track:** `auto-vs-zstd3` / `ultra-vs-br11-zstd22` / `10x-non-table`

### Key Changes Since EXP-001 (All Audited & Approved)
- **Core (`core-arch`, `#82`/`#86`/`#88`)**: 3-way parallel GF(2) CRC32C (`~9 → 26.7–28.3 GB/s`), `has_compressed_magic` raw bail-out (`kodim01.png` `8.12 MB/s` miss → `9.1–10.4 GB/s` `+17 B`), single-pass `BcjLz` & `>=128 KiB` `TextV2Lz` framing, `HuffFast` `SEQ_HUFF_SENTINEL` sequence engine (`FAST_BLOCK_MAX = 256 KiB`, NEON `sub_lits`, fused `RawBitCursor`), `DenseDecoder` `cmd_fused`/`of_fused` LUTs (fixed `SEQ_CONST` state-zeroing bug `#80`), `ctx-tANS4` branchless const identity, and `--v7`/`--ultra` added to `main.rs` usage output.
- **Structured (`domain-transforms`, `#69`)**: `try_encode_affix_series` (`rain-*` `~1,000 → 3.2–4.4 GB/s` enc), `try_decode_i64_pack_k_stream` zero-alloc fused decode (`predictions` `~1.6 → 2.4–2.9 GB/s` dec), `COL_SPLIT`/`COL_MAP`/`COL_DICT_RLE_SPLIT` (fixed nested recursion guard `#67`), and `numeric_vec` channel-stride + repeating-word early bail-out (`sensor_f64.bin` bloat eliminated).
- **Media/Text/Bin (`v7-media-bin`, `#75`/`#93`)**: 4-lane `u16`-renorm rANS + auto-vectorizable `PRED_UP`, `MODE_CONT_RANS = 5`, byte-renorm Subbotin range coder in `MODE_PAL_CTX = 4`, dynamic `wide` token grammar in `text_v2` (15/15 real web/prose beat `lzx:22`), `fold_dict_inverse_fused` + SWAR `utf8_inverse`/`word_dict_inverse` (`whatwg` `659 → 1,385 MB/s`, `pg1342` `721 → 1,394 MB/s`), and SWAR `bcj::apply_x86_range` (`sqlite3.exe` `731/759 → 1,296/1,346 MB/s`).

### Costs Charged & Measurement Conditions
- Clean, uncontended host (no parallel builds/workers). Full zero-hint routing, transforms, headers, and outer Castagnoli CRC32C charged; zero static dicts; zero user hints.
- Round counts (`target/w-inmem/v7-p35/`): `fast_tables*`/`nontable`/`web_*` = 9r+1w; `fast_dev_extra` = 5r+1w; `fast_silesia`, `ultra_nontable`, `ultra_web_*`, `ultra_tables_ctrl` = 3r+1w; `ultra_tables_prod` & `ultra_dev_extra` = 1r+0w. Note `dev-extra` is labeled `synth_dev`/`local_dev` (never holdout/production evidence).

### Results (Dev / Regression Only — Raw Artifacts: `target/w-inmem/v7-p35/`)

#### `v7:auto` (L3) vs `zstd:3` (57 files, 7 suites)
| Suite (N, Raw B) | `v7:auto` B (Enc/Dec MB/s) | `zstd:3` B (Enc/Dec MB/s) | Smaller vs `zstd:3` | Joint vs `zstd:3` |
| --- | ---: | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **564,601** (290.26 / 1,081.44) | 3,289,115 (1,322 / 3,812) | **18/18** | **3/18** *(all 3 pred)* |
| `tables_ctrl` (6, 3,938,825) | **40,150** (**746.02 / 1,855.92**) | 687,813 (529 / 1,481) | **6/6** | **3/6** *(beats `t6` all 3 axes)* |
| `nontable` (8, 6,381,581) | **2,883,277** (281.39 / 669.84) | 3,121,337 (438 / 1,654) | 7/8 | 0/8 |
| `web_dev` (8, 12,842,521) | 2,074,014 (436.88 / 2,039.37) | **2,035,610** (549 / 2,208) | 0/8 | 0/8 |
| `web_hold` (6, 4,063,262; dev) | 641,408 (450.71 / 1,824.55) | **629,987** (635 / 2,111) | 0/6 | 0/6 |
| `silesia` (1, 211,938,580) | **65,545,315** (291.82 / 1,313.01) | 66,123,601 (365 / 1,543) | **1/1** | 0/1 |
| `dev_extra` (10, 37,174,995; synth/local) | **13,302,225** (232.02 / 686.95) | 18,342,970 | **9/10** | 0/10 |
| **TOTAL** (57 files) | — | — | **41/57** | **6/57** *(up from 0/48)* |

*(`v7:l6` on `silesia.raw` = `64,108,982 B` @ `210.97 / 1,274.84 MB/s`, `-1.26 MB` below `lzx:3` `65,367,680 B`. `dev_extra` highlights: `jsonl` `152,522 B` 32.78×, `logs` `291,816 B` 17.13×, `audio_pcm` `1,975,727 B` 3.54×, `numeric_int` `847,462 B` 4.72×, `numeric_float` `4,390,821 B` 1.82×, `bin_arm64` `923,743 B` 227/878 MB/s, `incompressible` `+18 B` @ `10,624 / 8,953 MB/s`, `source_code` `525,812` vs `z3` `516,918 B`.)*

#### `v7:ultra` (L9) vs `br:11` & `zstd:22` (56 files, 6 suites)
| Suite (N, Raw B) | `v7:ultra` B (Enc/Dec MB/s) | `br:11` B (Enc/Dec MB/s) | `zstd:22` B (Enc/Dec MB/s) | vs `br:11` s / s+e / **joint** | vs `zstd:22` s / s+e / **joint** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **551,222** (182.75 / 1,090.17) | 2,003,307 (0.65 / 2,076) | 2,124,307 (1.60 / 4,226) | 18 / 18 / **6** (`8/18` 10×*) | 18 / 18 / **2** (`8/18` 10×*) |
| `tables_ctrl` (6, 3,938,825) | **40,150** (503.45 / **1,866.65**) | 349,277 (1.31 / 936) | 368,986 (4.35 / 1,881) | 6 / 6 / **6** (`3/6` 10×) | 6 / 6 / **3** (`3/6` 10×) |
| `nontable` (8, 6,381,581) | **2,563,975** (**2.00 / 375.18**) | 2,674,227 (0.78 / 365) | 2,785,223 (5.37 / 1,229) | 6 / 6 / **3** | 7 / 5 / 0 |
| `web_dev` (8, 12,842,521) | **1,382,511** (**2.77** / 715.33) | 1,388,294 (1.08 / 1,054) | 1,437,175 (3.46 / 2,133) | 1 / 1 / 0 | 5 / 0 / 0 |
| `web_dev` **ex-WHATWG** (7, 4,662,482) | 385,648 | **365,343** (+5.56% loss) | 389,398 | 0 / 0 / 0 | — |
| `web_hold` (6, 4,063,262; dev) | 456,155 (**3.82** / 767.65) | **445,167** (1.02 / 1,062) | 472,511 (3.78 / 2,476) | 1 / 1 / 0 | 4 / 2 / 0 |
| `dev_extra` (10, 37,174,995; synth/local) | **12,492,865** (11.10 / 515.10) | 14,794,655 | 16,893,975 | **8 / 8 / 5** | **10 / 7 / 0** |
| **TOTAL** (56 files) | — | — | — | **40 / 40 / 20** | **50 / 38 / 5** |

*(\*`tables_prod`: **8/18 simultaneous 10×(s+e)** vs `br:11`, `zstd:19`, and `zstd:22` — 5 `rain-*` + 3 `*-predictions.csv`. `nontable` beats `br:11` aggregate on **all 3 axes**; 3/3 continuous-tone photos `tulips.pgm`, `group.pgm`, `testorig.ppm` are full joint wins vs `br:11`. `dev_extra` `v7:ultra` beats `br:11` jointly on 2/2 `audio_pcm`, 2/2 `numeric_float`, and 1/1 `bin_arm64`.)*

### Verification
- Independent release verification (`target/w-verifier/`, `rustc 1.100.0`, 0 compiler warnings): `prism-cli` built cleanly; `cargo test --release --offline -p prism-lzx --tests` **40/40 passed, 0 failed** (lib 15/15, `roundtrip` 4/4, `v7_core` 9/9, `v7_media_bin` 7/7, `v7_structured` 5/5).
- CLI `--help` check (`--v7`/`--ultra`/`v7`): **PASS**. File-mode CLI roundtrip over 24 files (`target/nontable` + `target/more-stations` + `target/w-inmem/dev-extra`): **`file-v7` 24/24 SHA-256 PASS (24/24 exact byte parity with `v7-p35`)**, **`file-ultra` 24/24 SHA-256 PASS (24/24 exact byte parity with `v7-p35`)**. Piped `stdin -> stdout` unknown-size roundtrip + trailing-byte rejection (`pg1342.txt`, `9447130-predictions.csv` × `--v7`/`--ultra`): **4/4 PASS**.

### Falsifying Evidence & Strongest Counterexamples
1. **Goal 1 (`v7:auto` vs `zstd:3`) still well short of ≥90% target (6/57 joint)**: general LZ (`silesia`, `web`, `source_code`, `pg1342`) trails `zstd:3` by ~20–26% encode and ~8–15% decode; `silesia` `DFast2Tables` alone (~450 ms) plus `p1 + emit` (~190 ms) sits above `zstd:3`'s ~580 ms encode budget.
2. **Aggregate `web_dev` `v7:ultra` win still masked by `whatwg-html-spec.html`**: ex-WHATWG (7 files) is `385,648` vs `br:11` `365,343 B` (**+20,305 B, +5.56%**); `web_hold` is `+10,988 B` (**+2.47%**) vs `br:11`.
3. **Near-miss `v7:ultra` vs `br:11` decode gaps**: `sqlite3.exe` misses joint win by 8.1 MB/s (`300.69` vs `308.84 MB/s`); `pg1342.txt` misses by 55.1 MB/s (`465.50` vs `520.59 MB/s`).
4. **Raw-store decode gap vs `zstd:3`**: `incomp_rand_4m.bin` decodes at `8,953–16,173 MB/s` vs `zstd:3` `65,494 MB/s` (CRC32C + raw copy).
5. **Streaming `stdin -> stdout` gap**: `V7Encoder` (`stream_cmd.rs:248`) chunks at 256 KiB without cross-chunk LZ history or domain transforms (`EXP-001` measured `+37.2%` `--v7` / `+24.9%` `--ultra` vs file mode).
6. **Still required before publication / holdout promotion**: commit freeze, **equal-transform controls** (`--equal-transform-control`) for `table_v2`/`records`/`raster_v2`/`audio`/`numeric_vec`, **PZS v3–v7 libFuzzer targets**, **x86-64 CI run**, and post-freeze `holdout-v1` acquisition across all 16 categories.

### Restart Instructions
- Clean uncontended suite: `target/w-inmem/v7-p35/` (generated via `lab/realworld/v7_bench/inmem_bench.rs` + `build_inmem.sh`)
- `EXP-001` CLI baseline: `target/w-bench-p2b/`
- Last verified clean commit: `09e1f9d59570528dbce727b1a595e820db6e3e10`

## EXP-001: Phase 2B Unified `PZS\x07` Engine Scorecard

- **Date (UTC):** 2026-12-20
- **Status:** kept (baseline for Phase 3; not yet meeting publication targets)
- **Branch / Base SHA / Candidate SHA:** `main` / `09e1f9d59570528dbce727b1a595e820db6e3e10` / uncommitted working tree (`crates/prism-lzx/src/lib.rs`, `crates/prism-cli/src/stream_cmd.rs`, `crates/prism-lzx/src/v7/`)
- **Author:** `core-arch`, `domain-transforms`, `v7-media-bin`, `baseline-bench` (audited & logged by `verifier`)
- **Track:** `auto-vs-zstd3` / `ultra-vs-br11-zstd22` / `10x-non-table`

### Hypothesis & Prediction
- Mechanism: Unified single-stream `PZS\x07` codec (`v7-fast` L3, `v7-dense` L9, zero-hint 4 KiB router dispatching `table_v2`, `records`, `numeric_vec`, `raster_v2`, `audio`, `bcj`, `text_v2`) with mandatory outer Castagnoli CRC32C and strict compressed-size fallback.
- Predeclared targets: beat `zstd-3` jointly on ≥90% of compressible files (`v7:auto`); beat `brotli-11`/`zstd-22` on size + speed (`v7:ultra`); find non-table 10×(size+enc) wins.

### Implementation & Audit Status
- Tracked diffs limited to `crates/prism-lzx/src/lib.rs` (+1 line `pub mod v7;`) and `crates/prism-cli/src/stream_cmd.rs` (`--v7`, `--ultra`, auto-detect `PZS\x07` with `ensure_eof()`). Zero external crates; PZS v1–v6 untouched.
- Static & anti-cheat audits passed on all 3 tracks (`v7-media-bin` `#35`, `v7-structured` `#45`, `v7-core` + Phase 2B wiring `#48`); zero benchmark-filename or domain-literal branches (1 doc comment in `table_v2.rs:6`).
- Known verification caveat: `main.rs` usage text does not yet list `--v7`/`--ultra`; `bench_v7.py` updated to probe CLI behavior directly. No libFuzzer target exists yet for `PZS\x07` or PZS v3–v6.

### Costs Charged
- All `v7` timings include zero-hint routing, domain transforms, fallback/double-encode branches, headers, and full outer CRC32C. Zero static dicts. Zero user hints.
- Round counts: `fast_*` = 9 rounds + 1 warmup (`fast_silesia` = 3 rounds + 1 warmup); `ultra_nontable`/`ultra_web_dev`/`ultra_web_hold`/`ultra_tables_ctrl` = 3 rounds + 1 warmup; `ultra_tables_prod` merges 12 files at 3 rounds + 6 tail files at 1 round (without `lzx:22`/`text:22` on tail).

### Results (Dev / Regression Only — Raw Artifacts: `target/w-inmem/v7-p2b/`)

#### `v7:auto` (L3) vs `zstd:3` & Legacy `lzx:3` / `table:6` / `raster:6`
| Suite (N, Raw B) | `v7:auto` B (Enc/Dec MB/s) | `zstd:3` B (Enc/Dec MB/s) | Legacy B (Enc/Dec MB/s) | Joint vs `zstd:3` |
| --- | ---: | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **622,930** (360.74 / 1,040.28) | 3,289,115 (1,330.16 / 3,827.55) | `t6`: 678,193 (476.67 / 1,512.00) | **0/18** (`t6`: 3/18) |
| `tables_ctrl` (6, 3,938,825) | **40,103** (645.29 / 1,327.62) | 687,813 (518.48 / 1,468.87) | `t6`: 44,473 (651.69 / 1,766.39) | **0/6** (`t6`: 3/6) |
| `nontable` (8, 6,381,581) | 2,883,041 (103.25 / 436.62) | 3,121,337 (414.84 / 1,636.02) | `r6`: **2,855,239** (89.02 / 1,008.96) | **0/8** |
| `web_dev` (8, 12,842,521) | 2,119,661 (319.33 / 1,391.63) | **2,035,610** (569.68 / 2,210.54) | `l3`: 2,065,103 (379.90 / 2,176.27) | **0/8** |
| `web_hold` (6, 4,063,262) | 656,178 (338.76 / 1,300.37) | **629,987** (620.32 / 2,102.77) | `l3`: 637,407 (292.77 / 1,978.02) | **0/6** |
| `silesia` (1, 211,938,580) | 66,430,738 (177.46 / 884.94) | 66,123,601 (354.24 / 1,337.17) | `l3`: **65,367,680** (263.32 / 1,469.59) | **0/1** |
| `synth_incomp` (1, 1,048,576) | **1,048,593** (+17 B; 4,763.55 / 9,171.17) | 1,048,609 (8,565.61 / 62,137.84) | `l3`: 1,048,609 (2,339.92 / 53,205.60) | **0/1** |

Total `v7:auto` joint wins vs `zstd:3`: **0/48**.

#### `v7:ultra` (L9) vs `br:11`, `zstd:19`, `zstd:22`
| Suite (N, Raw B) | `v7:ultra` B (Enc/Dec MB/s) | `br:11` B (Enc/Dec MB/s) | `zstd:22` B (Enc/Dec MB/s) | Joint vs `br:11` / `zstd:22` | 10×(s+e) vs `br:11` / `zstd:22` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tables_prod` (18, 59,230,826) | **612,582** (252.12 / 1,069.45) | 2,003,307 (0.64 / 2,056.59) | 2,124,307 (1.57 / 3,981.48) | **6/18** / 0/18 | **8/18** / **8/18** |
| `tables_ctrl` (6, 3,938,825) | **40,103** (499.30 / 1,295.10) | 349,277 (1.28 / 935.81) | 368,986 (4.12 / 1,866.48) | **6/6** / 0/6 | **3/6** / **3/6** |
| `nontable` (8, 6,381,581) | **2,551,782** (0.97 / 227.90) | 2,674,227 (0.77 / 379.37) | 2,785,223 (5.32 / 1,265.65) | 0/8 / 0/8 | 0/8 / 0/8 |
| `web_dev` (8, 12,842,521) | **1,383,188** (1.06 / 523.32) | 1,388,294 (1.09 / 1,031.45) | 1,437,175 (3.45 / 2,058.21) | 0/8 / 0/8 | 0/8 / 0/8 |
| `web_dev` **ex-WHATWG** (7, 4,662,482) | 386,255 | **365,343** (+5.72% loss) | 389,398 | 0/7 / 0/7 | 0/7 / 0/7 |
| `web_hold` (6, 4,063,262; dev) | 455,601 (1.17 / 617.55) | **445,167** (1.02 / 1,079.21) | 472,511 (3.78 / 2,435.89) | 0/6 / 0/6 | 0/6 / 0/6 |

*(Headline `v7:ultra` per-file size wins vs `br:11`: `testorig.ppm` 40,601 vs 65,847 (-38.3%), `ordinary.bmp` 4,370 vs 5,407 (-19.2%), `tulips.pgm` 122,092 vs 147,587 (-17.3%), `group.pgm` 213,175 vs 238,569 (-10.6%), `countries.json` 98,448 vs 103,082 (-4.5%), `sqlite3.exe` 1,213,608 vs 1,257,975 (-3.5%), `whatwg-html-spec.html` 996,933 vs 1,022,951 (-2.5%), `pg1342.txt` 218,385 vs 219,371 (-0.45%). `tables_prod`: `v7:ultra` beats `table:6` on 13/18 files and -65,611 B (-9.67%) total.)*

### Verification
- `inmem_bench` reports 100% deterministic byte-exact roundtrips across all 6 suites (`target/w-inmem/v7-p2b/`).
- Independent CLI file-mode check (`prism compress --v7` / `--ultra`, `target/w-core/release/prism`, 14 files = `nontable` + `more-stations`): **14/14 SHA-256 PASS** for both `--v7` (`2,923,144` B == exact `inmem_bench` sum) and `--ultra` (`2,591,885` B == exact `inmem_bench` sum).
- CLI `bench_v7.py` `stdin -> stdout` run (`target/w-bench-p2b/`, 14 files × 13 codecs, 3 rounds + 1 warmup, `usr_bin_time_l`): **182/182 SHA-256 PASS**, **182/182 unknown-size streaming decode PASS**, **100% deterministic (`size_spread_bytes == 0`)**, all `prism-v7`/`prism-v7-ultra` emitted `PZS-v7`. Peak RSS (enc / dec max KiB): `prism-v7` `3,776–5,632` / `2,864–8,624` (med `4,320` / `3,592`), `prism-v7-ultra` `14,352–39,440` / `2,864–8,768` (med `32,264` / `3,648`), vs `zstd-3` `3,520–8,896` / `2,560–6,544`, `brotli-11` `6,960–73,248` / `2,352–7,264`, `zstd-19` `85,280–90,560`, `zstd-22` `724,352–729,696`. Streaming TTFB medians: `prism-v7` `8.06 ms`, `prism-v7-ultra` `8.18 ms`, `zstd-3` `9.35 ms`, `brotli-11` `8.25 ms`, `lz4-1` `7.93 ms`, `gzip-6` `6.65 ms`.

### Falsifying Evidence & Strongest Counterexamples
1. **Goal 1 (`v7:auto` vs `zstd:3`) completely missed in Phase 2B (0/48 joint)**: on `silesia.raw`, `v7:auto` loses all 3 axes to both `zstd:3` and legacy `lzx:3` (`66.43 MB @ 177/885` vs `lzx:3` `65.37 MB @ 263/1,470`).
2. **Aggregate `web_dev` win masked by largest file**: `whatwg-html-spec.html` (63.7% of raw bytes) saves `-26,018 B` vs `br:11`, while the remaining 7 files lose `+20,912 B` (**+5.72%**) to `br:11`. Relabeled-dev `web_hold` loses `+10,434 B` (**+2.34%**) to `br:11` (`bootstrap.min.css` +4,981, `bulma.min.css` +3,905, `three.module.js` +5,748, `html.html` +5,047).
3. **Incompressible / bail-out regressions**: `kodim01.png` missed O(1) raw bail-out in `v7:ultra` (**8.12 MB/s** instead of >4 GB/s); raw-block CRC32C caps decode at **8.9–9.2 GB/s** vs `zstd:3` **58.9–62.1 GB/s** (6.6× slower).
4. **Double-encode tax**: `router.rs::emit_wrapped_or_raw` halves encode speed on `sqlite3.exe` (`v7:auto` 72.8 vs `zstd:3` 371.0 MB/s; `v7:ultra` 0.64 vs `br:11` 0.67 MB/s), `whatwg`, `pg1342`, `countries`, `twitter`.
5. **Streaming vs file mode gap**: `V7Encoder` (`stdin -> stdout`, `stream_cmd.rs:248`) chunks at 128/256 KiB without cross-chunk LZ history or domain transforms (`pg1342.txt`: 301,287 vs 271,247 B `--v7`; 248,845 vs 218,385 B `--ultra`; across all 14 `nontable` + `more-stations` files: `4,009,857` vs `2,923,144` B = `+37.2%` for `--v7`, and `3,237,326` vs `2,591,885` B = `+24.9%` for `--ultra`). In `target/w-bench-p2b/` `stdin -> stdout`, `prism-v7` wins only 1/14 sizes vs `zstd-3` (1/14 strict joint, 0/14 robust joint).
6. **`table_v2` vs `table:6` tail losses**: `nancy` (+14.9K), `eccc-6158731` (+6.9K), `eccc-7025251` (+4.3K), `yceo` (+6.3K) from isolated per-column entropy coding. `predictions` miss `zstd:3` decode by only 10–43 MB/s (`1,341` vs `1,351` MB/s on `9447130-pred`).
7. **Decision**: Keep as Phase 2B baseline; proceed immediately with Phase 3 optimizations (`#55` `core-arch`, `#56` `domain-transforms`, `#57` `v7-media-bin`, `#59` `baseline-bench` expanded dev domains). No equal-transform control yet required until Phase 3 candidates freeze (planned before promotion).

### Restart Instructions
- `inmem_bench` build/run: `lab/realworld/v7_bench/build_inmem.sh` (outputs under `target/w-inmem/v7-p2b/`)
- CLI verification: `python3 lab/realworld/v7_bench/bench_v7.py --inputs target/nontable target/more-stations --prism target/w-core/release/prism --warmup 1 --rounds 3 --small-rounds 3 --out-dir target/w-bench-p2b`
- Last verified clean commit: `09e1f9d59570528dbce727b1a595e820db6e3e10`

### Entry Template (Copy for Each Experiment)

```markdown
## EXP-NNN: <short title>

- **Date (UTC):** YYYY-MM-DD
- **Status:** proposed | running | kept | rejected | blocked
- **Branch / Base SHA / Candidate SHA:**
- **Author:**
- **Track:** auto-vs-zstd3 | ultra-vs-br11-zstd22 | 10x-non-table | infra

### Hypothesis & Prediction
- Mechanism:
- Predicted delta (bytes, enc MB/s, dec MB/s):
- Predeclared falsification criterion:

### Implementation
- Files changed / wire version / flag:
- New `unsafe` blocks (justification):

### Ablation & Equal-Transform Control
- Alone vs combined:
- Competing encoders on identical transformed bytes (required if transform gives >1.5×):

### Costs Charged
- Detection, transforms, retries, fallback, headers, checksums, dicts:

### Results (Dev / Regression — Never Holdout Unless Pre-Registered Freeze)
- Raw CSV / JSON / Markdown links:
- Per-file, per-category, byte-weighted totals (with & without largest file), all losses:

### Verification
- `cargo test` / fuzz / sanitizers / fresh-process SHA-256 / ARM64 & x86-64 CI:

### Falsifying Evidence & Decision
- Strongest counterexample:
- Decision & why:

### Restart Instructions
- Exact command:
- Last verified commit:
- Open hypotheses / unresolved failures:
```

## Active Hypotheses Backlog

1. **H1 — PZS v7 Fast/Auto core (`core-arch`)**: pooled base-offset `DFast2` + SIMD match compare + `rep0..2` + L1D-resident (≤8 KiB) 4-way tANS sequence coder + O(1) raw-store bail-out beats `zstd-3` on general data and runs incompressible at >8 GB/s.
2. **H2 — PZS v7 Dense/Ultra core (`core-arch`)**: 4-way interleaved Order-1 Context-tANS literals + 8-code distance ring + `CompactBt4` + LDM + `f64`-free 2-state DP closes the 4.60% web gap to `brotli-11` while encoding 5–15× faster.
3. **H3 — `table_v2` + `col_entropy` (`v7-structured`)**: zero-copy single-pass N-column parsing, inline constants, multi-scale decimals, leading-space padding, and entropy-only numeric/flag/dict streams turn 6/24 joint wins vs `zstd-3` into ~24/24 and beat `brotli-11`/`zstd-22` on `control.csv` gap.
4. **H4 — `records` (`v7-structured`)**: schema-free JSONL/NDJSON and structured log template columnarizer with verbatim-line escape achieves ≥10× size + encode wins beyond tables.
5. **H5 — `numeric_vec` (`v7-structured`)**: SIMD byte-lane shuffle + delta/XOR/sign-exp plane separation → `col_entropy` yields 2–15× gains on float/int scientific arrays.
6. **H6 — `raster_v2` (`v7-media-bin`)**: single-pass tile-probed palette/RLE or streaming RCT/MED + Golomb-Rice removes double-encode penalty and beats `zstd-3` on encode speed + ratio.
7. **H7 — `text_v2` + `bcj` + `audio` (`v7-media-bin`)**: UTF-8-safe single-pass word/tag dict (no 78-pass BPE), section-aware x86-64/ARM64/WASM BCJ, and FLAC-style fixed-LPC + Rice PCM audio deliver broad non-table wins.
8. **H8 — Unseen Holdout Acquisition (`verifier`, post-freeze only)**: pin `lab/realworld/holdout-v1/manifest.tsv` across all 16 categories with disjoint `source_group`, schema, site, repo, and time period *only after* candidate commit freeze.

## Failed Approaches Archive

### Phase 2B / Phase 3 / Phase 3.5 Reverted or Fixed Experiments
- **`numeric_vec` on multi-channel quantized float arrays (`#60`, Phase 2B — fixed in Phase 3)**: `sensor_f64.bin` (4-ch interleaved `round(v, 4)` f64) bloated to `3,296,692 B` (1.21×) vs `zstd:3` `1,706,399 B` (2.34×) and `lzx:3` `1,439,175 B` (2.78×). Fixed via channel-stride probing + 128 KiB repeating-word early bail-out (`#64`).
- **`raster_v2` `prev_z` 8-ctx `scale=512` (`#70`, reverted)**: regressed `tulips.pgm` `119K → 159K` and `group.pgm` `215K → 260K` due to the `1/512` probability floor.
- **`raster_v2` `grad_ctx_row` dropping `|a-c|` (`#70`, reverted)**: regressed `tulips.pgm` `+7.2K` and `group.pgm` `+13.7K`.
- **`raster_v2` 4 split rANS lane streams (`#70`, reverted)**: slower than single contiguous 4-lane stream (`tulips` L3 `773 → 513 MB/s`, `ordinary` L3 `3,240 → 2,049 MB/s`).
- **`text_v2` greedy compound CSS rules (`#70`, reverted)**: hurt `bootstrap.min.css` by `+1,234 B` vs atomic tokens.
- **`frame.rs` `L9 => enc_level 17` (`#77`, reverted)**: regressed `web_dev` by `+15.7 KB` to `1,398,182 B` (kept `L9 => 19` to beat `br:11` total).
- **`match_finder.rs` `step>>5` + dropping `ms+2` (`#77`, reverted)**: regressed `silesia.raw` by `+1.1 MB` for `0 MB/s` gain.
- **`match_finder.rs` skipping `hs` at `step >= 2` / `step >= 4` (`#85`, reverted)**: lost `+806 KB` to `+823 KB` on `silesia.raw` (`matched` `178.44M → 175.17M`).
- **`fast.rs` disabling `sub_lits` at L3 (`#85`, reverted)**: lost `+714 KB` on `silesia.raw` (`65.54M → 66.26M`, giving up the size win vs `zstd:3` `66.12M`).

*(Prior historical failures retained in repo: PZS v1 serial ContextRans/DAG overhead in `lab/RESULTS-1.2.md`; Raster v6 double-encode losing encode speed on 8/8 files in `lab/realworld/nontable/SOURCES.md`; Text v4 losing 1.82% on `text/holdout.txt` in `lab/realworld/text/README.md`; Lift failing on `twitter.json` and losing to `brotli-11` on `citm_catalog.json` in `lab/realworld/TEN.md`.)*

## Exact Restart Instructions

- **Repo & Branch**: `/Users/rcourson/Documents/Vibe/Prism/pzm-review`, branch `living-weights` (off `main` `7449e62`, frozen tags untouched)
- **Rust Toolchain**: `export PATH="/Users/rcourson/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin:$PATH"` (`rustc 1.100.0`)
- **Python/MLX Env**: `/Users/rcourson/Documents/Vibe/Prism/.venv-lw/bin/python` (`mlx==0.33.0`, `HF_HUB_OFFLINE=1`)
- **Durable Download Ledger (outside Git)**: `/Users/rcourson/Documents/Vibe/Prism/.living-weights-state/download_ledger.json` — **`28.553 GB` spent / `0.000 GB` reserved / `71.447 GB` remaining** out of `100.000 GB` hard limit.
- **One-Command Offline Verification (~40s, 0 B downloaded)**:
  ```sh
  bash lab/living_weights/reproduce_living_weights.sh
  ```
- **Physical 16 GB Mac Capacity Reproduction (explicit opt-in `15.24 GB` download via `download_guard.py`)**:
  ```sh
  bash lab/living_weights/repro_physical_capacity.sh
  ```
- **Open Blockers & Next Falsification Tests**:
  1. **Physical 16 GB Apple Silicon Mac**: locally unavailable during this session (128 GiB M5 Max host only); run `repro_physical_capacity.sh` on physical 16 GB hardware to confirm physical capacity separate from the controlled `12.5 GiB` cap.
  2. **Total SoC / Wall-Plug Energy (`J/tok`)**: unprivileged macOS `27.2.1` `IOReport` freezes `DRAM0`/`CPU`/`ANE` rails, exposing only a `3.3–7.5×` GPU-rail unpack energy penalty; measure full SoC/wall power via privileged `powermetrics` or external power meter to determine net energy per token.
  3. **Low-power GPU bit-unpacking & larger-model `PRISM-SPEC`**: test whether `14B–32B` BF16 models widen `PRISM-SPEC MXFP4-E1M7` gains over `REX-4`, and whether SIMD/NAX-friendly unpacking can close the GPU-rail wattage gap against stock MLX (`6.2 W`) and `NF12` (`14.4 W`).
