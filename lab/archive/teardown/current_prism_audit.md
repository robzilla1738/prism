# Current Prism Archive (`.pzm`) End-to-End Architectural Teardown & Byte-Ledger Audit

- **Date:** `2026-12-21`
- **Repository / Commit:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive`, branch `archive/research` at `7449e62`
- **Binary built:** `target/release/prism` (`cargo build --release -p prism-cli`, `rustc 1.100.0-aarch64-apple-darwin`)
- **Byte-ledger analyzer:** [pzm_byte_ledger.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/teardown/pzm_byte_ledger.py) (100% exact single-assignment parser, `sum(categories) == file_size` asserted on every `.pzm`)
- **Full machine-readable ledger:** [byte_ledger.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/teardown/byte_ledger.json) (`13` Starter Trio `.pzm` archives, all `ledger_matches_file_size: true`, plus `prism verify` passed `59/59`, `1/1`, `30/30` on `dense`)
- **Scope note:** ZERO edits to `crates/`. Wall times below are un-locked smoke observations only; official locked timings belong solely to `@arch-verifier`.

---

## 1. Executive Summary

**Prism Archive (`prism pack`) currently leaves its own strongest codecs completely disconnected.**

1. **`prism pack` never calls `prism-lzx` at all.** `crates/prism-archive/Cargo.toml:8-12` depends only on `prism-isa`, `prism-vm`, `prism-lift`, and `prism-peel`. All `44,996` lines of pure-safe-Rust codecs in `crates/prism-lzx/src/v7/` (`BwtCm`, `TableV2`, `Records`, `NumericVec`, `Tensor`, `RasterV2`, `Audio`, `BcjLz`, `TextV2Lz`, `Grammar`, `Dense`, `Fast`, `col_entropy`) are unreachable from `prism pack`.
2. **Immediate engineering control proves Prism already beats `prism pack` using its own existing `PZS v7` stream codecs:**
   - **`crates/`** (`5,149,237 B`, `143` Rust files): `prism pack --profile dense` = `937,130 B` vs `tar | prism compress --ultra` (`BwtCm`) = **`871,322 B` (`-65,808 B / -7.02%`)**, even while carrying `505,803 B` of raw tar headers.
   - **`ordinary_folder`** (`25,028,232 B`, `59` files): `prism pack --profile dense` = `5,398,100 B` vs `tar | prism compress --ultra` (`BwtCm`) = **`5,120,728 B` (`-277,372 B / -5.14%`)** and `--v7 --level 22` = **`5,108,718 B` (`-289,382 B / -5.36%`)**, despite `214,904 B` of raw tar headers and zero per-file CSV/WAV/BMP coding.
   - **`hard_single_file/blob.bin`** (`2,490,992 B`, real `.npy` `<f8` HOG array, extension stripped): `prism pack --profile dense` = `2,039,455 B` vs `prism compress --v7` (even fast L3!) = **`1,941,411 B` (`-98,044 B / -4.81%`)** via `NumericVec`/`Tensor` (`tid=5`).
   - **`containers/` smoke set** (`9,117,878 B`, `7` files incl. PDF/XLSX/TAR/GZ/WAV/CSV): `prism pack --profile dense` (peeling ON) = `7,545,638 B` vs `prism pack --profile seekable` (L4, peeling OFF!) = **`7,439,134 B` (`-106,504 B / -1.41%`)** vs `tar | prism compress --ultra` = **`7,264,767 B` (`-280,871 B / -3.72%`)**.
   - **Conversely, peeling IS a genuine win on `already_compressed`** (`26,794,249 B`, `30` files): `prism pack --profile dense` = **`23,360,861 B` (`87.19%`)** beats `tar | prism compress --ultra` (`25,093,428 B`, `93.65%`) by **`-1,732,567 B`** (`-6.90%`) and `seekable` (`25,438,575 B`) by **`-2,077,714 B`** — because `PeeledPdf`/`PeeledZip`/`PeeledJpegV2`/`PeeledPng`/`PeeledDeflate` unlock `121,024,545 B` of FastCDC dedup and `DctAdaptive` coding, even though the underlying byte codec is only `FieldLz` + `rANS`!
3. **Even `prism vault snapshot --ultra` (`PV7P v2`) has a fatal framing bug on single typed files:** `crates/prism-vault/src/v7_pack.rs:190-203` prepends the entry directory table to `raw` before calling `v7::compress(&raw, 9)`, which breaks offset-0 magic probes (e.g., `.npy` in `hard_single_file/blob.bin`: `2,043,764 B` pack vs `1,941,411 B` standalone `v7`, losing `+102,353 B`).

---

## 2. End-to-End Trace of `prism pack` Today

### 2.1 CLI Modes & What Compression Paths They Actually Call

From `crates/prism-cli/src/main.rs:313-443` and `crates/prism-archive/src/lib.rs:968-1043, 1130-1146, 3055-3085`:

| CLI Invocation | `PackProfile` | Level | `chain_limit` | `cluster_target` | Peeling | Backend Actually Called |
|---|---|---:|---:|---:|---|---|
| `prism pack` (default) | `Balanced` | `6` | `48` | `4 MiB` | ON | `prism-vm` (`FieldLz` m0/m1/m2 + `Rans4x8`/`ContextRans` + `StitchMask`/`Paeth2D`/`FloatPlane4`/`Delta`/`Transpose`/`XorPrev8`/`RleZero`/`BcjX86`/`BcjArm64`/`DctAdaptive`/`DctSpatial`) |
| `--profile fast` | `Fast` | `1` | `8` | `2 MiB` | ON | Direct analytical router (`lib.rs:527-588`), `field_lz_encode_v2_fast` (`lz.rs:389`), `Rans4x8` only (no `ContextRans`, since `chain_limit < 16` at `prism-vm/src/lib.rs:481`) |
| `--profile balanced` | `Balanced` | `6` | `48` | `4 MiB` | ON | 2-stage tournament (`probe_limit = chain_limit.min(24)`, `lib.rs:593`), lazy-2 `FieldLz` (`use_dp = chain_limit >= 80`, `prism-vm/src/lib.rs:490`) |
| `--profile dense` | `Dense` | `9` | `144` | `4 MiB` | ON | 2-stage tournament + Optimal DP refinement (`use_dp = true`), still **zero** `prism-lzx` / `BwtCm` / `TableV2` / `Audio` / `RasterV2` / `Tensor` |
| `--profile seekable` | `Seekable` | `4` | `32` | `256 KiB` | OFF | Same `prism-vm` tournament, `force_raw = true`, `DirectChunks` only |
| `--level 1..9` | `None` (custom) | `1..9` | `8/8/16/32/32/48/80/112/144` | `2 MiB` (`1..5`) / `4 MiB` (`6..9`) | ON | Same `prism-vm` engine (`lib.rs:3055-3066`) |
| `--v7` / `--ultra` / `--solid` | **Not valid flags on `prism pack`!** | — | — | — | — | `--v7`/`--ultra` exist only on `prism compress` (`stream_cmd.rs:54-69`) and `prism vault snapshot` (`vault_cmd.rs:427-433`). No `--solid` flag exists on `prism pack`. |

**Related crates (wiring audit):**
- **`prism-isa`** (`crates/prism-isa/src/lib.rs:14-35, 238-281`): Defines `.pzm` header (`PZM\x01`, `flags:u32le`, optional `16 B` salt + `12 B` Argon2id params), footer (`MZP\x01`, `28 B`), `PZMPAR01` parity magic, and **21 acyclic opcodes (`0x00..=0x14`)** (`MAX_DAG_NODES = 64`, `MAX_NODE_INPUTS = 8`, `MAX_CLUSTER_WORKING_SET = 128 MiB`). `crypto.rs:435-461` appends a `16 B` Poly1305 tag per frame (nonce derived from `frame_id`, reserved index id `0xFFFF_FFFF`).
- **`prism-vm`** (`crates/prism-vm/src/lib.rs:59-313, 470-622`): Pure `no_std` VM executing cluster DAGs, plus `FieldLz` (mode 0 = 4-input v1, mode 1 = 5-input v2 with log2 distance slots & raw `dist_extra_bits`, mode 2 = truectx 16-bucket literals), `Rans4x8` (12-bit scale, 4-way), `ContextRans` (only 16 coarse fixed byte classes: `HI4`, `LEX16`, `MAG16`), `dct_spatial`, `dct_adaptive`, `deflate_replay` (11 hardcoded `PREDICTOR_PROFILES` at `deflate_replay.rs:41-53`), `jpeg_replay`.
- **`prism-peel`** (`crates/prism-peel/src/lib.rs`, `jpeg_peel.rs`, `pdf_peel.rs`, `tar_peel.rs`): Bit-exact peelers for raw DEFLATE, zlib, gzip, PNG (8-bit non-interlaced only, `lib.rs:955`), ZIP (non-ZIP64, method `0`/`8`, unencrypted only, `lib.rs:1182-1288`), PDF (`/FlateDecode` zlib streams + `/DCTDecode` plain JPEGs `>= 4096 B`, `prism-archive/src/lib.rs:885`), JPEG (`SOF0`/`SOF1`/`SOF2` only, rejects lossless/arithmetic `0xC3`/`0xC5..0xCF`, `jpeg_peel.rs:390-393`), and POSIX `ustar`/GNU TAR (`tar_peel.rs:74-157`). **Not peeled:** `xz`, `zstd`, `bzip2`, `lz4`, `7z`, `webp`, `gif`, `flac`, `mp4`/`mov`, `zip64`, `pdf` LZW/JPX/JBIG2/ObjStm, `tar.gz` recursive inner tar (`prism-archive/src/lib.rs:1858-1860` explicitly skips peeling `.tar` inside `.gz`).
- **`prism-lift`** (`crates/prism-lift/src/lib.rs:147-481`): Single-pass `StitchMask` skeleton/value/dict lifter (`<= 2048` dictionary entries, 2-bit tags, column-slot int/decimal deltas with `16` slots × `8` line-hash contexts). Only invoked when `classify_payload` chooses `SemiStructuredText` **and** `should_try_stitch_mask` passes (`prism-archive/src/lib.rs:348-370, 529, 628`).
- **`prism-vault`** (`crates/prism-vault/src/v7_pack.rs:56-335`, `lib.rs:2191-2222`, `similarity.rs:1-40`, `delta.rs:1-35`): Persistent snapshot store with Odess/Finesse superfeature similarity (`S=3`, `K=9`), `PVDL\x01` same-path/sim delta (max depth `8`), and optional `--v7` / `--ultra` (`PV7P v1` / `PV7P v2` backed by `prism-lzx::v7`). **Caveat:** `PV7P v2` (`v7_pack.rs:186, 220-238`) only splits into `4` coarse buckets (`deltas`, `docs`, `code+data`, `other`), only activates for `V7Ultra` above `256 KiB`, sorts by `(is_delta, ext, path)`, and prepends the entry table before calling `v7::compress`, breaking offset-0 magic probes (e.g. `.npy`!). `prism vault export` writes `.pzm` via `prism-archive`.
- **`prism-search`** (`crates/prism-search/src/{fm_index,grammar_search,compute,docs_format,retrieval,vault_search}.rs`): Downstream compressed search/analytics over `PSFM\x01`, `PSDC\x01`, `PSRI\x01`, `PVSI\x01`, and `prism-lzx::v7::{bwt_cm, grammar, table_v2, records, numeric_vec, col_entropy}`. Never called by `prism pack`.
- **`prism-cli`** (`src/main.rs`, `src/stream_cmd.rs`, `src/compare.rs`, `src/vault_cmd.rs`, `src/search_cmd.rs`): Dispatches `pack` directly to `prism-archive`; `compare.rs:568-671` benchmarks Prism against **default weak rivals** (`gzip -6`, `xz -6`, default `zip`, default `zstd`, default `brotli`, default `7z` without `-mx=9 -ms=on`!).

### 2.2 Step-by-Step `prism pack` Pipeline & Exact Quirks

1. **Enumeration & File Ordering (`prism-archive/src/lib.rs:2966-3012, 3095`):**
   - Recursive lexicographic walk (`dir_entries.sort()`). **Never sorts globally by extension, MIME, size, or similarity.**
   - Captures ONLY regular files, symlinks (raw target bytes), and empty dirs (POSIX `mode` + `mtime` seconds only). **Silently skips FIFOs/sockets/devices (`lib.rs:3011`). Drops xattrs, resource forks, Finder tags, ACLs, hardlinks, uid/gid, sub-second timestamps (`lib.rs:125-142, 3446-3471`).**
   - `File::create(output_pzm)` (`lib.rs:3106`) writes non-atomically (no temp+rename unless archive-level Never-Bloat triggers!).
2. **Pre-Peeling (`lib.rs:85-110, 3165-3273`):**
   - Files `> 16 MiB` (`STREAMING_INGEST_THRESHOLD`) bypass peeling entirely unless `.jpg`/`.pdf` `<= 256 MiB` (`PEEL_IN_MEMORY_LIMIT`, `lib.rs:91`).
   - Small files are batched (`<= 24 MiB`) and peeled in parallel, with recursion `depth < 2` (`lib.rs:1915`).
   - Per-file `peel_pays` (`lib.rs:1590-1603`): accepts peel if `peeled_est * 100 <= raw_est * margin_pct + 6400`, with **inflated margins**: `PDF = 125%`, `ZIP = 125%`, `TAR = 105%`, `DEFLATE/zlib = 90%`. PNG checks only `rans(recipe) <= raw/4 + 256` (`lib.rs:1620`) — never checking pixel+filter size! JPEG checks `DctAdaptive`/`DctSpatial` estimate `< raw_bytes.len()` (`lib.rs:1657-1686`).
   - Archive-level Never-Bloat (`lib.rs:3285-3309`) fires **only if `archive_bytes > raw_input_bytes`** (never compares `peel_on` vs `peel_off` when `archive_bytes <= raw_input_bytes`!).
3. **Chunking & Dedup (`lib.rs:223-256, 1354-1409, 1463-1511`):**
   - Post-peel FastCDC: `MIN = 16 KiB`, `AVG ≈ 64 KiB` (`AVG_MASK = 0x0000_FFFF_0000_0000`), `MAX = 256 KiB`.
   - Exact SHA-256 dedup map across unique chunks (`lib.rs:1365-1369`). No delta/similarity dedup inside `prism pack`!
4. **Stream Classification & Solid Bucket Clustering (`lib.rs:296-335, 372-398, 1214-1271`):**
   - `8` disjoint buckets (`SemiStructuredText`, `ProseAndCode`, `ImagePixels`, `TypedNumericBinary`, `ExecutableCode`, `ReplayResiduals`, `GenericBinary`, `JpegDctGrid`).
   - **Misclassification bug #1:** `classify_payload` (`lib.rs:309-317`) puts *any* source file (`.rs`/`.js`/`.ts`/`.go`/`.c`) with `>= 6%` `{ } , : < >` into `SemiStructuredText`, splitting codebases across separate buckets (e.g., `26.6%` of `crates/` quarantined away from the other `73.4%`!).
   - **Misclassification bug #2:** `detect_numeric_stride` (`lib.rs:372-398`) fails on noisy `<f8` float arrays (`hard_single_file/blob.bin`) because byte-wise strided diff doesn't drop `>= 22%`.
   - **Cluster flush / sorting locality:** Each bucket seals as soon as `bucket_bytes + bytes.len() > cluster_target` (`2 MiB` fast, `4 MiB` balanced/dense, `256 KiB` seekable; `8` items max for `JpegDctGrid`). `items.sort_by_key(|it| (it.group_simhash, it.origin_group, it.seq_in_group, it.chunk_id))` (`lib.rs:1226`) runs **only within the already-filled 4 MiB bucket**, never across the archive!
   - **PNG `Paeth2D` killer bug (`lib.rs:1240-1245`):** Mixing two PNGs with different `(bpp, stride)` in one `ImagePixels` cluster zeroes `single_hint = None`, completely disabling `Paeth2D`!
5. **Cluster Encoding (`lib.rs:510-858`):**
   - Runs `prism-vm` only: `FieldLz` (`MAX_OFFSET = 16 MiB` at `lz.rs:38`, capped in practice by the `4 MiB` cluster size!), `Rans4x8`, `ContextRans`, plus the simple pre-transforms (`Transpose`, `Delta`, `FloatPlane(4)` hardcoded f32 only — never f64!, `XorPrev(8)`, `RleZero`, `BcjX86`, `BcjArm64`, `StitchMask`, `Paeth2D`, `DctSpatial`, `DctAdaptive`).
6. **Parity & Index & Footer (`lib.rs:1330-1337, 1963-2027`):**
   - `--parity` keeps a **single global XOR stripe** sized to the **largest single compressed cluster** (`parity_stripe.len() = max_i compressed_len_i`). On archives with few clusters, parity explodes (`+67.4%` on `crates/`, `+35.8%` on `ordinary_folder`!).
   - `ArchiveIndex` (`prism-vm/src/archive_reader.rs:680-711`) serializes `clusters`, `chunks`, and `files` (`path`, `original_size`, `mode`, `mtime`, **raw 32-byte `sha256`**, `FileFormula`), compressed with `encode_basic_frame(&index_raw, chain_limit.min(64))` (`lib.rs:1989`).
   - Also note latent unpack bug at `lib.rs:3596`: `total_cluster_raw <= 64 * 1024 * 64` is **`4 MiB`**, NOT `64 MiB` as the comment claims (`lib.rs:3322`)!

---

## 3. Stronger Codecs Already Inside `prism-lzx` That `prism pack` Does NOT Use

All live in `crates/prism-lzx/src/v7/` (`44,996` LOC, pure safe Rust, `#![forbid(unsafe_code)]`, zero external deps):

| Module / Codec | Lines | What It Already Does | Wired into `prism pack`? |
|---|---:|---|---|
| `bwt_cm.rs` (`TransformId::BwtCm=10`) | `4,354` | LZP + SA-IS BWT (`<= 4 MiB`, 32 LF checkpoints) + 24-table alias rANS / EMA16 Range Coder / single-block `<= 8 MiB` LZRC | **NO** |
| `grammar.rs` (called by `bwt_cm.rs:3921-3980`) | `778` | `MODE_UTF8_CP` dense UTF-8 codepoint remap + `MODE_REPAIR` free-byte Re-Pair grammar (`<= 180` rules) | **NO** |
| `dense.rs` (`TransformId::LzDense=2`) | `2,131` | 16-entry short distance ring (`rep0..3`, `rep0±1..3`, `rep1±1..3`), `min_match=2`, **4-bit aligned offset low-bits FSE (`al`)**, ctx-modeled `cmd`/`of`, BT4 + LDM (`wlog <= 27`), dynamic block splitting | **NO** |
| `fast.rs` (`TransformId::LzFast=1`) | `3,572` | `DFast2` + L1D tANS/FSE + 4-way Huffman + table repeat | **NO** |
| `table_v2.rs` (`TransformId::TableV2=3`) | `4,663` | Columnar CSV/TSV/fixed-width codec (`CONST`, `COPY`, `PREFIX`, `EQ_MASK`, `TYPED`, `NULLABLE`, `DICT`, `DICT_RLE`, timestamps) | **NO** |
| `records.rs` (`TransformId::Records=4`) | `2,089` | Schema-free JSONL/NDJSON/log line-template columnarizer | **NO** |
| `numeric_vec.rs` (`TransformId::NumericVec=5`) | `2,112` | Width-2/4/8 auto-detect, 64 KiB blocks, delta1/delta2/XOR/rotl1-float-XOR + ALP | **NO** |
| `tensor.rs` (called by `numeric_vec.rs:1884`) | `2,682` | Bit-exact BF16/FP16/FP32/FP64, `.safetensors`, `.npy` plane-split codec | **NO** |
| `col_entropy.rs` (called by table/records/num) | `2,493` | Adaptive tANS (`TLOG 8..11`), `QUAD2`/`PAIR4`, RLE-zero, O1 ctx-tANS | **NO** |
| `raster_v2.rs` (`TransformId::RasterV2=6`) | `6,474` | Palette+2D-RLE+rANS + spatial predictor + gradient-context Golomb-Rice (PGM/PPM/BMP/TGA) | **NO** |
| `audio.rs` (`TransformId::Audio=7`) | `3,475` | Lossless PCM (WAV/AIFF/AU): stereo M/S/L/S/R/S, wasted-LSB, Levinson-Durbin integer LPC (1..12) + partitioned Golomb-Rice | **NO** |
| `bcj.rs` (`TransformId::BcjLz=8`) | `1,699` | Section-aware x86-64 (`E8/E9/0F8x/RIP-rel`), ARM64 (`BL`/`ADRP`), WASM v1/v2, RISC-V | **NO** (only naive non-section `BcjX86`/`BcjArm64`) |
| `text_v2.rs` (`TransformId::TextV2Lz=9`) | `1,323` | Single-pass UTF-8 remap, unused-byte word dict, soft-wrap/indent folding | **NO** |

*(Note: `PV7P v2` in `prism-vault/src/v7_pack.rs` wraps `prism-lzx::v7` into 4 semantic buckets, so `prism vault snapshot --ultra` reaches these codecs, while `prism pack` does not — and `PV7P v2`'s header-prefix breaks offset-0 magic detection.)*

---

## 4. Exact `.pzm` Byte-Ledger Results (100% Byte-Accounted)

### 4.1 Starter Trio + Engineering Controls (`target/archive-fixtures/starter_v1/`)

| Dataset (Raw Bytes, Files) | Mode | Total Bytes | Ratio % | vs `dense` | Exact Key Breakdown (from `byte_ledger.json`) |
|---|---|---:|---:|---:|---|
| **`ordinary_folder`** (`25,028,232 B`, `59`) | `pack fast` (L1) | `6,994,857` | `27.95%` | `+29.58%` | `rans4x8` `5,124,418` (`73.3%`), **raw `dist_bits` `1,858,979` (`26.6%`)**, index `7,544` |
| | `pack seekable` (L4) | `5,871,976` | `23.46%` | `+8.78%` | `compressed` `4,819,905` (`82.1%`), **raw `field_lz` `1,029,332` (`17.5%`)**, recipes `14,298`, index `8,405` |
| | `pack balanced` (L6) | `5,664,292` | `22.63%` | `+4.93%` | `compressed` `4,100,759` (`72.4%`), **raw `dist_bits` `1,554,878` (`27.4%`)**, index `7,216` |
| | `pack dense` (L9) | `5,398,100` | `21.57%` | `0.00%` | `compressed` `4,110,625` (`76.2%`), **raw `dist_bits` `1,279,126` (`23.7%`)**, index `7,217` |
| | `pack dense --parity` | `7,332,287` | `29.30%` | **`+35.83%`** | **`parity_stripe` `1,934,175` (`26.4%`)** = 1× largest cluster (`TypedNumericBinary`) |
| | `vault --ultra` (`PV7P v2`) | `5,726,819`* | `22.88%` | `+6.09%` | *Excludes `89,322 B` vault sidecars (`manifest`+`index`+`sim`+`stat_cache`). |
| | **`tar \| compress --v7` (L3)** | `6,471,036` | `25.85%` | `+19.88%` | `tid=1` (`LzFast`), incl. `214,904 B` tar headers |
| | **`tar \| compress --ultra` (L9)** | **`5,120,728`** | **`20.46%`** | **`-5.14%`** | `tid=10` (**`BwtCm`**), incl. `214,904 B` tar headers |
| | **`tar \| compress --v7 -l 22`** | **`5,108,718`** | **`20.41%`** | **`-5.36%`** | `tid=10` (**`BwtCm`**), incl. `214,904 B` tar headers |
| **`hard_single_file`** (`2,490,992 B`, `1`) | `pack fast` (L1) | `2,080,690` | `83.53%` | `+2.02%` | `rans4x8` `2,076,293` (`99.8%`), raw `dist_bits` `3,961`, index `266` |
| | `pack balanced` (L6) | `2,048,232` | `82.23%` | `+0.43%` | `truectx_hi4` `1,929,212` (`94.2%`), `rans4x8` `82,764`, `ctx_mag16` `35,889` |
| | `pack seekable` (L4) | `2,046,387` | `82.15%` | `+0.34%` | `12` clusters (beats `balanced`!) |
| | `pack dense` (L9) | `2,039,455` | `81.87%` | `0.00%` | `ctx_mag16` `1,988,893` (`97.5%`), `rans4x8` `47,526`, raw `dist_bits` `2,615` |
| | `vault --ultra` (`PV7P v2`) | `2,043,764`* | `82.05%` | `+0.21%` | Prepended dir table broke `.npy` offset-0 probe! (*Excl. sidecars) |
| | **`compress --v7` (L3/L9/L22)** | **`1,941,411`** | **`77.94%`** | **`-4.81%`** | `tid=5` (**`NumericVec`/`Tensor`**) — beats `pack dense` by `-98,044 B` even at L3! |
| | **`tar \| compress --ultra`** | `1,946,713` | `78.15%` | `-4.55%` | `tid=5` (`NumericVec`/`Tensor`) incl. tar header |
| **`already_compressed`** (`26,794,249 B`, `30`) | `pack fast` (L1) | `25,891,097` | `96.63%` | **`+10.83%`** | **WORSE than `seekable`!** `Identity` `12,294,188` (`47.5%`), raw `lits` `6,349,592` (`24.5%`), raw `dist_bits` `1,328,627` (`5.1%`) |
| | `pack seekable` (L4, no peel) | `25,438,575` | `94.94%` | `+8.89%` | `Identity` `15,967,680` (`62.8%`), raw `lits` `4,166,108` (`16.4%`) |
| | `tar \| compress --ultra` | `25,093,428` | `93.65%` | `+7.42%` | `tid=2` (`LzDense`) `20.93 MB` + `tid=0` (`Raw`) `4.16 MB` |
| | `pack balanced` (L6, `54` peeled) | `24,180,389` | `90.24%` | `+3.51%` | `Identity` `8,216,946` (`34.0%`), raw `field_lz` `2,016,439` (`8.3%`), `ReplayResiduals` `907,876` |
| | `pack dense` (L9, `55` peeled) | **`23,360,861`** | **`87.19%`** | `0.00%` | `compressed` `17,519,603` (`75.0%`), `Identity` `4,149,545` (`17.8%`), raw `field_lz` `1,634,010` (`7.0%`), `ReplayResiduals` `1,010,260`, index `42,850` |
| | `vault --ultra` (`PV7P v2`) | `24,464,200`* | `91.30%` | `+4.72%` | *Excludes `691,421 B` sidecars (`manifest` `145 KB` + `index` `321 KB` + `sim` `222 KB` + `stat` `3 KB`)! |

### 4.2 Additional Smoke Controls (`crates/` and `containers/`)

| Control Set | `pack fast` | `pack balanced` | `pack dense` | `pack seekable` | `tar \| compress --ultra` | `brotli -q 11` / `xz -9e` (ref) |
|---|---:|---:|---:|---:|---:|---:|
| `pzm-archive/crates` (`5,149,237 B`, `143` files) | `1,440,642` | `1,050,767` | `937,130` | `1,140,440` | **`871,322`** (`BwtCm`) | `863,882` / `868,784` |
| `containers/` (`9,117,878 B`, `7` files) | — | — | `7,545,638` | **`7,439,134`** (no peel!) | **`7,264,767`** (`LzDense`) | — |

On `crates/`, `raw_field_lz_m2_dist_bits` alone consumed **`439,479 B` (`41.82%`)** of `crates_balanced.pzm` and **`340,702 B` (`36.36%`)** of `crates_dense.pzm`! Adding `--parity` bloated `crates_dense` from `937,130 B` to `1,568,758 B` (`+67.4%`).

### 4.3 `ArchiveIndex` Uncompressed Composition (`byte_ledger.json`)

| Archive | Disk Index | Raw Index | `cluster_table` | `chunk_table` | `file_paths` | `file_fixed_meta` (incl. `32 B` SHA-256/file) | `file_formulas` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ordinary_folder_dense.pzm` (`59` files, `413` chunks) | `7,217 B` | `8,140 B` | `121 B` | `3,075 B` | `1,594 B` | `2,533 B` (`1,888 B` hashes) | `816 B` (`DirectChunks`) |
| `crates_dense.pzm` (`143` files, `169` chunks) | `8,562 B` | `11,861 B` | `40 B` | `1,178 B` | `4,063 B` | `6,082 B` (`4,576 B` hashes) | `496 B` (`DirectChunks`) |
| `already_compressed_dense.pzm` (`30` files, `4,011` chunks) | `42,850 B` | `53,464 B` | `792 B` | `26,526 B` | `868 B` | `1,294 B` (`960 B` hashes) | `23,983 B` (`Spliced` `13,875` + `PeeledZip` `8,571` + `PeeledPdf` `1,039`) |

---

## 5. Top 5 Largest Remaining Byte Costs & Exact Decisions Causing Losses

1. **Uncompressed `FieldLz` `dist_extra_bits` + weak LZ/entropy core (`22.85%–41.82%` of text/code archives!):**
   - `ordinary_folder_dense.pzm`: `1,279,126 B` (`23.70%`) uncompressed `dist_bits`; `ordinary_folder_balanced.pzm`: `1,554,878 B` (`27.45%`); `crates_balanced.pzm`: `439,479 B` (`41.82%`); `already_compressed_dense.pzm`: `1,634,010 B` (`6.99%`).
   - **Cause:** `prism-vm/src/lib.rs:538` only tries order-0 byte `Rans4x8` on bit-packed `dist_extra_bits`, lacks `dense.rs`'s 4-bit aligned offset low-bits table, lacks `min_match=2` and the 16-entry `rep±1..3` short distance ring, caps clusters at `4 MiB` (vs `64–256 MiB` solid windows in `7zz`/`xz`), and only has 16 coarse fixed `ContextRans` buckets (`rans.rs:21-102`). **Prism's own `BwtCm` already cuts `ordinary_folder` by `-289 KB` and `crates/` by `-66 KB` with zero new codec research.**

2. **Disconnected domain codecs (`prism-lzx::v7`) + broken `StreamClass` routing & cluster-local sorting:**
   - `ordinary_folder_dense.pzm` spends **`1,934,175 B` (`35.83%` of archive!)** on just `2,726,620 B` of WAV+BMP (`70.9%` ratio!) in `TypedNumericBinary`, with **zero `audio.rs` LPC** and **zero `raster_v2.rs`**.
   - `7.60 MB` CSV + `5.77 MB` JSON + `780 KB` logs + `2.36 MB` HTML get **zero `table_v2.rs`**, **zero `records.rs`**, **zero `text_v2.rs`**, and **zero `bwt_cm.rs`**.
   - `hard_single_file/blob.bin` loses **`+98,044 B` (`+5.05%`)** because `detect_numeric_stride` (`lib.rs:372-398`) misses `<f8` arrays, `FloatPlane` hardcodes width `4` (`lib.rs:676`), and `prism-lzx::v7::tensor` is unlinked.
   - `classify_payload` (`lib.rs:309-317`) misclassifies `{ } , : < >` source code as `SemiStructuredText` (fracturing `crates/` and `ordinary_folder`), `seal_bucket` (`lib.rs:1226`) sorts only inside each `4 MiB` bucket rather than globally across the folder, and `lib.rs:1240-1245` drops `Paeth2D` hints whenever two PNGs of different `(bpp, stride)` share a cluster (completely disabling `Paeth2D` on both `ImagePixels` clusters in `already_compressed_dense.pzm`: `5.73 MB -> 1.07 MB`).

3. **Heavy, unmodeled container replay recipes (`ReplayResiduals` = `1,010,260 B` = `4.32%` of `already_compressed_dense.pzm`):**
   - `already_compressed_dense.pzm` generates **`2,859,155 B` raw** of replay/gap/filter data (`pdf_stream_recipe` `1,633,491 B`, `zip_deflate_recipe` `491,483 B`, `deflate_recipe` `328,309 B`, `png_recipe` `197,032 B`, `jpeg_recipe` `122,119 B`, `zip_gap_blob` `83,677 B`, `png_filters` `3,044 B`) → **`1,010,260 B` on disk (`35.3%`!)**.
   - **Cause:** `peel_raw_deflate` (`prism-peel/src/lib.rs:603-686`) emits byte-aligned varint/tag token residuals against only `11` fixed `PREDICTOR_PROFILES` (`deflate_replay.rs:41-53`), dumps all container types together into one `ReplayResiduals` bucket, does zero cross-stream encoder-decision modeling (e.g., inferring zlib/libdeflate/Office parameters across sibling PDF/ZIP streams!), and compresses residuals with `FieldLz` + `rANS` instead of arithmetic/context modeling.

4. **Coarse, biased peel gating + missing recursive/modern container peelers + mixed-entropy buckets:**
   - `peel_pays` (`lib.rs:1590-1603`) uses inflated margins (`125%` PDF/ZIP, `105%` TAR) and ignores cross-file/recipe interaction, while PNG only tests `rans(recipe) <= raw/4 + 256` (`lib.rs:1620`). Archive-level Never-Bloat (`lib.rs:3285-3289`) only fires when `archive > raw`, **never** comparing peel-on vs peel-off — causing `containers/` `dense` (`7.55 MB`) to lose to `seekable` (`7.44 MB`, no peel!) and `already_compressed_fast` (`25.89 MB`) to lose to `seekable` (`25.44 MB`) by `+452 KB`!
   - `control_csprng.bin` (`2.10 MB`) and unpeeled `dive_linux_amd64.tar.gz` (`4.03 MB`) mix with compressible payloads inside `GenericBinary` (`cl 0` `3.12 MB @ 74.7%`, `cl 2` `2.06 MB @ 49.7%`, `cl 3` `4.15 MB Identity`), degrading match-finding and entropy tables. `tar.gz` does not recursively peel the inner `.tar` (`lib.rs:1858-1860`).
   - Also note `peel_jpeg_v2_verified` handles `SOF0`/`SOF1`/`SOF2` only; `already_compressed_dense` emits `11,328 B` of `DagRecipe` overhead across `20` `JpegDctGrid` clusters (`132 B` quant-table params repeated per band at `lib.rs:440-445`).

5. **Global single-stripe parity bloat & verbose metadata/index encoding:**
   - `--parity` (`lib.rs:1330-1337, 1970-1977`) allocates one XOR stripe equal to the **single largest compressed cluster**: `+1,934,175 B` (`+35.83%`) on `ordinary_folder_dense` and `+631,616 B` (`+67.40%`) on `crates_dense`.
   - `ArchiveIndex` stores raw incompressible `32 B` SHA-256 per file (`file_fixed_meta_raw` = `6,082 B` on `crates_dense`, causing `87.7%` of the index frame to drop to uncompressed `FieldLz` slices!) and verbose `Spliced`/`PeeledZip` formulas (`23,983 B` raw formulas + `26,526 B` chunk table on `already_compressed_dense`, `6.6×` larger index than `seekable`). On `ordinary_folder_seekable`, `120` clusters create `14,298 B` of `DagRecipe` headers (`0.24%`).
   - *(Note on `prism pack` metadata loss vs Mac safety — full audit owned by `@arch-verifier`: `prism pack` currently drops xattrs, resource forks, Finder tags, ACLs, hardlinks, uid/gid, and sub-second timestamps, which real future Mac-safe archives must also budget honestly.)*

---

## 6. Verification & Hygiene Checks

- `pzm_byte_ledger.py` asserted `sum(ledger_exact_bytes) == file_size` and zero overlapping/uncovered slices across all `13` Starter Trio `.pzm` files + `5` `crates/` `.pzm` files + `crates_enc.pzm` (encrypted + parity) + `containers_dense.pzm` (`20/20` exact byte accounting, `OK=True`).
- `target/release/prism verify` confirmed `59/59`, `1/1`, `30/30` SHA-256 integrity on `ordinary_folder_dense.pzm`, `hard_single_file_dense.pzm`, and `already_compressed_dense.pzm`.
- Zero edits to `crates/`, `pzm-review/`, or `pzm-docs/`. Zero model weights downloaded.
