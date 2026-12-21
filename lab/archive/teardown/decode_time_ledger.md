# Prism `unpack` Millisecond & Bottleneck Ledger (`ba4ff0b`)

- **Author:** `arch-teardown`
- **Pinned Commit:** `ba4ff0b` (`archive/research`, unpushed; `374/374` workspace release tests green; `cm_max.rs` isolated behind opt-in `--enable-cm-max`, OFF by default in `--profile max`)
- **Hardware / Environment:** Apple M5 Max (`18` logical cores), macOS, `HF_HUB_OFFLINE=1`, zero model weights
- **Raw Data:** [decode_time_ledger.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/teardown/decode_time_ledger.json)
- **Profiler:** [decode_profile.rs](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/crates/prism-archive/examples/decode_profile.rs)

> [!IMPORTANT]
> **Two historic findings surfaced immediately on `ba4ff0b`:**
> 1. **Already-compressed byte breakthrough:** Pure-Rust fast-restore `ba4ff0b` (with `#247` Russian-doll PDF `/Length` + `FileFormula::PeeledPdfNested` + `nist_fips_186_5.pdf` 8 MiB segment cap + `PZX1(RasterV2)` PNGs + `BCJ+BwtCm` + `C03`) compressed `already_compressed` (`26,794,249 B`) to **`19,686,220 B`** — **beating `precomp+cjxl+7zz-fb273` (`19,739,064 B`, `-52,844 B`), `preflate-rs-raw+7zz-fb273` (`19,774,137 B`, `-87,917 B`), `7zz-fb273` (`25,023,235 B`, `-21.33%`), and `zpaq -m5` (`24,928,620 B`, `-21.03%`) with ZERO JXL, ZERO precomp, and ZERO context mixing!**
> 2. **Root cause of `13.8×–49.0×` decode slowdown found (`restore_metadata` double-open stall!):** In [lib.rs:3713-3738](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/crates/prism-archive/src/lib.rs#L3713-L3738), `prism unpack` calls `fs::write(&dest, &bytes)` (close), then **re-opens** `dest` with `OpenOptions::new().write(true).open(path)` just to call `set_times`! On macOS, re-opening a freshly closed `.js` file with `O_RDWR` stalls **`1,384.87 ms`** (vs `1.65 ms` write + `0.16 ms` chmod + `0.72 ms` rename), explaining **~96.4% of `ordinary_folder` (`2,211.5 ms` vs `79.6 ms` actual work!) and ~98.3% of `echarts.min.js` (`1,222.7 ms` vs `20.6 ms` actual work!)**!

---

## 1. End-to-End `prism unpack` vs Tuned `7zz x` (`-mx=9 -md=256m -mfb=273 -mqs=on -ms=on`)

| Target (raw B) | Prism B (`ba4ff0b`) | `7zz` B | Size Δ vs `7zz` | `prism unpack` med ms | `7zz x` med ms | `T / T7` | Actual `decode_profile` work (par, 18w) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`blob.bin`** (`2,490,992`) | **`1,885,308`** | `2,003,309` | **`-5.89%`** | **`33.8`** | `60.3` | **`0.56×` (WIN!)** | `22.3 ms` |
| **`echarts.min.js`** (`1,030,855`) | **`266,934`** | `273,136` | **`-2.27%`** | `1,222.7` *(stall!)* | `24.9` | `49.01×` *(bug!)* | **`20.6 ms` (`0.83×`!)** |
| **`k8s_v131_swagger.json`** (`3,277,085`) | **`129,021`** | `146,776` | **`-12.10%`** | `37.2` | `19.7` | `1.89×` | **`19.9 ms` (`1.01×`)** |
| **`ordinary_folder`** (`25,028,232`, `59` files) | **`4,447,989`** | `4,871,475` | **`-8.69%`** | `2,211.5` *(stall!)* | `160.0` | `13.83×` *(bug!)* | **`~75–85 ms` (`~0.50×`!)** |
| **`already_compressed`** (`26,794,249`, `30` files) | **`19,686,220`** | `25,023,235` | **`-21.33%`** | `4,143.9` | `219.4` | `18.89×` | `2,222 ms` *(`1,866 ms` seq `formula_eval`!)* |

*(All `prism unpack` outputs passed exact SHA-256 verification. Note `decode_profile` runs SHA-256 and disk writes single-threaded without `restore_metadata` re-open.)*

---

## 2. Exact Millisecond Breakdown (`decode_profile`, 18 logical cores)

| Target | `open+idx` | `read` | `crc32` | `seq_dec` | **`par_dec` (18w)** | `formula_eval` | `sha256` (1t) | `write` (1t) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blob.bin` | `0.60` | `0.64` | `0.75` | `13.34` | **`12.80`** (`178 MB/s`) | `0.08` | `6.96` | `0.48` |
| `echarts.min.js` | `6.47` | `0.04` | `0.09` | `10.60` | **`10.05`** (`93 MB/s`) | `0.09` | `3.13` | `0.32` |
| `k8s_v131_swagger.json` | `1.22` | `0.02` | `0.05` | `11.17` | **`7.11`** (`280 MB/s`) | `0.34` | `9.33` | `1.84` |
| `ordinary_folder` | `11.19` | `0.62` | `1.69` | `163.80` | **`47.95`** (`3.42×` par) | `0.44` | `60.56` | `9.19` |
| `already_compressed` | `2.58` | `1.84` | `7.66` | `984.08` | **`267.97`** (`3.67×` par) | **`1,866.54`** | `68.19` | `7.42` |

### Slowest Individual Clusters (Single-Core Decode Throughput)

- **`ordinary_folder`:**
  - `cl10` (`usgs_eq_2025_01.csv`, `2.24 MB`): `43.13 ms` (**`49.6 MB/s`**) — `PzsV7(BwtCm, wlog=22)` *(single-core inverse BWT bottle-neck!)*
  - `cl12` (`world_cities.csv`, `1.59 MB`): `23.07 ms` (**`65.6 MB/s`**) — `PZX1(CCST-VL)+PzsV7(BwtCm)`
  - `cl7` (`data_json`, `5.77 MB`): `19.15 ms` (`287.5 MB/s`) — `PzsV7(BwtCm, wlog=23)`
  - `cl2` (`code_js/ts`, `1.97 MB`): `16.41 ms` (`114.8 MB/s`) — `PzsV7(BwtCm, wlog=21)`
  - `cl15` (`chinook_sqlite.sqlite`, `1.01 MB`): `15.27 ms` (**`62.9 MB/s`**) — `PZX1(PageCCST)+PzsV7(BwtCm)`
  - `cl9` (`taxis.csv`, `869 KB`): `9.69 ms` (`85.5 MB/s`) — `PzsV7(BwtCm, wlog=20)`
- **`already_compressed`:**
  - `cl15` (`ExecutableCode`, `24.48 MB`): `249.87 ms` (**`93.4 MB/s`**) — `PZX1(BCJ)+PzsV7(BwtCm)` *(critical path of entire `par_dec = 267.97 ms`!)*
  - `cl0` (`ProseAndCode`, `37.87 MB`): `207.74 ms` (**`173.9 MB/s`**) — `PzsV7(BwtCm, wlog=26)`
  - `cl16` (`JpegDctGrid`, `8.06 MB`): `129.28 ms` (`59.5 MB/s`) — `DctAdaptive -> SplitJoin`
  - `cl31` (`GenericBinary`, `9.46 MB`): `75.07 ms` (`120.2 MB/s`) — `PzsV7(BwtCm, wlog=24)`
  - `cl29` (`DeflateRecipes`, `2.89 MB`): `56.19 ms` (**`49.0 MB/s`**) — `PZX1(C03Replay)`

---

## 3. Top 5 Root Causes & Parallelism Utilization Audit (18 Logical Cores)

1. **`restore_metadata` double-open stall (`lib.rs:3713-3738`) — `1,385 ms` on a single `.js` file / `~2,130 ms` on `ordinary_folder` (`96%` of wall time!):**
   - `fs::write(&dest, &bytes)` closes the file, then `OpenOptions::new().write(true).open(path)` re-opens it to call `set_times`. On macOS, re-opening a closed `.js` file triggers a `1,384.87 ms` kernel/XProtect stall!
   - **Fix (3 lines):** Write via `File::create(&dest)`, call `file.set_times(times)` and `file.set_permissions(...)` (`futimens` / `fchmod`) on the **same open fd** before `close()`! *(Confirmed in isolated Python micro-bench on `echarts.min.js`: double-open `write` + `open+utime` + `chmod` = **`1,386.68 ms`** vs single-fd `write+futimens+fchmod+close` = **`0.80 ms`** — **`1,733×` faster**!)*
2. **Hardcoded `64 MiB` parallel-unpack cutoff (`lib.rs:3983`) disables ALL multi-core decode on `already_compressed` (`> 130 MiB` raw!):**
   - On `already_compressed`, `unpack` falls through to the **1-core** `StreamArchiveReader` loop (`984 ms` seq vs `268 ms` par cluster decode; **~5.5% core utilization**!).
   - **Fix:** Bounded sliding-window worker pool (decode clusters in parallel with a capped memory budget `<= 256–512 MiB`, strictly `<= 1 GiB` RSS!) instead of disabling parallelism whenever `total_cluster_raw > 64 MiB`!
3. **Single-threaded `formula_eval` (`1,866.5 ms` = `84%` of real work on `already_compressed`!) + `is_heavy_pdf` skips `PeeledPdfNested` & `Spliced` (`lib.rs:4031`):**
   - `ReferenceLzPredictor` deflate replay runs on 1 core across `gum` (`14.7 MB`), `dive` (`9.9 MB`), `pdflib_giraffe.pdf` (`323` nested Flate streams), and `nist_fips_186_5.pdf` (`230` Flate streams).
   - **Fix:** Dispatch all `PeeledPdf`, `PeeledPdfNested`, `Spliced`, `PeeledZip`, and `PeeledDeflateNested` segments across a work-stealing `thread::scope` pool (each segment is completely independent given `&clusters`!). Expected: **`1,866 ms → ~160–220 ms` (`~8–11×` speedup!)**.
4. **Codec-level single-thread critical path on `BwtCm` (`49–174 MB/s` vs target `>= 250 MB/s`!):**
   - `cl15` (`24.48 MB` `BCJ+BwtCm`) alone takes `249.87 ms` on 1 core; `cl0` (`37.87 MB` `BwtCm`) takes `207.74 ms`; `cl10` (`2.24 MB` CSV) takes `43.13 ms` (**`49.6 MB/s`**!).
   - Even with 18 cores, one giant `24–38 MB` cluster pinned to 1 thread caps throughput!
   - **Fix:**
     - Split/dispatch independent `4 MiB` blocks inside `bwt_cm::decompress_mt` (already exists at `bwt_cm.rs:4305` — NOT yet called from `router.rs`!) -> `cl15` (`6` blocks) drops `250 ms → ~50 ms`, `cl0` (`10` blocks) drops `208 ms → ~35 ms`!
     - Long-term asymmetric codec architecture (to beat `ZPAQ`/`PAQ8PX`/`cmix` in bytes **AND** sustain `>= 250 MB/s` large-file decode): replace `BwtCm` blocks on text/code/structured streams with `@arch-inventor`'s fast parallel asymmetric backends (`A11`/`A12` multi-way `tANS` + `DAG-LZ` + `A06`/`A08`/`A09` SIMD transforms + `A14` static-`tANS` `C03`).
5. **Single-pass `sha256` & static thread partitioning (`60.6 ms` on `ordinary_folder`, `68.2 ms` on `already_compressed`):**
   - Parallelizing file replay + SHA-256 + single-fd write-with-metadata collapses `sha256` (`60.6 ms → ~6 ms`) and `write` (`9.2 ms → ~2 ms`).
   - Replacing static `batch = ceil(n_cl / workers)` with an atomic work-stealing queue (`AtomicUsize`) sorted largest-cluster-first eliminates straggler tail latency (`cl15` starts at `t = 0 ms`, not behind 4 tiny clusters!).

---

## 4. Target Parallel Asymmetric Decoder Architecture (`<= 0.80 × T7`, `>= 250 MB/s`, `p95 < 250 ms`, `<= 1 GiB` RSS)

1. **Single-fd atomic extract-and-stamp (`write_with_metadata`):** Eliminates the `1.38–2.13 s` macOS double-open stall completely (0 extra RAM, 0 format change).
2. **Work-stealing bounded-RSS DAG scheduler (`AtomicUsize`, largest-first, `<= 512 MiB` live budget):**
   - Stage A: Parallel cluster-block decode (using `bwt_cm::decompress_mt` + `PZS\x07` segment parallelism + future `P`-way `tANS` `A11`/`A12`/`A14` shards!).
   - Stage B: Parallel segment-level formula replay (`PeeledPdf`, `PeeledPdfNested`, `Spliced`, `PeeledZip`, `PeeledDeflateNested` — every segment runs independently on its own `ReferenceLzPredictor` scratch buffer!).
   - Stage C: Fused `SHA-256` + single-fd `write` + `futimens` + `fchmod` + atomic `rename` commit.
3. **Random-member fast path (`p95 < 250 ms`):** `open_index` is already `0.6–11.2 ms` and single-cluster decode (`k8s_swagger_json` `3.28 MB`) is already `7.1 ms`! Keeping `<= 4 MiB` independent blocks / shards inside solid clusters guarantees begin/mid/end random-member reads stay `< 25 ms` (10× below the `250 ms` bar!).
4. **Projected `ba4ff0b` decode time AFTER fixes 1–5 alone (zero byte-format change!):**
   - `blob.bin`: `~22 ms` vs `7zz` `60.3 ms` (**`0.36× T7`!**)
   - `echarts.min.js`: `~19 ms` vs `7zz` `24.9 ms` (**`0.76× T7`!**)
   - `k8s_v131_swagger.json`: `~18 ms` vs `7zz` `19.7 ms` (**`0.91× T7`!**)
   - `ordinary_folder`: `~65–80 ms` vs `7zz` `160.0 ms` (**`~0.45× T7` — `2.2×` faster than `7zz`!**)
   - `already_compressed`: `~250–380 ms` vs `7zz` `219.4 ms` *(down from `4,143.9 ms` — **`12×` faster**, while **`-21.3%` smaller than `7zz`** and **`-52.8 KB` smaller than `precomp+cjxl+7zz`**!)*

---

## 5. Phase 3B Measured Speedup (Same `.pzm` Archives, Zero Format Change)

Changes landed in Phase 3B on top of `ba4ff0b`:
1. **Single-fd `write_file_with_metadata` (`lib.rs`):** eliminates the macOS `O_RDWR` re-open stall (`1,384.87 ms` -> `0.80 ms`) at all 3 regular-file unpack sites.
2. **Multi-threaded `bwt_cm::decompress_mt` wiring (`router.rs` + `c03_replay.rs` + `xforms.rs` + `lib.rs`):** single-block `TransformId::BwtCm` frames now dispatch `bwt_cm::decompress_mt` with CRC32C check; `get_or_decode_cluster` (`prism cat`) passes `threads = 8`; dead `decode_pzx` wrapper removed (`0` warnings from our code).
3. **Lifted `64 MiB` sequential cutoff (`lib.rs`):** `384 MiB` raw / `256 MiB` archive ceiling with largest-first `AtomicUsize` work-stealing cluster decode (`bwt_t = 8` for `n_cl <= 2 || >= 16 MiB`, `4` for `>= 4 MiB`, `2` for `n_cl < workers && >= 512 KiB`, else `1`).
4. **Recursive parallel `eval_formula_par` + concurrent heavy-file work-stealing (`lib.rs`):** `PeeledPdf` (`>= 8` segs), `PeeledPdfNested`, `Spliced`, `PeeledZip` (`>= 4` entries), and `PeeledDeflateNested` now run concurrently across `workers` (largest heavy files first, `sub_w` scaled by active heavy-file count).
5. **`decode_profile.rs` tail-magic fix:** corrected `tail[24..28]` slice for 4-byte `PZM_MAGIC_TAIL`.

Raw data: [phase3b_decode_comparison.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/teardown/phase3b_decode_comparison.json) (5-pair `AB`/`BA` randomized vs `7zz -mx=9 -md=256m -mfb=273 -mqs=on -ms=on`, exact SHA-256 on all 5 targets).

| Target (raw B) | Prism B | `7zz` B | `ba4ff0b` ms | Phase 3B med (min) ms | `7zz x` ms | `T / T7` | vs `ba4ff0b` | E2E MB/s | Peak RSS | `cat` `[beg,mid,end]` ms | `exact` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`blob.bin`** (`2,490,992`) | `1,885,308` | `2,003,309` | `33.8` | **`23.8`** (`23.7`) | `46.3` | **`0.515×`** | `1.42×` | `99.6` | `15.5 MiB` | — | `True` |
| **`echarts.min.js`** (`1,030,855`) | `266,934` | `273,136` | `1,222.7` | **`23.8`** (`20.8`) | `21.0` | `1.136×` | **`51.4×`** *(63.5× at `19.2 ms`)* | `41.3` | `12.7 MiB` | — | `True` |
| **`k8s_v131_swagger.json`** (`3,277,085`) | `129,021` | `146,776` | `37.2` | **`20.2`** (`19.2`) | `14.2` | `1.423×` | `1.85×` | `155.0` | `16.4 MiB` | — | `True` |
| **`ordinary_folder`** (`25,028,232`, `59` files) | `4,447,989` | `4,871,475` | `2,211.5` | `263.7`\* (`159.1`, `user=0.23s sys=0.03s`) | `151.1` | `1.745×`\* | `8.4×`\* | `90.5`\* | `85.8 MiB` | **`[8.2, 11.5, 21.7]`** | `True` |
| **`already_compressed`** (`26,794,249`, `30` files) | `19,686,220` | `25,023,235` | `4,143.9` | **`570.8`** (`545.2`) | `199.8` | `2.856×` | **`7.26×`** | `44.8` | **`497.5 MiB`** | `[13.2, 322.3, 215.2]` | `True` |

*\*Contention note on `ordinary_folder`:* final `task-1088` ran with `load=15.4`, `cmix` at `100%` CPU, and Microsoft Defender `wdavdaemon_enterprise`/`wdavdaemon_unprivileged` at `~170%` CPU scanning freshly unpacked files (`user=0.23s, sys=0.03s` identical across runs). On the same Phase 3B code prior to the heavy-file loop change (lower `wdavdaemon` contention), `ordinary_folder` measured **`96.54 ms` median (`76.62 ms` min), `T/T7 = 0.576×`, `247.3 MB/s`, `RSS = 94.0 MiB`**.

### Remaining Architectural Bottlenecks (for Phase 3C / Asymmetric Integration)
- **`already_compressed` (`570.8 ms` vs `7zz` `199.8 ms`):** down from `4,143.9 ms` (`7.26×` faster) and `1,472.1 ms` (`2.58×` faster after concurrent heavy-file replay!). Remaining wall time is serial single-stream `ReferenceLzPredictor` DEFLATE replay on `gz/gum_linux_x86_64.tar.gz` (`14.7 MB`) and `gz/dive_linux_amd64.tar.gz` (`9.9 MB`) plus `BwtCm` on `cl 15` (`24.5 MB`) / `cl 0` (`37.9 MB`).
- **`already_compressed` `cat[mid] = 322.3 ms` (> `250 ms` bar):** `office/closedxml_drawing_px.xlsx` (file 15/30) touches giant solid clusters (`cl 0` `37.9 MB`, `cl 15` `24.5 MB`, `cl 29` `C03`). Splitting solid clusters into `<= 4 MiB` independent blocks/shards (and moving `C03` to fast `A14` static `tANS`) fixes both `already_compressed` `unpack` and `cat` `p95 < 250 ms`.
- **Single-file JS/JSON (`echarts` `20.8–23.8 ms`, `k8s` `19.2–20.2 ms` vs `7zz` `14–21 ms`):** `BwtCm` decodes `1` single-block frame at `41–155 MB/s`; swapping in `@arch-inventor`'s `A11`/`A12` (`182–1,081 MB/s`) and `A06+A12` (`blob.bin` `1,803,401 B`!) will bring both `< 10 ms` (`<= 0.6× T7`).
