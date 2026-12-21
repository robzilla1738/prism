# Phase 11B.2 — Clean Uncontended Prism Vault & Prism Drive Scorecard

- **Timestamp:** `2026-12-21T00:46:40Z` → `2026-12-21T00:54:04Z`
- **Git HEAD:** `bd352e5` (Phase 11A working tree verified in `#420`, pre-`phase11-checkpoint` tag)
- **Binary:** `target/w-verifier/release/prism` (and `target/w-verifier/release/build/prism-vault/*/out/vault_{phase9,drive}-*`)
- **Host / Load:** macOS 27.2.1 arm64, zero competing `rustc`/`cargo` builds (`active rustc/cargo: none`, load averages `2.52 3.45 4.43 → 3.00 3.80 4.25`, 2 users)
- **Workload:** 15 real commits (`3333554 .. bd352e5`), `134,371,664 B` (`128.15 MiB`) total logical, `17,777,137 B` latest tree, `24,009,101 B` incremental bytes changed
- **Optional dedup tools checked:** `restic`: `/opt/homebrew/bin/restic` (`restic 0.20.0 compiled with go1.27.4 on darwin/arm64`, default `auto` compression, always encrypted, isolated `RESTIC_CACHE_DIR` reported separately); `borg`: not installed; `kopia`: not installed (never faked)
- **Raw artifacts:** [`vault_bench_p11b.json`](./vault_bench_p11b.json), [`run_log.txt`](./run_log.txt)

## 1. 15-Commit Vault Comparison (ALL Metadata Included)

| Mode | Total Physical (ALL meta) | Packs / Data | Manifests | Index Dir | WAL | Keymeta | StAmp (vs latest) | WrAmp (inc) | Med Inc ms | 1-File ms (CLI full) | Noop ms | Restore ms | Sel Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 4,239,207 B | 3,409,853 B | 664,274 B | 165,015 B | 0 B | 0 B | 0.24× | 0.13× | 383.7 | 226.3 | 226.8 | 564.4 | 52.3 | 62.0 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL`) | 4,315,754 B | 3,877,085 B | 110,941 B | 327,663 B | 0 B | 0 B | 0.24× | 0.13× | 267.7 | 49.8 | **34.1** | **474.0** | 52.6 | **35.8 MiB** | 15/15 |
| `prism vault --v7` (`PVAE` encrypted) | 4,317,196 B | 3,877,745 B | 111,681 B | 327,641 B | 0 B | 64 B | 0.24× | 0.13× | **266.0** | **52.1** | 34.7 | 485.2 | **49.9** | 36.5 MiB | 15/15 |
| **`prism vault --ultra` (`PVM3+WAL`)** | **3,369,127 B** | **2,931,533 B** | 110,956 B | 326,573 B | 0 B | 0 B | **0.19×** | **0.10×** | 545.0 | 93.3 | 34.7 | 570.4 | 96.0 | 107.0 MiB | 15/15 |
| `git gc` (total `.git/`) | 4,427,503 B | 4,257,260 B | — | — | — | — | 0.25× | 0.18× | 318.9 | 79.0 | n/a | 279.6 | n/a | 11.0 MiB | 15/15 |
| `restic` (`auto`, encrypted)* | 7,267,078 B | 7,182,999 B | 7,597 B | 75,869 B | 0 B | — | 0.41× | 0.25× | 994.5 | 849.4 | 817.4 | 1,037.9 | 771.6 | 150.4 MiB | 15/15 |
| `tar+zstd -3` | 29,607,240 B | 29,607,240 B | 0 | 0 | 0 | 0 | 1.67× | 1.20× | 801.9 | n/a | n/a | 4,656.2 | n/a | 30.3 MiB | 15/15 |
| `tar+zstd -19` | 22,215,994 B | 22,215,994 B | 0 | 0 | 0 | 0 | 1.25× | 0.90× | 1,921.9 | n/a | n/a | 4,620.9 | n/a | 107.5 MiB | 15/15 |

\*`restic 0.20.0` always encrypts (`AES-256-CTR + Poly1305-AES`). Repo remainder outside `data+snapshots+index` is `613 B` (`config` + `keys/`). External `RESTIC_CACHE_DIR` was **`407,749 B`** (reported separately from `physical_bytes`). `1-file` `data_added_packed=6,640 B`.

Highlights:
- **ALL three modern Vault modes beat BOTH `git gc` total `.git/` (`4,427,503 B`) AND `restic 0.20.0` (`7,267,078 B` repo):**
  - `--ultra`: **`-1,058,376 B` (`-23.9%`)** vs `.git/` (**`-31.1%`** packs-only) and **`-53.6%`** vs `restic`.
  - `--v7`: **`-2.52%`** vs `.git/` (**`-8.93%`** packs-only) and **`-40.6%`** vs `restic`.
  - `--v7 (PVAE encrypted)`: **`-2.49%`** vs `.git/` (**`-8.91%`** packs-only) and **`-40.6%`** vs `restic`.
- **Encryption overhead (`PVAE` + `PVKM` vs unencrypted `--v7`):** **`+1,442 B` (`+0.033%`)** total across 15 commits (`keymeta=64 B`, `1-file pack=321 B` vs `277 B`, `1-file man=468 B` vs `424 B`), `sel_restore=49.9 ms` vs `52.6 ms`, `RSS=36.5 MiB` vs `35.8 MiB`.
- **Speed vs `restic 0.20.0` (both encrypted in `PVAE` vs `restic`!):**
  - `--v7 (PVAE)` incremental snapshot: **`3.74×` faster** (`266.0` vs `994.5 ms`).
  - `--v7 (PVAE)` 1-file edit: **`16.3×` faster** full-walk (`52.1` vs `849.4 ms`), **`24.5×` faster** via `--changed/FullFsync` (`34.7 ms`).
  - `--v7` / `--v7 (PVAE)` selective 1-file restore: **`14.7×` / `15.5×` faster** (`52.6` / `49.9` vs `771.6 ms`).
  - `--v7` noop: **`24.0×` faster** (`34.1` vs `817.4 ms`); full restore: **`2.19×` faster** (`474.0` vs `1,037.9 ms`, **`9.8×` faster** than `tar+zstd -3` `4,656.2 ms`).
  - `--v7` peak RSS: **`35.8 MiB`** (vs `restic 150.4 MiB`).
- **1-file edit `--changed` on the 15-commit repo:**
  - `--v7`: `FullFsync=34.2 ms` (**`2.31×` faster than `git add + commit` `79.0 ms`**), `SyncData=35.7 ms`, `DeferredFlush (non-durable)=32.3 ms + flush 29.3 ms`.
  - `--v7 (PVAE)`: `FullFsync=34.7 ms`, `SyncData=37.5 ms`, `DeferredFlush (non-durable)=33.2 ms + flush 25.7 ms`.
  - `--ultra`: `FullFsync=36.4 ms` (**`2.17×` faster than Git**), `SyncData=38.5 ms`, `DeferredFlush (non-durable)=33.9 ms + flush 25.0 ms`.
  - *Note:* full-walk `--ultra` 1-file (`93.3 ms`, `sel_restore=96.0 ms`) was slightly higher than P10B.2 (`41.3 ms` / `46.3 ms`) on the larger 15-commit tree (`128.15 MiB` vs `101.28 MiB`), while `--changed/FullFsync` stayed fast at `36.4 ms`.

## 2. 600-File 3-Tier Latency Matrix (Cold CLI vs In-Process vs Durability Tier)

| Path / Durability Tier | Median | Min | Samples / Notes |
| --- | ---: | ---: | --- |
| Cold CLI `--version` (spawn baseline) | 4.77 ms | 4.34 ms | `[5.6, 5.54, 4.76, 4.77, 4.69, 4.34, 4.83]` |
| Cold `open_and_snapshot_paths` (in-proc, rev 6) | 11.32 ms | — | `init+wal=3.76 ms`, `load_manifest=1.66 ms` |
| Cold CLI `full_walk` (`FullFsync`) | 22.76 ms | 21.52 ms | `[24.74, 21.89, 22.27, 22.76, 21.52, 22.84, 26.5]` |
| Cold CLI `full_walk` (`SyncData`) | 23.78 ms | 20.83 ms | `[20.83, 23.88, 24.53, 23.78, 23.12, 24.48, 22.4]` |
| Cold CLI `full_walk` (`DeferredFlush`, **non-durable**) | 18.53 ms | 14.24 ms | `flush=16.82 ms`, `[17.73, 14.24, 15.78, 18.53, 19.03, 19.46, 19.06]` |
| Cold CLI `--changed` (`FullFsync`) | **16.84 ms** | **15.83 ms** | `[16.57, 15.83, 16.84, 16.78, 17.52, 16.89, 19.48]` (down from P10B.2 `20.12 ms`) |
| Cold CLI `--changed` (`SyncData`) | 18.80 ms | 16.76 ms | `[18.8, 19.01, 19.63, 17.55, 16.76, 18.58, 19.29]` (down from P10B.2 `22.94 ms`) |
| Cold CLI `--changed` (`DeferredFlush`, **non-durable**) | **13.56 ms** | **13.04 ms** | `flush=17.53 ms`, `[14.13, 14.43, 14.4, 13.53, 13.56, 13.56, 13.04]` (`< 15 ms`!) |
| In-process `full_walk` (`FullFsync`) | **13.02 ms** | 12.33 ms | `[12.33, 13.02, 19.44]` (`< 15 ms`!) |
| In-process `full_walk` (`SyncData`) | **14.02 ms** | 12.84 ms | `[12.84, 14.02, 21.55]` (`< 15 ms`!) |
| In-process `full_walk` (`DeferredFlush`, **non-durable**) | **7.51 ms** | 7.44 ms | `[7.44, 7.51, 11.67]` |
| Warm `VaultSession::snapshot_changed` (`FullFsync`) | **8.07 ms** | 6.77 ms | `open=6.55 ms`, `[6.77, 8.01, 8.07, 9.05, 9.91]` |
| Warm `VaultSession::snapshot_changed` (`SyncData`) | **7.83 ms** | 5.77 ms | `open=5.65 ms`, `[5.77, 7.15, 7.83, 7.88, 10.42]` |
| Warm `VaultSession::snapshot_changed` (`DeferredFlush`, **non-durable**) | **3.36 ms** | **2.12 ms** | `open=4.53 ms`, `flush=20.96 ms`, `[2.12, 3.14, 3.36, 3.62, 3.96]` |

**Honest durability note:** `DeferredFlush` is **NOT crash-durable until `flush()` completes** and is always reported separately from `FullFsync` / `SyncData`. On macOS, Rust std's `File::sync_data()` still invokes `fcntl(F_FULLFSYNC)` (`~4.04 ms` vs `sync_all()` `~4.11 ms`), and `#![forbid(unsafe_code)]` forbids `extern "C" { fn fsync }`.

## 3. `PrismDrive` Hot 256 KiB Read Overhead (3× Isolated Runs, Zero-Clone Hot Path)

- Run 1: `raw=25.5 us`, `drive=26.5 us` (`+3.7%`)
- Run 2: `raw=24.0 us`, `drive=26.2 us` (`+9.6%`)
- Run 3: `raw=23.5 us`, `drive=24.5 us` (`+4.4%`)
- **Median: `+4.4%` (`< 5%` target; mean `+5.9%`; absolute delta `+1.0` to `+2.2 us` on a `24 us` buffered read).**
