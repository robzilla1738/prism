# Phase 10B.2 — Clean Uncontended Prism Vault & Prism Drive Scorecard

- **Timestamp:** `2026-12-20T23:47:36Z` → `2026-12-20T23:52:59Z`
- **Git HEAD:** `eff4651` (Phase 10A working tree verified in `#365`, pre-`phase10-checkpoint` tag)
- **Binary:** `target/w-verifier/release/prism` (and `target/w-verifier/release/build/prism-vault/*/out/vault_{phase9,drive}-*`)
- **Host / Load:** macOS 27.2.1 arm64, zero competing `rustc`/`cargo` builds (load averages `4.81 → 5.45`, 2 users)
- **Workload:** 15 real commits (`4c3b609 .. eff4651`), `106,197,647 B` (`101.28 MiB`) total logical, `19,371,804 B` incremental bytes changed
- **Optional dedup tools checked:** `restic`: `/opt/homebrew/bin/restic` *(installed, not yet wired into `vault_bench.py` harness — never faked)*; `borg`: not installed; `kopia`: not installed
- **Raw artifacts:** [`vault_bench_p10b.json`](./vault_bench_p10b.json), [`run_log.txt`](./run_log.txt)

## 1. 15-Commit Vault Comparison (ALL Metadata Included)

| Mode | Total Physical (ALL meta) | Packs Only | Manifests | Index Dir | WAL | Keymeta | StAmp (vs latest) | WrAmp (inc) | Med Inc ms | 1-File ms (CLI full) | Noop ms | Restore ms | Sel Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 3,570,022 B | 2,863,981 B | 564,004 B | 141,972 B | 0 B | 0 B | 0.24× | 0.14× | 345.1 | 208.5 | 200.8 | 450.6 | 41.1 | 61.7 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL`) | 3,649,763 B | 3,249,005 B | 96,702 B | 303,991 B | 0 B | 0 B | 0.25× | 0.13× | **215.6** | 49.7 | 33.0 | **393.5** | 45.8 | **34.2 MiB** | 15/15 |
| `prism vault --v7` (`PVAE` encrypted) | 3,651,255 B | 3,249,665 B | 97,460 B | 304,001 B | 0 B | 64 B | 0.25× | 0.13× | 240.4 | 51.5 | 32.5 | 402.6 | 48.9 | 34.6 MiB | 15/15 |
| **`prism vault --ultra` (`PVM3+WAL`)** | **2,975,613 B** | **2,601,006 B** | 96,796 B | 277,746 B | 0 B | 0 B | **0.20×** | **0.10×** | 401.5 | **41.3** | **30.0** | 408.6 | 46.3 | 147.0 MiB | 15/15 |
| `git gc` (total `.git/`) | 3,668,749 B | 3,518,711 B | — | — | — | — | 0.25× | 0.18× | 268.6 | 83.0 | n/a | 231.1 | n/a | 10.9 MiB | 15/15 |
| `tar+zstd -3` | 24,413,236 B | 24,413,236 B | 0 | 0 | 0 | 0 | 1.65× | 1.22× | 824.5 | n/a | n/a | 3,477.4 | n/a | 26.5 MiB | 15/15 |
| `tar+zstd -19` | 18,621,188 B | 18,621,188 B | 0 | 0 | 0 | 0 | 1.26× | 0.93× | 1,745.8 | n/a | n/a | 3,429.1 | n/a | 103.9 MiB | 15/15 |

Highlights:
- **ALL three modern Vault modes (`--v7`, `--v7 PVAE`, `--ultra`) beat `git gc` total `.git/` (`3,668,749 B`)!**
  - `--ultra`: **`-693,136 B` (`-18.9%`)** total vs `.git/`, **`-26.1%`** packs-only (`2,601,006` vs `3,518,711 B`).
  - `--v7`: `-18,986 B` (`-0.52%`) total vs `.git/`; `--v7 (PVAE encrypted)`: `-17,494 B` (`-0.48%`) total vs `.git/`.
- **RFC 8439 ChaCha20-Poly1305 (`PVAE` + `PVKM`) overhead vs unencrypted `--v7`:** **`+1,492 B` (`+0.041%`)** total across 15 commits (`keymeta=64 B`, `1-file pack=321 B` vs `277 B`, `1-file man=468 B` vs `424 B`), `sel_restore=48.9 ms` vs `45.8 ms`.
- **1-file edit `--changed` on the 15-commit repo:**
  - `--v7`: `FullFsync=36.5 ms`, `SyncData=36.2 ms`, `DeferredFlush (non-durable)=33.1 ms + flush 23.5 ms` (**`2.27×` faster than `git add + commit` `83.0 ms`**).
  - `--v7 (PVAE)`: `FullFsync=36.5 ms`, `SyncData=36.8 ms`, `DeferredFlush (non-durable)=32.6 ms + flush 23.4 ms`.
  - `--ultra`: `FullFsync=32.6 ms` (**`2.55×` faster than Git**), `SyncData=34.8 ms`, `DeferredFlush (non-durable)=37.5 ms + flush 24.9 ms`.
- **Restore speed:** `--v7` full restore `393.5 ms` (**`8.8×` faster** than `tar+zstd -3` `3,477.4 ms`).

## 2. 600-File 3-Tier Latency Matrix (Cold CLI vs In-Process vs Durability Tier)

| Path / Durability Tier | Median | Min | Samples / Notes |
| --- | ---: | ---: | --- |
| Cold CLI `--version` (spawn baseline) | 5.20 ms | 4.79 ms | `[6.54, 5.2, 5.26, 5.28, 5.16, 5.14, 4.79]` |
| Cold CLI `full_walk` (`FullFsync`) | 20.84 ms | 18.32 ms | `[26.54, 18.32, 20.84, 19.52, 21.07, 21.5, 20.75]` |
| Cold CLI `full_walk` (`SyncData`) | 24.06 ms | 21.51 ms | `[24.06, 23.16, 21.51, 23.82, 29.62, 31.6, 28.94]` |
| Cold CLI `full_walk` (`DeferredFlush`, **non-durable**) | 19.54 ms | 15.76 ms | `flush=19.21 ms`, `[26.87, 19.54, 20.58, 16.89, 17.55, 20.49, 15.76]` |
| Cold CLI `--changed` (`FullFsync`) | 20.12 ms | 15.74 ms | `[20.12, 18.44, 21.08, 23.09, 25.81, 15.74, 15.92]` |
| Cold CLI `--changed` (`SyncData`) | 22.94 ms | 19.03 ms | `[19.03, 23.0, 22.94, 21.86, 22.36, 25.85, 25.75]` |
| Cold CLI `--changed` (`DeferredFlush`, **non-durable**) | **15.89 ms** | **15.34 ms** | `flush=21.68 ms`, `[16.84, 15.89, 16.59, 17.75, 15.34, 15.72, 15.42]` |
| In-process `full_walk` (`FullFsync`) | **12.74 ms** | 11.81 ms | `[11.81, 12.74, 18.73]` (`< 15 ms`!) |
| In-process `full_walk` (`SyncData`) | 15.50 ms | 15.32 ms | `[15.32, 15.50, 19.58]` |
| In-process `full_walk` (`DeferredFlush`, **non-durable**) | **9.11 ms** | 7.60 ms | `[7.60, 9.11, 15.04]` |
| Warm `VaultSession::snapshot_changed` (`FullFsync`) | **7.92 ms** | 5.31 ms | `open=5.32 ms`, `[5.31, 7.15, 7.92, 8.37, 8.77]` |
| Warm `VaultSession::snapshot_changed` (`SyncData`) | **7.54 ms** | 5.31 ms | `open=5.12 ms`, `[5.31, 7.47, 7.54, 8.49, 8.86]` |
| Warm `VaultSession::snapshot_changed` (`DeferredFlush`, **non-durable**) | **3.73 ms** | **1.34 ms** | `open=4.11 ms`, `flush=21.57 ms`, `[1.34, 3.23, 3.73, 4.21, 4.45]` |

**Honest durability note:** `DeferredFlush` is **NOT crash-durable until `flush()` completes** and is always reported separately from `FullFsync` / `SyncData`. On macOS, Rust std's `File::sync_data()` still invokes `fcntl(F_FULLFSYNC)` (`~4.04 ms` vs `sync_all()` `~4.11 ms`), and `#![forbid(unsafe_code)]` forbids `extern "C" { fn fsync }`. That hardware barrier dominates warm `FullFsync`/`SyncData` latency; pure non-fsync warm `VaultSession` engine time reaches `1.34 ms` min (`3.73 ms` med under macOS APFS metadata load).

## 3. `PrismDrive` Hot 256 KiB Read Overhead (3× Isolated Runs)

- Run 1: `raw=21.8 us`, `drive=23.1 us` (`+5.9%`)
- Run 2: `raw=22.2 us`, `drive=22.1 us` (`-0.5%`)
- Run 3: `raw=21.4 us`, `drive=22.6 us` (`+5.6%`)
- **Median: `+5.6%` (mean `+3.7%`; absolute delta `-0.1` to `+1.3 us` on a `22 us` buffered read).**
