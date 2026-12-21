# Phase 12B.2 — Clean Uncontended Prism Vault & Prism Drive Scorecard

- **Timestamp:** `2026-12-21T01:46:17Z` → `2026-12-21T01:54:29Z`
- **Git HEAD:** `f107868` (Phase 12A working tree verified in `#467`, pre-`phase12-checkpoint` tag)
- **Binary:** `target/w-verifier/release/prism` (and `target/w-verifier/release/build/prism-vault/*/out/vault_{phase9,drive}-*`)
- **Host / Load:** macOS 27.2.1 arm64, zero competing `rustc`/`cargo` builds (`active rustc/cargo: none`, load averages `3.99 4.00 4.81 → 5.92 5.36 5.13`, 2 users)
- **Workload:** 15 real commits (`cc4c37d .. f107868`), `167,162,643 B` (`159.42 MiB`) total logical, `20,292,730 B` latest tree, `27,536,293 B` incremental bytes changed
- **Optional dedup tools checked:** `restic`: `/opt/homebrew/bin/restic` (`restic 0.20.0 compiled with go1.27.4 on darwin/arm64`, default `auto` compression, always encrypted, isolated `RESTIC_CACHE_DIR` reported separately); `borg`: not installed; `kopia`: not installed (never faked)
- **Raw artifacts:** [`vault_bench_p12b.json`](./vault_bench_p12b.json), [`run_log.txt`](./run_log.txt)

## 1. 15-Commit Vault Comparison (ALL Metadata Included)

| Mode | Total Physical (ALL meta) | Packs / Data | Manifests | Index Dir | WAL | Keymeta | StAmp (vs latest) | WrAmp (inc) | Med Inc ms | 1-File ms (CLI full) | Noop ms | Restore ms | Sel Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 4,818,354 B | 3,864,013 B | 762,065 B | 192,211 B | 0 B | 0 B | 0.24× | 0.13× | 459.6 | 256.0 | 234.6 | 592.3 | 60.0 | 70.6 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL+PV7I`) | 4,926,037 B | 4,416,533 B | 124,696 B | 384,743 B | 0 B | 0 B | 0.24× | 0.12× | 268.7 | 55.5 | **33.5** | **517.5** | 51.5 | **38.8 MiB** | 15/15 |
| `prism vault --v7` (`PVAE` encrypted) | 4,927,252 B | 4,417,193 B | 125,303 B | 384,627 B | 0 B | 64 B | 0.24× | 0.12× | **243.6** | 58.3 | 35.0 | 520.1 | 57.4 | 40.0 MiB | 15/15 |
| **`prism vault --ultra` (`PV7P\x02+WAL`)** | **4,065,095 B** | **3,543,863 B** | 124,741 B | 396,426 B | 0 B | 0 B | **0.20×** | **0.10×** | 608.6 | **51.7** | 35.3 | 626.7 | **48.7** | 93.4 MiB | 15/15 |
| `git gc` (total `.git/`) | 5,039,333 B | 4,850,595 B | — | — | — | — | 0.25× | 0.18× | 321.9 | 68.5 | n/a | 298.1 | n/a | 11.0 MiB | 15/15 |
| `restic` (`auto`, encrypted)* | 8,572,336 B | 8,480,820 B | 7,588 B | 83,315 B | 0 B | — | 0.42× | 0.25× | 1,001.8 | 859.7 | 819.6 | 1,039.1 | 768.2 | 159.2 MiB | 15/15 |
| `tar+zstd -3` | 35,638,605 B | 35,638,605 B | 0 | 0 | 0 | 0 | 1.76× | 1.25× | 1,052.9 | n/a | n/a | 5,254.6 | n/a | 33.6 MiB | 15/15 |
| `tar+zstd -19` | 26,377,750 B | 26,377,750 B | 0 | 0 | 0 | 0 | 1.30× | 0.92× | 3,157.1 | n/a | n/a | 5,428.6 | n/a | 110.6 MiB | 15/15 |

\*`restic 0.20.0` always encrypts (`AES-256-CTR + Poly1305-AES`). Repo remainder outside `data+snapshots+index` is `613 B` (`config` + `keys/`). External `RESTIC_CACHE_DIR` was **`438,552 B`** (reported separately from `physical_bytes`). `1-file` `data_added_packed=6,744 B`.

Highlights:
- **`PV7P\x02` lazy-segment `--ultra` completely fixed the Phase 11B.2 random-access outlier!**
  - `sel_restore`: `96.0 ms` (P11B.2) → **`48.7 ms` (`15.8×` faster than `restic 768.2 ms`, faster than `--v7 51.5 ms`!)**
  - `full-walk 1-file`: `93.3 ms` (P11B.2) → **`51.7 ms` (faster than `--v7 55.5 ms` and `git 68.5 ms`!)**
  - Peak RSS: `107.0 MiB` → **`93.4 MiB`** while keeping **`-19.3%` (`-974,238 B`) vs `.git/`**, **`-26.9%` vs Git packs**, and **`-52.6%` vs `restic`!**
- **ALL three modern Vault modes beat BOTH `git gc` total `.git/` (`5,039,333 B`) AND `restic 0.20.0` (`8,572,336 B` repo):**
  - `--v7`: **`-2.25%`** vs `.git/` (**`-8.95%`** packs), **`-42.5%`** vs `restic`, full restore **`10.15×` faster** than `tar+zstd -3` (`517.5` vs `5,254.6 ms`), **`2.01×` faster** than `restic` (`1,039.1 ms`).
  - `--v7 (PVAE encrypted)`: **`-2.22%`** vs `.git/`, **`-42.5%`** vs `restic`, **`+1,215 B` (`+0.025%`)** encryption overhead vs unencrypted `--v7`, **`4.11×` faster** incremental vs `restic` (`243.6` vs `1,001.8 ms`), **`14.7×` faster** full-walk 1-file (`23.9×` via `--changed/FullFsync`), **`13.4×` faster** selective restore, **`40.0 MiB`** RSS vs `restic 159.2 MiB`.
- **1-file edit `--changed` on the 15-commit repo (`159.42 MiB` logical):**
  - `--v7`: `FullFsync=28.3 ms` (**`2.42×` faster than `git add + commit` `68.5 ms`, `30.4×` faster than `restic`!**), `SyncData=25.5 ms`, `DeferredFlush (non-durable)=28.0 ms + flush 23.3 ms`.
  - `--v7 (PVAE)`: `FullFsync=35.9 ms`, `SyncData=40.4 ms`, `DeferredFlush (non-durable)=34.8 ms + flush 27.2 ms`.
  - `--ultra`: `FullFsync=37.6 ms` (**`1.82×` faster than Git**), `SyncData=36.3 ms`, `DeferredFlush (non-durable)=32.6 ms + flush 24.2 ms`.

## 2. 600-File 3-Tier Latency Matrix (Cold CLI vs In-Process vs Durability Tier)

| Path / Durability Tier | Median | Min | Samples / Notes |
| --- | ---: | ---: | --- |
| Cold CLI `--version` (spawn baseline) | 4.72 ms | 4.28 ms | `[5.35, 4.72, 5.52, 4.28, 4.73, 4.69, 4.28]` |
| Cold `open_and_snapshot_paths` (in-proc, rev 6) | 12.29 ms | — | `init+wal=4.38 ms`, `load_manifest=1.95 ms` |
| Cold CLI `full_walk` (`FullFsync`) | 24.46 ms | 21.67 ms | `[21.84, 21.67, 25.9, 25.58, 23.11, 24.46, 24.59]` |
| Cold CLI `full_walk` (`SyncData`) | 23.55 ms | 20.57 ms | `[23.55, 20.87, 20.57, 22.02, 23.75, 24.52, 24.72]` |
| Cold CLI `full_walk` (`DeferredFlush`, **non-durable**) | 16.38 ms | 15.79 ms | `flush=17.88 ms` (down from P11B.2 `18.53 ms`) |
| Cold CLI `--changed` (`FullFsync`) | 16.90 ms | 16.55 ms | `[18.73, 18.43, 16.87, 16.97, 16.86, 16.55, 16.9]` |
| Cold CLI `--changed` (`SyncData`) | **15.83 ms** | **14.98 ms** | `[15.83, 14.98, 15.75, 16.46, 16.01, 15.77, 18.12]` (down from P11B.2 `18.80 ms`!) |
| Cold CLI `--changed` (`DeferredFlush`, **non-durable**) | **12.14 ms** | **11.39 ms** | `flush=15.50 ms`, `[12.58, 12.38, 13.23, 11.39, 11.56, 12.14, 11.99]` (`< 15 ms`!) |
| In-process `full_walk` (`FullFsync`) | **13.34 ms** | 11.79 ms | `[11.79, 13.34, 19.43]` (`< 15 ms`!) |
| In-process `full_walk` (`SyncData`) | **13.82 ms** | 12.83 ms | `[12.83, 13.82, 20.77]` (`< 15 ms`!) |
| In-process `full_walk` (`DeferredFlush`, **non-durable**) | **8.88 ms** | 7.55 ms | `[7.55, 8.88, 10.56]` |
| Warm `VaultSession::snapshot_changed` (`FullFsync`) | **7.83 ms** | 6.06 ms | `open=5.82 ms`, `[6.06, 7.70, 7.83, 8.57, 11.64]` |
| Warm `VaultSession::snapshot_changed` (`SyncData`) | **7.95 ms** | 5.66 ms | `open=5.73 ms`, `[5.66, 7.75, 7.95, 9.49, 10.11]` |
| Warm `VaultSession::snapshot_changed` (`DeferredFlush`, **non-durable**) | **3.19 ms** | **2.33 ms** | `open=4.33 ms`, `flush=20.48 ms`, `[2.32, 2.97, 3.19, 4.18, 6.35]` |

**Honest durability note:** `DeferredFlush` is **NOT crash-durable until `flush()` completes** and is always reported separately from `FullFsync` / `SyncData`. Cold CLI `--changed` with `FullFsync` remained `16.90 ms` med (`SyncData` `15.83 ms` med / **`14.98 ms` min**), because macOS `F_FULLFSYNC` (`~4.04 ms`, since Rust std `sync_data()` also invokes `F_FULLFSYNC` and `#![forbid(unsafe_code)]` forbids `extern "C" { fn fsync }`) plus process spawn (`4.72 ms`) leave only `~6 ms` budget for `commit.wal` recovery, `chunks.idx`, `PVM3` manifest decode, and 3 atomic renames.

## 3. `PrismDrive` Hot 256 KiB Read Overhead (3× Isolated Runs, Zero-Clone Hot Path)

- Run 1: `raw=27.3 us`, `drive=26.5 us` (`-2.9%`)
- Run 2: `raw=28.2 us`, `drive=25.8 us` (`-8.5%`)
- Run 3: `raw=21.6 us`, `drive=22.7 us` (`+4.9%`)
- **Median: `-2.9%` (mean `-2.2%`, comfortably inside `< 5%` target).**
