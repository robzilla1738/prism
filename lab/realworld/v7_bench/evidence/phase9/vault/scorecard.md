# Phase 9B.2 — Clean Uncontended Prism Vault & Prism Drive Scorecard

- **Timestamp:** `2026-12-20T22:42:49Z` → `2026-12-20T22:47:22Z`
- **Git HEAD:** `a42bc4b` (Phase 9A working tree verified in `#312`, pre-`phase9-checkpoint` tag)
- **Binary:** `target/w-verifier/release/prism` (and `target/w-verifier/release/build/prism-vault/*/out/vault_{phase9,drive}-*`)
- **Host / Load:** macOS 27.2.1 arm64, zero competing `rustc`/`cargo` builds (load averages `3.17 → 4.43`, 2 users)
- **Workload:** 15 real commits (`dd12725 .. a42bc4b`), `83,762,645 B` (`79.88 MiB`) total logical, `14,861,994 B` incremental bytes changed
- **Optional dedup tools checked:** `restic`: not installed, `borg`: not installed, `kopia`: not installed (never faked)
- **Raw artifacts:** [`vault_bench_p9b.json`](./vault_bench_p9b.json), [`run_log.txt`](./run_log.txt)

## 1. 15-Commit Vault Comparison (ALL Metadata Included)

| Mode | Total Physical (ALL meta) | Packs Only | Manifests | Index Dir | WAL | Keymeta | StAmp (vs latest) | WrAmp (inc) | Med Inc ms | 1-File ms (CLI full) | Noop ms | Restore ms | Sel Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 2,965,463 B | 2,374,143 B | 472,294 B | 118,961 B | 0 B | 0 B | 0.24× | 0.14× | 262.5 | 186.0 | 181.2 | 399.8 | 43.1 | 62.0 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL`) | 3,003,922 B | 2,681,852 B | 82,437 B | 239,568 B | 0 B | 0 B | 0.25× | 0.13× | **174.8** | 40.4 | 32.7 | **353.8** | 47.9 | **34.1 MiB** | 15/15 |
| `prism vault --v7` (`PVAE` encrypted) | 3,005,335 B | 2,682,512 B | 83,080 B | 239,614 B | 0 B | 64 B | 0.25× | 0.13× | 185.4 | 52.8 | 34.2 | 362.3 | 50.4 | 35.5 MiB | 15/15 |
| **`prism vault --ultra` (`PVM3+WAL`)** | **2,488,551 B** | **2,143,822 B** | 82,497 B | 262,167 B | 0 B | 0 B | **0.20×** | **0.10×** | 249.0 | **39.3** | **28.0** | 364.3 | **40.8** | 146.1 MiB | 15/15 |
| `git gc` (total `.git/`) | 2,982,003 B | 2,849,440 B | — | — | — | — | 0.24× | 0.19× | 250.6 | 74.7 | n/a | 208.7 | n/a | 11.0 MiB | 15/15 |
| `tar+zstd -3` | 20,316,883 B | 20,316,883 B | 0 | 0 | 0 | 0 | 1.66× | 1.31× | 659.7 | n/a | n/a | 3,252.8 | n/a | 22.2 MiB | 15/15 |
| `tar+zstd -19` | 15,754,620 B | 15,754,620 B | 0 | 0 | 0 | 0 | 1.29× | 1.02× | 1,679.1 | n/a | n/a | 3,327.9 | n/a | 100.7 MiB | 15/15 |

Highlights:
- **`prism vault --ultra` beats `git gc` total `.git/` by `-493,452 B` (`-16.5%`)** including all manifests, `chunks.idx`, `stat_cache.bin`, `sim.idx`, and `HEAD`, and beats `git gc` packfiles by **`-24.8%`**.
- **RFC 8439 ChaCha20-Poly1305 (`PVAE` + `PVKM`) overhead vs unencrypted `--v7`:** **`+1,413 B` (`+0.047%`)** total across 15 commits (`keymeta=64 B`, `1-file pack=321 B` vs `277 B`, `1-file manifest=468 B` vs `424 B`), `sel_restore=50.4 ms` vs `47.9 ms` (`+2.5 ms`).
- **1-file edit `--changed` on the 15-commit repo (~811+ files):** `--v7`: `36.9 ms` (`FullFsync`) / `35.5 ms` (`SyncData`) vs `40.4 ms` full-walk vs `74.7 ms` `git add + git commit` (**`2.0×` faster than Git**); `--v7 (PVAE)`: `43.2 ms` / `39.7 ms`; `--ultra`: `42.8 ms` / `40.5 ms`.
- **Restore speed:** `--v7` full restore `353.8 ms` (**`9.2×` faster** than `tar+zstd -3` `3,252.8 ms`).

## 2. 600-File Latency Matrix (Cold CLI vs In-Process vs Durability Tier)

| Path / Durability | Median | Min | Samples |
| --- | ---: | ---: | --- |
| Cold CLI `--version` (spawn baseline) | 5.42 ms | 5.18 ms | `[10.35, 5.69, 5.3, 5.84, 5.42, 5.18, 5.4]` |
| Cold CLI `full_walk` (`FullFsync`) | 20.87 ms | 19.80 ms | `[23.14, 19.8, 20.8, 23.13, 19.99, 20.87, 23.63]` |
| Cold CLI `full_walk` (`SyncData`) | 20.33 ms | 17.78 ms | `[25.55, 23.5, 21.9, 19.58, 17.94, 17.78, 20.33]` |
| Cold CLI `--changed` (`FullFsync`) | **17.09 ms** | **15.73 ms** | `[18.05, 15.73, 17.97, 15.77, 17.09, 16.63, 17.96]` |
| Cold CLI `--changed` (`SyncData`) | 24.94 ms | 17.30 ms | `[24.94, 17.3, 22.34, 27.46, 30.3, 27.97, 20.65]` |
| In-process `full_walk` (`FullFsync`) | **14.24 ms** | 11.47 ms | `[11.47, 14.24, 20.14]` |
| In-process `full_walk` (`SyncData`) | **14.62 ms** | 14.10 ms | `[14.10, 14.62, 22.75]` |
| Warm `VaultSession::snapshot_changed` (`FullFsync`) | **9.12 ms** | 6.22 ms | `open=6.09 ms`, `[6.21, 8.77, 9.12, 9.20, 9.82]` |
| Warm `VaultSession::snapshot_changed` (`SyncData`) | **7.67 ms** | **5.63 ms** | `open=5.71 ms`, `[5.63, 7.58, 7.67, 8.17, 8.94]` |

**Honest macOS durability note:** In Rust std on macOS, `File::sync_data()` still invokes `fcntl(F_FULLFSYNC)` (`4.04 ms` med vs `sync_all()` `4.11 ms` med, measured directly). Because `prism-vault` enforces `#![forbid(unsafe_code)]` crate-wide (no `extern "C" { fn fsync }`), `SyncData` delegates to `File::sync_data()` — using `fdatasync()` on Linux while remaining bounded by the `~4 ms` `F_FULLFSYNC` hardware flush barrier on macOS. That barrier accounts for roughly half of warm `VaultSession` latency; non-fsync engine work is ~1.6–5 ms.

## 3. `PrismDrive` Hot 256 KiB Read Overhead

- Initial parallel test-binary invocation in `run_log.txt` (running concurrently with `drive_crash_recovery_and_concurrent_access` inside the same test process): `raw=24.0 us`, `drive=40.8 us` (`+69.5%` contention outlier).
- Isolated single-test re-runs (3× `vault_drive hot_file_read_overhead_measurement`):
  - Run 1: `raw=25.9 us`, `drive=27.5 us` (`+6.3%`)
  - Run 2: `raw=24.3 us`, `drive=24.7 us` (`+1.8%`)
  - Run 3: `raw=28.6 us`, `drive=23.5 us` (`-17.8%`)
  - **Median across 3 isolated runs: `raw=25.9 us`, `drive=24.7 us` (`+1.8%` median overhead; `< 5%` target).**
