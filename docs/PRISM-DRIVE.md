# Prism Drive — Transparent Compressed Workspace Architecture

> **Status (Phase 12B.2 — prototype):** Userspace dual-tier VFS & working-tree transaction
> engine introduced in Phase 8A and verified on disposable fixtures in
> [`crates/prism-vault/src/drive.rs`](../crates/prism-vault/src/drive.rs)
> (`#![forbid(unsafe_code)]`, zero external crates; Phase 12B.2 zero-clone hot
> read median **`-2.9%`**, see §9 below). Kernel/OS filesystem mounting backends
> below are **architectural designs** — not yet shipped for live user directories.

## 1. Goal & Operating Model

Prism Drive lets ordinary applications open and modify project trees while
Prism transparently deduplicates, compresses, and versions inactive files:

- **Hot tier (`hot/`)**: ordinary uncompressed files for near-native read,
  write, seek, and `mmap` latency (`< 5%` target overhead).
- **Cold tier (`vault/`)**: embedded content-addressed `Prism Vault`
  (`PV7P\x01` / `PV7P\x02` / `PZS\x07`, FastCDC + `PVDL\x01` similarity delta + `PVM3`
  delta manifests) storing immutable snapshots and evicted inactive files.
- **Transactional metadata (`meta/`)**: `state.bin` (`PDRV\x01\0\0\0`) +
  append-only `ops.wal` (`PDWL\x01\0\0\0`), both CRC32C-protected.
- **Encryption note:** `hot/` working files and `meta/{state.bin,ops.wal}` are
  stored **unencrypted** on disk. `prism vault drive` does not expose
  `--key-file` (see [`SECURITY.md`](../SECURITY.md)).
- **Zero external service dependency**: every workspace is self-contained and
  recoverable offline using only the `prism` binary.

## 2. Cross-Platform Native VFS Mounting Architectures

| OS | Primary backend | Secondary / fallback | Key trade-offs |
| --- | --- | --- | --- |
| **macOS** | **Apple FileProvider** (`NSFileProviderReplicatedExtension`) | **Localhost NFSv3 loopback** or **FUSE-T** | Kernel extensions (`kext`) are deprecated on Apple Silicon. FileProvider integrates natively with Finder, placeholder eviction, and on-demand hydration without kexts or SIP changes, but has strict `NSFileProvider` domain rules (no arbitrary POSIX `flock` or `mmap` on dataless files until hydrated). Localhost NFSv3 (used by FUSE-T) supports arbitrary paths, POSIX apps, and compilers with zero kext, at the cost of loopback socket latency (~20–40 µs/stat) unless hot files are served via direct passthrough or client caching. |
| **Linux** | **FUSE3** (`fuse_lowlevel` + `/dev/fuse`) | `overlayfs` upper/lower hot/cold | Mature POSIX semantics (`flock`, `fcntl`, `xattr`, hardlinks, sparse `lseek(SEEK_HOLE)`), kernel **writeback cache**, and Linux 6.9+ **`FUSE_PASSTHROUGH`** fd delegation so open hot files bypass userspace completely (<1% overhead). |
| **Windows** | **ProjFS** (Projected File System, built-in Win10 1809+) | **WinFsp** | ProjFS requires zero third-party driver installation, supports lightweight placeholders and automatic hydration on first read/open, and turns hot files into real NTFS files automatically. WinFsp offers fuller POSIX semantics (symlinks, case sensitivity, byte-range locking) when driver installation is acceptable. |

### Recommended rollout path

1. **Stage 1 (Prototype added in Phase 8A):** Pure-Rust userspace `PrismDrive` engine
   (`hot/` + `vault/` + `meta/` WAL) verified against crash injection, sparse
   extents, virtualized symlinks, concurrent threads, and historical restore on
   disposable fixtures.
2. **Stage 2 (Planned):** Read/write **localhost NFSv3 loopback** adapter
   (macOS/Linux, zero kext) and **FUSE3** passthrough adapter (Linux).
3. **Stage 3 (Planned):** Native **FileProvider** (macOS) and **ProjFS**
   (Windows) placeholder extensions for zero-friction OS integration.

## 3. POSIX & Failure-Mode Design Matrix

| Requirement | Userspace `PrismDrive` (current prototype) | Native VFS Backend Design |
| --- | --- | --- |
| **Atomic saves** (`tmp` → `fsync` → `rename`) | Implemented (`write_hot_blob` + `ops.wal`) | Forward temp creates to hot tier; commit journal on `rename` |
| **Renames** (hot/cold/sparse/symlink) | Implemented (`WalOp::Rename`, preserves tier) | O(1) metadata rename; cold objects never re-hydrated or copied |
| **Concurrent access** | Internal `RwLock` + atomic file publish | Inode-grained reader/writer locks + generation counters |
| **File locking** (`flock`/`fcntl`) | Single-process `RwLock` (inter-process TBD) | Delegate hot-tier locks to underlying FS FD; track cold locks per inode |
| **Memory-mapped files (`mmap`)** | Hot-tier files are plain host files | Hydrate cold placeholders to hot tier before returning `mmap` backing FD |
| **Sparse files** | Implemented (`write_sparse` / `read_sparse_range`; holes consume 0 B) | Map `SEEK_DATA`/`SEEK_HOLE` / `FSCTL_QUERY_ALLOCATED_RANGES` to extent table |
| **Permissions & xattrs** | Unix `mode` tracked in `DriveEntry` (xattrs planned) | Persist `mode`, `uid`/`gid`, and xattr map in `DriveEntry` metadata |
| **Symbolic & hard links** | Virtualized symlinks in metadata (no escaping host links) | Serve symlinks from metadata; hardlink table maps multiple paths → one inode ID |
| **Application crashes** | Temp files swept on `open_or_init`; committed state intact | Same + close dirty uncommitted descriptors cleanly |
| **Unexpected power loss** | `ops.wal` CRC32C replay; torn tail truncated cleanly | Single-barrier WAL + verified `Vault` snapshot before cold eviction |
| **Disk exhaustion (`ENOSPC`)** | Hot write fails before journal commit; backing Vault untouched | Return `ENOSPC` without unlinking cold data; optional LRU auto-eviction of clean hot files |
| **External changes** | Not watched automatically yet | `FSEvents` / `inotify` / `ReadDirectoryChangesW` invalidation hook marks modified hot files dirty |
| **Interrupted upgrades** | Versioned `PDRV\x01` / `PDWL\x01` headers fail loudly on mismatch | Keep backward reader for `vN-1`; migrate via copy-on-write snapshot before flip |

## 4. Safety Rules

- Never run experimental VFS code against real user home directories.
- All automated tests run exclusively under `target/w-vault/tmp/`.
- Cold eviction (`evict_cold`) **always** completes and SHA-256-verifies a Vault
  snapshot and appends the `Cold` journal record **before** unlinking any hot
  file copy.
- Path validation (`safe_rel_path`) rejects `..`, absolute paths, NUL bytes,
  and backslashes; virtualized symlinks never touch host symlink creation.

## 5. Phase 8B.2 Uncontended Hot-File Measurement *(historical; see §9 for Phase 12B.2)*

Measured via `vault_drive::hot_file_read_overhead_measurement` (warmed 256 KiB
hot read, 200 iterations, uncontended macOS 27.2.1 arm64, `buffered` hot tier):

- Raw `std::fs::read`: **`31.1 us`**
- `PrismDrive::read_file`: **`27.5 us`** (`-11.8%` delta, within jitter;
  comfortably below `<5%` overhead target).

## 6. Phase 9B.2 Uncontended Notes

- Warm `VaultSession` integration target: `PrismDrive::checkpoint` and
  `FSEvents` / `inotify` / `ReadDirectoryChangesW` watchers can drive
  `VaultSession::snapshot_changed` (`9.12 ms` `FullFsync` / `7.67 ms` `SyncData`
  med, `5.63–6.22 ms` min on 600 files; `O(changed)` metadata updates) and
  optional `PVAE\x01` RFC 8439 ChaCha20-Poly1305 encryption (`--key-file`,
  `+0.047%` footprint overhead on 15 commits) without full-tree walks.
- Phase 9B.2 `vault_drive::hot_file_read_overhead_measurement` (`target/w-verifier`,
  isolated 3× single-test runs): `raw=25.9/24.3/28.6 us`,
  `drive=27.5/24.7/23.5 us`, **median `raw=25.9 us`, `drive=24.7 us` (`+1.8%`
  overhead, `<5%` target)**. (An initial parallel test-binary run alongside
  `drive_crash_recovery_and_concurrent_access` recorded a `24.0 vs 40.8 us`
  contention outlier in `run_log.txt`.)
- `PrismDrive` itself still keeps `#![forbid(unsafe_code)]`, zero external
  crates, and runs exclusively on disposable fixtures under `target/w-vault/tmp/`.

## 7. Phase 10B.2 Uncontended Burst-Commit & Hot-Read Notes

- Added `DurabilityMode::DeferredFlush` (`--deferred-flush`, **explicitly NOT
  crash-durable until `VaultSession::flush()` / `Vault::flush()` / `prism vault
  flush`**) so `PrismDrive` / IDE save bursts can amortize a single hardware
  `F_FULLFSYNC` barrier across many edits (uncontended Phase 10B.2 600-file:
  warm `VaultSession` `3.73 ms` med / **`1.34 ms` min**, in-process
  `full_walk` `9.11 ms` / `7.60 ms` min, cold CLI `--changed` `15.89 ms` med /
  `15.34 ms` min + batched `flush`).
- Phase 10B.2 `vault_drive::hot_file_read_overhead_measurement` (3× isolated,
  `target/w-verifier`): `raw=21.8/22.2/21.4 us`, `drive=23.1/22.1/22.6 us`,
  median **`+5.6%`** (mean **`+3.7%`**, `-0.1` to `+1.3 us` delta).

## 8. Phase 11B.2 Uncontended Zero-Clone Hot Read

- Eliminated the `DriveEntry` heap clone on `PrismDrive::read_file`'s hot tier
  fast-path (`crates/prism-vault/src/drive.rs:696-699`), dropping the `RwLock`
  guard before `std::fs::read` without cloning metadata.
- Phase 11B.2 3× isolated `vault_drive::hot_file_read_overhead_measurement`
  (`target/w-verifier`, uncontended `load 2.52 3.45 4.43 → 3.00 3.80 4.25`):
  - Run 1: `raw=25.5 us`, `drive=26.5 us` (`+3.7%`)
  - Run 2: `raw=24.0 us`, `drive=26.2 us` (`+9.6%`)
  - Run 3: `raw=23.5 us`, `drive=24.5 us` (`+4.4%`)
  - Median: **`+4.4%`** (`< 5%` target; mean `+5.9%`; absolute delta `+1.0` to
    `+2.2 us` on a `24 us` buffered read).

## 9. Phase 12B.2 Uncontended Zero-Clone Hot Read

- Phase 12B.2 3× isolated `vault_drive::hot_file_read_overhead_measurement`
  (`target/w-verifier`, `active rustc/cargo: none`, `load 3.99 4.00 4.81`):
  - Run 1: `raw=27.3 us`, `drive=26.5 us` (`-2.9%`)
  - Run 2: `raw=28.2 us`, `drive=25.8 us` (`-8.5%`)
  - Run 3: `raw=21.6 us`, `drive=22.7 us` (`+4.9%`)
  - Median: **`-2.9%`** (mean **`-2.2%`**, comfortably below `< 5%` target).
