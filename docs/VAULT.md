# Prism Vault & Prism Inspector

> **Status (Phase 8B.2):** Pure Rust (`#![forbid(unsafe_code)]`, zero external
> crates), backward-compatible with all prior `PRISM_VAULT_MANIFEST_V1`,
> `PRISM_VAULT_MANIFEST_V2` (`PVZ\x01`), `PZM\x01`, `PV7P\x01`, `PVCI\x01`,
> `PVDL\x01`, and `PVSC\x01` formats. Clean uncontended Phase 8B.2 measurements
> are archived in
> [`lab/realworld/v7_bench/evidence/phase8/vault/`](../lab/realworld/v7_bench/evidence/phase8/vault/).

## 1. Architecture & On-Disk Layout

```text
vault_dir/
  HEAD                          # current snapshot id (64-char hex + '\n')
  pins.manifest                 # durable legal holds / GC roots
  commit.wal                    # PVCJ\x01 single-inode atomic commit journal (auto-checkpointed at 64 KiB)
  manifests/<snapshot-id>.manifest
                                # V1 text, V2 text (PVZ\x01), or V3 binary Base/Delta (PVM3\x01 / PV3Z\x01)
  packs/<pack-id>.pzm           # immutable PZM\x01 or PV7P\x01 (PZS\x07) content-addressed chunk packs
  index/
    chunks.idx                  # PVCI\x01 rebuildable chunk location index (CRC32 + SHA-256)
    chunks.wal                  # PVCW\x01 append-only chunk location delta WAL (compacts at 64 KiB / 256 entries)
    stat_cache.bin              # PVSC\x02 compact local stat cache (omits unused chunk lists; accepts PVSC\x01)
    stat_cache.wal              # PVSW\x01 append-only stat-cache delta WAL (compacts at 64 KiB)
    sim.idx                     # PVSM\x01 rolling superfeature similarity index (rebuildable, CRC32C)
```

### Key Phase 8 Upgrades

1. **Binary `PVM3` Base+Delta Manifests (`PV3Z\x01` Base Compression)**
   - Incremental snapshots emit tiny binary `PVM3\x01` delta records (removed
     paths + upserted entries relative to parent), compacting automatically to
     a full `Base` every `MAX_MANIFEST_DELTA_DEPTH = 32` steps.
   - `PVM3` `Base` manifests (`>= 1 KiB`) are wrapped in `PV3Z\x01` (`PZS\x07`
     level 1) when smaller. Snapshot IDs are always computed over the unwrapped
     `PVM3` bytes.
   - Result on 15 real commits: total manifests **`398,443 B` → `65,066 B`
     (`6.1×` smaller)**; 1-file edit manifest **`42,092 B` → `424 B` (`99.3×`
     smaller)**.
2. **Single-Inode Atomic Commit Journal (`commit.wal`, `PVCJ\x01`)**
   - Small incremental `V7Auto`/`V7Ultra` commits (`<= 512 KiB`) verify the new
     `PV7P` pack **in memory** and commit `{pack, manifest, index_delta}` via a
     single append + `sync_all()` (`F_FULLFSYNC` on macOS) into `commit.wal`,
     cutting per-snapshot `F_FULLFSYNC` barriers from ~10 down to **1**.
   - Materialized `packs/`, `manifests/`, `chunks.wal`, `stat_cache.wal`, and
     `HEAD` are written immediately afterward; `commit.wal` checkpoints and
     truncates automatically at `64 KiB` (and on `gc` / `compact` /
     `rebuild_index`).
   - On `Vault::init_with_config`, `recover_commit_wal` deterministically
     replays any valid committed record missing from disk (including missing
     `chunks.wal` entries or header-corrupted WAL tails) and truncates any torn
     uncommitted tail.
3. **Cross-File Rolling Superfeature Similarity Delta (`index/sim.idx`)**
   - In addition to same-path parent delta lookup, `similarity.rs` computes
     `S = 3` Odess/Finesse-style rolling Gear superfeatures (`K = 9` affine
     max-hash features in one linear pass) for chunks `>= 4 KiB`.
   - Modified **renamed/moved/copied** large files now emit compact `PVDL\x01`
     deltas against vault-wide similar chunks (`MAX_DELTA_DEPTH = 8`, accepted
     only when `delta.len() * 2 <= chunk.len()`).
   - `delta.rs` dynamically sizes its hash table (`1024..=65536` slots instead
     of unconditionally zeroing a 1 MiB table per chunk).
4. **Safe Pack Compaction (`Vault::compact`), GC & Selective Random Access**
   - `Vault::compact_dry_run` / `Vault::compact` reclaims dead chunks inside
     retained mixed packs (resolving `PVDL` deltas standalone, verifying every
     retained snapshot before reclaiming old packs; manifests whose `own_pack`
     header references a compacted pack receive a valid 36-byte empty `PV7P`
     stub so `verify_snapshot` and `rebuild_index` always pass).
   - `Vault::read_file`, `Vault::read_file_range` (decompresses **only** chunks
     overlapping `[offset, offset + len)` for raw-chunked files), and
     `Vault::restore_file` (atomic sibling temp + SHA-256 + mode + rename).
5. **Zero Excluded Metadata**
   - `VaultStats::physical_bytes` sums `packs + manifests + chunks.idx +
     chunks.wal + stat_cache.bin + stat_cache.wal + sim.idx + commit.wal +
     pins.manifest + HEAD`.

## 2. Phase 8B.2 Uncontended Benchmark (`lab/realworld/v7_bench/vault_bench.py`)

Workload: 15 real commits (`b0dcbaf .. 42b1bf8`), `66,403,104 B` (`63.33 MiB`)
total logical, `6,838,693 B` latest tree, `8,174,132 B` incremental bytes
changed. Platform: macOS 27.2.1 arm64, uncontended (`load 5.04 → 5.42`, zero
competing builds). Optional external tools checked: `restic`: not installed,
`borg`: not installed, `kopia`: not installed (never faked). Raw JSON &
scorecard:
[`lab/realworld/v7_bench/evidence/phase8/vault/vault_bench_p8b.json`](../lab/realworld/v7_bench/evidence/phase8/vault/vault_bench_p8b.json)
and
[`scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/vault/scorecard.md).

| Mode | Total Physical (ALL meta) | Packs Only | Dedup Ratio | StAmp (vs latest) | WrAmp (inc) | Init ms | Med Inc ms | 1-File Edit ms | Noop ms | Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 2,166,548 B | 1,683,609 B | 30.65× | 0.32× | 0.17× | 614.8 | 228.7 | 143.2 | 148.6 | 288.9 | 40.7 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL`) | 2,087,079 B | 1,839,352 B | 31.82× | 0.31× | 0.14× | **433.6** | **129.0** | **32.7** | **31.1** | **275.5** | **18.6 MiB** | 15/15 |
| **`prism vault --ultra` (`PVM3+WAL`)** | **1,764,133 B** | **1,516,392 B** | **37.64×** | **0.26×** | **0.12×** | 1,708.6 | 190.7 | 34.8 | 31.4 | 276.2 | 123.6 MiB | 15/15 |
| `git gc` (total `.git/`) | 1,985,869 B | 1,877,432 B | 33.44× | 0.29× | 0.23× | 537.5 | 232.2 | 64.1 | n/a | 164.1 | 10.7 MiB | 15/15 |
| `tar+zstd -3` | 17,207,700 B | 17,207,700 B | 3.86× | 2.52× | 2.01× | 573.6 | 663.3 | n/a | n/a | 2,611.2 | 15.8 MiB | 15/15 |
| `tar+zstd -19` | 13,556,522 B | 13,556,522 B | 4.90× | 1.98× | 1.58× | 1,045.7 | 1,275.4 | n/a | n/a | 2,460.5 | 94.5 MiB | 15/15 |

Breakdown:
- **`prism vault --ultra` beats `git gc` total `.git/` by `-221,736 B`
  (`-11.2%`)** including *every* manifest, index, `sim.idx`, `stat_cache.bin`,
  and `HEAD` (`packs=1,516,392 B`, `manifests=65,123 B`, `index_dir=182,553 B`,
  `wal=0 B`), and beats `git gc` packfiles by **`-19.2%`**.
- **1-file edit** (full cold CLI process with real `F_FULLFSYNC` durability):
  `pack=277 B`, `manifest=424 B`, **`32.7 ms`** (`--v7`, **`4.4×` faster** than
  legacy `143.2 ms`, **`2.0×` faster** than `git add + git commit` `64.1 ms`).
  Selective 1-file restore: `33.6–36.7 ms` full CLI (`0.12%` of latest logical
  bytes fetched). Full tree restore: `275.5 ms` (`9.5×` faster than `tar+zstd -3`).
- **Honest gap vs North Star (`<15 ms` / `<2 ms`):** Full cold CLI 1-file edit
  is `32.7 ms`, dominated by the ~630-file macOS APFS `lstat` walk (~12–19 ms)
  plus 1× `F_FULLFSYNC` (~4–6 ms) and process startup. An optional resident
  watcher/index (avoiding full-tree `lstat`) and POSIX `fsync` mode are needed
  to cross `<15 ms` / `<2 ms` on large working trees.

## 3. Crash-Recovery & Integrity Verification

All `prism-vault` tests (`cargo test --release --locked --offline -p prism-vault`)
pass with **zero warnings** in `prism-vault`:
- `vault_crash_recovery` (4/4): injects crashes across **11 `PVM3+WAL` fault
  points** (`BeforeCommitWalAppend`, `TornCommitWalAppend`,
  `AfterCommitWalSync`, `BeforeIndexWalAppend`, `TornIndexWalAppend`,
  `AfterIndexWalAppend`, `BeforeHeadWrite`, `TornHeadWrite`,
  `AfterHeadPublish`, `BeforeStatCacheWrite`, `TornStatCacheWrite`) and **13
  legacy direct-publish fault points** — **100% committed-state recovery, zero
  silent corruption** — plus cross-file rename+edit similarity delta, 35-commit
  `PVM3` delta compaction at depth 32, and mixed-pack compaction GC.
- `vault_attacks` (17/17), `vault_v2_durability` (7/7), `vault_v2_canonical`
  (4/4), `vault_v2_chunking` (4/4), `vault_delta` (3/3), `vault_demo` (4/4),
  `vault_v7` (3/3), `vault_inspector` (1/1), `vault_drive` (3/3), lib unit tests
  (25/25).

## 4. Prism Inspector (`crates/prism-vault/src/inspector.rs`)

Read-only OS-aware storage accounting engine (`prism vault inspect <dir>
[--vault <vault_dir>] [--json]`):
- Deduplicates `apparent_logical_bytes`, `unique_logical_bytes`, and
  `physical_allocated_bytes` (`st_blocks * 512` on Unix) by `(st_dev, st_ino)`.
- Detects hardlink groups, sparse files (`allocated < logical`), and exact
  duplicate files (size pre-filter → 4 KiB head/tail quick hash → full SHA-256).
- Classifies `.git`/`.hg`/`.svn` as **non-reclaimable VCS history**, and
  `target`/`node_modules`/`.venv`/`dist`/`build`/`__pycache__`/etc. as
  **review-required candidates**.
- Never deletes files; never reports potential reclaimable estimates as actual
  recovered space. Notes APFS clonefile/CoW and `lsof`/`/proc` visibility limits
  explicitly.

## 5. CLI Subcommands (`crates/prism-cli/src/vault_cmd.rs`)

Already dispatched via `"vault"` in `crates/prism-cli/src/main.rs` (no `main.rs`
logic change required; usage text update optional):
- `prism vault snapshot <vault> <src> [--v7 | --ultra] [--legacy-meta] [--no-stat-cache] [--label <l>] [--json]`
- `prism vault restore-file <vault> <snapshot_id|HEAD> <rel_path> <dest_file>`
- `prism vault compact <vault> [--apply] [--json]`
- `prism vault inspect <dir> [--vault <vault>] [--json]`
- `prism vault drive <init|write|read|stat|ls|rename|rm|checkpoint|evict|restore-version|status> ...`
