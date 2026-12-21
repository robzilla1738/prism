# Prism Vault & Prism Inspector

> **Status (Phase 12B.2 uncontended):** Pure Rust (`#![forbid(unsafe_code)]`,
> zero external crates), backward-compatible with all prior
> `PRISM_VAULT_MANIFEST_V1`,
> `PRISM_VAULT_MANIFEST_V2` (`PVZ\x01`), `PZM\x01`, `PV7P\x01` / `PV7P\x02`,
> `PVCI\x01` (`PV7I\x01`), `PVDL\x01`, `PVSC\x01`, and `PVM3\x01` formats. Clean
> uncontended measurements are archived in
> [`lab/realworld/v7_bench/evidence/phase8/vault/`](../lab/realworld/v7_bench/evidence/phase8/vault/),
> [`lab/realworld/v7_bench/evidence/phase9/vault/`](../lab/realworld/v7_bench/evidence/phase9/vault/),
> [`lab/realworld/v7_bench/evidence/phase10/vault/`](../lab/realworld/v7_bench/evidence/phase10/vault/),
> [`lab/realworld/v7_bench/evidence/phase11/vault/`](../lab/realworld/v7_bench/evidence/phase11/vault/),
> and
> [`lab/realworld/v7_bench/evidence/phase12/vault/`](../lab/realworld/v7_bench/evidence/phase12/vault/).

## 1. Architecture & On-Disk Layout

```text
vault_dir/
  HEAD                          # current snapshot id (64-char hex + '\n')
  cdc.conf                      # optional CLI FastCDC avg_kb config (plaintext)
  vault.keymeta                 # optional 64 B PVKM\x01 key-check metadata (present iff encrypted; CRC32C)
  pins.manifest                 # durable legal holds / GC roots (plaintext)
  commit.wal                    # PVCJ\x01 single-inode atomic commit journal (auto-checkpointed at 64 KiB)
  manifests/<snapshot-id>.manifest
                                # V1 text, V2 text (PVZ\x01), or V3 binary Base/Delta (PVM3\x01 / PV3Z\x01),
                                # optionally wrapped in PVAE\x01 (RFC 8439 ChaCha20-Poly1305)
  packs/<pack-id>.pzm           # immutable PZM\x01 or PV7P\x01 / PV7P\x02 (PZS\x07) content-addressed chunk packs,
                                # optionally wrapped in PVAE\x01 (requires V7Auto or V7Ultra)
  index/
    chunks.idx                  # PVCI\x01 rebuildable chunk location index (PV7I\x01 / PVZ\x01-wrapped; CRC32 + SHA-256)
    chunks.wal                  # PVCW\x01 append-only chunk location delta WAL (compacts at 64 KiB / 256 entries)
    stat_cache.bin              # PVSC\x02 compact local stat cache (omits unused chunk lists; accepts PVSC\x01)
    stat_cache.wal              # PVSW\x01 append-only stat-cache delta WAL (compacts at 64 KiB)
    sim.idx                     # PVSM\x01 rolling superfeature similarity index (rebuildable, CRC32C)
  .prism/search/                # optional Prism Vault Search sidecars (PVAE\x01-sealed when Vault is keyed)
    index.pvsi                  # PVSI\x01 deduplicated multi-revision trigram/seam index
    index.wal                   # PVSL\x01 (plaintext) or PVSE\x01 (PVAE-wrapped) incremental search WAL
    fm_chunks.psfs              # optional per-chunk PSFM\x01 store (UnifiedFmIndex mode)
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
     pins.manifest + vault.keymeta + HEAD`.

### Key Phase 9A Upgrades

1. **Optional Authenticated Encryption (`PVAE\x01` / `PVKM\x01`, `crates/prism-vault/src/crypto.rs`)**
   - Pure-safe RFC 8439 ChaCha20-Poly1305 AEAD & PBKDF2-HMAC-SHA256 reusing
     `prism_isa::crypto` directly (zero duplicated crypto primitives,
     `#![forbid(unsafe_code)]`, zero external crates).
   - Wire header (28 B LE): `magic[8]=PVAE\x01\0\0\0`, `kdf_id[1]`
     (`0=raw`, `1=PBKDF2`), `flags=0`, `reserved[2]=0`, `nonce[12]` (96-bit OS
     CSPRNG from `/dev/urandom`, failing closed), `ct_len: u32 LE`, followed by
     `ciphertext || poly1305_tag[16]`.
   - Binds the full 28 B header plus object identity in AAD:
     `b"PV-PACK-V1\0" || pack_id` for packs and `b"PV-MAN-V1\0" || snapshot_id`
     for manifests. Swapping ciphertexts across packs/snapshots, flipping any
     byte in header/nonce/ciphertext/tag, truncating/extending blobs, or
     opening with a missing/wrong key fails loudly before returning plaintext.
   - `vault.keymeta` (`PVKM\x01\0\0\0`, 64 B, CRC32C-protected) rejects non-zero
     reserved bytes (`km[9..12] != [0; 3]`), refuses to enable encryption on an
     existing non-empty/HEAD/WAL unencrypted vault, stores a random 16-byte salt
     and HMAC-SHA256 key-check tag, and is verified **before**
     `recover_commit_wal` so wrong/missing keys never mutate the vault.
   - `VaultKey` uses constant-time `PartialEq`, redacted `Debug`, and
     best-effort safe-Rust `Drop` zeroization (`std::hint::black_box`). Note:
     safe Rust cannot guarantee the compiler never leaves copies in temporary
     stack/register frames; decrypted plaintext buffers are also not mlocked.
   - Plaintext packs are verified in memory and then sealed **before** entering
     `commit.wal` (zero pack/manifest plaintext leak in WAL; note `commit.wal`'s
     `index_entries` still record `entry_path` strings). Works end-to-end across
     `init`, `snapshot`, `--changed`, `list`, `stats`, `verify`, `restore`,
     `restore-file`, `pin`, `unpin`, `pins`, `gc`, `compact` (seals repacked
     packs & 36 B empty stubs with per-`pack_id` AAD), and `rebuild-index`.
   - **Exact encryption scope (what `--key-file` protects vs leaves plaintext):**
     CLI `--key-file` takes a raw 32-byte or 64-hex-char file (no passphrase
     prompt/KDF yet) and **requires `--v7` or `--ultra`** (`LegacyPzm` rejects
     encryption). Sealed with `PVAE\x01`: `packs/*.pzm`, `manifests/*`, and
     `.prism/search/{index.pvsi,index.wal (PVSE\x01),fm_chunks.psfs}`. **Remain
     unencrypted on disk even with `--key-file`:** `index/stat_cache.{bin,wal}`
     (relative filenames, stats, SHA-256s), `index/chunks.{idx,wal}` (includes
     relative filenames for single-chunk raw files), `index/sim.idx`,
     `commit.wal` framing & `index_entries` (`entry_path`), `pins.manifest`
     (snapshot IDs + `--reason`), `HEAD`, `cdc.conf`, `vault.keymeta`,
     `PrismDrive` (`hot/` + `meta/`), and `prism vault export` `.pzm` output
     (`passphrase: None`). See [`SECURITY.md`](../SECURITY.md).
   - Verified against official RFC 8439 test vectors: Sec. 2.3.2 ChaCha20
     block, Sec. 2.5.2 Poly1305 MAC, Sec. 2.8.2 AEAD seal/open, every-byte-flip
     tamper loop, AAD-swap, wrong-key, truncation/trailing, and 256-nonce
     uniqueness.
2. **Resident `VaultSession`, `--changed` / `--changed-paths`, and `DurabilityMode` (`crates/prism-vault/src/session.rs`)**
   - `VaultSession<'a>` caches the parent entry table, `ChunkIndex`,
     `StatCache`, and incremental chunk refcounts in memory for **`O(changed)`**
     updates (zero full-tree walk, zero parent-table clone, zero full-table
     chunk re-hash). Mutates `ChunkIndex` only after the WAL commit barrier
     succeeds; falls back cleanly to a full reconciled snapshot on invalid
     path, directory/symlink/special file, missing parent/index, `PVM3` depth
     cap (`32`), or pack `> COMMIT_WAL_MAX_RECORD_BYTES`.
   - `DurabilityMode::{FullFsync, SyncData}` (`--sync-data` on CLI) separates
     hardware write-cache flush (`File::sync_all()`) from data-barrier flush
     (`File::sync_data()`). **Honest macOS note:** on macOS, Rust std's
     `File::sync_data()` still invokes `fcntl(F_FULLFSYNC)` (`4.04 ms` med vs
     `sync_all()` `4.11 ms` med, measured directly on this Mac). Because
     `prism-vault` keeps `#![forbid(unsafe_code)]` crate-wide (zero `extern "C"`
     FFI), `SyncData` delegates to `File::sync_data()` — using `fdatasync()` on
     Linux while remaining bound by `F_FULLFSYNC` (~4 ms) on macOS.
   - `Vault::create_snapshot_with_fault` now uses zero-clone `&str` parent maps
     (building `parent_v2_by_hash` lazily on stat-cache miss), removes the
     redundant unencrypted pack clone, skips unnecessary directory sorting /
     256 KiB read buffer alloc on cache hits, and `metadata_v3` skips
     redundant `create_dir_all`/`exists` syscalls on hot appends.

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

## 2A. Phase 9B.2 Uncontended Benchmark (`lab/realworld/v7_bench/vault_bench.py`)

Workload: 15 commits (`dd12725 .. a42bc4b`), `83,762,645 B` (`79.88 MiB`) total
logical, `14,861,994 B` incremental bytes changed. Platform: macOS 27.2.1 arm64,
`target/w-verifier/release/prism`, zero competing `rustc`/`cargo` builds (load
`3.17 → 4.43`; `restic`/`borg`/`kopia` not installed). Full raw JSON & log:
[`lab/realworld/v7_bench/evidence/phase9/vault/`](../lab/realworld/v7_bench/evidence/phase9/vault/).

| Mode | Total Physical (ALL meta) | Packs Only | StAmp | WrAmp | Med Inc ms | 1-File ms (CLI full) | Noop ms | Restore ms | RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 2,965,463 B | 2,374,143 B | 0.24× | 0.14× | 262.5 | 186.0 | 181.2 | 399.8 | 62.0 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL`) | 3,003,922 B | 2,681,852 B | 0.25× | 0.13× | **174.8** | 40.4 | 32.7 | **353.8** | **34.1 MiB** | 15/15 |
| `prism vault --v7` (`PVAE` encrypted) | 3,005,335 B | 2,682,512 B | 0.25× | 0.13× | 185.4 | 52.8 | 34.2 | 362.3 | 35.5 MiB | 15/15 |
| **`prism vault --ultra` (`PVM3+WAL`)** | **2,488,551 B** | **2,143,822 B** | **0.20×** | **0.10×** | 249.0 | **39.3** | **28.0** | 364.3 | 146.1 MiB | 15/15 |
| `git gc` (total `.git/`) | 2,982,003 B | 2,849,440 B | 0.24× | 0.19× | 250.6 | 74.7 | n/a | 208.7 | 11.0 MiB | 15/15 |
| `tar+zstd -3` | 20,316,883 B | 20,316,883 B | 1.66× | 1.31× | 659.7 | n/a | n/a | 3,252.8 | 22.2 MiB | 15/15 |
| `tar+zstd -19` | 15,754,620 B | 15,754,620 B | 1.29× | 1.02× | 1,679.1 | n/a | n/a | 3,327.9 | 100.7 MiB | 15/15 |

Key Phase 9B.2 measurements:
- **Encryption overhead (`PVAE` + `PVKM` vs unencrypted `--v7`):**
  **`+1,413 B` (`+0.047%`)** total across 15 commits (`keymeta=64 B`,
  `1-file pack=321 B` vs `277 B`, `1-file man=468 B` vs `424 B`),
  `sel_restore=50.4 ms` vs `47.9 ms`.
- **`--ultra` vs `git gc` total `.git/`:** **`-493,452 B` (`-16.5%`)**
  including all manifests, indexes, `sim.idx`, `stat_cache`, and `HEAD`;
  packs-only **`-24.8%`**.
- **600-file uncontended latency matrix (separating durability & cold CLI vs warm session):**
  - Cold CLI `--version`: `5.42 ms` med (`min 5.18 ms`)
  - Cold CLI `full-walk` (`FullFsync` / `SyncData`): `20.87 ms` / `20.33 ms` med
  - Cold CLI `--changed` (`FullFsync` / `SyncData`): **`17.09 ms` (`min 15.73 ms`)** / `24.94 ms` (`min 17.30 ms`) med
  - In-process `full_walk` (`FullFsync` / `SyncData`): **`14.24 ms`** / **`14.62 ms`** med (`< 15 ms`!)
  - Warm `VaultSession::snapshot_changed` (`FullFsync` / `SyncData`): **`9.12 ms` (`min 6.22 ms`)** / **`7.67 ms` (`min 5.63 ms`)** med
  - *Honest gap vs `< 2 ms`:* on macOS, `~4.04 ms` of warm `VaultSession` is the
    kernel `F_FULLFSYNC` barrier (since Rust std `sync_data()` also calls
    `F_FULLFSYNC` on macOS); the remaining `~1.6–5 ms` covers packing, CRC32C
    WAL append, and 3 materialized buffered atomic renames (`packs/`,
    `manifests/`, `HEAD`) plus `chunks.wal` / `stat_cache.wal`.
- **15-commit repo (~811+ files) `--changed`:** `--v7` `36.9 ms` (`FullFsync`) /
  `35.5 ms` (`SyncData`) vs `40.4 ms` full-walk vs `74.7 ms` `git add + commit`
  (`2.0×` faster than Git).

## 3. Crash-Recovery, Crypto & Integrity Verification

All `prism-vault` tests (`cargo test --release --locked --offline -p prism-vault`)
pass (**82/82**, **0 compiler warnings** in `prism-vault` and `vault_cmd.rs`):
- `vault_phase9` (2/2) + `crypto::tests` (5/5): RFC 8439 Sec. 2.3.2 / 2.5.2 /
  2.8.2 vectors, every-byte-flip tamper, AAD-swap, wrong-key, truncation,
  256-nonce uniqueness, PBKDF2 key-check tag, encrypted `rebuild_index`,
  unkeyed open/rebuild rejection, and warm `VaultSession` add/modify/delete/fallback.
- CLI encrypted E2E script: `init`, `snapshot`, `--changed`, `list`, `stats`,
  `verify`, `restore`, `restore-file`, `pin`, `unpin`, `pins`, `gc`, `compact`,
  `rebuild-index` + wrong/missing-key rejection all passed.
- `vault_crash_recovery` (4/4): **11 `PVM3+WAL` fault points** + **13 legacy
  direct-publish fault points** — **100% committed-state recovery, zero silent
  corruption** — plus cross-file rename+edit similarity delta, 35-commit `PVM3`
  delta compaction at depth 32, and mixed-pack compaction GC.
- `vault_attacks` (17/17), `vault_v2_durability` (7/7), `vault_v2_canonical`
  (4/4), `vault_v2_chunking` (4/4), `vault_delta` (3/3), `vault_demo` (4/4),
  `vault_v7` (3/3), `vault_inspector` (1/1), `vault_drive` (3/3), lib unit tests
  (30/30).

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

Already dispatched via `"vault"` in `crates/prism-cli/src/main.rs` (note: top-level `prism --help` currently omits `flush` and several `vault snapshot` flags such as `--v7`, `--ultra`, `--key-file`, `--changed`, `--changed-paths`, `--sync-data`, `--deferred-flush`, and `--no-stat-cache`; run `prism vault snapshot` with no arguments for the subcommand usage line):
- **Cold-open `--changed` reuse & `DurabilityMode::DeferredFlush` (Phase 10A):**
  - `recover_commit_wal_with_index` returns any already-decoded `ChunkIndex` and
    parsed `HEAD` straight into `Vault::open_and_snapshot_paths` /
    `VaultSession::open_with_opts` (eliminating duplicate `chunks.idx`
    decompress, duplicate `HEAD` reads, and full 60 KiB `stat_cache.bin` load
    on single-shot `--changed` calls; skips redundant `create_dir_all` when dirs
    exist).
  - `DurabilityMode::DeferredFlush` (`--deferred-flush` on CLI) appends
    CRC32C-framed records to `commit.wal` with **no** `fsync`/`F_FULLFSYNC` per
    snapshot — **explicitly NOT crash-durable until `VaultSession::flush()` /
    `Vault::flush()` / `prism vault flush <vault_dir>`** executes one batched
    hardware `F_FULLFSYNC` barrier on `commit.wal` (auto-checkpoint is also
    deferred until `flush()`).
  - Phase 10B.2 uncontended 600-file numbers (`target/w-verifier/release/prism`,
    load `4.81 → 5.45`; full 15-commit table in
    [`evidence/phase10/vault/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/vault/scorecard.md)):
    - Cold CLI `--changed`: `FullFsync` `20.12 ms` (`min 15.74`), `SyncData`
      `22.94 ms`, `DeferredFlush` (non-durable) **`15.89 ms` (`min 15.34`)**
      + `flush` `21.68 ms`. (Spawn baseline `--version`: `5.20 ms` med.)
    - In-process `full_walk`: `FullFsync` **`12.74 ms`** (`< 15 ms`!),
      `SyncData` `15.50 ms`, `DeferredFlush` **`9.11 ms` (`min 7.60`)**.
    - Warm `VaultSession::snapshot_changed`: `FullFsync` **`7.92 ms`**
      (`min 5.31`), `SyncData` **`7.54 ms`** (`min 5.31`), `DeferredFlush`
      **`3.73 ms` med (`min 1.34 ms`)** (`< 2 ms` engine floor!).
    - 15-commit repo (`4c3b609 .. eff4651`, `101.28 MiB` logical): **all three**
      modern modes beat `git gc` `.git/` (`3,668,749 B`): `--ultra`
      **`2,975,613 B` (`-18.9%`, packs `-26.1%`)**, `--v7` `3,649,763 B`,
      `--v7 (PVAE)` `3,651,255 B` (`+1,492 B` = **`+0.041%`** encryption
      overhead!). `--ultra --changed/FullFsync`: **`32.6 ms`** (`2.55×` vs Git
      `83.0 ms`). *Note: `restic` was detected at `/opt/homebrew/bin/restic`
      (wired into `vault_bench.py` in Phase 11A below); `borg`/`kopia` not installed.*

## 2B. Phase 11B.2 Uncontended Benchmark (incl. `restic 0.20.0`)

Phase 11A upgrades (pure Rust, `#![forbid(unsafe_code)]`, **82/82** `prism-vault`
tests PASS, **0 compiler warnings**):

- **Iterative in-place `PVM3` delta replay:**
  `metadata_v3::apply_pvm3_deltas_in_place` + iterative
  `Vault::load_manifest_any_depth` eliminate recursive full-table clones along
  `PVM3` delta chains while preserving `PVAE` AEAD checks, `PV3Z` unwrap,
  `compute_snapshot_id` verification, depth cap, and mixed V2→V3 parent checks.
- **`restic 0.20.0` wired into `lab/realworld/v7_bench/vault_bench.py`:**
  measures installed `/opt/homebrew/bin/restic` (`restic 0.20.0 compiled with
  go1.27.4 on darwin/arm64`, default `auto` compression, always encrypted)
  with isolated `RESTIC_CACHE_DIR` reported separately from `physical_bytes`,
  full SHA-256 restore verification, `--include` selective restore, noop, and
  1-file edit. `borg` and `kopia` are not installed (never faked).

**Official uncontended 15-commit benchmark** (`3333554 .. bd352e5`,
`134,371,664 B` / `128.15 MiB` logical, `17,777,137 B` latest, `24,009,101 B`
changed, `target/w-verifier/release/prism`, `load 2.52 → 3.00`, zero competing
builds; raw JSON & log in
[`lab/realworld/v7_bench/evidence/phase11/vault/`](../lab/realworld/v7_bench/evidence/phase11/vault/)):

| Mode | Total Physical (ALL meta) | Packs / Data | StAmp | WrAmp | Med Inc ms | 1-File ms (CLI full / `--changed`) | Noop ms | Restore ms | Sel. Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 4,239,207 B | 3,409,853 B | 0.24× | 0.13× | 383.7 | 226.3 / n/a | 226.8 | 564.4 | 52.3 | 62.0 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL`) | 4,315,754 B | 3,877,085 B | 0.24× | 0.13× | 267.7 | 49.8 / **34.2** | **34.1** | **474.0** | 52.6 | **35.8 MiB** | 15/15 |
| `prism vault --v7` (`PVAE` encrypted) | 4,317,196 B | 3,877,745 B | 0.24× | 0.13× | **266.0** | 52.1 / 34.7 | 34.7 | 485.2 | **49.9** | 36.5 MiB | 15/15 |
| **`prism vault --ultra` (`PVM3+WAL`)** | **3,369,127 B** | **2,931,533 B** | **0.19×** | **0.10×** | 545.0 | 93.3 / 36.4 | 34.7 | 570.4 | 96.0 | 107.0 MiB | 15/15 |
| `git gc` (total `.git/`) | 4,427,503 B | 4,257,260 B | 0.25× | 0.18× | 318.9 | 79.0 / n/a | n/a | **279.6** | n/a | 11.0 MiB | 15/15 |
| `restic` (`auto`, encrypted)* | 7,267,078 B | 7,182,999 B | 0.41× | 0.25× | 994.5 | 849.4 / n/a | 817.4 | 1,037.9 | 771.6 | 150.4 MiB | 15/15 |
| `tar+zstd -3` | 29,607,240 B | 29,607,240 B | 1.67× | 1.20× | 801.9 | n/a | n/a | 4,656.2 | n/a | 30.3 MiB | 15/15 |
| `tar+zstd -19` | 22,215,994 B | 22,215,994 B | 1.25× | 0.90× | 1,921.9 | n/a | n/a | 4,620.9 | n/a | 107.5 MiB | 15/15 |

\*`restic 0.20.0` always encrypts (`AES-256-CTR + Poly1305-AES`). Repo breakdown:
`data=7,182,999 B`, `snapshots=7,597 B`, `index=75,869 B` (`613 B`
`config`/`keys`). External `RESTIC_CACHE_DIR` was **`407,749 B`** (reported
separately from `physical_bytes`). `1-file` `data_added_packed=6,640 B`.
Uncontended comparisons:
- **vs `git gc` total `.git/`:** `--ultra` **`-23.9%` (`-1,058,376 B`, packs `-31.1%`)**,
  `--v7` **`-2.52%`**, `--v7 (PVAE)` **`-2.49%`** (`+1,442 B` = **`+0.033%`**
  encryption overhead). `--v7 --changed/FullFsync`: **`2.31×` faster** than Git (`34.2` vs `79.0 ms`).
- **vs `restic 0.20.0` (encrypted vs encrypted):** `--v7 (PVAE)` is **`-40.6%`
  smaller**, **`3.74×` faster** incremental, **`16.3×` faster** full-walk 1-file
  (**`24.5×`** via `--changed/FullFsync`), **`15.5×` faster** selective restore,
  **`24.0×` faster** noop (`--v7`), **`2.19×` faster** full restore (`--v7`),
  at **`36.5 MiB`** RSS vs `150.4 MiB`. `--ultra` is **`-53.6%` smaller** than `restic`.
- **600-file uncontended 3-tier latency matrix:**
  - `--version`: **`4.77 ms`** (`min 4.34`) | cold `open_and_snapshot_paths` (rev 6): **`11.32 ms`** (`init+wal=3.76 ms`, `load_manifest=1.66 ms`).
  - Cold CLI `--changed`: `FullFsync` **`16.84 ms`** (`min 15.83`), `SyncData` **`18.80 ms`**, `DeferredFlush` (non-durable) **`13.56 ms` (`min 13.04`, `< 15 ms`!)** + `flush 17.53 ms`.
  - In-process `full_walk`: `FullFsync` **`13.02 ms`**, `SyncData` **`14.02 ms`**, `DeferredFlush` **`7.51 ms`**.
  - Warm `VaultSession::snapshot_changed`: `FullFsync` **`8.07 ms`** (`min 6.77`), `SyncData` **`7.83 ms`** (`min 5.77`), `DeferredFlush` **`3.36 ms`** (`min 2.12`) + `flush 20.96 ms`.

## 2C. Phase 12B.2 Uncontended Benchmark (`PV7P\x02` Lazy `--ultra` + `PV7I\x01`)

Phase 12A upgrades (pure Rust, `#![forbid(unsafe_code)]`, **83/83** `prism-vault`
tests PASS, **0 compiler warnings**):

- **Bucket-grouped lazy-segment `PV7P\x02\0\0\0` (`V7Ultra`, `> 256 KiB`, `>= 2` entries):**
  isolates `deltas`, `docs`, `code+data`, and `other` into independent `PZS\x07`
  L9 segments with a `PZS\x07` L3 directory so `sel_restore` and full-walk delta
  base reads decode only the target bucket (`PV7P\x01` remains readable; `PVAE`
  wraps the full pack).
- **`PV7I\x01\0\0\0` `chunks.idx` wrapper + zero-clone cold path:** replaces
  legacy `prism_vm` `PVZ\x01` on `chunks.idx` with `PZS\x07` L3 + `HashMap`
  (`PVZ\x01` and raw `PVCI\x01` still accepted), adds `commit_record_snapshot_id`
  + linear `apply_pvm3_deltas_in_place` (`total_ops <= 16`) in `metadata_v3.rs`,
  and adds `resident: bool` in `VaultSession::open_with_opts` to skip eager
  `HashMap` builds on single-shot `--changed`.

**Official uncontended 15-commit benchmark** (`cc4c37d .. f107868`,
`167,162,643 B` / `159.42 MiB` logical, `20,292,730 B` latest, `27,536,293 B`
changed, `target/w-verifier/release/prism`, `active rustc/cargo: none`,
`load 3.99 → 5.92`; raw JSON & log in
[`lab/realworld/v7_bench/evidence/phase12/vault/`](../lab/realworld/v7_bench/evidence/phase12/vault/)):

| Mode | Total Physical (ALL meta) | Packs / Data | StAmp | WrAmp | Med Inc ms | 1-File ms (CLI full / `--changed`) | Noop ms | Restore ms | Sel. Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 4,818,354 B | 3,864,013 B | 0.24× | 0.13× | 459.6 | 256.0 / n/a | 234.6 | 592.3 | 60.0 | 70.6 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL+PV7I`) | 4,926,037 B | 4,416,533 B | 0.24× | 0.12× | 268.7 | 55.5 / **28.3** | **33.5** | **517.5** | 51.5 | **38.8 MiB** | 15/15 |
| `prism vault --v7` (`PVAE` encrypted) | 4,927,252 B | 4,417,193 B | 0.24× | 0.12× | **243.6** | 58.3 / 35.9 | 35.0 | 520.1 | 57.4 | 40.0 MiB | 15/15 |
| **`prism vault --ultra` (`PV7P\x02+WAL`)** | **4,065,095 B** | **3,543,863 B** | **0.20×** | **0.10×** | 608.6 | **51.7** / 37.6 | 35.3 | 626.7 | **48.7** | 93.4 MiB | 15/15 |
| `git gc` (total `.git/`) | 5,039,333 B | 4,850,595 B | 0.25× | 0.18× | 321.9 | 68.5 / n/a | n/a | **298.1** | n/a | 11.0 MiB | 15/15 |
| `restic` (`auto`, encrypted)* | 8,572,336 B | 8,480,820 B | 0.42× | 0.25× | 1,001.8 | 859.7 / n/a | 819.6 | 1,039.1 | 768.2 | 159.2 MiB | 15/15 |
| `tar+zstd -3` | 35,638,605 B | 35,638,605 B | 1.76× | 1.25× | 1,052.9 | n/a | n/a | 5,254.6 | n/a | 33.6 MiB | 15/15 |
| `tar+zstd -19` | 26,377,750 B | 26,377,750 B | 1.30× | 0.92× | 3,157.1 | n/a | n/a | 5,428.6 | n/a | 110.6 MiB | 15/15 |

\*`restic 0.20.0` always encrypts (`AES-256-CTR + Poly1305-AES`); repo remainder
is `613 B` (`config`/`keys`). External `RESTIC_CACHE_DIR` was **`438,552 B`**
(reported separately from `physical_bytes`).
- **`--ultra` random access fixed:** `sel_restore` dropped `96.0 →` **`48.7 ms`**
  (`15.8×` vs `restic`), `full-walk 1-file` dropped `93.3 →` **`51.7 ms`**
  (`RSS 107.0 → 93.4 MiB`), while still beating `.git/` by **`-19.3%`
  (`-974,238 B`, packs `-26.9%`)** and `restic` by **`-52.6%`**.
- **vs `restic 0.20.0`:** `--v7 (PVAE)` (`+1,215 B` = **`+0.025%`** enc overhead)
  is **`-42.5%` smaller**, **`4.11×` faster** incremental, **`23.9×` faster**
  `--changed/FullFsync` (`--v7`: **`30.4×`** at `28.3 ms`, **`2.42×`** vs Git!),
  and **`13.4×` faster** selective restore at `40.0 MiB` RSS vs `159.2 MiB`.
- **600-file uncontended 3-tier latency matrix (`--version` `4.72 ms` med / `4.28` min):**
  - Cold CLI `--changed`: `FullFsync` `16.90 ms` (`min 16.55`), `SyncData`
    **`15.83 ms` (`min 14.98`)**, `DeferredFlush` (non-durable) **`12.14 ms`
    (`min 11.39`)** + `flush 15.50 ms`.
  - In-process `full_walk`: `FullFsync` **`13.34 ms`**, `SyncData` **`13.82 ms`**,
    `DeferredFlush` **`8.88 ms`**.
  - Warm `VaultSession`: `FullFsync` **`7.83 ms`** (`min 6.06`), `SyncData`
    **`7.95 ms`** (`min 5.66`), `DeferredFlush` **`3.19 ms`** (`min 2.33`) +
    `flush 20.48 ms`. *(Honest gap: macOS `F_FULLFSYNC` `~4.04 ms` + `4.72 ms`
    spawn keep cold CLI `FullFsync` at `16.90 ms` med.)*

- `prism vault flush <vault> [--key-file <path>]`
- `prism vault init <vault> [--chunk-kb <avg>] [--key-file <path>]`
- `prism vault snapshot <vault> <src> [--v7 | --ultra] [--legacy-meta] [--no-stat-cache] [--sync-data | --deferred-flush] [--key-file <path>] [--changed <rel> | --changed-paths <file>] [--label <l>] [--json]`
- `prism vault <list|stats|restore|restore-file|verify|export|pin|unpin|pins|gc|compact|rebuild-index> ... [--key-file <path>]`
- `prism vault inspect <dir> [--vault <vault>] [--json]`
- `prism vault drive <init|write|read|stat|ls|rename|rm|checkpoint|evict|restore-version|status> ...`
