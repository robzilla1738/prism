# prism-vault

Vault stores immutable snapshots in local content-addressed packs. Legacy
defaults write `PZM\x01` packs with v2 text manifests (`PRISM_VAULT_MANIFEST_V2`),
while modern modes (`--v7` / `--ultra`) write `PV7P\x01` / `PV7P\x02` (`PZS\x07`)
solid packs, compact binary `PVM3\x01` base/delta manifests, `commit.wal`,
`PV7I\x01` chunk indexes, `PVSC\x02` stat cache, `PVSM\x01` similarity index,
and optional `PVAE\x01` encryption. See [`docs/VAULT.md`](../../docs/VAULT.md)
for the complete current architecture and Phase 12B.2 benchmarks; the sections
below retain original v2 text-manifest details for reference. The manifest
version is independent of the [v2 archive draft](../../docs/V2-SPEC.md)
and the [standalone stream formats](../../docs/STREAMS.md).

**Storage & encryption limits.** Vault assumes a single writer and has no
independent security audit — keep a separate recovery copy. Without
`--key-file`, snapshots are stored unencrypted. With `--key-file` (requires
`--v7` or `--ultra`; `LegacyPzm` rejects encryption), `PVAE\x01`
ChaCha20-Poly1305 seals `packs/*.pzm`, `manifests/*`, and `.prism/search/*`
sidecars; auxiliary files (`index/stat_cache.{bin,wal}`, `index/chunks.{idx,wal}`,
`index/sim.idx`, `commit.wal` framing & `index_entries` paths, `pins.manifest`,
`HEAD`, `cdc.conf`, `vault.keymeta`), `PrismDrive` (`hot/` + `meta/`), and
`prism vault export` `.pzm` output remain **unencrypted** on disk. See
[`SECURITY.md`](../../SECURITY.md).

## Layout

Current Vault layout (legacy v2 vaults omit `vault.keymeta`, `commit.wal`,
`*.wal`, `stat_cache.bin`, and `sim.idx`):

```text
vault_dir/
  HEAD                          current snapshot id (hex + '\n'), updated last
  cdc.conf                      optional CLI FastCDC avg_kb config
  vault.keymeta                 optional 64 B PVKM\x01 key check (present iff encrypted)
  pins.manifest                 durable legal holds / snapshot pins (GC roots)
  commit.wal                    PVCJ\x01 atomic commit journal (--v7 / --ultra)
  manifests/<snapshot-id>.manifest
  packs/<pack-id>.pzm           immutable PZM\x01 or PV7P\x01 / PV7P\x02 chunk packs
  index/chunks.idx              rebuildable chunk location index (PVCI\x01 / PV7I\x01 / PVZ\x01)
  index/chunks.wal              append-only chunk location WAL (PVCW\x01)
  index/stat_cache.bin          local stat cache (PVSC\x02 / PVSC\x01)
  index/stat_cache.wal          append-only stat-cache WAL (PVSW\x01)
  index/sim.idx                 rolling superfeature similarity index (PVSM\x01)
```

## How a v2 snapshot works

1. **Scan** the source tree (sorted relative paths, regular files only),
   streaming a SHA-256 per file. Unchanged files already present in a v2 parent
   snapshot reuse their exact representation (including peeled canonical chunks)
   without a second read after hashing.
2. **Post-peel canonical chunking (with Never-Bloat fallback)**:
   - For container files (`.pdf`, `.ai`, `.zip`, `.docx`, `.xlsx`, `.pptx`,
     `.odt`, `.ods`, `.tar`, `.gz`, `.tgz`, `.zlib`, `.zz`, `.png`, `.jpg`,
     `.jpeg`) within `VaultConfig::max_peel_bytes` (default 32 MiB), attempt
     bit-exact peeling via `prism-peel` into canonical stream(s) plus a compact
     `PVCR\x01` replay recipe.
   - **Verify bit-exact roundtrip** directly from the serialized `PVCR\x01`
     recipe and chunk slices *before* accepting the peel.
   - Chunk each canonical stream with deterministic FastCDC so edits or
     recompression inside a container reuse unchanged inner chunks across
     snapshots.
   - Run a **Never-Bloat** guard comparing estimated compressed cost of *new*
     (unseen) peeled chunks + recipe against *new* raw CDC chunks. Unbeneficial
     or unpeelable containers fall back cleanly to raw FastCDC chunking.
3. **Deterministic FastCDC** (`src/cdc.rs`):
   - Normalized gear-hash chunker using a fixed deterministic seed
     (`0x9E37_79B9_7F4A_7C15`), default `min=16 KiB / avg=64 KiB / max=256 KiB`
     (configurable via `CdcConfig` and persisted in each v2 manifest header).
   - Non-peelable files stream through `chunk_reader` with bounded RAM while
     verifying the re-read size + SHA-256 against the scan digest (closing the
     scan-to-pack mutation window).
4. **Content-addressed chunk store**:
   - Unique unseen chunks (and `PVCR\x01` recipe blobs) are batched into one
     immutable `.pzm` pack (`packs/<pack-id>.pzm`), leveraging Prism compression
     across the pack.
   - For full chunks, single-chunk raw files keep their relative path as the pack entry path
     (unless reserved or colliding) so pack inspection and v1 expectations stay
     readable; multi-chunk raw files, canonical streams, and recipes use
     `chunks/<sha256>`.
5. **Revision deltas.** By default, `VaultConfig::enable_delta` lets Vault
   compare a changed chunk with chunks from the same path in the parent
   snapshot. A selected [delta](src/delta.rs) occupies a
   `deltas/<target_sha256>.<base_sha256>` pack entry containing a `PVDL\x01`
   record. The writer limits new chains to eight deltas. Restore needs the
   base chunks as well as the delta records, and checks the reconstructed
   chunk digest. Use `export_pzm` to create a self-contained archive.
6. **Publish order**:
   `pack (synced & verified) -> manifest (synced & renamed) -> index/chunks.idx (updated, rebuildable) -> HEAD (synced & renamed last)`.

## Manifest formats

The layouts here and in the index section describe **unwrapped** bytes.
The [storage layer](src/stored.rs) can wrap a manifest or chunk index in
`PVZ\x01`, a little-endian 64-bit raw length and one Prism cluster frame
when this saves space. Readers accept either form. Snapshot IDs use the
unwrapped manifest. A reader that only understands plain metadata or full
chunks cannot restore every vault written with these features.


### Manifest v2 (`PRISM_VAULT_MANIFEST_V2`)

```text
PRISM_VAULT_MANIFEST_V2
parent <hex64|->
label <percent-escaped|->
pack <hex64>
cdc fastcdc-gear-v1 <min_chunk> <avg_chunk> <max_chunk>
peel <0|1>
files <file_count>
packed_chunks <new_unique_chunks_in_this_pack>
unique_chunks <distinct_chunks_referenced>
reused_chunks <chunk_refs_not_packed_here>
peeled_files <count>
raw_files <count>
F <sha256-hex64> <mode> <size> <mtime> <raw|peel> <pack-id-hex64> <pack-path> <chunk-count> <recipe-sha256|-> <recipe-len> <path>
C <chunk-sha256-hex64> <chunk-len>
```

### Manifest v1 (`PRISM_VAULT_MANIFEST_V1`)

Fully readable, verifiable, exportable, pinnable, and restorable seamlessly,
including mixed `v1 -> v2` chains (creating a v2 snapshot on top of a v1 parent
chunks the logical files into the v2 chunk store).

Paths and labels are percent-escaped byte-wise outside `[A-Za-z0-9._/-]`,
entries are sorted strictly ascending, traversal/dot/backslash paths are
rejected at parse time, and loading any manifest recomputes its snapshot id
(`SHA256(parent_digest || manifest_bytes)`).

## Rebuildable chunk index (`index/chunks.idx`)

Binary format `PVCI\x01\0\0\0`:
- Header (24 bytes): magic, `pack_count: u64 LE`, `entry_count: u64 LE`
- Sorted unique pack table (`pack_count * 32` bytes)
- Sorted chunk entries (`sha256`, `pack_idx: u32 LE`, `raw_len: u64 LE`,
  `path_len: u16 LE`, UTF-8 `pack_path`)
- Footer (36 bytes): `CRC32` + `SHA-256` over header, pack table, and entries

If `index/chunks.idx` is deleted, `rebuild_index()` reconstructs it solely from
`packs/*.pzm` (skipping unopenable unreferenced crash leftovers and counting
them in `RebuildStats::packs_skipped`). If `index/chunks.idx` is present but
corrupted, reads and GC fail loudly with `VaultError::CorruptIndex` until
`rebuild_index()` is called.

## Durability, legal holds, GC, restore, and export

- **Pins / legal holds** (`pin(id, reason)`, `unpin(id)`, `pins()`): stored
  durably in `pins.manifest` (`PRISM_VAULT_PINS_V1`). Every pinned snapshot and
  its ancestry chain are protected GC roots even if `HEAD` moves elsewhere.
- **Mark-and-sweep GC**: `gc_dry_run()` and `gc_dry_run_detailed()` compute
  reachability from `HEAD` plus all pinned roots without deleting anything.
  `cleanup_orphans()` deletes orphans and prunes removed packs from the index;
  `cleanup_orphans_to_quarantine(dir)` moves orphans into a quarantine directory
  preserving relative paths instead of deleting silently.
- **Staged, traversal-safe, symlink-safe restore**: every chunk (and recipe) is
  verified by length and SHA-256, reconstructed files are verified against the
  manifest SHA-256 and size into a sibling `.restore-tmp-*` directory,
  destination conflicts (symlink ancestors, file/dir swaps) are rejected before
  merge, and only then are files atomically renamed into place. Raw files stream
  chunk-by-chunk with bounded RAM.
- **Offline export**: `export_pzm(id, out)` / `export_snapshot(id, out)` write a
  self-contained `.pzm` containing every logical file, verified offline via
  `StreamArchiveReader` (file count + per-file SHA-256) before atomic publish.

## API overview

```rust
let vault = prism_vault::Vault::init(vault_dir)?;
// or: Vault::init_with_config(vault_dir, VaultConfig { enable_delta: false, ..VaultConfig::default() })?;

let v1 = vault.create_snapshot(src_dir, "v1")?;
let (v2, snap_stats) = vault.create_snapshot_with_stats(src_dir, "v2")?;
let m2 = vault.load_manifest_v2(&v2)?;          // or load_manifest() for v1/v2 compat
let stats = vault.stats()?;                      // VaultStats
let snapshots = vault.list()?;                   // oldest first, seq = depth

vault.verify_snapshot(&v2)?;
vault.restore(&v2, dest_dir)?;
vault.export_snapshot(&v2, out_path)?;           // alias for export_pzm

vault.pin(&v2, "legal hold 2026-Q4")?;
let pins = vault.pins()?;
vault.unpin(&v2)?;

let gc = vault.gc_dry_run_detailed()?;           // or gc_dry_run()
vault.cleanup_orphans_to_quarantine(q_dir)?;     // or cleanup_orphans()
let rb = vault.rebuild_index()?;                 // recover index/ from packs/*.pzm
```

## Historical measurements

The following fixture results use `v1`, `v2` and `v3` as **revision labels**.
They describe earlier runs. Current defaults include revision deltas and
metadata compression, so rerunning the tests can produce different byte
counts. See [the format 1.2 report](../../lab/RESULTS-1.2.md) for the
Office/PDF and small-project history comparisons.

### Single-file FastCDC dedup (`tests/vault_v2_chunking.rs`)

- **1-byte edit in 10 MiB pseudo-random file**:
  - v1 pack: `10,498,716` B (`135` chunks)
  - v2 pack: `70,627` B (`new=1`, `reused=134`) + `10,445` B manifest =
    `81,072` B delta (**0.77%** of 10 MiB)
  - Total vault physical bytes: `10,606,265` B vs `20,971,520` B logical
- **Insert/delete shift near start of 4 MiB file**:
  - v1 pack: `4,199,970` B (`54` chunks)
  - v2 (+37 B inserted at offset 1024): `21,658` B (`new=1`, `reused=53`, **98.1%** reuse)
  - v3 (-113 B deleted at offset 500): `21,508` B (`new=1`, `reused=53`, **98.1%** reuse)

### Canonical peeling (`tests/vault_v2_canonical.rs`)

- **Reframed `.docx` (identical 150 KB plaintext, different DEFLATE block framing)**:
  - v1 pack: `150,737` B -> v2 pack: `571` B (**0.38%** of v1 pack)
- **[Synthetic v1 showcase](../../samples/README.md) and generated containers**:
  - The four-stream `atlas_panels.pdf` and the generated multi-stream PDF,
    ZIP/Office, TAR, GZIP, and PNG cases peel and restore byte-for-byte.
  - Non-peelable `plain.pdf` cleanly falls back to raw CDC.
  - The SOF0/SOF2 pair (`tiles_baseline_sof0.jpg`, `tiles_progressive_sof2.jpg`)
    shares a coefficient grid. Vault checks byte-exact restore and verifies
    chunk reuse when both entries peel. In the separate standalone archive
    test, the progressive JPEG alone falls back to raw under the Never-Bloat
    guard, while the baseline JPEG peels profitably.

### Multi-revision benchmark (4 revisions, 22.27 MiB total logical)

Workload: 4 MiB binary (1-byte edits + rev-3 start shift), 600 KiB multi-member
ZIP (1 member edited per rev), 480 KiB multi-member TAR (1 member resized per
rev), 360 KiB multi-stream PDF (annotation edited per rev), 200 KiB GZIP
(header timestamp/name changed per rev).

| mode | pack_bytes | manifest_bytes | index_bytes | physical_total | vs logical | unique_chunks | reused_chunks | peeled (latest) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole-file MVP | 22,865,733 | 6,401 | 1,256 | 22,873,455 | 97.9% | 19 | 1 | 0 |
| raw FastCDC | 7,466,310 | 28,373 | 11,303 | 7,506,051 | 32.1% | 95 | 209 | 0 |
| canonical FastCDC | 6,452,602 | 33,397 | 13,292 | 6,499,356 | 27.8% | 112 | 264 | 4 |

### Legacy demo (`tests/vault_demo.rs`, 20 files x 4 KiB = 81,920 B)

- v1 pack: `6,157` B (20 files)
- v2 incremental pack (2 changed + 1 renamed): `1,140` B (`packed_files=2`, 18.5% of v1)
- unchanged rescan pack: `47` B (empty-pack overhead)
- standalone `export_pzm(v2)`: `6,201` B, verified offline

## Explicit remaining limitations

- **Partial encryption scope (`--key-file`):** Encryption is opt-in and
  requires `--v7` or `--ultra` with a raw 32-byte or 64-hex-char key file (no
  passphrase prompt/KDF on CLI). Even with `--key-file`, auxiliary metadata
  (`index/stat_cache.{bin,wal}`, `index/chunks.{idx,wal}`, `index/sim.idx`,
  `commit.wal` framing & `index_entries` paths, `pins.manifest`, `HEAD`,
  `cdc.conf`, `vault.keymeta`), `PrismDrive` (`hot/` + `meta/`), and
  `prism vault export` `.pzm` output (`passphrase: None`) remain unencrypted.
  Unencrypted vaults store all packs and metadata in plaintext.
- **Single writer**: no inter-process locking or concurrent writer coordination.
- **No remote sync / replication**: local filesystem store only.
- **Compaction implemented (`Vault::compact` / `prism vault compact`):**
  Unreachable chunks inside retained mixed packs can now be reclaimed via
  `compact` (dry-run by default; pass `--apply` to repack and replace mixed
  packs with 36-byte stubs). See [`docs/VAULT.md`](../../docs/VAULT.md).
- **In-memory index**: `ChunkIndex` is loaded into a `BTreeMap` during active
  operations (compact binary format on disk; not yet paged/mmapped for billions
  of chunks).
- **JPEG DCT hints**: raw JPEG DCT grids stored as generic `chunks/<sha256>`
  entries do not carry `DctHint` metadata into `prism-archive`, so a lone JPEG
  can fall back to raw under the Never-Bloat guard.
- **Regular files only**: symlinks, special files, non-UTF-8 paths, and Unix
  filenames containing backslashes are rejected; empty directories are not
  recorded; `mtime` is recorded in the manifest but not re-applied on restore.

## Run the tests

```sh
cargo test --release --offline -p prism-vault -- --nocapture
```
