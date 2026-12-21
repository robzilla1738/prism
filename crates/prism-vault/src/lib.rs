#![forbid(unsafe_code)]

//! `prism-vault` — persistent, immutable snapshot store over Prism `.pzm`
//! packs with **content-defined canonical chunk-level deduplication** (v2) and
//! full read/restore compatibility with v1 whole-file manifests.
//!
//! # Layout
//!
//! ```text
//! vault_dir/
//!   HEAD                          # current snapshot id (hex + '\n'), updated last, atomically
//!   pins.manifest                 # durable legal holds / snapshot pins (GC roots)
//!   manifests/<snapshot-id>.manifest  # text manifest, stored in a PVZ\x01 compressed wrapper
//!   packs/<pack-id>.pzm           # immutable Prism-compressed chunk packs
//!   index/chunks.idx              # rebuildable chunk location index (PVCI\x01, PVZ\x01-wrapped)
//! ```
//!
//! # How a v2 snapshot works
//!
//! 1. **Scan** the source tree (sorted relative paths, regular files only),
//!    streaming a SHA-256 per file. Unchanged files present in the parent
//!    snapshot reuse their exact representation without being re-read.
//! 2. **Post-peel canonical chunking (with Never-Bloat fallback)**: for
//!    container files (`.pdf`, `.zip`, `.docx`, `.xlsx`, `.tar`, `.gz`, `.png`,
//!    `.jpg`/`.jpeg`, etc.) within `max_peel_bytes`, attempt bit-exact peeling
//!    via `prism-peel`, verify byte-identical replay before accepting, chunk
//!    each canonical stream with deterministic FastCDC, and fall back to raw
//!    FastCDC chunking if peeling fails or would bloat new stored bytes.
//! 3. **Content-addressed chunk store**: unique unseen chunks (and compact
//!    `PVCR\x01` replay recipes for peeled files) are batched into one
//!    immutable `.pzm` pack (`packs/<pack-id>.pzm`), leveraging Prism
//!    compression across the pack. Re-reading raw files checks the streamed
//!    size+SHA-256 against the scan digest to close the scan→pack TOCTOU race.
//! 4. **Strict atomic publish order**:
//!    `pack (synced & verified) → manifest (synced & renamed) → index (updated, rebuildable) → HEAD (synced & renamed last)`.
//!
//! # Recovery, safety, and GC
//!
//! - `index/chunks.idx` is strictly derived: deleting or corrupting it never
//!   loses data. [`Vault::rebuild_index`] reconstructs it solely from
//!   `packs/*.pzm`. A corrupt index fails reads loudly until rebuilt.
//! - [`Vault::pin`] / [`Vault::unpin`] / [`Vault::pins`] manage durable legal
//!   holds that protect snapshot IDs (and their ancestry + reachable chunks /
//!   packs) from garbage collection even when unreachable from `HEAD`.
//! - [`Vault::gc_dry_run`], [`Vault::cleanup_orphans`], and
//!   [`Vault::cleanup_orphans_to_quarantine`] perform mark-and-sweep across
//!   `HEAD` plus all pinned roots.
//! - Restore is staged in a sibling temp directory, traversal-safe, symlink-
//!   safe, and verifies every chunk and reconstructed file's SHA-256 before
//!   moving anything into place.
//! - `PRISM_VAULT_MANIFEST_V1` snapshots remain fully readable, verifiable,
//!   exportable, and restorable.
//!
//! # Explicit limitations
//!
//! - Packs are unencrypted at rest (no vault passphrase management yet).
//! - Single writer assumed (no inter-process lockfile).
//! - No remote replication / sync protocol.
//! - Regular files only; symlinks, special files, non-UTF-8 paths, and Unix
//!   filenames containing backslashes are rejected loudly; empty dirs are not
//!   recorded; mtime is recorded but not re-applied on restore.
//! - Mixed packs containing both reachable and unreachable chunks (after
//!   unpinning a snapshot that shared a pack with a retained snapshot) are
//!   retained; pack compaction/repacking is not yet implemented.

pub mod cdc;
pub mod crypto;
mod delta;
pub mod drive;
mod index;
pub mod inspector;
mod manifest;
pub mod metadata_v3;
mod peel;
mod pins;
pub mod session;
mod similarity;
mod stat_cache;
mod stored;
mod v7_pack;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_archive::{
    pack_files_to_vec_with_options, InputMemFile, PackOptions, StreamArchiveReader,
};
use prism_isa::{hex_sha256, sha256, Sha256};

pub use cdc::{CdcConfig, CDC_ALGO_ID, DEFAULT_AVG_CHUNK, DEFAULT_MAX_CHUNK, DEFAULT_MIN_CHUNK};
pub use crypto::{DurabilityMode, VaultKey, DEFAULT_PBKDF2_ITERS};
pub use drive::{
    DriveConfig, DriveEntry, DriveFaultPoint, DriveSpaceReport, EntryKind, PrismDrive,
    SparseExtent,
};
pub use index::RebuildStats;
pub use inspector::{
    inspect_path, ArtifactKind, ClassifiedDir, DuplicateGroup, HardlinkGroup, InspectionReport,
    SparseFileInfo, VaultOverheadReport,
};
pub use manifest::{ChunkRef, FileRepr, ManifestV2, ManifestV2Entry};
pub use metadata_v3::{FaultPoint, MetadataFormat};
pub use pins::PinEntry;
pub use session::VaultSession;
pub use v7_pack::PackCodec;

use index::{
    index_file_size, rebuild_index_from_packs, save_index, try_load_index, ChunkIndex, ChunkLoc,
};
use manifest::{
    compute_pack_id_v2, compute_pack_id_v7, compute_snapshot_id, is_hex64, parse_manifest_any,
    safe_rel_path, serialize_manifest_v2, ParsedManifest,
};
use peel::{looks_peelable_candidate, reconstruct_from_recipe, try_peel_and_chunk};
use pins::{load_pins, pins_file_size, save_pins};
use stat_cache::{FileStatKey, StatCache, StatCacheEntry};
use v7_pack::V7PackReader;

const DEFAULT_PACK_LEVEL: u8 = 6;
const DEFAULT_MAX_PEEL_BYTES: u64 = 32 * 1024 * 1024;
const MAX_OPEN_PACK_READERS: usize = 16;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum VaultError {
    Io(std::io::Error),
    /// A manifest file is malformed or fails its id check.
    InvalidManifest(String),
    MissingSnapshot(String),
    MissingPack(String),
    /// Bytes extracted from a pack or re-read during snapshot do not match hash/size.
    ChecksumMismatch(String),
    /// Pack creation/reading/replay through prism-archive/prism-vm failed.
    Pack(String),
    InvalidPath(String),
    Unsupported(String),
    InvalidSnapshotId(String),
    InvalidHead(String),
    /// The derived chunk index (`index/chunks.idx`) is corrupt or unreadable;
    /// call [`Vault::rebuild_index`] to recover it from `packs/*.pzm`.
    CorruptIndex(String),
}

impl fmt::Display for VaultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VaultError::Io(e) => write!(f, "io error: {e}"),
            VaultError::InvalidManifest(s) => write!(f, "invalid manifest: {s}"),
            VaultError::MissingSnapshot(id) => write!(f, "snapshot not found: {id}"),
            VaultError::MissingPack(id) => write!(f, "pack not found: {id}"),
            VaultError::ChecksumMismatch(s) => write!(f, "checksum mismatch: {s}"),
            VaultError::Pack(s) => write!(f, "pack error: {s}"),
            VaultError::InvalidPath(s) => write!(f, "invalid path: {s}"),
            VaultError::Unsupported(s) => write!(f, "unsupported: {s}"),
            VaultError::InvalidSnapshotId(s) => write!(f, "invalid snapshot id: {s}"),
            VaultError::InvalidHead(s) => write!(f, "invalid HEAD: {s}"),
            VaultError::CorruptIndex(s) => write!(f, "corrupt chunk index: {s}"),
        }
    }
}

impl std::error::Error for VaultError {}

impl From<std::io::Error> for VaultError {
    fn from(e: std::io::Error) -> Self {
        VaultError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, VaultError>;

// ---------------------------------------------------------------------------
// Public data types (existing types kept source-compatible!)
// ---------------------------------------------------------------------------

/// A snapshot id: lowercase hex SHA-256 (64 chars).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(pub String);

impl SnapshotId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SnapshotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::str::FromStr for SnapshotId {
    type Err = VaultError;
    fn from_str(s: &str) -> Result<Self> {
        if is_hex64(s) {
            Ok(SnapshotId(s.to_ascii_lowercase()))
        } else {
            Err(VaultError::InvalidSnapshotId(s.to_string()))
        }
    }
}

/// One file entry in a manifest (v1 view; returned by [`Vault::load_manifest`]
/// for both v1 and v2 manifests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEntry {
    /// Logical path in the snapshot (relative, '/'-separated).
    pub path: String,
    /// Hex SHA-256 of the file content.
    pub sha256: String,
    /// Unix permission bits (low 12 bits); `0o644` on non-Unix platforms.
    pub mode: u32,
    pub size: u64,
    /// mtime, seconds since the Unix epoch (0 if unavailable/pre-epoch).
    pub mtime: u64,
    /// Pack that physically contains these bytes (or representative first chunk
    /// pack for multi-chunk/peeled v2 entries).
    pub pack_id: String,
    /// Path under which the bytes are stored inside that pack.
    pub pack_path: String,
}

/// A parsed, id-verified manifest (v1 view; works for both v1 and v2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub parent: Option<SnapshotId>,
    pub label: String,
    /// Pack created by this snapshot (may contain zero files/chunks).
    pub pack_id: String,
    /// Number of files (v1) or new unique chunks (v2) physically packed in this snapshot's pack.
    pub packed_files: usize,
    pub entries: Vec<ManifestEntry>,
}

/// Summary of one retained snapshot, as returned by [`Vault::list`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub id: SnapshotId,
    pub parent: Option<SnapshotId>,
    pub label: String,
    /// Depth in the HEAD chain (root = 0).
    pub seq: u64,
    pub file_count: usize,
    /// Files (v1) or new unique chunks (v2) physically present in this snapshot's own pack.
    pub packed_files: usize,
    pub pack_id: String,
    /// On-disk size of this snapshot's own pack, in bytes.
    pub pack_bytes: u64,
    /// Sum of logical file sizes in the snapshot.
    pub logical_bytes: u64,
}

/// Result of [`Vault::verify_snapshot`]: every manifest entry was reconstructed
/// from its pack(s)/chunk(s) and matched against the manifest SHA-256 and size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotVerification {
    pub snapshot_id: SnapshotId,
    /// Manifest entries extracted and hash-checked.
    pub files_checked: usize,
    /// Distinct packs opened (referenced entry/chunk packs plus this snapshot's
    /// own pack, which must exist even when empty).
    pub packs_checked: usize,
    /// Sum of logical file sizes in the snapshot.
    pub logical_bytes: u64,
}

/// Result of a garbage-collection scan. All path lists are sorted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcReport {
    /// `.pzm` files in `packs/` not referenced by HEAD or any pinned root.
    pub orphan_packs: Vec<PathBuf>,
    /// `.manifest` files not reachable from HEAD or any pinned root.
    pub orphan_manifests: Vec<PathBuf>,
    /// Leftover temp files from interrupted publishes (any directory).
    pub orphan_temps: Vec<PathBuf>,
    /// Pack paths referenced by retained manifests (not removed).
    pub retained_packs: Vec<PathBuf>,
}

/// Extended mark-and-sweep GC report including chunk-level reachability and
/// pinned root visibility.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DetailedGcReport {
    pub base: GcReport,
    pub retained_snapshots: usize,
    pub pinned_roots: Vec<SnapshotId>,
    pub reachable_chunks: usize,
    /// Indexed chunks sitting inside retained packs that are no longer
    /// referenced by any retained snapshot (eligible for future compaction).
    pub unreachable_chunks_in_retained_packs: usize,
    pub orphan_pack_bytes: u64,
}

/// Configuration for a [`Vault`] instance's v2/v3 chunking, durability,
/// encryption, and peeling behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultConfig {
    pub cdc: CdcConfig,
    /// Attempt bit-exact container peeling before CDC chunking.
    pub enable_peeling: bool,
    /// Maximum file size (bytes) eligible for in-memory container peeling.
    pub max_peel_bytes: u64,
    /// Prism compression level (`1..=9`) for `.pzm` chunk packs and exports.
    pub pack_level: u8,
    /// Store a changed chunk as a `PVDL` delta against a similar chunk of the
    /// same path in the parent snapshot when that is much smaller.
    pub enable_delta: bool,
    /// Pack compression backend for new snapshots (`LegacyPzm` by default).
    pub pack_codec: PackCodec,
    /// Skip re-reading/re-hashing unchanged files matching the local stat-cache
    /// (`index/stat_cache.bin`). Ignored by `verify_snapshot`.
    pub use_stat_cache: bool,
    /// Override manifest/WAL metadata format. `None` picks `LegacyTextV2` for
    /// `LegacyPzm` and `BinaryDeltaV3` for `V7Auto`/`V7Ultra`.
    pub metadata_format: Option<MetadataFormat>,
    /// Commit durability barrier (`FullFsync` = hardware `F_FULLFSYNC` by default).
    pub durability: DurabilityMode,
    /// Optional RFC 8439 ChaCha20-Poly1305 key protecting packs & manifests.
    pub encryption_key: Option<VaultKey>,
}

impl Default for VaultConfig {
    fn default() -> Self {
        Self {
            cdc: CdcConfig::default(),
            enable_peeling: true,
            max_peel_bytes: DEFAULT_MAX_PEEL_BYTES,
            pack_level: DEFAULT_PACK_LEVEL,
            enable_delta: true,
            pack_codec: PackCodec::LegacyPzm,
            use_stat_cache: true,
            metadata_format: None,
            durability: DurabilityMode::FullFsync,
            encryption_key: None,
        }
    }
}

/// Result of a pack compaction scan or execution ([`Vault::compact_dry_run`] /
/// [`Vault::compact`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactReport {
    pub mixed_packs: usize,
    pub packs_removed: usize,
    pub packs_stubbed: usize,
    pub chunks_repacked: usize,
    pub unreachable_chunks_reclaimed: usize,
    pub new_pack_id: Option<String>,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

/// Per-snapshot metrics returned by [`Vault::create_snapshot_with_stats`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotCreateStats {
    pub snapshot_id: SnapshotId,
    pub logical_bytes: u64,
    pub pack_bytes: u64,
    pub manifest_bytes: u64,
    pub new_chunks: usize,
    pub unique_chunks: usize,
    pub reused_chunks: usize,
    pub peeled_files: usize,
    pub raw_chunked_files: usize,
    pub empty_files: usize,
    pub files_reused_whole: usize,
    /// New chunks stored as `PVDL` deltas against an earlier revision.
    pub delta_chunks: usize,
    /// Unchanged files skipped without reading via the local stat-cache.
    pub stat_cache_hits: usize,
    /// Files opened and hashed with SHA-256 during this snapshot.
    pub files_hashed: usize,
}

/// Aggregate vault storage, deduplication, and chunk-representation metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultStats {
    pub snapshot_count: usize,
    pub total_logical_bytes: u64,
    pub latest_logical_bytes: u64,
    pub pack_bytes: u64,
    pub manifest_bytes: u64,
    pub index_bytes: u64,
    pub sim_index_bytes: u64,
    pub stat_cache_bytes: u64,
    pub wal_bytes: u64,
    pub pins_bytes: u64,
    /// Total on-disk vault bytes (`packs + manifests + index + sim.idx + stat_cache + WALs + pins + HEAD`).
    pub physical_bytes: u64,
    pub unique_chunks: usize,
    /// Total chunk reference occurrences across retained snapshots that reused
    /// an already-stored chunk (cross-snapshot or intra-snapshot).
    pub reused_chunks: usize,
    pub latest_reused_chunks: usize,
    /// Peeled container files in the latest snapshot.
    pub peeled_files: usize,
    /// Raw-chunked files (non-peelable or Never-Bloat fallback) in the latest snapshot.
    pub raw_chunked_files: usize,
    /// Sum of peeled file entries across all retained snapshots.
    pub total_peeled_files: usize,
    /// Sum of raw-chunked file entries across all retained snapshots.
    pub total_raw_chunked_files: usize,
    /// On-disk size of the latest snapshot's incremental `.pzm` pack.
    pub incremental_bytes_added: u64,
}

// ---------------------------------------------------------------------------
// Filesystem helpers
// ---------------------------------------------------------------------------

pub(crate) fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

fn write_temp_sibling(dest: &Path, bytes: &[u8], tag: &str) -> Result<PathBuf> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = dest
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let tmp_name = if tag.is_empty() {
        format!("{file_name}.tmp-{}", std::process::id())
    } else {
        format!("{file_name}.tmp-{}-{tag}", std::process::id())
    };
    let tmp = parent.join(tmp_name);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    Ok(tmp)
}

fn publish_temp(tmp: &Path, dest: &Path) -> Result<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    fs::rename(tmp, dest)?;
    sync_dir(parent);
    Ok(())
}

pub(crate) fn write_atomic(dest: &Path, bytes: &[u8], tag: &str) -> Result<()> {
    let tmp = write_temp_sibling(dest, bytes, tag)?;
    publish_temp(&tmp, dest)
}

pub(crate) fn list_dir_sorted(dir: &Path) -> Result<Vec<PathBuf>> {
    match fs::read_dir(dir) {
        Ok(rd) => {
            let mut out: Vec<PathBuf> = rd
                .map(|r| r.map(|e| e.path()))
                .collect::<std::result::Result<_, _>>()?;
            out.sort();
            Ok(out)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

fn dir_files_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            if let Ok(md) = ent.metadata() {
                if md.is_file() {
                    total = total.saturating_add(md.len());
                }
            }
        }
    }
    total
}

fn move_file_preserving(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(_) => {
            // Cross-device fallback: copy -> fsync -> remove.
            let mut from = File::open(src)?;
            let mut to = File::create(dst)?;
            std::io::copy(&mut from, &mut to)?;
            to.sync_all()?;
            drop(to);
            fs::remove_file(src)?;
            Ok(())
        }
    }
}

/// Preflight a restore destination: no existing ancestor inside `dest` may be
/// a symlink or non-directory, and no existing directory may occupy a file path.
fn check_dest_conflicts(dest: &Path, entries: &[ManifestEntry]) -> Result<()> {
    for e in entries {
        let rel = safe_rel_path(&e.path)?;
        let comps: Vec<std::ffi::OsString> = rel
            .components()
            .map(|c| c.as_os_str().to_os_string())
            .collect();
        let mut cur = dest.to_path_buf();
        for (i, comp) in comps.iter().enumerate() {
            cur.push(comp);
            let last = i + 1 == comps.len();
            if let Ok(md) = fs::symlink_metadata(&cur) {
                let ft = md.file_type();
                if ft.is_symlink() && !last {
                    return Err(VaultError::InvalidPath(format!(
                        "restore destination ancestor {} is a symlink; refusing \
                         to follow it outside the destination",
                        cur.display()
                    )));
                }
                if !last && !ft.is_dir() && !ft.is_symlink() {
                    return Err(VaultError::InvalidPath(format!(
                        "restore conflict: {} exists and is not a directory \
                         (needed as a parent directory for {:?})",
                        cur.display(),
                        e.path
                    )));
                }
                if last && ft.is_dir() {
                    return Err(VaultError::InvalidPath(format!(
                        "restore conflict: {} is a directory but the snapshot \
                         contains a file at {:?}",
                        cur.display(),
                        e.path
                    )));
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bounded LRU cache of open pack readers (`PZM\x01` and `PV7P\x01`)
// ---------------------------------------------------------------------------

const MAX_CACHED_V7_BYTES: usize = 128 * 1024 * 1024;

enum OpenPack {
    Pzm(StreamArchiveReader),
    V7(V7PackReader),
}

impl OpenPack {
    fn cached_v7_bytes(&self) -> usize {
        match self {
            OpenPack::Pzm(_) => 0,
            OpenPack::V7(r) => r.cached_bytes(),
        }
    }

    fn extract_by_index(&mut self, idx: usize) -> std::result::Result<Vec<u8>, String> {
        match self {
            OpenPack::Pzm(r) => r.extract_file_by_index(idx).map_err(|e| format!("{e}")),
            OpenPack::V7(r) => r.extract_by_index(idx).map_err(|e| format!("{e}")),
        }
    }
}

struct PackReaderCache {
    packs_dir: PathBuf,
    readers: HashMap<String, (OpenPack, HashMap<String, usize>)>,
    lru: VecDeque<String>,
    opened_packs: HashSet<String>,
    max_open: usize,
    cached_v7_bytes: usize,
    /// Reconstructed chunks that are bases of delta chains (bounded memo).
    base_memo: HashMap<[u8; 32], Vec<u8>>,
    base_memo_bytes: usize,
    encryption_key: Option<VaultKey>,
}

impl PackReaderCache {
    fn new_with_key(packs_dir: PathBuf, max_open: usize, encryption_key: Option<VaultKey>) -> Self {
        Self {
            packs_dir,
            readers: HashMap::new(),
            lru: VecDeque::new(),
            opened_packs: HashSet::new(),
            max_open: max_open.max(1),
            cached_v7_bytes: 0,
            base_memo: HashMap::new(),
            base_memo_bytes: 0,
            encryption_key,
        }
    }

    fn touch_lru(&mut self, pack_id: &str) {
        if let Some(pos) = self.lru.iter().position(|p| p == pack_id) {
            self.lru.remove(pos);
        }
        self.lru.push_back(pack_id.to_string());
    }

    fn evict_one(&mut self) -> bool {
        if let Some(oldest) = self.lru.pop_front() {
            if let Some((old, _)) = self.readers.remove(&oldest) {
                self.cached_v7_bytes = self.cached_v7_bytes.saturating_sub(old.cached_v7_bytes());
                return true;
            }
        }
        false
    }

    fn ensure_open(&mut self, pack_id: &str) -> Result<()> {
        if self.readers.contains_key(pack_id) {
            self.touch_lru(pack_id);
            return Ok(());
        }
        let p = self.packs_dir.join(format!("{pack_id}.pzm"));
        if !p.exists() {
            return Err(VaultError::MissingPack(pack_id.to_string()));
        }
        let (open_pack, map) = {
            let mut prefix = [0u8; 8];
            let has_magic = File::open(&p).and_then(|mut f| f.read_exact(&mut prefix)).is_ok();
            if has_magic && &prefix == crypto::PVAE_MAGIC {
                let key = self.encryption_key.as_ref().ok_or_else(|| {
                    VaultError::ChecksumMismatch(format!(
                        "pack {pack_id} is encrypted (PVAE); open vault with encryption_key"
                    ))
                })?;
                let sealed = fs::read(&p)?;
                let plain = crypto::open(key, &crypto::pack_aad(pack_id), &sealed)?;
                if plain.len() >= 8 && &plain[..8] == v7_pack::V7_PACK_MAGIC {
                    let reader = V7PackReader::from_bytes(&plain).map_err(|err| {
                        VaultError::Pack(format!("opening encrypted v7 pack {pack_id}: {err}"))
                    })?;
                    let mut map = HashMap::with_capacity(reader.entries.len());
                    for (idx, fe) in reader.entries.iter().enumerate() {
                        if map.insert(fe.path.clone(), idx).is_some() {
                            return Err(VaultError::Pack(format!(
                                "duplicate path {:?} inside pack {pack_id}",
                                fe.path
                            )));
                        }
                    }
                    (OpenPack::V7(reader), map)
                } else {
                    return Err(VaultError::Unsupported(format!(
                        "unsupported encrypted legacy pack {pack_id}"
                    )));
                }
            } else if v7_pack::is_v7_pack_path(&p) {
                let reader = V7PackReader::open(&p).map_err(|err| {
                    VaultError::Pack(format!("opening v7 pack {pack_id}: {err}"))
                })?;
                let mut map = HashMap::with_capacity(reader.entries.len());
                for (idx, fe) in reader.entries.iter().enumerate() {
                    if map.insert(fe.path.clone(), idx).is_some() {
                        return Err(VaultError::Pack(format!(
                            "duplicate path {:?} inside pack {pack_id}",
                            fe.path
                        )));
                    }
                }
                (OpenPack::V7(reader), map)
            } else {
                let reader = StreamArchiveReader::open(&p).map_err(|err| {
                    VaultError::Pack(format!("opening pack {pack_id}: {err}"))
                })?;
                let mut map = HashMap::with_capacity(reader.index.files.len());
                for (idx, fe) in reader.index.files.iter().enumerate() {
                    if map.insert(fe.path.clone(), idx).is_some() {
                        return Err(VaultError::Pack(format!(
                            "duplicate path {:?} inside pack {pack_id}",
                            fe.path
                        )));
                    }
                }
                (OpenPack::Pzm(reader), map)
            }
        };
        let added_bytes = open_pack.cached_v7_bytes();
        while !self.readers.is_empty()
            && (self.readers.len() >= self.max_open
                || (added_bytes > 0
                    && self.cached_v7_bytes.saturating_add(added_bytes) > MAX_CACHED_V7_BYTES))
        {
            if !self.evict_one() {
                break;
            }
        }
        self.cached_v7_bytes = self.cached_v7_bytes.saturating_add(added_bytes);
        self.opened_packs.insert(pack_id.to_string());
        self.readers.insert(pack_id.to_string(), (open_pack, map));
        self.lru.push_back(pack_id.to_string());
        Ok(())
    }

    fn read_entry(
        &mut self,
        pack_id: &str,
        pack_path: &str,
        expected_len: u64,
        expected_sha: &[u8; 32],
        label: &str,
    ) -> Result<Vec<u8>> {
        self.ensure_open(pack_id)?;
        let (reader, path_map) = self
            .readers
            .get_mut(pack_id)
            .expect("reader ensured open above");
        let idx = path_map.get(pack_path).copied().ok_or_else(|| {
            VaultError::Pack(format!(
                "pack {pack_id} does not contain {pack_path:?} (needed for {label:?})"
            ))
        })?;
        let bytes = reader.extract_by_index(idx).map_err(|err| {
            VaultError::Pack(format!(
                "extracting {pack_path:?} from pack {pack_id}: {err}"
            ))
        })?;
        if bytes.len() as u64 != expected_len || sha256(&bytes) != *expected_sha {
            return Err(VaultError::ChecksumMismatch(format!(
                "bytes for {label:?} ({pack_path:?} in pack {pack_id}) do not match expected sha256 {}",
                hex_sha256(expected_sha)
            )));
        }
        Ok(bytes)
    }

    /// Extract a pack entry without a hash check (the caller verifies what it
    /// reconstructs from it).
    fn read_entry_unverified(&mut self, pack_id: &str, pack_path: &str, label: &str) -> Result<Vec<u8>> {
        self.ensure_open(pack_id)?;
        let (reader, path_map) = self
            .readers
            .get_mut(pack_id)
            .expect("reader ensured open above");
        let idx = path_map.get(pack_path).copied().ok_or_else(|| {
            VaultError::Pack(format!(
                "pack {pack_id} does not contain {pack_path:?} (needed for {label:?})"
            ))
        })?;
        reader.extract_by_index(idx).map_err(|err| {
            VaultError::Pack(format!("extracting {pack_path:?} from pack {pack_id}: {err}"))
        })
    }

    /// Read one content-addressed chunk by digest, following `PVDL` delta
    /// chains (bounded by [`delta::MAX_DELTA_DEPTH`]) and verifying the
    /// length and SHA-256 of every chunk reconstructed along the way.
    fn read_chunk(
        &mut self,
        chunk_index: &ChunkIndex,
        digest: &[u8; 32],
        expected_len: u64,
        label: &str,
    ) -> Result<Vec<u8>> {
        self.read_chunk_depth(chunk_index, digest, expected_len, label, 0)
    }

    fn read_chunk_depth(
        &mut self,
        chunk_index: &ChunkIndex,
        digest: &[u8; 32],
        expected_len: u64,
        label: &str,
        depth: usize,
    ) -> Result<Vec<u8>> {
        if let Some(b) = self.base_memo.get(digest) {
            if b.len() as u64 == expected_len {
                return Ok(b.clone());
            }
        }
        let loc = chunk_index.get(digest).ok_or_else(|| {
            VaultError::MissingPack(format!(
                "chunk {} for {:?} not found in chunk index (try rebuild_index)",
                hex_sha256(digest),
                label
            ))
        })?;
        let Some((target, base)) = delta::parse_delta_path(&loc.pack_path) else {
            return self.read_entry(&loc.pack_id, &loc.pack_path.clone(), expected_len, digest, label);
        };
        let corrupt = |m: String| {
            VaultError::ChecksumMismatch(format!(
                "delta chunk {} for {label:?}: {m}",
                hex_sha256(digest)
            ))
        };
        if target != *digest {
            return Err(corrupt("index entry names a different target".into()));
        }
        if depth >= delta::MAX_DELTA_DEPTH * 4 {
            return Err(corrupt("delta chain too deep".into()));
        }
        let (pack_id, pack_path) = (loc.pack_id.clone(), loc.pack_path.clone());
        let blob = self.read_entry_unverified(&pack_id, &pack_path, label)?;
        let hdr = delta::parse_delta_header(&blob).map_err(corrupt)?;
        if hdr.base_sha != base {
            return Err(corrupt("blob base does not match its pack path".into()));
        }
        if hdr.target_len != expected_len {
            return Err(corrupt("blob target length does not match manifest".into()));
        }
        let base_bytes = self.read_chunk_depth(chunk_index, &base, hdr.base_len, label, depth + 1)?;
        let out = delta::apply_delta(&blob, &base_bytes, expected_len).map_err(corrupt)?;
        if out.len() as u64 != expected_len || sha256(&out) != *digest {
            return Err(corrupt(format!(
                "reconstructed bytes do not match expected sha256 {}",
                hex_sha256(digest)
            )));
        }
        // Keep the base: siblings in the same file usually share it.
        if self.base_memo_bytes + base_bytes.len() > 64 * 1024 * 1024 {
            self.base_memo.clear();
            self.base_memo_bytes = 0;
        }
        self.base_memo_bytes += base_bytes.len();
        self.base_memo.insert(base, base_bytes);
        Ok(out)
    }

    fn opened_count(&self) -> usize {
        self.opened_packs.len()
    }
}

// ---------------------------------------------------------------------------
// Source-tree scanning
// ---------------------------------------------------------------------------

struct ScannedFile {
    rel_path: String,
    ext: String,
    digest: [u8; 32],
    mode: u32,
    size: u64,
    mtime: u64,
    stat: FileStatKey,
    stat_cache_hit: bool,
}

fn entry_chunks_present(pe: &ManifestV2Entry, chunk_index: &ChunkIndex) -> bool {
    pe.chunks.iter().all(|c| chunk_index.contains_key(&c.sha256))
        && match &pe.repr {
            FileRepr::Raw => true,
            FileRepr::Peeled { recipe } => chunk_index.contains_key(&recipe.sha256),
        }
}

fn scan_tree_with_cache(
    src_dir: &Path,
    stat_cache: Option<&StatCache>,
    parent_v2_by_path: &HashMap<&str, &ManifestV2Entry>,
    chunk_index: &ChunkIndex,
) -> Result<Vec<ScannedFile>> {
    if !src_dir.is_dir() {
        return Err(VaultError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("source directory does not exist: {}", src_dir.display()),
        )));
    }
    let mut found: Vec<(PathBuf, PathBuf, FileStatKey)> = Vec::new();
    let mut stack: Vec<PathBuf> = vec![src_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for ent in fs::read_dir(&dir)? {
            let p = ent?.path();
            let meta = fs::symlink_metadata(&p)?;
            let ft = meta.file_type();
            if ft.is_symlink() {
                return Err(VaultError::Unsupported(format!(
                    "symlinks are not snapshotted (remove or replace): {}",
                    p.display()
                )));
            } else if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file() {
                let rel = p
                    .strip_prefix(src_dir)
                    .map_err(|_| VaultError::InvalidPath(p.display().to_string()))?
                    .to_path_buf();
                found.push((p, rel, FileStatKey::from_metadata(&meta)));
            } else {
                return Err(VaultError::Unsupported(format!(
                    "special files are not snapshotted: {}",
                    p.display()
                )));
            }
        }
    }

    let mut out = Vec::with_capacity(found.len());
    let mut read_buf: Vec<u8> = Vec::new();
    for (abs, rel, stat) in found {
        let rel_utf8 = rel
            .to_str()
            .ok_or_else(|| {
                VaultError::Unsupported(format!(
                    "non-UTF-8 relative path is not supported: {}",
                    rel.display()
                ))
            })?
            .to_string();
        #[cfg(windows)]
        let rel_path = rel_utf8.replace('\\', "/");
        #[cfg(not(windows))]
        let rel_path = {
            if rel_utf8.contains('\\') {
                return Err(VaultError::Unsupported(format!(
                    "filename containing a backslash is not supported (it would be \
                     ambiguous with a path separator): {rel_utf8:?}"
                )));
            }
            rel_utf8
        };
        let ext = Path::new(&rel_path)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if let Some(cache) = stat_cache {
            if let (Some(ce), Some(pe)) =
                (cache.get(&rel_path), parent_v2_by_path.get(rel_path.as_str()))
            {
                if ce.stat == stat
                    && pe.size == stat.size
                    && pe.sha256 == hex_sha256(&ce.file_sha256)
                    && entry_chunks_present(pe, chunk_index)
                {
                    out.push(ScannedFile {
                        rel_path,
                        ext,
                        digest: ce.file_sha256,
                        mode: stat.mode,
                        size: stat.size,
                        mtime: stat.mtime_secs_u64(),
                        stat,
                        stat_cache_hit: true,
                    });
                    continue;
                }
            }
        }

        if read_buf.is_empty() {
            read_buf.resize(256 * 1024, 0);
        }

        let mut hasher = Sha256::new();
        let mut size: u64 = 0;
        {
            let mut f = File::open(&abs)?;
            loop {
                let n = f.read(&mut read_buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&read_buf[..n]);
                size += n as u64;
            }
        }
        out.push(ScannedFile {
            rel_path,
            ext,
            digest: hasher.finalize(),
            mode: stat.mode,
            size,
            mtime: stat.mtime_secs_u64(),
            stat,
            stat_cache_hit: false,
        });
    }
    // Sort by normalized UTF-8 rel_path string order (not PathBuf component order),
    // matching manifest serialization/parsing when sibling names share a prefix
    // (e.g., "linux/..." vs "linux-initial/...", where '-' < '/').
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

fn read_verified_file(src_dir: &Path, f: &ScannedFile) -> Result<Vec<u8>> {
    let bytes = fs::read(src_dir.join(&f.rel_path))?;
    if bytes.len() as u64 != f.size || sha256(&bytes) != f.digest {
        return Err(VaultError::ChecksumMismatch(format!(
            "file {:?} changed during snapshot: bytes read for packing do not \
             match the scanned hash/size (snapshot aborted before publish; \
             retry when the source tree is stable)",
            f.rel_path
        )));
    }
    Ok(bytes)
}

fn is_reserved_chunk_path(rel_path: &str) -> bool {
    rel_path
        .strip_prefix("chunks/")
        .map(|rest| is_hex64(rest))
        .unwrap_or(false)
        || delta::parse_delta_path(rel_path).is_some()
}

/// Queue of new unique chunks to pack into the current snapshot's `.pzm` pack.
struct PendingPackQueue {
    /// chunk sha256 -> (pack_entry_path, raw_len)
    by_hash: HashMap<[u8; 32], (String, u64)>,
    used_paths: HashSet<String>,
    inputs: Vec<InputMemFile>,
    keys: Vec<(String, [u8; 32])>,
    /// pack entry path -> chunk digest it reconstructs, for `deltas/` entries
    /// (whose pack entry hash is the hash of the delta blob, not the chunk).
    delta_targets: HashMap<String, [u8; 32]>,
    delta_chunks: usize,
}

impl PendingPackQueue {
    fn new() -> Self {
        Self {
            by_hash: HashMap::new(),
            used_paths: HashSet::new(),
            inputs: Vec::new(),
            keys: Vec::new(),
            delta_targets: HashMap::new(),
            delta_chunks: 0,
        }
    }

    /// Queue `target` as a delta blob against an already-stored `base` chunk.
    fn intern_delta(&mut self, target: [u8; 32], base: [u8; 32], blob: Vec<u8>, mtime: u64) {
        if self.by_hash.contains_key(&target) {
            return;
        }
        let entry_path = delta::delta_path(&target, &base);
        let blob_sha = sha256(&blob);
        self.used_paths.insert(entry_path.clone());
        self.by_hash
            .insert(target, (entry_path.clone(), blob.len() as u64));
        self.keys.push((entry_path.clone(), blob_sha));
        self.delta_targets.insert(entry_path.clone(), target);
        self.delta_chunks += 1;
        self.inputs.push(InputMemFile {
            path: entry_path,
            bytes: blob,
            mode: 0o644,
            mtime,
        });
    }

    fn contains(&self, digest: &[u8; 32]) -> bool {
        self.by_hash.contains_key(digest)
    }

    fn choose_path(&self, digest_hex: &str, preferred: Option<&str>) -> String {
        if let Some(p) = preferred {
            if !is_reserved_chunk_path(p) && !self.used_paths.contains(p) {
                return p.to_string();
            }
        }
        let base = format!("chunks/{digest_hex}");
        if !self.used_paths.contains(&base) {
            return base;
        }
        let mut n = 1u64;
        loop {
            let cand = format!("{base}-{n}");
            if !self.used_paths.contains(&cand) {
                return cand;
            }
            n += 1;
        }
    }

    /// Ensure `digest` is either already in `chunk_index` or queued in this pack.
    /// Returns `(already_stored_before_this_snapshot, is_new_to_this_pack, pack_id_opt, pack_path)`.
    fn intern(
        &mut self,
        digest: [u8; 32],
        bytes: Vec<u8>,
        preferred_path: Option<&str>,
        mtime: u64,
        chunk_index: &ChunkIndex,
    ) -> (bool, Option<String>, String) {
        if let Some(loc) = chunk_index.get(&digest) {
            return (false, Some(loc.pack_id.clone()), loc.pack_path.clone());
        }
        if let Some((path, _)) = self.by_hash.get(&digest) {
            return (false, None, path.clone());
        }
        let hex = hex_sha256(&digest);
        let entry_path = self.choose_path(&hex, preferred_path);
        let raw_len = bytes.len() as u64;
        self.used_paths.insert(entry_path.clone());
        self.by_hash.insert(digest, (entry_path.clone(), raw_len));
        self.keys.push((entry_path.clone(), digest));
        self.inputs.push(InputMemFile {
            path: entry_path.clone(),
            bytes,
            mode: 0o644,
            mtime,
        });
        (true, None, entry_path)
    }
}

// ---------------------------------------------------------------------------
// Delta bases (similar chunks from the parent snapshot's same-path file)
// ---------------------------------------------------------------------------

/// Parent files above this size are not loaded as delta bases (keeps snapshot
/// RAM bounded for very large files).
const MAX_DELTA_BASE_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Chunks smaller than this are always stored whole.
const MIN_DELTA_CHUNK_BYTES: usize = 256;

struct DeltaBase {
    digest: [u8; 32],
    bytes: Vec<u8>,
    sketch: Vec<u32>,
}

/// How many deltas a reader must follow to rebuild `digest` (0 = stored whole).
fn delta_depth(chunk_index: &ChunkIndex, digest: &[u8; 32]) -> usize {
    let mut d = *digest;
    let mut depth = 0usize;
    while let Some((_, base)) = chunk_index
        .get(&d)
        .and_then(|l| delta::parse_delta_path(&l.pack_path))
    {
        depth += 1;
        if depth > 4 * delta::MAX_DELTA_DEPTH {
            break;
        }
        d = base;
    }
    depth
}

fn load_delta_bases(
    entry: &ManifestV2Entry,
    chunk_index: &ChunkIndex,
    readers: &mut PackReaderCache,
) -> Vec<DeltaBase> {
    if entry.size > MAX_DELTA_BASE_FILE_BYTES {
        return Vec::new();
    }
    let mut refs: Vec<&ChunkRef> = entry.chunks.iter().collect();
    if let FileRepr::Peeled { recipe } = &entry.repr {
        refs.push(recipe);
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for c in refs {
        if (c.len as usize) < MIN_DELTA_CHUNK_BYTES
            || !seen.insert(c.sha256)
            || delta_depth(chunk_index, &c.sha256) >= delta::MAX_DELTA_DEPTH
        {
            continue;
        }
        if let Ok(bytes) = readers.read_chunk(chunk_index, &c.sha256, c.len, &entry.path) {
            let sketch = delta::sketch(&bytes);
            out.push(DeltaBase {
                digest: c.sha256,
                bytes,
                sketch,
            });
        }
    }
    out
}

/// Pick the most similar base by sketch overlap and return a delta blob when
/// it is at most half the size of the chunk.
fn choose_delta(bases: &[DeltaBase], bytes: &[u8]) -> Option<([u8; 32], Vec<u8>)> {
    if bases.is_empty() || bytes.len() < MIN_DELTA_CHUNK_BYTES {
        return None;
    }
    let sk = delta::sketch(bytes);
    let best = bases
        .iter()
        .map(|b| (delta::sketch_overlap(&sk, &b.sketch), b))
        .filter(|(n, _)| *n >= 2)
        .max_by_key(|(n, _)| *n)?
        .1;
    let blob = delta::encode_delta(&best.bytes, &best.digest, bytes);
    if blob.len().saturating_mul(2) <= bytes.len() {
        Some((best.digest, blob))
    } else {
        None
    }
}

fn choose_similarity_delta(
    bytes: &[u8],
    sim_index: &similarity::SimilarityIndex,
    chunk_index: &ChunkIndex,
    readers: &mut PackReaderCache,
) -> Option<([u8; 32], Vec<u8>)> {
        if bytes.len() < similarity::MIN_SIM_CHUNK_BYTES {
            return None;
        }
        for cand_sha in sim_index.lookup_candidates(bytes).into_iter().take(2) {
            let Some(loc) = chunk_index.get(&cand_sha) else {
                continue;
            };
            if delta_depth(chunk_index, &cand_sha) >= delta::MAX_DELTA_DEPTH {
                continue;
            }
            let Ok(base_bytes) = readers.read_chunk(chunk_index, &cand_sha, loc.raw_len, "sim-base") else {
                continue;
            };
            let blob = delta::encode_delta(&base_bytes, &cand_sha, bytes);
            if blob.len().saturating_mul(2) <= bytes.len() {
                return Some((cand_sha, blob));
            }
        }
        None
    }

fn intern_chunk(
    pending: &mut PendingPackQueue,
    digest: [u8; 32],
    bytes: &[u8],
    preferred_path: Option<&str>,
    mtime: u64,
    chunk_index: &ChunkIndex,
    bases: &[DeltaBase],
    sim_ctx: Option<(&mut similarity::SimilarityIndex, &mut PackReaderCache, &mut bool)>,
) -> (Option<String>, String) {
    if chunk_index.contains_key(&digest) || pending.contains(&digest) {
        let (_, pid, path) = pending.intern(digest, Vec::new(), preferred_path, mtime, chunk_index);
        return (pid, path);
    }
    if let Some((base, blob)) = choose_delta(bases, bytes) {
        pending.intern_delta(digest, base, blob, mtime);
        if let Some((sim_idx, _, dirty)) = sim_ctx {
            *dirty |= sim_idx.insert_chunk(bytes, digest);
        }
        return (None, delta::delta_path(&digest, &base));
    }
    if let Some((sim_idx, readers, dirty)) = sim_ctx {
        if let Some((base, blob)) = choose_similarity_delta(bytes, sim_idx, chunk_index, readers) {
            pending.intern_delta(digest, base, blob, mtime);
            *dirty |= sim_idx.insert_chunk(bytes, digest);
            return (None, delta::delta_path(&digest, &base));
        }
        *dirty |= sim_idx.insert_chunk(bytes, digest);
    }
    let (_, pid, path) = pending.intern(digest, bytes.to_vec(), preferred_path, mtime, chunk_index);
    (pid, path)
}

// ---------------------------------------------------------------------------
// Vault
// ---------------------------------------------------------------------------

pub struct Vault {
    root: PathBuf,
    config: VaultConfig,
}

impl Vault {
    /// Initialise (or open) a vault at `path` using the default v2 config
    /// (FastCDC 16 KiB / 64 KiB / 256 KiB, verified container peeling enabled,
    /// Prism level 6). Idempotent: existing snapshots remain intact.
    pub fn init(path: &Path) -> Result<Self> {
        Self::init_with_config(path, VaultConfig::default())
    }

    /// Initialise (or open) a vault with explicit [`VaultConfig`].
    pub fn init_with_config(path: &Path, config: VaultConfig) -> Result<Self> {
        Ok(Self::init_with_config_reusing_index(path, config)?.0)
    }

    fn init_with_config_reusing_index(
        path: &Path,
        config: VaultConfig,
    ) -> Result<(Self, Option<ChunkIndex>, Option<SnapshotId>)> {
        config
            .cdc
            .validate()
            .map_err(|e| VaultError::InvalidManifest(format!("invalid cdc config: {e}")))?;
        for sub in ["manifests", "packs", index::INDEX_REL_DIR] {
            let d = path.join(sub);
            if !d.is_dir() {
                fs::create_dir_all(&d)?;
            }
        }
        // Persist/verify vault key metadata BEFORE WAL replay so a missing or
        // wrong key never mutates the vault directory.
        let keymeta_path = path.join("vault.keymeta");
        if keymeta_path.exists() {
            let km = fs::read(&keymeta_path)?;
            if km.len() != 64 || &km[..8] != b"PVKM\x01\0\0\0" {
                return Err(VaultError::ChecksumMismatch(
                    "corrupt vault.keymeta header".to_string(),
                ));
            }
            let want_crc = u32::from_le_bytes(km[60..64].try_into().unwrap());
            if prism_lzx::v7::crc32c(&km[..60]) != want_crc {
                return Err(VaultError::ChecksumMismatch(
                    "vault.keymeta CRC32C mismatch".to_string(),
                ));
            }
            if km[9..12] != [0u8; 3] {
                return Err(VaultError::ChecksumMismatch(
                    "non-zero reserved bytes in vault.keymeta".to_string(),
                ));
            }
            let mut salt = [0u8; 16];
            salt.copy_from_slice(&km[12..28]);
            let mut want_tag = [0u8; 32];
            want_tag.copy_from_slice(&km[28..60]);
            let key = config.encryption_key.as_ref().ok_or_else(|| {
                VaultError::ChecksumMismatch(
                    "vault is encrypted (vault.keymeta present); supply encryption_key".to_string(),
                )
            })?;
            let got_tag = key.key_check_tag(&salt);
            let mut diff = 0u8;
            for i in 0..32 {
                diff |= got_tag[i] ^ want_tag[i];
            }
            if diff != 0 {
                return Err(VaultError::ChecksumMismatch(
                    "wrong encryption key for vault (vault.keymeta check failed)".to_string(),
                ));
            }
        } else if let Some(ref key) = config.encryption_key {
            let has_existing_data = fs::read_dir(path.join("manifests"))?
                .next()
                .is_some()
                || fs::read_dir(path.join("packs"))?.next().is_some()
                || path.join("HEAD").exists()
                || metadata_v3::commit_wal_path(path).exists();
            if has_existing_data {
                return Err(VaultError::Unsupported(
                    "cannot enable encryption on an existing non-empty unencrypted vault"
                        .to_string(),
                ));
            }
            let mut salt = [0u8; 16];
            crypto::fill_csprng(&mut salt)?;
            let tag = key.key_check_tag(&salt);
            let mut km = Vec::with_capacity(64);
            km.extend_from_slice(b"PVKM\x01\0\0\0");
            km.push(key.kdf_id());
            km.extend_from_slice(&[0u8; 3]);
            km.extend_from_slice(&salt);
            km.extend_from_slice(&tag);
            let crc = prism_lzx::v7::crc32c(&km);
            km.extend_from_slice(&crc.to_le_bytes());
            write_atomic(&keymeta_path, &km, "keymeta")?;
        }
        let (cached_index, cached_head_str) = if metadata_v3::commit_wal_path(path).exists() {
            let (_, ci, ch) = metadata_v3::recover_commit_wal_with_index(path)?;
            (ci, ch)
        } else {
            (None, None)
        };
        let v = Vault {
            root: path.to_path_buf(),
            config,
        };
        let head = match cached_head_str {
            Some(s) if is_hex64(&s) => Some(SnapshotId(s)),
            _ => v.head()?,
        };
        Ok((v, cached_index, head))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn config(&self) -> VaultConfig {
        self.config.clone()
    }

    fn open_pack_cache(&self) -> PackReaderCache {
        PackReaderCache::new_with_key(
            self.packs_dir(),
            MAX_OPEN_PACK_READERS,
            self.config.encryption_key.clone(),
        )
    }

    fn manifests_dir(&self) -> PathBuf {
        self.root.join("manifests")
    }

    fn packs_dir(&self) -> PathBuf {
        self.root.join("packs")
    }

    fn pack_path(&self, pack_id: &str) -> PathBuf {
        self.packs_dir().join(format!("{pack_id}.pzm"))
    }

    fn manifest_path(&self, id: &SnapshotId) -> PathBuf {
        self.manifests_dir()
            .join(format!("{}.manifest", id.as_str()))
    }

    /// Current HEAD snapshot, if any.
    pub fn head(&self) -> Result<Option<SnapshotId>> {
        let p = self.root.join("HEAD");
        match fs::read_to_string(&p) {
            Ok(s) => {
                let t = s.trim();
                if t.is_empty() {
                    Ok(None)
                } else if is_hex64(t) {
                    Ok(Some(SnapshotId(t.to_ascii_lowercase())))
                } else {
                    Err(VaultError::InvalidHead(format!(
                        "HEAD content is not a snapshot id: {t:?}"
                    )))
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn load_manifest_any(&self, id: &SnapshotId) -> Result<(ParsedManifest, u64)> {
        let (pm, len, _) = self.load_manifest_any_depth(id, 0)?;
        Ok((pm, len))
    }

    pub(crate) fn load_manifest_any_depth(
        &self,
        id: &SnapshotId,
        depth: usize,
    ) -> Result<(ParsedManifest, u64, u16)> {
        let max_depth = (metadata_v3::MAX_MANIFEST_DELTA_DEPTH as usize) + 8;
        let mut cur_id = id.clone();
        let mut cur_depth = depth;
        let mut tip_len = 0u64;
        let mut tip_chain_depth = 0u16;
        let mut deltas: Vec<metadata_v3::Pvm3Manifest> = Vec::new();
        let base_entries: Vec<ManifestV2Entry> = loop {
            if cur_depth > max_depth {
                return Err(VaultError::InvalidManifest(format!(
                    "manifest delta chain too deep at {cur_id}"
                )));
            }
            let p = self.manifest_path(&cur_id);
            let raw_bytes = fs::read(&p).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    VaultError::MissingSnapshot(cur_id.to_string())
                } else {
                    VaultError::Io(e)
                }
            })?;
            let len = raw_bytes.len() as u64;
            if deltas.is_empty() {
                tip_len = len;
            }
            let bytes = if crypto::is_encrypted(&raw_bytes) {
                let key = self.config.encryption_key.as_ref().ok_or_else(|| {
                    VaultError::ChecksumMismatch(format!(
                        "manifest {cur_id} is encrypted (PVAE); supply encryption_key"
                    ))
                })?;
                crypto::open(key, &crypto::manifest_aad(cur_id.as_str()), &raw_bytes)?
            } else {
                raw_bytes
            };
            if metadata_v3::is_pvm3(&bytes) {
                let plain = metadata_v3::unwrap_pvm3(bytes)?;
                let hdr_parent = metadata_v3::parse_pvm3_header_parent(&plain)?;
                let recomputed = compute_snapshot_id(&hdr_parent, &plain);
                if recomputed != cur_id {
                    return Err(VaultError::InvalidManifest(format!(
                        "snapshot id mismatch: file claims {cur_id}, content recomputes to {recomputed}"
                    )));
                }
                let pvm = metadata_v3::decode_pvm3(&plain)?;
                if deltas.is_empty() {
                    tip_chain_depth = pvm.chain_depth;
                }
                if pvm.kind == metadata_v3::MANIFEST_KIND_BASE {
                    if deltas.is_empty() {
                        let entries = pvm.entries.clone();
                        let m2 = metadata_v3::materialize_pvm3_base(&pvm, entries)?;
                        return Ok((ParsedManifest::V2(m2), tip_len, tip_chain_depth));
                    }
                    break pvm.entries;
                }
                let parent_id = pvm.parent.clone().ok_or_else(|| {
                    VaultError::InvalidManifest("PVM3 delta missing parent".to_string())
                })?;
                deltas.push(pvm);
                cur_id = parent_id;
                cur_depth += 1;
                continue;
            }
            let bytes = stored::unwrap(bytes)
                .map_err(|e| VaultError::InvalidManifest(format!("manifest {cur_id}: {e}")))?;
            let parsed = parse_manifest_any(&bytes)?;
            let recomputed = compute_snapshot_id(parsed.parent(), &bytes);
            if recomputed != cur_id {
                return Err(VaultError::InvalidManifest(format!(
                    "snapshot id mismatch: file claims {cur_id}, content recomputes to {recomputed}"
                )));
            }
            if deltas.is_empty() {
                return Ok((parsed, tip_len, 0));
            }
            match parsed {
                ParsedManifest::V2(m) => break m.entries,
                ParsedManifest::V1(_) => {
                    return Err(VaultError::InvalidManifest(
                        "PVM3 delta parent must be v2/v3 manifest".to_string(),
                    ))
                }
            }
        };
        deltas.reverse();
        let m2 = metadata_v3::apply_pvm3_deltas_in_place(base_entries, deltas)?;
        Ok((ParsedManifest::V2(m2), tip_len, tip_chain_depth))
    }

    /// Load and cryptographically verify the manifest for `id` (supports both
    /// `PRISM_VAULT_MANIFEST_V1` and `PRISM_VAULT_MANIFEST_V2`).
    pub fn load_manifest(&self, id: &SnapshotId) -> Result<Manifest> {
        let (parsed, _) = self.load_manifest_any(id)?;
        Ok(parsed.to_v1_compat())
    }

    /// Load and cryptographically verify a v2 manifest for `id`.
    /// Returns [`VaultError::Unsupported`] if `id` is a v1 manifest.
    pub fn load_manifest_v2(&self, id: &SnapshotId) -> Result<ManifestV2> {
        let (parsed, _) = self.load_manifest_any(id)?;
        match parsed {
            ParsedManifest::V2(m) => Ok(m),
            ParsedManifest::V1(_) => Err(VaultError::Unsupported(format!(
                "snapshot {id} uses PRISM_VAULT_MANIFEST_V1; use load_manifest()"
            ))),
        }
    }

    /// Collect pack IDs referenced by any readable manifest in `manifests/`
    /// (best-effort preference hint for `rebuild_index`).
    fn best_effort_retained_pack_ids(&self) -> HashSet<String> {
        let mut preferred = HashSet::new();
        let Ok(files) = list_dir_sorted(&self.manifests_dir()) else {
            return preferred;
        };
        for p in files {
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let Some(stem) = name.strip_suffix(".manifest") else {
                continue;
            };
            if !is_hex64(stem) {
                continue;
            }
            let Ok(raw_bytes) = fs::read(&p) else {
                continue;
            };
            let bytes = if crypto::is_encrypted(&raw_bytes) {
                let Some(key) = self.config.encryption_key.as_ref() else {
                    continue;
                };
                let Ok(plain) = crypto::open(
                    key,
                    &crypto::manifest_aad(&stem.to_ascii_lowercase()),
                    &raw_bytes,
                ) else {
                    continue;
                };
                plain
            } else {
                raw_bytes
            };
            if metadata_v3::is_pvm3(&bytes) {
                if let Ok(plain) = metadata_v3::unwrap_pvm3(bytes) {
                    if let Ok(hdr_parent) = metadata_v3::parse_pvm3_header_parent(&plain) {
                        if compute_snapshot_id(&hdr_parent, &plain).as_str()
                            == stem.to_ascii_lowercase()
                        {
                            if let Ok(pvm) = metadata_v3::decode_pvm3(&plain) {
                                preferred.insert(pvm.pack_id);
                            }
                        }
                    }
                }
                continue;
            }
            let Ok(bytes) = stored::unwrap(bytes) else {
                continue;
            };
            let Ok(parsed) = parse_manifest_any(&bytes) else {
                continue;
            };
            if compute_snapshot_id(parsed.parent(), &bytes).as_str() != stem.to_ascii_lowercase() {
                continue;
            }
            preferred.insert(parsed.pack_id().to_string());
            if let ParsedManifest::V1(m) = parsed {
                for e in &m.entries {
                    preferred.insert(e.pack_id.clone());
                }
            }
        }
        preferred
    }

    /// Rebuild `index/chunks.idx` solely from `packs/*.pzm`.
    /// Recovers completely if `index/` was deleted or `chunks.idx` was corrupted.
    pub fn rebuild_index(&self) -> Result<RebuildStats> {
        let preferred = self.best_effort_retained_pack_ids();
        let (_idx, stats) = rebuild_index_from_packs(
            &self.root,
            &preferred,
            self.config.encryption_key.as_ref(),
        )?;
        Ok(stats)
    }

    /// Create a new immutable snapshot on top of HEAD, inspecting only the
    /// listed changed relative paths when possible (falling back safely to a
    /// full directory walk otherwise).
    pub fn snapshot_paths(
        &self,
        src_dir: &Path,
        changed_rel_paths: &[String],
        label: &str,
    ) -> Result<(SnapshotId, SnapshotCreateStats)> {
        let mut sess = VaultSession::open_with_opts(self, false, None, None)?;
        sess.snapshot_changed(src_dir, changed_rel_paths, label)
    }

    /// Cold-open single-shot helper for CLI `--changed` / `--changed-paths`:
    /// reuses any `ChunkIndex` and `HEAD` read during `commit.wal` recovery and
    /// skips loading the full `stat_cache.bin` table.
    pub fn open_and_snapshot_paths(
        vault_dir: &Path,
        config: VaultConfig,
        src_dir: &Path,
        changed_rel_paths: &[String],
        label: &str,
    ) -> Result<(SnapshotId, SnapshotCreateStats)> {
        let (vault, cached_idx, head) = Self::init_with_config_reusing_index(vault_dir, config)?;
        let mut sess = VaultSession::open_with_opts(&vault, false, cached_idx, Some(head))?;
        sess.snapshot_changed(src_dir, changed_rel_paths, label)
    }

    /// Flush any buffered [`DurabilityMode::DeferredFlush`] commits in
    /// `commit.wal` with a single hardware `F_FULLFSYNC` barrier (and
    /// checkpoint if over the compaction threshold).
    pub fn flush(&self) -> Result<()> {
        metadata_v3::sync_commit_wal(&self.root)
    }

    /// Load `index/chunks.idx`. If the file is missing (e.g., deleted or
    /// opening a pre-v2 vault), rebuild it from `packs/*.pzm`. If the file
    /// exists but is corrupted, return [`VaultError::CorruptIndex`] loudly.
    pub(crate) fn load_or_init_index(&self) -> Result<ChunkIndex> {
        match try_load_index(&self.root)? {
            Some(idx) => Ok(idx),
            None => {
                let preferred = self.best_effort_retained_pack_ids();
                let (idx, _) = rebuild_index_from_packs(
                    &self.root,
                    &preferred,
                    self.config.encryption_key.as_ref(),
                )?;
                Ok(idx)
            }
        }
    }

    /// HEAD ancestry, newest first.
    fn chain_newest_first(&self) -> Result<Vec<(SnapshotId, ParsedManifest, u64)>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut cur = self.head()?;
        while let Some(id) = cur {
            if !seen.insert(id.clone()) {
                return Err(VaultError::InvalidManifest(format!(
                    "cycle in snapshot chain at {id}"
                )));
            }
            let (m, len) = self.load_manifest_any(&id)?;
            cur = m.parent().clone();
            out.push((id, m, len));
        }
        Ok(out)
    }

    /// Retained snapshots in the HEAD chain, oldest first.
    pub fn list(&self) -> Result<Vec<SnapshotInfo>> {
        let mut chain = self.chain_newest_first()?;
        chain.reverse();
        let mut out = Vec::with_capacity(chain.len());
        for (seq, (id, pm, _)) in chain.into_iter().enumerate() {
            let m = pm.to_v1_compat();
            let pack_bytes = fs::metadata(self.pack_path(&m.pack_id))
                .map(|x| x.len())
                .unwrap_or(0);
            let logical_bytes: u64 = m.entries.iter().map(|e| e.size).sum();
            out.push(SnapshotInfo {
                id,
                parent: m.parent,
                label: m.label,
                seq: seq as u64,
                file_count: m.entries.len(),
                packed_files: m.packed_files,
                pack_id: m.pack_id,
                pack_bytes,
                logical_bytes,
            });
        }
        Ok(out)
    }

    /// Create a new immutable v2 snapshot of `src_dir` on top of HEAD.
    pub fn create_snapshot(&self, src_dir: &Path, label: &str) -> Result<SnapshotId> {
        Ok(self.create_snapshot_with_stats(src_dir, label)?.0)
    }

    /// Create a new immutable v2/v3 snapshot of `src_dir` on top of HEAD and
    /// return detailed chunking, peeling, and storage statistics.
    pub fn create_snapshot_with_stats(
        &self,
        src_dir: &Path,
        label: &str,
    ) -> Result<(SnapshotId, SnapshotCreateStats)> {
        self.create_snapshot_with_fault(src_dir, label, None)
    }

    /// Create a snapshot with an optional deterministic fault-injection hook
    /// used by crash-recovery tests.
    #[doc(hidden)]
    pub fn create_snapshot_with_fault(
        &self,
        src_dir: &Path,
        label: &str,
        fault: Option<FaultPoint>,
    ) -> Result<(SnapshotId, SnapshotCreateStats)> {
        let meta_fmt = self.config.metadata_format.unwrap_or(match self.config.pack_codec {
            PackCodec::LegacyPzm => MetadataFormat::LegacyTextV2,
            PackCodec::V7Auto | PackCodec::V7Ultra => MetadataFormat::BinaryDeltaV3,
        });
        let parent_id = self.head()?;
        let (parent_manifest, parent_depth) = match &parent_id {
            Some(id) => {
                let (pm, _, d) = self.load_manifest_any_depth(id, 0)?;
                (Some(pm), d)
            }
            None => (None, 0),
        };
        let mut chunk_index = self.load_or_init_index()?;
        let index_existed = index::index_path(&self.root).exists();

        // Zero-clone whole-file reuse maps from a v2/v3 parent snapshot.
        let mut parent_v2_by_hash: HashMap<&str, &ManifestV2Entry> = HashMap::new();
        let mut parent_v2_by_path: HashMap<&str, &ManifestV2Entry> = HashMap::new();
        if let Some(ParsedManifest::V2(pm)) = &parent_manifest {
            parent_v2_by_path.reserve(pm.entries.len());
            for e in &pm.entries {
                parent_v2_by_path.insert(e.path.as_str(), e);
            }
        }
        let mut base_readers = PackReaderCache::new_with_key(
            self.packs_dir(),
            MAX_OPEN_PACK_READERS,
            self.config.encryption_key.clone(),
        );
        let mut sim_index: Option<similarity::SimilarityIndex> = None;
        let mut sim_dirty = false;
        let root_ref = &self.root;
        fn ensure_sim<'a>(
            slot: &'a mut Option<similarity::SimilarityIndex>,
            root: &Path,
        ) -> &'a mut similarity::SimilarityIndex {
            slot.get_or_insert_with(|| similarity::load_or_empty(root))
        }

        let stat_cache = if self.config.use_stat_cache {
            Some(stat_cache::load_or_empty(&self.root))
        } else {
            None
        };
        let scanned = scan_tree_with_cache(
            src_dir,
            stat_cache.as_ref(),
            &parent_v2_by_path,
            &chunk_index,
        )?;
        let mut pending = PendingPackQueue::new();
        let mut entries: Vec<ManifestV2Entry> = Vec::with_capacity(scanned.len());
        let mut unique_chunk_hashes: HashSet<[u8; 32]> = HashSet::new();
        let mut total_chunk_refs: usize = 0;
        let mut peeled_files: usize = 0;
        let mut raw_chunked_files: usize = 0;
        let mut empty_files: usize = 0;
        let mut files_reused_whole: usize = 0;
        let mut stat_cache_hits: usize = 0;
        let mut files_hashed: usize = 0;
        let mut logical_bytes: u64 = 0;

        for f in &scanned {
            logical_bytes = logical_bytes.saturating_add(f.size);
            if f.stat_cache_hit {
                stat_cache_hits += 1;
            } else {
                files_hashed += 1;
            }
            let file_hex = hex_sha256(&f.digest);

            if f.size == 0 {
                empty_files += 1;
                raw_chunked_files += 1;
                entries.push(ManifestV2Entry {
                    path: f.rel_path.clone(),
                    sha256: file_hex,
                    mode: f.mode,
                    size: 0,
                    mtime: f.mtime,
                    repr: FileRepr::Raw,
                    pack_id: String::new(),
                    pack_path: f.rel_path.clone(),
                    chunks: Vec::new(),
                });
                continue;
            }

            // Fast path: unchanged or renamed file from a v2 parent, provided
            // all its chunks (and recipe, if peeled) exist in the chunk index.
            let reuse_candidate = if f.stat_cache_hit {
                parent_v2_by_path.get(f.rel_path.as_str()).copied()
            } else {
                if parent_v2_by_hash.is_empty() {
                    if let Some(ParsedManifest::V2(pm)) = &parent_manifest {
                        parent_v2_by_hash.reserve(pm.entries.len());
                        for e in &pm.entries {
                            parent_v2_by_hash.entry(e.sha256.as_str()).or_insert(e);
                        }
                    }
                }
                parent_v2_by_hash.get(file_hex.as_str()).copied()
            };
            if let Some(pe) = reuse_candidate {
                if entry_chunks_present(pe, &chunk_index) {
                    files_reused_whole += 1;
                    match &pe.repr {
                        FileRepr::Peeled { recipe } => {
                            peeled_files += 1;
                            unique_chunk_hashes.insert(recipe.sha256);
                            total_chunk_refs += 1;
                        }
                        FileRepr::Raw => {
                            raw_chunked_files += 1;
                        }
                    }
                    for c in &pe.chunks {
                        unique_chunk_hashes.insert(c.sha256);
                        total_chunk_refs += 1;
                    }
                    let (rep_pack_id, rep_pack_path) = if let Some(first) = pe.chunks.first() {
                        let loc = chunk_index.get(&first.sha256).unwrap();
                        (loc.pack_id.clone(), loc.pack_path.clone())
                    } else {
                        (pe.pack_id.clone(), pe.pack_path.clone())
                    };
                    entries.push(ManifestV2Entry {
                        path: f.rel_path.clone(),
                        sha256: file_hex,
                        mode: f.mode,
                        size: f.size,
                        mtime: f.mtime,
                        repr: pe.repr.clone(),
                        pack_id: rep_pack_id,
                        pack_path: rep_pack_path,
                        chunks: pe.chunks.clone(),
                    });
                    continue;
                }
            }

            // Similar chunks from the same path in the parent snapshot, used
            // as delta bases for chunks that changed.
            let bases: Vec<DeltaBase> = if self.config.enable_delta {
                parent_v2_by_path
                    .get(f.rel_path.as_str())
                    .map(|pe| load_delta_bases(pe, &chunk_index, &mut base_readers))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };

            // Peelable container path (bounded by max_peel_bytes).
            let try_peel = self.config.enable_peeling
                && f.size <= self.config.max_peel_bytes
                && looks_peelable_candidate(&f.ext);

            if try_peel {
                let raw_bytes = read_verified_file(src_dir, f)?;
                let is_known = |d: &[u8; 32]| chunk_index.contains_key(d) || pending.contains(d);
                let delta_for = |b: &[u8]| choose_delta(&bases, b).map(|(_, blob)| blob);
                if let Some(peeled) =
                    try_peel_and_chunk(&raw_bytes, &f.ext, self.config.cdc, &is_known, &delta_for)
                {
                    let recipe_len = peeled.recipe_bytes.len() as u64;
                    let recipe_sha = peeled.recipe_sha256;
                    let (rep_pack_id_opt, rep_pack_path) = intern_chunk(
                        &mut pending,
                        recipe_sha,
                        &peeled.recipe_bytes,
                        None,
                        f.mtime,
                        &chunk_index,
                        &bases,
                        if self.config.enable_delta {
                            Some((ensure_sim(&mut sim_index, root_ref), &mut base_readers, &mut sim_dirty))
                        } else {
                            None
                        },
                    );
                    unique_chunk_hashes.insert(recipe_sha);
                    total_chunk_refs += 1;

                    let mut chunk_refs = Vec::with_capacity(peeled.chunk_bytes.len());
                    for (digest, bytes) in peeled.chunk_bytes {
                        let clen = bytes.len() as u64;
                        intern_chunk(
                            &mut pending,
                            digest,
                            &bytes,
                            None,
                            f.mtime,
                            &chunk_index,
                            &bases,
                            if self.config.enable_delta {
                                Some((ensure_sim(&mut sim_index, root_ref), &mut base_readers, &mut sim_dirty))
                            } else {
                                None
                            },
                        );
                        unique_chunk_hashes.insert(digest);
                        total_chunk_refs += 1;
                        chunk_refs.push(ChunkRef {
                            sha256: digest,
                            len: clen,
                        });
                    }
                    peeled_files += 1;
                    entries.push(ManifestV2Entry {
                        path: f.rel_path.clone(),
                        sha256: file_hex,
                        mode: f.mode,
                        size: f.size,
                        mtime: f.mtime,
                        repr: FileRepr::Peeled {
                            recipe: ChunkRef {
                                sha256: recipe_sha,
                                len: recipe_len,
                            },
                        },
                        pack_id: rep_pack_id_opt.unwrap_or_default(),
                        pack_path: rep_pack_path,
                        chunks: chunk_refs,
                    });
                    continue;
                }

                // Peel rejected/unbeneficial/failed roundtrip -> raw CDC on the
                // already-verified bytes (no second read needed).
                let ranges = cdc::fastcdc_ranges(&raw_bytes, self.config.cdc);
                let single = ranges.len() == 1;
                let mut chunk_refs = Vec::with_capacity(ranges.len());
                let mut first_loc: Option<(Option<String>, String)> = None;
                for (s, e) in ranges {
                    let slice = &raw_bytes[s..e];
                    let digest = sha256(slice);
                    let pref = if single {
                        Some(f.rel_path.as_str())
                    } else {
                        None
                    };
                    let (pid_opt, ppath) = intern_chunk(
                        &mut pending,
                        digest,
                        slice,
                        pref,
                        f.mtime,
                        &chunk_index,
                        &bases,
                        if self.config.enable_delta {
                            Some((ensure_sim(&mut sim_index, root_ref), &mut base_readers, &mut sim_dirty))
                        } else {
                            None
                        },
                    );
                    if first_loc.is_none() {
                        first_loc = Some((pid_opt, ppath));
                    }
                    unique_chunk_hashes.insert(digest);
                    total_chunk_refs += 1;
                    chunk_refs.push(ChunkRef {
                        sha256: digest,
                        len: slice.len() as u64,
                    });
                }
                let (rep_pid, rep_ppath) = first_loc.unwrap_or((None, f.rel_path.clone()));
                raw_chunked_files += 1;
                entries.push(ManifestV2Entry {
                    path: f.rel_path.clone(),
                    sha256: file_hex,
                    mode: f.mode,
                    size: f.size,
                    mtime: f.mtime,
                    repr: FileRepr::Raw,
                    pack_id: rep_pid.unwrap_or_default(),
                    pack_path: rep_ppath,
                    chunks: chunk_refs,
                });
                continue;
            }

            // Streaming raw CDC path (bounded RAM) with source-mutation check.
            let mut file_hasher = Sha256::new();
            let mut file_len: u64 = 0;
            let mut chunk_refs: Vec<ChunkRef> = Vec::new();
            let mut first_chunk_buf: Option<(ChunkRef, Vec<u8>)> = None;
            let mut is_multi = false;
            let mut first_loc: Option<(Option<String>, String)> = None;
            {
                let file = File::open(src_dir.join(&f.rel_path))?;
                let mut reader = BufReader::with_capacity(256 * 1024, file);
                cdc::chunk_reader(&mut reader, self.config.cdc, |chunk_slice| {
                    file_hasher.update(chunk_slice);
                    file_len += chunk_slice.len() as u64;
                    let digest = sha256(chunk_slice);
                    let cref = ChunkRef {
                        sha256: digest,
                        len: chunk_slice.len() as u64,
                    };
                    if first_chunk_buf.is_none() && !is_multi {
                        // Hold the first chunk until we know whether the file
                        // has 1 chunk (preferred entry path = rel_path) or
                        // multiple chunks (entry path = chunks/<sha256>).
                        let need_bytes = !chunk_index.contains_key(&digest) && !pending.contains(&digest);
                        first_chunk_buf = Some((
                            cref.clone(),
                            if need_bytes {
                                chunk_slice.to_vec()
                            } else {
                                Vec::new()
                            },
                        ));
                    } else {
                        if let Some((fc_ref, fc_bytes)) = first_chunk_buf.take() {
                            is_multi = true;
                            first_loc = Some(intern_chunk(
                                &mut pending,
                                fc_ref.sha256,
                                &fc_bytes,
                                None,
                                f.mtime,
                                &chunk_index,
                                &bases,
                                if self.config.enable_delta {
                                    Some((ensure_sim(&mut sim_index, root_ref), &mut base_readers, &mut sim_dirty))
                                } else {
                                    None
                                },
                            ));
                        }
                        intern_chunk(
                            &mut pending,
                            digest,
                            chunk_slice,
                            None,
                            f.mtime,
                            &chunk_index,
                            &bases,
                            if self.config.enable_delta {
                                Some((ensure_sim(&mut sim_index, root_ref), &mut base_readers, &mut sim_dirty))
                            } else {
                                None
                            },
                        );
                    }
                    unique_chunk_hashes.insert(digest);
                    total_chunk_refs += 1;
                    chunk_refs.push(cref);
                    Ok(())
                })?;
            }

            if file_len != f.size || file_hasher.finalize() != f.digest {
                return Err(VaultError::ChecksumMismatch(format!(
                    "file {:?} changed during snapshot: bytes read for packing do not \
                     match the scanned hash/size (snapshot aborted before publish; \
                     retry when the source tree is stable)",
                    f.rel_path
                )));
            }

            // Flush single-chunk file with preferred entry path = rel_path.
            if let Some((fc_ref, fc_bytes)) = first_chunk_buf.take() {
                first_loc = Some(intern_chunk(
                    &mut pending,
                    fc_ref.sha256,
                    &fc_bytes,
                    Some(f.rel_path.as_str()),
                    f.mtime,
                    &chunk_index,
                    &bases,
                    if self.config.enable_delta {
                        Some((ensure_sim(&mut sim_index, root_ref), &mut base_readers, &mut sim_dirty))
                    } else {
                        None
                    },
                ));
            }
            let (rep_pid, rep_ppath) = first_loc.unwrap_or((None, f.rel_path.clone()));
            raw_chunked_files += 1;
            entries.push(ManifestV2Entry {
                path: f.rel_path.clone(),
                sha256: file_hex,
                mode: f.mode,
                size: f.size,
                mtime: f.mtime,
                repr: FileRepr::Raw,
                pack_id: rep_pid.unwrap_or_default(),
                pack_path: rep_ppath,
                chunks: chunk_refs,
            });
        }

        let pack_id = match self.config.pack_codec.v7_level_and_flags() {
            None => compute_pack_id_v2(&parent_id, &pending.keys),
            Some((level, _)) => compute_pack_id_v7(&parent_id, &pending.keys, level),
        };
        for e in &mut entries {
            if e.pack_id.is_empty() {
                e.pack_id = pack_id.clone();
            }
        }
        let packed_chunks = pending.inputs.len();
        let unique_chunks = unique_chunk_hashes.len();
        let reused_chunks = total_chunk_refs.saturating_sub(packed_chunks);

        // 1) Pack (possibly empty), sync, verify, and rename into packs/.
        let verify_pack_in_mem = |bytes: &[u8]| -> Result<()> {
            let mut expected: HashMap<String, [u8; 32]> = HashMap::with_capacity(packed_chunks);
            for (path, digest) in &pending.keys {
                expected.insert(path.clone(), *digest);
            }
            let reader = V7PackReader::from_bytes(bytes)
                .map_err(|e| VaultError::Pack(format!("new v7 pack does not open: {e}")))?;
            reader.verify_all_hashes()?;
            if reader.entries.len() != packed_chunks {
                return Err(VaultError::Pack(format!(
                    "new v7 pack entry count {} != expected {packed_chunks}",
                    reader.entries.len()
                )));
            }
            for fe in &reader.entries {
                match expected.get(&fe.path) {
                    Some(want) if *want == fe.sha256 => {}
                    _ => {
                        return Err(VaultError::Pack(format!(
                            "packed v7 chunk {:?} hash mismatch against snapshot plan",
                            fe.path
                        )))
                    }
                }
            }
            Ok(())
        };

        let raw_pack_bytes_vec = match self.config.pack_codec {
            PackCodec::LegacyPzm => {
                let (bytes, _pstats) = pack_files_to_vec_with_options(
                    &pending.inputs,
                    &PackOptions {
                        level: self.config.pack_level,
                        verify_after: true,
                        passphrase: None,
                        parity: false,
                    },
                )
                .map_err(|e| VaultError::Pack(format!("packing new chunks: {e:?}")))?;
                bytes
            }
            codec @ (PackCodec::V7Auto | PackCodec::V7Ultra) => {
                let bytes = v7_pack::encode_pack(&pending.inputs, codec)?;
                verify_pack_in_mem(&bytes)?;
                bytes
            }
        };
        let pack_bytes_vec = match &self.config.encryption_key {
            Some(key) if !matches!(self.config.pack_codec, PackCodec::LegacyPzm) => {
                crypto::seal(key, &crypto::pack_aad(&pack_id), &raw_pack_bytes_vec)?
            }
            Some(_) => {
                return Err(VaultError::Unsupported(
                    "vault encryption requires V7Auto or V7Ultra pack codec".to_string(),
                ))
            }
            None => raw_pack_bytes_vec,
        };
        let pack_bytes_len = pack_bytes_vec.len() as u64;

        // Build manifest representation (`LegacyTextV2` or compact `PVM3` binary Base/Delta).
        let manifest = ManifestV2 {
            parent: parent_id.clone(),
            label: label.to_string(),
            pack_id: pack_id.clone(),
            cdc_config: self.config.cdc,
            peeling_enabled: self.config.enable_peeling,
            packed_chunks,
            unique_chunks,
            reused_chunks,
            peeled_files,
            raw_files: raw_chunked_files,
            entries,
        };
        let (snapshot_id, plain_manifest) = match meta_fmt {
            MetadataFormat::LegacyTextV2 => {
                let manifest_bytes = serialize_manifest_v2(&manifest);
                let sid = compute_snapshot_id(&parent_id, &manifest_bytes);
                let wrapped = stored::wrap(&manifest_bytes);
                (sid, wrapped)
            }
            MetadataFormat::BinaryDeltaV3 => {
                let parent_entries = match &parent_manifest {
                    Some(ParsedManifest::V2(pm)) => Some(pm.entries.as_slice()),
                    _ => None,
                };
                let pvm = metadata_v3::build_pvm3_manifest(&manifest, parent_entries, parent_depth);
                let bytes = metadata_v3::encode_pvm3(&pvm)?;
                let sid = compute_snapshot_id(&parent_id, &bytes);
                let stored = metadata_v3::wrap_pvm3(bytes);
                (sid, stored)
            }
        };
        let stored_manifest = match &self.config.encryption_key {
            Some(key) => {
                crypto::seal(key, &crypto::manifest_aad(snapshot_id.as_str()), &plain_manifest)?
            }
            None => plain_manifest,
        };

        let mut new_index_entries: Vec<([u8; 32], ChunkLoc)> =
            Vec::with_capacity(pending.keys.len());
        for (entry_path, entry_digest) in &pending.keys {
            let digest = pending.delta_targets.get(entry_path).unwrap_or(entry_digest);
            let raw_len = pending
                .by_hash
                .get(digest)
                .map(|(_, l)| *l)
                .unwrap_or(0);
            let loc = ChunkLoc {
                pack_id: pack_id.clone(),
                pack_path: entry_path.clone(),
                raw_len,
            };
            chunk_index.insert_if_absent(*digest, loc.clone());
            new_index_entries.push((*digest, loc));
        }

        let injected = |fp: FaultPoint, msg: &str| -> Result<()> {
            if fault == Some(fp) {
                Err(VaultError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    format!("injected fault: {msg}"),
                )))
            } else {
                Ok(())
            }
        };

        let use_single_fsync_wal = meta_fmt == MetadataFormat::BinaryDeltaV3
            && index_existed
            && matches!(self.config.pack_codec, PackCodec::V7Auto | PackCodec::V7Ultra)
            && pack_bytes_vec.len().saturating_add(stored_manifest.len())
                <= metadata_v3::COMMIT_WAL_MAX_RECORD_BYTES;

        if use_single_fsync_wal {
            let rec = metadata_v3::CommitRecord {
                snapshot_id: snapshot_id.clone(),
                parent_id: parent_id.clone(),
                pack_id: pack_id.clone(),
                pack_bytes: pack_bytes_vec,
                manifest_bytes: stored_manifest.clone(),
                index_entries: new_index_entries.clone(),
            };
            injected(FaultPoint::BeforeCommitWalAppend, "BeforeCommitWalAppend")?;
            if fault == Some(FaultPoint::TornCommitWalAppend) {
                let _ = metadata_v3::write_torn_commit_wal(&self.root, &rec);
                return Err(VaultError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "injected fault: TornCommitWalAppend",
                )));
            }
            // Single atomic commit barrier (FullFsync or SyncData per config).
            let wal_total = metadata_v3::append_commit_wal_mode(
                &self.root,
                &rec,
                self.config.durability,
            )?;
            injected(FaultPoint::AfterCommitWalSync, "AfterCommitWalSync")?;

            // Materialize immutable artifacts + derived WALs without extra fsyncs.
            let pack_dest = self.pack_path(&pack_id);
            if !pack_dest.exists() {
                metadata_v3::write_fast_atomic(&pack_dest, &rec.pack_bytes, &pack_id[..8])?;
            }
            let manifest_dest = self.manifest_path(&snapshot_id);
            if !manifest_dest.exists() {
                metadata_v3::write_fast_atomic(
                    &manifest_dest,
                    &rec.manifest_bytes,
                    &snapshot_id.0[..8],
                )?;
            }
            injected(FaultPoint::BeforeIndexWalAppend, "BeforeIndexWalAppend")?;
            if fault == Some(FaultPoint::TornIndexWalAppend) {
                let mut f = fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(metadata_v3::chunks_wal_path(&self.root))?;
                f.write_all(b"\x01\x02\x03\x04bad")?;
                return Err(VaultError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "injected fault: TornIndexWalAppend",
                )));
            }
            let cwal_len =
                metadata_v3::append_chunks_wal(&self.root, &rec.index_entries, false)?;
            injected(FaultPoint::AfterIndexWalAppend, "AfterIndexWalAppend")?;

            if cwal_len >= metadata_v3::CHUNKS_WAL_COMPACT_BYTES
                || rec.index_entries.len() >= metadata_v3::CHUNKS_WAL_COMPACT_ENTRIES
            {
                let _ = save_index(&self.root, &chunk_index);
            }

            injected(FaultPoint::BeforeHeadWrite, "BeforeHeadWrite")?;
            let head_dest = self.root.join("HEAD");
            if fault == Some(FaultPoint::TornHeadWrite) {
                let tmp = head_dest.with_file_name(format!("HEAD.tmp-{}", std::process::id()));
                fs::write(&tmp, snapshot_id.0[..16].as_bytes())?;
                return Err(VaultError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "injected fault: TornHeadWrite",
                )));
            }
            metadata_v3::write_fast_atomic(
                &head_dest,
                format!("{}\n", snapshot_id.as_str()).as_bytes(),
                "head",
            )?;
            injected(FaultPoint::AfterHeadPublish, "AfterHeadPublish")?;

            if self.config.durability != DurabilityMode::DeferredFlush
                && wal_total >= metadata_v3::COMMIT_WAL_COMPACT_BYTES
            {
                let _ = metadata_v3::checkpoint_commit_wal(&self.root);
            }
            if sim_dirty {
                if let Some(ref sidx) = sim_index {
                    let _ = similarity::save(&self.root, sidx, false);
                }
            }
            if self.config.use_stat_cache {
                injected(FaultPoint::BeforeStatCacheWrite, "BeforeStatCacheWrite")?;
                let mut next_cache = StatCache::default();
                for f in &scanned {
                    next_cache.insert(
                        f.rel_path.clone(),
                        StatCacheEntry {
                            stat: f.stat,
                            file_sha256: f.digest,
                            chunks: Vec::new(),
                        },
                    );
                }
                if let Some(prev_sc) = &stat_cache {
                    if stat_cache::stat_cache_path(&self.root).exists()
                        && metadata_v3::stat_wal_size(&self.root)
                            < metadata_v3::STAT_WAL_COMPACT_BYTES
                    {
                        let (up, rem) = stat_cache::diff(prev_sc, &next_cache);
                        if fault == Some(FaultPoint::TornStatCacheWrite) {
                            let mut f = fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(metadata_v3::stat_wal_path(&self.root))?;
                            f.write_all(b"PVSW\x01\0\0\0\xff\xff")?;
                            return Err(VaultError::Io(std::io::Error::new(
                                std::io::ErrorKind::Interrupted,
                                "injected fault: TornStatCacheWrite",
                            )));
                        }
                        let _ = metadata_v3::append_stat_wal(&self.root, &up, &rem, false);
                    } else {
                        let _ = stat_cache::save_fast(&self.root, &next_cache);
                    }
                } else {
                    let _ = stat_cache::save_fast(&self.root, &next_cache);
                }
            }
        } else {
            // Classic strict multi-step atomic publish path (used for legacy PZM,
            // first snapshot creating chunks.idx, and large packs > 512 KiB).
            let pack_dest = self.pack_path(&pack_id);
            injected(FaultPoint::BeforePackWrite, "BeforePackWrite")?;
            if fault == Some(FaultPoint::TornPackWrite) {
                let cut = (pack_bytes_vec.len() / 2).max(1);
                let _ = write_temp_sibling(&pack_dest, &pack_bytes_vec[..cut], &pack_id[..8]);
                return Err(VaultError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "injected fault: TornPackWrite",
                )));
            }
            let pack_tmp = write_temp_sibling(&pack_dest, &pack_bytes_vec, &pack_id[..8])?;
            {
                let verify = (|| -> Result<()> {
                    let mut expected: HashMap<String, [u8; 32]> =
                        HashMap::with_capacity(packed_chunks);
                    for (path, digest) in &pending.keys {
                        expected.insert(path.clone(), *digest);
                    }
                    match self.config.pack_codec {
                        PackCodec::LegacyPzm => {
                            let reader = StreamArchiveReader::open(&pack_tmp).map_err(|e| {
                                VaultError::Pack(format!("new pack does not open: {e}"))
                            })?;
                            if reader.index.files.len() != packed_chunks {
                                return Err(VaultError::Pack(format!(
                                    "new pack entry count {} != expected {packed_chunks}",
                                    reader.index.files.len()
                                )));
                            }
                            for fe in &reader.index.files {
                                match expected.get(&fe.path) {
                                    Some(want) if *want == fe.sha256 => {}
                                    _ => {
                                        return Err(VaultError::Pack(format!(
                                            "packed chunk {:?} hash mismatch against snapshot plan",
                                            fe.path
                                        )))
                                    }
                                }
                            }
                        }
                        PackCodec::V7Auto | PackCodec::V7Ultra => {
                            // Already verified in memory immediately after encoding.
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = verify {
                    let _ = fs::remove_file(&pack_tmp);
                    return Err(e);
                }
            }
            publish_temp(&pack_tmp, &pack_dest)?;
            injected(FaultPoint::AfterPackPublish, "AfterPackPublish")?;

            let manifest_dest = self.manifest_path(&snapshot_id);
            injected(FaultPoint::BeforeManifestWrite, "BeforeManifestWrite")?;
            if fault == Some(FaultPoint::TornManifestWrite) {
                let cut = (stored_manifest.len() / 2).max(1);
                let _ = write_temp_sibling(&manifest_dest, &stored_manifest[..cut], &snapshot_id.0[..8]);
                return Err(VaultError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "injected fault: TornManifestWrite",
                )));
            }
            match fs::read(&manifest_dest) {
                Ok(existing_raw) => {
                    let same = if meta_fmt == MetadataFormat::BinaryDeltaV3 {
                        existing_raw == stored_manifest
                    } else {
                        stored::unwrap(existing_raw)
                            .ok()
                            .zip(stored::unwrap(stored_manifest.clone()).ok())
                            .map_or(false, |(a, b)| a == b)
                    };
                    if !same {
                        return Err(VaultError::InvalidManifest(format!(
                            "manifest file for {snapshot_id} exists with different bytes; refusing to overwrite"
                        )));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    metadata_v3::write_manifest_atomic(
                        &manifest_dest,
                        &stored_manifest,
                        &snapshot_id.0[..8],
                    )?;
                }
                Err(e) => return Err(e.into()),
            }
            injected(FaultPoint::AfterManifestPublish, "AfterManifestPublish")?;

            injected(FaultPoint::BeforeIndexWalAppend, "BeforeIndexWalAppend")?;
            save_index(&self.root, &chunk_index)?;
            injected(FaultPoint::AfterIndexWalAppend, "AfterIndexWalAppend")?;

            if sim_dirty {
                if let Some(ref sidx) = sim_index {
                    let _ = similarity::save(&self.root, sidx, true);
                }
            }

            injected(FaultPoint::BeforeHeadWrite, "BeforeHeadWrite")?;
            let head_dest = self.root.join("HEAD");
            if fault == Some(FaultPoint::TornHeadWrite) {
                let _ = write_temp_sibling(&head_dest, snapshot_id.0[..16].as_bytes(), "head");
                return Err(VaultError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "injected fault: TornHeadWrite",
                )));
            }
            write_atomic(
                &head_dest,
                format!("{}\n", snapshot_id.as_str()).as_bytes(),
                "head",
            )?;
            injected(FaultPoint::AfterHeadPublish, "AfterHeadPublish")?;

            if self.config.use_stat_cache {
                injected(FaultPoint::BeforeStatCacheWrite, "BeforeStatCacheWrite")?;
                let mut next_cache = StatCache::default();
                for f in &scanned {
                    next_cache.insert(
                        f.rel_path.clone(),
                        StatCacheEntry {
                            stat: f.stat,
                            file_sha256: f.digest,
                            chunks: Vec::new(),
                        },
                    );
                }
                if fault == Some(FaultPoint::TornStatCacheWrite) {
                    let _ = write_temp_sibling(
                        &stat_cache::stat_cache_path(&self.root),
                        b"PVSC\x02\0\0\0torn",
                        "statcache",
                    );
                    return Err(VaultError::Io(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        "injected fault: TornStatCacheWrite",
                    )));
                }
                let _ = stat_cache::save(&self.root, &next_cache);
            }
        }

        let stats = SnapshotCreateStats {
            snapshot_id: snapshot_id.clone(),
            logical_bytes,
            pack_bytes: pack_bytes_len,
            manifest_bytes: stored_manifest.len() as u64,
            new_chunks: packed_chunks,
            unique_chunks,
            reused_chunks,
            peeled_files,
            raw_chunked_files,
            empty_files,
            files_reused_whole,
            delta_chunks: pending.delta_chunks,
            stat_cache_hits,
            files_hashed,
        };
        Ok((snapshot_id, stats))
    }

    // -----------------------------------------------------------------------
    // Verified reading, restore, verify_snapshot, export
    // -----------------------------------------------------------------------

    fn read_v2_file_bytes(
        entry: &ManifestV2Entry,
        chunk_index: &ChunkIndex,
        readers: &mut PackReaderCache,
    ) -> Result<Vec<u8>> {
        let recipe_bytes = match &entry.repr {
            FileRepr::Raw => None,
            FileRepr::Peeled { recipe } => {
                Some(readers.read_chunk(chunk_index, &recipe.sha256, recipe.len, &entry.path)?)
            }
        };

        let mut load_chunk = |i: usize| -> Result<Vec<u8>> {
            let cref = &entry.chunks[i];
            readers.read_chunk(chunk_index, &cref.sha256, cref.len, &entry.path)
        };

        let bytes = match recipe_bytes {
            None => {
                let mut out = Vec::with_capacity(usize::try_from(entry.size).unwrap_or(0));
                for i in 0..entry.chunks.len() {
                    out.extend_from_slice(&load_chunk(i)?);
                }
                out
            }
            Some(rb) => {
                reconstruct_from_recipe(&rb, &entry.chunks, entry.size, &mut load_chunk)?
            }
        };
        if bytes.len() as u64 != entry.size || hex_sha256(&sha256(&bytes)) != entry.sha256 {
            return Err(VaultError::ChecksumMismatch(format!(
                "reconstructed bytes for {:?} do not match manifest sha256 {}",
                entry.path, entry.sha256
            )));
        }
        Ok(bytes)
    }

    fn stream_v2_file_to_writer<W: Write>(
        entry: &ManifestV2Entry,
        chunk_index: &ChunkIndex,
        readers: &mut PackReaderCache,
        writer: &mut W,
    ) -> Result<()> {
        match &entry.repr {
            FileRepr::Raw => {
                let mut hasher = Sha256::new();
                let mut written = 0u64;
                for cref in &entry.chunks {
                    let b = readers.read_chunk(chunk_index, &cref.sha256, cref.len, &entry.path)?;
                    hasher.update(&b);
                    written += b.len() as u64;
                    writer.write_all(&b)?;
                }
                if written != entry.size || hex_sha256(&hasher.finalize()) != entry.sha256 {
                    return Err(VaultError::ChecksumMismatch(format!(
                        "reconstructed bytes for {:?} do not match manifest sha256 {}",
                        entry.path, entry.sha256
                    )));
                }
                Ok(())
            }
            FileRepr::Peeled { .. } => {
                let bytes = Self::read_v2_file_bytes(entry, chunk_index, readers)?;
                writer.write_all(&bytes)?;
                Ok(())
            }
        }
    }

    /// Restore snapshot `id` into `dest_dir`, byte-identical for every file.
    /// Supports both v1 and v2 manifests.
    ///
    /// Staged, traversal-safe, and symlink-safe: every file is reconstructed
    /// and hash-verified into a sibling temp directory first, and only then
    /// atomically renamed into place. On any corruption, `dest_dir` is left
    /// completely untouched.
    pub fn restore(&self, id: &SnapshotId, dest_dir: &Path) -> Result<usize> {
        let (parsed, _) = self.load_manifest_any(id)?;
        let compat = parsed.to_v1_compat();
        for e in &compat.entries {
            safe_rel_path(&e.path)?;
            safe_rel_path(&e.pack_path)?;
        }

        let chunk_index = match &parsed {
            ParsedManifest::V1(_) => None,
            ParsedManifest::V2(_) => Some(self.load_or_init_index()?),
        };

        let dest_parent: PathBuf = match dest_dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        fs::create_dir_all(&dest_parent)?;
        let dest_name = dest_dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "restore".to_string());
        static RESTORE_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = RESTORE_SEQ.fetch_add(1, Ordering::SeqCst);
        let staging = dest_parent.join(format!(
            ".{dest_name}.restore-tmp-{}-{seq}",
            std::process::id()
        ));

        let result = (|| -> Result<usize> {
            fs::create_dir_all(&staging)?;
            let mut readers = self.open_pack_cache();

            match &parsed {
                ParsedManifest::V1(m) => {
                    for entry in &m.entries {
                        let rel = safe_rel_path(&entry.path)?;
                        let staged = staging.join(&rel);
                        if let Some(parent) = staged.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        let sha = manifest::decode_hex64(&entry.sha256)?;
                        let bytes = readers.read_entry(
                            &entry.pack_id,
                            &entry.pack_path,
                            entry.size,
                            &sha,
                            &entry.path,
                        )?;
                        fs::write(&staged, &bytes)?;
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt;
                            let _ = fs::set_permissions(
                                &staged,
                                fs::Permissions::from_mode(entry.mode & 0o7777),
                            );
                        }
                    }
                }
                ParsedManifest::V2(m) => {
                    let idx = chunk_index.as_ref().unwrap();
                    for entry in &m.entries {
                        let rel = safe_rel_path(&entry.path)?;
                        let staged = staging.join(&rel);
                        if let Some(parent) = staged.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        {
                            let f = File::create(&staged)?;
                            let mut bw = BufWriter::new(f);
                            Self::stream_v2_file_to_writer(entry, idx, &mut readers, &mut bw)?;
                            bw.flush()?;
                        }
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt;
                            let _ = fs::set_permissions(
                                &staged,
                                fs::Permissions::from_mode(entry.mode & 0o7777),
                            );
                        }
                    }
                }
            }

            fs::create_dir_all(dest_dir)?;
            check_dest_conflicts(dest_dir, &compat.entries)?;

            for entry in &compat.entries {
                let rel = safe_rel_path(&entry.path)?;
                let from = staging.join(&rel);
                let to = dest_dir.join(&rel);
                if let Some(parent) = to.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::rename(&from, &to)?;
            }
            sync_dir(dest_dir);
            Ok(compat.entries.len())
        })();

        let _ = fs::remove_dir_all(&staging);
        result
    }

    /// Verify snapshot `id` end-to-end: manifest id, own pack existence,
    /// every chunk and reconstructed file's size and SHA-256. Writes nothing.
    pub fn verify_snapshot(&self, id: &SnapshotId) -> Result<SnapshotVerification> {
        let (parsed, _) = self.load_manifest_any(id)?;
        let own_pack = parsed.pack_id().to_string();
        if !self.pack_path(&own_pack).exists() {
            return Err(VaultError::MissingPack(own_pack));
        }

        let mut packs_checked_set: HashSet<String> = HashSet::new();
        packs_checked_set.insert(own_pack);
        let mut readers = self.open_pack_cache();
        let mut checked = 0usize;
        let mut logical_bytes = 0u64;

        match &parsed {
            ParsedManifest::V1(m) => {
                for e in &m.entries {
                    safe_rel_path(&e.path)?;
                    safe_rel_path(&e.pack_path)?;
                    let sha = manifest::decode_hex64(&e.sha256)?;
                    let _ = readers.read_entry(&e.pack_id, &e.pack_path, e.size, &sha, &e.path)?;
                    packs_checked_set.insert(e.pack_id.clone());
                    checked += 1;
                    logical_bytes = logical_bytes.saturating_add(e.size);
                }
            }
            ParsedManifest::V2(m) => {
                let idx = self.load_or_init_index()?;
                for e in &m.entries {
                    safe_rel_path(&e.path)?;
                    safe_rel_path(&e.pack_path)?;
                    let mut sink = std::io::sink();
                    Self::stream_v2_file_to_writer(e, &idx, &mut readers, &mut sink)?;
                    checked += 1;
                    logical_bytes = logical_bytes.saturating_add(e.size);
                }
                for p in &readers.opened_packs {
                    packs_checked_set.insert(p.clone());
                }
            }
        }
        let _ = readers.opened_count();
        Ok(SnapshotVerification {
            snapshot_id: id.clone(),
            files_checked: checked,
            packs_checked: packs_checked_set.len(),
            logical_bytes,
        })
    }

    fn load_logical_files(&self, id: &SnapshotId) -> Result<Vec<(ManifestEntry, Vec<u8>)>> {
        let (parsed, _) = self.load_manifest_any(id)?;
        let mut readers = self.open_pack_cache();
        let mut out = Vec::new();
        match &parsed {
            ParsedManifest::V1(m) => {
                for e in &m.entries {
                    safe_rel_path(&e.path)?;
                    safe_rel_path(&e.pack_path)?;
                    let sha = manifest::decode_hex64(&e.sha256)?;
                    let bytes = readers.read_entry(&e.pack_id, &e.pack_path, e.size, &sha, &e.path)?;
                    out.push((e.clone(), bytes));
                }
            }
            ParsedManifest::V2(m) => {
                let idx = self.load_or_init_index()?;
                for e in &m.entries {
                    safe_rel_path(&e.path)?;
                    safe_rel_path(&e.pack_path)?;
                    let bytes = Self::read_v2_file_bytes(e, &idx, &mut readers)?;
                    out.push((e.to_v1_compat(), bytes));
                }
            }
        }
        Ok(out)
    }

    /// Read a single logical file from snapshot `id` with full SHA-256 verification.
    pub fn read_file(&self, id: &SnapshotId, rel_path: &str) -> Result<Vec<u8>> {
        safe_rel_path(rel_path)?;
        let (parsed, _) = self.load_manifest_any(id)?;
        let mut readers = self.open_pack_cache();
        match &parsed {
            ParsedManifest::V1(m) => {
                let e = m
                    .entries
                    .iter()
                    .find(|e| e.path == rel_path)
                    .ok_or_else(|| {
                        VaultError::InvalidPath(format!("file {rel_path:?} not in snapshot {id}"))
                    })?;
                let sha = manifest::decode_hex64(&e.sha256)?;
                readers.read_entry(&e.pack_id, &e.pack_path, e.size, &sha, &e.path)
            }
            ParsedManifest::V2(m) => {
                let e = m
                    .entries
                    .iter()
                    .find(|e| e.path == rel_path)
                    .ok_or_else(|| {
                        VaultError::InvalidPath(format!("file {rel_path:?} not in snapshot {id}"))
                    })?;
                let idx = self.load_or_init_index()?;
                Self::read_v2_file_bytes(e, &idx, &mut readers)
            }
        }
    }

    /// Random-access selective range read on a single file in snapshot `id`.
    /// For raw-chunked v2/v3 files, only chunks overlapping `[offset, offset+len)`
    /// are decompressed and SHA-256-verified.
    pub fn read_file_range(
        &self,
        id: &SnapshotId,
        rel_path: &str,
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>> {
        safe_rel_path(rel_path)?;
        let (parsed, _) = self.load_manifest_any(id)?;
        let mut readers = self.open_pack_cache();
        match &parsed {
            ParsedManifest::V2(m) => {
                let e = m
                    .entries
                    .iter()
                    .find(|e| e.path == rel_path)
                    .ok_or_else(|| {
                        VaultError::InvalidPath(format!("file {rel_path:?} not in snapshot {id}"))
                    })?;
                if offset >= e.size || len == 0 {
                    return Ok(Vec::new());
                }
                let want_end = offset.saturating_add(len).min(e.size);
                match &e.repr {
                    FileRepr::Raw => {
                        let idx = self.load_or_init_index()?;
                        let cap = usize::try_from(want_end - offset).unwrap_or(0);
                        let mut out = Vec::with_capacity(cap);
                        let mut pos = 0u64;
                        for cref in &e.chunks {
                            let cend = pos.saturating_add(cref.len);
                            if cend > offset && pos < want_end {
                                let bytes =
                                    readers.read_chunk(&idx, &cref.sha256, cref.len, &e.path)?;
                                let lo = offset.saturating_sub(pos) as usize;
                                let hi = (want_end.min(cend) - pos) as usize;
                                out.extend_from_slice(&bytes[lo..hi]);
                            }
                            pos = cend;
                            if pos >= want_end {
                                break;
                            }
                        }
                        Ok(out)
                    }
                    FileRepr::Peeled { .. } => {
                        let idx = self.load_or_init_index()?;
                        let full = Self::read_v2_file_bytes(e, &idx, &mut readers)?;
                        Ok(full[offset as usize..want_end as usize].to_vec())
                    }
                }
            }
            ParsedManifest::V1(_) => {
                let full = self.read_file(id, rel_path)?;
                if offset >= full.len() as u64 || len == 0 {
                    return Ok(Vec::new());
                }
                let want_end = offset.saturating_add(len).min(full.len() as u64) as usize;
                Ok(full[offset as usize..want_end].to_vec())
            }
        }
    }

    /// Selectively restore a single file from snapshot `id` to `dest_path`
    /// atomically (temp sibling + SHA-256 verification + mode + rename).
    pub fn restore_file(&self, id: &SnapshotId, rel_path: &str, dest_path: &Path) -> Result<u64> {
        safe_rel_path(rel_path)?;
        let (parsed, _) = self.load_manifest_any(id)?;
        let mode = match &parsed {
            ParsedManifest::V1(m) => m
                .entries
                .iter()
                .find(|e| e.path == rel_path)
                .map(|e| e.mode),
            ParsedManifest::V2(m) => m
                .entries
                .iter()
                .find(|e| e.path == rel_path)
                .map(|e| e.mode),
        }
        .ok_or_else(|| {
            VaultError::InvalidPath(format!("file {rel_path:?} not in snapshot {id}"))
        })?;
        let bytes = self.read_file(id, rel_path)?;
        let len = bytes.len() as u64;
        if let Some(parent) = dest_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = write_temp_sibling(dest_path, &bytes, "rfile")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode & 0o7777));
        }
        publish_temp(&tmp, dest_path)?;
        Ok(len)
    }

    /// Export snapshot `id` as one self-contained `.pzm` holding all logical
    /// files, verified offline before atomic publish.
    pub fn export_pzm(&self, id: &SnapshotId, out_path: &Path) -> Result<()> {
        let files = self.load_logical_files(id)?;
        let inputs: Vec<InputMemFile> = files
            .iter()
            .map(|(e, b)| InputMemFile {
                path: e.path.clone(),
                bytes: b.clone(),
                mode: e.mode,
                mtime: e.mtime,
            })
            .collect();
        let (bytes_vec, _stats) = pack_files_to_vec_with_options(
            &inputs,
            &PackOptions {
                level: self.config.pack_level,
                verify_after: true,
                passphrase: None,
                parity: false,
            },
        )
        .map_err(|e| VaultError::Pack(format!("export packing: {e:?}")))?;

        let tmp = write_temp_sibling(out_path, &bytes_vec, "export")?;
        let check = (|| -> Result<()> {
            let reader = StreamArchiveReader::open(&tmp)
                .map_err(|e| VaultError::Pack(format!("export does not open standalone: {e}")))?;
            if reader.index.files.len() != inputs.len() {
                return Err(VaultError::Pack(format!(
                    "export file count {} != {}",
                    reader.index.files.len(),
                    inputs.len()
                )));
            }
            let expected: HashMap<String, String> = files
                .iter()
                .map(|(e, _)| (e.path.clone(), e.sha256.clone()))
                .collect();
            for fe in &reader.index.files {
                match expected.get(&fe.path) {
                    Some(want) if *want == hex_sha256(&fe.sha256) => {}
                    _ => {
                        return Err(VaultError::ChecksumMismatch(format!(
                            "exported file {:?} hash mismatch",
                            fe.path
                        )))
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = check {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        publish_temp(&tmp, out_path)
    }

    /// Alias for [`Vault::export_pzm`]: export a self-contained offline `.pzm`.
    pub fn export_snapshot(&self, id: &SnapshotId, out_path: &Path) -> Result<()> {
        self.export_pzm(id, out_path)
    }

    // -----------------------------------------------------------------------
    // Legal holds / snapshot pins
    // -----------------------------------------------------------------------

    /// Durably pin snapshot `id` with `reason` as a protected GC root.
    /// Verifies the snapshot exists and its manifest is valid before pinning.
    pub fn pin(&self, id: &SnapshotId, reason: &str) -> Result<()> {
        let _ = self.load_manifest_any(id)?;
        let mut map = load_pins(&self.root)?;
        map.insert(id.clone(), reason.to_string());
        save_pins(&self.root, &map)
    }

    /// Remove a legal hold / pin for `id`. Returns `true` if `id` was pinned.
    pub fn unpin(&self, id: &SnapshotId) -> Result<bool> {
        let mut map = load_pins(&self.root)?;
        let removed = map.remove(id).is_some();
        if removed {
            save_pins(&self.root, &map)?;
        }
        Ok(removed)
    }

    /// Return all durable snapshot pins, sorted by snapshot id.
    pub fn pins(&self) -> Result<Vec<PinEntry>> {
        let map = load_pins(&self.root)?;
        Ok(map
            .into_iter()
            .map(|(snapshot_id, reason)| PinEntry {
                snapshot_id,
                reason,
            })
            .collect())
    }

    // -----------------------------------------------------------------------
    // Mark-and-sweep GC (HEAD + pinned roots) and quarantine cleanup
    // -----------------------------------------------------------------------

    fn compute_reachability(&self) -> Result<(HashSet<String>, HashSet<String>, HashSet<[u8; 32]>, Vec<SnapshotId>, ChunkIndex)> {
        let pins = load_pins(&self.root)?;
        let pinned_roots: Vec<SnapshotId> = pins.keys().cloned().collect();
        let mut queue: Vec<SnapshotId> = Vec::new();
        if let Some(h) = self.head()? {
            queue.push(h);
        }
        queue.extend(pinned_roots.iter().cloned());

        let mut retained_ids: HashSet<String> = HashSet::new();
        let mut referenced_packs: HashSet<String> = HashSet::new();
        let mut reachable_chunks: HashSet<[u8; 32]> = HashSet::new();
        let mut need_index = false;
        let mut v2_manifests: Vec<ManifestV2> = Vec::new();

        while let Some(id) = queue.pop() {
            if !retained_ids.insert(id.to_string()) {
                continue;
            }
            let (pm, _) = self.load_manifest_any(&id)?;
            referenced_packs.insert(pm.pack_id().to_string());
            if let Some(parent) = pm.parent().clone() {
                queue.push(parent);
            }
            match pm {
                ParsedManifest::V1(m) => {
                    for e in m.entries {
                        referenced_packs.insert(e.pack_id);
                    }
                }
                ParsedManifest::V2(m) => {
                    need_index = true;
                    for e in &m.entries {
                        if let FileRepr::Peeled { recipe } = &e.repr {
                            reachable_chunks.insert(recipe.sha256);
                        }
                        for c in &e.chunks {
                            reachable_chunks.insert(c.sha256);
                        }
                    }
                    v2_manifests.push(m);
                }
            }
        }

        let chunk_index = if need_index || index::index_path(&self.root).exists() {
            self.load_or_init_index()?
        } else {
            ChunkIndex::default()
        };
        if need_index {
            // Delta-stored chunks keep their base chunks alive.
            let mut work: Vec<[u8; 32]> = reachable_chunks.iter().copied().collect();
            while let Some(d) = work.pop() {
                if let Some((_, base)) = chunk_index.get(&d).and_then(|l| delta::parse_delta_path(&l.pack_path)) {
                    if reachable_chunks.insert(base) {
                        work.push(base);
                    }
                }
            }
            for digest in &reachable_chunks {
                if let Some(loc) = chunk_index.get(digest) {
                    referenced_packs.insert(loc.pack_id.clone());
                } else {
                    return Err(VaultError::MissingPack(format!(
                        "reachable chunk {} missing from index during GC (refusing unsafe cleanup; run rebuild_index)",
                        hex_sha256(digest)
                    )));
                }
            }
        }
        let _ = v2_manifests;

        Ok((
            retained_ids,
            referenced_packs,
            reachable_chunks,
            pinned_roots,
            chunk_index,
        ))
    }

    /// Detailed mark-and-sweep GC scan across `HEAD` and all pinned roots.
    /// Never deletes anything.
    pub fn gc_dry_run_detailed(&self) -> Result<DetailedGcReport> {
        let (retained_ids, referenced_packs, reachable_chunks, pinned_roots, chunk_index) =
            self.compute_reachability()?;

        let mut report = GcReport::default();
        let mut orphan_pack_bytes = 0u64;
        for p in list_dir_sorted(&self.packs_dir())? {
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            if name.contains(".tmp-") {
                report.orphan_temps.push(p);
            } else if let Some(stem) = name.strip_suffix(".pzm") {
                if referenced_packs.contains(stem) {
                    report.retained_packs.push(p);
                } else {
                    orphan_pack_bytes = orphan_pack_bytes
                        .saturating_add(fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
                    report.orphan_packs.push(p);
                }
            }
        }
        for p in list_dir_sorted(&self.manifests_dir())? {
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            if name.contains(".tmp-") {
                report.orphan_temps.push(p);
            } else if let Some(stem) = name.strip_suffix(".manifest") {
                if !retained_ids.contains(stem) {
                    report.orphan_manifests.push(p);
                }
            }
        }
        for dir in [&self.root, &self.root.join(index::INDEX_REL_DIR)] {
            for p in list_dir_sorted(dir)? {
                let name = p
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if name.contains(".tmp-") && p.is_file() {
                    report.orphan_temps.push(p);
                }
            }
        }
        report.orphan_packs.sort();
        report.orphan_manifests.sort();
        report.orphan_temps.sort();
        report.retained_packs.sort();

        let mut unreachable_in_retained = 0usize;
        for (digest, loc) in chunk_index.iter() {
            if referenced_packs.contains(&loc.pack_id) && !reachable_chunks.contains(digest) {
                unreachable_in_retained += 1;
            }
        }

        Ok(DetailedGcReport {
            base: report,
            retained_snapshots: retained_ids.len(),
            pinned_roots,
            reachable_chunks: reachable_chunks.len(),
            unreachable_chunks_in_retained_packs: unreachable_in_retained,
            orphan_pack_bytes,
        })
    }

    /// List pack/manifest/temp files not reachable from HEAD or any pinned root.
    /// Never deletes anything.
    pub fn gc_dry_run(&self) -> Result<GcReport> {
        Ok(self.gc_dry_run_detailed()?.base)
    }

    fn prune_index_for_removed_packs(&self, orphan_packs: &[PathBuf]) -> Result<()> {
        if orphan_packs.is_empty() || !index::index_path(&self.root).exists() {
            return Ok(());
        }
        let removed_ids: HashSet<String> = orphan_packs
            .iter()
            .filter_map(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .and_then(|n| n.strip_suffix(".pzm"))
                    .map(|s| s.to_ascii_lowercase())
            })
            .collect();
        if let Some(mut idx) = try_load_index(&self.root)? {
            if idx.prune_packs(&removed_ids) > 0 {
                save_index(&self.root, &idx)?;
            }
        }
        Ok(())
    }

    /// Delete exactly what [`Vault::gc_dry_run`] reports as orphaned
    /// (packs, manifests, temp files), checkpoint any pending `commit.wal`,
    /// and prune deleted packs from the index.
    pub fn cleanup_orphans(&self) -> Result<GcReport> {
        let _ = metadata_v3::checkpoint_commit_wal(&self.root);
        let report = self.gc_dry_run()?;
        for p in report
            .orphan_packs
            .iter()
            .chain(&report.orphan_manifests)
            .chain(&report.orphan_temps)
        {
            fs::remove_file(p)?;
        }
        self.prune_index_for_removed_packs(&report.orphan_packs)?;
        sync_dir(&self.packs_dir());
        sync_dir(&self.manifests_dir());
        sync_dir(&self.root.join(index::INDEX_REL_DIR));
        sync_dir(&self.root);
        Ok(report)
    }

    /// Dry-run scan for pack compaction (repacking mixed retained packs that
    /// still contain unreachable chunks after unpinning/rollback).
    pub fn compact_dry_run(&self) -> Result<CompactReport> {
        let (_retained_ids, referenced_packs, reachable_chunks, _pins, chunk_index) =
            self.compute_reachability()?;
        let mut mixed_set: HashSet<String> = HashSet::new();
        let mut unreachable = 0usize;
        for (digest, loc) in chunk_index.iter() {
            if referenced_packs.contains(&loc.pack_id) && !reachable_chunks.contains(digest) {
                mixed_set.insert(loc.pack_id.clone());
                unreachable += 1;
            }
        }
        let mut chunks_repacked = 0usize;
        for (digest, loc) in chunk_index.iter() {
            if mixed_set.contains(&loc.pack_id) && reachable_chunks.contains(digest) {
                chunks_repacked += 1;
            }
        }
        let bytes_before: u64 = mixed_set
            .iter()
            .map(|pid| fs::metadata(self.pack_path(pid)).map(|m| m.len()).unwrap_or(0))
            .sum();
        Ok(CompactReport {
            mixed_packs: mixed_set.len(),
            packs_removed: 0,
            packs_stubbed: 0,
            chunks_repacked,
            unreachable_chunks_reclaimed: unreachable,
            new_pack_id: None,
            bytes_before,
            bytes_after: bytes_before,
        })
    }

    /// Repack mixed retained packs containing unreachable chunks into a single
    /// fresh pack, materialize any cross-pack delta chunks safely, update
    /// `chunks.idx` atomically, verify every retained snapshot, and reclaim
    /// dead bytes (replacing retained manifest `own_pack` headers with valid
    /// 36-byte empty `PV7P` stubs when needed so `verify_snapshot` &
    /// `rebuild_index` always pass).
    pub fn compact(&self) -> Result<CompactReport> {
        let _ = metadata_v3::checkpoint_commit_wal(&self.root);
        let (retained_ids, referenced_packs, reachable_chunks, _pins, mut chunk_index) =
            self.compute_reachability()?;

        // Find retained snapshots' own_pack headers so we know which old packs
        // require a 36-byte empty stub for `verify_snapshot`'s existence check.
        let mut own_packs: HashSet<String> = HashSet::new();
        for sid_str in &retained_ids {
            let sid = SnapshotId(sid_str.clone());
            let (pm, _) = self.load_manifest_any(&sid)?;
            own_packs.insert(pm.pack_id().to_string());
        }

        let mut mixed_set: HashSet<String> = HashSet::new();
        let mut unreachable = 0usize;
        for (digest, loc) in chunk_index.iter() {
            if referenced_packs.contains(&loc.pack_id) && !reachable_chunks.contains(digest) {
                mixed_set.insert(loc.pack_id.clone());
                unreachable += 1;
            }
        }
        if mixed_set.is_empty() {
            return Ok(CompactReport::default());
        }
        let bytes_before: u64 = mixed_set
            .iter()
            .map(|pid| fs::metadata(self.pack_path(pid)).map(|m| m.len()).unwrap_or(0))
            .sum();

        let mut to_repack: Vec<([u8; 32], ChunkLoc)> = chunk_index
            .iter()
            .filter(|(d, loc)| mixed_set.contains(&loc.pack_id) && reachable_chunks.contains(*d))
            .map(|(&d, loc)| (d, loc.clone()))
            .collect();
        to_repack.sort_by_key(|(d, _)| *d);

        let mut readers = self.open_pack_cache();
        let mut inputs = Vec::with_capacity(to_repack.len());
        let mut keys = Vec::with_capacity(to_repack.len());
        let mut new_locs = Vec::with_capacity(to_repack.len());
        for (digest, loc) in &to_repack {
            // Reconstruct standalone bytes (resolves any PVDL deltas safely!).
            let full_bytes = if delta::parse_delta_path(&loc.pack_path).is_some() {
                let blob = readers.read_entry_unverified(&loc.pack_id, &loc.pack_path, "compact")?;
                let hdr = delta::parse_delta_header(&blob)
                    .map_err(|e| VaultError::ChecksumMismatch(format!("compact delta: {e}")))?;
                readers.read_chunk(&chunk_index, digest, hdr.target_len, "compact")?
            } else {
                readers.read_entry(&loc.pack_id, &loc.pack_path, loc.raw_len, digest, "compact")?
            };
            let entry_path = format!("chunks/{}", hex_sha256(digest));
            let raw_len = full_bytes.len() as u64;
            keys.push((entry_path.clone(), *digest));
            new_locs.push((*digest, entry_path.clone(), raw_len));
            inputs.push(InputMemFile {
                path: entry_path,
                bytes: full_bytes,
                mode: 0o644,
                mtime: 0,
            });
        }

        let compact_codec = match self.config.pack_codec {
            PackCodec::LegacyPzm => PackCodec::V7Auto,
            other => other,
        };
        let raw_pack_bytes = v7_pack::encode_pack(&inputs, compact_codec)?;
        {
            let r = V7PackReader::from_bytes(&raw_pack_bytes)?;
            r.verify_all_hashes()?;
        }
        let (level, _) = compact_codec.v7_level_and_flags().unwrap_or((3, 0));
        let new_pack_id = compute_pack_id_v7(&None, &keys, level);
        let pack_bytes = match &self.config.encryption_key {
            Some(key) => crypto::seal(key, &crypto::pack_aad(&new_pack_id), &raw_pack_bytes)?,
            None => raw_pack_bytes,
        };
        let new_pack_dest = self.pack_path(&new_pack_id);
        let tmp = write_temp_sibling(&new_pack_dest, &pack_bytes, "compact")?;
        publish_temp(&tmp, &new_pack_dest)?;

        // Update chunk index atomically to point repacked chunks at `new_pack_id`.
        let mut updated_idx = chunk_index.clone();
        updated_idx.prune_packs(&mixed_set);
        for (digest, entry_path, raw_len) in new_locs {
            updated_idx.insert_if_absent(
                digest,
                ChunkLoc {
                    pack_id: new_pack_id.clone(),
                    pack_path: entry_path,
                    raw_len,
                },
            );
        }
        save_index(&self.root, &updated_idx)?;
        chunk_index = updated_idx;
        let _ = chunk_index;

        let raw_empty_stub = v7_pack::encode_pack(&[], compact_codec)?;
        let mut packs_removed = 0usize;
        let mut packs_stubbed = 0usize;
        let mut bytes_after = pack_bytes.len() as u64;
        let mut sorted_mixed: Vec<String> = mixed_set.into_iter().collect();
        sorted_mixed.sort();
        for old_pid in sorted_mixed {
            if old_pid == new_pack_id {
                continue;
            }
            let p = self.pack_path(&old_pid);
            if own_packs.contains(&old_pid) {
                let stub = match &self.config.encryption_key {
                    Some(key) => crypto::seal(key, &crypto::pack_aad(&old_pid), &raw_empty_stub)?,
                    None => raw_empty_stub.clone(),
                };
                write_atomic(&p, &stub, "stub")?;
                packs_stubbed += 1;
                bytes_after = bytes_after.saturating_add(stub.len() as u64);
            } else {
                let _ = fs::remove_file(&p);
                packs_removed += 1;
            }
        }
        sync_dir(&self.packs_dir());

        // Verify every retained snapshot after compaction!
        for sid_str in &retained_ids {
            self.verify_snapshot(&SnapshotId(sid_str.clone()))?;
        }

        Ok(CompactReport {
            mixed_packs: packs_removed + packs_stubbed,
            packs_removed,
            packs_stubbed,
            chunks_repacked: to_repack.len(),
            unreachable_chunks_reclaimed: unreachable,
            new_pack_id: Some(new_pack_id),
            bytes_before,
            bytes_after,
        })
    }

    /// Move orphaned packs/manifests/temp files into `quarantine_dir`
    /// (preserving vault-relative paths) instead of deleting them silently,
    /// and prune quarantined packs from the index.
    pub fn cleanup_orphans_to_quarantine(&self, quarantine_dir: &Path) -> Result<GcReport> {
        let report = self.gc_dry_run()?;
        for p in report
            .orphan_packs
            .iter()
            .chain(&report.orphan_manifests)
            .chain(&report.orphan_temps)
        {
            let rel = p.strip_prefix(&self.root).unwrap_or(p);
            let dst = quarantine_dir.join(rel);
            move_file_preserving(p, &dst)?;
        }
        self.prune_index_for_removed_packs(&report.orphan_packs)?;
        sync_dir(&self.packs_dir());
        sync_dir(&self.manifests_dir());
        sync_dir(&self.root.join(index::INDEX_REL_DIR));
        sync_dir(&self.root);
        sync_dir(quarantine_dir);
        Ok(report)
    }

    // -----------------------------------------------------------------------
    // VaultStats
    // -----------------------------------------------------------------------

    /// Compute explicit logical, physical, chunk-reuse, and peel statistics.
    pub fn stats(&self) -> Result<VaultStats> {
        let chain = self.chain_newest_first()?;
        let pack_bytes = dir_files_bytes(&self.packs_dir());
        let manifest_bytes = dir_files_bytes(&self.manifests_dir());
        let index_bytes = index_file_size(&self.root);
        let sim_index_bytes = similarity::sim_index_size(&self.root);
        let stat_cache_bytes = stat_cache::stat_cache_total_bytes(&self.root);
        let wal_bytes = metadata_v3::commit_wal_size(&self.root);
        let pins_bytes = pins_file_size(&self.root);
        let keymeta_bytes = fs::metadata(self.root.join("vault.keymeta"))
            .map(|m| m.len())
            .unwrap_or(0);
        let head_bytes = fs::metadata(self.root.join("HEAD"))
            .map(|m| m.len())
            .unwrap_or(0);
        let physical_bytes = pack_bytes
            .saturating_add(manifest_bytes)
            .saturating_add(index_bytes)
            .saturating_add(sim_index_bytes)
            .saturating_add(stat_cache_bytes)
            .saturating_add(wal_bytes)
            .saturating_add(pins_bytes)
            .saturating_add(keymeta_bytes)
            .saturating_add(head_bytes);

        let mut total_logical_bytes = 0u64;
        let mut latest_logical_bytes = 0u64;
        let mut unique_chunks_set: HashSet<[u8; 32]> = HashSet::new();
        let mut reused_chunks = 0usize;
        let mut latest_reused_chunks = 0usize;
        let mut peeled_files = 0usize;
        let mut raw_chunked_files = 0usize;
        let mut total_peeled_files = 0usize;
        let mut total_raw_chunked_files = 0usize;
        let mut incremental_bytes_added = 0u64;

        for (idx, (_id, pm, _)) in chain.iter().enumerate() {
            let is_latest = idx == 0;
            if is_latest {
                incremental_bytes_added = fs::metadata(self.pack_path(pm.pack_id()))
                    .map(|m| m.len())
                    .unwrap_or(0);
            }
            match pm {
                ParsedManifest::V1(m) => {
                    let lbytes: u64 = m.entries.iter().map(|e| e.size).sum();
                    total_logical_bytes = total_logical_bytes.saturating_add(lbytes);
                    total_raw_chunked_files += m.entries.len();
                    let reused_here = m.entries.len().saturating_sub(m.packed_files);
                    reused_chunks += reused_here;
                    for e in &m.entries {
                        if let Ok(d) = manifest::decode_hex64(&e.sha256) {
                            unique_chunks_set.insert(d);
                        }
                    }
                    if is_latest {
                        latest_logical_bytes = lbytes;
                        latest_reused_chunks = reused_here;
                        raw_chunked_files = m.entries.len();
                    }
                }
                ParsedManifest::V2(m) => {
                    let lbytes: u64 = m.entries.iter().map(|e| e.size).sum();
                    total_logical_bytes = total_logical_bytes.saturating_add(lbytes);
                    reused_chunks += m.reused_chunks;
                    total_peeled_files += m.peeled_files;
                    total_raw_chunked_files += m.raw_files;
                    for e in &m.entries {
                        if let FileRepr::Peeled { recipe } = &e.repr {
                            unique_chunks_set.insert(recipe.sha256);
                        }
                        for c in &e.chunks {
                            unique_chunks_set.insert(c.sha256);
                        }
                    }
                    if is_latest {
                        latest_logical_bytes = lbytes;
                        latest_reused_chunks = m.reused_chunks;
                        peeled_files = m.peeled_files;
                        raw_chunked_files = m.raw_files;
                    }
                }
            }
        }

        // Include unique chunks currently indexed if no snapshots exist? No,
        // `unique_chunks` reports distinct chunks referenced by retained snapshots.
        Ok(VaultStats {
            snapshot_count: chain.len(),
            total_logical_bytes,
            latest_logical_bytes,
            pack_bytes,
            manifest_bytes,
            index_bytes,
            sim_index_bytes,
            stat_cache_bytes,
            wal_bytes,
            pins_bytes,
            physical_bytes,
            unique_chunks: unique_chunks_set.len(),
            reused_chunks,
            latest_reused_chunks,
            peeled_files,
            raw_chunked_files,
            total_peeled_files,
            total_raw_chunked_files,
            incremental_bytes_added,
        })
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use manifest::{
        escape_bytes, parse_manifest_v1, parse_manifest_v2, serialize_manifest_v1, unescape,
        unescape_to_string,
    };

    #[test]
    fn escape_roundtrips_special_paths() {
        for s in [
            "plain.txt",
            "dir/with space.txt",
            "percent%sign",
            "new\nline",
            "unicodé.txt",
            "tab\tname",
        ] {
            let esc = escape_bytes(s.as_bytes());
            assert!(!esc.contains(' ') && !esc.contains('\n') && !esc.contains('\t'));
            assert_eq!(unescape_to_string(&esc).unwrap(), s);
        }
    }

    #[test]
    fn unsafe_paths_rejected() {
        for p in [
            "",
            "/abs/path",
            "../up",
            "a/../../b",
            "./dot",
            "a/./b",
            "back\\slash",
        ] {
            assert!(safe_rel_path(p).is_err(), "expected rejection: {p:?}");
        }
        for p in ["file.txt", "a/b/c.rs"] {
            assert!(safe_rel_path(p).is_ok());
        }
    }

    #[test]
    fn manifest_v1_and_v2_roundtrip_and_id_recompute() {
        let m1 = Manifest {
            parent: None,
            label: "v1 test".to_string(),
            pack_id: "a".repeat(64),
            packed_files: 1,
            entries: vec![ManifestEntry {
                path: "dir/with space.txt".to_string(),
                sha256: "b".repeat(64),
                mode: 0o755,
                size: 42,
                mtime: 1700000000,
                pack_id: "a".repeat(64),
                pack_path: "old name.txt".to_string(),
            }],
        };
        let bytes1 = serialize_manifest_v1(&m1);
        assert_eq!(parse_manifest_v1(&bytes1).unwrap(), m1);
        assert_eq!(
            compute_snapshot_id(&None, &bytes1),
            compute_snapshot_id(&None, &bytes1)
        );

        let m2 = ManifestV2 {
            parent: None,
            label: "v2 test".to_string(),
            pack_id: "a".repeat(64),
            cdc_config: CdcConfig::default(),
            peeling_enabled: true,
            packed_chunks: 1,
            unique_chunks: 2,
            reused_chunks: 1,
            peeled_files: 1,
            raw_files: 1,
            entries: vec![
                ManifestV2Entry {
                    path: "a.bin".to_string(),
                    sha256: "b".repeat(64),
                    mode: 0o644,
                    size: 100,
                    mtime: 1700000000,
                    repr: FileRepr::Raw,
                    pack_id: "a".repeat(64),
                    pack_path: "a.bin".to_string(),
                    chunks: vec![ChunkRef {
                        sha256: [1u8; 32],
                        len: 100,
                    }],
                },
                ManifestV2Entry {
                    path: "b.zip".to_string(),
                    sha256: "c".repeat(64),
                    mode: 0o644,
                    size: 500,
                    mtime: 1700000001,
                    repr: FileRepr::Peeled {
                        recipe: ChunkRef {
                            sha256: [2u8; 32],
                            len: 32,
                        },
                    },
                    pack_id: "a".repeat(64),
                    pack_path: "chunks/aaa".to_string(),
                    chunks: vec![ChunkRef {
                        sha256: [3u8; 32],
                        len: 700,
                    }],
                },
            ],
        };
        let bytes2 = serialize_manifest_v2(&m2);
        assert_eq!(parse_manifest_v2(&bytes2).unwrap(), m2);
    }

    #[test]
    fn truncated_escape_rejected() {
        assert!(unescape("%2").is_err());
        assert!(unescape("%zz").is_err());
        assert!(unescape("%").is_err());
    }

    #[test]
    fn read_verified_detects_mutation_since_scan() {
        let dir =
            std::env::temp_dir().join(format!("prism-vault-unit-{}-mutate", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let content_a = b"scanned-version-aaaa".to_vec();
        let content_b = b"mutated-version-bbbb".to_vec();
        assert_eq!(content_a.len(), content_b.len());
        fs::write(dir.join("f.bin"), &content_b).unwrap();
        let scanned = ScannedFile {
            rel_path: "f.bin".to_string(),
            ext: "bin".to_string(),
            digest: sha256(&content_a),
            mode: 0o644,
            size: content_a.len() as u64,
            mtime: 0,
            stat: FileStatKey {
                mtime_sec: 0,
                mtime_nsec: 0,
                ctime_sec: 0,
                ctime_nsec: 0,
                size: content_a.len() as u64,
                ino: 0,
                dev: 0,
                mode: 0o644,
            },
            stat_cache_hit: false,
        };
        let err = read_verified_file(&dir, &scanned).unwrap_err();
        assert!(matches!(err, VaultError::ChecksumMismatch(_)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_with_traversal_entry_is_rejected_at_parse() {
        for evil in ["../evil.txt", "/abs/evil.txt", "a/../../evil.txt"] {
            let m = Manifest {
                parent: None,
                label: "evil".to_string(),
                pack_id: "a".repeat(64),
                packed_files: 0,
                entries: vec![ManifestEntry {
                    path: evil.to_string(),
                    sha256: "b".repeat(64),
                    mode: 0o644,
                    size: 1,
                    mtime: 0,
                    pack_id: "a".repeat(64),
                    pack_path: "ok.txt".to_string(),
                }],
            };
            assert!(parse_manifest_v1(&serialize_manifest_v1(&m)).is_err());
        }
        let m2 = ManifestV2 {
            parent: None,
            label: "evil".to_string(),
            pack_id: "a".repeat(64),
            cdc_config: CdcConfig::default(),
            peeling_enabled: true,
            packed_chunks: 0,
            unique_chunks: 1,
            reused_chunks: 1,
            peeled_files: 0,
            raw_files: 1,
            entries: vec![ManifestV2Entry {
                path: "../evil.txt".to_string(),
                sha256: "b".repeat(64),
                mode: 0o644,
                size: 1,
                mtime: 0,
                repr: FileRepr::Raw,
                pack_id: "a".repeat(64),
                pack_path: "ok.txt".to_string(),
                chunks: vec![ChunkRef {
                    sha256: [1u8; 32],
                    len: 1,
                }],
            }],
        };
        assert!(parse_manifest_v2(&serialize_manifest_v2(&m2)).is_err());
    }

    #[test]
    fn chunk_index_binary_roundtrip_and_corruption_detected() {
        let mut idx = ChunkIndex::default();
        idx.insert_if_absent(
            [0x11u8; 32],
            ChunkLoc {
                pack_id: "a".repeat(64),
                pack_path: "chunks/11".to_string(),
                raw_len: 1234,
            },
        );
        idx.insert_if_absent(
            [0x22u8; 32],
            ChunkLoc {
                pack_id: "b".repeat(64),
                pack_path: "src/main.rs".to_string(),
                raw_len: 5678,
            },
        );
        let mut encoded = idx.encode().unwrap();
        let decoded = ChunkIndex::decode(&encoded).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded.get(&[0x22u8; 32]).unwrap().raw_len, 5678);

        // Flip one byte in the middle -> CRC/SHA rejection.
        let mid = encoded.len() / 2;
        encoded[mid] ^= 0xFF;
        assert!(matches!(
            ChunkIndex::decode(&encoded),
            Err(VaultError::CorruptIndex(_))
        ));
    }
}
