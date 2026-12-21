#![forbid(unsafe_code)]

//! Deduplicated multi-revision **Prism Vault Search** (`PVSI\x01`).
//!
//! Stores a rebuildable, CRC32C- and SHA-256-protected search index alongside
//! a [`prism_vault::Vault`] under `<vault_root>/.prism/search/`:
//! - `index.pvsi` — compacted `PVSI\x01\0\0\0` binary index:
//!   - Deduplicated `ChunkRecord` table (each unique `chunk_sha256` indexed ONCE
//!     across every revision in Vault history).
//!   - Deduplicated `FileVersion` table (unchanged files across commits share a
//!     single `file_ver_id`).
//!   - Delta-encoded snapshot manifest diffs (`added_ver_ids` / `removed_ver_ids`).
//!   - Unique adjacent-chunk boundary seams (`(prev_chunk_id, next_chunk_id)` ->
//!     the two straddling folded trigrams `(L-2,L-1,L)` and `(L-1,L,L+1)`),
//!     guaranteeing 100% recall for any pattern of length >= 3 crossing a FastCDC
//!     chunk boundary.
//!   - Delta+varint-encoded folded-trigram posting lists for chunks and seams.
//! - `index.wal` — append-only `PVSL\x01\0\0\0` CRC32C-framed incremental WAL.
//!   A small 1-file edit appends only the new chunk(s) and snapshot delta
//!   (`O(changed chunks)`), reusing 100% of unchanged chunk indexes across
//!   versions. Torn tail records are detected by CRC32C and truncated safely on
//!   recovery, then missing commits are replayed from Vault `HEAD`.
//!
//! Every accessed chunk is SHA-256-verified against its content hash, and every
//! `PVSI`/`PVSL` region is verified with Castagnoli CRC32C.
//!
//! Note on `UnifiedFmIndex` mode: the index format reserves per-chunk FM-index
//! sidecar descriptors (`fm_offset`, `fm_len`, `fm_crc32c`) for `.prism/search/fm_chunks.psfs`
//! so `count()` and local LF-walk snippet extraction can delegate directly to
//! [`crate::fm_index`] once wired.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::fm_index::{FmIndex, FmIndexOptions};
use prism_lzx::v7::crc32c;
use prism_vault::cdc::fastcdc_ranges;
use prism_vault::crypto::{self, VaultKey};
use prism_vault::{FileRepr, ManifestV2, ManifestV2Entry, SnapshotId, Vault};

pub const PVSI_MAGIC: &[u8; 8] = b"PVSI\x01\0\0\0";
pub const PVSL_MAGIC: &[u8; 8] = b"PVSL\x01\0\0\0";
/// Encrypted `PVAE`-wrapped WAL record framing (`[PVSE_MAGIC][len:u32 LE][PVAE...]`).
pub const PVSE_MAGIC: &[u8; 8] = b"PVSE\x01\0\0\0";
const PVAE_MAGIC: &[u8; 8] = b"PVAE\x01\0\0\0";
const PVSI_FLAG_COMPRESSED_BODY: u16 = 1 << 0;
const MAX_PVSI_BODY_BYTES: usize = 256 * 1024 * 1024;

fn is_pvae(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == PVAE_MAGIC
}

fn pvsl_aad(seq: u64) -> [u8; 18] {
    let mut aad = [0u8; 18];
    aad[..10].copy_from_slice(b"PS-VSL-V1\0");
    aad[10..18].copy_from_slice(&seq.to_le_bytes());
    aad
}

fn psfm_aad(chunk_sha: &[u8; 32]) -> [u8; 41] {
    let mut aad = [0u8; 41];
    aad[..9].copy_from_slice(b"PS-FM-V1\0");
    aad[9..41].copy_from_slice(chunk_sha);
    aad
}

pub const SEARCH_REL_DIR: &str = ".prism/search";
pub const INDEX_FILE_NAME: &str = "index.pvsi";
pub const WAL_FILE_NAME: &str = "index.wal";
pub const FM_STORE_FILE_NAME: &str = "fm_chunks.psfs";

const CHUNK_FLAG_BINARY: u8 = 1 << 0;
const CHUNK_FLAG_HAS_FM: u8 = 1 << 1;
const CHUNK_FLAG_UNINDEXED: u8 = 1 << 2;

/// Single chunks with more distinct folded trigrams than this are marked
/// `CHUNK_FLAG_UNINDEXED` and scanned directly on demand to preserve 100%
/// exact-match recall without bloating the index on high-entropy blobs.
const MAX_UNIQUE_TRIGRAMS_PER_CHUNK: usize = 32_768;

/// Compact `index.wal` into a fresh `index.pvsi` once either threshold is met.
const WAL_COMPACT_BYTES: u64 = 256 * 1024;
const WAL_COMPACT_RECORDS: usize = 64;

/// Maximum WAL record payload (bounds allocation on hostile/corrupt files).
const MAX_WAL_RECORD_BYTES: u32 = 32 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Public error & configuration types
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum VaultSearchError {
    Io(std::io::Error),
    Vault(String),
    CorruptIndex(String),
    Integrity(String),
    KeyError(String),
    InvalidQuery(String),
}

impl std::fmt::Display for VaultSearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VaultSearchError::Io(e) => write!(f, "io error: {e}"),
            VaultSearchError::Vault(s) => write!(f, "vault error: {s}"),
            VaultSearchError::CorruptIndex(s) => write!(f, "corrupt vault search index: {s}"),
            VaultSearchError::Integrity(s) => write!(f, "integrity failure: {s}"),
            VaultSearchError::KeyError(s) => write!(f, "encryption key error: {s}"),
            VaultSearchError::InvalidQuery(s) => write!(f, "invalid query: {s}"),
        }
    }
}

impl std::error::Error for VaultSearchError {}

impl From<std::io::Error> for VaultSearchError {
    fn from(e: std::io::Error) -> Self {
        VaultSearchError::Io(e)
    }
}

impl From<prism_vault::VaultError> for VaultSearchError {
    fn from(e: prism_vault::VaultError) -> Self {
        VaultSearchError::Vault(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, VaultSearchError>;

/// Operating mode for the deduplicated chunk search index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VaultSearchMode {
    /// Compact deduplicated trigram postings + seam postings (`PVSI\x01`).
    /// Decompresses ONLY matching chunks from Vault packs (SHA-256 verified).
    #[default]
    SidecarTrigram,
    /// Reserves per-chunk `PSFM\x01` sidecar blobs inside `.prism/search/fm_chunks.psfs`
    /// alongside the deduplicated postings for zero-pack-decompression queries.
    UnifiedFmIndex,
}

/// Durability policy for the derived, rebuildable search WAL (`index.wal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchDurability {
    /// Flush to OS page cache without `F_FULLFSYNC`. Safe because `index.wal` is
    /// strictly a derived, CRC32C-verified index rebuilt automatically from
    /// Vault `HEAD` after power loss or torn tail writes.
    #[default]
    Buffered,
    /// Invoke `File::sync_data()` (`fdatasync` on Linux, `F_FULLFSYNC` on macOS).
    SyncData,
    /// Invoke `File::sync_all()` + parent directory sync.
    FullFsync,
}

#[derive(Debug, Clone)]
pub struct VaultSearchConfig {
    pub mode: VaultSearchMode,
    pub durability: SearchDurability,
    pub compact_wal_bytes: u64,
    pub compact_wal_records: usize,
}

impl Default for VaultSearchConfig {
    fn default() -> Self {
        Self {
            mode: VaultSearchMode::SidecarTrigram,
            durability: SearchDurability::Buffered,
            compact_wal_bytes: WAL_COMPACT_BYTES,
            compact_wal_records: WAL_COMPACT_RECORDS,
        }
    }
}

/// Query pattern executed across Vault history.
#[derive(Debug, Clone)]
pub enum VaultQuery {
    /// Exact byte/substring or phrase match.
    Exact(String),
    /// Glob-style wildcard (`*` matches 0+ bytes, `?` matches 1 byte).
    Wildcard(String),
    /// Regular expression executed by a pure-Rust Thompson NFA engine.
    Regex(String),
}

/// Filters and output shape for Vault Search queries.
#[derive(Debug, Clone)]
pub struct SearchFilter {
    /// Restrict to a single snapshot ID (otherwise searches all revisions).
    pub snapshot_id: Option<SnapshotId>,
    /// Inclusive lower/upper snapshot sequence bounds.
    pub min_seq: Option<u64>,
    pub max_seq: Option<u64>,
    /// Relative path prefix filter (e.g. `"crates/"`).
    pub path_prefix: Option<String>,
    /// Optional filename/path glob (supports `*` and `?`).
    pub path_glob: Option<String>,
    /// Inclusive file `mtime` range filter.
    pub min_mtime: Option<u64>,
    pub max_mtime: Option<u64>,
    /// ASCII case-insensitive matching.
    pub case_insensitive: bool,
    /// Maximum hits returned (`None` = unlimited).
    pub limit: Option<usize>,
    /// Extra context bytes around each match inside the snippet.
    pub context_bytes: usize,
    /// Include Vault-peeled container files (`FileRepr::Peeled`) for 100% recall.
    pub include_peeled: bool,
    /// When true, emit at most one hit per unique `(path, line, match_bytes)`
    /// across revisions (keeping the earliest matching revision in range).
    pub dedupe_identical_versions: bool,
}

impl Default for SearchFilter {
    fn default() -> Self {
        Self {
            snapshot_id: None,
            min_seq: None,
            max_seq: None,
            path_prefix: None,
            path_glob: None,
            min_mtime: None,
            max_mtime: None,
            case_insensitive: false,
            limit: None,
            context_bytes: 48,
            include_peeled: true,
            dedupe_identical_versions: false,
        }
    }
}

/// Exact citation hit inside a committed Vault snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultSearchHit {
    pub snapshot_id: SnapshotId,
    pub seq: u64,
    pub label: String,
    pub path: String,
    pub line: usize,
    pub column: usize,
    pub byte_offset: u64,
    pub match_len: usize,
    pub snippet: String,
    pub chunk_sha256: [u8; 32],
}

/// Honest per-query I/O, decompression, and integrity verification counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VaultSearchStats {
    pub index_bytes_read: u64,
    pub pack_bytes_read: u64,
    pub bytes_decompressed: u64,
    pub logical_bytes_in_scope: u64,
    pub candidate_chunks: usize,
    pub candidate_seams: usize,
    pub chunks_decompressed: usize,
    pub chunks_verified: usize,
    pub peeled_files_scanned: usize,
    pub crc_checks_passed: usize,
    pub used_full_chunk_fallback: bool,
}

impl VaultSearchStats {
    pub fn total_bytes_read(&self) -> u64 {
        self.index_bytes_read.saturating_add(self.pack_bytes_read)
    }
}

/// Result of a Vault Search query.
#[derive(Debug, Clone)]
pub struct VaultSearchResult {
    pub hits: Vec<VaultSearchHit>,
    pub total_matches: usize,
    pub stats: VaultSearchStats,
}

/// Summary of an incremental or full sync against Vault `HEAD`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncStats {
    pub full_rebuild: bool,
    pub snapshots_added: usize,
    pub chunks_reused: usize,
    pub chunks_newly_indexed: usize,
    pub seams_newly_indexed: usize,
    pub file_versions_added: usize,
    pub wal_records_truncated: usize,
    pub compacted: bool,
    pub index_bytes_on_disk: u64,
    pub wal_bytes_on_disk: u64,
}

/// Complete on-disk storage breakdown of `.prism/search/`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SearchStorageStats {
    pub index_bytes: u64,
    pub wal_bytes: u64,
    pub fm_store_bytes: u64,
    pub total_bytes: u64,
    pub unique_chunks: usize,
    pub unindexed_high_entropy_chunks: usize,
    pub unique_file_versions: usize,
    pub unique_seams: usize,
    pub snapshots_indexed: usize,
    pub trigram_buckets: usize,
    pub total_chunk_postings: usize,
    pub total_seam_postings: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryChangeKind {
    Added,
    Modified,
    Removed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryCitation {
    pub line: usize,
    pub byte_offset: u64,
    pub snippet: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolHistoryEvent {
    pub snapshot_id: SnapshotId,
    pub seq: u64,
    pub label: String,
    pub path: String,
    pub change: HistoryChangeKind,
    pub prev_count: usize,
    pub new_count: usize,
    pub citations: Vec<HistoryCitation>,
}

#[derive(Debug, Clone)]
pub struct SymbolHistoryResult {
    pub events: Vec<SymbolHistoryEvent>,
    pub stats: VaultSearchStats,
}

// ---------------------------------------------------------------------------
// Internal content-addressed structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ChunkRecord {
    sha256: [u8; 32],
    /// Pack id introducing this chunk (all zeros if unknown).
    pack_id: [u8; 32],
    raw_len: u64,
    line_count: u32,
    flags: u8,
    /// First representative `(file_ver_id, chunk_index_in_file)` for Vault access.
    rep_ver_id: u32,
    rep_chunk_idx: u32,
    /// Reserved for `PSFM\x01` sidecar blob location.
    fm_offset: u64,
    fm_len: u32,
    fm_crc32c: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkRefPos {
    chunk_id: u32,
    start_offset: u64,
    start_line: u32, // 0-based count of '\n' strictly before this chunk
}

#[derive(Debug, Clone)]
struct FileVersion {
    path: String,
    file_sha256: [u8; 32],
    size: u64,
    mtime: u64,
    is_peeled: bool,
    refs: Vec<ChunkRefPos>,
}

#[derive(Debug, Clone)]
struct SnapshotRecord {
    id: [u8; 32],
    parent_idx: Option<u32>,
    seq: u64,
    max_mtime: u64,
    label: String,
    removed_ver_ids: Vec<u32>,
    added_ver_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
struct SeamRecord {
    prev_chunk_id: u32,
    next_chunk_id: u32,
    /// Folded trigrams at offsets `(L-2, L-1, L)` and `(L-1, L, L+1)`.
    grams: [Option<u32>; 2],
    /// First representative `(file_ver_id, prev_chunk_idx)` containing this seam.
    rep_ver_id: u32,
    rep_prev_idx: u32,
}

/// Persisted incremental WAL delta for one committed snapshot.
struct WalDeltaRecord {
    snapshot: SnapshotRecord,
    new_chunks: Vec<(u32, ChunkRecord)>,
    new_file_versions: Vec<(u32, FileVersion)>,
    new_seams: Vec<(u32, SeamRecord)>,
    chunk_trigrams: Vec<(u32, Vec<u32>)>,
    seam_trigrams: Vec<(u32, Vec<u32>)>,
}

/// Deduplicated multi-revision Vault Search index.
pub struct VaultSearchIndex {
    root: PathBuf,
    config: VaultSearchConfig,
    /// Optional ChaCha20-Poly1305 key inherited from `vault.config().encryption_key`.
    /// When `Some`, `index.pvsi`, `index.wal`, and `fm_chunks.psfs` are 100% AEAD sealed.
    encryption_key: Option<VaultKey>,
    indexed_head: Option<[u8; 32]>,
    chunks: Vec<ChunkRecord>,
    chunk_id_by_sha: HashMap<[u8; 32], u32>,
    file_versions: Vec<FileVersion>,
    ver_id_by_key: HashMap<(String, [u8; 32], u64, bool), u32>,
    snapshots: Vec<SnapshotRecord>,
    snap_idx_by_id: HashMap<[u8; 32], usize>,
    seams: Vec<SeamRecord>,
    seam_id_by_pair: HashMap<(u32, u32), u32>,
    chunk_postings: BTreeMap<u32, Vec<u32>>,
    seam_postings: BTreeMap<u32, Vec<u32>>,
    /// Derived in-memory inverted maps (rebuilt on open/sync; zero extra disk bytes).
    chunk_to_vers: Vec<Vec<(u32, u32)>>, // chunk_id -> [(ver_id, chunk_idx_in_ver)]
    seam_to_vers: Vec<Vec<(u32, u32)>>,  // seam_id -> [(ver_id, prev_chunk_idx)]
    peeled_ver_ids: BTreeSet<u32>,
    /// Active `file_ver_id`s at `indexed_head`, keyed by path, for O(changed) diffs.
    head_active_by_path: HashMap<String, u32>,
    /// Materialized active `file_ver_id` set per snapshot index (for fast queries).
    snap_active_cache: Vec<Vec<u32>>,
    wal_records_since_compact: usize,
    last_load_bytes_read: u64,
    last_crc_checks: usize,
    last_wal_truncated: usize,
}

// ---------------------------------------------------------------------------
// Core VaultSearchIndex lifecycle
// ---------------------------------------------------------------------------

impl VaultSearchIndex {
    pub fn search_dir(vault: &Vault) -> PathBuf {
        vault.root().join(SEARCH_REL_DIR)
    }

    pub fn index_path(&self) -> PathBuf {
        self.root.join(INDEX_FILE_NAME)
    }

    pub fn wal_path(&self) -> PathBuf {
        self.root.join(WAL_FILE_NAME)
    }

    fn empty(root: PathBuf, config: VaultSearchConfig, encryption_key: Option<VaultKey>) -> Self {
        Self {
            root,
            config,
            encryption_key,
            indexed_head: None,
            chunks: Vec::new(),
            chunk_id_by_sha: HashMap::new(),
            file_versions: Vec::new(),
            ver_id_by_key: HashMap::new(),
            snapshots: Vec::new(),
            snap_idx_by_id: HashMap::new(),
            seams: Vec::new(),
            seam_id_by_pair: HashMap::new(),
            chunk_postings: BTreeMap::new(),
            seam_postings: BTreeMap::new(),
            chunk_to_vers: Vec::new(),
            seam_to_vers: Vec::new(),
            peeled_ver_ids: BTreeSet::new(),
            head_active_by_path: HashMap::new(),
            snap_active_cache: Vec::new(),
            wal_records_since_compact: 0,
            last_load_bytes_read: 0,
            last_crc_checks: 0,
            last_wal_truncated: 0,
        }
    }

    /// Strictly load an existing `PVSI\x01` index + `PVSL\x01` WAL without
    /// rebuilding on corruption (fails loudly if `index.pvsi` is tampered).
    /// Truncates only torn trailing `index.wal` records (since `index.wal` is a
    /// derived write-ahead log anchored to verified Vault snapshots).
    pub fn open_strict(vault: &Vault, config: VaultSearchConfig) -> Result<Self> {
        let dir = Self::search_dir(vault);
        let key = vault.config().encryption_key;
        let idx_path = dir.join(INDEX_FILE_NAME);
        let mut bytes_read = 0u64;
        let mut crc_checks = 0usize;

        let mut idx = if idx_path.exists() {
            let raw = fs::read(&idx_path)?;
            bytes_read += raw.len() as u64;
            let plain = match (is_pvae(&raw), &key) {
                (true, Some(k)) => crypto::open(k, b"PS-VSI-V1\0", &raw)
                    .map_err(|e| VaultSearchError::KeyError(format!("PVSI decrypt failed: {e}")))?,
                (true, None) => {
                    return Err(VaultSearchError::KeyError(
                        "search index is PVAE-encrypted; supply vault encryption_key".into(),
                    ))
                }
                (false, Some(_)) => {
                    return Err(VaultSearchError::KeyError(
                        "plaintext search index found for encrypted vault; rebuild with encryption_key".into(),
                    ))
                }
                (false, None) => raw,
            };
            let decoded = decode_pvsi(&plain, dir.clone(), config.clone(), key.clone())?;
            crc_checks += 1;
            decoded
        } else {
            Self::empty(dir.clone(), config, key.clone())
        };

        let wal_path = dir.join(WAL_FILE_NAME);
        let mut truncated = 0usize;
        if wal_path.exists() {
            let (read_b, checks, trunc_count, recs) = replay_wal(&wal_path, &mut idx, key.as_ref())?;
            bytes_read += read_b;
            crc_checks += checks;
            truncated = trunc_count;
            idx.wal_records_since_compact = recs;
        }
        idx.rebuild_derived_maps();
        idx.last_load_bytes_read = bytes_read;
        idx.last_crc_checks = crc_checks;
        idx.last_wal_truncated = truncated;
        Ok(idx)
    }

    /// Open an existing index (recovering torn WAL tails and rebuilding if
    /// missing or corrupt) and synchronize incrementally with Vault `HEAD`.
    /// Never silently wipes/rebuilds on `KeyError` or `Integrity`.
    pub fn open_or_sync(vault: &Vault, config: VaultSearchConfig) -> Result<(Self, SyncStats)> {
        let dir = Self::search_dir(vault);
        fs::create_dir_all(&dir)?;
        let key = vault.config().encryption_key;
        let mut idx = match Self::open_strict(vault, config.clone()) {
            Ok(i) => i,
            Err(VaultSearchError::CorruptIndex(_)) => Self::empty(dir, config, key),
            Err(e) => return Err(e),
        };
        let stats = idx.sync(vault)?;
        Ok((idx, stats))
    }

    /// Build a fresh index from scratch from Vault `HEAD`, atomically replacing
    /// any previous `index.pvsi` and truncating `index.wal`.
    pub fn rebuild(vault: &Vault, config: VaultSearchConfig) -> Result<(Self, SyncStats)> {
        let dir = Self::search_dir(vault);
        fs::create_dir_all(&dir)?;
        let key = vault.config().encryption_key;
        let mut idx = Self::empty(dir, config, key);
        let stats = idx.full_rebuild_inner(vault)?;
        Ok((idx, stats))
    }

    /// Incrementally update the index to match `vault.head()`.
    /// Inspects ONLY commits added after `indexed_head` and ONLY newly added
    /// `chunk_hash`es (`O(changed chunks)`). Falls back to a full rebuild only
    /// if `indexed_head` is no longer an ancestor of `vault.head()`.
    pub fn sync(&mut self, vault: &Vault) -> Result<SyncStats> {
        self.sync_inner(vault, None)
    }

    /// Low-latency incremental sync variant for callers (`PrismDrive` / save hooks)
    /// that already hold the just-committed file bytes in memory. Still reads the
    /// authoritative committed Vault manifest from `HEAD` and verifies both whole-file
    /// and per-chunk SHA-256 before indexing, avoiding pack reopen/decompression.
    pub fn sync_with_changed_bytes(
        &mut self,
        vault: &Vault,
        changed_files: &[(&str, &[u8])],
    ) -> Result<SyncStats> {
        let mut map = HashMap::with_capacity(changed_files.len());
        for &(rel, bytes) in changed_files {
            map.insert(rel, bytes);
        }
        self.sync_inner(vault, Some(&map))
    }

    fn sync_inner(
        &mut self,
        vault: &Vault,
        hinted_bytes: Option<&HashMap<&str, &[u8]>>,
    ) -> Result<SyncStats> {
        fs::create_dir_all(&self.root)?;
        let head_opt = vault.head()?;
        let Some(head_id) = head_opt else {
            // Empty vault.
            if self.indexed_head.is_some() {
                *self = Self::empty(
                    self.root.clone(),
                    self.config.clone(),
                    self.encryption_key.clone(),
                );
                self.compact()?;
            }
            return Ok(SyncStats {
                wal_records_truncated: self.last_wal_truncated,
                index_bytes_on_disk: file_len(&self.index_path()),
                wal_bytes_on_disk: file_len(&self.wal_path()),
                ..SyncStats::default()
            });
        };
        let head_bytes = decode_hex64(head_id.as_str())?;
        if self.indexed_head == Some(head_bytes) {
            return Ok(SyncStats {
                wal_records_truncated: self.last_wal_truncated,
                index_bytes_on_disk: file_len(&self.index_path()),
                wal_bytes_on_disk: file_len(&self.wal_path()),
                ..SyncStats::default()
            });
        }

        // If we have no base index yet, do a full build.
        if self.indexed_head.is_none() {
            return self.full_rebuild_inner(vault);
        }

        // Walk back from HEAD until we hit `indexed_head` (O(new commits)).
        let target_ancestor = self.indexed_head.unwrap();
        let mut pending: Vec<(SnapshotId, [u8; 32], ManifestV2)> = Vec::new();
        let mut cur_id = Some(head_id);
        let mut seen = HashSet::new();
        let mut connected = false;
        while let Some(sid) = cur_id {
            let sid_bytes = decode_hex64(sid.as_str())?;
            if sid_bytes == target_ancestor {
                connected = true;
                break;
            }
            if !seen.insert(sid_bytes) {
                return Err(VaultSearchError::CorruptIndex("cycle in vault snapshot chain".into()));
            }
            let m = vault.load_manifest_v2(&sid)?;
            cur_id = m.parent.clone();
            pending.push((sid, sid_bytes, m));
        }

        if !connected {
            return self.full_rebuild_inner(vault);
        }

        pending.reverse(); // oldest -> newest
        let mut stats = SyncStats {
            wal_records_truncated: self.last_wal_truncated,
            ..SyncStats::default()
        };
        self.last_wal_truncated = 0;

        for (sid, sid_bytes, manifest) in pending {
            let delta = self.ingest_snapshot(
                vault,
                &sid,
                sid_bytes,
                &manifest,
                hinted_bytes,
                &mut stats,
            )?;
            self.append_wal(&delta)?;
            self.wal_records_since_compact += 1;
            stats.snapshots_added += 1;
        }

        let wal_sz = file_len(&self.wal_path());
        if wal_sz >= self.config.compact_wal_bytes
            || self.wal_records_since_compact >= self.config.compact_wal_records
        {
            self.compact()?;
            stats.compacted = true;
        }
        stats.index_bytes_on_disk = file_len(&self.index_path());
        stats.wal_bytes_on_disk = file_len(&self.wal_path());
        Ok(stats)
    }

    fn full_rebuild_inner(&mut self, vault: &Vault) -> Result<SyncStats> {
        let mut fresh = Self::empty(
            self.root.clone(),
            self.config.clone(),
            vault.config().encryption_key,
        );
        // Reset fm_chunks.psfs on full rebuild so stale plaintext/old-key blobs cannot linger.
        let fm_path = fresh.fm_store_path();
        if fm_path.exists() {
            let _ = fs::remove_file(&fm_path);
        }
        let mut stats = SyncStats {
            full_rebuild: true,
            wal_records_truncated: self.last_wal_truncated,
            ..SyncStats::default()
        };
        self.last_wal_truncated = 0;

        let list = vault.list()?;
        for info in &list {
            let sid_bytes = decode_hex64(info.id.as_str())?;
            let manifest = vault.load_manifest_v2(&info.id)?;
            let _ = fresh.ingest_snapshot(vault, &info.id, sid_bytes, &manifest, None, &mut stats)?;
            stats.snapshots_added += 1;
        }
        fresh.compact()?;
        stats.compacted = true;
        stats.index_bytes_on_disk = file_len(&fresh.index_path());
        stats.wal_bytes_on_disk = file_len(&fresh.wal_path());
        *self = fresh;
        Ok(stats)
    }

    /// Ingest one committed Vault snapshot incrementally, reusing 100% of
    /// already-indexed chunks, file versions, and boundary seams.
    fn ingest_snapshot(
        &mut self,
        vault: &Vault,
        sid: &SnapshotId,
        sid_bytes: [u8; 32],
        manifest: &ManifestV2,
        hinted_bytes: Option<&HashMap<&str, &[u8]>>,
        stats: &mut SyncStats,
    ) -> Result<WalDeltaRecord> {
        let parent_idx = match &manifest.parent {
            Some(pid) => {
                let pb = decode_hex64(pid.as_str())?;
                self.snap_idx_by_id.get(&pb).copied().map(|i| i as u32)
            }
            None => None,
        };
        let seq = parent_idx
            .map(|pi| self.snapshots[pi as usize].seq + 1)
            .unwrap_or(0);
        let snap_pack_id = if manifest.pack_id.is_empty() {
            [0u8; 32]
        } else {
            decode_hex64(&manifest.pack_id).unwrap_or([0u8; 32])
        };

        let mut new_chunks: Vec<(u32, ChunkRecord)> = Vec::new();
        let mut new_file_versions: Vec<(u32, FileVersion)> = Vec::new();
        let mut new_seams: Vec<(u32, SeamRecord)> = Vec::new();
        let mut chunk_trigrams_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut seam_trigrams_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();

        // Keep loaded tail/head bytes only for chunks touched in this snapshot.
        let mut chunk_bytes_cache: HashMap<u32, Vec<u8>> = HashMap::new();
        let mut max_mtime = 0u64;

        // Reuse `head_active_by_path` in place: remove every path seen in the
        // manifest so whatever remains are strictly the deleted paths (zero
        // cloning of unchanged paths!).
        let mut old_active = std::mem::take(&mut self.head_active_by_path);
        let mut next_active: HashMap<String, u32> = HashMap::with_capacity(old_active.len().max(manifest.entries.len()));
        let mut added_ver_ids: Vec<u32> = Vec::new();
        let mut removed_ver_ids: Vec<u32> = Vec::new();

        for entry in &manifest.entries {
            max_mtime = max_mtime.max(entry.mtime);
            let fsha = decode_hex64(&entry.sha256)?;
            let is_peeled = matches!(entry.repr, FileRepr::Peeled { .. });
            let ver_key = (entry.path.clone(), fsha, entry.size, is_peeled);
            let prev_entry = old_active.remove_entry(&entry.path);

            if let Some(&existing_vid) = self.ver_id_by_key.get(&ver_key) {
                if let Some((owned_path, prev_vid)) = prev_entry {
                    if prev_vid == existing_vid {
                        stats.chunks_reused += self.file_versions[existing_vid as usize].refs.len();
                        next_active.insert(owned_path, existing_vid);
                        continue;
                    }
                    removed_ver_ids.push(prev_vid);
                    added_ver_ids.push(existing_vid);
                    stats.chunks_reused += self.file_versions[existing_vid as usize].refs.len();
                    next_active.insert(owned_path, existing_vid);
                    continue;
                }
                added_ver_ids.push(existing_vid);
                stats.chunks_reused += self.file_versions[existing_vid as usize].refs.len();
                next_active.insert(entry.path.clone(), existing_vid);
                continue;
            }

            if let Some((_, prev_vid)) = prev_entry {
                removed_ver_ids.push(prev_vid);
            }

            // New FileVersion: inspect only its chunks.
            let vid = self.file_versions.len() as u32;
            let mut refs: Vec<ChunkRefPos> = Vec::with_capacity(if is_peeled { 0 } else { entry.chunks.len() });

            if !is_peeled {
                let mut cur_off = 0u64;
                let mut cur_line = 0u32;
                let mut prev_cid_and_tail: Option<(u32, Vec<u8>)> = None;

                for (ci, cref) in entry.chunks.iter().enumerate() {
                    let cid = if let Some(&existing_cid) = self.chunk_id_by_sha.get(&cref.sha256) {
                        stats.chunks_reused += 1;
                        existing_cid
                    } else {
                        let lo = cur_off as usize;
                        let hi = lo.saturating_add(cref.len as usize);
                        let bytes = if let Some(hb) = hinted_bytes
                            .and_then(|m| m.get(entry.path.as_str()).copied())
                            .filter(|full| {
                                full.len() as u64 == entry.size
                                    && hi <= full.len()
                                    && sha256(full) == fsha
                            }) {
                            hb[lo..hi].to_vec()
                        } else {
                            vault.read_file_range(sid, &entry.path, cur_off, cref.len)?
                        };
                        verify_chunk_bytes(&bytes, &cref.sha256, cref.len, &entry.path)?;
                        let cid = self.chunks.len() as u32;
                        let line_count = count_newlines(&bytes) as u32;
                        let is_binary = is_probably_binary(&bytes);
                        let (grams, unindexed) = extract_folded_trigrams(&bytes);
                        let mut flags = 0u8;
                        if is_binary {
                            flags |= CHUNK_FLAG_BINARY;
                        }
                        if unindexed {
                            flags |= CHUNK_FLAG_UNINDEXED;
                        }
                        let (fm_offset, fm_len, fm_crc32c) = if self.config.mode
                            == VaultSearchMode::UnifiedFmIndex
                            && !bytes.is_empty()
                        {
                            let (psfm, _) = FmIndex::build(&bytes, FmIndexOptions::default());
                            let stored = match &self.encryption_key {
                                Some(k) => crypto::seal(k, &psfm_aad(&cref.sha256), &psfm)?,
                                None => psfm,
                            };
                            let crc = crc32c(&stored);
                            let (off, len) = self.append_fm_blob(&stored)?;
                            flags |= CHUNK_FLAG_HAS_FM;
                            (off, len, crc)
                        } else {
                            (0, 0, 0)
                        };
                        let rec = ChunkRecord {
                            sha256: cref.sha256,
                            pack_id: snap_pack_id,
                            raw_len: cref.len,
                            line_count,
                            flags,
                            rep_ver_id: vid,
                            rep_chunk_idx: ci as u32,
                            fm_offset,
                            fm_len,
                            fm_crc32c,
                        };
                        self.chunks.push(rec.clone());
                        self.chunk_id_by_sha.insert(cref.sha256, cid);
                        self.chunk_to_vers.push(Vec::new());
                        new_chunks.push((cid, rec));
                        if !unindexed {
                            for &g in &grams {
                                push_unique_sorted(self.chunk_postings.entry(g).or_default(), cid);
                            }
                            chunk_trigrams_map.insert(cid, grams);
                        }
                        chunk_bytes_cache.insert(cid, bytes);
                        stats.chunks_newly_indexed += 1;
                        cid
                    };

                    // Register inverse chunk -> (file_ver, chunk_idx).
                    self.chunk_to_vers[cid as usize].push((vid, ci as u32));

                    // Index adjacent chunk boundary seam ONCE per unique `(prev_cid, cid)`.
                    if let Some((prev_cid, _)) = &prev_cid_and_tail {
                        let pair = (*prev_cid, cid);
                        let seam_id = if let Some(&sid_existing) = self.seam_id_by_pair.get(&pair) {
                            sid_existing
                        } else {
                            // Load tail(prev, 2) and head(cur, 2) strictly on demand.
                            let prev_tail = ensure_chunk_tail(
                                vault,
                                &mut chunk_bytes_cache,
                                *prev_cid,
                                &self.chunks[*prev_cid as usize],
                                &self.file_versions,
                                sid,
                                entry,
                                cur_off,
                            )?;
                            let cur_head = ensure_chunk_head(
                                vault,
                                &mut chunk_bytes_cache,
                                cid,
                                &self.chunks[cid as usize],
                                sid,
                                &entry.path,
                                cur_off,
                            )?;
                            let grams = straddle_trigrams(&prev_tail, &cur_head);
                            let seam_id = self.seams.len() as u32;
                            let srec = SeamRecord {
                                prev_chunk_id: *prev_cid,
                                next_chunk_id: cid,
                                grams,
                                rep_ver_id: vid,
                                rep_prev_idx: (ci - 1) as u32,
                            };
                            self.seams.push(srec.clone());
                            self.seam_id_by_pair.insert(pair, seam_id);
                            self.seam_to_vers.push(Vec::new());
                            new_seams.push((seam_id, srec));
                            let mut sg = Vec::with_capacity(2);
                            for g in grams.into_iter().flatten() {
                                push_unique_sorted(self.seam_postings.entry(g).or_default(), seam_id);
                                sg.push(g);
                            }
                            sg.sort_unstable();
                            sg.dedup();
                            if !sg.is_empty() {
                                seam_trigrams_map.insert(seam_id, sg);
                            }
                            stats.seams_newly_indexed += 1;
                            seam_id
                        };
                        self.seam_to_vers[seam_id as usize].push((vid, (ci - 1) as u32));
                    }

                    prev_cid_and_tail = Some((cid, Vec::new()));
                    refs.push(ChunkRefPos {
                        chunk_id: cid,
                        start_offset: cur_off,
                        start_line: cur_line,
                    });
                    cur_off = cur_off.saturating_add(cref.len);
                    cur_line = cur_line.saturating_add(self.chunks[cid as usize].line_count);
                }
            } else {
                self.peeled_ver_ids.insert(vid);
            }

            let fv = FileVersion {
                path: entry.path.clone(),
                file_sha256: fsha,
                size: entry.size,
                mtime: entry.mtime,
                is_peeled,
                refs,
            };
            self.file_versions.push(fv.clone());
            self.ver_id_by_key.insert(ver_key, vid);
            new_file_versions.push((vid, fv));
            added_ver_ids.push(vid);
            next_active.insert(entry.path.clone(), vid);
            stats.file_versions_added += 1;
        }

        // Any path still remaining in `old_active` disappeared from this manifest.
        removed_ver_ids.extend(old_active.into_values());
        removed_ver_ids.sort_unstable();
        removed_ver_ids.dedup();
        added_ver_ids.sort_unstable();
        added_ver_ids.dedup();

        let snap = SnapshotRecord {
            id: sid_bytes,
            parent_idx,
            seq,
            max_mtime,
            label: manifest.label.clone(),
            removed_ver_ids,
            added_ver_ids,
        };
        let sidx = self.snapshots.len();
        self.snapshots.push(snap.clone());
        self.snap_idx_by_id.insert(sid_bytes, sidx);
        let mut active_vec: Vec<u32> = if let Some(pi) = parent_idx {
            let mut set: BTreeSet<u32> = self.snap_active_cache[pi as usize]
                .iter()
                .copied()
                .collect();
            for &rv in &snap.removed_ver_ids {
                set.remove(&rv);
            }
            for &av in &snap.added_ver_ids {
                set.insert(av);
            }
            set.into_iter().collect()
        } else {
            let mut v: Vec<u32> = next_active.values().copied().collect();
            v.sort_unstable();
            v
        };
        active_vec.shrink_to_fit();
        self.snap_active_cache.push(active_vec);
        self.head_active_by_path = next_active;
        self.indexed_head = Some(sid_bytes);

        let chunk_trigrams: Vec<(u32, Vec<u32>)> = chunk_trigrams_map.into_iter().collect();
        let seam_trigrams: Vec<(u32, Vec<u32>)> = seam_trigrams_map.into_iter().collect();

        Ok(WalDeltaRecord {
            snapshot: snap,
            new_chunks,
            new_file_versions,
            new_seams,
            chunk_trigrams,
            seam_trigrams,
        })
    }

    fn rebuild_derived_maps(&mut self) {
        self.chunk_id_by_sha.clear();
        self.chunk_to_vers = vec![Vec::new(); self.chunks.len()];
        for (cid, c) in self.chunks.iter().enumerate() {
            self.chunk_id_by_sha.insert(c.sha256, cid as u32);
        }

        self.ver_id_by_key.clear();
        self.peeled_ver_ids.clear();
        for (vid, fv) in self.file_versions.iter().enumerate() {
            let v = vid as u32;
            self.ver_id_by_key
                .insert((fv.path.clone(), fv.file_sha256, fv.size, fv.is_peeled), v);
            if fv.is_peeled {
                self.peeled_ver_ids.insert(v);
            }
            for (ci, r) in fv.refs.iter().enumerate() {
                if (r.chunk_id as usize) < self.chunk_to_vers.len() {
                    self.chunk_to_vers[r.chunk_id as usize].push((v, ci as u32));
                }
            }
        }

        self.seam_id_by_pair.clear();
        self.seam_to_vers = vec![Vec::new(); self.seams.len()];
        for (sid, s) in self.seams.iter().enumerate() {
            self.seam_id_by_pair
                .insert((s.prev_chunk_id, s.next_chunk_id), sid as u32);
        }
        for (vid, fv) in self.file_versions.iter().enumerate() {
            let v = vid as u32;
            for ci in 0..fv.refs.len().saturating_sub(1) {
                let pair = (fv.refs[ci].chunk_id, fv.refs[ci + 1].chunk_id);
                if let Some(&sid) = self.seam_id_by_pair.get(&pair) {
                    self.seam_to_vers[sid as usize].push((v, ci as u32));
                }
            }
        }

        self.snap_idx_by_id.clear();
        self.snap_active_cache.clear();
        for (si, snap) in self.snapshots.iter().enumerate() {
            self.snap_idx_by_id.insert(snap.id, si);
            let mut active: BTreeSet<u32> = match snap.parent_idx {
                Some(pi) if (pi as usize) < self.snap_active_cache.len() => {
                    self.snap_active_cache[pi as usize].iter().copied().collect()
                }
                _ => BTreeSet::new(),
            };
            for &rv in &snap.removed_ver_ids {
                active.remove(&rv);
            }
            for &av in &snap.added_ver_ids {
                active.insert(av);
            }
            self.snap_active_cache.push(active.into_iter().collect());
        }

        self.head_active_by_path.clear();
        if let Some(head_id) = self.indexed_head {
            if let Some(&si) = self.snap_idx_by_id.get(&head_id) {
                for &vid in &self.snap_active_cache[si] {
                    let fv = &self.file_versions[vid as usize];
                    self.head_active_by_path.insert(fv.path.clone(), vid);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Persistence: atomic PVSI\x01 compaction + append-only PVSL\x01 WAL
    // -----------------------------------------------------------------------

    /// Atomically persist the full index to `index.pvsi` (CRC32C + SHA-256,
    /// AEAD-sealed with `PVAE` when vault encryption is enabled) and truncate `index.wal`.
    pub fn compact(&mut self) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        let encoded = encode_pvsi(self)?;
        let stored = match &self.encryption_key {
            Some(k) => crypto::seal(k, b"PS-VSI-V1\0", &encoded)?,
            None => encoded,
        };
        let dest = self.index_path();
        write_atomic_durability(&dest, &stored, self.config.durability)?;
        let wal = self.wal_path();
        if wal.exists() {
            let f = OpenOptions::new().write(true).truncate(true).open(&wal)?;
            sync_file_by_mode(&f, self.config.durability)?;
        }
        self.wal_records_since_compact = 0;
        Ok(())
    }

    fn fm_store_path(&self) -> PathBuf {
        self.root.join(FM_STORE_FILE_NAME)
    }

    fn append_fm_blob(&self, blob: &[u8]) -> Result<(u64, u32)> {
        let len = u32::try_from(blob.len())
            .map_err(|_| VaultSearchError::CorruptIndex("PSFM blob exceeds u32".into()))?;
        let mut f = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(self.fm_store_path())?;
        let off = f.seek(SeekFrom::End(0))?;
        f.write_all(blob)?;
        sync_file_by_mode(&f, self.config.durability)?;
        Ok((off, len))
    }

    fn read_fm_chunk(&self, cid: u32, stats: &mut VaultSearchStats) -> Result<FmIndex> {
        let crec = &self.chunks[cid as usize];
        let mut f = File::open(self.fm_store_path())?;
        f.seek(SeekFrom::Start(crec.fm_offset))?;
        let mut buf = vec![0u8; crec.fm_len as usize];
        f.read_exact(&mut buf)?;
        stats.index_bytes_read = stats.index_bytes_read.saturating_add(buf.len() as u64);
        if crc32c(&buf) != crec.fm_crc32c {
            return Err(VaultSearchError::Integrity(format!(
                "PSFM blob CRC32C mismatch for chunk {cid}"
            )));
        }
        stats.crc_checks_passed += 1;
        let plain = match (is_pvae(&buf), &self.encryption_key) {
            (true, Some(k)) => crypto::open(k, &psfm_aad(&crec.sha256), &buf)
                .map_err(|e| VaultSearchError::KeyError(format!("PSFM decrypt failed: {e}")))?,
            (true, None) => {
                return Err(VaultSearchError::KeyError(
                    "PSFM blob is PVAE-encrypted; supply vault encryption_key".into(),
                ))
            }
            (false, Some(_)) => {
                return Err(VaultSearchError::KeyError(
                    "plaintext PSFM blob found for encrypted vault".into(),
                ))
            }
            (false, None) => buf,
        };
        FmIndex::open(&plain)
            .map_err(|e| VaultSearchError::Integrity(format!("PSFM open failed: {e}")))
    }

    fn append_wal_to(&self, f: &mut File, delta: &WalDeltaRecord) -> Result<u64> {
        let payload = encode_wal_delta(delta);
        let frame: Vec<u8> = match &self.encryption_key {
            Some(k) => {
                let aad = pvsl_aad(self.wal_records_since_compact as u64);
                let sealed = crypto::seal(k, &aad, &payload)?;
                let len = u32::try_from(sealed.len())
                    .map_err(|_| VaultSearchError::CorruptIndex("encrypted WAL delta exceeds u32".into()))?;
                let mut buf = Vec::with_capacity(12 + sealed.len());
                buf.extend_from_slice(PVSE_MAGIC);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&sealed);
                buf
            }
            None => {
                let len = u32::try_from(payload.len())
                    .map_err(|_| VaultSearchError::CorruptIndex("WAL delta exceeds u32".into()))?;
                let crc = crc32c(&payload);
                let mut buf = Vec::with_capacity(16 + payload.len());
                buf.extend_from_slice(PVSL_MAGIC);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&payload);
                buf.extend_from_slice(&crc.to_le_bytes());
                buf
            }
        };
        f.write_all(&frame)?;
        sync_file_by_mode(f, self.config.durability)?;
        Ok(frame.len() as u64)
    }

    fn append_wal(&self, delta: &WalDeltaRecord) -> Result<()> {
        let wal_path = self.wal_path();
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&wal_path)?;
        let _ = self.append_wal_to(&mut f, delta)?;
        Ok(())
    }

    /// Return complete on-disk accounting for `.prism/search/`.
    pub fn storage_stats(&self) -> SearchStorageStats {
        let index_bytes = file_len(&self.index_path());
        let wal_bytes = file_len(&self.wal_path());
        let fm_store_bytes = file_len(&self.root.join("fm_chunks.psfs"));
        let unindexed_high_entropy_chunks = self
            .chunks
            .iter()
            .filter(|c| c.flags & CHUNK_FLAG_UNINDEXED != 0)
            .count();
        SearchStorageStats {
            index_bytes,
            wal_bytes,
            fm_store_bytes,
            total_bytes: index_bytes + wal_bytes + fm_store_bytes,
            unique_chunks: self.chunks.len(),
            unindexed_high_entropy_chunks,
            unique_file_versions: self.file_versions.len(),
            unique_seams: self.seams.len(),
            snapshots_indexed: self.snapshots.len(),
            trigram_buckets: self.chunk_postings.len() + self.seam_postings.len(),
            total_chunk_postings: self.chunk_postings.values().map(|v| v.len()).sum(),
            total_seam_postings: self.seam_postings.values().map(|v| v.len()).sum(),
        }
    }

    pub fn indexed_head(&self) -> Option<SnapshotId> {
        self.indexed_head.map(|b| SnapshotId(hex_encode(&b)))
    }

    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }

    // -----------------------------------------------------------------------
    // Multi-revision search (zero restore, SHA-256 verified per chunk!)
    // -----------------------------------------------------------------------

    /// Exact substring occurrence count across all indexed revisions in scope.
    /// In `UnifiedFmIndex` mode (case-sensitive), executes `FmIndex::count`
    /// directly on each candidate chunk's CRC32C-verified `PSFM\x01` blob with
    /// **0 bytes decompressed** for single-chunk matches!
    pub fn count_exact(
        &self,
        vault: &Vault,
        pattern: &str,
        filter: &SearchFilter,
    ) -> Result<(usize, VaultSearchStats)> {
        if pattern.is_empty() {
            return Err(VaultSearchError::InvalidQuery("empty pattern".into()));
        }
        if filter.case_insensitive || self.config.mode != VaultSearchMode::UnifiedFmIndex {
            let res = self.search(vault, &VaultQuery::Exact(pattern.to_string()), filter)?;
            return Ok((res.total_matches, res.stats));
        }

        let compiled = CompiledQuery::compile(&VaultQuery::Exact(pattern.to_string()), false)?;
        let mut stats = VaultSearchStats {
            index_bytes_read: self.last_load_bytes_read,
            crc_checks_passed: self.last_crc_checks,
            ..VaultSearchStats::default()
        };
        let snap_indices = self.select_snapshots(filter)?;
        if snap_indices.is_empty() {
            return Ok((0, stats));
        }
        let mut ver_to_snaps: HashMap<u32, Vec<usize>> = HashMap::new();
        for &si in &snap_indices {
            for &vid in &self.snap_active_cache[si] {
                let fv = &self.file_versions[vid as usize];
                if !path_and_time_match(fv, filter) {
                    continue;
                }
                stats.logical_bytes_in_scope = stats.logical_bytes_in_scope.saturating_add(fv.size);
                ver_to_snaps.entry(vid).or_default().push(si);
            }
        }
        if ver_to_snaps.is_empty() {
            return Ok((0, stats));
        }
        let (cand_chunks, cand_seams, used_fallback) =
            self.candidate_ids(&compiled, &ver_to_snaps);
        stats.candidate_chunks = cand_chunks.len();
        stats.candidate_seams = cand_seams.len();
        stats.used_full_chunk_fallback = used_fallback;

        let mut total = 0usize;
        let mut counted_packs: HashSet<[u8; 32]> = HashSet::new();
        let mut chunk_cache: HashMap<u32, Vec<u8>> = HashMap::new();
        let pat_bytes = pattern.as_bytes();

        for cid in cand_chunks {
            let occs: Vec<(u32, u32)> = self.chunk_to_vers[cid as usize]
                .iter()
                .copied()
                .filter(|(vid, _)| ver_to_snaps.contains_key(vid))
                .collect();
            if occs.is_empty() {
                continue;
            }
            let mult: usize = occs.iter().map(|(vid, _)| ver_to_snaps[vid].len()).sum();
            let crec = &self.chunks[cid as usize];
            if crec.flags & CHUNK_FLAG_HAS_FM != 0 {
                let fm = self.read_fm_chunk(cid, &mut stats)?;
                let (cnt, qstats) = fm.count(pat_bytes).map_err(VaultSearchError::Integrity)?;
                stats.crc_checks_passed += qstats.crc_checks as usize;
                stats.bytes_decompressed = stats
                    .bytes_decompressed
                    .saturating_add(qstats.bytes_decompressed);
                stats.chunks_verified += 1;
                total += cnt * mult;
            } else {
                let bytes = self.load_and_verify_chunk(
                    vault,
                    cid,
                    &occs,
                    &ver_to_snaps,
                    &mut chunk_cache,
                    &mut counted_packs,
                    &mut stats,
                )?;
                total += find_exact_all(&bytes, pat_bytes, false).len() * mult;
            }
        }

        // Check candidate boundary seams (if any). In UnifiedFmIndex mode, extract
        // ONLY the `<= |P|` boundary bytes directly from each chunk's `PSFM\x01`
        // handle instead of decompressing whole Vault chunks!
        let mut fm_cache: HashMap<u32, FmIndex> = HashMap::new();
        for seam_id in cand_seams {
            let seam = &self.seams[seam_id as usize];
            let occs: Vec<(u32, u32)> = self.seam_to_vers[seam_id as usize]
                .iter()
                .copied()
                .filter(|(vid, _)| ver_to_snaps.contains_key(vid))
                .collect();
            if occs.is_empty() {
                continue;
            }
            let prev_rec = &self.chunks[seam.prev_chunk_id as usize];
            let next_rec = &self.chunks[seam.next_chunk_id as usize];
            let win_half = pat_bytes.len();
            let (combined, cut) = if prev_rec.flags & CHUNK_FLAG_HAS_FM != 0
                && next_rec.flags & CHUNK_FLAG_HAS_FM != 0
            {
                if !fm_cache.contains_key(&seam.prev_chunk_id) {
                    let fm = self.read_fm_chunk(seam.prev_chunk_id, &mut stats)?;
                    fm_cache.insert(seam.prev_chunk_id, fm);
                }
                if !fm_cache.contains_key(&seam.next_chunk_id) {
                    let fm = self.read_fm_chunk(seam.next_chunk_id, &mut stats)?;
                    fm_cache.insert(seam.next_chunk_id, fm);
                }
                let pfm = &fm_cache[&seam.prev_chunk_id];
                let nfm = &fm_cache[&seam.next_chunk_id];
                let p_lo = pfm.raw_len().saturating_sub(win_half);
                let n_hi = nfm.raw_len().min(win_half);
                let (ptail, ps1) = pfm
                    .extract_range(p_lo, pfm.raw_len())
                    .map_err(VaultSearchError::Integrity)?;
                let (nhead, ps2) = nfm
                    .extract_range(0, n_hi)
                    .map_err(VaultSearchError::Integrity)?;
                stats.bytes_decompressed = stats
                    .bytes_decompressed
                    .saturating_add(ps1.bytes_decompressed + ps2.bytes_decompressed);
                stats.crc_checks_passed += (ps1.crc_checks + ps2.crc_checks) as usize;
                let cut = ptail.len();
                let mut c = Vec::with_capacity(cut + nhead.len());
                c.extend_from_slice(&ptail);
                c.extend_from_slice(&nhead);
                (c, cut)
            } else {
                let next_occs: Vec<(u32, u32)> = occs.iter().map(|&(v, c)| (v, c + 1)).collect();
                let prev_bytes = self.load_and_verify_chunk(
                    vault,
                    seam.prev_chunk_id,
                    &occs,
                    &ver_to_snaps,
                    &mut chunk_cache,
                    &mut counted_packs,
                    &mut stats,
                )?;
                let next_bytes = self.load_and_verify_chunk(
                    vault,
                    seam.next_chunk_id,
                    &next_occs,
                    &ver_to_snaps,
                    &mut chunk_cache,
                    &mut counted_packs,
                    &mut stats,
                )?;
                let tail_start = prev_bytes.len().saturating_sub(win_half);
                let head_end = next_bytes.len().min(win_half);
                let cut = prev_bytes.len() - tail_start;
                let mut c = Vec::with_capacity(cut + head_end);
                c.extend_from_slice(&prev_bytes[tail_start..]);
                c.extend_from_slice(&next_bytes[..head_end]);
                (c, cut)
            };
            let straddle_cnt = find_exact_all(&combined, pat_bytes, false)
                .into_iter()
                .filter(|&(s, e)| s < cut && e > cut)
                .count();
            if straddle_cnt > 0 {
                let mult: usize = occs.iter().map(|(vid, _)| ver_to_snaps[vid].len()).sum();
                total += straddle_cnt * mult;
            }
        }

        // Scan peeled files in scope.
        if filter.include_peeled {
            for &vid in &self.peeled_ver_ids {
                let Some(snaps) = ver_to_snaps.get(&vid) else {
                    continue;
                };
                let fv = &self.file_versions[vid as usize];
                let rep_sid = SnapshotId(hex_encode(&self.snapshots[snaps[0]].id));
                let full = vault.read_file(&rep_sid, &fv.path)?;
                if sha256(&full) != fv.file_sha256 {
                    return Err(VaultSearchError::Integrity(format!(
                        "peeled file {:?} SHA-256 mismatch",
                        fv.path
                    )));
                }
                stats.peeled_files_scanned += 1;
                stats.bytes_decompressed = stats.bytes_decompressed.saturating_add(full.len() as u64);
                total += find_exact_all(&full, pat_bytes, false).len() * snaps.len();
            }
        }
        Ok((total, stats))
    }

    /// Execute a query across all indexed revisions (or filtered subset)
    /// without restoring any snapshot. Decompresses ONLY candidate matching
    /// chunks (deduplicated across revisions!) and SHA-256-verifies every chunk.
    pub fn search(
        &self,
        vault: &Vault,
        query: &VaultQuery,
        filter: &SearchFilter,
    ) -> Result<VaultSearchResult> {
        let compiled = CompiledQuery::compile(query, filter.case_insensitive)?;
        let mut stats = VaultSearchStats {
            index_bytes_read: self.last_load_bytes_read,
            crc_checks_passed: self.last_crc_checks,
            ..VaultSearchStats::default()
        };

        // 1) Resolve snapshots in scope.
        let snap_indices = self.select_snapshots(filter)?;
        if snap_indices.is_empty() {
            return Ok(VaultSearchResult {
                hits: Vec::new(),
                total_matches: 0,
                stats,
            });
        }

        // 2) Map each active `file_ver_id` passing path/mtime filters to its snapshots.
        let mut ver_to_snaps: HashMap<u32, Vec<usize>> = HashMap::new();
        for &si in &snap_indices {
            for &vid in &self.snap_active_cache[si] {
                let fv = &self.file_versions[vid as usize];
                if !path_and_time_match(fv, filter) {
                    continue;
                }
                stats.logical_bytes_in_scope = stats.logical_bytes_in_scope.saturating_add(fv.size);
                ver_to_snaps.entry(vid).or_default().push(si);
            }
        }
        if ver_to_snaps.is_empty() {
            return Ok(VaultSearchResult {
                hits: Vec::new(),
                total_matches: 0,
                stats,
            });
        }

        // 3) Select candidate single chunks + boundary seams using trigram postings.
        let (cand_chunks, cand_seams, used_fallback) =
            self.candidate_ids(&compiled, &ver_to_snaps);
        stats.candidate_chunks = cand_chunks.len();
        stats.candidate_seams = cand_seams.len();
        stats.used_full_chunk_fallback = used_fallback;

        // Deduplicated pack byte accounting (each pack_id counted once per query).
        let mut counted_packs: HashSet<[u8; 32]> = HashSet::new();
        let mut chunk_cache: HashMap<u32, Vec<u8>> = HashMap::new();

        // Collect raw hits grouped by `(snap_idx, path, byte_offset)` for deterministic order.
        let mut all_hits: Vec<VaultSearchHit> = Vec::new();
        let mut dedupe_seen: HashSet<(String, usize, Vec<u8>)> = HashSet::new();

        // Track `(ver_id, byte_offset)` to avoid double-reporting a match found
        // both inside a chunk and via a seam overlap check.
        let mut reported_ver_pos: HashSet<(u32, u64)> = HashSet::new();

        // 4) Search candidate single chunks (each unique chunk read & verified ONCE!).
        for cid in cand_chunks {
            let occs: Vec<(u32, u32)> = self.chunk_to_vers[cid as usize]
                .iter()
                .copied()
                .filter(|(vid, _)| ver_to_snaps.contains_key(vid))
                .collect();
            if occs.is_empty() {
                continue;
            }
            let bytes = self.load_and_verify_chunk(
                vault,
                cid,
                &occs,
                &ver_to_snaps,
                &mut chunk_cache,
                &mut counted_packs,
                &mut stats,
            )?;
            let matches = compiled.find_all(&bytes);
            if matches.is_empty() {
                continue;
            }
            let line_starts = build_line_starts(&bytes);
            let csha = self.chunks[cid as usize].sha256;
            for (mstart, mend) in matches {
                let (rel_line, col) = line_and_col(&line_starts, mstart);
                let snippet = extract_snippet(&bytes, mstart, mend, filter.context_bytes);
                let mbytes = bytes[mstart..mend].to_vec();
                for &(vid, ci) in &occs {
                    let fv = &self.file_versions[vid as usize];
                    let refpos = &fv.refs[ci as usize];
                    let abs_off = refpos.start_offset + mstart as u64;
                    if !reported_ver_pos.insert((vid, abs_off)) {
                        continue;
                    }
                    let abs_line = refpos.start_line as usize + rel_line;
                    for &si in &ver_to_snaps[&vid] {
                        if filter.dedupe_identical_versions
                            && !dedupe_seen.insert((fv.path.clone(), abs_line, mbytes.clone()))
                        {
                            continue;
                        }
                        let snap = &self.snapshots[si];
                        all_hits.push(VaultSearchHit {
                            snapshot_id: SnapshotId(hex_encode(&snap.id)),
                            seq: snap.seq,
                            label: snap.label.clone(),
                            path: fv.path.clone(),
                            line: abs_line,
                            column: col,
                            byte_offset: abs_off,
                            match_len: mend - mstart,
                            snippet: snippet.clone(),
                            chunk_sha256: csha,
                        });
                    }
                }
            }
        }

        // 5) Check candidate cross-chunk seams (guarantees 100% recall across CDC cuts!).
        for seam_id in cand_seams {
            let seam = &self.seams[seam_id as usize];
            let occs: Vec<(u32, u32)> = self.seam_to_vers[seam_id as usize]
                .iter()
                .copied()
                .filter(|(vid, _)| ver_to_snaps.contains_key(vid))
                .collect();
            if occs.is_empty() {
                continue;
            }
            let prev_occs: Vec<(u32, u32)> = occs.iter().copied().collect();
            let next_occs: Vec<(u32, u32)> = occs.iter().map(|&(v, c)| (v, c + 1)).collect();
            let prev_bytes = self.load_and_verify_chunk(
                vault,
                seam.prev_chunk_id,
                &prev_occs,
                &ver_to_snaps,
                &mut chunk_cache,
                &mut counted_packs,
                &mut stats,
            )?;
            let next_bytes = self.load_and_verify_chunk(
                vault,
                seam.next_chunk_id,
                &next_occs,
                &ver_to_snaps,
                &mut chunk_cache,
                &mut counted_packs,
                &mut stats,
            )?;
            // Determine minimal window straddling the boundary for match search.
            let win_half = compiled
                .max_match_len_hint()
                .unwrap_or_else(|| prev_bytes.len().max(next_bytes.len()));
            let tail_start = prev_bytes.len().saturating_sub(win_half);
            let head_end = next_bytes.len().min(win_half);
            let cut_in_window = prev_bytes.len() - tail_start;
            let mut combined = Vec::with_capacity(cut_in_window + head_end);
            combined.extend_from_slice(&prev_bytes[tail_start..]);
            combined.extend_from_slice(&next_bytes[..head_end]);

            let matches = compiled.find_all(&combined);
            if matches.is_empty() {
                continue;
            }
            let prev_lines = count_newlines(&prev_bytes[..tail_start]);
            let line_starts = build_line_starts(&combined);
            let csha = self.chunks[seam.prev_chunk_id as usize].sha256;
            for (mstart, mend) in matches {
                // Keep only matches that actually straddle the boundary (others
                // are handled by single-chunk search).
                if !(mstart < cut_in_window && mend > cut_in_window) {
                    continue;
                }
                let (rel_line, col) = line_and_col(&line_starts, mstart);
                let snippet = extract_snippet(&combined, mstart, mend, filter.context_bytes);
                let mbytes = combined[mstart..mend].to_vec();
                for &(vid, prev_ci) in &occs {
                    let fv = &self.file_versions[vid as usize];
                    let refpos = &fv.refs[prev_ci as usize];
                    let abs_off = refpos.start_offset + tail_start as u64 + mstart as u64;
                    if !reported_ver_pos.insert((vid, abs_off)) {
                        continue;
                    }
                    let abs_line = refpos.start_line as usize + prev_lines + rel_line;
                    for &si in &ver_to_snaps[&vid] {
                        if filter.dedupe_identical_versions
                            && !dedupe_seen.insert((fv.path.clone(), abs_line, mbytes.clone()))
                        {
                            continue;
                        }
                        let snap = &self.snapshots[si];
                        all_hits.push(VaultSearchHit {
                            snapshot_id: SnapshotId(hex_encode(&snap.id)),
                            seq: snap.seq,
                            label: snap.label.clone(),
                            path: fv.path.clone(),
                            line: abs_line,
                            column: col,
                            byte_offset: abs_off,
                            match_len: mend - mstart,
                            snippet: snippet.clone(),
                            chunk_sha256: csha,
                        });
                    }
                }
            }
        }

        // 6) Scan Vault-peeled files in scope when `include_peeled` is set.
        if filter.include_peeled {
            for &vid in &self.peeled_ver_ids {
                let Some(snaps) = ver_to_snaps.get(&vid) else {
                    continue;
                };
                let fv = &self.file_versions[vid as usize];
                let rep_si = snaps[0];
                let rep_sid = SnapshotId(hex_encode(&self.snapshots[rep_si].id));
                let full = vault.read_file(&rep_sid, &fv.path)?;
                if sha256(&full) != fv.file_sha256 {
                    return Err(VaultSearchError::Integrity(format!(
                        "peeled file {:?} SHA-256 mismatch in snapshot {}",
                        fv.path, rep_sid
                    )));
                }
                stats.peeled_files_scanned += 1;
                stats.bytes_decompressed = stats.bytes_decompressed.saturating_add(full.len() as u64);
                let matches = compiled.find_all(&full);
                if matches.is_empty() {
                    continue;
                }
                let line_starts = build_line_starts(&full);
                for (mstart, mend) in matches {
                    let (abs_line, col) = line_and_col(&line_starts, mstart);
                    let snippet = extract_snippet(&full, mstart, mend, filter.context_bytes);
                    let mbytes = full[mstart..mend].to_vec();
                    for &si in snaps {
                        if filter.dedupe_identical_versions
                            && !dedupe_seen.insert((fv.path.clone(), abs_line, mbytes.clone()))
                        {
                            continue;
                        }
                        let snap = &self.snapshots[si];
                        all_hits.push(VaultSearchHit {
                            snapshot_id: SnapshotId(hex_encode(&snap.id)),
                            seq: snap.seq,
                            label: snap.label.clone(),
                            path: fv.path.clone(),
                            line: abs_line,
                            column: col,
                            byte_offset: mstart as u64,
                            match_len: mend - mstart,
                            snippet: snippet.clone(),
                            chunk_sha256: fv.file_sha256,
                        });
                    }
                }
            }
        }

        all_hits.sort_by(|a, b| {
            a.seq
                .cmp(&b.seq)
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.byte_offset.cmp(&b.byte_offset))
        });
        let total_matches = all_hits.len();
        if let Some(lim) = filter.limit {
            all_hits.truncate(lim);
        }
        Ok(VaultSearchResult {
            hits: all_hits,
            total_matches,
            stats,
        })
    }

    /// Answer AI-native historical citation questions such as
    /// "when did symbol X appear / change / disappear across revisions?"
    pub fn symbol_history(
        &self,
        vault: &Vault,
        query: &VaultQuery,
        filter: &SearchFilter,
    ) -> Result<SymbolHistoryResult> {
        let mut f = filter.clone();
        f.limit = None;
        f.dedupe_identical_versions = false;
        let res = self.search(vault, query, &f)?;

        // Group hits by `(seq, path)`.
        let mut by_snap_path: BTreeMap<(usize, String), Vec<&VaultSearchHit>> = BTreeMap::new();
        for h in &res.hits {
            let si = self
                .snap_idx_by_id
                .get(&decode_hex64(h.snapshot_id.as_str()).unwrap_or([0u8; 32]))
                .copied()
                .unwrap_or(0);
            by_snap_path.entry((si, h.path.clone())).or_default().push(h);
        }

        let snap_indices = self.select_snapshots(&f)?;
        let mut prev_state: BTreeMap<String, (usize, [u8; 32])> = BTreeMap::new();
        let mut events: Vec<SymbolHistoryEvent> = Vec::new();

        for si in snap_indices {
            let snap = &self.snapshots[si];
            let sid = SnapshotId(hex_encode(&snap.id));
            let mut cur_paths: BTreeSet<String> = BTreeSet::new();

            for (&(hsi, ref path), hits) in &by_snap_path {
                if hsi != si {
                    continue;
                }
                cur_paths.insert(path.clone());
                let mut sig_buf = Vec::new();
                let mut cites = Vec::new();
                for h in hits {
                    sig_buf.extend_from_slice(&(h.line as u64).to_le_bytes());
                    sig_buf.extend_from_slice(h.snippet.as_bytes());
                    sig_buf.push(0);
                    if cites.len() < 4 {
                        cites.push(HistoryCitation {
                            line: h.line,
                            byte_offset: h.byte_offset,
                            snippet: h.snippet.clone(),
                        });
                    }
                }
                let sig = sha256(&sig_buf);
                let new_count = hits.len();
                match prev_state.get(path) {
                    None => {
                        events.push(SymbolHistoryEvent {
                            snapshot_id: sid.clone(),
                            seq: snap.seq,
                            label: snap.label.clone(),
                            path: path.clone(),
                            change: HistoryChangeKind::Added,
                            prev_count: 0,
                            new_count,
                            citations: cites,
                        });
                    }
                    Some(&(prev_cnt, prev_sig)) if prev_cnt != new_count || prev_sig != sig => {
                        events.push(SymbolHistoryEvent {
                            snapshot_id: sid.clone(),
                            seq: snap.seq,
                            label: snap.label.clone(),
                            path: path.clone(),
                            change: HistoryChangeKind::Modified,
                            prev_count: prev_cnt,
                            new_count,
                            citations: cites,
                        });
                    }
                    Some(_) => {}
                }
                prev_state.insert(path.clone(), (new_count, sig));
            }

            let disappeared: Vec<String> = prev_state
                .keys()
                .filter(|p| !cur_paths.contains(*p))
                .cloned()
                .collect();
            for p in disappeared {
                let (prev_cnt, _) = prev_state.remove(&p).unwrap();
                events.push(SymbolHistoryEvent {
                    snapshot_id: sid.clone(),
                    seq: snap.seq,
                    label: snap.label.clone(),
                    path: p,
                    change: HistoryChangeKind::Removed,
                    prev_count: prev_cnt,
                    new_count: 0,
                    citations: Vec::new(),
                });
            }
        }

        Ok(SymbolHistoryResult {
            events,
            stats: res.stats,
        })
    }

    fn select_snapshots(&self, filter: &SearchFilter) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        if let Some(ref target) = filter.snapshot_id {
            let tb = decode_hex64(target.as_str())?;
            if let Some(&si) = self.snap_idx_by_id.get(&tb) {
                out.push(si);
            }
            return Ok(out);
        }
        for (si, snap) in self.snapshots.iter().enumerate() {
            if let Some(lo) = filter.min_seq {
                if snap.seq < lo {
                    continue;
                }
            }
            if let Some(hi) = filter.max_seq {
                if snap.seq > hi {
                    continue;
                }
            }
            out.push(si);
        }
        Ok(out)
    }

    fn candidate_ids(
        &self,
        compiled: &CompiledQuery,
        ver_to_snaps: &HashMap<u32, Vec<usize>>,
    ) -> (Vec<u32>, Vec<u32>, bool) {
        let mut in_scope_chunks: BTreeSet<u32> = BTreeSet::new();
        let mut in_scope_seams: BTreeSet<u32> = BTreeSet::new();
        for &vid in ver_to_snaps.keys() {
            let fv = &self.file_versions[vid as usize];
            for r in &fv.refs {
                in_scope_chunks.insert(r.chunk_id);
            }
            for ci in 0..fv.refs.len().saturating_sub(1) {
                if let Some(&sid) = self
                    .seam_id_by_pair
                    .get(&(fv.refs[ci].chunk_id, fv.refs[ci + 1].chunk_id))
                {
                    in_scope_seams.insert(sid);
                }
            }
        }

        let Some(literals) = compiled.required_trigram_sets() else {
            // No guaranteed 3-byte literal (e.g. len < 3 or pure wildcard/alt).
            return (
                in_scope_chunks.into_iter().collect(),
                in_scope_seams.into_iter().collect(),
                true,
            );
        };

        // Single-chunk candidates: union over OR-branches, intersection within each branch.
        let mut chunk_cands: BTreeSet<u32> = BTreeSet::new();
        let mut seam_cands: BTreeSet<u32> = BTreeSet::new();
        let mut any_fallback = false;

        for branch in &literals {
            if branch.is_empty() {
                return (
                    in_scope_chunks.into_iter().collect(),
                    in_scope_seams.into_iter().collect(),
                    true,
                );
            }
            // Sort postings shortest-first for fast intersection.
            let mut lists: Vec<&Vec<u32>> = Vec::with_capacity(branch.len());
            let mut missing = false;
            for &g in branch {
                match self.chunk_postings.get(&g) {
                    Some(v) => lists.push(v),
                    None => {
                        missing = true;
                        break;
                    }
                }
            }
            if !missing {
                lists.sort_by_key(|v| v.len());
                let mut cur: Vec<u32> = lists[0]
                    .iter()
                    .copied()
                    .filter(|c| in_scope_chunks.contains(c))
                    .collect();
                for lst in &lists[1..] {
                    cur = intersect_sorted(&cur, lst);
                    if cur.is_empty() {
                        break;
                    }
                }
                chunk_cands.extend(cur);
            }

            // Seam candidates: any seam straddling one of the branch's trigrams
            // (conservative exact check prevents any missed boundary match!).
            for &g in branch {
                if let Some(slist) = self.seam_postings.get(&g) {
                    for &sid in slist {
                        if in_scope_seams.contains(&sid) {
                            seam_cands.insert(sid);
                        }
                    }
                }
            }
        }

        // Always include unindexed high-entropy chunks in scope for 100% recall.
        for &cid in &in_scope_chunks {
            if self.chunks[cid as usize].flags & CHUNK_FLAG_UNINDEXED != 0 {
                chunk_cands.insert(cid);
                any_fallback = true;
            }
        }

        // For exact patterns of length >= 4, also filter seam candidates whose
        // prev/next chunks lack trigrams strictly before/after the straddle!
        if let Some(exact_grams) = compiled.exact_folded_trigrams() {
            let mut filtered_seams = BTreeSet::new();
            let posting_has = |gram: u32, cid: u32| -> bool {
                self.chunk_postings
                    .get(&gram)
                    .map_or(false, |lst| lst.binary_search(&cid).is_ok())
            };
            for sid in seam_cands {
                let s = &self.seams[sid as usize];
                let prev_unidx = self.chunks[s.prev_chunk_id as usize].flags & CHUNK_FLAG_UNINDEXED != 0;
                let next_unidx = self.chunks[s.next_chunk_id as usize].flags & CHUNK_FLAG_UNINDEXED != 0;
                let mut ok = false;
                for (k, &g) in exact_grams.iter().enumerate() {
                    if s.grams[0] == Some(g) || s.grams[1] == Some(g) {
                        let prev_ok = prev_unidx
                            || exact_grams
                                .iter()
                                .take(k.saturating_sub(2))
                                .all(|&pg| posting_has(pg, s.prev_chunk_id));
                        let next_ok = next_unidx
                            || exact_grams
                                .iter()
                                .skip(k + 3)
                                .all(|&ng| posting_has(ng, s.next_chunk_id));
                        if prev_ok && next_ok {
                            ok = true;
                            break;
                        }
                    }
                }
                if ok {
                    filtered_seams.insert(sid);
                }
            }
            seam_cands = filtered_seams;
        }

        (
            chunk_cands.into_iter().collect(),
            seam_cands.into_iter().collect(),
            any_fallback,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_and_verify_chunk(
        &self,
        vault: &Vault,
        cid: u32,
        occs: &[(u32, u32)],
        ver_to_snaps: &HashMap<u32, Vec<usize>>,
        cache: &mut HashMap<u32, Vec<u8>>,
        counted_packs: &mut HashSet<[u8; 32]>,
        stats: &mut VaultSearchStats,
    ) -> Result<Vec<u8>> {
        if let Some(cached) = cache.get(&cid) {
            return Ok(cached.clone());
        }
        let crec = &self.chunks[cid as usize];
        // Pick an in-scope snapshot/path occurrence (falls back to recorded rep).
        let (vid, ci) = occs[0];
        let si = ver_to_snaps[&vid][0];
        let sid = SnapshotId(hex_encode(&self.snapshots[si].id));
        let fv = &self.file_versions[vid as usize];
        let refpos = &fv.refs[ci as usize];

        let bytes = vault.read_file_range(&sid, &fv.path, refpos.start_offset, crec.raw_len)?;
        verify_chunk_bytes(&bytes, &crec.sha256, crec.raw_len, &fv.path)?;
        stats.chunks_decompressed += 1;
        stats.chunks_verified += 1;
        stats.bytes_decompressed = stats.bytes_decompressed.saturating_add(bytes.len() as u64);

        if crec.pack_id != [0u8; 32] && counted_packs.insert(crec.pack_id) {
            let ppath = vault
                .root()
                .join("packs")
                .join(format!("{}.pzm", hex_encode(&crec.pack_id)));
            stats.pack_bytes_read = stats.pack_bytes_read.saturating_add(file_len(&ppath));
        }

        cache.insert(cid, bytes.clone());
        Ok(bytes)
    }
}

// ---------------------------------------------------------------------------
// Resident VaultSearchSession (< 2 ms warm incremental index updates)
// ---------------------------------------------------------------------------

/// Warm resident handle holding the live [`VaultSearchIndex`] plus open
/// append-only `index.wal` (and optional `fm_chunks.psfs`) file descriptors so
/// co-located `VaultSession` / `PrismDrive` save hooks can update the search
/// index in **`< 2 ms`** without reloading manifests or reopening WAL files.
///
/// Mirrors [`prism_vault::VaultSession`]: assumes exclusive writer ownership
/// while open, inherits `vault.config().encryption_key` (`PVAE` AEAD sealing
/// on `index.pvsi`, `index.wal`, and `fm_chunks.psfs`), and supports batched
/// durability via [`VaultSearchSession::flush`].
pub struct VaultSearchSession<'a> {
    vault: &'a Vault,
    pub index: VaultSearchIndex,
    wal_file: Option<File>,
    fm_file: Option<File>,
    wal_bytes_approx: u64,
}

impl<'a> VaultSearchSession<'a> {
    /// Open (or rebuild if missing/corrupt) a search index anchored at `vault`'s
    /// current `HEAD` and keep its WAL handle open for fast incremental updates.
    /// Fails loudly on `KeyError` / `Integrity`.
    pub fn open(vault: &'a Vault, config: VaultSearchConfig) -> Result<(Self, SyncStats)> {
        let (index, stats) = VaultSearchIndex::open_or_sync(vault, config)?;
        let wal_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(index.wal_path())?;
        let fm_file = if index.config.mode == VaultSearchMode::UnifiedFmIndex {
            Some(
                OpenOptions::new()
                    .create(true)
                    .read(true)
                    .append(true)
                    .open(index.fm_store_path())?,
            )
        } else {
            None
        };
        let wal_bytes_approx = file_len(&index.wal_path());
        Ok((
            Self {
                vault,
                index,
                wal_file: Some(wal_file),
                fm_file,
                wal_bytes_approx,
            },
            stats,
        ))
    }

    /// Authoritative incremental sync reading committed manifests from `vault`.
    pub fn sync(&mut self) -> Result<SyncStats> {
        let stats = self.index.sync(self.vault)?;
        if stats.compacted {
            self.reopen_wal()?;
            self.wal_bytes_approx = 0;
        } else {
            self.wal_bytes_approx = stats.wal_bytes_on_disk;
        }
        Ok(stats)
    }

    /// Low-latency incremental update for a just-committed snapshot whose changed
    /// files are already in memory (`(rel_path, Some(bytes) | None if deleted, mtime)`).
    ///
    /// Reads ONLY the 65-byte `HEAD` file, skips `load_manifest_v2`, chunks with
    /// the exact same [`fastcdc_ranges`] config as `vault`, reuses 100% of
    /// unchanged chunks/file versions, updates active maps in place (`O(changed)`),
    /// and writes one CRC32C/PVAE-protected record to the resident open `wal_file`.
    ///
    /// Falls back cleanly to [`VaultSearchSession::sync`] if `HEAD` has not
    /// moved, no base snapshot exists, or `vault` has container peeling enabled
    /// for a changed path with a peelable extension.
    ///
    /// *Trust boundary:* trusts caller-supplied post-commit bytes after checking
    /// `HEAD` advanced; callers needing independent pack-to-index verification
    /// should call [`VaultSearchSession::sync`] or [`VaultSearchIndex::sync_with_changed_bytes`].
    pub fn sync_changed(
        &mut self,
        changed_files: &[(&str, Option<&[u8]>, u64)],
        label: &str,
    ) -> Result<SyncStats> {
        let Some(head_id) = self.vault.head()? else {
            return self.sync();
        };
        self.sync_changed_at(&head_id, changed_files, label)
    }

    /// Sub-millisecond incremental update accepting the exact [`SnapshotId`]
    /// just returned by `Vault::create_snapshot` / `VaultSession::snapshot_changed`,
    /// avoiding a redundant `HEAD` re-read (which on macOS APFS incurs a
    /// `~2–3.5 ms` stall immediately after `snapshot_changed` renames + fsyncs
    /// `HEAD`).
    ///
    /// *Trust boundary:* trusts caller-supplied committed `head_id` and
    /// post-commit file bytes (co-located `VaultSession` / `PrismDrive` model).
    /// Callers needing independent `HEAD`/pack verification should call
    /// [`VaultSearchSession::sync`] or [`VaultSearchIndex::sync_with_changed_bytes`].
    pub fn sync_changed_at(
        &mut self,
        head_id: &SnapshotId,
        changed_files: &[(&str, Option<&[u8]>, u64)],
        label: &str,
    ) -> Result<SyncStats> {
        let head_bytes = decode_hex64(head_id.as_str())?;
        if self.index.indexed_head == Some(head_bytes) {
            return Ok(SyncStats::default());
        }
        let Some(parent_bytes) = self.index.indexed_head else {
            return self.sync();
        };
        let Some(&parent_idx_usize) = self.index.snap_idx_by_id.get(&parent_bytes) else {
            return self.sync();
        };
        let vcfg = self.vault.config();
        if vcfg.enable_peeling
            && changed_files
                .iter()
                .any(|(rel, bytes_opt, _)| bytes_opt.is_some() && looks_peelable_ext(rel))
        {
            return self.sync();
        }

        let parent_idx = parent_idx_usize as u32;
        let seq = self.index.snapshots[parent_idx_usize].seq + 1;
        let mut stats = SyncStats::default();
        let mut new_chunks: Vec<(u32, ChunkRecord)> = Vec::new();
        let mut new_file_versions: Vec<(u32, FileVersion)> = Vec::new();
        let mut new_seams: Vec<(u32, SeamRecord)> = Vec::new();
        let mut chunk_trigrams_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut seam_trigrams_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut chunk_bytes_cache: HashMap<u32, Vec<u8>> = HashMap::new();
        let mut added_ver_ids: Vec<u32> = Vec::new();
        let mut removed_ver_ids: Vec<u32> = Vec::new();
        let mut max_mtime = self.index.snapshots[parent_idx_usize].max_mtime;

        for &(rel, bytes_opt, mtime) in changed_files {
            max_mtime = max_mtime.max(mtime);
            let prev_entry = self.index.head_active_by_path.remove_entry(rel);
            let Some(bytes) = bytes_opt else {
                if let Some((_, prev_vid)) = prev_entry {
                    removed_ver_ids.push(prev_vid);
                }
                continue;
            };
            let fsha = sha256(bytes);
            let ver_key = (rel.to_string(), fsha, bytes.len() as u64, false);
            if let Some(&existing_vid) = self.index.ver_id_by_key.get(&ver_key) {
                if let Some((owned_path, prev_vid)) = prev_entry {
                    if prev_vid == existing_vid {
                        self.index.head_active_by_path.insert(owned_path, existing_vid);
                        continue;
                    }
                    removed_ver_ids.push(prev_vid);
                    added_ver_ids.push(existing_vid);
                    self.index.head_active_by_path.insert(owned_path, existing_vid);
                } else {
                    added_ver_ids.push(existing_vid);
                    self.index
                        .head_active_by_path
                        .insert(rel.to_string(), existing_vid);
                }
                stats.chunks_reused += self.index.file_versions[existing_vid as usize].refs.len();
                continue;
            }
            if let Some((_, prev_vid)) = prev_entry {
                removed_ver_ids.push(prev_vid);
            }

            let vid = self.index.file_versions.len() as u32;
            let ranges = if bytes.is_empty() {
                Vec::new()
            } else {
                fastcdc_ranges(bytes, vcfg.cdc)
            };
            let mut refs: Vec<ChunkRefPos> = Vec::with_capacity(ranges.len());
            let mut cur_line = 0u32;
            let mut prev_cid: Option<u32> = None;

            let single_full_chunk =
                ranges.len() == 1 && ranges[0].0 == 0 && ranges[0].1 == bytes.len();
            for (ci, (s, e)) in ranges.into_iter().enumerate() {
                let slice = &bytes[s..e];
                let csha = if single_full_chunk { fsha } else { sha256(slice) };
                let clen = slice.len() as u64;
                let cid = if let Some(&existing_cid) = self.index.chunk_id_by_sha.get(&csha) {
                    stats.chunks_reused += 1;
                    existing_cid
                } else {
                    let cid = self.index.chunks.len() as u32;
                    let line_count = count_newlines(slice) as u32;
                    let is_binary = is_probably_binary(slice);
                    let (grams, unindexed) = extract_folded_trigrams(slice);
                    let mut flags = 0u8;
                    if is_binary {
                        flags |= CHUNK_FLAG_BINARY;
                    }
                    if unindexed {
                        flags |= CHUNK_FLAG_UNINDEXED;
                    }
                    let (fm_offset, fm_len, fm_crc32c) = if self.index.config.mode
                        == VaultSearchMode::UnifiedFmIndex
                        && !slice.is_empty()
                    {
                        let (psfm, _) = FmIndex::build(slice, FmIndexOptions::default());
                        let stored = match &self.index.encryption_key {
                            Some(k) => crypto::seal(k, &psfm_aad(&csha), &psfm)?,
                            None => psfm,
                        };
                        let crc = crc32c(&stored);
                        let (off, len) = self.append_fm_resident(&stored)?;
                        flags |= CHUNK_FLAG_HAS_FM;
                        (off, len, crc)
                    } else {
                        (0, 0, 0)
                    };
                    let rec = ChunkRecord {
                        sha256: csha,
                        pack_id: [0u8; 32],
                        raw_len: clen,
                        line_count,
                        flags,
                        rep_ver_id: vid,
                        rep_chunk_idx: ci as u32,
                        fm_offset,
                        fm_len,
                        fm_crc32c,
                    };
                    self.index.chunks.push(rec.clone());
                    self.index.chunk_id_by_sha.insert(csha, cid);
                    self.index.chunk_to_vers.push(Vec::new());
                    new_chunks.push((cid, rec));
                    if !unindexed {
                        for &g in &grams {
                            push_unique_sorted(
                                self.index.chunk_postings.entry(g).or_default(),
                                cid,
                            );
                        }
                        chunk_trigrams_map.insert(cid, grams);
                    }
                    chunk_bytes_cache.insert(cid, slice.to_vec());
                    stats.chunks_newly_indexed += 1;
                    cid
                };

                self.index.chunk_to_vers[cid as usize].push((vid, ci as u32));
                if let Some(pcid) = prev_cid {
                    let pair = (pcid, cid);
                    let seam_id = if let Some(&sid_existing) = self.index.seam_id_by_pair.get(&pair)
                    {
                        sid_existing
                    } else {
                        let ptail = if let Some(b) = chunk_bytes_cache.get(&pcid) {
                            b[b.len().saturating_sub(2)..].to_vec()
                        } else {
                            let prec = &self.index.chunks[pcid as usize];
                            let st = (s as u64).saturating_sub(prec.raw_len);
                            let b = self.vault.read_file_range(&head_id, rel, st, prec.raw_len)?;
                            verify_chunk_bytes(&b, &prec.sha256, prec.raw_len, rel)?;
                            let t = b[b.len().saturating_sub(2)..].to_vec();
                            chunk_bytes_cache.insert(pcid, b);
                            t
                        };
                        let chead = slice[..slice.len().min(2)].to_vec();
                        let grams = straddle_trigrams(&ptail, &chead);
                        let seam_id = self.index.seams.len() as u32;
                        let srec = SeamRecord {
                            prev_chunk_id: pcid,
                            next_chunk_id: cid,
                            grams,
                            rep_ver_id: vid,
                            rep_prev_idx: (ci - 1) as u32,
                        };
                        self.index.seams.push(srec.clone());
                        self.index.seam_id_by_pair.insert(pair, seam_id);
                        self.index.seam_to_vers.push(Vec::new());
                        new_seams.push((seam_id, srec));
                        let mut sg = Vec::with_capacity(2);
                        for g in grams.into_iter().flatten() {
                            push_unique_sorted(
                                self.index.seam_postings.entry(g).or_default(),
                                seam_id,
                            );
                            sg.push(g);
                        }
                        sg.sort_unstable();
                        sg.dedup();
                        if !sg.is_empty() {
                            seam_trigrams_map.insert(seam_id, sg);
                        }
                        stats.seams_newly_indexed += 1;
                        seam_id
                    };
                    self.index.seam_to_vers[seam_id as usize].push((vid, (ci - 1) as u32));
                }

                prev_cid = Some(cid);
                refs.push(ChunkRefPos {
                    chunk_id: cid,
                    start_offset: s as u64,
                    start_line: cur_line,
                });
                cur_line = cur_line.saturating_add(self.index.chunks[cid as usize].line_count);
            }

            let fv = FileVersion {
                path: rel.to_string(),
                file_sha256: fsha,
                size: bytes.len() as u64,
                mtime,
                is_peeled: false,
                refs,
            };
            self.index.file_versions.push(fv.clone());
            self.index.ver_id_by_key.insert(ver_key, vid);
            new_file_versions.push((vid, fv));
            added_ver_ids.push(vid);
            self.index.head_active_by_path.insert(rel.to_string(), vid);
            stats.file_versions_added += 1;
        }

        removed_ver_ids.sort_unstable();
        removed_ver_ids.dedup();
        added_ver_ids.sort_unstable();
        added_ver_ids.dedup();

        let snap = SnapshotRecord {
            id: head_bytes,
            parent_idx: Some(parent_idx),
            seq,
            max_mtime,
            label: label.to_string(),
            removed_ver_ids,
            added_ver_ids,
        };
        let next_active = merge_sorted_u32_diff(
            &self.index.snap_active_cache[parent_idx_usize],
            &snap.removed_ver_ids,
            &snap.added_ver_ids,
        );
        let sidx = self.index.snapshots.len();
        self.index.snap_idx_by_id.insert(head_bytes, sidx);
        self.index.snap_active_cache.push(next_active);
        self.index.indexed_head = Some(head_bytes);
        self.index.snapshots.push(snap.clone());

        let delta = WalDeltaRecord {
            snapshot: snap,
            new_chunks,
            new_file_versions,
            new_seams,
            chunk_trigrams: chunk_trigrams_map.into_iter().collect(),
            seam_trigrams: seam_trigrams_map.into_iter().collect(),
        };
        if self.wal_file.is_none() {
            self.reopen_wal()?;
        }
        let wf = self.wal_file.as_mut().unwrap();
        let written_bytes = self.index.append_wal_to(wf, &delta)?;
        self.wal_bytes_approx = self.wal_bytes_approx.saturating_add(written_bytes);
        self.index.wal_records_since_compact += 1;
        stats.snapshots_added = 1;

        let wal_sz = self.wal_bytes_approx;
        if wal_sz >= self.index.config.compact_wal_bytes
            || self.index.wal_records_since_compact >= self.index.config.compact_wal_records
        {
            self.index.compact()?;
            self.reopen_wal()?;
            self.wal_bytes_approx = 0;
            stats.compacted = true;
            stats.index_bytes_on_disk = file_len(&self.index.index_path());
            stats.wal_bytes_on_disk = 0;
        } else {
            stats.wal_bytes_on_disk = wal_sz;
        }
        Ok(stats)
    }

    /// Explicitly sync the resident WAL (and optional `fm_chunks.psfs`) handles
    /// to durable storage with a single `sync_all()` (`F_FULLFSYNC` on macOS).
    pub fn flush(&mut self) -> Result<()> {
        if let Some(ref f) = self.wal_file {
            f.sync_all()?;
        }
        if let Some(ref f) = self.fm_file {
            f.sync_all()?;
        }
        Ok(())
    }

    pub fn search(
        &self,
        query: &VaultQuery,
        filter: &SearchFilter,
    ) -> Result<VaultSearchResult> {
        self.index.search(self.vault, query, filter)
    }

    pub fn count_exact(
        &self,
        pattern: &str,
        filter: &SearchFilter,
    ) -> Result<(usize, VaultSearchStats)> {
        self.index.count_exact(self.vault, pattern, filter)
    }

    pub fn symbol_history(
        &self,
        query: &VaultQuery,
        filter: &SearchFilter,
    ) -> Result<SymbolHistoryResult> {
        self.index.symbol_history(self.vault, query, filter)
    }

    fn append_fm_resident(&mut self, blob: &[u8]) -> Result<(u64, u32)> {
        let len = u32::try_from(blob.len())
            .map_err(|_| VaultSearchError::CorruptIndex("PSFM blob exceeds u32".into()))?;
        if self.fm_file.is_none() {
            self.fm_file = Some(
                OpenOptions::new()
                    .create(true)
                    .read(true)
                    .append(true)
                    .open(self.index.fm_store_path())?,
            );
        }
        let f = self.fm_file.as_mut().unwrap();
        let off = f.seek(SeekFrom::End(0))?;
        f.write_all(blob)?;
        sync_file_by_mode(f, self.index.config.durability)?;
        Ok((off, len))
    }

    fn reopen_wal(&mut self) -> Result<()> {
        self.wal_file = Some(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.index.wal_path())?,
        );
        Ok(())
    }
}

fn looks_peelable_ext(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    [
        ".zip", ".docx", ".xlsx", ".pptx", ".pdf", ".tar", ".gz", ".tgz", ".png", ".jpg", ".jpeg",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

// ---------------------------------------------------------------------------
// Boundary helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn ensure_chunk_tail(
    vault: &Vault,
    cache: &mut HashMap<u32, Vec<u8>>,
    prev_cid: u32,
    prev_rec: &ChunkRecord,
    file_versions: &[FileVersion],
    cur_sid: &SnapshotId,
    cur_entry: &ManifestV2Entry,
    cur_off: u64,
) -> Result<Vec<u8>> {
    if let Some(b) = cache.get(&prev_cid) {
        return Ok(b[b.len().saturating_sub(2)..].to_vec());
    }
    let start = cur_off.saturating_sub(prev_rec.raw_len);
    let bytes = if let Ok(b) = vault.read_file_range(cur_sid, &cur_entry.path, start, prev_rec.raw_len) {
        b
    } else {
        let fv = &file_versions[prev_rec.rep_ver_id as usize];
        let rp = &fv.refs[prev_rec.rep_chunk_idx as usize];
        vault.read_file_range(cur_sid, &fv.path, rp.start_offset, prev_rec.raw_len)?
    };
    verify_chunk_bytes(&bytes, &prev_rec.sha256, prev_rec.raw_len, &cur_entry.path)?;
    let tail = bytes[bytes.len().saturating_sub(2)..].to_vec();
    cache.insert(prev_cid, bytes);
    Ok(tail)
}

fn ensure_chunk_head(
    vault: &Vault,
    cache: &mut HashMap<u32, Vec<u8>>,
    cid: u32,
    rec: &ChunkRecord,
    cur_sid: &SnapshotId,
    cur_path: &str,
    cur_off: u64,
) -> Result<Vec<u8>> {
    if let Some(b) = cache.get(&cid) {
        return Ok(b[..b.len().min(2)].to_vec());
    }
    let bytes = vault.read_file_range(cur_sid, cur_path, cur_off, rec.raw_len)?;
    verify_chunk_bytes(&bytes, &rec.sha256, rec.raw_len, cur_path)?;
    let head = bytes[..bytes.len().min(2)].to_vec();
    cache.insert(cid, bytes);
    Ok(head)
}

/// The two folded trigrams strictly straddling boundary `L = prev_tail.len()`:
/// `(L-2, L-1, L)` and `(L-1, L, L+1)`. Guaranteed to intersect EVERY match of
/// length >= 3 crossing between `prev` and `next`.
fn straddle_trigrams(prev_tail: &[u8], next_head: &[u8]) -> [Option<u32>; 2] {
    let mut joined = Vec::with_capacity(prev_tail.len() + next_head.len());
    joined.extend_from_slice(prev_tail);
    joined.extend_from_slice(next_head);
    let cut = prev_tail.len();
    let g0 = if cut >= 2 && cut < joined.len() {
        Some(pack_gram(joined[cut - 2], joined[cut - 1], joined[cut]))
    } else {
        None
    };
    let g1 = if cut >= 1 && cut + 1 < joined.len() {
        Some(pack_gram(joined[cut - 1], joined[cut], joined[cut + 1]))
    } else {
        None
    };
    [g0, g1]
}

// ---------------------------------------------------------------------------
// Trigram extraction, folding & postings
// ---------------------------------------------------------------------------

#[inline]
fn fold_ascii(b: u8) -> u8 {
    if b.is_ascii_uppercase() {
        b + 32
    } else {
        b
    }
}

#[inline]
fn pack_gram(a: u8, b: u8, c: u8) -> u32 {
    (fold_ascii(a) as u32) | ((fold_ascii(b) as u32) << 8) | ((fold_ascii(c) as u32) << 16)
}

fn extract_folded_trigrams(bytes: &[u8]) -> (Vec<u32>, bool) {
    if bytes.len() < 3 {
        return (Vec::new(), false);
    }
    let mut set = HashSet::with_capacity((bytes.len() / 2).min(MAX_UNIQUE_TRIGRAMS_PER_CHUNK));
    for w in bytes.windows(3) {
        let g = pack_gram(w[0], w[1], w[2]);
        set.insert(g);
        if set.len() > MAX_UNIQUE_TRIGRAMS_PER_CHUNK {
            return (Vec::new(), true);
        }
    }
    let mut out: Vec<u32> = set.into_iter().collect();
    out.sort_unstable();
    (out, false)
}

fn is_probably_binary(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let sample = &bytes[..bytes.len().min(4096)];
    sample.iter().any(|&b| b == 0)
}

fn push_unique_sorted(vec: &mut Vec<u32>, val: u32) {
    match vec.binary_search(&val) {
        Ok(_) => {}
        Err(pos) => vec.insert(pos, val),
    }
}

/// Linear `O(|base| + |removed| + |added|)` diff merge over strictly sorted `u32` slices,
/// avoiding `BTreeSet` node allocations when advancing a snapshot's active file list.
fn merge_sorted_u32_diff(base: &[u32], removed: &[u32], added: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(base.len() + added.len());
    let (mut bi, mut ri, mut ai) = (0usize, 0usize, 0usize);
    while bi < base.len() || ai < added.len() {
        let next = match (base.get(bi).copied(), added.get(ai).copied()) {
            (Some(b), Some(a)) if b < a => {
                bi += 1;
                while ri < removed.len() && removed[ri] < b {
                    ri += 1;
                }
                if ri < removed.len() && removed[ri] == b {
                    ri += 1;
                    continue;
                }
                b
            }
            (Some(b), Some(a)) if a < b => {
                ai += 1;
                a
            }
            (Some(b), Some(_)) => {
                bi += 1;
                ai += 1;
                b
            }
            (Some(b), None) => {
                bi += 1;
                while ri < removed.len() && removed[ri] < b {
                    ri += 1;
                }
                if ri < removed.len() && removed[ri] == b {
                    ri += 1;
                    continue;
                }
                b
            }
            (None, Some(a)) => {
                ai += 1;
                a
            }
            (None, None) => break,
        };
        if out.last().copied() != Some(next) {
            out.push(next);
        }
    }
    out
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Query compilation (exact, wildcard, pure-Rust Thompson NFA regex)
// ---------------------------------------------------------------------------

enum CompiledQuery {
    Exact {
        needle: Vec<u8>,
        case_insensitive: bool,
    },
    Nfa {
        nfa: Nfa,
        literal_branches: Option<Vec<Vec<u32>>>,
        max_len: Option<usize>,
    },
}

impl CompiledQuery {
    fn compile(query: &VaultQuery, case_insensitive: bool) -> Result<Self> {
        match query {
            VaultQuery::Exact(s) => {
                if s.is_empty() {
                    return Err(VaultSearchError::InvalidQuery("empty query".into()));
                }
                let needle = if case_insensitive {
                    s.bytes().map(fold_ascii).collect()
                } else {
                    s.as_bytes().to_vec()
                };
                Ok(Self::Exact {
                    needle,
                    case_insensitive,
                })
            }
            VaultQuery::Wildcard(pat) => {
                if pat.is_empty() {
                    return Err(VaultSearchError::InvalidQuery("empty wildcard pattern".into()));
                }
                let regex_src = wildcard_to_regex(pat);
                let nfa = Nfa::compile(&regex_src, case_insensitive)?;
                let branches = extract_wildcard_trigrams(pat);
                let max_len = if pat.contains('*') {
                    None
                } else {
                    Some(pat.len())
                };
                Ok(Self::Nfa {
                    nfa,
                    literal_branches: branches,
                    max_len,
                })
            }
            VaultQuery::Regex(pat) => {
                if pat.is_empty() {
                    return Err(VaultSearchError::InvalidQuery("empty regex pattern".into()));
                }
                let nfa = Nfa::compile(pat, case_insensitive)?;
                let branches = extract_regex_literal_trigrams(pat);
                Ok(Self::Nfa {
                    nfa,
                    literal_branches: branches,
                    max_len: None,
                })
            }
        }
    }

    fn exact_folded_trigrams(&self) -> Option<Vec<u32>> {
        match self {
            Self::Exact { needle, .. } if needle.len() >= 3 => {
                let mut g: Vec<u32> = needle.windows(3).map(|w| pack_gram(w[0], w[1], w[2])).collect();
                g.shrink_to_fit();
                Some(g)
            }
            _ => None,
        }
    }

    fn required_trigram_sets(&self) -> Option<Vec<Vec<u32>>> {
        match self {
            Self::Exact { needle, .. } => {
                if needle.len() < 3 {
                    return None;
                }
                let mut g: Vec<u32> = needle.windows(3).map(|w| pack_gram(w[0], w[1], w[2])).collect();
                g.sort_unstable();
                g.dedup();
                Some(vec![g])
            }
            Self::Nfa { literal_branches, .. } => literal_branches.clone(),
        }
    }

    fn max_match_len_hint(&self) -> Option<usize> {
        match self {
            Self::Exact { needle, .. } => Some(needle.len()),
            Self::Nfa { max_len, .. } => *max_len,
        }
    }

    fn find_all(&self, hay: &[u8]) -> Vec<(usize, usize)> {
        match self {
            Self::Exact {
                needle,
                case_insensitive,
            } => find_exact_all(hay, needle, *case_insensitive),
            Self::Nfa { nfa, .. } => nfa.find_all(hay),
        }
    }
}

fn find_exact_all(hay: &[u8], needle: &[u8], case_insensitive: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let n = needle.len();
    if n == 0 || hay.len() < n {
        return out;
    }
    if !case_insensitive {
        let first = needle[0];
        let mut i = 0;
        let limit = hay.len() - n;
        while i <= limit {
            if hay[i] == first && &hay[i..i + n] == needle {
                out.push((i, i + n));
                i += 1; // overlapping matches preserved for exactness vs naive scan
            } else {
                i += 1;
            }
        }
    } else {
        let first = needle[0];
        let mut i = 0;
        let limit = hay.len() - n;
        while i <= limit {
            if fold_ascii(hay[i]) == first
                && hay[i..i + n]
                    .iter()
                    .zip(needle.iter())
                    .all(|(&a, &b)| fold_ascii(a) == b)
            {
                out.push((i, i + n));
                i += 1;
            } else {
                i += 1;
            }
        }
    }
    out
}

fn wildcard_to_regex(pat: &str) -> String {
    let mut out = String::with_capacity(pat.len() * 2);
    for ch in pat.chars() {
        match ch {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            '.' | '+' | '^' | '$' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            c => out.push(c),
        }
    }
    out
}

fn extract_wildcard_trigrams(pat: &str) -> Option<Vec<Vec<u32>>> {
    let mut grams = Vec::new();
    for lit in pat.split(|c| c == '*' || c == '?') {
        if lit.len() >= 3 {
            for w in lit.as_bytes().windows(3) {
                grams.push(pack_gram(w[0], w[1], w[2]));
            }
        }
    }
    if grams.is_empty() {
        None
    } else {
        grams.sort_unstable();
        grams.dedup();
        Some(vec![grams])
    }
}

/// Conservative literal extractor for regex patterns: splits top-level `|`
/// alternation into branches and collects guaranteed literal runs of len >= 3.
/// Returns `None` if ANY branch lacks a guaranteed 3-byte literal (preserving 100% recall).
fn extract_regex_literal_trigrams(pat: &str) -> Option<Vec<Vec<u32>>> {
    let branches = split_top_level_alt(pat);
    let mut result = Vec::with_capacity(branches.len());
    for br in branches {
        let mut grams = Vec::new();
        let mut cur_lit = Vec::new();
        let bytes = br.as_bytes();
        let mut i = 0;
        let mut depth = 0usize;
        let mut in_class = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_class {
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if b == b']' {
                    in_class = false;
                }
                i += 1;
                continue;
            }
            if b == b'\\' && i + 1 < bytes.len() {
                let next = bytes[i + 1];
                let lit = match next {
                    b'd' | b'w' | b's' | b'D' | b'W' | b'S' | b'b' | b'B' => None,
                    b'n' => Some(b'\n'),
                    b'r' => Some(b'\r'),
                    b't' => Some(b'\t'),
                    other => Some(other),
                };
                // Check if quantified optionally (`?` or `*` or `{0,...}`).
                let optional = is_optional_quantifier(bytes, i + 2);
                if let (Some(ch), false) = (lit, optional) {
                    cur_lit.push(ch);
                } else {
                    flush_lit_grams(&mut cur_lit, &mut grams);
                }
                i += 2;
                continue;
            }
            match b {
                b'[' => {
                    flush_lit_grams(&mut cur_lit, &mut grams);
                    in_class = true;
                    i += 1;
                }
                b'(' => {
                    flush_lit_grams(&mut cur_lit, &mut grams);
                    depth += 1;
                    i += 1;
                }
                b')' => {
                    flush_lit_grams(&mut cur_lit, &mut grams);
                    depth = depth.saturating_sub(1);
                    i += 1;
                }
                b'.' | b'^' | b'$' | b'|' | b'?' | b'*' | b'+' | b'{' | b'}' => {
                    // If `?` or `*` follows a single literal byte, pop it (not guaranteed!).
                    if (b == b'?' || b == b'*') && !cur_lit.is_empty() && depth == 0 {
                        cur_lit.pop();
                    }
                    flush_lit_grams(&mut cur_lit, &mut grams);
                    i += 1;
                }
                c if depth == 0 => {
                    if is_optional_quantifier(bytes, i + 1) {
                        flush_lit_grams(&mut cur_lit, &mut grams);
                    } else {
                        cur_lit.push(c);
                    }
                    i += 1;
                }
                _ => {
                    flush_lit_grams(&mut cur_lit, &mut grams);
                    i += 1;
                }
            }
        }
        flush_lit_grams(&mut cur_lit, &mut grams);
        if grams.is_empty() {
            return None;
        }
        grams.sort_unstable();
        grams.dedup();
        result.push(grams);
    }
    if result.is_empty() {
        None
    } else {
        Some(result)
    }
}

fn is_optional_quantifier(bytes: &[u8], pos: usize) -> bool {
    if pos >= bytes.len() {
        return false;
    }
    match bytes[pos] {
        b'?' | b'*' => true,
        b'{' => bytes[pos + 1..].first() == Some(&b'0'),
        _ => false,
    }
}

fn flush_lit_grams(cur: &mut Vec<u8>, out: &mut Vec<u32>) {
    if cur.len() >= 3 {
        for w in cur.windows(3) {
            out.push(pack_gram(w[0], w[1], w[2]));
        }
    }
    cur.clear();
}

fn split_top_level_alt(pat: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = pat.as_bytes();
    let mut depth = 0usize;
    let mut in_class = false;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if in_class {
            if b == b']' {
                in_class = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'[' => in_class = true,
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'|' if depth == 0 => {
                out.push(&pat[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&pat[start..]);
    out
}

// Minimal pure-Rust Thompson NFA (supports `.`, `*`, `+`, `?`, `|`, `(...)`,
// `[a-z]`, `[^...]`, `\d`, `\w`, `\s`, `\D`, `\W`, `\S`, `^`, `$`, `\b`, escapes).
#[derive(Clone)]
enum NfaState {
    Byte(u8),
    AnyNoNl,
    Class { neg: bool, bitmap: [u64; 4] },
    Split(usize, usize),
    AnchorStart,
    AnchorEnd,
    WordBoundary,
    Match,
}

struct Nfa {
    states: Vec<NfaState>,
    start: usize,
    case_insensitive: bool,
}

impl Nfa {
    fn compile(pattern: &str, case_insensitive: bool) -> Result<Self> {
        let mut c = NfaCompiler {
            bytes: pattern.as_bytes(),
            pos: 0,
            states: Vec::new(),
            case_insensitive,
        };
        let (start, ends) = c.parse_alt()?;
        if c.pos != c.bytes.len() {
            return Err(VaultSearchError::InvalidQuery(format!(
                "unexpected regex character at byte {}",
                c.pos
            )));
        }
        let match_id = c.states.len();
        c.states.push(NfaState::Match);
        c.patch(ends, match_id);
        Ok(Self {
            states: c.states,
            start,
            case_insensitive,
        })
    }

    fn find_all(&self, hay: &[u8]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut start = 0usize;
        while start <= hay.len() {
            if let Some(end) = self.match_longest_at(hay, start) {
                if end > start {
                    out.push((start, end));
                    start = end;
                    continue;
                }
            }
            start += 1;
        }
        out
    }

    fn match_longest_at(&self, hay: &[u8], start: usize) -> Option<usize> {
        let mut cur = Vec::with_capacity(self.states.len());
        let mut next = Vec::with_capacity(self.states.len());
        let mut seen = vec![0u32; self.states.len()];
        let mut gen = 1u32;
        self.add_state(&mut cur, &mut seen, gen, self.start, hay, start);
        let mut best = None;
        let mut pos = start;
        loop {
            if cur.iter().any(|&s| matches!(self.states[s], NfaState::Match)) {
                best = Some(pos);
            }
            if pos >= hay.len() || cur.is_empty() {
                break;
            }
            let b = hay[pos];
            let fb = if self.case_insensitive { fold_ascii(b) } else { b };
            next.clear();
            gen += 1;
            for &s in &cur {
                let matched = match &self.states[s] {
                    NfaState::Byte(target) => fb == *target,
                    NfaState::AnyNoNl => b != b'\n',
                    NfaState::Class { neg, bitmap } => {
                        let bit = ((bitmap[(fb >> 6) as usize] >> (fb & 63)) & 1) != 0;
                        let bit2 = if self.case_insensitive && b.is_ascii_alphabetic() {
                            let alt = b ^ 32;
                            ((bitmap[(alt >> 6) as usize] >> (alt & 63)) & 1) != 0
                        } else {
                            false
                        };
                        let in_set = bit || bit2;
                        if *neg { !in_set } else { in_set }
                    }
                    _ => false,
                };
                if matched {
                    self.add_state(&mut next, &mut seen, gen, s + 1, hay, pos + 1);
                }
            }
            std::mem::swap(&mut cur, &mut next);
            pos += 1;
        }
        best
    }

    fn add_state(
        &self,
        list: &mut Vec<usize>,
        seen: &mut [u32],
        gen: u32,
        s: usize,
        hay: &[u8],
        pos: usize,
    ) {
        if s >= self.states.len() || seen[s] == gen {
            return;
        }
        seen[s] = gen;
        match self.states[s] {
            NfaState::Split(a, b) => {
                self.add_state(list, seen, gen, a, hay, pos);
                self.add_state(list, seen, gen, b, hay, pos);
            }
            NfaState::AnchorStart => {
                if pos == 0 || hay[pos - 1] == b'\n' {
                    self.add_state(list, seen, gen, s + 1, hay, pos);
                }
            }
            NfaState::AnchorEnd => {
                if pos == hay.len() || hay[pos] == b'\n' {
                    self.add_state(list, seen, gen, s + 1, hay, pos);
                }
            }
            NfaState::WordBoundary => {
                let prev_w = pos > 0 && is_word_byte(hay[pos - 1]);
                let cur_w = pos < hay.len() && is_word_byte(hay[pos]);
                if prev_w != cur_w {
                    self.add_state(list, seen, gen, s + 1, hay, pos);
                }
            }
            _ => list.push(s),
        }
    }
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

struct NfaCompiler<'a> {
    bytes: &'a [u8],
    pos: usize,
    states: Vec<NfaState>,
    case_insensitive: bool,
}

enum PatchSlot {
    SplitA(usize),
    SplitB(usize),
}

impl<'a> NfaCompiler<'a> {
    fn patch(&mut self, slots: Vec<PatchSlot>, target: usize) {
        for slot in slots {
            match slot {
                PatchSlot::SplitA(i) => {
                    if let NfaState::Split(_, b) = self.states[i] {
                        self.states[i] = NfaState::Split(target, b);
                    }
                }
                PatchSlot::SplitB(i) => {
                    if let NfaState::Split(a, _) = self.states[i] {
                        self.states[i] = NfaState::Split(a, target);
                    }
                }
            }
        }
    }

    fn parse_alt(&mut self) -> Result<(usize, Vec<PatchSlot>)> {
        let mut lhs = self.parse_concat()?;
        while self.pos < self.bytes.len() && self.bytes[self.pos] == b'|' {
            self.pos += 1;
            let rhs = self.parse_concat()?;
            let sp = self.states.len();
            self.states.push(NfaState::Split(lhs.0, rhs.0));
            lhs.1.extend(rhs.1);
            lhs.0 = sp;
        }
        Ok(lhs)
    }

    fn parse_concat(&mut self) -> Result<(usize, Vec<PatchSlot>)> {
        let mut first: Option<usize> = None;
        let mut pending: Vec<PatchSlot> = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'|' || b == b')' {
                break;
            }
            let (s, e) = self.parse_repeat()?;
            if first.is_none() {
                first = Some(s);
            } else {
                self.patch(pending, s);
            }
            pending = e;
        }
        match first {
            Some(s) => Ok((s, pending)),
            None => {
                // Empty branch: emit dummy split jumping to next state.
                let sp = self.states.len();
                self.states.push(NfaState::Split(sp + 1, sp + 1));
                Ok((sp, vec![PatchSlot::SplitA(sp), PatchSlot::SplitB(sp)]))
            }
        }
    }

    fn parse_repeat(&mut self) -> Result<(usize, Vec<PatchSlot>)> {
        let (atom_s, atom_e) = self.parse_atom()?;
        if self.pos >= self.bytes.len() {
            return Ok((atom_s, atom_e));
        }
        match self.bytes[self.pos] {
            b'?' => {
                self.pos += 1;
                let sp = self.states.len();
                self.states.push(NfaState::Split(atom_s, usize::MAX));
                let mut outs = atom_e;
                outs.push(PatchSlot::SplitB(sp));
                Ok((sp, outs))
            }
            b'*' => {
                self.pos += 1;
                let sp = self.states.len();
                self.states.push(NfaState::Split(atom_s, usize::MAX));
                self.patch(atom_e, sp);
                Ok((sp, vec![PatchSlot::SplitB(sp)]))
            }
            b'+' => {
                self.pos += 1;
                let sp = self.states.len();
                self.states.push(NfaState::Split(atom_s, usize::MAX));
                self.patch(atom_e, sp);
                Ok((atom_s, vec![PatchSlot::SplitB(sp)]))
            }
            _ => Ok((atom_s, atom_e)),
        }
    }

    fn parse_atom(&mut self) -> Result<(usize, Vec<PatchSlot>)> {
        let b = self.bytes[self.pos];
        self.pos += 1;
        match b {
            b'(' => {
                let inner = self.parse_alt()?;
                if self.pos >= self.bytes.len() || self.bytes[self.pos] != b')' {
                    return Err(VaultSearchError::InvalidQuery("unclosed '(' in regex".into()));
                }
                self.pos += 1;
                Ok(inner)
            }
            b'.' => Ok(self.emit_single(NfaState::AnyNoNl)),
            b'^' => Ok(self.emit_single(NfaState::AnchorStart)),
            b'$' => Ok(self.emit_single(NfaState::AnchorEnd)),
            b'[' => Ok(self.parse_class()?),
            b'\\' => {
                if self.pos >= self.bytes.len() {
                    return Err(VaultSearchError::InvalidQuery("dangling '\\' in regex".into()));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                let st = match esc {
                    b'd' => NfaState::Class { neg: false, bitmap: digit_bitmap() },
                    b'D' => NfaState::Class { neg: true, bitmap: digit_bitmap() },
                    b'w' => NfaState::Class { neg: false, bitmap: word_bitmap() },
                    b'W' => NfaState::Class { neg: true, bitmap: word_bitmap() },
                    b's' => NfaState::Class { neg: false, bitmap: space_bitmap() },
                    b'S' => NfaState::Class { neg: true, bitmap: space_bitmap() },
                    b'b' => NfaState::WordBoundary,
                    b'n' => NfaState::Byte(b'\n'),
                    b'r' => NfaState::Byte(b'\r'),
                    b't' => NfaState::Byte(b'\t'),
                    other => NfaState::Byte(if self.case_insensitive { fold_ascii(other) } else { other }),
                };
                Ok(self.emit_single(st))
            }
            other => {
                let c = if self.case_insensitive { fold_ascii(other) } else { other };
                Ok(self.emit_single(NfaState::Byte(c)))
            }
        }
    }

    fn emit_single(&mut self, st: NfaState) -> (usize, Vec<PatchSlot>) {
        let s = self.states.len();
        self.states.push(st);
        let jump = self.states.len();
        self.states.push(NfaState::Split(usize::MAX, usize::MAX));
        // Split(target, target) acts as an unconditional patchable edge.
        (s, vec![PatchSlot::SplitA(jump), PatchSlot::SplitB(jump)])
    }

    fn parse_class(&mut self) -> Result<(usize, Vec<PatchSlot>)> {
        let mut neg = false;
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'^' {
            neg = true;
            self.pos += 1;
        }
        let mut bitmap = [0u64; 4];
        let mut first = true;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b']' && !first {
                self.pos += 1;
                return Ok(self.emit_single(NfaState::Class { neg, bitmap }));
            }
            first = false;
            let lo = self.read_class_byte()?;
            if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'-'
                && self.bytes[self.pos + 1] != b']'
            {
                self.pos += 1;
                let hi = self.read_class_byte()?;
                for ch in lo..=hi {
                    set_bit(&mut bitmap, ch);
                }
            } else {
                set_bit(&mut bitmap, lo);
            }
        }
        Err(VaultSearchError::InvalidQuery("unclosed '[' in regex".into()))
    }

    fn read_class_byte(&mut self) -> Result<u8> {
        let b = self.bytes[self.pos];
        self.pos += 1;
        if b == b'\\' {
            if self.pos >= self.bytes.len() {
                return Err(VaultSearchError::InvalidQuery("dangling '\\' in class".into()));
            }
            let e = self.bytes[self.pos];
            self.pos += 1;
            Ok(match e {
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                other => other,
            })
        } else {
            Ok(b)
        }
    }
}

#[inline]
fn set_bit(bm: &mut [u64; 4], b: u8) {
    bm[(b >> 6) as usize] |= 1u64 << (b & 63);
}

fn digit_bitmap() -> [u64; 4] {
    let mut bm = [0u64; 4];
    for c in b'0'..=b'9' {
        set_bit(&mut bm, c);
    }
    bm
}

fn word_bitmap() -> [u64; 4] {
    let mut bm = [0u64; 4];
    for c in b'0'..=b'9' { set_bit(&mut bm, c); }
    for c in b'a'..=b'z' { set_bit(&mut bm, c); }
    for c in b'A'..=b'Z' { set_bit(&mut bm, c); }
    set_bit(&mut bm, b'_');
    bm
}

fn space_bitmap() -> [u64; 4] {
    let mut bm = [0u64; 4];
    for &c in &[b' ', b'\t', b'\n', b'\r', 0x0b, 0x0c] {
        set_bit(&mut bm, c);
    }
    bm
}

// ---------------------------------------------------------------------------
// Filtering, line numbers, snippet extraction
// ---------------------------------------------------------------------------

fn path_and_time_match(fv: &FileVersion, filter: &SearchFilter) -> bool {
    if let Some(ref pfx) = filter.path_prefix {
        if !fv.path.starts_with(pfx.as_str()) {
            return false;
        }
    }
    if let Some(ref glob) = filter.path_glob {
        if !simple_glob_match(glob.as_bytes(), fv.path.as_bytes()) {
            return false;
        }
    }
    if let Some(lo) = filter.min_mtime {
        if fv.mtime < lo {
            return false;
        }
    }
    if let Some(hi) = filter.max_mtime {
        if fv.mtime > hi {
            return false;
        }
    }
    true
}

fn simple_glob_match(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut match_t = 0usize;
    while ti < text.len() {
        if pi < pat.len() && (pat[pi] == b'?' || pat[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star = Some(pi);
            match_t = ti;
            pi += 1;
        } else if let Some(sp) = star {
            pi = sp + 1;
            match_t += 1;
            ti = match_t;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn count_newlines(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&b| b == b'\n').count()
}

fn build_line_starts(bytes: &[u8]) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            starts.push(i + 1);
        }
    }
    starts
}

fn line_and_col(line_starts: &[usize], byte_off: usize) -> (usize, usize) {
    let idx = match line_starts.binary_search(&byte_off) {
        Ok(i) => i,
        Err(i) => i.saturating_sub(1),
    };
    (idx + 1, byte_off - line_starts[idx] + 1)
}

fn extract_snippet(bytes: &[u8], mstart: usize, mend: usize, ctx: usize) -> String {
    let mut lo = mstart.saturating_sub(ctx);
    let mut hi = mend.saturating_add(ctx).min(bytes.len());
    // Tighten to enclosing line boundaries when nearby so snippets stay compact.
    if let Some(nl) = bytes[lo..mstart].iter().rposition(|&b| b == b'\n') {
        lo = lo + nl + 1;
    }
    if let Some(nl) = bytes[mend..hi].iter().position(|&b| b == b'\n') {
        hi = mend + nl;
    }
    String::from_utf8_lossy(&bytes[lo..hi])
        .trim_end_matches('\r')
        .to_string()
}

// ---------------------------------------------------------------------------
// PVSI\x01 & PVSL\x01 binary codecs (little-endian, delta+varint postings, CRC32C)
// ---------------------------------------------------------------------------

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn decode_varint(r: &mut Cur<'_>) -> Result<u64> {
    let mut shift = 0u32;
    let mut acc = 0u64;
    loop {
        if shift >= 64 {
            return Err(VaultSearchError::CorruptIndex("varint overflow".into()));
        }
        let b = r.u8()?;
        acc |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(acc);
        }
        shift += 7;
    }
}

fn encode_delta_u32_list(ids: &[u32], out: &mut Vec<u8>) {
    encode_varint(ids.len() as u64, out);
    let mut prev = 0u32;
    for &id in ids {
        encode_varint((id.wrapping_sub(prev)) as u64, out);
        prev = id;
    }
}

fn decode_delta_u32_list(r: &mut Cur<'_>) -> Result<Vec<u32>> {
    let n = decode_varint(r)? as usize;
    let mut out = Vec::with_capacity(n.min(65536));
    let mut cur = 0u32;
    for _ in 0..n {
        let d = decode_varint(r)? as u32;
        cur = cur.wrapping_add(d);
        out.push(cur);
    }
    Ok(out)
}

fn encode_chunk_rec(c: &ChunkRecord, out: &mut Vec<u8>) {
    out.extend_from_slice(&c.sha256);
    out.extend_from_slice(&c.pack_id);
    out.extend_from_slice(&c.raw_len.to_le_bytes());
    out.extend_from_slice(&c.line_count.to_le_bytes());
    out.push(c.flags);
    out.extend_from_slice(&c.rep_ver_id.to_le_bytes());
    out.extend_from_slice(&c.rep_chunk_idx.to_le_bytes());
    out.extend_from_slice(&c.fm_offset.to_le_bytes());
    out.extend_from_slice(&c.fm_len.to_le_bytes());
    out.extend_from_slice(&c.fm_crc32c.to_le_bytes());
}

fn decode_chunk_rec(r: &mut Cur<'_>) -> Result<ChunkRecord> {
    Ok(ChunkRecord {
        sha256: r.h32()?,
        pack_id: r.h32()?,
        raw_len: r.u64()?,
        line_count: r.u32()?,
        flags: r.u8()?,
        rep_ver_id: r.u32()?,
        rep_chunk_idx: r.u32()?,
        fm_offset: r.u64()?,
        fm_len: r.u32()?,
        fm_crc32c: r.u32()?,
    })
}

fn encode_file_ver(fv: &FileVersion, out: &mut Vec<u8>) -> Result<()> {
    let plen = u16::try_from(fv.path.len())
        .map_err(|_| VaultSearchError::InvalidQuery("path exceeds u16".into()))?;
    out.extend_from_slice(&plen.to_le_bytes());
    out.extend_from_slice(fv.path.as_bytes());
    out.extend_from_slice(&fv.file_sha256);
    out.extend_from_slice(&fv.size.to_le_bytes());
    out.extend_from_slice(&fv.mtime.to_le_bytes());
    out.push(if fv.is_peeled { 1 } else { 0 });
    encode_varint(fv.refs.len() as u64, out);
    for rf in &fv.refs {
        encode_varint(rf.chunk_id as u64, out);
        encode_varint(rf.start_offset, out);
        encode_varint(rf.start_line as u64, out);
    }
    Ok(())
}

fn decode_file_ver(r: &mut Cur<'_>) -> Result<FileVersion> {
    let plen = r.u16()? as usize;
    let pbytes = r.take(plen)?;
    let path = std::str::from_utf8(pbytes)
        .map_err(|_| VaultSearchError::CorruptIndex("invalid utf8 path".into()))?
        .to_string();
    let file_sha256 = r.h32()?;
    let size = r.u64()?;
    let mtime = r.u64()?;
    let is_peeled = r.u8()? != 0;
    let rc = decode_varint(r)? as usize;
    let mut refs = Vec::with_capacity(rc.min(4096));
    for _ in 0..rc {
        refs.push(ChunkRefPos {
            chunk_id: decode_varint(r)? as u32,
            start_offset: decode_varint(r)?,
            start_line: decode_varint(r)? as u32,
        });
    }
    Ok(FileVersion {
        path,
        file_sha256,
        size,
        mtime,
        is_peeled,
        refs,
    })
}

fn encode_snap(s: &SnapshotRecord, out: &mut Vec<u8>) {
    out.extend_from_slice(&s.id);
    match s.parent_idx {
        Some(pi) => {
            out.push(1);
            out.extend_from_slice(&pi.to_le_bytes());
        }
        None => {
            out.push(0);
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    out.extend_from_slice(&s.seq.to_le_bytes());
    out.extend_from_slice(&s.max_mtime.to_le_bytes());
    let lbytes = s.label.as_bytes();
    let llen = lbytes.len().min(u16::MAX as usize) as u16;
    out.extend_from_slice(&llen.to_le_bytes());
    out.extend_from_slice(&lbytes[..llen as usize]);
    encode_delta_u32_list(&s.removed_ver_ids, out);
    encode_delta_u32_list(&s.added_ver_ids, out);
}

fn decode_snap(r: &mut Cur<'_>) -> Result<SnapshotRecord> {
    let id = r.h32()?;
    let has_parent = r.u8()? != 0;
    let pi = r.u32()?;
    let parent_idx = if has_parent { Some(pi) } else { None };
    let seq = r.u64()?;
    let max_mtime = r.u64()?;
    let llen = r.u16()? as usize;
    let label = std::str::from_utf8(r.take(llen)?)
        .map_err(|_| VaultSearchError::CorruptIndex("invalid utf8 label".into()))?
        .to_string();
    let removed_ver_ids = decode_delta_u32_list(r)?;
    let added_ver_ids = decode_delta_u32_list(r)?;
    Ok(SnapshotRecord {
        id,
        parent_idx,
        seq,
        max_mtime,
        label,
        removed_ver_ids,
        added_ver_ids,
    })
}

fn encode_seam(s: &SeamRecord, out: &mut Vec<u8>) {
    out.extend_from_slice(&s.prev_chunk_id.to_le_bytes());
    out.extend_from_slice(&s.next_chunk_id.to_le_bytes());
    let g0 = s.grams[0].unwrap_or(u32::MAX);
    let g1 = s.grams[1].unwrap_or(u32::MAX);
    out.extend_from_slice(&g0.to_le_bytes());
    out.extend_from_slice(&g1.to_le_bytes());
    out.extend_from_slice(&s.rep_ver_id.to_le_bytes());
    out.extend_from_slice(&s.rep_prev_idx.to_le_bytes());
}

fn decode_seam(r: &mut Cur<'_>) -> Result<SeamRecord> {
    let prev_chunk_id = r.u32()?;
    let next_chunk_id = r.u32()?;
    let g0 = r.u32()?;
    let g1 = r.u32()?;
    Ok(SeamRecord {
        prev_chunk_id,
        next_chunk_id,
        grams: [
            if g0 == u32::MAX { None } else { Some(g0) },
            if g1 == u32::MAX { None } else { Some(g1) },
        ],
        rep_ver_id: r.u32()?,
        rep_prev_idx: r.u32()?,
    })
}

fn encode_pvsi(idx: &VaultSearchIndex) -> Result<Vec<u8>> {
    let mut payload = Vec::with_capacity(256 + idx.chunks.len() * 88);
    for c in &idx.chunks {
        encode_chunk_rec(c, &mut payload);
    }
    for fv in &idx.file_versions {
        encode_file_ver(fv, &mut payload)?;
    }
    for s in &idx.snapshots {
        encode_snap(s, &mut payload);
    }
    for sm in &idx.seams {
        encode_seam(sm, &mut payload);
    }
    for (&g, list) in &idx.chunk_postings {
        payload.extend_from_slice(&g.to_le_bytes());
        encode_delta_u32_list(list, &mut payload);
    }
    for (&g, list) in &idx.seam_postings {
        payload.extend_from_slice(&g.to_le_bytes());
        encode_delta_u32_list(list, &mut payload);
    }

    // Never-bloat PZS\x07 compression of the metadata + posting payload.
    let (flags, stored_payload): (u16, Vec<u8>) = if payload.len() >= 1024 {
        let comp = prism_lzx::v7::compress(&payload, 1);
        if 4 + comp.len() < payload.len() {
            let mut framed = Vec::with_capacity(4 + comp.len());
            framed.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            framed.extend_from_slice(&comp);
            (PVSI_FLAG_COMPRESSED_BODY, framed)
        } else {
            (0, payload)
        }
    } else {
        (0, payload)
    };

    let mut body = Vec::with_capacity(72 + stored_payload.len() + 36);
    body.extend_from_slice(PVSI_MAGIC);
    body.push(1u8); // PVSI_VERSION
    body.push(match idx.config.mode {
        VaultSearchMode::SidecarTrigram => 0,
        VaultSearchMode::UnifiedFmIndex => 1,
    });
    body.extend_from_slice(&flags.to_le_bytes());
    match idx.indexed_head {
        Some(h) => {
            body.extend_from_slice(&1u32.to_le_bytes());
            body.extend_from_slice(&h);
        }
        None => {
            body.extend_from_slice(&0u32.to_le_bytes());
            body.extend_from_slice(&[0u8; 32]);
        }
    }
    body.extend_from_slice(&(idx.chunks.len() as u32).to_le_bytes());
    body.extend_from_slice(&(idx.file_versions.len() as u32).to_le_bytes());
    body.extend_from_slice(&(idx.snapshots.len() as u32).to_le_bytes());
    body.extend_from_slice(&(idx.seams.len() as u32).to_le_bytes());
    body.extend_from_slice(&(idx.chunk_postings.len() as u32).to_le_bytes());
    body.extend_from_slice(&(idx.seam_postings.len() as u32).to_le_bytes());
    body.extend_from_slice(&stored_payload);

    let crc = crc32c(&body);
    let hash = sha256(&body);
    body.extend_from_slice(&crc.to_le_bytes());
    body.extend_from_slice(&hash);
    Ok(body)
}

fn decode_pvsi(
    bytes: &[u8],
    root: PathBuf,
    config: VaultSearchConfig,
    encryption_key: Option<VaultKey>,
) -> Result<VaultSearchIndex> {
    if bytes.len() < 72 + 36 {
        return Err(VaultSearchError::CorruptIndex("PVSI file truncated".into()));
    }
    let body_len = bytes.len() - 36;
    let body = &bytes[..body_len];
    let footer = &bytes[body_len..];
    if &body[..8] != PVSI_MAGIC {
        return Err(VaultSearchError::CorruptIndex("bad PVSI magic".into()));
    }
    let want_crc = u32::from_le_bytes(footer[..4].try_into().unwrap());
    if crc32c(body) != want_crc {
        return Err(VaultSearchError::CorruptIndex("PVSI CRC32C mismatch".into()));
    }
    let want_sha: [u8; 32] = footer[4..36].try_into().unwrap();
    if sha256(body) != want_sha {
        return Err(VaultSearchError::CorruptIndex("PVSI SHA-256 mismatch".into()));
    }

    let mut hdr = Cur::new(&body[8..]);
    let ver = hdr.u8()?;
    if ver != 1u8 {
        return Err(VaultSearchError::CorruptIndex(format!("unsupported PVSI version {ver}")));
    }
    let mode_byte = hdr.u8()?;
    let on_disk_mode = match mode_byte {
        0 => VaultSearchMode::SidecarTrigram,
        1 => VaultSearchMode::UnifiedFmIndex,
        other => {
            return Err(VaultSearchError::CorruptIndex(format!(
                "unsupported PVSI mode {other}"
            )))
        }
    };
    let flags = hdr.u16()?;
    if flags & !PVSI_FLAG_COMPRESSED_BODY != 0 {
        return Err(VaultSearchError::CorruptIndex("unknown PVSI flags".into()));
    }
    let has_head = hdr.u32()? != 0;
    let head = hdr.h32()?;
    let chunk_count = hdr.u32()? as usize;
    let fv_count = hdr.u32()? as usize;
    let snap_count = hdr.u32()? as usize;
    let seam_count = hdr.u32()? as usize;
    let cp_count = hdr.u32()? as usize;
    let sp_count = hdr.u32()? as usize;

    let raw_payload_owned: Vec<u8>;
    let payload_slice: &[u8] = if flags & PVSI_FLAG_COMPRESSED_BODY != 0 {
        let raw_len = hdr.u32()? as usize;
        if raw_len > MAX_PVSI_BODY_BYTES {
            return Err(VaultSearchError::CorruptIndex("PVSI body exceeds limit".into()));
        }
        let comp = hdr.take(body_len - hdr.pos - 8)?;
        raw_payload_owned = prism_lzx::v7::decompress(comp, raw_len)
            .map_err(|e| VaultSearchError::CorruptIndex(format!("PVSI decompress failed: {e}")))?;
        if raw_payload_owned.len() != raw_len {
            return Err(VaultSearchError::CorruptIndex("PVSI raw_len mismatch".into()));
        }
        &raw_payload_owned
    } else {
        &body[72..]
    };
    let mut r = Cur::new(payload_slice);

    let mut cfg = config;
    cfg.mode = on_disk_mode;
    let mut idx = VaultSearchIndex::empty(root, cfg, encryption_key);
    idx.indexed_head = if has_head { Some(head) } else { None };
    idx.chunks.reserve(chunk_count);
    for _ in 0..chunk_count {
        idx.chunks.push(decode_chunk_rec(&mut r)?);
    }
    idx.file_versions.reserve(fv_count);
    for _ in 0..fv_count {
        idx.file_versions.push(decode_file_ver(&mut r)?);
    }
    idx.snapshots.reserve(snap_count);
    for _ in 0..snap_count {
        idx.snapshots.push(decode_snap(&mut r)?);
    }
    idx.seams.reserve(seam_count);
    for _ in 0..seam_count {
        idx.seams.push(decode_seam(&mut r)?);
    }
    for _ in 0..cp_count {
        let g = r.u32()?;
        let list = decode_delta_u32_list(&mut r)?;
        idx.chunk_postings.insert(g, list);
    }
    for _ in 0..sp_count {
        let g = r.u32()?;
        let list = decode_delta_u32_list(&mut r)?;
        idx.seam_postings.insert(g, list);
    }
    if !r.is_eof() {
        return Err(VaultSearchError::CorruptIndex("trailing bytes in PVSI body".into()));
    }
    Ok(idx)
}

fn encode_wal_delta(d: &WalDeltaRecord) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    encode_snap(&d.snapshot, &mut out);
    encode_varint(d.new_chunks.len() as u64, &mut out);
    for (cid, c) in &d.new_chunks {
        encode_varint(*cid as u64, &mut out);
        encode_chunk_rec(c, &mut out);
    }
    encode_varint(d.new_file_versions.len() as u64, &mut out);
    for (vid, fv) in &d.new_file_versions {
        encode_varint(*vid as u64, &mut out);
        let _ = encode_file_ver(fv, &mut out);
    }
    encode_varint(d.new_seams.len() as u64, &mut out);
    for (sid, s) in &d.new_seams {
        encode_varint(*sid as u64, &mut out);
        encode_seam(s, &mut out);
    }
    encode_varint(d.chunk_trigrams.len() as u64, &mut out);
    for (cid, grams) in &d.chunk_trigrams {
        encode_varint(*cid as u64, &mut out);
        encode_delta_u32_list(grams, &mut out);
    }
    encode_varint(d.seam_trigrams.len() as u64, &mut out);
    for (sid, grams) in &d.seam_trigrams {
        encode_varint(*sid as u64, &mut out);
        encode_delta_u32_list(grams, &mut out);
    }
    out
}

fn decode_and_apply_wal_delta(payload: &[u8], idx: &mut VaultSearchIndex) -> Result<()> {
    let mut r = Cur::new(payload);
    let snap = decode_snap(&mut r)?;
    let nc = decode_varint(&mut r)? as usize;
    let mut new_chunks = Vec::with_capacity(nc);
    for _ in 0..nc {
        new_chunks.push((decode_varint(&mut r)? as u32, decode_chunk_rec(&mut r)?));
    }
    let nf = decode_varint(&mut r)? as usize;
    let mut new_fvs = Vec::with_capacity(nf);
    for _ in 0..nf {
        new_fvs.push((decode_varint(&mut r)? as u32, decode_file_ver(&mut r)?));
    }
    let ns = decode_varint(&mut r)? as usize;
    let mut new_seams = Vec::with_capacity(ns);
    for _ in 0..ns {
        new_seams.push((decode_varint(&mut r)? as u32, decode_seam(&mut r)?));
    }
    let nct = decode_varint(&mut r)? as usize;
    let mut cts = Vec::with_capacity(nct);
    for _ in 0..nct {
        cts.push((decode_varint(&mut r)? as u32, decode_delta_u32_list(&mut r)?));
    }
    let nst = decode_varint(&mut r)? as usize;
    let mut sts = Vec::with_capacity(nst);
    for _ in 0..nst {
        sts.push((decode_varint(&mut r)? as u32, decode_delta_u32_list(&mut r)?));
    }
    if !r.is_eof() {
        return Err(VaultSearchError::CorruptIndex("trailing bytes in WAL record".into()));
    }

    // Skip duplicate already-applied snapshot record cleanly (checked directly
    // against `idx.snapshots` because derived maps rebuild after WAL replay).
    if idx.snapshots.iter().any(|s| s.id == snap.id) {
        return Ok(());
    }
    // Validate sequential IDs strictly before mutating state.
    for (i, &(cid, _)) in new_chunks.iter().enumerate() {
        if cid as usize != idx.chunks.len() + i {
            return Err(VaultSearchError::CorruptIndex("non-sequential WAL chunk id".into()));
        }
    }
    for (i, &(vid, _)) in new_fvs.iter().enumerate() {
        if vid as usize != idx.file_versions.len() + i {
            return Err(VaultSearchError::CorruptIndex("non-sequential WAL file_ver id".into()));
        }
    }
    for (i, &(sid, _)) in new_seams.iter().enumerate() {
        if sid as usize != idx.seams.len() + i {
            return Err(VaultSearchError::CorruptIndex("non-sequential WAL seam id".into()));
        }
    }
    for (_, c) in new_chunks {
        idx.chunks.push(c);
    }
    for (_, fv) in new_fvs {
        idx.file_versions.push(fv);
    }
    for (_, s) in new_seams {
        idx.seams.push(s);
    }
    for (cid, grams) in cts {
        for g in grams {
            push_unique_sorted(idx.chunk_postings.entry(g).or_default(), cid);
        }
    }
    for (sid, grams) in sts {
        for g in grams {
            push_unique_sorted(idx.seam_postings.entry(g).or_default(), sid);
        }
    }
    idx.indexed_head = Some(snap.id);
    idx.snapshots.push(snap);
    Ok(())
}

/// Replay valid CRC32C-verified (`PVSL`) or AEAD-authenticated (`PVSE`) records
/// from `index.wal`; truncate any torn tail while failing loudly on key mismatches.
fn replay_wal(
    wal_path: &Path,
    idx: &mut VaultSearchIndex,
    key: Option<&VaultKey>,
) -> Result<(u64, usize, usize, usize)> {
    let raw = fs::read(wal_path)?;
    let bytes_read = raw.len() as u64;
    let mut pos = 0usize;
    let mut crc_checks = 0usize;
    let mut recs = 0usize;
    let mut truncated = 0usize;

    while pos < raw.len() {
        if pos + 12 > raw.len() {
            truncated = 1;
            break;
        }
        let magic = &raw[pos..pos + 8];
        if magic == PVSE_MAGIC {
            let Some(k) = key else {
                return Err(VaultSearchError::KeyError(
                    "search WAL is PVAE-encrypted; supply vault encryption_key".into(),
                ));
            };
            let len = u32::from_le_bytes(raw[pos + 8..pos + 12].try_into().unwrap());
            if len > MAX_WAL_RECORD_BYTES {
                truncated = 1;
                break;
            }
            let end = pos + 12 + len as usize;
            if end > raw.len() {
                truncated = 1;
                break;
            }
            let sealed = &raw[pos + 12..end];
            let Ok(payload) = crypto::open(k, &pvsl_aad(recs as u64), sealed) else {
                // Distinguish a torn/flipped tail record from wrong key: if no
                // record has decrypted yet, surface `KeyError` loudly; otherwise
                // treat corrupted trailing bytes as a torn tail!
                if recs == 0 {
                    return Err(VaultSearchError::KeyError(
                        "PVSE WAL authentication failed (wrong key or tampered first record)".into(),
                    ));
                }
                truncated = 1;
                break;
            };
            crc_checks += 1;
            if decode_and_apply_wal_delta(&payload, idx).is_err() {
                truncated = 1;
                break;
            }
            recs += 1;
            pos = end;
        } else if magic == PVSL_MAGIC {
            if key.is_some() {
                return Err(VaultSearchError::KeyError(
                    "plaintext PVSL WAL record found for encrypted vault".into(),
                ));
            }
            let len = u32::from_le_bytes(raw[pos + 8..pos + 12].try_into().unwrap());
            if len > MAX_WAL_RECORD_BYTES {
                truncated = 1;
                break;
            }
            let end = pos + 12 + len as usize + 4;
            if end > raw.len() {
                truncated = 1;
                break;
            }
            let payload = &raw[pos + 12..pos + 12 + len as usize];
            let want_crc = u32::from_le_bytes(raw[end - 4..end].try_into().unwrap());
            if crc32c(payload) != want_crc {
                truncated = 1;
                break;
            }
            crc_checks += 1;
            if decode_and_apply_wal_delta(payload, idx).is_err() {
                truncated = 1;
                break;
            }
            recs += 1;
            pos = end;
        } else {
            truncated = 1;
            break;
        }
    }

    if truncated > 0 {
        let mut f = OpenOptions::new().write(true).open(wal_path)?;
        f.set_len(pos as u64)?;
        f.seek(SeekFrom::End(0))?;
    }
    Ok((bytes_read, crc_checks, truncated, recs))
}

struct Cur<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cur<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn is_eof(&self) -> bool {
        self.pos == self.buf.len()
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| VaultSearchError::CorruptIndex("cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(VaultSearchError::CorruptIndex("unexpected EOF".into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn h32(&mut self) -> Result<[u8; 32]> {
        let mut out = [0u8; 32];
        out.copy_from_slice(self.take(32)?);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// File durability & hex helpers
// ---------------------------------------------------------------------------

fn file_len(p: &Path) -> u64 {
    fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

fn sync_file_by_mode(f: &File, mode: SearchDurability) -> std::io::Result<()> {
    match mode {
        SearchDurability::Buffered => Ok(()),
        SearchDurability::SyncData => f.sync_data(),
        SearchDurability::FullFsync => f.sync_all(),
    }
}

fn write_atomic_durability(dest: &Path, bytes: &[u8], mode: SearchDurability) -> Result<()> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let fname = dest
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "pvsi".into());
    let tmp = dest.with_file_name(format!(".{fname}.tmp-{}-{seq}", std::process::id()));
    let mut f = File::create(&tmp)?;
    f.write_all(bytes)?;
    sync_file_by_mode(&f, mode)?;
    drop(f);
    fs::rename(&tmp, dest)?;
    if matches!(mode, SearchDurability::FullFsync) {
        if let Some(parent) = dest.parent() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
    }
    Ok(())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn decode_hex64(s: &str) -> Result<[u8; 32]> {
    if s.len() != 64 {
        return Err(VaultSearchError::CorruptIndex(format!("invalid hex64 length: {}", s.len())));
    }
    let mut out = [0u8; 32];
    let b = s.as_bytes();
    for i in 0..32 {
        let hi = hex_val(b[i * 2])?;
        let lo = hex_val(b[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_val(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(VaultSearchError::CorruptIndex("invalid hex digit".into())),
    }
}

fn verify_chunk_bytes(bytes: &[u8], want_sha: &[u8; 32], want_len: u64, path: &str) -> Result<()> {
    if bytes.len() as u64 != want_len {
        return Err(VaultSearchError::Integrity(format!(
            "chunk length mismatch for {path:?}: got {}, want {want_len}",
            bytes.len()
        )));
    }
    let got = sha256(bytes);
    if &got != want_sha {
        return Err(VaultSearchError::Integrity(format!(
            "chunk SHA-256 mismatch for {path:?}"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Compact pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() + 8) % 64 != 0 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}
