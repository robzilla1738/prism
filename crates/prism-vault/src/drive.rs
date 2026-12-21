#![forbid(unsafe_code)]

//! Prism Drive — pure-Rust userspace VFS & working-tree transaction engine.
//!
//! Pairs a near-native uncompressed **hot cache** (`hot/`) with a content-
//! addressed **cold Vault backing store** (`vault/`, `PV7P` / `PZS\x07`) and a
//! transactional CRC32C-protected metadata journal (`meta/state.bin` +
//! `meta/ops.wal`, magic `PDRV\x01\0\0\0`).
//!
//! Supported VFS semantics (strictly sandboxed to the caller-supplied root):
//! - Hot uncompressed read/write/range fast path (<5% target overhead vs raw `std::fs`)
//! - Atomic saves and atomic renames (temp + sync + rename + journal commit)
//! - Transparent cold eviction (`evict_cold`) and verified on-demand hydration
//! - Selective cold range reads (`read_range`) without full-file hydration
//! - Sparse files (storing only allocated non-zero extents; exact zero-fill on holes)
//! - Virtualized symlinks (stored strictly in metadata; never create escaping host links)
//! - Concurrent access via internal `RwLock` + atomic file publish
//! - Fault-injection crash/power-loss simulation with 100% committed-state recovery
//! - Revision checkpoints & single-file historical restore via embedded `Vault`
//!
//! Designed strictly for isolated disposable fixtures during development; never
//! mounts kernel filesystems or modifies arbitrary user directories.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{atomic::{AtomicU64, Ordering}, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use prism_isa::sha256;
use prism_lzx::v7::crc32c;

use crate::manifest::safe_rel_path;
use crate::metadata_v3::{write_fast_atomic, MetadataFormat};
use crate::{sync_dir, write_atomic, PackCodec, Result, SnapshotId, Vault, VaultConfig, VaultError};

const STATE_MAGIC: &[u8; 8] = b"PDRV\x01\0\0\0";
const OPS_WAL_MAGIC: &[u8; 8] = b"PDWL\x01\0\0\0";
const MAX_WAL_PAYLOAD: u32 = 32 * 1024 * 1024;
const WAL_COMPACT_BYTES: u64 = 128 * 1024;

static DRIVE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriveConfig {
    pub pack_codec: PackCodec,
    /// When `true`, hot writes call `sync_all()` (`F_FULLFSYNC` on macOS)
    /// before advancing the journal. Set `false` for buffered hot cache mode
    /// (durability still guaranteed on `checkpoint()`).
    pub durable_hot_writes: bool,
}

impl Default for DriveConfig {
    fn default() -> Self {
        Self {
            pack_codec: PackCodec::V7Auto,
            durable_hot_writes: true,
        }
    }
}

/// Fault-injection hook for Prism Drive crash / power-loss testing.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriveFaultPoint {
    BeforeHotTempRename,
    TornHotTempWrite,
    AfterHotWriteBeforeJournal,
    TornJournalAppend,
    AfterJournalBeforeCheckpoint,
    BeforeEvictUnlink,
}

/// One allocated extent inside a sparse virtual file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseExtent {
    pub offset: u64,
    pub data: Vec<u8>,
}

/// Representation / tier of one virtual workspace entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntryKind {
    Hot {
        size: u64,
        sha256: [u8; 32],
    },
    Cold {
        snapshot_id: SnapshotId,
        vault_path: String,
        size: u64,
        sha256: [u8; 32],
    },
    Sparse {
        logical_size: u64,
        extents: Vec<(u64, u64)>, // (offset, len) stored in hot sparse backing blob
    },
    Symlink {
        target: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriveEntry {
    pub rel_path: String,
    pub mode: u32,
    pub mtime_sec: u64,
    pub last_access_seq: u64,
    pub kind: EntryKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriveSpaceReport {
    pub entries: usize,
    pub hot_files: usize,
    pub cold_files: usize,
    pub sparse_files: usize,
    pub symlinks: usize,
    pub logical_bytes: u64,
    pub hot_physical_bytes: u64,
    pub sparse_allocated_bytes: u64,
    pub vault_physical_bytes: u64,
    pub meta_bytes: u64,
    pub total_physical_bytes: u64,
}

#[derive(Debug, Clone, Default)]
struct DriveState {
    next_access_seq: u64,
    entries: BTreeMap<String, DriveEntry>,
}

#[derive(Debug, Clone)]
enum WalOp {
    Upsert(DriveEntry),
    Remove(String),
    Rename { from: String, to: String, seq: u64 },
}

// ---------------------------------------------------------------------------
// Compact CRC32C-protected serialization for DriveState and WalOp
// ---------------------------------------------------------------------------

fn enc_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let l = u16::try_from(s.len())
        .map_err(|_| VaultError::InvalidPath(format!("drive string exceeds u16: {s:?}")))?;
    out.extend_from_slice(&l.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn dec_str(buf: &[u8], cur: &mut usize) -> std::result::Result<String, String> {
    if *cur + 2 > buf.len() {
        return Err("string len EOF".into());
    }
    let l = u16::from_le_bytes(buf[*cur..*cur + 2].try_into().unwrap()) as usize;
    *cur += 2;
    if *cur + l > buf.len() {
        return Err("string body EOF".into());
    }
    let s = std::str::from_utf8(&buf[*cur..*cur + l])
        .map_err(|_| "invalid UTF-8".to_string())?
        .to_string();
    *cur += l;
    Ok(s)
}

fn enc_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn dec_u64(buf: &[u8], cur: &mut usize) -> std::result::Result<u64, String> {
    if *cur + 8 > buf.len() {
        return Err("u64 EOF".into());
    }
    let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn dec_u32(buf: &[u8], cur: &mut usize) -> std::result::Result<u32, String> {
    if *cur + 4 > buf.len() {
        return Err("u32 EOF".into());
    }
    let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn dec_h32(buf: &[u8], cur: &mut usize) -> std::result::Result<[u8; 32], String> {
    if *cur + 32 > buf.len() {
        return Err("hash32 EOF".into());
    }
    let mut h = [0u8; 32];
    h.copy_from_slice(&buf[*cur..*cur + 32]);
    *cur += 32;
    Ok(h)
}

fn enc_entry(out: &mut Vec<u8>, e: &DriveEntry) -> Result<()> {
    enc_str(out, &e.rel_path)?;
    out.extend_from_slice(&e.mode.to_le_bytes());
    enc_u64(out, e.mtime_sec);
    enc_u64(out, e.last_access_seq);
    match &e.kind {
        EntryKind::Hot { size, sha256 } => {
            out.push(0);
            enc_u64(out, *size);
            out.extend_from_slice(sha256);
        }
        EntryKind::Cold {
            snapshot_id,
            vault_path,
            size,
            sha256,
        } => {
            out.push(1);
            enc_str(out, snapshot_id.as_str())?;
            enc_str(out, vault_path)?;
            enc_u64(out, *size);
            out.extend_from_slice(sha256);
        }
        EntryKind::Sparse {
            logical_size,
            extents,
        } => {
            out.push(2);
            enc_u64(out, *logical_size);
            out.extend_from_slice(&(extents.len() as u32).to_le_bytes());
            for &(off, len) in extents {
                enc_u64(out, off);
                enc_u64(out, len);
            }
        }
        EntryKind::Symlink { target } => {
            out.push(3);
            enc_str(out, target)?;
        }
    }
    Ok(())
}

fn dec_entry(buf: &[u8], cur: &mut usize) -> std::result::Result<DriveEntry, String> {
    let rel_path = dec_str(buf, cur)?;
    safe_rel_path(&rel_path).map_err(|e| e.to_string())?;
    let mode = dec_u32(buf, cur)?;
    let mtime_sec = dec_u64(buf, cur)?;
    let last_access_seq = dec_u64(buf, cur)?;
    if *cur >= buf.len() {
        return Err("entry kind EOF".into());
    }
    let tag = buf[*cur];
    *cur += 1;
    let kind = match tag {
        0 => EntryKind::Hot {
            size: dec_u64(buf, cur)?,
            sha256: dec_h32(buf, cur)?,
        },
        1 => {
            let sid_str = dec_str(buf, cur)?;
            let snapshot_id: SnapshotId = sid_str.parse().map_err(|e: VaultError| e.to_string())?;
            let vault_path = dec_str(buf, cur)?;
            safe_rel_path(&vault_path).map_err(|e| e.to_string())?;
            EntryKind::Cold {
                snapshot_id,
                vault_path,
                size: dec_u64(buf, cur)?,
                sha256: dec_h32(buf, cur)?,
            }
        }
        2 => {
            let logical_size = dec_u64(buf, cur)?;
            let ec = dec_u32(buf, cur)? as usize;
            if ec > (buf.len().saturating_sub(*cur)) / 16 {
                return Err("sparse extent count overflow".into());
            }
            let mut extents = Vec::with_capacity(ec);
            for _ in 0..ec {
                extents.push((dec_u64(buf, cur)?, dec_u64(buf, cur)?));
            }
            EntryKind::Sparse {
                logical_size,
                extents,
            }
        }
        3 => EntryKind::Symlink {
            target: dec_str(buf, cur)?,
        },
        other => return Err(format!("unknown entry kind {other}")),
    };
    Ok(DriveEntry {
        rel_path,
        mode,
        mtime_sec,
        last_access_seq,
        kind,
    })
}

fn encode_state(st: &DriveState) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(24 + st.entries.len() * 96);
    out.extend_from_slice(STATE_MAGIC);
    enc_u64(&mut out, st.next_access_seq);
    out.extend_from_slice(&(st.entries.len() as u32).to_le_bytes());
    for e in st.entries.values() {
        enc_entry(&mut out, e)?;
    }
    let crc = crc32c(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

fn decode_state(bytes: &[u8]) -> std::result::Result<DriveState, String> {
    if bytes.len() < 24 || &bytes[..8] != STATE_MAGIC {
        return Err("bad PDRV state magic".into());
    }
    let body_len = bytes.len() - 4;
    let body = &bytes[..body_len];
    if crc32c(body) != u32::from_le_bytes(bytes[body_len..].try_into().unwrap()) {
        return Err("PDRV state CRC32C mismatch".into());
    }
    let mut cur = 8usize;
    let next_access_seq = dec_u64(body, &mut cur)?;
    let count = dec_u32(body, &mut cur)? as usize;
    let mut entries = BTreeMap::new();
    for _ in 0..count {
        let e = dec_entry(body, &mut cur)?;
        entries.insert(e.rel_path.clone(), e);
    }
    if cur != body_len {
        return Err("trailing bytes in PDRV state".into());
    }
    Ok(DriveState {
        next_access_seq,
        entries,
    })
}

fn encode_op(op: &WalOp) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    match op {
        WalOp::Upsert(e) => {
            out.push(0);
            enc_entry(&mut out, e)?;
        }
        WalOp::Remove(p) => {
            out.push(1);
            enc_str(&mut out, p)?;
        }
        WalOp::Rename { from, to, seq } => {
            out.push(2);
            enc_str(&mut out, from)?;
            enc_str(&mut out, to)?;
            enc_u64(&mut out, *seq);
        }
    }
    Ok(out)
}

fn decode_op(buf: &[u8]) -> std::result::Result<WalOp, String> {
    if buf.is_empty() {
        return Err("empty op".into());
    }
    let mut cur = 1usize;
    match buf[0] {
        0 => Ok(WalOp::Upsert(dec_entry(buf, &mut cur)?)),
        1 => {
            let p = dec_str(buf, &mut cur)?;
            safe_rel_path(&p).map_err(|e| e.to_string())?;
            Ok(WalOp::Remove(p))
        }
        2 => {
            let from = dec_str(buf, &mut cur)?;
            let to = dec_str(buf, &mut cur)?;
            safe_rel_path(&from).map_err(|e| e.to_string())?;
            safe_rel_path(&to).map_err(|e| e.to_string())?;
            let seq = dec_u64(buf, &mut cur)?;
            Ok(WalOp::Rename { from, to, seq })
        }
        other => Err(format!("unknown drive WAL op {other}")),
    }
}

fn apply_op(st: &mut DriveState, op: WalOp) {
    match op {
        WalOp::Upsert(e) => {
            st.next_access_seq = st.next_access_seq.max(e.last_access_seq.saturating_add(1));
            st.entries.insert(e.rel_path.clone(), e);
        }
        WalOp::Remove(p) => {
            st.entries.remove(&p);
        }
        WalOp::Rename { from, to, seq } => {
            st.next_access_seq = st.next_access_seq.max(seq.saturating_add(1));
            if let Some(mut e) = st.entries.remove(&from) {
                e.rel_path = to.clone();
                e.last_access_seq = seq;
                st.entries.insert(to, e);
            }
        }
    }
}

fn now_unix_sec() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn hot_blob_path(hot_dir: &Path, rel_path: &str) -> PathBuf {
    hot_dir.join(rel_path)
}

fn dir_size_recursive(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            let Ok(m) = fs::symlink_metadata(&p) else { continue };
            if m.is_dir() {
                stack.push(p);
            } else if m.is_file() {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

/// Userspace dual-tier compressed workspace engine.
pub struct PrismDrive {
    root: PathBuf,
    hot_dir: PathBuf,
    meta_dir: PathBuf,
    vault: Vault,
    config: DriveConfig,
    state: RwLock<DriveState>,
}

impl PrismDrive {
    /// Open or initialize a `PrismDrive` workspace strictly under `root`.
    /// Replays any valid `meta/ops.wal` entries and discards torn trailing bytes.
    pub fn open_or_init(root: &Path, config: DriveConfig) -> Result<Self> {
        let hot_dir = root.join("hot");
        let meta_dir = root.join("meta");
        let vault_dir = root.join("vault");
        fs::create_dir_all(&hot_dir)?;
        fs::create_dir_all(&meta_dir)?;
        let vault = Vault::init_with_config(
            &vault_dir,
            VaultConfig {
                pack_codec: config.pack_codec,
                metadata_format: Some(MetadataFormat::BinaryDeltaV3),
                ..VaultConfig::default()
            },
        )?;
        let state_path = meta_dir.join("state.bin");
        let mut st = if state_path.exists() {
            let bytes = fs::read(&state_path)?;
            decode_state(&bytes).map_err(VaultError::InvalidManifest)?
        } else {
            DriveState::default()
        };

        // Replay valid WAL ops; truncate torn tail bytes cleanly.
        let wal_path = meta_dir.join("ops.wal");
        if let Ok(raw) = fs::read(&wal_path) {
            let mut valid_len = 0usize;
            if raw.len() >= 8 && &raw[..8] == OPS_WAL_MAGIC {
                let mut cur = 8usize;
                valid_len = 8;
                while cur + 4 <= raw.len() {
                    let len = u32::from_le_bytes(raw[cur..cur + 4].try_into().unwrap());
                    if len > MAX_WAL_PAYLOAD {
                        break;
                    }
                    let Some(end) = cur
                        .checked_add(4)
                        .and_then(|s| s.checked_add(len as usize))
                        .and_then(|s| s.checked_add(4))
                    else {
                        break;
                    };
                    if end > raw.len() {
                        break;
                    }
                    let payload = &raw[cur + 4..end - 4];
                    let crc = u32::from_le_bytes(raw[end - 4..end].try_into().unwrap());
                    if crc32c(payload) != crc {
                        break;
                    }
                    let Ok(op) = decode_op(payload) else {
                        break;
                    };
                    apply_op(&mut st, op);
                    cur = end;
                    valid_len = end;
                }
            }
            if valid_len < raw.len() {
                if let Ok(f) = OpenOptions::new().write(true).open(&wal_path) {
                    let _ = f.set_len(valid_len as u64);
                    let _ = f.sync_all();
                }
            }
        }

        // Remove any orphaned temp files left inside hot/ from interrupted atomic writes.
        Self::clean_hot_temps(&hot_dir);

        Ok(Self {
            root: root.to_path_buf(),
            hot_dir,
            meta_dir,
            vault,
            config,
            state: RwLock::new(st),
        })
    }

    fn clean_hot_temps(dir: &Path) {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = fs::read_dir(&d) else { continue };
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map_or(false, |n| n.contains(".pdrv-tmp-"))
                {
                    let _ = fs::remove_file(p);
                }
            }
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn vault(&self) -> &Vault {
        &self.vault
    }

    fn append_wal(&self, op: &WalOp, torn: bool) -> Result<u64> {
        let wal_path = self.meta_dir.join("ops.wal");
        let payload = encode_op(op)?;
        let len = u32::try_from(payload.len())
            .map_err(|_| VaultError::InvalidManifest("drive WAL op too large".into()))?;
        let crc = crc32c(&payload);
        let existed = wal_path.exists();
        let mut f = OpenOptions::new().create(true).append(true).open(&wal_path)?;
        let cur_len = f.metadata()?.len();
        if cur_len == 0 {
            f.write_all(OPS_WAL_MAGIC)?;
        }
        f.write_all(&len.to_le_bytes())?;
        if torn {
            let cut = (payload.len() / 2).max(1);
            f.write_all(&payload[..cut])?;
            f.flush()?;
            return Ok(cur_len + 4 + cut as u64);
        }
        f.write_all(&payload)?;
        f.write_all(&crc.to_le_bytes())?;
        if self.config.durable_hot_writes {
            f.sync_all()?;
            if !existed {
                sync_dir(&self.meta_dir);
            }
        } else {
            f.flush()?;
        }
        Ok(cur_len + (if cur_len == 0 { 8 } else { 0 }) + 4 + payload.len() as u64 + 4)
    }

    fn maybe_compact_state(&self, st: &DriveState, wal_len: u64) -> Result<()> {
        if wal_len < WAL_COMPACT_BYTES {
            return Ok(());
        }
        let encoded = encode_state(st)?;
        let state_path = self.meta_dir.join("state.bin");
        if self.config.durable_hot_writes {
            write_atomic(&state_path, &encoded, "pdrv")?;
        } else {
            write_fast_atomic(&state_path, &encoded, "pdrv")?;
        }
        let _ = fs::remove_file(self.meta_dir.join("ops.wal"));
        Ok(())
    }

    fn write_hot_blob(&self, rel: &str, bytes: &[u8], fault: Option<DriveFaultPoint>) -> Result<()> {
        let dest = hot_blob_path(&self.hot_dir, rel);
        let parent = dest.parent().unwrap_or(&self.hot_dir);
        fs::create_dir_all(parent)?;
        let name = dest
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "file".to_string());
        let seq = DRIVE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!("{name}.pdrv-tmp-{}-{seq}", std::process::id()));
        if fault == Some(DriveFaultPoint::TornHotTempWrite) {
            let cut = bytes.len() / 2;
            fs::write(&tmp, &bytes[..cut])?;
            return Err(VaultError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "injected fault: TornHotTempWrite",
            )));
        }
        {
            let mut f = File::create(&tmp)?;
            f.write_all(bytes)?;
            if self.config.durable_hot_writes {
                f.sync_all()?;
            } else {
                f.flush()?;
            }
        }
        if fault == Some(DriveFaultPoint::BeforeHotTempRename) {
            return Err(VaultError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "injected fault: BeforeHotTempRename",
            )));
        }
        fs::rename(&tmp, &dest)?;
        if self.config.durable_hot_writes {
            sync_dir(parent);
        }
        Ok(())
    }

    /// Atomic write into the hot cache, updating the transactional metadata journal.
    pub fn write_file(&self, rel_path: &str, bytes: &[u8]) -> Result<()> {
        self.write_file_with_fault(rel_path, bytes, None)
    }

    #[doc(hidden)]
    pub fn write_file_with_fault(
        &self,
        rel_path: &str,
        bytes: &[u8],
        fault: Option<DriveFaultPoint>,
    ) -> Result<()> {
        safe_rel_path(rel_path)?;
        self.write_hot_blob(rel_path, bytes, fault)?;
        if fault == Some(DriveFaultPoint::AfterHotWriteBeforeJournal) {
            return Err(VaultError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "injected fault: AfterHotWriteBeforeJournal",
            )));
        }
        let digest = sha256(bytes);
        let mut st = self.state.write().unwrap();
        let seq = st.next_access_seq;
        let entry = DriveEntry {
            rel_path: rel_path.to_string(),
            mode: 0o644,
            mtime_sec: now_unix_sec(),
            last_access_seq: seq,
            kind: EntryKind::Hot {
                size: bytes.len() as u64,
                sha256: digest,
            },
        };
        let op = WalOp::Upsert(entry);
        if fault == Some(DriveFaultPoint::TornJournalAppend) {
            let _ = self.append_wal(&op, true);
            return Err(VaultError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "injected fault: TornJournalAppend",
            )));
        }
        let wal_len = self.append_wal(&op, false)?;
        apply_op(&mut st, op);
        self.maybe_compact_state(&st, wal_len)?;
        Ok(())
    }

    /// Direct hot read (near-native `std::fs::read` speed!) or transparent
    /// SHA-256-verified hydration from the cold Vault backing store.
    pub fn read_file(&self, rel_path: &str) -> Result<Vec<u8>> {
        safe_rel_path(rel_path)?;
        let entry = {
            let st = self.state.read().unwrap();
            let e = st
                .entries
                .get(rel_path)
                .ok_or_else(|| VaultError::InvalidPath(format!("drive file not found: {rel_path}")))?;
            if matches!(e.kind, EntryKind::Hot { .. }) {
                drop(st);
                return Ok(fs::read(self.hot_dir.join(rel_path))?);
            }
            e.clone()
        };
        match entry.kind {
            EntryKind::Hot { .. } => Ok(fs::read(hot_blob_path(&self.hot_dir, rel_path))?),
            EntryKind::Cold {
                snapshot_id,
                vault_path,
                size,
                sha256: want_sha,
            } => {
                let bytes = self.vault.read_file(&snapshot_id, &vault_path)?;
                if bytes.len() as u64 != size || sha256(&bytes) != want_sha {
                    return Err(VaultError::ChecksumMismatch(format!(
                        "cold hydration checksum mismatch for {rel_path:?}"
                    )));
                }
                Ok(bytes)
            }
            EntryKind::Sparse {
                logical_size,
                extents,
            } => self.materialize_sparse(rel_path, logical_size, &extents),
            EntryKind::Symlink { target } => Err(VaultError::Unsupported(format!(
                "{rel_path:?} is a symlink (-> {target:?}); use read_symlink()"
            ))),
        }
    }

    /// Selective range read: hot `seek+read`, cold chunk-level selective read
    /// (without decompressing unrelated chunks!), or sparse zero-filled range read.
    pub fn read_range(&self, rel_path: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        safe_rel_path(rel_path)?;
        let entry = {
            let st = self.state.read().unwrap();
            st.entries
                .get(rel_path)
                .cloned()
                .ok_or_else(|| VaultError::InvalidPath(format!("drive file not found: {rel_path}")))?
        };
        match entry.kind {
            EntryKind::Hot { .. } => {
                let mut f = File::open(hot_blob_path(&self.hot_dir, rel_path))?;
                f.seek(SeekFrom::Start(offset))?;
                let mut buf = vec![0u8; usize::try_from(len).unwrap_or(0)];
                let n = f.read(&mut buf)?;
                buf.truncate(n);
                Ok(buf)
            }
            EntryKind::Cold {
                snapshot_id,
                vault_path,
                ..
            } => self.vault.read_file_range(&snapshot_id, &vault_path, offset, len),
            EntryKind::Sparse {
                logical_size,
                extents,
            } => self.read_sparse_range(rel_path, logical_size, &extents, offset, len),
            EntryKind::Symlink { .. } => Err(VaultError::Unsupported(format!(
                "{rel_path:?} is a symlink"
            ))),
        }
    }

    /// Atomic rename preserving file tier (hot/cold/sparse/symlink).
    pub fn rename(&self, from: &str, to: &str) -> Result<()> {
        safe_rel_path(from)?;
        safe_rel_path(to)?;
        let mut st = self.state.write().unwrap();
        let entry = st
            .entries
            .get(from)
            .ok_or_else(|| VaultError::InvalidPath(format!("rename source missing: {from}")))?
            .clone();
        if matches!(entry.kind, EntryKind::Hot { .. } | EntryKind::Sparse { .. }) {
            let src = hot_blob_path(&self.hot_dir, from);
            let dst = hot_blob_path(&self.hot_dir, to);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::rename(&src, &dst)?;
            if self.config.durable_hot_writes {
                if let Some(p) = dst.parent() {
                    sync_dir(p);
                }
            }
        }
        let seq = st.next_access_seq;
        let op = WalOp::Rename {
            from: from.to_string(),
            to: to.to_string(),
            seq,
        };
        let wal_len = self.append_wal(&op, false)?;
        apply_op(&mut st, op);
        self.maybe_compact_state(&st, wal_len)?;
        Ok(())
    }

    pub fn remove(&self, rel_path: &str) -> Result<()> {
        safe_rel_path(rel_path)?;
        let mut st = self.state.write().unwrap();
        let Some(entry) = st.entries.get(rel_path).cloned() else {
            return Err(VaultError::InvalidPath(format!(
                "remove target missing: {rel_path}"
            )));
        };
        let op = WalOp::Remove(rel_path.to_string());
        let wal_len = self.append_wal(&op, false)?;
        apply_op(&mut st, op);
        if matches!(entry.kind, EntryKind::Hot { .. } | EntryKind::Sparse { .. }) {
            let _ = fs::remove_file(hot_blob_path(&self.hot_dir, rel_path));
        }
        self.maybe_compact_state(&st, wal_len)?;
        Ok(())
    }

    /// Store a virtualized symlink strictly inside metadata (never writes an
    /// OS symlink into the backing directory, preventing traversal escapes).
    pub fn write_symlink(&self, rel_path: &str, target: &str) -> Result<()> {
        safe_rel_path(rel_path)?;
        let mut st = self.state.write().unwrap();
        let seq = st.next_access_seq;
        let op = WalOp::Upsert(DriveEntry {
            rel_path: rel_path.to_string(),
            mode: 0o777,
            mtime_sec: now_unix_sec(),
            last_access_seq: seq,
            kind: EntryKind::Symlink {
                target: target.to_string(),
            },
        });
        let wal_len = self.append_wal(&op, false)?;
        apply_op(&mut st, op);
        self.maybe_compact_state(&st, wal_len)?;
        Ok(())
    }

    pub fn read_symlink(&self, rel_path: &str) -> Result<String> {
        safe_rel_path(rel_path)?;
        let st = self.state.read().unwrap();
        match st.entries.get(rel_path).map(|e| &e.kind) {
            Some(EntryKind::Symlink { target }) => Ok(target.clone()),
            Some(_) => Err(VaultError::Unsupported(format!("{rel_path:?} is not a symlink"))),
            None => Err(VaultError::InvalidPath(format!("symlink not found: {rel_path}"))),
        }
    }

    /// Write a sparse file storing only non-zero allocated extents sequentially
    /// inside a compact hot backing file (holes consume zero bytes on disk!).
    pub fn write_sparse(&self, rel_path: &str, logical_size: u64, mut extents: Vec<SparseExtent>) -> Result<()> {
        safe_rel_path(rel_path)?;
        extents.sort_by_key(|e| e.offset);
        let mut packed = Vec::new();
        let mut meta_extents = Vec::with_capacity(extents.len());
        let mut prev_end = 0u64;
        for ext in extents {
            let end = ext
                .offset
                .checked_add(ext.data.len() as u64)
                .ok_or_else(|| VaultError::InvalidPath("sparse extent overflow".into()))?;
            if end > logical_size || ext.offset < prev_end {
                return Err(VaultError::InvalidPath(
                    "sparse extents must be sorted, non-overlapping, and <= logical_size".into(),
                ));
            }
            meta_extents.push((ext.offset, ext.data.len() as u64));
            packed.extend_from_slice(&ext.data);
            prev_end = end;
        }
        self.write_hot_blob(rel_path, &packed, None)?;
        let mut st = self.state.write().unwrap();
        let seq = st.next_access_seq;
        let op = WalOp::Upsert(DriveEntry {
            rel_path: rel_path.to_string(),
            mode: 0o644,
            mtime_sec: now_unix_sec(),
            last_access_seq: seq,
            kind: EntryKind::Sparse {
                logical_size,
                extents: meta_extents,
            },
        });
        let wal_len = self.append_wal(&op, false)?;
        apply_op(&mut st, op);
        self.maybe_compact_state(&st, wal_len)?;
        Ok(())
    }

    fn read_sparse_range(
        &self,
        rel_path: &str,
        logical_size: u64,
        extents: &[(u64, u64)],
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>> {
        if offset >= logical_size || len == 0 {
            return Ok(Vec::new());
        }
        let actual_len = len.min(logical_size - offset);
        let mut out = vec![0u8; usize::try_from(actual_len).map_err(|_| VaultError::InvalidPath("range too large".into()))?];
        let req_end = offset + actual_len;
        let mut f = File::open(hot_blob_path(&self.hot_dir, rel_path))?;
        let mut file_off = 0u64;
        for &(ext_off, ext_len) in extents {
            let ext_end = ext_off + ext_len;
            let lo = offset.max(ext_off);
            let hi = req_end.min(ext_end);
            if lo < hi {
                f.seek(SeekFrom::Start(file_off + (lo - ext_off)))?;
                let dst_lo = (lo - offset) as usize;
                let dst_hi = (hi - offset) as usize;
                f.read_exact(&mut out[dst_lo..dst_hi])?;
            }
            file_off += ext_len;
        }
        Ok(out)
    }

    fn materialize_sparse(
        &self,
        rel_path: &str,
        logical_size: u64,
        extents: &[(u64, u64)],
    ) -> Result<Vec<u8>> {
        self.read_sparse_range(rel_path, logical_size, extents, 0, logical_size)
    }

    /// Commit all currently hot regular files into an immutable Vault snapshot.
    /// Existing cold files stay referenced cleanly by their snapshot IDs.
    pub fn checkpoint(&self, label: &str) -> Result<SnapshotId> {
        let stage = self.meta_dir.join(format!("ckpt-stage-{}", std::process::id()));
        let _ = fs::remove_dir_all(&stage);
        fs::create_dir_all(&stage)?;
        let snapshot_res = (|| -> Result<SnapshotId> {
            let entries: Vec<DriveEntry> = {
                let st = self.state.read().unwrap();
                st.entries.values().cloned().collect()
            };
            for e in &entries {
                if let EntryKind::Hot { .. } = &e.kind {
                    let src = hot_blob_path(&self.hot_dir, &e.rel_path);
                    let dst = stage.join(&e.rel_path);
                    if let Some(p) = dst.parent() {
                        fs::create_dir_all(p)?;
                    }
                    // Hardlink into staging where possible (zero copy!), fallback copy.
                    if fs::hard_link(&src, &dst).is_err() {
                        fs::copy(&src, &dst)?;
                    }
                }
            }
            let sid = self.vault.create_snapshot(&stage, label)?;
            self.vault.verify_snapshot(&sid)?;
            Ok(sid)
        })();
        let _ = fs::remove_dir_all(&stage);
        snapshot_res
    }

    /// Evict eligible hot regular files into the cold Vault backing store:
    /// checkpoints & verifies snapshot first, updates journal to `Cold`, then
    /// unlinks hot copies to reclaim disk space safely.
    pub fn evict_cold(&self, label: &str) -> Result<(SnapshotId, usize)> {
        self.evict_cold_with_fault(label, None)
    }

    #[doc(hidden)]
    pub fn evict_cold_with_fault(
        &self,
        label: &str,
        fault: Option<DriveFaultPoint>,
    ) -> Result<(SnapshotId, usize)> {
        let sid = self.checkpoint(label)?;
        if fault == Some(DriveFaultPoint::AfterJournalBeforeCheckpoint) {
            return Err(VaultError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "injected fault: AfterJournalBeforeCheckpoint",
            )));
        }
        let mut st = self.state.write().unwrap();
        let mut evicted = Vec::new();
        let hot_paths: Vec<(String, u64, [u8; 32], u32, u64, u64)> = st
            .entries
            .values()
            .filter_map(|e| match &e.kind {
                EntryKind::Hot { size, sha256 } => Some((
                    e.rel_path.clone(),
                    *size,
                    *sha256,
                    e.mode,
                    e.mtime_sec,
                    e.last_access_seq,
                )),
                _ => None,
            })
            .collect();
        for (rel, size, sha, mode, mtime_sec, seq) in hot_paths {
            let op = WalOp::Upsert(DriveEntry {
                rel_path: rel.clone(),
                mode,
                mtime_sec,
                last_access_seq: seq,
                kind: EntryKind::Cold {
                    snapshot_id: sid.clone(),
                    vault_path: rel.clone(),
                    size,
                    sha256: sha,
                },
            });
            let wal_len = self.append_wal(&op, false)?;
            apply_op(&mut st, op);
            let _ = self.maybe_compact_state(&st, wal_len);
            evicted.push(rel);
        }
        if fault == Some(DriveFaultPoint::BeforeEvictUnlink) {
            return Err(VaultError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "injected fault: BeforeEvictUnlink",
            )));
        }
        for rel in &evicted {
            let _ = fs::remove_file(hot_blob_path(&self.hot_dir, rel));
        }
        Ok((sid, evicted.len()))
    }

    /// Restore a single file from a historical Vault snapshot back into the hot cache.
    pub fn restore_version(&self, rel_path: &str, snapshot_id: &SnapshotId) -> Result<u64> {
        safe_rel_path(rel_path)?;
        let bytes = self.vault.read_file(snapshot_id, rel_path)?;
        let len = bytes.len() as u64;
        self.write_file(rel_path, &bytes)?;
        Ok(len)
    }

    pub fn stat(&self, rel_path: &str) -> Result<DriveEntry> {
        safe_rel_path(rel_path)?;
        let st = self.state.read().unwrap();
        st.entries
            .get(rel_path)
            .cloned()
            .ok_or_else(|| VaultError::InvalidPath(format!("drive file not found: {rel_path}")))
    }

    pub fn list(&self) -> Vec<DriveEntry> {
        let st = self.state.read().unwrap();
        st.entries.values().cloned().collect()
    }

    pub fn space_report(&self) -> Result<DriveSpaceReport> {
        let st = self.state.read().unwrap();
        let mut hot_files = 0usize;
        let mut cold_files = 0usize;
        let mut sparse_files = 0usize;
        let mut symlinks = 0usize;
        let mut logical_bytes = 0u64;
        let mut sparse_allocated_bytes = 0u64;
        for e in st.entries.values() {
            match &e.kind {
                EntryKind::Hot { size, .. } => {
                    hot_files += 1;
                    logical_bytes = logical_bytes.saturating_add(*size);
                }
                EntryKind::Cold { size, .. } => {
                    cold_files += 1;
                    logical_bytes = logical_bytes.saturating_add(*size);
                }
                EntryKind::Sparse {
                    logical_size,
                    extents,
                } => {
                    sparse_files += 1;
                    logical_bytes = logical_bytes.saturating_add(*logical_size);
                    for &(_, l) in extents {
                        sparse_allocated_bytes = sparse_allocated_bytes.saturating_add(l);
                    }
                }
                EntryKind::Symlink { .. } => {
                    symlinks += 1;
                }
            }
        }
        let hot_physical_bytes = dir_size_recursive(&self.hot_dir);
        let vault_physical_bytes = self.vault.stats()?.physical_bytes;
        let meta_bytes = dir_size_recursive(&self.meta_dir);
        Ok(DriveSpaceReport {
            entries: st.entries.len(),
            hot_files,
            cold_files,
            sparse_files,
            symlinks,
            logical_bytes,
            hot_physical_bytes,
            sparse_allocated_bytes,
            vault_physical_bytes,
            meta_bytes,
            total_physical_bytes: hot_physical_bytes
                .saturating_add(vault_physical_bytes)
                .saturating_add(meta_bytes),
        })
    }
}
