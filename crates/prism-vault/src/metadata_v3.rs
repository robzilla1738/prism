#![forbid(unsafe_code)]

//! Compact binary Vault v3 metadata, append-only index/stat-cache WALs, and
//! single-inode atomic commit journal (`commit.wal`).
//!
//! Formats (all little-endian, CRC32C-protected):
//! - `PVM3\x01\0\0\0` — binary manifest (`Base` = full sorted entries,
//!   `Delta` = sorted removed paths + upserted entries relative to parent).
//!   Compacts automatically to `Base` every [`MAX_MANIFEST_DELTA_DEPTH`] steps.
//! - `PVCW\x01\0\0\0` — append-only chunk location WAL (`index/chunks.wal`).
//! - `PVSW\x01\0\0\0` — append-only stat-cache WAL (`index/stat_cache.wal`).
//! - `PVCJ\x01\0\0\0` — single-inode atomic commit journal (`commit.wal`)
//!   allowing small incremental snapshots to commit pack + manifest + index
//!   delta + HEAD with a single `sync_all()` (`F_FULLFSYNC` on macOS).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use prism_isa::{hex_sha256, sha256};
use prism_lzx::v7::crc32c;

use crate::cdc::CdcConfig;
use crate::index::ChunkLoc;
use crate::manifest::{decode_hex64, safe_rel_path, ChunkRef, FileRepr, ManifestV2, ManifestV2Entry};
use crate::stat_cache::{FileStatKey, StatCacheEntry};
use crate::{sync_dir, write_atomic, Result, SnapshotId, VaultError};

pub(crate) const PVM3_MAGIC: &[u8; 8] = b"PVM3\x01\0\0\0";
pub(crate) const PV3Z_MAGIC: &[u8; 8] = b"PV3Z\x01\0\0\0";
pub(crate) const CHUNKS_WAL_MAGIC: &[u8; 8] = b"PVCW\x01\0\0\0";
pub(crate) const STAT_WAL_MAGIC: &[u8; 8] = b"PVSW\x01\0\0\0";
pub(crate) const COMMIT_WAL_MAGIC: &[u8; 8] = b"PVCJ\x01\0\0\0";

pub(crate) const CHUNKS_WAL_FILE: &str = "chunks.wal";
pub(crate) const STAT_WAL_FILE: &str = "stat_cache.wal";
pub(crate) const COMMIT_WAL_FILE: &str = "commit.wal";

pub(crate) const MANIFEST_KIND_BASE: u8 = 0;
pub(crate) const MANIFEST_KIND_DELTA: u8 = 1;

/// Maximum consecutive `PVM3` delta manifests before writing a full `Base`.
pub(crate) const MAX_MANIFEST_DELTA_DEPTH: u16 = 32;
/// Compact `chunks.wal` into `chunks.idx` once it reaches either threshold.
pub(crate) const CHUNKS_WAL_COMPACT_BYTES: u64 = 64 * 1024;
pub(crate) const CHUNKS_WAL_COMPACT_ENTRIES: usize = 256;
/// Compact `stat_cache.wal` into `stat_cache.bin` once it reaches either threshold.
pub(crate) const STAT_WAL_COMPACT_BYTES: u64 = 64 * 1024;
/// Use the single-`fsync` `commit.wal` redo path for incremental commits up to
/// this serialized payload size; larger packs write directly to avoid doubling disk use.
pub(crate) const COMMIT_WAL_MAX_RECORD_BYTES: usize = 512 * 1024;
/// Truncate `commit.wal` once its on-disk size exceeds this threshold after syncing.
pub(crate) const COMMIT_WAL_COMPACT_BYTES: u64 = 64 * 1024;
/// Cap on any single WAL record payload to bound allocations on hostile/corrupt files.
const MAX_WAL_RECORD_BYTES: u32 = 16 * 1024 * 1024;

/// On-disk format for newly written snapshot manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataFormat {
    /// Text `PRISM_VAULT_MANIFEST_V2` optionally wrapped in `PVZ\x01` (default for legacy PZM).
    LegacyTextV2,
    /// Compact binary `PVM3` base+delta manifests with append-only WALs and
    /// single-inode atomic commit journal (default for `V7Auto` / `V7Ultra`).
    BinaryDeltaV3,
}

/// Fault-injection hook for deterministic crash-recovery testing.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultPoint {
    BeforePackWrite,
    TornPackWrite,
    AfterPackPublish,
    BeforeManifestWrite,
    TornManifestWrite,
    AfterManifestPublish,
    BeforeCommitWalAppend,
    TornCommitWalAppend,
    AfterCommitWalSync,
    BeforeIndexWalAppend,
    TornIndexWalAppend,
    AfterIndexWalAppend,
    BeforeHeadWrite,
    TornHeadWrite,
    AfterHeadPublish,
    BeforeStatCacheWrite,
    TornStatCacheWrite,
}

// ---------------------------------------------------------------------------
// Minimal cursor helpers for strict little-endian decoding
// ---------------------------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "offset overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF".to_string());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> std::result::Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> std::result::Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> std::result::Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn hash32(&mut self) -> std::result::Result<[u8; 32], String> {
        let mut out = [0u8; 32];
        out.copy_from_slice(self.take(32)?);
        Ok(out)
    }

    fn str_u16(&mut self) -> std::result::Result<String, String> {
        let len = self.u16()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 string".to_string())
    }

    fn bytes_u32(&mut self) -> std::result::Result<&'a [u8], String> {
        let len = self.u32()? as usize;
        self.take(len)
    }

    fn finish(&self) -> std::result::Result<(), String> {
        if self.pos != self.buf.len() {
            return Err(format!("trailing {} bytes", self.buf.len() - self.pos));
        }
        Ok(())
    }
}

fn push_str_u16(out: &mut Vec<u8>, s: &str, field: &str) -> Result<()> {
    let len = u16::try_from(s.len())
        .map_err(|_| VaultError::InvalidPath(format!("{field} exceeds u16 length: {s:?}")))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

// ---------------------------------------------------------------------------
// PVM3 binary manifest (Base + Delta)
// ---------------------------------------------------------------------------

/// Decoded `PVM3` header + body prior to resolving any delta against its parent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Pvm3Manifest {
    pub kind: u8,
    pub chain_depth: u16,
    pub parent: Option<SnapshotId>,
    pub label: String,
    pub pack_id: String,
    pub cdc_config: CdcConfig,
    pub peeling_enabled: bool,
    pub packed_chunks: usize,
    pub unique_chunks: usize,
    pub reused_chunks: usize,
    pub peeled_files: usize,
    pub raw_files: usize,
    /// For `Base`: empty. For `Delta`: sorted paths removed relative to parent.
    pub removed_paths: Vec<String>,
    /// For `Base`: all sorted entries. For `Delta`: sorted added/modified entries.
    pub entries: Vec<ManifestV2Entry>,
}

pub(crate) fn is_pvm3(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && (&bytes[..8] == PVM3_MAGIC || &bytes[..8] == PV3Z_MAGIC)
}

/// Compress a `PVM3` blob using `PZS\x07` L1 when it saves space (mainly `Base`
/// manifests). Returns original bytes unchanged for small deltas.
pub(crate) fn wrap_pvm3(raw: Vec<u8>) -> Vec<u8> {
    if raw.len() < 1024 {
        return raw;
    }
    let frame = prism_lzx::v7::compress(&raw, 1);
    if 12 + frame.len() >= raw.len() {
        return raw;
    }
    let mut out = Vec::with_capacity(12 + frame.len());
    out.extend_from_slice(PV3Z_MAGIC);
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&frame);
    out
}

/// Unwrap a `PV3Z` compressed wrapper if present, returning plain `PVM3` bytes.
pub(crate) fn unwrap_pvm3(bytes: Vec<u8>) -> Result<Vec<u8>> {
    if bytes.len() < 8 || &bytes[..8] != PV3Z_MAGIC {
        return Ok(bytes);
    }
    if bytes.len() < 12 {
        return Err(VaultError::InvalidManifest("PV3Z header truncated".to_string()));
    }
    let raw_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if raw_len as u64 > crate::stored::MAX_UNWRAPPED_BYTES {
        return Err(VaultError::InvalidManifest(format!(
            "PV3Z raw_len {raw_len} exceeds limit"
        )));
    }
    let out = prism_lzx::v7::decompress(&bytes[12..], raw_len)
        .map_err(|e| VaultError::InvalidManifest(format!("PV3Z decompress failed: {e}")))?;
    if out.len() != raw_len {
        return Err(VaultError::InvalidManifest("PV3Z raw_len mismatch".to_string()));
    }
    Ok(out)
}

pub(crate) fn parse_pvm3_header_parent(bytes: &[u8]) -> Result<Option<SnapshotId>> {
    if bytes.len() < 44 || &bytes[..8] != PVM3_MAGIC {
        return Err(VaultError::InvalidManifest("bad PVM3 header".to_string()));
    }
    let has_parent = bytes[11];
    match has_parent {
        0 => Ok(None),
        1 => {
            let mut raw = [0u8; 32];
            raw.copy_from_slice(&bytes[12..44]);
            Ok(Some(SnapshotId(hex_sha256(&raw))))
        }
        other => Err(VaultError::InvalidManifest(format!(
            "bad PVM3 has_parent flag: {other}"
        ))),
    }
}

fn encode_entry(out: &mut Vec<u8>, e: &ManifestV2Entry) -> Result<()> {
    let fsha = decode_hex64(&e.sha256)?;
    let psha = if e.pack_id.is_empty() {
        [0u8; 32]
    } else {
        decode_hex64(&e.pack_id)?
    };
    push_str_u16(out, &e.path, "manifest path")?;
    out.extend_from_slice(&fsha);
    out.extend_from_slice(&e.mode.to_le_bytes());
    out.extend_from_slice(&e.size.to_le_bytes());
    out.extend_from_slice(&e.mtime.to_le_bytes());
    match &e.repr {
        FileRepr::Raw => out.push(0),
        FileRepr::Peeled { recipe } => {
            out.push(1);
            out.extend_from_slice(&recipe.sha256);
            out.extend_from_slice(&recipe.len.to_le_bytes());
        }
    }
    out.push(if e.pack_id.is_empty() { 0 } else { 1 });
    if !e.pack_id.is_empty() {
        out.extend_from_slice(&psha);
    }
    push_str_u16(out, &e.pack_path, "manifest pack_path")?;
    let ccount = u32::try_from(e.chunks.len())
        .map_err(|_| VaultError::InvalidManifest("chunk count overflow".to_string()))?;
    out.extend_from_slice(&ccount.to_le_bytes());
    for c in &e.chunks {
        out.extend_from_slice(&c.sha256);
        out.extend_from_slice(&c.len.to_le_bytes());
    }
    Ok(())
}

fn decode_entry(r: &mut Reader<'_>) -> std::result::Result<ManifestV2Entry, String> {
    let path = r.str_u16()?;
    safe_rel_path(&path).map_err(|e| format!("unsafe path: {e}"))?;
    let fsha = r.hash32()?;
    let mode = r.u32()?;
    let size = r.u64()?;
    let mtime = r.u64()?;
    let repr = match r.u8()? {
        0 => FileRepr::Raw,
        1 => {
            let rsha = r.hash32()?;
            let rlen = r.u64()?;
            if rlen == 0 {
                return Err("peel entry has zero recipe len".to_string());
            }
            FileRepr::Peeled {
                recipe: ChunkRef {
                    sha256: rsha,
                    len: rlen,
                },
            }
        }
        other => return Err(format!("unknown repr tag {other}")),
    };
    let pack_id = match r.u8()? {
        0 => String::new(),
        1 => hex_sha256(&r.hash32()?),
        other => return Err(format!("unknown has_pack flag {other}")),
    };
    let pack_path = r.str_u16()?;
    safe_rel_path(&pack_path).map_err(|e| format!("unsafe pack_path: {e}"))?;
    let chunk_count = r.u32()? as usize;
    let remaining = r.buf.len().saturating_sub(r.pos);
    if chunk_count > remaining / 40 {
        return Err("chunk_count exceeds remaining buffer".to_string());
    }
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut raw_sum = 0u64;
    for _ in 0..chunk_count {
        let csha = r.hash32()?;
        let clen = r.u64()?;
        raw_sum = raw_sum
            .checked_add(clen)
            .ok_or_else(|| "chunk length sum overflow".to_string())?;
        chunks.push(ChunkRef {
            sha256: csha,
            len: clen,
        });
    }
    if matches!(repr, FileRepr::Raw) && raw_sum != size {
        return Err(format!(
            "raw chunk lengths sum ({raw_sum}) != size ({size}) for {path:?}"
        ));
    }
    Ok(ManifestV2Entry {
        path,
        sha256: hex_sha256(&fsha),
        mode,
        size,
        mtime,
        repr,
        pack_id,
        pack_path,
        chunks,
    })
}

pub(crate) fn encode_pvm3(m: &Pvm3Manifest) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(128 + m.entries.len() * 128 + m.removed_paths.len() * 32);
    out.extend_from_slice(PVM3_MAGIC);
    out.push(m.kind);
    out.extend_from_slice(&m.chain_depth.to_le_bytes());
    match &m.parent {
        None => {
            out.push(0);
            out.extend_from_slice(&[0u8; 32]);
        }
        Some(p) => {
            out.push(1);
            out.extend_from_slice(&decode_hex64(p.as_str())?);
        }
    }
    out.extend_from_slice(&decode_hex64(&m.pack_id)?);
    out.extend_from_slice(&(m.cdc_config.min_chunk as u64).to_le_bytes());
    out.extend_from_slice(&(m.cdc_config.avg_chunk as u64).to_le_bytes());
    out.extend_from_slice(&(m.cdc_config.max_chunk as u64).to_le_bytes());
    out.push(u8::from(m.peeling_enabled));
    out.extend_from_slice(&(m.packed_chunks as u32).to_le_bytes());
    out.extend_from_slice(&(m.unique_chunks as u32).to_le_bytes());
    out.extend_from_slice(&(m.reused_chunks as u32).to_le_bytes());
    out.extend_from_slice(&(m.peeled_files as u32).to_le_bytes());
    out.extend_from_slice(&(m.raw_files as u32).to_le_bytes());
    push_str_u16(&mut out, &m.label, "manifest label")?;
    let rem_count = u32::try_from(m.removed_paths.len())
        .map_err(|_| VaultError::InvalidManifest("removed_paths overflow".to_string()))?;
    out.extend_from_slice(&rem_count.to_le_bytes());
    for p in &m.removed_paths {
        push_str_u16(&mut out, p, "removed path")?;
    }
    let ent_count = u32::try_from(m.entries.len())
        .map_err(|_| VaultError::InvalidManifest("entry count overflow".to_string()))?;
    out.extend_from_slice(&ent_count.to_le_bytes());
    for e in &m.entries {
        encode_entry(&mut out, e)?;
    }
    let crc = crc32c(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

pub(crate) fn decode_pvm3(bytes: &[u8]) -> Result<Pvm3Manifest> {
    let bad = |msg: String| VaultError::InvalidManifest(format!("PVM3: {msg}"));
    if bytes.len() < 12 || &bytes[..8] != PVM3_MAGIC {
        return Err(bad("bad magic or truncated".to_string()));
    }
    let body_len = bytes.len() - 4;
    let body = &bytes[..body_len];
    let want_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
    if crc32c(body) != want_crc {
        return Err(bad("CRC32C mismatch".to_string()));
    }
    let mut r = Reader::new(&body[8..]);
    let kind = r.u8().map_err(bad)?;
    if kind != MANIFEST_KIND_BASE && kind != MANIFEST_KIND_DELTA {
        return Err(bad(format!("unknown kind {kind}")));
    }
    let chain_depth = r.u16().map_err(bad)?;
    let has_parent = r.u8().map_err(bad)?;
    let parent_raw = r.hash32().map_err(bad)?;
    let parent = match has_parent {
        0 => None,
        1 => Some(SnapshotId(hex_sha256(&parent_raw))),
        other => return Err(bad(format!("bad has_parent {other}"))),
    };
    if kind == MANIFEST_KIND_DELTA && parent.is_none() {
        return Err(bad("delta manifest requires parent".to_string()));
    }
    let pack_id = hex_sha256(&r.hash32().map_err(bad)?);
    let min_chunk = usize::try_from(r.u64().map_err(bad)?).map_err(|_| bad("min_chunk overflow".into()))?;
    let avg_chunk = usize::try_from(r.u64().map_err(bad)?).map_err(|_| bad("avg_chunk overflow".into()))?;
    let max_chunk = usize::try_from(r.u64().map_err(bad)?).map_err(|_| bad("max_chunk overflow".into()))?;
    let cdc_config = CdcConfig {
        min_chunk,
        avg_chunk,
        max_chunk,
    };
    cdc_config.validate().map_err(bad)?;
    let peeling_enabled = match r.u8().map_err(bad)? {
        0 => false,
        1 => true,
        other => return Err(bad(format!("bad peel flag {other}"))),
    };
    let packed_chunks = r.u32().map_err(bad)? as usize;
    let unique_chunks = r.u32().map_err(bad)? as usize;
    let reused_chunks = r.u32().map_err(bad)? as usize;
    let peeled_files = r.u32().map_err(bad)? as usize;
    let raw_files = r.u32().map_err(bad)? as usize;
    let label = r.str_u16().map_err(bad)?;

    let rem_count = r.u32().map_err(bad)? as usize;
    if rem_count > (body_len.saturating_sub(r.pos)) / 3 {
        return Err(bad("removed_paths exceeds buffer".to_string()));
    }
    if kind == MANIFEST_KIND_BASE && rem_count != 0 {
        return Err(bad("base manifest must have zero removed_paths".to_string()));
    }
    let mut removed_paths: Vec<String> = Vec::with_capacity(rem_count);
    for _ in 0..rem_count {
        let p = r.str_u16().map_err(bad)?;
        safe_rel_path(&p).map_err(|e| bad(e.to_string()))?;
        if let Some(prev) = removed_paths.last() {
            if p <= *prev {
                return Err(bad("removed_paths not strictly sorted".to_string()));
            }
        }
        removed_paths.push(p);
    }

    let ent_count = r.u32().map_err(bad)? as usize;
    if ent_count > (body_len.saturating_sub(r.pos)) / 50 {
        return Err(bad("entry count exceeds buffer".to_string()));
    }
    let mut entries: Vec<ManifestV2Entry> = Vec::with_capacity(ent_count);
    for _ in 0..ent_count {
        let e = decode_entry(&mut r).map_err(bad)?;
        if let Some(prev) = entries.last() {
            if e.path <= prev.path {
                return Err(bad(format!("entries not strictly sorted at {:?}", e.path)));
            }
        }
        entries.push(e);
    }
    r.finish().map_err(bad)?;
    Ok(Pvm3Manifest {
        kind,
        chain_depth,
        parent,
        label,
        pack_id,
        cdc_config,
        peeling_enabled,
        packed_chunks,
        unique_chunks,
        reused_chunks,
        peeled_files,
        raw_files,
        removed_paths,
        entries,
    })
}

/// Build a `Pvm3Manifest` for a new snapshot: emit a compact `Delta` relative
/// to `parent_entries` when `parent_depth < MAX_MANIFEST_DELTA_DEPTH` and the
/// delta is actually smaller than a full `Base`.
pub(crate) fn build_pvm3_manifest(
    manifest: &ManifestV2,
    parent_entries: Option<&[ManifestV2Entry]>,
    parent_depth: u16,
) -> Pvm3Manifest {
    let make_base = || Pvm3Manifest {
        kind: MANIFEST_KIND_BASE,
        chain_depth: 0,
        parent: manifest.parent.clone(),
        label: manifest.label.clone(),
        pack_id: manifest.pack_id.clone(),
        cdc_config: manifest.cdc_config,
        peeling_enabled: manifest.peeling_enabled,
        packed_chunks: manifest.packed_chunks,
        unique_chunks: manifest.unique_chunks,
        reused_chunks: manifest.reused_chunks,
        peeled_files: manifest.peeled_files,
        raw_files: manifest.raw_files,
        removed_paths: Vec::new(),
        entries: manifest.entries.clone(),
    };
    let (Some(parent_id), Some(prev)) = (&manifest.parent, parent_entries) else {
        return make_base();
    };
    if parent_depth >= MAX_MANIFEST_DELTA_DEPTH {
        return make_base();
    }
    let _ = parent_id;
    let mut removed_paths = Vec::new();
    let mut upserted = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < prev.len() && j < manifest.entries.len() {
        match prev[i].path.cmp(&manifest.entries[j].path) {
            std::cmp::Ordering::Less => {
                removed_paths.push(prev[i].path.clone());
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                upserted.push(manifest.entries[j].clone());
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                if prev[i] != manifest.entries[j] {
                    upserted.push(manifest.entries[j].clone());
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < prev.len() {
        removed_paths.push(prev[i].path.clone());
        i += 1;
    }
    while j < manifest.entries.len() {
        upserted.push(manifest.entries[j].clone());
        j += 1;
    }
    if removed_paths.len() + upserted.len() >= manifest.entries.len() && !manifest.entries.is_empty() {
        return make_base();
    }
    Pvm3Manifest {
        kind: MANIFEST_KIND_DELTA,
        chain_depth: parent_depth + 1,
        parent: manifest.parent.clone(),
        label: manifest.label.clone(),
        pack_id: manifest.pack_id.clone(),
        cdc_config: manifest.cdc_config,
        peeling_enabled: manifest.peeling_enabled,
        packed_chunks: manifest.packed_chunks,
        unique_chunks: manifest.unique_chunks,
        reused_chunks: manifest.reused_chunks,
        peeled_files: manifest.peeled_files,
        raw_files: manifest.raw_files,
        removed_paths,
        entries: upserted,
    }
}

/// Apply one or more `Delta` `Pvm3Manifest`s (oldest-first) in place on top of
/// `base_entries`, eliminating per-step full-table clones and re-sorts while
/// preserving every intermediate `peeled_files`/`raw_files` invariant check.
pub(crate) fn apply_pvm3_deltas_in_place(
    mut entries: Vec<ManifestV2Entry>,
    deltas_oldest_first: Vec<Pvm3Manifest>,
) -> Result<ManifestV2> {
    let total_ops: usize = deltas_oldest_first
        .iter()
        .map(|d| d.removed_paths.len() + d.entries.len())
        .sum();
    let use_map = total_ops > 16;
    let mut by_path: HashMap<String, usize> = if use_map {
        let mut m = HashMap::with_capacity(entries.len());
        for (i, e) in entries.iter().enumerate() {
            m.insert(e.path.clone(), i);
        }
        m
    } else {
        HashMap::new()
    };
    let mut cur_peeled = entries.iter().filter(|e| e.is_peeled()).count();
    let mut need_sort = false;
    let mut last_hdr: Option<Pvm3Manifest> = None;
    for delta in deltas_oldest_first {
        for rpath in &delta.removed_paths {
            let found = if use_map {
                by_path.remove(rpath)
            } else {
                entries.iter().position(|e| e.path == *rpath)
            };
            if let Some(idx) = found {
                let last_idx = entries.len() - 1;
                if entries[idx].is_peeled() {
                    cur_peeled = cur_peeled.saturating_sub(1);
                }
                entries.swap_remove(idx);
                need_sort = true;
                if use_map && idx < last_idx {
                    let moved_path = entries[idx].path.clone();
                    by_path.insert(moved_path, idx);
                }
            }
        }
        for ne in delta.entries.iter() {
            let found = if use_map {
                by_path.get(&ne.path).copied()
            } else {
                entries.iter().position(|e| e.path == ne.path)
            };
            if let Some(idx) = found {
                if entries[idx].is_peeled() {
                    cur_peeled = cur_peeled.saturating_sub(1);
                }
                if ne.is_peeled() {
                    cur_peeled += 1;
                }
                entries[idx] = ne.clone();
            } else {
                if ne.is_peeled() {
                    cur_peeled += 1;
                }
                let idx = entries.len();
                if use_map {
                    by_path.insert(ne.path.clone(), idx);
                }
                entries.push(ne.clone());
                need_sort = true;
            }
        }
        let cur_raw = entries.len() - cur_peeled;
        if cur_peeled != delta.peeled_files || cur_raw != delta.raw_files {
            return Err(VaultError::InvalidManifest(
                "PVM3 peeled_files/raw_files mismatch after materialization".to_string(),
            ));
        }
        last_hdr = Some(delta);
    }
    if need_sort {
        entries.sort_by(|a, b| a.path.cmp(&b.path));
    }
    let hdr = last_hdr.ok_or_else(|| {
        VaultError::InvalidManifest("empty PVM3 delta chain".to_string())
    })?;
    Ok(ManifestV2 {
        parent: hdr.parent,
        label: hdr.label,
        pack_id: hdr.pack_id,
        cdc_config: hdr.cdc_config,
        peeling_enabled: hdr.peeling_enabled,
        packed_chunks: hdr.packed_chunks,
        unique_chunks: hdr.unique_chunks,
        reused_chunks: hdr.reused_chunks,
        peeled_files: hdr.peeled_files,
        raw_files: hdr.raw_files,
        entries,
    })
}

pub(crate) fn materialize_pvm3_base(
    hdr: &Pvm3Manifest,
    entries: Vec<ManifestV2Entry>,
) -> Result<ManifestV2> {
    let actual_peeled = entries.iter().filter(|e| e.is_peeled()).count();
    let actual_raw = entries.len() - actual_peeled;
    if actual_peeled != hdr.peeled_files || actual_raw != hdr.raw_files {
        return Err(VaultError::InvalidManifest(
            "PVM3 peeled_files/raw_files mismatch after materialization".to_string(),
        ));
    }
    Ok(ManifestV2 {
        parent: hdr.parent.clone(),
        label: hdr.label.clone(),
        pack_id: hdr.pack_id.clone(),
        cdc_config: hdr.cdc_config,
        peeling_enabled: hdr.peeling_enabled,
        packed_chunks: hdr.packed_chunks,
        unique_chunks: hdr.unique_chunks,
        reused_chunks: hdr.reused_chunks,
        peeled_files: hdr.peeled_files,
        raw_files: hdr.raw_files,
        entries,
    })
}

// ---------------------------------------------------------------------------
// Generic CRC32C-framed append-only WAL helper
// ---------------------------------------------------------------------------

fn append_wal_record_mode(
    path: &Path,
    magic: &[u8; 8],
    payload: &[u8],
    mode: Option<crate::crypto::DurabilityMode>,
) -> Result<u64> {
    let len = u32::try_from(payload.len())
        .map_err(|_| VaultError::InvalidManifest("WAL record exceeds u32".to_string()))?;
    let crc = crc32c(payload);
    let mut f = match OpenOptions::new().create(true).append(true).open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            OpenOptions::new().create(true).append(true).open(path)?
        }
        Err(e) => return Err(e.into()),
    };
    let cur_len = f.metadata()?.len();
    let created = cur_len == 0;
    let mut buf = Vec::with_capacity(if created { 8 } else { 0 } + 4 + payload.len() + 4);
    if created {
        buf.extend_from_slice(magic);
    }
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(payload);
    buf.extend_from_slice(&crc.to_le_bytes());
    f.write_all(&buf)?;
    match mode {
        Some(crate::crypto::DurabilityMode::FullFsync) => {
            f.sync_all()?;
            if created {
                if let Some(parent) = path.parent() {
                    sync_dir(parent);
                }
            }
        }
        Some(crate::crypto::DurabilityMode::SyncData) => {
            f.sync_data()?;
        }
        Some(crate::crypto::DurabilityMode::DeferredFlush) | None => {}
    }
    Ok(cur_len + buf.len() as u64)
}

fn append_wal_record(path: &Path, magic: &[u8; 8], payload: &[u8], do_sync: bool) -> Result<u64> {
    append_wal_record_mode(
        path,
        magic,
        payload,
        if do_sync {
            Some(crate::crypto::DurabilityMode::FullFsync)
        } else {
            None
        },
    )
}

/// Read all valid CRC32C-verified records from a WAL file. Returns
/// `(records, valid_prefix_len)`. A torn/corrupt trailing record stops replay
/// cleanly without failing so crash leftovers never lose committed data.
fn read_wal_records(path: &Path, magic: &[u8; 8]) -> Result<(Vec<Vec<u8>>, u64)> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(e) => return Err(e.into()),
    };
    if bytes.len() < 8 || &bytes[..8] != magic {
        return Ok((Vec::new(), 0));
    }
    let mut cur = 8usize;
    let mut out = Vec::new();
    while cur + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        if len > MAX_WAL_RECORD_BYTES {
            break;
        }
        let end = match cur
            .checked_add(4)
            .and_then(|s| s.checked_add(len as usize))
            .and_then(|s| s.checked_add(4))
        {
            Some(e) if e <= bytes.len() => e,
            _ => break,
        };
        let payload = &bytes[cur + 4..end - 4];
        let want_crc = u32::from_le_bytes(bytes[end - 4..end].try_into().unwrap());
        if crc32c(payload) != want_crc {
            break;
        }
        out.push(payload.to_vec());
        cur = end;
    }
    Ok((out, cur as u64))
}

fn truncate_wal_to(path: &Path, len: u64) {
    if let Ok(f) = OpenOptions::new().write(true).open(path) {
        let _ = f.set_len(len);
        let _ = f.sync_all();
    }
}

// ---------------------------------------------------------------------------
// Chunk index WAL (`index/chunks.wal`)
// ---------------------------------------------------------------------------

pub(crate) fn chunks_wal_path(vault_root: &Path) -> PathBuf {
    vault_root.join(crate::index::INDEX_REL_DIR).join(CHUNKS_WAL_FILE)
}

pub(crate) fn chunks_wal_size(vault_root: &Path) -> u64 {
    fs::metadata(chunks_wal_path(vault_root))
        .map(|m| m.len())
        .unwrap_or(0)
}

pub(crate) fn encode_chunk_wal_batch(entries: &[([u8; 32], ChunkLoc)]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(4 + entries.len() * 88);
    let count = u32::try_from(entries.len())
        .map_err(|_| VaultError::CorruptIndex("chunk WAL batch overflow".to_string()))?;
    out.extend_from_slice(&count.to_le_bytes());
    for (digest, loc) in entries {
        out.extend_from_slice(digest);
        out.extend_from_slice(&decode_hex64(&loc.pack_id)?);
        out.extend_from_slice(&loc.raw_len.to_le_bytes());
        push_str_u16(&mut out, &loc.pack_path, "chunk WAL pack_path")?;
    }
    Ok(out)
}

fn decode_chunk_wal_batch(payload: &[u8]) -> std::result::Result<Vec<([u8; 32], ChunkLoc)>, String> {
    let mut r = Reader::new(payload);
    let count = r.u32()? as usize;
    if count > (payload.len().saturating_sub(4)) / 74 {
        return Err("chunk WAL count exceeds buffer".to_string());
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let digest = r.hash32()?;
        let pack_id = hex_sha256(&r.hash32()?);
        let raw_len = r.u64()?;
        let pack_path = r.str_u16()?;
        safe_rel_path(&pack_path).map_err(|e| e.to_string())?;
        out.push((
            digest,
            ChunkLoc {
                pack_id,
                pack_path,
                raw_len,
            },
        ));
    }
    r.finish()?;
    Ok(out)
}

pub(crate) fn append_chunks_wal(
    vault_root: &Path,
    entries: &[([u8; 32], ChunkLoc)],
    do_sync: bool,
) -> Result<u64> {
    if entries.is_empty() {
        return Ok(chunks_wal_size(vault_root));
    }
    let payload = encode_chunk_wal_batch(entries)?;
    append_wal_record(&chunks_wal_path(vault_root), CHUNKS_WAL_MAGIC, &payload, do_sync)
}

/// Replay valid entries from `index/chunks.wal` (returns `(entries, wal_record_count)`).
pub(crate) fn load_chunks_wal(vault_root: &Path) -> Result<(Vec<([u8; 32], ChunkLoc)>, usize)> {
    let (records, _) = read_wal_records(&chunks_wal_path(vault_root), CHUNKS_WAL_MAGIC)?;
    let mut out = Vec::new();
    let mut count = 0usize;
    for rec in records {
        if let Ok(batch) = decode_chunk_wal_batch(&rec) {
            count += batch.len();
            out.extend(batch);
        } else {
            break;
        }
    }
    Ok((out, count))
}

pub(crate) fn clear_chunks_wal(vault_root: &Path) {
    let _ = fs::remove_file(chunks_wal_path(vault_root));
}

// ---------------------------------------------------------------------------
// Stat-cache WAL (`index/stat_cache.wal`)
// ---------------------------------------------------------------------------

pub(crate) fn stat_wal_path(vault_root: &Path) -> PathBuf {
    vault_root.join(crate::index::INDEX_REL_DIR).join(STAT_WAL_FILE)
}

pub(crate) fn stat_wal_size(vault_root: &Path) -> u64 {
    fs::metadata(stat_wal_path(vault_root))
        .map(|m| m.len())
        .unwrap_or(0)
}

pub(crate) fn encode_stat_wal_batch(
    upserts: &[(String, StatCacheEntry)],
    removed: &[String],
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(8 + upserts.len() * 112 + removed.len() * 24);
    out.extend_from_slice(&(removed.len() as u32).to_le_bytes());
    for p in removed {
        push_str_u16(&mut out, p, "stat WAL removed")?;
    }
    out.extend_from_slice(&(upserts.len() as u32).to_le_bytes());
    for (path, entry) in upserts {
        push_str_u16(&mut out, path, "stat WAL path")?;
        out.extend_from_slice(&entry.stat.mtime_sec.to_le_bytes());
        out.extend_from_slice(&entry.stat.mtime_nsec.to_le_bytes());
        out.extend_from_slice(&entry.stat.ctime_sec.to_le_bytes());
        out.extend_from_slice(&entry.stat.ctime_nsec.to_le_bytes());
        out.extend_from_slice(&entry.stat.size.to_le_bytes());
        out.extend_from_slice(&entry.stat.ino.to_le_bytes());
        out.extend_from_slice(&entry.stat.dev.to_le_bytes());
        out.extend_from_slice(&entry.stat.mode.to_le_bytes());
        out.extend_from_slice(&entry.file_sha256);
    }
    Ok(out)
}

fn decode_stat_wal_batch(
    payload: &[u8],
) -> std::result::Result<(Vec<(String, StatCacheEntry)>, Vec<String>), String> {
    let mut r = Reader::new(payload);
    let rem_count = r.u32()? as usize;
    if rem_count > payload.len() / 3 {
        return Err("stat WAL rem_count overflow".to_string());
    }
    let mut removed = Vec::with_capacity(rem_count);
    for _ in 0..rem_count {
        let p = r.str_u16()?;
        safe_rel_path(&p).map_err(|e| e.to_string())?;
        removed.push(p);
    }
    let up_count = r.u32()? as usize;
    if up_count > payload.len().saturating_sub(r.pos) / 90 {
        return Err("stat WAL up_count overflow".to_string());
    }
    let mut upserts = Vec::with_capacity(up_count);
    for _ in 0..up_count {
        let path = r.str_u16()?;
        safe_rel_path(&path).map_err(|e| e.to_string())?;
        let mtime_sec = r.i64()?;
        let mtime_nsec = r.u32()?;
        let ctime_sec = r.i64()?;
        let ctime_nsec = r.u32()?;
        let size = r.u64()?;
        let ino = r.u64()?;
        let dev = r.u64()?;
        let mode = r.u32()?;
        let file_sha256 = r.hash32()?;
        upserts.push((
            path,
            StatCacheEntry {
                stat: FileStatKey {
                    mtime_sec,
                    mtime_nsec,
                    ctime_sec,
                    ctime_nsec,
                    size,
                    ino,
                    dev,
                    mode,
                },
                file_sha256,
                chunks: Vec::new(),
            },
        ));
    }
    r.finish()?;
    Ok((upserts, removed))
}

pub(crate) fn append_stat_wal(
    vault_root: &Path,
    upserts: &[(String, StatCacheEntry)],
    removed: &[String],
    do_sync: bool,
) -> Result<u64> {
    if upserts.is_empty() && removed.is_empty() {
        return Ok(stat_wal_size(vault_root));
    }
    let payload = encode_stat_wal_batch(upserts, removed)?;
    append_wal_record(&stat_wal_path(vault_root), STAT_WAL_MAGIC, &payload, do_sync)
}

pub(crate) fn replay_stat_wal(
    vault_root: &Path,
) -> Vec<(Vec<(String, StatCacheEntry)>, Vec<String>)> {
    let Ok((records, _)) = read_wal_records(&stat_wal_path(vault_root), STAT_WAL_MAGIC) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for rec in records {
        if let Ok(batch) = decode_stat_wal_batch(&rec) {
            out.push(batch);
        } else {
            break;
        }
    }
    out
}

pub(crate) fn clear_stat_wal(vault_root: &Path) {
    let _ = fs::remove_file(stat_wal_path(vault_root));
}

// ---------------------------------------------------------------------------
// Single-inode atomic commit journal (`commit.wal`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct CommitRecord {
    pub snapshot_id: SnapshotId,
    pub parent_id: Option<SnapshotId>,
    pub pack_id: String,
    pub pack_bytes: Vec<u8>,
    pub manifest_bytes: Vec<u8>,
    pub index_entries: Vec<([u8; 32], ChunkLoc)>,
}

pub(crate) fn commit_wal_path(vault_root: &Path) -> PathBuf {
    vault_root.join(COMMIT_WAL_FILE)
}

pub(crate) fn commit_wal_size(vault_root: &Path) -> u64 {
    fs::metadata(commit_wal_path(vault_root))
        .map(|m| m.len())
        .unwrap_or(0)
}

pub(crate) fn encode_commit_record(rec: &CommitRecord) -> Result<Vec<u8>> {
    let idx_bytes = encode_chunk_wal_batch(&rec.index_entries)?;
    let mut out = Vec::with_capacity(
        128 + rec.pack_bytes.len() + rec.manifest_bytes.len() + idx_bytes.len(),
    );
    out.extend_from_slice(&decode_hex64(rec.snapshot_id.as_str())?);
    match &rec.parent_id {
        None => {
            out.push(0);
            out.extend_from_slice(&[0u8; 32]);
        }
        Some(p) => {
            out.push(1);
            out.extend_from_slice(&decode_hex64(p.as_str())?);
        }
    }
    out.extend_from_slice(&decode_hex64(&rec.pack_id)?);
    out.extend_from_slice(&(rec.pack_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&rec.pack_bytes);
    out.extend_from_slice(&(rec.manifest_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&rec.manifest_bytes);
    out.extend_from_slice(&(idx_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&idx_bytes);
    let body_sha = sha256(&out);
    out.extend_from_slice(&body_sha);
    Ok(out)
}

pub(crate) fn decode_commit_record(payload: &[u8]) -> std::result::Result<CommitRecord, String> {
    if payload.len() < 32 {
        return Err("commit record truncated".to_string());
    }
    let body_len = payload.len() - 32;
    let body = &payload[..body_len];
    let want_sha: [u8; 32] = payload[body_len..].try_into().unwrap();
    if sha256(body) != want_sha {
        return Err("commit record SHA-256 mismatch".to_string());
    }
    let mut r = Reader::new(body);
    let snapshot_id = SnapshotId(hex_sha256(&r.hash32()?));
    let has_parent = r.u8()?;
    let parent_raw = r.hash32()?;
    let parent_id = match has_parent {
        0 => None,
        1 => Some(SnapshotId(hex_sha256(&parent_raw))),
        other => return Err(format!("bad has_parent {other}")),
    };
    let pack_id = hex_sha256(&r.hash32()?);
    let pack_bytes = r.bytes_u32()?.to_vec();
    let manifest_bytes = r.bytes_u32()?.to_vec();
    let idx_raw = r.bytes_u32()?;
    let index_entries = decode_chunk_wal_batch(idx_raw)?;
    r.finish()?;
    Ok(CommitRecord {
        snapshot_id,
        parent_id,
        pack_id,
        pack_bytes,
        manifest_bytes,
        index_entries,
    })
}

/// Persist one atomic transaction record in `commit.wal` with a single barrier.
pub(crate) fn append_commit_wal_mode(
    vault_root: &Path,
    rec: &CommitRecord,
    durability: crate::crypto::DurabilityMode,
) -> Result<u64> {
    let payload = encode_commit_record(rec)?;
    append_wal_record_mode(
        &commit_wal_path(vault_root),
        COMMIT_WAL_MAGIC,
        &payload,
        Some(durability),
    )
}

pub(crate) fn write_torn_commit_wal(vault_root: &Path, rec: &CommitRecord) -> Result<()> {
    let payload = encode_commit_record(rec)?;
    let path = commit_wal_path(vault_root);
    let len = payload.len() as u32;
    let mut f = OpenOptions::new().create(true).append(true).open(&path)?;
    if f.metadata()?.len() == 0 {
        f.write_all(COMMIT_WAL_MAGIC)?;
    }
    f.write_all(&len.to_le_bytes())?;
    let cut = (payload.len() / 2).max(1);
    f.write_all(&payload[..cut])?;
    f.flush()?;
    Ok(())
}

/// Materialize one committed `CommitRecord` idempotently into `packs/`,
/// `manifests/`, `index/chunks.wal`, and `HEAD` without extra per-file
/// `F_FULLFSYNC`s (durability is already anchored by `commit.wal`).
pub(crate) fn materialize_commit_record(vault_root: &Path, rec: &CommitRecord) -> Result<()> {
    let pack_dest = vault_root.join("packs").join(format!("{}.pzm", rec.pack_id));
    if !pack_dest.exists() {
        write_fast_atomic(&pack_dest, &rec.pack_bytes, &rec.pack_id[..8])?;
    }
    let manifest_dest = vault_root
        .join("manifests")
        .join(format!("{}.manifest", rec.snapshot_id.as_str()));
    if !manifest_dest.exists() {
        write_fast_atomic(&manifest_dest, &rec.manifest_bytes, &rec.snapshot_id.0[..8])?;
    }
    if !rec.index_entries.is_empty() && vault_root.join("index").join("chunks.idx").exists() {
        let cwal = chunks_wal_path(vault_root);
        if cwal.exists() {
            let (valid_recs, valid_len) = read_wal_records(&cwal, CHUNKS_WAL_MAGIC)?;
            let flen = fs::metadata(&cwal).map(|m| m.len()).unwrap_or(0);
            if valid_len == 0 && flen > 0 {
                let _ = fs::remove_file(&cwal);
            } else if valid_len < flen && !valid_recs.is_empty() {
                truncate_wal_to(&cwal, valid_len);
            } else if valid_len < flen {
                let _ = fs::remove_file(&cwal);
            }
        }
        let missing: Vec<([u8; 32], ChunkLoc)> = match crate::index::try_load_index(vault_root) {
            Ok(Some(idx)) => rec
                .index_entries
                .iter()
                .filter(|(d, _)| !idx.contains_key(d))
                .cloned()
                .collect(),
            _ => Vec::new(),
        };
        if !missing.is_empty() {
            let _ = append_chunks_wal(vault_root, &missing, false);
        }
    }
    let head_dest = vault_root.join("HEAD");
    write_fast_atomic(
        &head_dest,
        format!("{}\n", rec.snapshot_id.as_str()).as_bytes(),
        "head",
    )?;
    Ok(())
}

/// Buffered temp-write + rename without calling `F_FULLFSYNC` (used only after
/// `commit.wal` has already been durably synced, or for strictly-derived caches).
pub(crate) fn write_fast_atomic(dest: &Path, bytes: &[u8], tag: &str) -> Result<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let name = dest
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let tmp = parent.join(format!("{name}.tmp-{}-{tag}", std::process::id()));
    let mut f = match File::create(&tmp) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(parent)?;
            File::create(&tmp)?
        }
        Err(e) => return Err(e.into()),
    };
    f.write_all(bytes)?;
    f.flush()?;
    drop(f);
    fs::rename(&tmp, dest)?;
    Ok(())
}

/// Truncate `commit.wal` once materialized artifacts are synced (called on
/// compaction threshold, `gc`, `compact`, and `rebuild_index`).
pub(crate) fn checkpoint_commit_wal(vault_root: &Path) -> Result<()> {
    let p = commit_wal_path(vault_root);
    if !p.exists() {
        return Ok(());
    }
    sync_dir(&vault_root.join("packs"));
    sync_dir(&vault_root.join("manifests"));
    sync_dir(&vault_root.join("index"));
    sync_dir(vault_root);
    let _ = fs::remove_file(&p);
    sync_dir(vault_root);
    Ok(())
}

/// Flush `commit.wal` with a single hardware barrier (`F_FULLFSYNC` on macOS)
/// and checkpoint it if it exceeds the compaction threshold. Used to commit a
/// burst of [`crate::DurabilityMode::DeferredFlush`] snapshots durably.
pub(crate) fn sync_commit_wal(vault_root: &Path) -> Result<()> {
    let p = commit_wal_path(vault_root);
    let len = match fs::metadata(&p) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    if len == 0 {
        return Ok(());
    }
    let f = OpenOptions::new().write(true).open(&p)?;
    f.sync_all()?;
    drop(f);
    sync_dir(vault_root);
    if len >= COMMIT_WAL_COMPACT_BYTES {
        checkpoint_commit_wal(vault_root)?;
    }
    Ok(())
}

/// Verify record SHA-256 and extract just `snapshot_id` without cloning pack/manifest blobs.
fn commit_record_snapshot_id(payload: &[u8]) -> std::result::Result<SnapshotId, String> {
    if payload.len() < 32 + 32 {
        return Err("commit record truncated".to_string());
    }
    let body_len = payload.len() - 32;
    let body = &payload[..body_len];
    let want_sha: [u8; 32] = payload[body_len..].try_into().unwrap();
    if sha256(body) != want_sha {
        return Err("commit record SHA-256 mismatch".to_string());
    }
    let snap: [u8; 32] = body[..32].try_into().unwrap();
    Ok(SnapshotId(hex_sha256(&snap)))
}

/// Same as `recover_commit_wal`, also returning any already-decoded
/// [`ChunkIndex`] and parsed `HEAD` string so cold `--changed` opens avoid
/// re-reading `HEAD` and double-decoding `chunks.idx`.
pub(crate) fn recover_commit_wal_with_index(
    vault_root: &Path,
) -> Result<(bool, Option<crate::index::ChunkIndex>, Option<String>)> {
    let path = commit_wal_path(vault_root);
    let file_len = match fs::metadata(&path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((false, None, None)),
        Err(e) => return Err(e.into()),
    };
    if file_len == 0 {
        let _ = fs::remove_file(&path);
        return Ok((false, None, None));
    }
    let (records, valid_len) = read_wal_records(&path, COMMIT_WAL_MAGIC)?;
    let mut cur_head = fs::read_to_string(vault_root.join("HEAD"))
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let mut replayed = false;
    let mut cached_index: Option<crate::index::ChunkIndex> = None;
    let mut valid_ids: Vec<SnapshotId> = Vec::with_capacity(records.len());
    for raw in &records {
        match commit_record_snapshot_id(raw) {
            Ok(id) => valid_ids.push(id),
            Err(_) => break,
        }
    }
    let head_pos = cur_head
        .as_deref()
        .and_then(|h| valid_ids.iter().position(|id| id.as_str() == h));
    let mut decoded_records: Vec<CommitRecord> = Vec::new();
    let start_idx = match head_pos {
        Some(idx) => {
            // Re-verify pack, manifest, and derived chunks.wal entries for the
            // HEAD record only (avoiding decoding earlier already-committed blobs).
            let rec = decode_commit_record(&records[idx]).ok();
            let (pack_ok, man_ok, idx_ok) = if let Some(ref r) = rec {
                let pack_ok = vault_root
                    .join("packs")
                    .join(format!("{}.pzm", r.pack_id))
                    .exists();
                let man_ok = vault_root
                    .join("manifests")
                    .join(format!("{}.manifest", r.snapshot_id.as_str()))
                    .exists();
                let idx_ok = if r.index_entries.is_empty()
                    || !vault_root.join("index").join("chunks.idx").exists()
                {
                    true
                } else {
                    match crate::index::try_load_index(vault_root) {
                        Ok(Some(ci)) => {
                            let ok = r.index_entries.iter().all(|(d, _)| ci.contains_key(d));
                            cached_index = Some(ci);
                            ok
                        }
                        _ => false,
                    }
                };
                (pack_ok, man_ok, idx_ok)
            } else {
                (false, false, false)
            };
            let replay_from = if pack_ok && man_ok && idx_ok { idx + 1 } else { idx };
            if replay_from < valid_ids.len() {
                if replay_from == idx {
                    if let Some(r) = rec {
                        decoded_records.push(r);
                    }
                    for raw in &records[idx + 1..valid_ids.len()] {
                        match decode_commit_record(raw) {
                            Ok(r) => decoded_records.push(r),
                            Err(_) => break,
                        }
                    }
                } else {
                    for raw in &records[replay_from..valid_ids.len()] {
                        match decode_commit_record(raw) {
                            Ok(r) => decoded_records.push(r),
                            Err(_) => break,
                        }
                    }
                }
            }
            0
        }
        None => {
            if let Some(first_raw) = records.first().filter(|_| !valid_ids.is_empty()) {
                if let Ok(first) = decode_commit_record(first_raw) {
                    if first.parent_id.as_ref().map(|p| p.as_str()) == cur_head.as_deref() {
                        decoded_records.push(first);
                        for raw in &records[1..valid_ids.len()] {
                            match decode_commit_record(raw) {
                                Ok(r) => decoded_records.push(r),
                                Err(_) => break,
                            }
                        }
                    }
                }
            }
            0
        }
    };

    for rec in &decoded_records[start_idx..] {
        // Guard against replaying a record whose manifest bytes fail id integrity
        // (for PVAE-encrypted manifests, skip the plaintext id check during unkeyed open;
        // authentication + id check happen on load_manifest_any_depth with the key).
        if !crate::crypto::is_encrypted(&rec.manifest_bytes) {
            let plain_man = match unwrap_pvm3(rec.manifest_bytes.clone()) {
                Ok(b) => b,
                Err(_) => break,
            };
            let recomputed_id = crate::manifest::compute_snapshot_id(&rec.parent_id, &plain_man);
            if recomputed_id != rec.snapshot_id {
                break;
            }
        }
        materialize_commit_record(vault_root, rec)?;
        cur_head = Some(rec.snapshot_id.as_str().to_string());
        cached_index = None;
        replayed = true;
    }

    if valid_len < file_len {
        truncate_wal_to(&path, valid_len);
    }
    if replayed {
        // Sync materialized state after recovery so repeated crashes stay safe.
        checkpoint_commit_wal(vault_root)?;
    }
    Ok((replayed, cached_index, cur_head))
}

/// Helper used by `Vault::create_snapshot` when writing a snapshot manifest file
/// using `write_atomic` (legacy path).
pub(crate) fn write_manifest_atomic(dest: &Path, bytes: &[u8], tag: &str) -> Result<()> {
    write_atomic(dest, bytes, tag)
}

/// Read raw bytes from a file path seeking from start (used only in tests/helpers).
#[allow(dead_code)]
pub(crate) fn read_file_slice(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    let n = f.read(&mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(path: &str, size: u64, fill: u8) -> ManifestV2Entry {
        ManifestV2Entry {
            path: path.to_string(),
            sha256: hex_sha256(&[fill; 32]),
            mode: 0o644,
            size,
            mtime: 1_700_000_000,
            repr: FileRepr::Raw,
            pack_id: hex_sha256(&[0xAA; 32]),
            pack_path: path.to_string(),
            chunks: if size == 0 {
                Vec::new()
            } else {
                vec![ChunkRef {
                    sha256: [fill; 32],
                    len: size,
                }]
            },
        }
    }

    #[test]
    fn pvm3_base_and_delta_roundtrip_and_crc_check() {
        let base_m = ManifestV2 {
            parent: None,
            label: "base".to_string(),
            pack_id: hex_sha256(&[0x11; 32]),
            cdc_config: CdcConfig::default(),
            peeling_enabled: true,
            packed_chunks: 2,
            unique_chunks: 2,
            reused_chunks: 0,
            peeled_files: 0,
            raw_files: 5,
            entries: vec![
                sample_entry("a.rs", 10, 1),
                sample_entry("b.rs", 20, 2),
                sample_entry("c.rs", 0, 3),
                sample_entry("e.rs", 30, 4),
                sample_entry("f.rs", 40, 5),
            ],
        };
        let pvm_base = build_pvm3_manifest(&base_m, None, 0);
        assert_eq!(pvm_base.kind, MANIFEST_KIND_BASE);
        let mut raw = encode_pvm3(&pvm_base).unwrap();
        let dec = decode_pvm3(&raw).unwrap();
        assert_eq!(materialize_pvm3_base(&dec, dec.entries.clone()).unwrap(), base_m);

        raw[20] ^= 1;
        assert!(decode_pvm3(&raw).is_err());

        let mut next_m = base_m.clone();
        next_m.parent = Some(SnapshotId(hex_sha256(&[0x99; 32])));
        next_m.label = "delta".to_string();
        next_m.entries.retain(|e| e.path != "c.rs");
        next_m.entries[0] = sample_entry("a.rs", 15, 7);
        next_m.entries.push(sample_entry("d.rs", 5, 8));
        next_m.entries.sort_by(|a, b| a.path.cmp(&b.path));
        next_m.raw_files = 5;

        let pvm_delta = build_pvm3_manifest(&next_m, Some(&base_m.entries), 0);
        assert_eq!(pvm_delta.kind, MANIFEST_KIND_DELTA);
        assert_eq!(pvm_delta.removed_paths, vec!["c.rs".to_string()]);
        assert_eq!(pvm_delta.entries.len(), 2);
        let enc_d = encode_pvm3(&pvm_delta).unwrap();
        let dec_d = decode_pvm3(&enc_d).unwrap();
        let applied = apply_pvm3_deltas_in_place(base_m.entries.clone(), vec![dec_d]).unwrap();
        assert_eq!(applied, next_m);
    }

    #[test]
    fn wal_torn_tail_stops_safely() {
        let dir = std::env::temp_dir().join(format!("pzm_wal_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("chunks.wal");
        let e1 = vec![(
            [1u8; 32],
            ChunkLoc {
                pack_id: hex_sha256(&[2u8; 32]),
                pack_path: "a.bin".to_string(),
                raw_len: 12,
            },
        )];
        append_wal_record(&p, CHUNKS_WAL_MAGIC, &encode_chunk_wal_batch(&e1).unwrap(), false).unwrap();
        let mut f = OpenOptions::new().append(true).open(&p).unwrap();
        f.write_all(&[0xFF, 0x00, 0x11, 0x00, 0xAA, 0xBB]).unwrap();
        drop(f);
        let (recs, valid_len) = read_wal_records(&p, CHUNKS_WAL_MAGIC).unwrap();
        assert_eq!(recs.len(), 1);
        assert!(valid_len < fs::metadata(&p).unwrap().len());
        let decoded = decode_chunk_wal_batch(&recs[0]).unwrap();
        assert_eq!(decoded, e1);
        let _ = fs::remove_dir_all(&dir);
    }
}
