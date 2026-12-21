#![forbid(unsafe_code)]

//! Persistent, rebuildable binary chunk location index (`index/chunks.idx`).
//!
//! Format (`PVCI\x01\0\0\0`):
//! - Header (24 bytes): magic `[8]`, `pack_count: u64 LE`, `entry_count: u64 LE`
//! - Pack table: `pack_count` × `[u8; 32]` (sorted unique pack IDs)
//! - Entries (`entry_count`, sorted ascending by `chunk_sha256`):
//!   - `chunk_sha256`: `[u8; 32]`
//!   - `pack_idx`: `u32 LE` (`< pack_count`)
//!   - `raw_len`: `u64 LE`
//!   - `entry_path_len`: `u16 LE`
//!   - `entry_path`: UTF-8 bytes (validated by `safe_rel_path`)
//! - Footer (36 bytes): `body_crc32: u32 LE`, `body_sha256: [u8; 32]`
//!
//! The index is strictly a derived acceleration structure: deleting or
//! corrupting it never loses data, and `rebuild_index()` reconstructs it
//! solely from `packs/*.pzm`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use prism_archive::StreamArchiveReader;
use prism_isa::{crc32_ieee, hex_sha256, sha256};

use crate::manifest::{decode_hex64, is_hex64, safe_rel_path};
use crate::{list_dir_sorted, write_atomic, Result, VaultError};

const INDEX_MAGIC: &[u8; 8] = b"PVCI\x01\0\0\0";
/// Fast `PZS\x07` level-1 wrapper for `index/chunks.idx` (readers still accept `PVZ\x01` and raw `PVCI\x01`).
const INDEX_V7_WRAP_MAGIC: &[u8; 8] = b"PV7I\x01\0\0\0";
const HEADER_LEN: usize = 8 + 8 + 8;
const FOOTER_LEN: usize = 4 + 32;
pub(crate) const INDEX_REL_DIR: &str = "index";
pub(crate) const INDEX_FILE_NAME: &str = "chunks.idx";

/// Location of one content-addressed chunk inside an immutable `.pzm` pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkLoc {
    pub pack_id: String,
    pub pack_path: String,
    pub raw_len: u64,
}

/// Statistics returned by [`crate::Vault::rebuild_index`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildStats {
    pub packs_scanned: usize,
    pub packs_skipped: usize,
    pub chunks_indexed: usize,
    pub duplicate_chunks_skipped: usize,
}

/// In-memory view of the chunk location index.
#[derive(Debug, Clone, Default)]
pub(crate) struct ChunkIndex {
    entries: HashMap<[u8; 32], ChunkLoc>,
}

impl ChunkIndex {
    pub fn get(&self, digest: &[u8; 32]) -> Option<&ChunkLoc> {
        self.entries.get(digest)
    }

    pub fn contains_key(&self, digest: &[u8; 32]) -> bool {
        self.entries.contains_key(digest)
    }

    pub fn insert_if_absent(&mut self, digest: [u8; 32], loc: ChunkLoc) -> bool {
        if self.entries.contains_key(&digest) {
            false
        } else {
            self.entries.insert(digest, loc);
            true
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn prune_packs(&mut self, removed_packs: &HashSet<String>) -> usize {
        if removed_packs.is_empty() {
            return 0;
        }
        let before = self.entries.len();
        self.entries
            .retain(|_, loc| !removed_packs.contains(&loc.pack_id));
        before - self.entries.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8; 32], &ChunkLoc)> {
        self.entries.iter()
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut pack_set = BTreeSet::new();
        for loc in self.entries.values() {
            pack_set.insert(loc.pack_id.clone());
        }
        let pack_list: Vec<String> = pack_set.into_iter().collect();
        let pack_to_idx: BTreeMap<&str, u32> = pack_list
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_str(), i as u32))
            .collect();

        let mut body = Vec::with_capacity(
            HEADER_LEN + pack_list.len() * 32 + self.entries.len() * 64,
        );
        body.extend_from_slice(INDEX_MAGIC);
        body.extend_from_slice(&(pack_list.len() as u64).to_le_bytes());
        body.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());

        for pid in &pack_list {
            let raw = decode_hex64(pid)?;
            body.extend_from_slice(&raw);
        }

        let mut sorted_entries: Vec<(&[u8; 32], &ChunkLoc)> = self.entries.iter().collect();
        sorted_entries.sort_unstable_by_key(|(d, _)| *d);
        for (digest, loc) in sorted_entries {
            let path_bytes = loc.pack_path.as_bytes();
            let path_len = u16::try_from(path_bytes.len()).map_err(|_| {
                VaultError::InvalidPath(format!(
                    "chunk pack_path exceeds u16 length: {:?}",
                    loc.pack_path
                ))
            })?;
            let pack_idx = *pack_to_idx
                .get(loc.pack_id.as_str())
                .ok_or_else(|| VaultError::CorruptIndex("pack id missing from table".to_string()))?;
            body.extend_from_slice(digest);
            body.extend_from_slice(&pack_idx.to_le_bytes());
            body.extend_from_slice(&loc.raw_len.to_le_bytes());
            body.extend_from_slice(&path_len.to_le_bytes());
            body.extend_from_slice(path_bytes);
        }

        let crc = crc32_ieee(&body);
        let hash = sha256(&body);
        body.extend_from_slice(&crc.to_le_bytes());
        body.extend_from_slice(&hash);
        Ok(body)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let bad = |msg: &str| VaultError::CorruptIndex(msg.to_string());
        if bytes.len() < HEADER_LEN + FOOTER_LEN {
            return Err(bad("chunk index truncated"));
        }
        let body_len = bytes.len() - FOOTER_LEN;
        let body = &bytes[..body_len];
        let footer = &bytes[body_len..];
        if &body[..8] != INDEX_MAGIC {
            return Err(bad("bad chunk index magic"));
        }
        let want_crc = u32::from_le_bytes(footer[..4].try_into().unwrap());
        let want_sha: [u8; 32] = footer[4..36].try_into().unwrap();
        if crc32_ieee(body) != want_crc {
            return Err(bad("chunk index CRC32 mismatch"));
        }
        if sha256(body) != want_sha {
            return Err(bad("chunk index SHA-256 mismatch"));
        }

        let pack_count = u64::from_le_bytes(body[8..16].try_into().unwrap());
        let entry_count = u64::from_le_bytes(body[16..24].try_into().unwrap());
        let mut cur = HEADER_LEN;

        let pack_bytes_len = pack_count
            .checked_mul(32)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| bad("pack_count overflow"))?;
        if cur.checked_add(pack_bytes_len).map_or(true, |e| e > body_len) {
            return Err(bad("pack table truncated"));
        }
        let mut packs = Vec::with_capacity(usize::try_from(pack_count).unwrap_or(0));
        for _ in 0..pack_count {
            let pid_raw: [u8; 32] = body[cur..cur + 32].try_into().unwrap();
            packs.push(hex_sha256(&pid_raw));
            cur += 32;
        }

        let count_usize = usize::try_from(entry_count)
            .map_err(|_| bad("entry_count exceeds usize"))?;
        let mut entries = HashMap::with_capacity(count_usize);
        let mut prev_digest: Option<[u8; 32]> = None;
        for _ in 0..count_usize {
            if cur.checked_add(32 + 4 + 8 + 2).map_or(true, |e| e > body_len) {
                return Err(bad("chunk entry header truncated"));
            }
            let digest: [u8; 32] = body[cur..cur + 32].try_into().unwrap();
            cur += 32;
            let pack_idx = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap()) as usize;
            cur += 4;
            let raw_len = u64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let path_len = u16::from_le_bytes(body[cur..cur + 2].try_into().unwrap()) as usize;
            cur += 2;
            if cur.checked_add(path_len).map_or(true, |e| e > body_len) {
                return Err(bad("chunk entry path truncated"));
            }
            let path_str = std::str::from_utf8(&body[cur..cur + path_len])
                .map_err(|_| bad("chunk entry path is not UTF-8"))?
                .to_string();
            cur += path_len;
            safe_rel_path(&path_str)
                .map_err(|e| bad(&format!("unsafe chunk entry path: {e}")))?;
            if pack_idx >= packs.len() {
                return Err(bad("chunk entry pack_idx out of bounds"));
            }
            if let Some(prev) = prev_digest {
                if digest <= prev {
                    return Err(bad("chunk index entries not strictly sorted"));
                }
            }
            prev_digest = Some(digest);
            entries.insert(
                digest,
                ChunkLoc {
                    pack_id: packs[pack_idx].clone(),
                    pack_path: path_str,
                    raw_len,
                },
            );
        }
        if cur != body_len {
            return Err(bad("trailing bytes in chunk index"));
        }
        Ok(Self { entries })
    }
}

pub(crate) fn index_path(vault_root: &Path) -> PathBuf {
    vault_root.join(INDEX_REL_DIR).join(INDEX_FILE_NAME)
}

pub(crate) fn index_file_size(vault_root: &Path) -> u64 {
    fs::metadata(index_path(vault_root))
        .map(|m| m.len())
        .unwrap_or(0)
        .saturating_add(crate::metadata_v3::chunks_wal_size(vault_root))
}

/// Load the index from disk if present; return `Ok(None)` if missing, and
/// `Err(CorruptIndex)` if `chunks.idx` is present but malformed/corrupted.
/// Valid records in `index/chunks.wal` are replayed on top of the base index.
pub(crate) fn try_load_index(vault_root: &Path) -> Result<Option<ChunkIndex>> {
    let p = index_path(vault_root);
    let mut idx = match fs::read(&p) {
        Ok(bytes) => {
            let bytes = if bytes.len() >= 16 && &bytes[..8] == INDEX_V7_WRAP_MAGIC {
                let raw_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                if raw_len > crate::stored::MAX_UNWRAPPED_BYTES {
                    return Err(VaultError::CorruptIndex(format!(
                        "PV7I raw_len {raw_len} exceeds limit"
                    )));
                }
                let raw_len_u = usize::try_from(raw_len)
                    .map_err(|_| VaultError::CorruptIndex("PV7I raw_len overflow".to_string()))?;
                let out = prism_lzx::v7::decompress(&bytes[16..], raw_len_u)
                    .map_err(|e| VaultError::CorruptIndex(format!("PV7I decode: {e}")))?;
                if out.len() != raw_len_u {
                    return Err(VaultError::CorruptIndex("PV7I length mismatch".to_string()));
                }
                out
            } else {
                crate::stored::unwrap(bytes)
                    .map_err(|e| VaultError::CorruptIndex(format!("compressed index: {e}")))?
            };
            ChunkIndex::decode(&bytes)?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let (wal_entries, _) = crate::metadata_v3::load_chunks_wal(vault_root)?;
    for (digest, loc) in wal_entries {
        idx.insert_if_absent(digest, loc);
    }
    Ok(Some(idx))
}

pub(crate) fn save_index(vault_root: &Path, idx: &ChunkIndex) -> Result<()> {
    let p = index_path(vault_root);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent)?;
    }
    let raw = idx.encode()?;
    let frame = prism_lzx::v7::compress(&raw, 3);
    let bytes = if 16 + frame.len() < raw.len() {
        let mut w = Vec::with_capacity(16 + frame.len());
        w.extend_from_slice(INDEX_V7_WRAP_MAGIC);
        w.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        w.extend_from_slice(&frame);
        w
    } else {
        raw
    };
    write_atomic(&p, &bytes, "idx")?;
    crate::metadata_v3::clear_chunks_wal(vault_root);
    Ok(())
}

/// Scan `packs/*.pzm` and reconstruct the chunk index solely from pack
/// archive indexes. When `preferred_packs` is provided, entries from those
/// packs are indexed first so duplicate chunks in unreferenced orphan packs
/// never shadow retained packs. Unopenable unreferenced packs are skipped and
/// counted in `packs_skipped`; unopenable preferred packs fail loudly.
pub(crate) fn rebuild_index_from_packs(
    vault_root: &Path,
    preferred_packs: &HashSet<String>,
    encryption_key: Option<&crate::crypto::VaultKey>,
) -> Result<(ChunkIndex, RebuildStats)> {
    let packs_dir = vault_root.join("packs");
    let mut pack_files: Vec<(bool, String, PathBuf)> = Vec::new();
    for p in list_dir_sorted(&packs_dir)? {
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        if name.contains(".tmp-") {
            continue;
        }
        if let Some(stem) = name.strip_suffix(".pzm") {
            if is_hex64(stem) {
                let id = stem.to_ascii_lowercase();
                let is_preferred = preferred_packs.contains(&id);
                pack_files.push((!is_preferred, id, p));
            }
        }
    }
    // Preferred (retained) packs first, then lexicographically by pack_id.
    pack_files.sort();

    let mut idx = ChunkIndex::default();
    let mut stats = RebuildStats {
        packs_scanned: 0,
        packs_skipped: 0,
        chunks_indexed: 0,
        duplicate_chunks_skipped: 0,
    };

    for (is_unpreferred, pack_id, path) in pack_files {
        let mut prefix = [0u8; 8];
        let is_enc = std::fs::File::open(&path)
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut prefix))
            .is_ok()
            && &prefix == crate::crypto::PVAE_MAGIC;
        let pack_entries: Vec<(String, [u8; 32], u64)> = if is_enc {
            let res = (|| -> Result<Vec<(String, [u8; 32], u64)>> {
                let key = encryption_key.ok_or_else(|| {
                    VaultError::ChecksumMismatch(format!(
                        "pack {pack_id} is encrypted (PVAE); supply encryption_key"
                    ))
                })?;
                let sealed = fs::read(&path)?;
                let plain =
                    crate::crypto::open(key, &crate::crypto::pack_aad(&pack_id), &sealed)?;
                if plain.len() < 8 || !crate::v7_pack::is_v7_pack_magic(&plain) {
                    return Err(VaultError::Unsupported(format!(
                        "unsupported encrypted legacy pack {pack_id}"
                    )));
                }
                let mut r = crate::v7_pack::V7PackReader::from_bytes(&plain)?;
                r.verify_all_hashes()?;
                Ok(r.entries
                    .into_iter()
                    .map(|e| (e.path, e.sha256, e.original_size))
                    .collect())
            })();
            match res {
                Ok(entries) => entries,
                Err(err) => {
                    if !is_unpreferred {
                        return Err(err);
                    }
                    stats.packs_skipped += 1;
                    continue;
                }
            }
        } else if crate::v7_pack::is_v7_pack_path(&path) {
            let res = crate::v7_pack::V7PackReader::open(&path).and_then(|mut r| {
                r.verify_all_hashes()?;
                Ok(r.entries
                    .into_iter()
                    .map(|e| (e.path, e.sha256, e.original_size))
                    .collect())
            });
            match res {
                Ok(entries) => entries,
                Err(err) => {
                    if !is_unpreferred {
                        return Err(VaultError::Pack(format!(
                            "retained pack {pack_id} unreadable during index rebuild: {err}"
                        )));
                    }
                    stats.packs_skipped += 1;
                    continue;
                }
            }
        } else {
            let reader = match StreamArchiveReader::open(&path) {
                Ok(r) => r,
                Err(err) => {
                    if !is_unpreferred {
                        return Err(VaultError::Pack(format!(
                            "retained pack {pack_id} unreadable during index rebuild: {err}"
                        )));
                    }
                    stats.packs_skipped += 1;
                    continue;
                }
            };
            reader
                .index
                .files
                .iter()
                .map(|fe| (fe.path.clone(), fe.sha256, fe.original_size))
                .collect()
        };
        stats.packs_scanned += 1;
        for (entry_path, entry_sha256, original_size) in pack_entries {
            if safe_rel_path(&entry_path).is_err() {
                if !is_unpreferred {
                    return Err(VaultError::Pack(format!(
                        "retained pack {pack_id} contains unsafe path {:?}",
                        entry_path
                    )));
                }
                continue;
            }
            let loc = ChunkLoc {
                pack_id: pack_id.clone(),
                pack_path: entry_path.clone(),
                raw_len: original_size,
            };
            // `deltas/<target>.<base>` entries reconstruct `target`; the pack's
            // own entry hash is the hash of the delta blob.
            let key = crate::delta::parse_delta_path(&entry_path)
                .map(|(target, _)| target)
                .unwrap_or(entry_sha256);
            if idx.insert_if_absent(key, loc) {
                stats.chunks_indexed += 1;
            } else {
                stats.duplicate_chunks_skipped += 1;
            }
        }
    }

    save_index(vault_root, &idx)?;
    Ok((idx, stats))
}
