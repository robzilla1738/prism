#![forbid(unsafe_code)]

//! Persistent local stat-cache (`index/stat_cache.bin`, magic `PVSC\x01\0\0\0`).
//!
//! Strictly an acceleration hint for incremental `create_snapshot*` calls:
//! - Maps relative path -> `(mtime_sec, mtime_nsec, ctime_sec, ctime_nsec,
//!   size, ino, dev, mode, file_sha256, chunk_list)`.
//! - Never consulted by `verify_snapshot()`, `restore()`, `export_pzm()`, or GC.
//! - Protected by a Castagnoli CRC32C footer; missing/corrupt caches are
//!   ignored safely and trigger a full SHA-256 re-scan.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use prism_lzx::v7::crc32c;

use crate::manifest::{safe_rel_path, ChunkRef};
use crate::{write_atomic, Result, VaultError};

const CACHE_MAGIC_V1: &[u8; 8] = b"PVSC\x01\0\0\0";
const CACHE_MAGIC_V2: &[u8; 8] = b"PVSC\x02\0\0\0";
const HEADER_LEN: usize = 8 + 8;
const FOOTER_LEN: usize = 4;
pub(crate) const STAT_CACHE_FILE_NAME: &str = "stat_cache.bin";

/// Platform stat signature used to detect unchanged regular files without reading them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStatKey {
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub ctime_sec: i64,
    pub ctime_nsec: u32,
    pub size: u64,
    pub ino: u64,
    pub dev: u64,
    pub mode: u32,
}

impl FileStatKey {
    pub(crate) fn from_metadata(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                mtime_sec: meta.mtime(),
                mtime_nsec: u32::try_from(meta.mtime_nsec()).unwrap_or(0),
                ctime_sec: meta.ctime(),
                ctime_nsec: u32::try_from(meta.ctime_nsec()).unwrap_or(0),
                size: meta.len(),
                ino: meta.ino(),
                dev: meta.dev(),
                mode: meta.mode() & 0o7777,
            }
        }
        #[cfg(not(unix))]
        {
            let dur = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
            let (mtime_sec, mtime_nsec) = match dur {
                Some(d) => (i64::try_from(d.as_secs()).unwrap_or(0), d.subsec_nanos()),
                None => (0, 0),
            };
            Self {
                mtime_sec,
                mtime_nsec,
                ctime_sec: 0,
                ctime_nsec: 0,
                size: meta.len(),
                ino: 0,
                dev: 0,
                mode: 0o644,
            }
        }
    }

    pub(crate) fn mtime_secs_u64(&self) -> u64 {
        if self.mtime_sec > 0 {
            self.mtime_sec as u64
        } else {
            0
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StatCacheEntry {
    pub stat: FileStatKey,
    pub file_sha256: [u8; 32],
    pub chunks: Vec<ChunkRef>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct StatCache {
    entries: BTreeMap<String, StatCacheEntry>,
}

impl StatCache {
    pub(crate) fn get(&self, rel_path: &str) -> Option<&StatCacheEntry> {
        self.entries.get(rel_path)
    }

    pub(crate) fn insert(&mut self, rel_path: String, entry: StatCacheEntry) {
        self.entries.insert(rel_path, entry);
    }

    pub(crate) fn remove(&mut self, rel_path: &str) {
        self.entries.remove(rel_path);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Compact binary encoding (`PVSC\x02`): omits redundant unused chunk lists
    /// (~40 B saved per file). Readers accept both `PVSC\x01` and `PVSC\x02`.
    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        let mut body = Vec::with_capacity(HEADER_LEN + self.entries.len() * 100);
        body.extend_from_slice(CACHE_MAGIC_V2);
        body.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());

        for (path, entry) in &self.entries {
            let plen = u16::try_from(path.len()).map_err(|_| {
                VaultError::InvalidPath(format!("stat cache path exceeds u16 length: {path:?}"))
            })?;
            body.extend_from_slice(&plen.to_le_bytes());
            body.extend_from_slice(path.as_bytes());
            body.extend_from_slice(&entry.stat.mtime_sec.to_le_bytes());
            body.extend_from_slice(&entry.stat.mtime_nsec.to_le_bytes());
            body.extend_from_slice(&entry.stat.ctime_sec.to_le_bytes());
            body.extend_from_slice(&entry.stat.ctime_nsec.to_le_bytes());
            body.extend_from_slice(&entry.stat.size.to_le_bytes());
            body.extend_from_slice(&entry.stat.ino.to_le_bytes());
            body.extend_from_slice(&entry.stat.dev.to_le_bytes());
            body.extend_from_slice(&entry.stat.mode.to_le_bytes());
            body.extend_from_slice(&entry.file_sha256);
        }
        let crc = crc32c(&body);
        body.extend_from_slice(&crc.to_le_bytes());
        Ok(body)
    }

    pub(crate) fn decode(bytes: &[u8]) -> std::result::Result<Self, String> {
        if bytes.len() < HEADER_LEN + FOOTER_LEN {
            return Err("stat cache truncated".to_string());
        }
        let body_len = bytes.len() - FOOTER_LEN;
        let body = &bytes[..body_len];
        let want_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
        let is_v2 = &body[..8] == CACHE_MAGIC_V2;
        if !is_v2 && &body[..8] != CACHE_MAGIC_V1 {
            return Err("bad stat cache magic".to_string());
        }
        if crc32c(body) != want_crc {
            return Err("stat cache CRC32C mismatch".to_string());
        }
        let entry_count = u64::from_le_bytes(body[8..16].try_into().unwrap());
        let mut cur = HEADER_LEN;
        let entry_count_usize =
            usize::try_from(entry_count).map_err(|_| "stat cache entry_count overflow")?;
        // Guard capacity allocation against hostile headers.
        let min_entry_len: usize = if is_v2 {
            2 + 1 + 8 + 4 + 8 + 4 + 8 + 8 + 8 + 4 + 32
        } else {
            2 + 1 + 8 + 4 + 8 + 4 + 8 + 8 + 8 + 4 + 32 + 4
        };
        if entry_count_usize > (body_len - cur) / min_entry_len {
            return Err("stat cache entry_count exceeds buffer".to_string());
        }

        let mut entries = BTreeMap::new();
        let mut prev_path: Option<String> = None;
        for _ in 0..entry_count_usize {
            if cur.checked_add(2).map_or(true, |e| e > body_len) {
                return Err("stat cache path len truncated".to_string());
            }
            let plen = u16::from_le_bytes(body[cur..cur + 2].try_into().unwrap()) as usize;
            cur += 2;
            if cur.checked_add(plen).map_or(true, |e| e > body_len) {
                return Err("stat cache path truncated".to_string());
            }
            let path = std::str::from_utf8(&body[cur..cur + plen])
                .map_err(|_| "stat cache path is not UTF-8")?
                .to_string();
            cur += plen;
            safe_rel_path(&path).map_err(|e| format!("unsafe stat cache path: {e}"))?;
            if let Some(prev) = &prev_path {
                if path <= *prev {
                    return Err("stat cache entries not strictly sorted".to_string());
                }
            }
            prev_path = Some(path.clone());

            let fixed_len: usize = if is_v2 {
                8 + 4 + 8 + 4 + 8 + 8 + 8 + 4 + 32
            } else {
                8 + 4 + 8 + 4 + 8 + 8 + 8 + 4 + 32 + 4
            };
            if cur.checked_add(fixed_len).map_or(true, |e| e > body_len) {
                return Err("stat cache entry truncated".to_string());
            }
            let mtime_sec = i64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let mtime_nsec = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap());
            cur += 4;
            let ctime_sec = i64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let ctime_nsec = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap());
            cur += 4;
            let size = u64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let ino = u64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let dev = u64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let mode = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap());
            cur += 4;
            let mut file_sha256 = [0u8; 32];
            file_sha256.copy_from_slice(&body[cur..cur + 32]);
            cur += 32;
            let chunks = if is_v2 {
                Vec::new()
            } else {
                let chunk_count = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap()) as usize;
                cur += 4;
                let chunks_bytes = chunk_count
                    .checked_mul(40)
                    .ok_or_else(|| "stat cache chunk list overflow")?;
                if cur.checked_add(chunks_bytes).map_or(true, |e| e > body_len) {
                    return Err("stat cache chunk list truncated".to_string());
                }
                let mut v = Vec::with_capacity(chunk_count);
                for _ in 0..chunk_count {
                    let mut csha = [0u8; 32];
                    csha.copy_from_slice(&body[cur..cur + 32]);
                    cur += 32;
                    let clen = u64::from_le_bytes(body[cur..cur + 8].try_into().unwrap());
                    cur += 8;
                    v.push(ChunkRef {
                        sha256: csha,
                        len: clen,
                    });
                }
                v
            };
            entries.insert(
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
                    chunks,
                },
            );
        }
        if cur != body_len {
            return Err("trailing bytes in stat cache".to_string());
        }
        Ok(Self { entries })
    }
}

pub(crate) fn stat_cache_path(vault_root: &Path) -> PathBuf {
    vault_root
        .join(crate::index::INDEX_REL_DIR)
        .join(STAT_CACHE_FILE_NAME)
}

/// Best-effort load: missing or corrupt base caches degrade cleanly to empty
/// (and skip WAL replay when the base is missing or corrupt).
pub(crate) fn load_or_empty(vault_root: &Path) -> StatCache {
    let bytes = match fs::read(stat_cache_path(vault_root)) {
        Ok(b) => b,
        Err(_) => return StatCache::default(),
    };
    let mut cache = match StatCache::decode(&bytes) {
        Ok(c) => c,
        Err(_) => return StatCache::default(),
    };
    for (upserts, removed) in crate::metadata_v3::replay_stat_wal(vault_root) {
        for p in removed {
            cache.entries.remove(&p);
        }
        for (p, e) in upserts {
            cache.entries.insert(p, e);
        }
    }
    cache
}

pub(crate) fn stat_cache_total_bytes(vault_root: &Path) -> u64 {
    fs::metadata(stat_cache_path(vault_root))
        .map(|m| m.len())
        .unwrap_or(0)
        .saturating_add(crate::metadata_v3::stat_wal_size(vault_root))
}

pub(crate) fn save(vault_root: &Path, cache: &StatCache) -> Result<()> {
    let p = stat_cache_path(vault_root);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = cache.encode()?;
    write_atomic(&p, &bytes, "statcache")?;
    crate::metadata_v3::clear_stat_wal(vault_root);
    Ok(())
}

/// Fast non-fsync base rewrite for strictly-derived local stat cache (used on
/// the single-fsync v3 path where `commit.wal` already guarantees durability).
pub(crate) fn save_fast(vault_root: &Path, cache: &StatCache) -> Result<()> {
    let p = stat_cache_path(vault_root);
    let bytes = cache.encode()?;
    crate::metadata_v3::write_fast_atomic(&p, &bytes, "statcache")?;
    crate::metadata_v3::clear_stat_wal(vault_root);
    Ok(())
}

/// Compute `(upserts, removed)` delta between `prev` and `next` stat caches.
pub(crate) fn diff(
    prev: &StatCache,
    next: &StatCache,
) -> (Vec<(String, StatCacheEntry)>, Vec<String>) {
    let mut upserts = Vec::new();
    let mut removed = Vec::new();
    for (p, e) in &next.entries {
        match prev.entries.get(p) {
            Some(old) if old.stat == e.stat && old.file_sha256 == e.file_sha256 => {}
            _ => upserts.push((p.clone(), e.clone())),
        }
    }
    for p in prev.entries.keys() {
        if !next.entries.contains_key(p) {
            removed.push(p.clone());
        }
    }
    (upserts, removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_corruption_rejected() {
        let mut cache = StatCache::default();
        cache.insert(
            "a/file.rs".to_string(),
            StatCacheEntry {
                stat: FileStatKey {
                    mtime_sec: 1_700_000_001,
                    mtime_nsec: 123_456_789,
                    ctime_sec: 1_700_000_002,
                    ctime_nsec: 987_654_321,
                    size: 42,
                    ino: 99,
                    dev: 7,
                    mode: 0o644,
                },
                file_sha256: [0x11u8; 32],
                chunks: vec![ChunkRef {
                    sha256: [0x22u8; 32],
                    len: 42,
                }],
            },
        );
        let mut enc = cache.encode().unwrap();
        let dec = StatCache::decode(&enc).unwrap();
        assert_eq!(dec.len(), 1);
        let mut expected = cache.get("a/file.rs").unwrap().clone();
        expected.chunks.clear(); // PVSC v2 omits unused chunk lists.
        assert_eq!(dec.get("a/file.rs"), Some(&expected));

        for cut in [0, 8, 16, enc.len() - 1] {
            assert!(StatCache::decode(&enc[..cut]).is_err());
        }
        enc[20] ^= 0x01;
        assert!(StatCache::decode(&enc).is_err());
    }
}
