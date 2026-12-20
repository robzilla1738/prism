#![forbid(unsafe_code)]

//! Versioned solid pack format (`PV7P\x01\0\0\0`) backed by `PZS\x07`
//! (`prism_lzx::v7`).
//!
//! Legacy `PZM\x01` packs remain untouched and readable alongside `PV7P\x01`
//! packs in the same `packs/<pack-id>.pzm` directory; readers sniff the
//! 8-byte magic header.
//!
//! Layout (little-endian):
//! ```text
//! [0..8]   magic          b"PV7P\x01\0\0\0"
//! [8]      flags          bit 0 = ultra/dense hint; all other bits must be 0
//! [9]      level          PZS v7 compression level (1..=22)
//! [10..12] reserved       [0, 0]
//! [12..16] entry_count    u32
//! [16..24] raw_len        u64 (0 iff entry_count == 0; <= MAX_PACK_RAW_BYTES)
//! [24..32] frame_len      u64 (0 iff raw_len == 0; must equal file_len - 36)
//! [32..36] header_crc32c  u32 Castagnoli CRC32C of bytes [0..32]
//! [36..]   frame          PZS\x07 frame (empty iff raw_len == 0)
//! ```
//!
//! Decompressed `raw` payload:
//! - `entry_count` table records sorted deterministically by `(is_delta, ext, path)`:
//!   `raw_len: u64 LE | sha256: [u8; 32] | path_len: u16 LE | path_utf8`
//! - Concatenated entry bytes in the exact same order (zero trailing bytes).

use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use prism_archive::InputMemFile;
use prism_isa::{hex_sha256, sha256};
use prism_lzx::v7;

use crate::manifest::safe_rel_path;
use crate::{Result, VaultError};

pub(crate) const V7_PACK_MAGIC: &[u8; 8] = b"PV7P\x01\0\0\0";
pub(crate) const HEADER_LEN: usize = 36;
pub(crate) const FLAG_ULTRA: u8 = 0x01;
/// Hard ceiling on decompressed pack size (matches `stored::MAX_UNWRAPPED_BYTES`).
pub(crate) const MAX_PACK_RAW_BYTES: u64 = 1 << 30;

/// Pack compression backend selected for new snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PackCodec {
    /// Legacy `PZM\x01` archive pack via `prism-archive` (default).
    #[default]
    LegacyPzm,
    /// `PV7P\x01` solid pack compressed with `PZS\x07` Fast/Auto (level 3).
    V7Auto,
    /// `PV7P\x01` solid pack compressed with `PZS\x07` Dense/Ultra (level 9).
    V7Ultra,
}

impl PackCodec {
    pub fn as_str(self) -> &'static str {
        match self {
            PackCodec::LegacyPzm => "pzm",
            PackCodec::V7Auto => "v7",
            PackCodec::V7Ultra => "ultra",
        }
    }

    pub(crate) fn v7_level_and_flags(self) -> Option<(u8, u8)> {
        match self {
            PackCodec::LegacyPzm => None,
            PackCodec::V7Auto => Some((3, 0)),
            PackCodec::V7Ultra => Some((9, FLAG_ULTRA)),
        }
    }
}

/// Entry descriptor in a decoded `PV7P\x01` pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct V7PackEntry {
    pub path: String,
    pub sha256: [u8; 32],
    pub original_size: u64,
    offset: usize,
}

/// In-memory decoded `PV7P\x01` pack (CRC32C already verified on open).
pub(crate) struct V7PackReader {
    pub entries: Vec<V7PackEntry>,
    raw: Vec<u8>,
}

/// Return `true` if `path` exists and begins with `V7_PACK_MAGIC`.
pub(crate) fn is_v7_pack_path(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == V7_PACK_MAGIC
}

fn sort_key(path: &str) -> (bool, &str, &str) {
    let is_delta = crate::delta::parse_delta_path(path).is_some();
    let ext = Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    (is_delta, ext, path)
}

/// Encode `inputs` into a deterministic `PV7P\x01` solid pack compressed with `PZS\x07`.
pub(crate) fn encode_pack(inputs: &[InputMemFile], codec: PackCodec) -> Result<Vec<u8>> {
    let (level, flags) = codec
        .v7_level_and_flags()
        .ok_or_else(|| VaultError::Pack("encode_pack called with LegacyPzm codec".to_string()))?;
    let entry_count = u32::try_from(inputs.len())
        .map_err(|_| VaultError::Pack("pack entry count exceeds u32::MAX".to_string()))?;

    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(V7_PACK_MAGIC);
    header.push(flags);
    header.push(level);
    header.extend_from_slice(&[0u8; 2]);
    header.extend_from_slice(&entry_count.to_le_bytes());

    if inputs.is_empty() {
        header.extend_from_slice(&0u64.to_le_bytes()); // raw_len
        header.extend_from_slice(&0u64.to_le_bytes()); // frame_len
        let hcrc = v7::crc32c(&header);
        header.extend_from_slice(&hcrc.to_le_bytes());
        return Ok(header);
    }

    // Sort deterministically by (is_delta, ext, path) so like file types compress together.
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by(|&a, &b| sort_key(&inputs[a].path).cmp(&sort_key(&inputs[b].path)));

    let mut table_len = 0usize;
    let mut data_len = 0usize;
    let mut seen_paths = HashSet::with_capacity(inputs.len());
    for &idx in &order {
        let inp = &inputs[idx];
        safe_rel_path(&inp.path)?;
        if !seen_paths.insert(inp.path.as_str()) {
            return Err(VaultError::Pack(format!(
                "duplicate entry path {:?} in v7 pack",
                inp.path
            )));
        }
        let plen = inp.path.len();
        if plen > u16::MAX as usize {
            return Err(VaultError::InvalidPath(format!(
                "pack entry path exceeds u16 length: {:?}",
                inp.path
            )));
        }
        table_len = table_len
            .checked_add(8 + 32 + 2 + plen)
            .ok_or_else(|| VaultError::Pack("pack table length overflow".to_string()))?;
        data_len = data_len
            .checked_add(inp.bytes.len())
            .ok_or_else(|| VaultError::Pack("pack payload length overflow".to_string()))?;
    }
    let raw_len = table_len
        .checked_add(data_len)
        .ok_or_else(|| VaultError::Pack("pack raw length overflow".to_string()))?;
    if raw_len as u64 > MAX_PACK_RAW_BYTES {
        return Err(VaultError::Pack(format!(
            "pack raw length {raw_len} exceeds limit {MAX_PACK_RAW_BYTES}"
        )));
    }

    let mut raw = Vec::with_capacity(raw_len);
    for &idx in &order {
        let inp = &inputs[idx];
        let digest = sha256(&inp.bytes);
        raw.extend_from_slice(&(inp.bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&digest);
        raw.extend_from_slice(&(inp.path.len() as u16).to_le_bytes());
        raw.extend_from_slice(inp.path.as_bytes());
    }
    for &idx in &order {
        raw.extend_from_slice(&inputs[idx].bytes);
    }

    let frame = v7::compress(&raw, level);
    let raw_len_u64 = raw.len() as u64;
    let frame_len_u64 = frame.len() as u64;
    header.extend_from_slice(&raw_len_u64.to_le_bytes());
    header.extend_from_slice(&frame_len_u64.to_le_bytes());
    let hcrc = v7::crc32c(&header);
    header.extend_from_slice(&hcrc.to_le_bytes());

    let mut out = Vec::with_capacity(HEADER_LEN + frame.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&frame);
    Ok(out)
}

impl V7PackReader {
    /// Open and decode a `PV7P\x01` pack file, validating header CRC32C,
    /// `PZS\x07` frame CRC32C, bounds, path safety, and uniqueness.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Decode a `PV7P\x01` pack from memory with full structural & CRC32C checks.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |msg: &str| VaultError::Pack(format!("invalid PV7P pack: {msg}"));
        if bytes.len() < HEADER_LEN {
            return Err(bad("header truncated"));
        }
        if &bytes[..8] != V7_PACK_MAGIC {
            return Err(bad("bad magic"));
        }
        let want_hcrc = u32::from_le_bytes(bytes[32..36].try_into().unwrap());
        if v7::crc32c(&bytes[..32]) != want_hcrc {
            return Err(bad("header CRC32C mismatch"));
        }
        let flags = bytes[8];
        if flags & !FLAG_ULTRA != 0 {
            return Err(bad("unknown header flags"));
        }
        let level = bytes[9];
        if !(1..=22).contains(&level) {
            return Err(bad("invalid compression level"));
        }
        if bytes[10] != 0 || bytes[11] != 0 {
            return Err(bad("non-zero reserved bytes"));
        }
        let entry_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let raw_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let frame_len = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        if raw_len > MAX_PACK_RAW_BYTES {
            return Err(bad("declared raw_len exceeds limit"));
        }
        let expected_total = (HEADER_LEN as u64)
            .checked_add(frame_len)
            .ok_or_else(|| bad("frame_len overflow"))?;
        if bytes.len() as u64 != expected_total {
            return Err(bad("file size does not match header frame_len"));
        }

        if entry_count == 0 {
            if raw_len != 0 || frame_len != 0 {
                return Err(bad("empty pack must have zero raw_len and frame_len"));
            }
            return Ok(Self {
                entries: Vec::new(),
                raw: Vec::new(),
            });
        }
        if raw_len == 0 || frame_len == 0 {
            return Err(bad("non-empty pack has zero raw_len or frame_len"));
        }
        let raw_len_usize =
            usize::try_from(raw_len).map_err(|_| bad("raw_len exceeds usize"))?;
        let raw = v7::decompress(&bytes[HEADER_LEN..], raw_len_usize)
            .map_err(|e| bad(&format!("PZS v7 decode failed: {e}")))?;
        if raw.len() != raw_len_usize {
            return Err(bad("decoded length does not match header raw_len"));
        }

        // Guard capacity allocation against hostile entry_count claiming tiny raw_len.
        let min_entry_bytes = 8usize + 32 + 2 + 1;
        if entry_count > raw.len() / min_entry_bytes {
            return Err(bad("entry_count exceeds payload capacity"));
        }

        let mut cur = 0usize;
        let mut meta: Vec<(u64, [u8; 32], String)> = Vec::with_capacity(entry_count);
        let mut data_sum = 0usize;
        for _ in 0..entry_count {
            if cur.checked_add(8 + 32 + 2).map_or(true, |e| e > raw.len()) {
                return Err(bad("entry table truncated"));
            }
            let elen = u64::from_le_bytes(raw[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let mut sha = [0u8; 32];
            sha.copy_from_slice(&raw[cur..cur + 32]);
            cur += 32;
            let plen = u16::from_le_bytes(raw[cur..cur + 2].try_into().unwrap()) as usize;
            cur += 2;
            if cur.checked_add(plen).map_or(true, |e| e > raw.len()) {
                return Err(bad("entry path truncated"));
            }
            let path = std::str::from_utf8(&raw[cur..cur + plen])
                .map_err(|_| bad("entry path is not UTF-8"))?
                .to_string();
            cur += plen;
            safe_rel_path(&path).map_err(|e| bad(&format!("unsafe entry path: {e}")))?;
            let elen_usize = usize::try_from(elen).map_err(|_| bad("entry size overflow"))?;
            data_sum = data_sum
                .checked_add(elen_usize)
                .ok_or_else(|| bad("payload offset overflow"))?;
            meta.push((elen, sha, path));
        }
        let end_off = cur
            .checked_add(data_sum)
            .ok_or_else(|| bad("payload end overflow"))?;
        if end_off != raw.len() {
            return Err(bad("payload length mismatch or trailing bytes"));
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut seen_paths = HashSet::with_capacity(entry_count);
        let mut offset = cur;
        for (elen, sha, path) in meta {
            if !seen_paths.insert(path.clone()) {
                return Err(bad(&format!("duplicate path {path:?} inside pack")));
            }
            entries.push(V7PackEntry {
                path,
                sha256: sha,
                original_size: elen,
                offset,
            });
            offset += elen as usize;
        }

        Ok(Self { entries, raw })
    }

    pub(crate) fn cached_bytes(&self) -> usize {
        self.raw.len()
    }

    #[cfg(test)]
    pub(crate) fn index_of(&self, path: &str) -> Option<usize> {
        self.entries.iter().position(|e| e.path == path)
    }

    pub(crate) fn extract_by_index(&self, idx: usize) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(idx)
            .ok_or_else(|| VaultError::Pack(format!("pack entry index {idx} out of bounds")))?;
        let end = e
            .offset
            .checked_add(e.original_size as usize)
            .filter(|&end| end <= self.raw.len())
            .ok_or_else(|| VaultError::Pack("pack entry bounds overflow".to_string()))?;
        Ok(self.raw[e.offset..end].to_vec())
    }

    /// Verify every entry's SHA-256 digest against its actual payload bytes.
    pub(crate) fn verify_all_hashes(&self) -> Result<()> {
        for e in &self.entries {
            let end = e
                .offset
                .checked_add(e.original_size as usize)
                .filter(|&end| end <= self.raw.len())
                .ok_or_else(|| VaultError::Pack("pack entry bounds overflow".to_string()))?;
            let got = sha256(&self.raw[e.offset..end]);
            if got != e.sha256 {
                return Err(VaultError::ChecksumMismatch(format!(
                    "PV7P entry {:?} sha256 mismatch: expected {}, got {}",
                    e.path,
                    hex_sha256(&e.sha256),
                    hex_sha256(&got)
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_input(path: &str, bytes: &[u8]) -> InputMemFile {
        InputMemFile {
            path: path.to_string(),
            bytes: bytes.to_vec(),
            mode: 0o644,
            mtime: 1_700_000_000,
        }
    }

    #[test]
    fn empty_and_multi_entry_roundtrip() {
        let empty = encode_pack(&[], PackCodec::V7Auto).unwrap();
        assert_eq!(empty.len(), HEADER_LEN);
        let er = V7PackReader::from_bytes(&empty).unwrap();
        assert!(er.entries.is_empty());

        let inputs = vec![
            mk_input("b.md", b"hello markdown world hello markdown world"),
            mk_input("a.rs", b"fn main() { println!(\"hi\"); }\n"),
            mk_input("zero.bin", b""),
        ];
        for codec in [PackCodec::V7Auto, PackCodec::V7Ultra] {
            let packed = encode_pack(&inputs, codec).unwrap();
            let reader = V7PackReader::from_bytes(&packed).unwrap();
            reader.verify_all_hashes().unwrap();
            assert_eq!(reader.entries.len(), 3);
            for inp in &inputs {
                let idx = reader.index_of(&inp.path).unwrap();
                assert_eq!(reader.extract_by_index(idx).unwrap(), inp.bytes);
            }
        }
    }

    #[test]
    fn hostile_v7_packs_fail_cleanly() {
        let inputs = vec![mk_input("src/main.rs", &b"let x = 1;\n".repeat(128))];
        let good = encode_pack(&inputs, PackCodec::V7Auto).unwrap();

        for cut in [0, 4, 8, 20, HEADER_LEN - 1, HEADER_LEN, good.len() - 1] {
            assert!(V7PackReader::from_bytes(&good[..cut]).is_err(), "cut {cut}");
        }
        // Trailing byte.
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(V7PackReader::from_bytes(&trailing).is_err());

        // Bad header flag with recomputed CRC.
        let mut bad_flag = good.clone();
        bad_flag[8] = 0x80;
        let hc = v7::crc32c(&bad_flag[..32]);
        bad_flag[32..36].copy_from_slice(&hc.to_le_bytes());
        assert!(V7PackReader::from_bytes(&bad_flag).is_err());

        // Oversized raw_len with recomputed CRC.
        let mut huge = good.clone();
        huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        let hc = v7::crc32c(&huge[..32]);
        huge[32..36].copy_from_slice(&hc.to_le_bytes());
        assert!(V7PackReader::from_bytes(&huge).is_err());

        // Bit flip in compressed frame payload and in CRC32C footer -> rejected.
        let mut flipped = good.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        assert!(V7PackReader::from_bytes(&flipped).is_err());
        let mut flipped_body = good.clone();
        flipped_body[HEADER_LEN + 12] ^= 0x01;
        assert!(V7PackReader::from_bytes(&flipped_body).is_err());

        // Forged traversal path inside a valid PZS v7 payload.
        let mut evil_raw = Vec::new();
        evil_raw.extend_from_slice(&3u64.to_le_bytes());
        evil_raw.extend_from_slice(&sha256(b"abc"));
        let ep = b"../evil.txt";
        evil_raw.extend_from_slice(&(ep.len() as u16).to_le_bytes());
        evil_raw.extend_from_slice(ep);
        evil_raw.extend_from_slice(b"abc");
        let ef = v7::compress(&evil_raw, 3);
        let mut evil = Vec::new();
        evil.extend_from_slice(V7_PACK_MAGIC);
        evil.extend_from_slice(&[0u8, 3, 0, 0]);
        evil.extend_from_slice(&1u32.to_le_bytes());
        evil.extend_from_slice(&(evil_raw.len() as u64).to_le_bytes());
        evil.extend_from_slice(&(ef.len() as u64).to_le_bytes());
        let hc = v7::crc32c(&evil);
        evil.extend_from_slice(&hc.to_le_bytes());
        evil.extend_from_slice(&ef);
        assert!(V7PackReader::from_bytes(&evil).is_err());

        // Forged entry SHA-256 caught by verify_all_hashes.
        let mut bad_sha_raw = Vec::new();
        bad_sha_raw.extend_from_slice(&3u64.to_le_bytes());
        bad_sha_raw.extend_from_slice(&[0xAAu8; 32]);
        let okp = b"ok.txt";
        bad_sha_raw.extend_from_slice(&(okp.len() as u16).to_le_bytes());
        bad_sha_raw.extend_from_slice(okp);
        bad_sha_raw.extend_from_slice(b"abc");
        let bf = v7::compress(&bad_sha_raw, 3);
        let mut bad_sha = Vec::new();
        bad_sha.extend_from_slice(V7_PACK_MAGIC);
        bad_sha.extend_from_slice(&[0u8, 3, 0, 0]);
        bad_sha.extend_from_slice(&1u32.to_le_bytes());
        bad_sha.extend_from_slice(&(bad_sha_raw.len() as u64).to_le_bytes());
        bad_sha.extend_from_slice(&(bf.len() as u64).to_le_bytes());
        let hc = v7::crc32c(&bad_sha);
        bad_sha.extend_from_slice(&hc.to_le_bytes());
        bad_sha.extend_from_slice(&bf);
        let r = V7PackReader::from_bytes(&bad_sha).unwrap();
        assert!(matches!(
            r.verify_all_hashes(),
            Err(VaultError::ChecksumMismatch(_))
        ));
    }
}
