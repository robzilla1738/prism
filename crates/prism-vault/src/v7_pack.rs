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
pub(crate) const V7_PACK_V2_MAGIC: &[u8; 8] = b"PV7P\x02\0\0\0";
pub(crate) const HEADER_LEN: usize = 36;
pub(crate) const FLAG_ULTRA: u8 = 0x01;
/// Minimum pack payload size to emit bucket-grouped `PV7P\x02` segments for `V7Ultra`.
const V2_MIN_DATA_BYTES: usize = 256 * 1024;
/// Hard ceiling on decompressed pack size (matches `stored::MAX_UNWRAPPED_BYTES`).
pub(crate) const MAX_PACK_RAW_BYTES: u64 = 1 << 30;

/// Return `true` if `bytes` begins with a supported `PV7P` pack magic (`v1` or `v2`).
pub(crate) fn is_v7_pack_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && (&bytes[..8] == V7_PACK_MAGIC || &bytes[..8] == V7_PACK_V2_MAGIC)
}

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

/// Entry descriptor in a decoded `PV7P\x01` or `PV7P\x02` pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct V7PackEntry {
    pub path: String,
    pub sha256: [u8; 32],
    pub original_size: u64,
    seg_idx: usize,
    offset: usize,
}

/// In-memory decoded `PV7P\x01` or lazy-segment `PV7P\x02` pack (headers & CRC32C verified).
pub(crate) struct V7PackReader {
    pub entries: Vec<V7PackEntry>,
    /// Compressed segment body (empty for `PV7P\x01`).
    body: Vec<u8>,
    /// `(raw_len, frame_start_in_body, frame_len)` for `PV7P\x02` segments.
    seg_frames: Vec<(u64, usize, usize)>,
    /// Lazily decoded segment payloads (`PV7P\x01` stores its single `raw` buffer at index 0).
    seg_cache: Vec<Option<Vec<u8>>>,
    cached_len: usize,
}

/// Return `true` if `path` exists and begins with a supported `PV7P` magic.
pub(crate) fn is_v7_pack_path(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && is_v7_pack_magic(&magic)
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

    if codec == PackCodec::V7Ultra && inputs.len() >= 2 && data_len > V2_MIN_DATA_BYTES {
        return encode_pack_v2(inputs, &order, level, flags);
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

/// Coarse semantic bucket for `PV7P\x02` (`V7Ultra`) so text/code/data share
/// cross-file BWT context while keeping `docs` (`README.md`), `deltas`, and
/// binary blobs fast and isolated on random-access reads.
fn v2_bucket(path: &str) -> u8 {
    if crate::delta::parse_delta_path(path).is_some() {
        return 0;
    }
    let ext = Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "md" | "txt" | "rst" | "adoc" | "org" | "license" | "changelog" => 1,
        "rs" | "py" | "c" | "cc" | "cpp" | "h" | "hpp" | "go" | "js" | "mjs" | "cjs" | "ts"
        | "tsx" | "jsx" | "sh" | "bash" | "zsh" | "ps1" | "rb" | "java" | "kt" | "swift"
        | "zig" | "toml" | "yml" | "yaml" | "ini" | "cfg" | "lock" | "makefile" | "json"
        | "jsonl" | "csv" | "tsv" | "xml" | "html" | "htm" | "css" | "svg" | "sql" | "proto"
        | "graphql" => 2,
        _ => 3,
    }
}

/// Bucket-grouped `PV7P\x02` pack: each semantic bucket (`deltas`, `docs`,
/// `code+data`, `other`) is an independent `PZS\x07` frame so random-access
/// reads and delta-base lookups decode only the target bucket without losing
/// cross-file BWT sharing across code, config, and markup.
fn encode_pack_v2(
    inputs: &[InputMemFile],
    order: &[usize],
    level: u8,
    flags: u8,
) -> Result<Vec<u8>> {
    // Re-group stably by `(bucket, is_delta, ext, path)`.
    let mut bucket_order: Vec<usize> = order.to_vec();
    bucket_order.sort_by(|&a, &b| {
        v2_bucket(&inputs[a].path)
            .cmp(&v2_bucket(&inputs[b].path))
            .then_with(|| sort_key(&inputs[a].path).cmp(&sort_key(&inputs[b].path)))
    });
    let mut segs: Vec<(usize, usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < bucket_order.len() {
        let bk = v2_bucket(&inputs[bucket_order[start]].path);
        let mut end = start + 1;
        let mut bsum = inputs[bucket_order[start]].bytes.len();
        while end < bucket_order.len() && v2_bucket(&inputs[bucket_order[end]].path) == bk {
            bsum += inputs[bucket_order[end]].bytes.len();
            end += 1;
        }
        segs.push((start, end, bsum));
        start = end;
    }

    let seg_count = u32::try_from(segs.len())
        .map_err(|_| VaultError::Pack("pack segment count exceeds u32::MAX".to_string()))?;
    let entry_count = u32::try_from(bucket_order.len())
        .map_err(|_| VaultError::Pack("pack entry count exceeds u32::MAX".to_string()))?;

    let mut dir_raw = Vec::with_capacity(4 + bucket_order.len() * 68);
    dir_raw.extend_from_slice(&entry_count.to_le_bytes());
    let mut seg_frames: Vec<Vec<u8>> = Vec::with_capacity(segs.len());
    let mut seg_raw_lens: Vec<u64> = Vec::with_capacity(segs.len());
    let mut total_raw_len = 0u64;

    for (seg_idx, &(s, e, bsum)) in segs.iter().enumerate() {
        let mut seg_buf = Vec::with_capacity(bsum);
        for &idx in &bucket_order[s..e] {
            let inp = &inputs[idx];
            let off_in_seg = seg_buf.len() as u64;
            let digest = sha256(&inp.bytes);
            dir_raw.extend_from_slice(&(seg_idx as u32).to_le_bytes());
            dir_raw.extend_from_slice(&off_in_seg.to_le_bytes());
            dir_raw.extend_from_slice(&(inp.bytes.len() as u64).to_le_bytes());
            dir_raw.extend_from_slice(&digest);
            dir_raw.extend_from_slice(&(inp.path.len() as u16).to_le_bytes());
            dir_raw.extend_from_slice(inp.path.as_bytes());
            seg_buf.extend_from_slice(&inp.bytes);
        }
        total_raw_len = total_raw_len
            .checked_add(seg_buf.len() as u64)
            .ok_or_else(|| VaultError::Pack("pack raw length overflow".to_string()))?;
        seg_raw_lens.push(seg_buf.len() as u64);
        seg_frames.push(v7::compress(&seg_buf, level));
    }
    let dir_frame = v7::compress(&dir_raw, 3);
    let seg_table_len = segs.len() * 24;
    let dir_hdr_len = 16usize;
    let mut frame_off = (seg_table_len + dir_hdr_len + dir_frame.len()) as u64;
    let seg_data_len: u64 = seg_frames.iter().map(|f| f.len() as u64).sum();
    let body_len = frame_off
        .checked_add(seg_data_len)
        .ok_or_else(|| VaultError::Pack("pack body length overflow".to_string()))?;

    let mut out = Vec::with_capacity(HEADER_LEN + body_len as usize);
    out.extend_from_slice(V7_PACK_V2_MAGIC);
    out.push(flags);
    out.push(level);
    out.extend_from_slice(&[0u8; 2]);
    out.extend_from_slice(&seg_count.to_le_bytes());
    out.extend_from_slice(&total_raw_len.to_le_bytes());
    out.extend_from_slice(&body_len.to_le_bytes());
    let hcrc = v7::crc32c(&out);
    out.extend_from_slice(&hcrc.to_le_bytes());

    for (i, frame) in seg_frames.iter().enumerate() {
        out.extend_from_slice(&seg_raw_lens[i].to_le_bytes());
        out.extend_from_slice(&frame_off.to_le_bytes());
        out.extend_from_slice(&(frame.len() as u64).to_le_bytes());
        frame_off += frame.len() as u64;
    }
    out.extend_from_slice(&(dir_raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&(dir_frame.len() as u64).to_le_bytes());
    out.extend_from_slice(&dir_frame);
    for frame in seg_frames {
        out.extend_from_slice(&frame);
    }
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
        if &bytes[..8] == V7_PACK_V2_MAGIC {
            return Self::from_bytes_v2(bytes);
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
                body: Vec::new(),
                seg_frames: Vec::new(),
                seg_cache: Vec::new(),
                cached_len: 0,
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
                seg_idx: 0,
                offset,
            });
            offset += elen as usize;
        }

        let cached_len = raw.len();
        Ok(Self {
            entries,
            body: Vec::new(),
            seg_frames: Vec::new(),
            seg_cache: vec![Some(raw)],
            cached_len,
        })
    }

    fn from_bytes_v2(bytes: &[u8]) -> Result<Self> {
        let bad = |msg: &str| VaultError::Pack(format!("invalid PV7P v2 pack: {msg}"));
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
        let seg_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let total_raw_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let body_len = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        if total_raw_len > MAX_PACK_RAW_BYTES {
            return Err(bad("declared total_raw_len exceeds limit"));
        }
        let expected_total = (HEADER_LEN as u64)
            .checked_add(body_len)
            .ok_or_else(|| bad("body_len overflow"))?;
        if bytes.len() as u64 != expected_total {
            return Err(bad("file size does not match header body_len"));
        }
        let body = &bytes[HEADER_LEN..];
        if seg_count == 0 {
            if total_raw_len != 0 || body_len != 0 {
                return Err(bad("empty pack must have zero lengths"));
            }
            return Ok(Self {
                entries: Vec::new(),
                body: Vec::new(),
                seg_frames: Vec::new(),
                seg_cache: Vec::new(),
                cached_len: 0,
            });
        }
        let table_len = seg_count
            .checked_mul(24)
            .ok_or_else(|| bad("segment table overflow"))?;
        let dir_hdr_end = table_len
            .checked_add(16)
            .ok_or_else(|| bad("directory header overflow"))?;
        if dir_hdr_end > body.len() {
            return Err(bad("segment table or directory header truncated"));
        }
        let mut seg_frames = Vec::with_capacity(seg_count);
        let mut raw_sum = 0u64;
        for i in 0..seg_count {
            let off = i * 24;
            let sraw = u64::from_le_bytes(body[off..off + 8].try_into().unwrap());
            let foff = u64::from_le_bytes(body[off + 8..off + 16].try_into().unwrap());
            let flen = u64::from_le_bytes(body[off + 16..off + 24].try_into().unwrap());
            let foff_u = usize::try_from(foff).map_err(|_| bad("frame_offset overflow"))?;
            let flen_u = usize::try_from(flen).map_err(|_| bad("frame_len overflow"))?;
            if flen_u == 0 || foff_u.checked_add(flen_u).map_or(true, |e| e > body.len()) {
                return Err(bad("segment frame bounds invalid"));
            }
            raw_sum = raw_sum
                .checked_add(sraw)
                .ok_or_else(|| bad("segment raw_len sum overflow"))?;
            seg_frames.push((sraw, foff_u, flen_u));
        }
        if raw_sum != total_raw_len {
            return Err(bad("segment raw_len sum != total_raw_len"));
        }

        let dir_raw_len = u64::from_le_bytes(body[table_len..table_len + 8].try_into().unwrap());
        let dir_frame_len =
            u64::from_le_bytes(body[table_len + 8..table_len + 16].try_into().unwrap());
        if dir_raw_len > MAX_PACK_RAW_BYTES {
            return Err(bad("dir_raw_len exceeds limit"));
        }
        let dir_frame_len_u =
            usize::try_from(dir_frame_len).map_err(|_| bad("dir_frame_len overflow"))?;
        let dir_end = dir_hdr_end
            .checked_add(dir_frame_len_u)
            .ok_or_else(|| bad("dir frame overflow"))?;
        if dir_end > body.len() {
            return Err(bad("dir frame truncated"));
        }
        // Verify segment frames cover [dir_end..body.len()] contiguously without overlap.
        let mut expect_off = dir_end;
        for &(_, foff_u, flen_u) in &seg_frames {
            if foff_u != expect_off {
                return Err(bad("segment frames not contiguous"));
            }
            expect_off = foff_u + flen_u;
        }
        if expect_off != body.len() {
            return Err(bad("trailing bytes after segment frames"));
        }

        let dir_raw_u = usize::try_from(dir_raw_len).map_err(|_| bad("dir_raw_len overflow"))?;
        let dir = v7::decompress(&body[dir_hdr_end..dir_end], dir_raw_u)
            .map_err(|e| bad(&format!("directory PZS v7 decode failed: {e}")))?;
        if dir.len() != dir_raw_u || dir.len() < 4 {
            return Err(bad("directory decoded length invalid"));
        }
        let entry_count = u32::from_le_bytes(dir[..4].try_into().unwrap()) as usize;
        let min_rec = 4usize + 8 + 8 + 32 + 2 + 1;
        if entry_count > (dir.len() - 4) / min_rec {
            return Err(bad("entry_count exceeds directory capacity"));
        }
        let mut cur = 4usize;
        let mut entries = Vec::with_capacity(entry_count);
        let mut seen_paths = HashSet::with_capacity(entry_count);
        let mut seg_bytes_sum = vec![0u64; seg_count];
        for _ in 0..entry_count {
            if cur.checked_add(4 + 8 + 8 + 32 + 2).map_or(true, |e| e > dir.len()) {
                return Err(bad("directory entry truncated"));
            }
            let seg_idx = u32::from_le_bytes(dir[cur..cur + 4].try_into().unwrap()) as usize;
            cur += 4;
            let off_u64 = u64::from_le_bytes(dir[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let elen = u64::from_le_bytes(dir[cur..cur + 8].try_into().unwrap());
            cur += 8;
            let mut sha = [0u8; 32];
            sha.copy_from_slice(&dir[cur..cur + 32]);
            cur += 32;
            let plen = u16::from_le_bytes(dir[cur..cur + 2].try_into().unwrap()) as usize;
            cur += 2;
            if cur.checked_add(plen).map_or(true, |e| e > dir.len()) {
                return Err(bad("directory entry path truncated"));
            }
            let path = std::str::from_utf8(&dir[cur..cur + plen])
                .map_err(|_| bad("directory entry path is not UTF-8"))?
                .to_string();
            cur += plen;
            safe_rel_path(&path).map_err(|e| bad(&format!("unsafe entry path: {e}")))?;
            if seg_idx >= seg_count {
                return Err(bad("entry seg_idx out of bounds"));
            }
            let sraw = seg_frames[seg_idx].0;
            let end_u64 = off_u64
                .checked_add(elen)
                .ok_or_else(|| bad("entry bounds overflow"))?;
            if end_u64 > sraw || off_u64 != seg_bytes_sum[seg_idx] {
                return Err(bad("entry offset/length does not pack segment contiguously"));
            }
            seg_bytes_sum[seg_idx] = end_u64;
            let offset = usize::try_from(off_u64).map_err(|_| bad("offset exceeds usize"))?;
            if !seen_paths.insert(path.clone()) {
                return Err(bad(&format!("duplicate path {path:?} inside pack")));
            }
            entries.push(V7PackEntry {
                path,
                sha256: sha,
                original_size: elen,
                seg_idx,
                offset,
            });
        }
        if cur != dir.len() {
            return Err(bad("trailing bytes in directory"));
        }
        for (i, &sum) in seg_bytes_sum.iter().enumerate() {
            if sum != seg_frames[i].0 {
                return Err(bad("segment entry sizes do not equal segment raw_len"));
            }
        }
        Ok(Self {
            entries,
            body: body.to_vec(),
            seg_frames,
            seg_cache: vec![None; seg_count],
            cached_len: 0,
        })
    }

    fn ensure_segment(&mut self, seg_idx: usize) -> Result<&[u8]> {
        if self.seg_cache[seg_idx].is_none() {
            let (sraw, foff, flen) = self.seg_frames[seg_idx];
            let sraw_u = usize::try_from(sraw)
                .map_err(|_| VaultError::Pack("segment raw_len exceeds usize".to_string()))?;
            let decoded = v7::decompress(&self.body[foff..foff + flen], sraw_u)
                .map_err(|e| VaultError::Pack(format!("PV7P v2 segment {seg_idx} decode: {e}")))?;
            if decoded.len() != sraw_u {
                return Err(VaultError::Pack(format!(
                    "PV7P v2 segment {seg_idx} length mismatch"
                )));
            }
            self.cached_len = self.cached_len.saturating_add(decoded.len());
            self.seg_cache[seg_idx] = Some(decoded);
        }
        Ok(self.seg_cache[seg_idx].as_deref().unwrap())
    }

    pub(crate) fn cached_bytes(&self) -> usize {
        self.cached_len
    }

    #[cfg(test)]
    pub(crate) fn index_of(&self, path: &str) -> Option<usize> {
        self.entries.iter().position(|e| e.path == path)
    }

    pub(crate) fn extract_by_index(&mut self, idx: usize) -> Result<Vec<u8>> {
        let (seg_idx, offset, size) = {
            let e = self
                .entries
                .get(idx)
                .ok_or_else(|| VaultError::Pack(format!("pack entry index {idx} out of bounds")))?;
            (e.seg_idx, e.offset, e.original_size as usize)
        };
        let seg = self.ensure_segment(seg_idx)?;
        let end = offset
            .checked_add(size)
            .filter(|&end| end <= seg.len())
            .ok_or_else(|| VaultError::Pack("pack entry bounds overflow".to_string()))?;
        Ok(seg[offset..end].to_vec())
    }

    /// Verify every segment frame and every entry's SHA-256 digest against its payload bytes.
    pub(crate) fn verify_all_hashes(&mut self) -> Result<()> {
        for seg_idx in 0..self.seg_cache.len() {
            let _ = self.ensure_segment(seg_idx)?;
        }
        for e in &self.entries {
            let seg = self.seg_cache[e.seg_idx].as_deref().unwrap();
            let end = e
                .offset
                .checked_add(e.original_size as usize)
                .filter(|&end| end <= seg.len())
                .ok_or_else(|| VaultError::Pack("pack entry bounds overflow".to_string()))?;
            let got = sha256(&seg[e.offset..end]);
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
            let mut reader = V7PackReader::from_bytes(&packed).unwrap();
            reader.verify_all_hashes().unwrap();
            assert_eq!(reader.entries.len(), 3);
            for inp in &inputs {
                let idx = reader.index_of(&inp.path).unwrap();
                assert_eq!(reader.extract_by_index(idx).unwrap(), inp.bytes);
            }
        }
    }

    #[test]
    fn ultra_v2_lazy_segment_roundtrip_and_hostile_rejections() {
        let inputs = vec![
            mk_input("docs/a.md", &b"markdown heading line\n".repeat(1200)),
            mk_input("docs/b.md", &b"more markdown text\n".repeat(1200)),
            mk_input("src/main.rs", &b"pub fn hello() -> u32 { 7 }\n".repeat(4500)),
            mk_input("src/lib.rs", &b"pub fn world() -> u32 { 9 }\n".repeat(4500)),
            mk_input("tiny.toml", b"[package]\nname = \"x\"\n"),
            mk_input("data/a.bin", b"\x01\x02\x03\x04"),
        ];
        let packed = encode_pack(&inputs, PackCodec::V7Ultra).unwrap();
        assert_eq!(&packed[..8], V7_PACK_V2_MAGIC);
        let mut reader = V7PackReader::from_bytes(&packed).unwrap();
        assert_eq!(reader.seg_cache.len(), 3);
        assert_eq!(reader.cached_bytes(), 0);
        // Extracting one `.md` file must NOT decode the `.rs` segment.
        let md_idx = reader.index_of("docs/a.md").unwrap();
        assert_eq!(reader.extract_by_index(md_idx).unwrap(), inputs[0].bytes);
        assert!(reader.cached_bytes() < 60_000, "cached={}", reader.cached_bytes());
        reader.verify_all_hashes().unwrap();
        for inp in &inputs {
            let idx = reader.index_of(&inp.path).unwrap();
            assert_eq!(reader.extract_by_index(idx).unwrap(), inp.bytes);
        }
        // Truncation, trailing byte, and bit-flips rejected.
        for cut in [8, 20, HEADER_LEN - 1, HEADER_LEN + 8, packed.len() - 1] {
            assert!(V7PackReader::from_bytes(&packed[..cut]).is_err(), "cut {cut}");
        }
        let mut trailing = packed.clone();
        trailing.push(0);
        assert!(V7PackReader::from_bytes(&trailing).is_err());
        let mut flip = packed.clone();
        let last = flip.len() - 1;
        flip[last] ^= 1;
        let mut bad = V7PackReader::from_bytes(&flip).unwrap();
        assert!(bad.verify_all_hashes().is_err());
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
        let mut r = V7PackReader::from_bytes(&bad_sha).unwrap();
        assert!(matches!(
            r.verify_all_hashes(),
            Err(VaultError::ChecksumMismatch(_))
        ));
    }
}
