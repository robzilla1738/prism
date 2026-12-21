//! `PZS\x07` frame format, streaming `Write`/`Read` wrappers, and strict bounds checking.
//!
//! Layout:
//! ```text
//! frame  := "PZS\x07"  flags:u8  wlog:u8  [content_size:varint]  block*  [crc32c:u32_le]
//! block  := hdr:varint  body
//! hdr    := (csize << 5) | (last << 4) | transform_id
//! ```
//! `transform_id` (4 bits):
//! - `0`: `Raw`        (uncompressed bytes, length `csize`)
//! - `1`: `LzFast`     (raw_len varint + Fast LZ + FSE/Huff payload; shares sliding window)
//! - `2`: `LzDense`    (raw_len varint + Dense LZ + Context-tANS payload; shares sliding window)
//! - `3`: `TableV2`    (raw_len varint + standalone table payload)
//! - `4`: `Records`    (raw_len varint + standalone JSONL/log payload)
//! - `5`: `NumericVec` (raw_len varint + standalone float/int array payload)
//! - `6`: `RasterV2`   (raw_len varint + standalone raster payload)
//! - `7`: `Audio`      (raw_len varint + standalone audio payload)
//! - `8`: `BcjLz`      (mode:u8 + meta_len:varint + meta + inner_tid:u8 + inner_block)
//! - `9`: `TextV2Lz`   (mode:u8 + meta_len:varint + meta + inner_tid:u8 + inner_block)
//! - `15`: `Rle`       (body = raw_len:varint + byte:u8; csize = body len)
//!
//! `flags`:
//! - bit 0 (`0x01`): `HAS_CONTENT_SIZE`
//! - bit 1 (`0x02`): `HAS_CHECKSUM` (single-pass CRC32C footer over all decoded bytes)
//! - bit 2 (`0x04`): `SEGMENTED` (reserved for parallel segment table; rejected until enabled)
//! - bit 4 (`0x10`): `DENSE_HINT` (advisory flag)
//! - bits 3, 5..=7: reserved, MUST be 0.

use std::cell::RefCell;
use std::io::{self, Read, Write};

thread_local! {
    static FAST_DEC_POOL: RefCell<Option<Box<fast::FastDecoder>>> = const { RefCell::new(None) };
    static DENSE_DEC_POOL: RefCell<Option<Box<dense::DenseDecoder>>> = const { RefCell::new(None) };
}

struct LazyDecoders {
    fast: Option<Box<fast::FastDecoder>>,
    dense: Option<Box<dense::DenseDecoder>>,
}

impl LazyDecoders {
    #[inline(always)]
    fn new() -> Self {
        Self { fast: None, dense: None }
    }

    #[inline]
    fn fast_mut(&mut self) -> &mut fast::FastDecoder {
        self.fast.get_or_insert_with(|| {
            FAST_DEC_POOL
                .try_with(|c| {
                    c.borrow_mut().take().map(|mut d| {
                        d.reset_state();
                        d
                    })
                })
                .ok()
                .flatten()
                .unwrap_or_else(|| Box::new(fast::FastDecoder::default()))
        })
    }

    #[inline]
    fn dense_mut(&mut self) -> &mut dense::DenseDecoder {
        self.dense.get_or_insert_with(|| {
            DENSE_DEC_POOL
                .try_with(|c| {
                    c.borrow_mut().take().map(|mut d| {
                        d.reset_state();
                        d
                    })
                })
                .ok()
                .flatten()
                .unwrap_or_else(|| Box::new(dense::DenseDecoder::default()))
        })
    }
}

impl Drop for LazyDecoders {
    fn drop(&mut self) {
        if let Some(d) = self.fast.take() {
            let _ = FAST_DEC_POOL.try_with(|c| {
                let mut slot = c.borrow_mut();
                if slot.is_none() {
                    *slot = Some(d);
                }
            });
        }
        if let Some(d) = self.dense.take() {
            let _ = DENSE_DEC_POOL.try_with(|c| {
                let mut slot = c.borrow_mut();
                if slot.is_none() {
                    *slot = Some(d);
                }
            });
        }
    }
}

use super::checksum::Crc32cHasher;
use super::{dense, fast, router};

pub const MAGIC: [u8; 4] = *b"PZS\x07";
pub const MIN_WLOG: u8 = 10;
pub const MAX_WLOG: u8 = 27;
/// Default raw block ceiling for streaming fast encoder (256 KiB cuts table overhead 2x).
pub const FAST_BLOCK_MAX: usize = 256 * 1024;
/// Maximum raw bytes allowed in a single compressed block (防 OOM / bomb guard).
pub const BLOCK_RAW_MAX: usize = 16 * 1024 * 1024;
/// Default maximum raw output size for convenience helpers (1 GiB).
pub const DEFAULT_MAX_OUTPUT: usize = 1 << 30;
/// Maximum raw block size emitted when streaming raw-store data.
pub const RAW_BLOCK_MAX: usize = 4 * 1024 * 1024;

pub const MAX_SEGMENTS: usize = 65_536;

pub struct FrameFlags;
impl FrameFlags {
    pub const HAS_CONTENT_SIZE: u8 = 0x01;
    pub const HAS_CHECKSUM: u8 = 0x02;
    pub const SEGMENTED: u8 = 0x04;
    pub const DENSE_HINT: u8 = 0x10;
    pub const KNOWN: u8 =
        Self::HAS_CONTENT_SIZE | Self::HAS_CHECKSUM | Self::SEGMENTED | Self::DENSE_HINT;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TransformId {
    Raw = 0,
    LzFast = 1,
    LzDense = 2,
    TableV2 = 3,
    Records = 4,
    NumericVec = 5,
    RasterV2 = 6,
    Audio = 7,
    BcjLz = 8,
    TextV2Lz = 9,
    #[allow(dead_code)]
    BwtCm = 10,
    Rle = 15,
}

impl TransformId {
    #[inline]
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Raw),
            1 => Ok(Self::LzFast),
            2 => Ok(Self::LzDense),
            3 => Ok(Self::TableV2),
            4 => Ok(Self::Records),
            5 => Ok(Self::NumericVec),
            6 => Ok(Self::RasterV2),
            7 => Ok(Self::Audio),
            8 => Ok(Self::BcjLz),
            9 => Ok(Self::TextV2Lz),
            10 => Ok(Self::BwtCm),
            15 => Ok(Self::Rle),
            _ => Err(format!("unknown PZS v7 transform id {v}")),
        }
    }
}

/// Configuration for `PZS\x07` encoding.
#[derive(Debug, Clone, Copy)]
pub struct V7Options {
    pub level: u8,
    pub window_log: u8,
    pub checksum: bool,
    pub dense: bool,
}

impl Default for V7Options {
    fn default() -> Self {
        Self {
            level: 3,
            window_log: 21,
            checksum: true,
            dense: false,
        }
    }
}

impl V7Options {
    pub fn for_level(level: u8, input_len: usize) -> Self {
        let level = level.clamp(1, 22);
        let dense = level >= 7;
        let mut wlog: u8 = match level {
            1..=2 => 19,
            3..=6 => 21,
            7 => 22,
            8 => 23,
            9..=19 => 24,
            _ => 27,
        };
        if input_len > 0 {
            let need = (usize::BITS - input_len.max(1 << MIN_WLOG).saturating_sub(1).leading_zeros()) as u8;
            wlog = wlog.min(need.max(MIN_WLOG));
        }
        let enc_level = match level {
            7 => 15,
            8 => 17,
            9..=19 => 19,
            l => l,
        };
        Self {
            level: enc_level,
            window_log: wlog.clamp(MIN_WLOG, MAX_WLOG),
            checksum: true,
            dense,
        }
    }
}

#[inline(always)]
pub fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
pub fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let b = *data.get(*pos).ok_or_else(|| "truncated varint".to_string())?;
        *pos += 1;
        if i == 9 && b > 1 {
            return Err("varint overflow".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            if i > 0 && b == 0 {
                return Err("non-canonical varint".to_string());
            }
            return Ok(v);
        }
        shift += 7;
    }
    Err("varint overflow".to_string())
}

#[inline]
pub fn write_header(out: &mut Vec<u8>, flags: u8, wlog: u8, content_size: Option<u64>) {
    out.extend_from_slice(&MAGIC);
    let mut f = flags & !FrameFlags::HAS_CONTENT_SIZE;
    if content_size.is_some() {
        f |= FrameFlags::HAS_CONTENT_SIZE;
    }
    out.push(f);
    out.push(wlog);
    if let Some(sz) = content_size {
        write_varint(out, sz);
    }
}

#[inline]
pub fn write_block(out: &mut Vec<u8>, tid: TransformId, last: bool, body: &[u8]) {
    let hdr = ((body.len() as u64) << 5) | ((last as u64) << 4) | (tid as u64);
    write_varint(out, hdr);
    out.extend_from_slice(body);
}

#[inline]
pub fn write_raw_block(out: &mut Vec<u8>, raw: &[u8], last: bool) {
    write_block(out, TransformId::Raw, last, raw);
}

#[inline]
pub fn write_rle_block(out: &mut Vec<u8>, raw_len: usize, byte: u8, last: bool) {
    let mut tmp = Vec::with_capacity(12);
    write_varint(&mut tmp, raw_len as u64);
    tmp.push(byte);
    write_block(out, TransformId::Rle, last, &tmp);
}

#[inline]
pub fn write_footer(out: &mut Vec<u8>, checksum_enabled: bool, crc: u32) {
    if checksum_enabled {
        out.extend_from_slice(&crc.to_le_bytes());
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ParsedHeader {
    pub flags: u8,
    pub wlog: u8,
    pub content_size: Option<u64>,
    pub body_offset: usize,
}

pub fn parse_header(data: &[u8]) -> Result<ParsedHeader, String> {
    if data.len() < 6 {
        return Err("truncated PZS v7 header".to_string());
    }
    if data[..4] != MAGIC {
        return Err("bad PZS v7 magic".to_string());
    }
    let flags = data[4];
    if flags & !FrameFlags::KNOWN != 0 {
        return Err(format!("unsupported PZS v7 flags 0x{flags:02x}"));
    }
    let wlog = data[5];
    if !(MIN_WLOG..=MAX_WLOG).contains(&wlog) {
        return Err(format!("PZS v7 window_log {wlog} out of range"));
    }
    let mut pos = 6;
    let content_size = if flags & FrameFlags::HAS_CONTENT_SIZE != 0 {
        Some(read_varint(data, &mut pos)?)
    } else {
        None
    };
    Ok(ParsedHeader {
        flags,
        wlog,
        content_size,
        body_offset: pos,
    })
}

/// Checks if a buffer is uniform (all bytes equal) quickly using u64 words.
#[inline]
pub fn is_uniform(buf: &[u8]) -> Option<u8> {
    let &first = buf.first()?;
    let pat = u64::from_ne_bytes([first; 8]);
    let mut chunks = buf.chunks_exact(8);
    for c in &mut chunks {
        if u64::from_ne_bytes(c.try_into().unwrap()) != pat {
            return None;
        }
    }
    if chunks.remainder().iter().any(|&b| b != first) {
        return None;
    }
    Some(first)
}

/// Decodes a complete `PZS\x07` frame into a fresh `Vec<u8>`, enforcing `DEFAULT_MAX_OUTPUT`.
pub fn decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    decompress_limited(data, DEFAULT_MAX_OUTPUT)
}

/// Decodes a complete `PZS\x07` frame with an explicit raw output budget.
pub fn decompress_limited(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    decompress_into(data, &mut out, max_output)?;
    Ok(out)
}

/// Decodes a complete `PZS\x07` frame directly into `out`, reusing its capacity.
pub fn decompress_into(data: &[u8], out: &mut Vec<u8>, max_output: usize) -> Result<(), String> {
    out.clear();
    let hdr = parse_header(data)?;
    let has_crc = hdr.flags & FrameFlags::HAS_CHECKSUM != 0;
    let window = 1usize << hdr.wlog;

    let known_total = if let Some(cs) = hdr.content_size {
        let t = usize::try_from(cs).map_err(|_| "content_size exceeds usize".to_string())?;
        if t > max_output {
            return Err("PZS v7 content_size exceeds output limit".to_string());
        }
        // Guard against impossible bomb headers on uncompressible allocation: allow reserve only up
        // to content_size when content_size is reasonable relative to RLE/LZ expansion (max 1M:1).
        if t > 64 * 1024 && (t as u64) > (data.len() as u64).saturating_mul(BLOCK_RAW_MAX as u64) {
            return Err("PZS v7 content_size exceeds physical expansion bound".to_string());
        }
        // Skip pre-allocating `out` when the sole block is a standalone transform (`decode_transform_block`
        // moves its own decoded `Vec` straight into `out`, avoiding a 2x peak RSS allocation on large tensors).
        let single_standalone = (hdr.flags & FrameFlags::SEGMENTED == 0)
            && hdr.body_offset < data.len()
            && {
                let mut pp = hdr.body_offset;
                read_varint(data, &mut pp).ok().is_some_and(|bhdr| {
                    let last = ((bhdr >> 4) & 1) != 0;
                    let tid = (bhdr & 0x0F) as u8;
                    last && (3..=10).contains(&tid)
                })
            };
        if !single_standalone {
            let init_cap = t
                .min(max_output)
                .min(data.len().saturating_mul(16).max(64 * 1024));
            out.reserve(init_cap);
        }
        Some(t)
    } else {
        None
    };

    let body_limit = if has_crc {
        data.len()
            .checked_sub(4)
            .filter(|&e| e >= hdr.body_offset)
            .ok_or_else(|| "truncated PZS v7 checksum footer".to_string())?
    } else {
        data.len()
    };

    let mut pos = hdr.body_offset;
    let mut crc_hasher = Crc32cHasher::new();

    if hdr.flags & FrameFlags::SEGMENTED != 0 {
        let segs = parse_segment_table(data, &mut pos, body_limit, max_output, known_total)?;
        for (raw_len, comp_len) in segs {
            let seg = &data[pos..pos + comp_len];
            pos += comp_len;
            let decoded = decompress_segment(seg, raw_len)?;
            if has_crc {
                crc_hasher.update(&decoded);
            }
            out.extend_from_slice(&decoded);
        }
        if pos != body_limit {
            return Err("trailing bytes after segmented PZS v7 frame".to_string());
        }
        if let Some(t) = known_total {
            if out.len() != t {
                return Err("PZS v7 segmented length mismatch".to_string());
            }
        }
        if has_crc {
            let want = u32::from_le_bytes(data[body_limit..body_limit + 4].try_into().unwrap());
            let got = crc_hasher.finish();
            if got != want {
                out.clear();
                return Err(format!("PZS v7 CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"));
            }
        }
        return Ok(());
    }

    let mut decs = LazyDecoders::new();
    let mut saw_last = false;

    while pos < body_limit {
        let bhdr = read_varint(data, &mut pos)?;
        let tid = TransformId::from_u8((bhdr & 0x0F) as u8)?;
        let last = (bhdr & 0x10) != 0;
        let csize_u64 = bhdr >> 5;
        let csize = usize::try_from(csize_u64).map_err(|_| "block csize overflow".to_string())?;
        let end = pos
            .checked_add(csize)
            .filter(|&e| e <= body_limit)
            .ok_or_else(|| "truncated PZS v7 block".to_string())?;
        let body = &data[pos..end];
        pos = end;
        let blk_start = out.len();

        match tid {
            TransformId::Raw => {
                let next_len = out
                    .len()
                    .checked_add(body.len())
                    .filter(|&l| l <= max_output)
                    .ok_or_else(|| "PZS v7 output exceeds limit".to_string())?;
                if let Some(t) = known_total {
                    if next_len > t {
                        return Err("PZS v7 decoded bytes exceed content_size".to_string());
                    }
                }
                if has_crc {
                    out.reserve(body.len());
                    for tile in body.chunks(64 * 1024) {
                        crc_hasher.update(tile);
                        out.extend_from_slice(tile);
                    }
                } else {
                    out.extend_from_slice(body);
                }
            }
            TransformId::Rle => {
                let mut bp = 0;
                let rlen_u64 = read_varint(body, &mut bp)?;
                if bp + 1 != body.len() {
                    return Err("invalid PZS v7 RLE block".to_string());
                }
                let rlen = usize::try_from(rlen_u64).map_err(|_| "RLE length overflow".to_string())?;
                if rlen > BLOCK_RAW_MAX {
                    return Err("RLE block exceeds BLOCK_RAW_MAX".to_string());
                }
                let next_len = out
                    .len()
                    .checked_add(rlen)
                    .filter(|&l| l <= max_output)
                    .ok_or_else(|| "PZS v7 output exceeds limit".to_string())?;
                if let Some(t) = known_total {
                    if next_len > t {
                        return Err("PZS v7 decoded bytes exceed content_size".to_string());
                    }
                }
                let byte = body[bp];
                out.resize(next_len, byte);
            }
            TransformId::LzFast => {
                let remaining_budget = known_total
                    .map(|t| t.saturating_sub(out.len()))
                    .unwrap_or_else(|| max_output.saturating_sub(out.len()));
                decs.fast_mut().decode_block(body, out, window, remaining_budget)?;
            }
            TransformId::LzDense => {
                let remaining_budget = known_total
                    .map(|t| t.saturating_sub(out.len()))
                    .unwrap_or_else(|| max_output.saturating_sub(out.len()));
                decs.dense_mut().decode_block(body, out, window, remaining_budget)?;
            }
            TransformId::TableV2
            | TransformId::Records
            | TransformId::NumericVec
            | TransformId::RasterV2
            | TransformId::Audio
            | TransformId::BcjLz
            | TransformId::TextV2Lz
            | TransformId::BwtCm => {
                let remaining_budget = known_total
                    .map(|t| t.saturating_sub(out.len()))
                    .unwrap_or_else(|| max_output.saturating_sub(out.len()));
                router::decode_transform_block_inner(tid, body, out, window, remaining_budget)?;
            }
        }
        // Hash each block immediately while still hot in L2 cache (Raw already hashed in 64 KiB tiles).
        if has_crc && tid != TransformId::Raw {
            crc_hasher.update(&out[blk_start..]);
        }
        if last {
            saw_last = true;
            break;
        }
    }

    if !saw_last {
        return Err("missing terminal PZS v7 block".to_string());
    }
    if pos != body_limit {
        return Err("trailing bytes after terminal PZS v7 block".to_string());
    }
    if let Some(t) = known_total {
        if out.len() != t {
            return Err("PZS v7 decoded length mismatch".to_string());
        }
    }
    if has_crc {
        let want = u32::from_le_bytes(data[body_limit..body_limit + 4].try_into().unwrap());
        let got = crc_hasher.finish();
        if got != want {
            out.clear();
            return Err(format!("PZS v7 CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"));
        }
    }
    Ok(())
}

/// Parses and validates a `SEGMENTED` frame directory table `(seg_raw_len, seg_comp_len)`.
pub fn parse_segment_table(
    data: &[u8],
    pos: &mut usize,
    body_limit: usize,
    max_output: usize,
    known_total: Option<usize>,
) -> Result<Vec<(usize, usize)>, String> {
    let n_segs = usize::try_from(read_varint(data, pos)?)
        .map_err(|_| "segment count overflow".to_string())?;
    if n_segs == 0 || n_segs > MAX_SEGMENTS {
        return Err(format!("invalid PZS v7 segment count {n_segs}"));
    }
    let mut segs = Vec::with_capacity(n_segs.min(1024));
    let mut raw_sum = 0usize;
    let mut comp_sum = 0usize;
    for _ in 0..n_segs {
        let rl = usize::try_from(read_varint(data, pos)?)
            .map_err(|_| "segment raw_len overflow".to_string())?;
        let cl = usize::try_from(read_varint(data, pos)?)
            .map_err(|_| "segment comp_len overflow".to_string())?;
        raw_sum = raw_sum
            .checked_add(rl)
            .filter(|&s| s <= max_output)
            .ok_or_else(|| "PZS v7 segmented output exceeds limit".to_string())?;
        comp_sum = comp_sum
            .checked_add(cl)
            .ok_or_else(|| "segment comp_sum overflow".to_string())?;
        segs.push((rl, cl));
    }
    let avail = body_limit
        .checked_sub(*pos)
        .ok_or_else(|| "truncated PZS v7 segment directory".to_string())?;
    if comp_sum != avail {
        return Err("PZS v7 segment payload size mismatch".to_string());
    }
    if let Some(t) = known_total {
        if raw_sum != t {
            return Err("PZS v7 segment raw_sum != content_size".to_string());
        }
    }
    Ok(segs)
}

/// Decodes one inner segment `PZS\x07` frame (rejects nested `SEGMENTED` and `HAS_CHECKSUM`).
pub fn decompress_segment(data: &[u8], expected_raw: usize) -> Result<Vec<u8>, String> {
    let hdr = parse_header(data)?;
    if hdr.flags & (FrameFlags::SEGMENTED | FrameFlags::HAS_CHECKSUM) != 0 {
        return Err("invalid flags inside PZS v7 segment frame".to_string());
    }
    let mut out = Vec::new();
    decompress_into(data, &mut out, expected_raw)?;
    if out.len() != expected_raw {
        return Err("PZS v7 segment decoded length mismatch".to_string());
    }
    Ok(out)
}

/// Decodes an inner LZ-only `PZS\x07` frame (used by `BcjLz` and `TextV2Lz`).
/// Rejects nested transform IDs (`3..=10`) and `SEGMENTED` flags so wrapper decoding is non-recursive.
pub fn decompress_inner_lz(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    let hdr = parse_header(data)?;
    if hdr.flags & (FrameFlags::HAS_CHECKSUM | FrameFlags::SEGMENTED) != 0 {
        return Err("inner LZ frame must not carry nested checksum or segmented flag".to_string());
    }
    let window = 1usize << hdr.wlog;
    let known_total = hdr
        .content_size
        .map(|s| usize::try_from(s).map_err(|_| "inner LZ content_size overflow".to_string()))
        .transpose()?;
    if let Some(t) = known_total {
        if t > max_output {
            return Err("inner LZ output exceeds limit".to_string());
        }
    }
    let init_cap = known_total
        .unwrap_or(0)
        .min(max_output)
        .min(data.len().saturating_mul(16).max(64 * 1024));
    let mut out = Vec::with_capacity(init_cap);
    let mut pos = hdr.body_offset;
    let mut decs = LazyDecoders::new();
    let mut saw_last = false;
    while pos < data.len() {
        let bhdr = read_varint(data, &mut pos)?;
        let tid = TransformId::from_u8((bhdr & 0x0F) as u8)?;
        let last = (bhdr & 0x10) != 0;
        let csize = usize::try_from(bhdr >> 5).map_err(|_| "inner block csize overflow".to_string())?;
        let end = pos
            .checked_add(csize)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated inner LZ block".to_string())?;
        let body = &data[pos..end];
        pos = end;
        let rem = known_total
            .map(|t| t.saturating_sub(out.len()))
            .unwrap_or_else(|| max_output.saturating_sub(out.len()));
        match tid {
            TransformId::Raw => {
                if body.len() > rem {
                    return Err("inner LZ output exceeds limit".to_string());
                }
                out.extend_from_slice(body);
            }
            TransformId::Rle => {
                let mut bp = 0;
                let rl = usize::try_from(read_varint(body, &mut bp)?)
                    .map_err(|_| "inner RLE overflow".to_string())?;
                if bp + 1 != body.len() || rl > BLOCK_RAW_MAX || rl > rem {
                    return Err("invalid inner LZ RLE block".to_string());
                }
                out.resize(out.len() + rl, body[bp]);
            }
            TransformId::LzFast => decs.fast_mut().decode_block(body, &mut out, window, rem)?,
            TransformId::LzDense => decs.dense_mut().decode_block(body, &mut out, window, rem)?,
            _ => return Err("nested transform disallowed inside inner LZ frame".to_string()),
        }
        if last {
            saw_last = true;
            break;
        }
    }
    if !saw_last || pos != data.len() {
        return Err("malformed inner LZ frame termination".to_string());
    }
    if let Some(t) = known_total {
        if out.len() != t {
            return Err("inner LZ length mismatch".to_string());
        }
    }
    Ok(out)
}

/// Streaming `PZS\x07` encoder implementing `std::io::Write`.
///
/// Uses bounded rolling LZ sliding windows (up to 2 MiB fast / 4 MiB dense) plus
/// chunk-level domain transform routing for near-parity with file-mode compression.
pub struct V7Encoder<W: Write> {
    inner: W,
    opts: V7Options,
    buf: Vec<u8>,
    out_buf: Vec<u8>,
    fast_enc: Option<fast::FastEncoder>,
    dense_enc: Option<dense::DenseEncoder>,
    bcj_mode: Option<u8>,
    hasher: Crc32cHasher,
    header_written: bool,
    emitted_any: bool,
}

impl<W: Write> V7Encoder<W> {
    pub fn new(inner: W, opts: V7Options) -> Self {
        let cap = if opts.dense { 1024 * 1024 } else { 512 * 1024 };
        Self {
            inner,
            opts,
            buf: Vec::with_capacity(cap),
            out_buf: Vec::with_capacity(cap + 256),
            fast_enc: None,
            dense_enc: None,
            bcj_mode: None,
            hasher: Crc32cHasher::new(),
            header_written: false,
            emitted_any: false,
        }
    }

    fn ensure_header(&mut self) -> io::Result<()> {
        if !self.header_written {
            let mut flags = 0u8;
            if self.opts.checksum {
                flags |= FrameFlags::HAS_CHECKSUM;
            }
            if self.opts.dense {
                flags |= FrameFlags::DENSE_HINT;
            }
            let mut hdr = Vec::with_capacity(8);
            write_header(&mut hdr, flags, self.opts.window_log, None);
            self.inner.write_all(&hdr)?;
            self.header_written = true;
        }
        Ok(())
    }

    fn reset_lz_history(&mut self) {
        if let Some(enc) = self.fast_enc.as_mut() {
            enc.reset_stream_history();
        }
        if let Some(enc) = self.dense_enc.as_mut() {
            enc.reset_stream_history();
        }
    }

    fn flush_slice(&mut self, chunk: &[u8], last: bool) -> io::Result<()> {
        self.ensure_header()?;
        if chunk.is_empty() && !last {
            return Ok(());
        }
        if self.opts.checksum {
            self.hasher.update(chunk);
        }
        self.out_buf.clear();
        if chunk.is_empty() {
            write_raw_block(&mut self.out_buf, &[], last);
        } else if let Some(b) = is_uniform(chunk) {
            self.reset_lz_history();
            write_rle_block(&mut self.out_buf, chunk.len(), b, last);
        } else {
            match router::route_streaming_chunk(chunk, self.opts, &mut self.bcj_mode) {
                router::StreamChunkAction::Raw => {
                    self.reset_lz_history();
                    write_raw_block(&mut self.out_buf, chunk, last);
                }
                router::StreamChunkAction::Block(tid, body) => {
                    self.reset_lz_history();
                    write_block(&mut self.out_buf, tid, last, &body);
                }
                router::StreamChunkAction::Lz => {
                    if self.opts.dense {
                        let enc = self.dense_enc.get_or_insert_with(|| dense::DenseEncoder::new(self.opts));
                        enc.encode_streaming_chunk(chunk, last, &mut self.out_buf);
                    } else {
                        let enc = self.fast_enc.get_or_insert_with(|| fast::FastEncoder::new(self.opts));
                        // Split into L2-hot 256 KiB LZ sub-blocks while retaining rolling history.
                        let mut off = 0usize;
                        while off < chunk.len() {
                            let end = (off + FAST_BLOCK_MAX).min(chunk.len());
                            let sub_last = last && end == chunk.len();
                            enc.encode_streaming_chunk(&chunk[off..end], sub_last, &mut self.out_buf);
                            off = end;
                        }
                    }
                }
            }
        }
        self.inner.write_all(&self.out_buf)?;
        self.emitted_any = true;
        Ok(())
    }

    fn flush_chunk(&mut self, last: bool) -> io::Result<()> {
        let split_at = if !last && self.buf.len() >= 256 * 1024 {
            let probe = &self.buf[..self.buf.len().min(512)];
            let printable = probe
                .iter()
                .filter(|&&b| (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
                .count();
            if printable * 4 >= probe.len() * 3 {
                let min_pos = self.buf.len() / 2;
                self.buf[min_pos..].iter().rposition(|&b| b == b'\n').map(|p| min_pos + p + 1)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(at) = split_at {
            let full = core::mem::take(&mut self.buf);
            let res = self.flush_slice(&full[..at], false);
            self.buf = full;
            self.buf.drain(..at);
            res
        } else {
            let full = core::mem::take(&mut self.buf);
            let res = self.flush_slice(&full, last);
            self.buf = full;
            self.buf.clear();
            res
        }
    }

    pub fn finish(mut self) -> io::Result<W> {
        self.flush_chunk(true)?;
        if self.opts.checksum {
            let crc = self.hasher.finish();
            self.inner.write_all(&crc.to_le_bytes())?;
        }
        self.inner.flush()?;
        Ok(self.inner)
    }
}

impl<W: Write> Write for V7Encoder<W> {
    fn write(&mut self, mut src: &[u8]) -> io::Result<usize> {
        let total = src.len();
        while !src.is_empty() {
            let target: usize = if self.opts.dense || self.bcj_mode.is_some() {
                4 * 1024 * 1024
            } else {
                512 * 1024
            };
            let room = target.saturating_sub(self.buf.len());
            let take = room.min(src.len());
            self.buf.extend_from_slice(&src[..take]);
            src = &src[take..];
            if self.buf.len() >= target {
                if !self.opts.dense && self.bcj_mode.is_none() {
                    if let Some(m) = super::bcj::probe(&self.buf) {
                        if m != 5 || self.opts.level >= 6 {
                            self.bcj_mode = Some(m);
                            continue;
                        }
                    }
                }
                self.flush_chunk(false)?;
            }
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            self.flush_chunk(false)?;
        }
        self.inner.flush()
    }
}

/// Streaming `PZS\x07` decoder implementing `std::io::Read` (handles unknown-size streams).
pub struct V7Decoder<R: Read> {
    inner: R,
    has_crc: bool,
    window: usize,
    known_total: Option<u64>,
    max_output: usize,
    /// Rolling history buffer capped at `window + block` once LZ blocks are seen;
    /// for raw-only streams, stays bounded to a single chunk without retaining history.
    history: Vec<u8>,
    read_pos: usize,
    produced: u64,
    hasher: Crc32cHasher,
    fast_dec: fast::FastDecoder,
    dense_dec: dense::DenseDecoder,
    scratch: Vec<u8>,
    done: bool,
    /// Compact read-ahead buffer to avoid 1-byte `read_exact` syscalls on varints.
    in_buf: Vec<u8>,
    in_pos: usize,
    in_len: usize,
    need_window: bool,
    seg_table: Option<Vec<(usize, usize)>>,
    seg_idx: usize,
}

impl<R: Read> V7Decoder<R> {
    pub fn new(inner: R) -> io::Result<Self> {
        Self::new_limited(inner, DEFAULT_MAX_OUTPUT)
    }

    pub fn new_limited(mut inner: R, max_output: usize) -> io::Result<Self> {
        let mut head = [0u8; 6];
        inner.read_exact(&mut head)?;
        if head[..4] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad PZS v7 magic"));
        }
        let flags = head[4];
        if flags & !FrameFlags::KNOWN != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported PZS v7 flags"));
        }
        let wlog = head[5];
        if !(MIN_WLOG..=MAX_WLOG).contains(&wlog) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "PZS v7 window_log out of range"));
        }
        let mut dec = Self {
            inner,
            has_crc: flags & FrameFlags::HAS_CHECKSUM != 0,
            window: 1usize << wlog,
            known_total: None,
            max_output,
            history: Vec::new(),
            read_pos: 0,
            produced: 0,
            hasher: Crc32cHasher::new(),
            fast_dec: fast::FastDecoder::default(),
            dense_dec: dense::DenseDecoder::default(),
            scratch: Vec::new(),
            done: false,
            in_buf: vec![0u8; 64 * 1024],
            in_pos: 0,
            in_len: 0,
            need_window: false,
            seg_table: None,
            seg_idx: 0,
        };
        if flags & FrameFlags::HAS_CONTENT_SIZE != 0 {
            let cs = dec.read_varint_buf()?;
            if cs > max_output as u64 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "content_size exceeds limit"));
            }
            dec.known_total = Some(cs);
        }
        if flags & FrameFlags::SEGMENTED != 0 {
            let n_segs = usize::try_from(dec.read_varint_buf()?)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "segment count overflow"))?;
            if n_segs == 0 || n_segs > MAX_SEGMENTS {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid segment count"));
            }
            let mut segs = Vec::with_capacity(n_segs.min(1024));
            let mut raw_sum = 0usize;
            for _ in 0..n_segs {
                let rl = usize::try_from(dec.read_varint_buf()?)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "segment raw_len overflow"))?;
                let cl = usize::try_from(dec.read_varint_buf()?)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "segment comp_len overflow"))?;
                raw_sum = raw_sum
                    .checked_add(rl)
                    .filter(|&s| s <= max_output)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "segment output exceeds limit"))?;
                segs.push((rl, cl));
            }
            if let Some(t) = dec.known_total {
                if raw_sum as u64 != t {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "segment raw_sum != content_size"));
                }
            }
            dec.seg_table = Some(segs);
        }
        Ok(dec)
    }

    #[inline]
    fn fill_in(&mut self) -> io::Result<usize> {
        if self.in_pos < self.in_len {
            return Ok(self.in_len - self.in_pos);
        }
        self.in_pos = 0;
        let n = self.inner.read(&mut self.in_buf)?;
        self.in_len = n;
        Ok(n)
    }

    #[inline]
    fn read_byte_buf(&mut self) -> io::Result<u8> {
        if self.in_pos == self.in_len && self.fill_in()? == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated PZS v7 stream"));
        }
        let b = self.in_buf[self.in_pos];
        self.in_pos += 1;
        Ok(b)
    }

    fn read_exact_buf(&mut self, dst: &mut [u8]) -> io::Result<()> {
        let mut off = 0;
        while off < dst.len() {
            let avail = self.in_len - self.in_pos;
            if avail > 0 {
                let take = avail.min(dst.len() - off);
                dst[off..off + take].copy_from_slice(&self.in_buf[self.in_pos..self.in_pos + take]);
                self.in_pos += take;
                off += take;
            } else if dst.len() - off >= self.in_buf.len() {
                self.inner.read_exact(&mut dst[off..])?;
                return Ok(());
            } else if self.fill_in()? == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated PZS v7 stream"));
            }
        }
        Ok(())
    }

    fn read_varint_buf(&mut self) -> io::Result<u64> {
        let mut v = 0u64;
        let mut shift = 0u32;
        for i in 0..10 {
            let b = self.read_byte_buf()?;
            if i == 9 && b > 1 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "varint overflow"));
            }
            v |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                if i > 0 && b == 0 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "non-canonical varint"));
                }
                return Ok(v);
            }
            shift += 7;
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, "varint overflow"))
    }

    fn trim_history(&mut self) {
        if self.history.len() > self.window * 2 && self.read_pos > self.window {
            let drop = self.read_pos - self.window;
            self.history.drain(..drop);
            self.read_pos -= drop;
        }
    }

    fn next_block(&mut self) -> io::Result<bool> {
        if self.done {
            return Ok(false);
        }
        if let Some(segs) = self.seg_table.as_ref() {
            let (raw_len, comp_len) = segs[self.seg_idx];
            self.seg_idx += 1;
            let last = self.seg_idx == segs.len();
            if comp_len > self.max_output.saturating_add(1024 * 1024) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "segment exceeds memory budget"));
            }
            self.history.clear();
            self.read_pos = 0;
            let mut buf = core::mem::take(&mut self.scratch);
            buf.clear();
            let mut rem_read = comp_len;
            let mut read_err = None;
            while rem_read > 0 {
                let chunk = rem_read.min(64 * 1024);
                let old = buf.len();
                buf.resize(old + chunk, 0);
                if let Err(e) = self.read_exact_buf(&mut buf[old..]) {
                    read_err = Some(e);
                    break;
                }
                rem_read -= chunk;
            }
            self.scratch = buf;
            if let Some(e) = read_err {
                return Err(e);
            }
            let decoded = decompress_segment(&self.scratch, raw_len)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if self.has_crc {
                self.hasher.update(&decoded);
            }
            self.produced += decoded.len() as u64;
            self.history = decoded;
            if last {
                if let Some(t) = self.known_total {
                    if self.produced != t {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "content_size mismatch"));
                    }
                }
                if self.has_crc {
                    let mut cb = [0u8; 4];
                    self.read_exact_buf(&mut cb)?;
                    let want = u32::from_le_bytes(cb);
                    let got = self.hasher.finish();
                    if want != got {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("PZS v7 CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"),
                        ));
                    }
                }
                self.done = true;
            }
            return Ok(true);
        }
        if self.need_window {
            self.trim_history();
        } else {
            self.history.clear();
            self.read_pos = 0;
        }
        let bhdr = self.read_varint_buf()?;
        let tid = TransformId::from_u8((bhdr & 0x0F) as u8)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let last = (bhdr & 0x10) != 0;
        let csize = usize::try_from(bhdr >> 5)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "block csize overflow"))?;
        if csize > self.max_output.saturating_add(1024 * 1024) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "block exceeds memory budget"));
        }
        let mut buf = core::mem::take(&mut self.scratch);
        buf.clear();
        let mut rem_read = csize;
        let mut read_err = None;
        while rem_read > 0 {
            let chunk = rem_read.min(64 * 1024);
            let old = buf.len();
            buf.resize(old + chunk, 0);
            if let Err(e) = self.read_exact_buf(&mut buf[old..]) {
                read_err = Some(e);
                break;
            }
            rem_read -= chunk;
        }
        self.scratch = buf;
        if let Some(e) = read_err {
            return Err(e);
        }

        let start = self.history.len();
        let rem_budget = self
            .known_total
            .map(|t| (t.saturating_sub(self.produced)) as usize)
            .unwrap_or_else(|| self.max_output.saturating_sub(self.produced as usize));

        let res = match tid {
            TransformId::Raw => {
                if self.scratch.len() > rem_budget {
                    Err("PZS v7 output exceeds limit".to_string())
                } else {
                    self.history.extend_from_slice(&self.scratch);
                    Ok(())
                }
            }
            TransformId::Rle => {
                let mut bp = 0;
                match read_varint(&self.scratch, &mut bp) {
                    Ok(rl) if bp + 1 == self.scratch.len() => match usize::try_from(rl) {
                        Ok(rl) if rl <= BLOCK_RAW_MAX && rl <= rem_budget => {
                            let b = self.scratch[bp];
                            self.history.resize(start + rl, b);
                            Ok(())
                        }
                        _ => Err("RLE block exceeds limit".to_string()),
                    },
                    _ => Err("invalid PZS v7 RLE block".to_string()),
                }
            }
            TransformId::LzFast => {
                self.need_window = true;
                self.fast_dec.decode_block(&self.scratch, &mut self.history, self.window, rem_budget)
            }
            TransformId::LzDense => {
                self.need_window = true;
                self.dense_dec.decode_block(&self.scratch, &mut self.history, self.window, rem_budget)
            }
            other => {
                self.need_window = true;
                router::decode_transform_block(
                    other,
                    &self.scratch,
                    &mut self.history,
                    self.window,
                    rem_budget,
                    &mut self.fast_dec,
                    &mut self.dense_dec,
                )
            }
        };
        if let Err(e) = res {
            return Err(io::Error::new(io::ErrorKind::InvalidData, e));
        }

        let produced_now = &self.history[start..];
        if self.has_crc {
            self.hasher.update(produced_now);
        }
        self.produced += produced_now.len() as u64;
        if let Some(t) = self.known_total {
            if self.produced > t {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "output exceeds content_size"));
            }
        }

        if last {
            if let Some(t) = self.known_total {
                if self.produced != t {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "content_size mismatch"));
                }
            }
            if self.has_crc {
                let mut cb = [0u8; 4];
                self.read_exact_buf(&mut cb)?;
                let want = u32::from_le_bytes(cb);
                let got = self.hasher.finish();
                if want != got {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("PZS v7 CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"),
                    ));
                }
            }
            self.done = true;
        }
        Ok(true)
    }

    #[allow(dead_code)]
    pub fn into_inner(self) -> R {
        self.inner
    }

    /// Returns true if no unconsumed bytes remain in the underlying reader or internal buffer.
    pub fn ensure_eof(&mut self) -> io::Result<()> {
        if self.in_pos < self.in_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes after PZS v7 stream"));
        }
        let mut b = [0u8; 1];
        if self.inner.read(&mut b)? != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes after PZS v7 stream"));
        }
        Ok(())
    }
}

impl<R: Read> Read for V7Decoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.read_pos >= self.history.len() {
            if self.done || !self.next_block()? {
                return Ok(0);
            }
        }
        let n = (self.history.len() - self.read_pos).min(buf.len());
        buf[..n].copy_from_slice(&self.history[self.read_pos..self.read_pos + n]);
        self.read_pos += n;
        Ok(n)
    }
}
