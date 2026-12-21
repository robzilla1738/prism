#![forbid(unsafe_code)]

//! Prism Living Weights (`PLW\x01`) bounded-memory streaming container & codecs.
//!
//! Design goals:
//! - Pure safe Rust (`#![forbid(unsafe_code)]`), zero external crates.
//! - Exact `.safetensors` byte preservation: original JSON header (incl. `__metadata__`,
//!   whitespace, ordering), non-float tensors, zero-length tensors, and all inter-tensor /
//!   trailing gap bytes roundtrip byte-for-byte (verified via SHA-256 / CRC32C).
//! - Strictly bounded streaming encode & decode: working memory depends only on tile size
//!   (default 128 KiB), never on total model size.
//! - O(1) random access per tensor and per tile range via a 64-byte-aligned payload region
//!   and fixed-width footer-referenced tile directory, protected by hardware CRC32C.
//! - Execution-first tile codecs (`Pex3`, `Pex4`, `Exp3_8`) alongside high-density storage
//!   (`Dense`: `RAW`/`CONST`/`PACK_PAL`/`HUFF8`/`TANS4F` + FP32/FP64 zero-strip) and exact
//!   checkpoint delta codecs (`DeltaXor`, `DeltaInt`, `DeltaLaneSub`).

use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::checksum::{crc32c, Crc32cHasher};
use super::col_entropy::{read_varint, write_varint};
use super::tensor::DType;

pub const MAGIC_LIVING: &[u8; 4] = b"PLW\x01";
pub const FOOTER_MAGIC: &[u8; 4] = b"PLWE";
pub const FORMAT_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 64;
pub const FOOTER_SIZE: usize = 48;
pub const TILE_ENTRY_SIZE: usize = 24;
pub const DEFAULT_ALIGN: u32 = 64;
pub const DEFAULT_TILE_BYTES: u32 = 131_072; // 128 KiB

const FLAG_SAFETENSORS: u16 = 0x0001;
const FLAG_HAS_DELTA: u16 = 0x0002;
const FLAG_RAW_BLOB: u16 = 0x0004;

const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
const MAX_DIR_BYTES: usize = 128 * 1024 * 1024;
const MAX_META_BYTES: usize = 16 * 1024 * 1024;
const MAX_SEGMENTS: usize = 131_072;
const MAX_TILES: usize = 4_194_304;
const MAX_TILE_BYTES: usize = 16 * 1024 * 1024;
const MAX_SINGLE_MATRIX_BYTES: usize = 3 * 1024 * 1024 * 1024; // covers 1.09 GB+ untied Qwen-7B embed/lm_head
const MAX_NDIM: usize = 16;
const MAX_TENSOR_NAME: usize = 4096;
const IO_BUF_BYTES: usize = 256 * 1024;

// Dense plane codec tags.
const PLANE_RAW: u8 = 0;
const PLANE_CONST: u8 = 1;
const PLANE_PACK_PAL: u8 = 2;
const PLANE_HUFF8: u8 = 3;
const PLANE_TANS4F: u8 = 4;
const DENSE_FLAG_ZERO_STRIP: u8 = 0x80;

const HUFF_MAX_BITS: usize = 11;
const HUFF_LUT_SIZE: usize = 1 << HUFF_MAX_BITS;
const HUFF_LUT_MASK: usize = HUFF_LUT_SIZE - 1;

const TANS_LOG: u32 = 10;
const TANS_SIZE: usize = 1 << TANS_LOG;
const TANS_MASK: usize = TANS_SIZE - 1;
const TANS_STEP: usize = (TANS_SIZE >> 1) + (TANS_SIZE >> 3) + 3;

const TILE_FLAG_DELTA: u8 = 0x01;

// ---------------------------------------------------------------------------
// Public configuration & metadata types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TileCodec {
    Raw = 0,
    Const = 1,
    Pex3 = 2,
    Pex4 = 3,
    Exp3_8 = 4,
    Dense = 5,
    DeltaXor = 6,
    DeltaInt = 7,
    DeltaLaneSub = 8,
    Rex = 9,
}

impl TileCodec {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Const),
            2 => Ok(Self::Pex3),
            3 => Ok(Self::Pex4),
            4 => Ok(Self::Exp3_8),
            5 => Ok(Self::Dense),
            6 => Ok(Self::DeltaXor),
            7 => Ok(Self::DeltaInt),
            8 => Ok(Self::DeltaLaneSub),
            9 => Ok(Self::Rex),
            _ => Err(format!("unknown PLW tile codec tag {v}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageProfile {
    /// Store every tile uncompressed (raw baseline inside PLW container).
    Raw,
    /// Execution-first BF16 fixed-width 3-bit exponent palette + sparse escapes.
    ExecPex3 { sub_elems_log2: u8 },
    /// Execution-first BF16 fixed-width 4-bit exponent palette + sparse escapes.
    ExecPex4 { sub_elems_log2: u8 },
    /// Execution-first BF16 byte-aligned triple-exponent LUT + sparse escapes.
    ExecExp3_8 { sub_triples_log2: u8, indexed_esc: bool },
    /// Execution-first BF16 zero-copy warp-interleaved REX-4 (matches Metal `rex_core.py` byte-for-byte).
    ExecRex4 { prefer_512: bool },
    /// Execution-first BF16 zero-copy warp-interleaved REX-3 (matches Metal `rex_core.py` byte-for-byte).
    ExecRex3,
    /// Pick smallest execution-first BF16 codec (`Pex3`, `Pex4`, `Exp3_8`, `Const`, `Raw`).
    ExecAdaptive,
    /// High-density per-plane entropy storage (`RAW`/`CONST`/`PACK_PAL`/`HUFF8`/`TANS4F`).
    Dense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaMode {
    /// Pick smallest among `DeltaXor`, `DeltaInt`, `DeltaLaneSub`, and non-delta `Dense`/`Raw`.
    Auto,
    /// Bitwise XOR residual + dense plane coding.
    Xor,
    /// Element-wise wrapping integer subtraction + dense plane coding.
    IntSub,
    /// Rotated/split float lane wrapping subtraction + zero-strip + dense plane coding.
    LaneSub,
}

#[derive(Debug, Clone, Copy)]
pub struct EncodeOptions {
    pub profile: StorageProfile,
    pub align_bytes: u32,
    pub tile_bytes: u32,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            profile: StorageProfile::Dense,
            align_bytes: DEFAULT_ALIGN,
            tile_bytes: DEFAULT_TILE_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SegKind {
    Tensor = 0,
    Gap = 1,
    OpaqueTensor = 2,
}

impl SegKind {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Tensor),
            1 => Ok(Self::Gap),
            2 => Ok(Self::OpaqueTensor),
            _ => Err(format!("unknown PLW segment kind {v}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SegmentInfo {
    pub kind: SegKind,
    pub dtype: Option<DType>,
    pub dtype_str: String,
    pub name: String,
    pub shape: Vec<u64>,
    pub order_idx: u32,
    pub raw_offset: u64,
    pub raw_len: u64,
    pub tile_start: u32,
    pub tile_count: u32,
    pub tile_elems: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct TileEntry {
    pub offset: u64,
    pub stored_len: u32,
    pub codec: TileCodec,
    pub flags: u8,
    pub raw_crc32c: u32,
    pub stored_crc32c: u32,
}

#[derive(Debug, Clone)]
pub struct LivingHeader {
    pub version: u16,
    pub flags: u16,
    pub align_bytes: u32,
    pub default_tile_bytes: u32,
    pub orig_file_len: u64,
    pub orig_hdr_len: u64,
    pub hdr_stored_off: u64,
    pub hdr_stored_len: u64,
    pub hdr_codec: u8,
    pub hdr_raw_crc32c: u32,
    pub hdr_stored_crc32c: u32,
    pub orig_file_crc32c: u32,
    pub dir_off: u64,
    pub dir_len: u64,
    pub parent_file_len: u64,
    pub parent_file_crc32c: u32,
    pub metadata: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct CodecBreakdown {
    pub tile_counts: [u64; 10],
    pub raw_bytes: [u64; 10],
    pub stored_bytes: [u64; 10],
}

impl CodecBreakdown {
    fn record(&mut self, codec: TileCodec, raw: usize, stored: usize) {
        let i = codec as usize;
        self.tile_counts[i] += 1;
        self.raw_bytes[i] += raw as u64;
        self.stored_bytes[i] += stored as u64;
    }
}

#[derive(Debug, Clone)]
pub struct EncodeSummary {
    pub orig_bytes: u64,
    pub archive_bytes: u64,
    pub orig_crc32c: u32,
    pub tensor_count: usize,
    pub tile_count: usize,
    pub header_stored_bytes: u64,
    pub dir_bytes: u64,
    pub align_pad_bytes: u64,
    pub codecs: CodecBreakdown,
}

// ---------------------------------------------------------------------------
// Small integer helpers & dtype tagging
// ---------------------------------------------------------------------------

#[inline]
fn dtype_to_u8(dt: Option<DType>) -> u8 {
    match dt {
        None => 0,
        Some(DType::Bf16) => 1,
        Some(DType::Fp16) => 2,
        Some(DType::Fp32) => 3,
        Some(DType::Fp64) => 4,
    }
}

#[inline]
fn dtype_from_u8(v: u8) -> Result<Option<DType>, String> {
    match v {
        0 => Ok(None),
        1 => Ok(Some(DType::Bf16)),
        2 => Ok(Some(DType::Fp16)),
        3 => Ok(Some(DType::Fp32)),
        4 => Ok(Some(DType::Fp64)),
        _ => Err(format!("invalid PLW dtype tag {v}")),
    }
}

#[inline]
fn elem_size_opt(dt: Option<DType>) -> usize {
    dt.map(DType::elem_size).unwrap_or(1)
}

#[inline]
fn validate_options(opts: &EncodeOptions) -> Result<(), String> {
    if !opts.align_bytes.is_power_of_two() || !(16..=4096).contains(&opts.align_bytes) {
        return Err("align_bytes must be a power of two in 16..=4096".to_string());
    }
    if opts.tile_bytes < 64 || (opts.tile_bytes as usize) > MAX_TILE_BYTES || opts.tile_bytes % 8 != 0 {
        return Err("tile_bytes must be a multiple of 8 in 64..=16MiB".to_string());
    }
    Ok(())
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> Result<u64, String> {
    let rem = v & (align - 1);
    if rem == 0 {
        Ok(v)
    } else {
        v.checked_add(align - rem).ok_or_else(|| "alignment overflow".to_string())
    }
}

#[inline]
fn write_pad<W: Write>(w: &mut W, pos: &mut u64, align: u64, pad_total: &mut u64) -> Result<(), String> {
    let aligned = align_up_u64(*pos, align)?;
    let pad = (aligned - *pos) as usize;
    if pad > 0 {
        let zeros = [0u8; 64];
        let mut left = pad;
        while left > 0 {
            let take = left.min(zeros.len());
            w.write_all(&zeros[..take]).map_err(|e| e.to_string())?;
            left -= take;
        }
        *pos = aligned;
        *pad_total += pad as u64;
    }
    Ok(())
}

#[inline]
fn bf16_to_sm(u: u16) -> u8 {
    (((u & 0x8000) >> 8) | (u & 0x7F)) as u8
}

#[inline]
fn bf16_from_exp_sm(exp: u8, sm: u8) -> u16 {
    let sm16 = sm as u16;
    ((sm16 & 0x80) << 8) | ((exp as u16) << 7) | (sm16 & 0x7F)
}

#[inline]
fn varint_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn read_u8_at(b: &[u8], p: &mut usize) -> Result<u8, String> {
    let v = *b.get(*p).ok_or_else(|| "truncated PLW bytes".to_string())?;
    *p += 1;
    Ok(v)
}

fn read_u16_le(b: &[u8], p: &mut usize) -> Result<u16, String> {
    let end = p.checked_add(2).ok_or_else(|| "u16 overflow".to_string())?;
    let sl = b.get(*p..end).ok_or_else(|| "truncated u16".to_string())?;
    *p = end;
    Ok(u16::from_le_bytes([sl[0], sl[1]]))
}

fn read_u32_le(b: &[u8], p: &mut usize) -> Result<u32, String> {
    let end = p.checked_add(4).ok_or_else(|| "u32 overflow".to_string())?;
    let sl = b.get(*p..end).ok_or_else(|| "truncated u32".to_string())?;
    *p = end;
    Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

fn read_u64_le(b: &[u8], p: &mut usize) -> Result<u64, String> {
    let end = p.checked_add(8).ok_or_else(|| "u64 overflow".to_string())?;
    let sl = b.get(*p..end).ok_or_else(|| "truncated u64".to_string())?;
    *p = end;
    Ok(u64::from_le_bytes([
        sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7],
    ]))
}

fn read_exact_at<R: Read + Seek>(r: &mut R, off: u64, dst: &mut [u8]) -> Result<(), String> {
    r.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
    r.read_exact(dst).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Minimal strict JSON parser for safetensors header only (bounded RAM)
// ---------------------------------------------------------------------------

fn skip_ws(b: &[u8], p: &mut usize) {
    while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\r' | b'\n') {
        *p += 1;
    }
}

fn parse_json_string(b: &[u8], p: &mut usize) -> Result<String, String> {
    skip_ws(b, p);
    if b.get(*p) != Some(&b'"') {
        return Err("expected JSON string".to_string());
    }
    *p += 1;
    let mut out = Vec::new();
    while *p < b.len() {
        let ch = b[*p];
        *p += 1;
        if ch == b'"' {
            return String::from_utf8(out).map_err(|_| "invalid UTF-8 in JSON string".to_string());
        }
        if ch == b'\\' {
            let esc = *b.get(*p).ok_or_else(|| "truncated JSON escape".to_string())?;
            *p += 1;
            match esc {
                b'"' | b'\\' | b'/' => out.push(esc),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let end = p.checked_add(4).ok_or_else(|| "JSON unicode overflow".to_string())?;
                    let hex = std::str::from_utf8(b.get(*p..end).ok_or_else(|| "truncated JSON unicode".to_string())?)
                        .map_err(|_| "invalid JSON unicode hex".to_string())?;
                    *p = end;
                    let code = u16::from_str_radix(hex, 16).map_err(|_| "bad JSON unicode hex".to_string())?;
                    let c = if (0xD800..=0xDBFF).contains(&code) {
                        if b.get(*p..*p + 2) != Some(b"\\u") {
                            return Err("unpaired JSON high surrogate".to_string());
                        }
                        *p += 2;
                        let end2 = p.checked_add(4).ok_or_else(|| "JSON surrogate overflow".to_string())?;
                        let hex2 = std::str::from_utf8(b.get(*p..end2).ok_or_else(|| "truncated JSON surrogate".to_string())?)
                            .map_err(|_| "invalid JSON surrogate hex".to_string())?;
                        *p = end2;
                        let low = u16::from_str_radix(hex2, 16).map_err(|_| "bad JSON surrogate hex".to_string())?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err("invalid JSON low surrogate".to_string());
                        }
                        let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                        char::from_u32(cp).ok_or_else(|| "invalid JSON scalar".to_string())?
                    } else {
                        char::from_u32(code as u32).ok_or_else(|| "invalid JSON scalar".to_string())?
                    };
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
                }
                _ => return Err("unknown JSON escape".to_string()),
            }
        } else {
            out.push(ch);
        }
    }
    Err("unterminated JSON string".to_string())
}

fn parse_json_u64(b: &[u8], p: &mut usize) -> Result<u64, String> {
    skip_ws(b, p);
    let start = *p;
    let mut val = 0u64;
    while *p < b.len() && b[*p].is_ascii_digit() {
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add((b[*p] - b'0') as u64))
            .ok_or_else(|| "JSON integer overflow".to_string())?;
        *p += 1;
    }
    if *p > start {
        Ok(val)
    } else {
        Err("expected JSON integer".to_string())
    }
}

fn skip_json_value(b: &[u8], p: &mut usize, depth: usize) -> Result<(), String> {
    if depth > 32 {
        return Err("JSON nesting too deep".to_string());
    }
    skip_ws(b, p);
    let ch = *b.get(*p).ok_or_else(|| "truncated JSON value".to_string())?;
    match ch {
        b'"' => {
            let _ = parse_json_string(b, p)?;
            Ok(())
        }
        b'{' => {
            *p += 1;
            skip_ws(b, p);
            if b.get(*p) == Some(&b'}') {
                *p += 1;
                return Ok(());
            }
            loop {
                let _ = parse_json_string(b, p)?;
                skip_ws(b, p);
                if b.get(*p) != Some(&b':') {
                    return Err("expected ':' in JSON object".to_string());
                }
                *p += 1;
                skip_json_value(b, p, depth + 1)?;
                skip_ws(b, p);
                match b.get(*p) {
                    Some(b',') => *p += 1,
                    Some(b'}') => {
                        *p += 1;
                        return Ok(());
                    }
                    _ => return Err("malformed JSON object".to_string()),
                }
            }
        }
        b'[' => {
            *p += 1;
            skip_ws(b, p);
            if b.get(*p) == Some(&b']') {
                *p += 1;
                return Ok(());
            }
            loop {
                skip_json_value(b, p, depth + 1)?;
                skip_ws(b, p);
                match b.get(*p) {
                    Some(b',') => *p += 1,
                    Some(b']') => {
                        *p += 1;
                        return Ok(());
                    }
                    _ => return Err("malformed JSON array".to_string()),
                }
            }
        }
        b't' if b.get(*p..*p + 4) == Some(b"true") => {
            *p += 4;
            Ok(())
        }
        b'f' if b.get(*p..*p + 5) == Some(b"false") => {
            *p += 5;
            Ok(())
        }
        b'n' if b.get(*p..*p + 4) == Some(b"null") => {
            *p += 4;
            Ok(())
        }
        b'-' | b'0'..=b'9' => {
            *p += 1;
            while *p < b.len() && (b[*p].is_ascii_digit() || matches!(b[*p], b'.' | b'e' | b'E' | b'+' | b'-')) {
                *p += 1;
            }
            Ok(())
        }
        _ => Err("invalid JSON token".to_string()),
    }
}

#[derive(Debug, Clone)]
struct PlannedSeg {
    kind: SegKind,
    dtype: Option<DType>,
    dtype_str: String,
    name: String,
    shape: Vec<u64>,
    order_idx: u32,
    raw_offset: u64,
    raw_len: u64,
}

fn parse_safetensors_header(hdr_json: &[u8], data_off: u64, file_len: u64) -> Result<Vec<PlannedSeg>, String> {
    if data_off > file_len {
        return Err("safetensors header exceeds file length".to_string());
    }
    let data_len = file_len - data_off;
    let mut p = 0usize;
    skip_ws(hdr_json, &mut p);
    if hdr_json.get(p) != Some(&b'{') {
        return Err("safetensors header must be JSON object".to_string());
    }
    p += 1;
    skip_ws(hdr_json, &mut p);
    if hdr_json.get(p) == Some(&b'}') {
        return Err("safetensors header contains no tensors".to_string());
    }

    let mut tensors = Vec::new();
    let mut order_idx = 0u32;
    loop {
        let key = parse_json_string(hdr_json, &mut p)?;
        skip_ws(hdr_json, &mut p);
        if hdr_json.get(p) != Some(&b':') {
            return Err("expected ':' after safetensors key".to_string());
        }
        p += 1;
        if key == "__metadata__" {
            skip_json_value(hdr_json, &mut p, 0)?;
        } else {
            if key.len() > MAX_TENSOR_NAME {
                return Err("tensor name exceeds limit".to_string());
            }
            skip_ws(hdr_json, &mut p);
            if hdr_json.get(p) != Some(&b'{') {
                return Err("tensor descriptor must be JSON object".to_string());
            }
            p += 1;
            let mut dtype_s: Option<String> = None;
            let mut offsets: Option<(u64, u64)> = None;
            let mut shape: Vec<u64> = Vec::new();
            skip_ws(hdr_json, &mut p);
            if hdr_json.get(p) != Some(&b'}') {
                loop {
                    let fk = parse_json_string(hdr_json, &mut p)?;
                    skip_ws(hdr_json, &mut p);
                    if hdr_json.get(p) != Some(&b':') {
                        return Err("expected ':' in tensor descriptor".to_string());
                    }
                    p += 1;
                    match fk.as_str() {
                        "dtype" => dtype_s = Some(parse_json_string(hdr_json, &mut p)?),
                        "shape" => {
                            skip_ws(hdr_json, &mut p);
                            if hdr_json.get(p) != Some(&b'[') {
                                return Err("tensor shape must be array".to_string());
                            }
                            p += 1;
                            skip_ws(hdr_json, &mut p);
                            if hdr_json.get(p) != Some(&b']') {
                                loop {
                                    if shape.len() >= MAX_NDIM {
                                        return Err("tensor ndim exceeds limit".to_string());
                                    }
                                    shape.push(parse_json_u64(hdr_json, &mut p)?);
                                    skip_ws(hdr_json, &mut p);
                                    match hdr_json.get(p) {
                                        Some(b',') => p += 1,
                                        Some(b']') => {
                                            p += 1;
                                            break;
                                        }
                                        _ => return Err("malformed tensor shape".to_string()),
                                    }
                                }
                            } else {
                                p += 1;
                            }
                        }
                        "data_offsets" => {
                            skip_ws(hdr_json, &mut p);
                            if hdr_json.get(p) != Some(&b'[') {
                                return Err("data_offsets must be array".to_string());
                            }
                            p += 1;
                            let s = parse_json_u64(hdr_json, &mut p)?;
                            skip_ws(hdr_json, &mut p);
                            if hdr_json.get(p) != Some(&b',') {
                                return Err("expected ',' in data_offsets".to_string());
                            }
                            p += 1;
                            let e = parse_json_u64(hdr_json, &mut p)?;
                            skip_ws(hdr_json, &mut p);
                            if hdr_json.get(p) != Some(&b']') {
                                return Err("expected ']' in data_offsets".to_string());
                            }
                            p += 1;
                            offsets = Some((s, e));
                        }
                        _ => skip_json_value(hdr_json, &mut p, 1)?,
                    }
                    skip_ws(hdr_json, &mut p);
                    match hdr_json.get(p) {
                        Some(b',') => p += 1,
                        Some(b'}') => {
                            p += 1;
                            break;
                        }
                        _ => return Err("malformed tensor descriptor".to_string()),
                    }
                }
            } else {
                p += 1;
            }
            let (s, e) = offsets.ok_or_else(|| "missing data_offsets".to_string())?;
            let ds = dtype_s.ok_or_else(|| "missing dtype".to_string())?;
            if s > e || e > data_len || ds.len() > 255 || tensors.len() >= MAX_SEGMENTS {
                return Err("invalid tensor offsets or count".to_string());
            }
            let dtype = match ds.as_str() {
                "BF16" => Some(DType::Bf16),
                "F16" => Some(DType::Fp16),
                "F32" => Some(DType::Fp32),
                "F64" => Some(DType::Fp64),
                _ => None,
            };
            if let Some(dt) = dtype {
                if (e - s) % (dt.elem_size() as u64) != 0 {
                    return Err("tensor byte length misaligned with dtype".to_string());
                }
            }
            let kind = if dtype.is_some() { SegKind::Tensor } else { SegKind::OpaqueTensor };
            tensors.push(PlannedSeg {
                kind,
                dtype,
                dtype_str: ds,
                name: key,
                shape,
                order_idx,
                raw_offset: data_off + s,
                raw_len: e - s,
            });
            order_idx += 1;
        }
        skip_ws(hdr_json, &mut p);
        match hdr_json.get(p) {
            Some(b',') => p += 1,
            Some(b'}') => {
                p += 1;
                break;
            }
            _ => return Err("malformed safetensors header object".to_string()),
        }
    }
    skip_ws(hdr_json, &mut p);
    if p != hdr_json.len() || tensors.is_empty() {
        return Err("trailing bytes or empty safetensors header".to_string());
    }

    tensors.sort_by_key(|t| (t.raw_offset, t.raw_len));
    let mut segs = Vec::with_capacity(tensors.len() * 2 + 1);
    let mut cursor = data_off;
    for t in tensors {
        if t.raw_offset < cursor {
            return Err("overlapping safetensors tensor spans".to_string());
        }
        if t.raw_offset > cursor {
            segs.push(PlannedSeg {
                kind: SegKind::Gap,
                dtype: None,
                dtype_str: String::new(),
                name: String::new(),
                shape: Vec::new(),
                order_idx: u32::MAX,
                raw_offset: cursor,
                raw_len: t.raw_offset - cursor,
            });
        }
        cursor = t.raw_offset + t.raw_len;
        segs.push(t);
    }
    if cursor < file_len {
        segs.push(PlannedSeg {
            kind: SegKind::Gap,
            dtype: None,
            dtype_str: String::new(),
            name: String::new(),
            shape: Vec::new(),
            order_idx: u32::MAX,
            raw_offset: cursor,
            raw_len: file_len - cursor,
        });
    }
    if segs.len() > MAX_SEGMENTS {
        return Err("segment count exceeds limit".to_string());
    }
    Ok(segs)
}

// ---------------------------------------------------------------------------
// Reusable bounded scratch & entropy plane codecs (RAW/CONST/PACK_PAL/HUFF8/TANS4F)
// ---------------------------------------------------------------------------

struct CodecScratch {
    p: [Vec<u8>; 8],
    zmask: Vec<u8>,
    tmp: Vec<u8>,
    body: Vec<u8>,
    hlanes: [Vec<u8>; 8],
    tlane: [Vec<u8>; 4],
    t_state: [u16; TANS_SIZE],
    t_enc: [(i32, u32); 256],
    cand: Vec<u8>,
    cand2: Vec<u8>,
    alt: Vec<u8>,
    alt2: Vec<u8>,
}

impl CodecScratch {
    fn new() -> Self {
        Self {
            p: std::array::from_fn(|_| Vec::new()),
            zmask: Vec::new(),
            tmp: Vec::new(),
            body: Vec::new(),
            hlanes: std::array::from_fn(|_| Vec::new()),
            tlane: std::array::from_fn(|_| Vec::new()),
            t_state: [0u16; TANS_SIZE],
            t_enc: [(0, 0); 256],
            cand: Vec::new(),
            cand2: Vec::new(),
            alt: Vec::new(),
            alt2: Vec::new(),
        }
    }
}

#[inline]
fn reverse_bits(mut code: u32, len: u8) -> u16 {
    let mut r = 0u32;
    for _ in 0..len {
        r = (r << 1) | (code & 1);
        code >>= 1;
    }
    r as u16
}

fn histogram_256(plane: &[u8]) -> ([u32; 256], usize, [u8; 5]) {
    let mut f0 = [0u32; 256];
    let mut f1 = [0u32; 256];
    let mut f2 = [0u32; 256];
    let mut f3 = [0u32; 256];
    let mut chunks = plane.chunks_exact(4);
    for c in &mut chunks {
        f0[c[0] as usize] += 1;
        f1[c[1] as usize] += 1;
        f2[c[2] as usize] += 1;
        f3[c[3] as usize] += 1;
    }
    for &b in chunks.remainder() {
        f0[b as usize] += 1;
    }
    let mut freq = [0u32; 256];
    let mut uniq_syms = [0u8; 5];
    let mut nuniq = 0usize;
    for s in 0..256 {
        let v = f0[s] + f1[s] + f2[s] + f3[s];
        freq[s] = v;
        if v > 0 {
            if nuniq < 5 {
                uniq_syms[nuniq] = s as u8;
            }
            nuniq += 1;
        }
    }
    (freq, nuniq, uniq_syms)
}

fn encode_pack_pal(plane: &[u8], uniq: &[u8], out: &mut Vec<u8>) -> bool {
    let n = plane.len();
    let k = uniq.len();
    if n < 64 || (k != 2 && !(3..=4).contains(&k)) {
        return false;
    }
    let bits: u8 = if k == 2 { 1 } else { 2 };
    let per_byte = 8 / (bits as usize);
    let packed_len = n.div_ceil(per_byte);
    let body_len = 2 + k + packed_len;
    if body_len + varint_len(body_len as u64) + 1 >= n {
        return false;
    }
    let mut lut = [0u8; 256];
    for (i, &s) in uniq.iter().enumerate() {
        lut[s as usize] = i as u8;
    }
    out.clear();
    out.push(PLANE_PACK_PAL);
    write_varint(out, body_len as u64);
    out.push(bits);
    out.push(k as u8);
    out.extend_from_slice(uniq);
    let shift = bits as usize;
    let mut i = 0usize;
    while i < n {
        let mut b = 0u8;
        let end = (i + per_byte).min(n);
        for (j, &x) in plane[i..end].iter().enumerate() {
            b |= lut[x as usize] << (j * shift);
        }
        out.push(b);
        i = end;
    }
    true
}

fn decode_pack_pal(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if src.len() < 2 {
        return Err("truncated pack_pal header".to_string());
    }
    let bits = src[0];
    let k = src[1] as usize;
    if !((bits == 1 && k == 2) || (bits == 2 && (3..=4).contains(&k))) {
        return Err("invalid pack_pal parameters".to_string());
    }
    let pal_end = 2 + k;
    let pal_sl = src.get(2..pal_end).ok_or_else(|| "truncated pack_pal palette".to_string())?;
    let mut pal = [0u8; 4];
    pal[..k].copy_from_slice(pal_sl);
    let per_byte = 8 / (bits as usize);
    let need = expected_len.div_ceil(per_byte);
    let body = src.get(pal_end..).ok_or_else(|| "truncated pack_pal body".to_string())?;
    if body.len() != need {
        return Err("pack_pal length mismatch".to_string());
    }
    dst.resize(expected_len, 0);
    let mask = (1u8 << bits) - 1;
    let mut out_i = 0usize;
    for (bi, &b) in body.iter().enumerate() {
        let take = per_byte.min(expected_len - out_i);
        for j in 0..take {
            let idx = ((b >> (j * bits as usize)) & mask) as usize;
            if idx >= k {
                return Err("pack_pal symbol index out of range".to_string());
            }
            dst[out_i + j] = pal[idx];
        }
        if bi + 1 == body.len() && take < per_byte && (b >> (take * bits as usize)) != 0 {
            return Err("nonzero pack_pal tail padding bits".to_string());
        }
        out_i += take;
    }
    Ok(())
}

fn build_huff_lengths(freq: &[u32; 256]) -> Option<[u8; 256]> {
    let total: u64 = freq.iter().map(|&f| f as u64).sum();
    let active_cnt = freq.iter().filter(|&&f| f > 0).count();
    if total == 0 || active_cnt < 2 {
        return None;
    }
    #[derive(Clone, Copy)]
    struct Node {
        left: i16,
        right: i16,
        sym: u8,
    }
    let floors = [0u64, (total / 1024).max(1), (total / 512).max(1), (total / 256).max(1), (total / 128).max(1)];
    for &min_f in &floors {
        let mut nodes = Vec::with_capacity(active_cnt * 2);
        let mut heap = BinaryHeap::with_capacity(active_cnt);
        for (s, &f) in freq.iter().enumerate() {
            if f > 0 {
                let id = nodes.len() as u16;
                nodes.push(Node { left: -1, right: -1, sym: s as u8 });
                heap.push(std::cmp::Reverse(((f as u64).max(min_f), id)));
            }
        }
        while heap.len() > 1 {
            let std::cmp::Reverse((w1, i1)) = heap.pop()?;
            let std::cmp::Reverse((w2, i2)) = heap.pop()?;
            let id = nodes.len() as u16;
            nodes.push(Node { left: i1 as i16, right: i2 as i16, sym: 0 });
            heap.push(std::cmp::Reverse((w1 + w2, id)));
        }
        let root = heap.pop()?.0 .1;
        let mut lens = [0u8; 256];
        let mut stack = Vec::with_capacity(active_cnt * 2);
        stack.push((root as usize, 0u8));
        let mut max_d = 0u8;
        while let Some((ni, d)) = stack.pop() {
            let nd = nodes[ni];
            if nd.left < 0 {
                let dl = d.max(1);
                lens[nd.sym as usize] = dl;
                max_d = max_d.max(dl);
            } else {
                stack.push((nd.left as usize, d + 1));
                stack.push((nd.right as usize, d + 1));
            }
        }
        if (max_d as usize) <= HUFF_MAX_BITS {
            return Some(lens);
        }
    }
    None
}

fn encode_huff8(plane: &[u8], freq: &[u32; 256], sc: &mut CodecScratch, out: &mut Vec<u8>) -> bool {
    let n = plane.len();
    if n < 512 {
        return false;
    }
    let Some(lens) = build_huff_lengths(freq) else {
        return false;
    };
    let mut bl_count = [0u32; HUFF_MAX_BITS + 1];
    let mut syms = [(0u8, 0u8); 256];
    let mut nsyms = 0usize;
    for s in 0..256 {
        let l = lens[s];
        if l > 0 {
            bl_count[l as usize] += 1;
            syms[nsyms] = (s as u8, l);
            nsyms += 1;
        }
    }
    let mut next_code = [0u32; HUFF_MAX_BITS + 1];
    let mut code = 0u32;
    for b in 1..=HUFF_MAX_BITS {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    let mut enc_tab = [0u32; 256];
    for s in 0..256 {
        let l = lens[s];
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            enc_tab[s] = ((l as u32) << 16) | (reverse_bits(c, l) as u32);
        }
    }

    let lane_len = n / 8;
    let lane_cap = (lane_len * HUFF_MAX_BITS).div_ceil(8) + 8;
    for l in &mut sc.hlanes {
        l.clear();
        l.resize(lane_cap, 0);
    }
    let mut acc = [0u64; 8];
    let mut nb = [0u32; 8];
    let mut pos = [0usize; 8];
    for c8 in plane[..lane_len * 8].chunks_exact(8) {
        for k in 0..8 {
            let e = enc_tab[c8[k] as usize];
            acc[k] |= ((e & 0xFFFF) as u64) << nb[k];
            nb[k] += e >> 16;
            if nb[k] >= 32 {
                let p = pos[k];
                sc.hlanes[k][p..p + 4].copy_from_slice(&(acc[k] as u32).to_le_bytes());
                acc[k] >>= 32;
                nb[k] -= 32;
                pos[k] = p + 4;
            }
        }
    }
    for k in 0..8 {
        let mut p = pos[k];
        while nb[k] > 0 {
            sc.hlanes[k][p] = acc[k] as u8;
            p += 1;
            acc[k] >>= 8;
            nb[k] = nb[k].saturating_sub(8);
        }
        sc.hlanes[k].truncate(p);
    }

    let tail = &plane[lane_len * 8..];
    let body_len = 1
        + nsyms * 2
        + sc.hlanes.iter().map(|l| varint_len(l.len() as u64) + l.len()).sum::<usize>()
        + tail.len();
    if body_len + varint_len(body_len as u64) + 1 >= n {
        return false;
    }
    out.clear();
    out.push(PLANE_HUFF8);
    write_varint(out, body_len as u64);
    out.push((nsyms - 1) as u8);
    for &(sym, l) in &syms[..nsyms] {
        out.push(sym);
        out.push(l);
    }
    for l in &sc.hlanes {
        write_varint(out, l.len() as u64);
    }
    for l in &sc.hlanes {
        out.extend_from_slice(l);
    }
    out.extend_from_slice(tail);
    true
}

fn decode_huff8(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if expected_len < 512 {
        return Err("huff8 expected_len too small".to_string());
    }
    let mut pos = 0usize;
    let nsyms = (read_u8_at(src, &mut pos)? as usize) + 1;
    if nsyms < 2 {
        return Err("invalid huff8 nsyms".to_string());
    }
    let mut bl_count = [0u32; HUFF_MAX_BITS + 1];
    let mut syms = [(0u8, 0u8); 256];
    let mut seen = [false; 256];
    for slot in &mut syms[..nsyms] {
        let sym = read_u8_at(src, &mut pos)?;
        let l = read_u8_at(src, &mut pos)?;
        if seen[sym as usize] || l == 0 || (l as usize) > HUFF_MAX_BITS {
            return Err("invalid huff8 table entry".to_string());
        }
        seen[sym as usize] = true;
        bl_count[l as usize] += 1;
        *slot = (sym, l);
    }
    let mut kraft = 0u32;
    for b in 1..=HUFF_MAX_BITS {
        kraft += bl_count[b] << (HUFF_MAX_BITS - b);
    }
    if kraft != HUFF_LUT_SIZE as u32 {
        return Err("invalid huff8 Kraft sum".to_string());
    }
    let mut next_code = [0u32; HUFF_MAX_BITS + 1];
    let mut code = 0u32;
    for b in 1..=HUFF_MAX_BITS {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    let mut lut = [0u16; HUFF_LUT_SIZE];
    for &(sym, l) in &syms[..nsyms] {
        let c = next_code[l as usize];
        next_code[l as usize] += 1;
        let rev = reverse_bits(c, l) as usize;
        let entry = ((l as u16) << 8) | (sym as u16);
        let step = 1usize << l;
        let mut idx = rev;
        while idx < HUFF_LUT_SIZE {
            lut[idx] = entry;
            idx += step;
        }
    }

    let mut lens = [0usize; 8];
    let mut total_bytes = 0usize;
    for lslot in &mut lens {
        let l = usize::try_from(read_varint(src, &mut pos)?).map_err(|_| "huff8 len overflow".to_string())?;
        total_bytes = total_bytes.checked_add(l).ok_or_else(|| "huff8 stream overflow".to_string())?;
        *lslot = l;
    }
    let lane_len = expected_len / 8;
    let rem = expected_len - lane_len * 8;
    let data_end = pos.checked_add(total_bytes).ok_or_else(|| "huff8 data overflow".to_string())?;
    let rem_end = data_end.checked_add(rem).ok_or_else(|| "huff8 tail overflow".to_string())?;
    if rem_end != src.len() {
        return Err("huff8 stream length mismatch".to_string());
    }
    let mut sls: [&[u8]; 8] = [&[]; 8];
    let mut cur = pos;
    for k in 0..8 {
        sls[k] = &src[cur..cur + lens[k]];
        cur += lens[k];
    }
    let tail = &src[data_end..rem_end];

    let (mut r0, mut r1, mut r2, mut r3) = ((0u64, 0u32, 0usize), (0u64, 0u32, 0usize), (0u64, 0u32, 0usize), (0u64, 0u32, 0usize));
    let (mut r4, mut r5, mut r6, mut r7) = ((0u64, 0u32, 0usize), (0u64, 0u32, 0usize), (0u64, 0u32, 0usize), (0u64, 0u32, 0usize));
    let (sl0, sl1, sl2, sl3) = (sls[0], sls[1], sls[2], sls[3]);
    let (sl4, sl5, sl6, sl7) = (sls[4], sls[5], sls[6], sls[7]);
    dst.resize(expected_len, 0);

    #[inline(always)]
    fn refill_fast(r: &mut (u64, u32, usize), sl: &[u8]) {
        if r.1 <= 55 {
            let take = ((63 - r.1) >> 3) as usize;
            let w = u64::from_le_bytes(sl[r.2..r.2 + 8].try_into().unwrap());
            let keep = (1u64 << r.1) - 1;
            r.0 = (r.0 & keep) | (w << r.1);
            r.2 += take;
            r.1 += (take as u32) * 8;
        }
    }
    #[inline(always)]
    fn step_safe(r: &mut (u64, u32, usize), sl: &[u8], lut: &[u16; HUFF_LUT_SIZE]) -> Result<u8, String> {
        while r.1 <= 55 && r.2 < sl.len() {
            let keep = (1u64 << r.1) - 1;
            r.0 = (r.0 & keep) | ((sl[r.2] as u64) << r.1);
            r.2 += 1;
            r.1 += 8;
        }
        let e = lut[(r.0 as usize) & HUFF_LUT_MASK];
        let nb = (e >> 8) as u32;
        if r.1 < nb {
            return Err("huff8 bit underrun".to_string());
        }
        r.0 >>= nb;
        r.1 -= nb;
        Ok(e as u8)
    }

    let mut i = 0usize;
    while i + 4 <= lane_len {
        let min_rem = (sl0.len() - r0.2)
            .min(sl1.len() - r1.2)
            .min(sl2.len() - r2.2)
            .min(sl3.len() - r3.2)
            .min(sl4.len() - r4.2)
            .min(sl5.len() - r5.2)
            .min(sl6.len() - r6.2)
            .min(sl7.len() - r7.2);
        if min_rem < 16 {
            break;
        }
        let batch = ((lane_len - i) / 4).min((min_rem - 8) / 8).max(1);
        for out32 in dst[i * 8..(i + batch * 4) * 8].chunks_exact_mut(32) {
            refill_fast(&mut r0, sl0);
            refill_fast(&mut r1, sl1);
            refill_fast(&mut r2, sl2);
            refill_fast(&mut r3, sl3);
            refill_fast(&mut r4, sl4);
            refill_fast(&mut r5, sl5);
            refill_fast(&mut r6, sl6);
            refill_fast(&mut r7, sl7);
            for q in 0..4 {
                let (e0, e1) = (lut[(r0.0 as usize) & HUFF_LUT_MASK], lut[(r1.0 as usize) & HUFF_LUT_MASK]);
                let (e2, e3) = (lut[(r2.0 as usize) & HUFF_LUT_MASK], lut[(r3.0 as usize) & HUFF_LUT_MASK]);
                let (e4, e5) = (lut[(r4.0 as usize) & HUFF_LUT_MASK], lut[(r5.0 as usize) & HUFF_LUT_MASK]);
                let (e6, e7) = (lut[(r6.0 as usize) & HUFF_LUT_MASK], lut[(r7.0 as usize) & HUFF_LUT_MASK]);
                let (n0, n1, n2, n3) = ((e0 >> 8) as u32, (e1 >> 8) as u32, (e2 >> 8) as u32, (e3 >> 8) as u32);
                let (n4, n5, n6, n7) = ((e4 >> 8) as u32, (e5 >> 8) as u32, (e6 >> 8) as u32, (e7 >> 8) as u32);
                r0.0 >>= n0; r0.1 -= n0;
                r1.0 >>= n1; r1.1 -= n1;
                r2.0 >>= n2; r2.1 -= n2;
                r3.0 >>= n3; r3.1 -= n3;
                r4.0 >>= n4; r4.1 -= n4;
                r5.0 >>= n5; r5.1 -= n5;
                r6.0 >>= n6; r6.1 -= n6;
                r7.0 >>= n7; r7.1 -= n7;
                let w = ((e0 & 0xFF) as u64)
                    | (((e1 & 0xFF) as u64) << 8)
                    | (((e2 & 0xFF) as u64) << 16)
                    | (((e3 & 0xFF) as u64) << 24)
                    | (((e4 & 0xFF) as u64) << 32)
                    | (((e5 & 0xFF) as u64) << 40)
                    | (((e6 & 0xFF) as u64) << 48)
                    | (((e7 & 0xFF) as u64) << 56);
                out32[q * 8..q * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }
        }
        i += batch * 4;
    }
    while i < lane_len {
        let o = i * 8;
        dst[o] = step_safe(&mut r0, sl0, &lut)?;
        dst[o + 1] = step_safe(&mut r1, sl1, &lut)?;
        dst[o + 2] = step_safe(&mut r2, sl2, &lut)?;
        dst[o + 3] = step_safe(&mut r3, sl3, &lut)?;
        dst[o + 4] = step_safe(&mut r4, sl4, &lut)?;
        dst[o + 5] = step_safe(&mut r5, sl5, &lut)?;
        dst[o + 6] = step_safe(&mut r6, sl6, &lut)?;
        dst[o + 7] = step_safe(&mut r7, sl7, &lut)?;
        i += 1;
    }
    for (r, sl) in [(&r0, sl0), (&r1, sl1), (&r2, sl2), (&r3, sl3), (&r4, sl4), (&r5, sl5), (&r6, sl6), (&r7, sl7)] {
        if r.2 != sl.len() || r.1 >= 8 {
            return Err("huff8 trailing bytes".to_string());
        }
        if r.1 > 0 && (r.0 & ((1u64 << r.1) - 1)) != 0 {
            return Err("huff8 nonzero pad bits".to_string());
        }
    }
    if rem > 0 {
        dst[lane_len * 8..].copy_from_slice(tail);
    }
    Ok(())
}

fn normalize_freqs_10(raw_freq: &[u32; 256], total: usize) -> Option<[u16; 256]> {
    if total == 0 {
        return None;
    }
    let mut norm = [0u16; 256];
    let mut sum = 0u32;
    let mut max_sym = 0usize;
    let mut max_raw = 0u32;
    let mut uniq = 0usize;
    for s in 0..256 {
        let f = raw_freq[s];
        if f == 0 {
            continue;
        }
        uniq += 1;
        if f > max_raw {
            max_raw = f;
            max_sym = s;
        }
        let scaled = (((f as u64) * (TANS_SIZE as u64) + (total as u64 / 2)) / (total as u64))
            .max(1)
            .min(TANS_SIZE as u64 - 1) as u16;
        norm[s] = scaled;
        sum += scaled as u32;
    }
    if uniq < 2 {
        return None;
    }
    if sum < TANS_SIZE as u32 {
        norm[max_sym] += (TANS_SIZE as u32 - sum) as u16;
    } else if sum > TANS_SIZE as u32 {
        let mut excess = sum - TANS_SIZE as u32;
        let take = excess.min((norm[max_sym] - 1) as u32);
        norm[max_sym] -= take as u16;
        excess -= take;
        for f in &mut norm {
            if excess == 0 {
                break;
            }
            if *f > 1 {
                let t = excess.min((*f - 1) as u32);
                *f -= t as u16;
                excess -= t;
            }
        }
        if excess > 0 {
            return None;
        }
    }
    Some(norm)
}

fn encode_tans4f(plane: &[u8], freq: &[u32; 256], sc: &mut CodecScratch, out: &mut Vec<u8>) -> bool {
    let n = plane.len();
    if n < 512 {
        return false;
    }
    let Some(norm) = normalize_freqs_10(freq, n) else {
        return false;
    };
    let mut spread = [0u8; TANS_SIZE];
    let mut syms = [(0u8, 0u16); 256];
    let mut nsyms = 0usize;
    let mut slot = 0usize;
    let mut cum = 0u16;
    let mut next_occ = [0u16; 256];
    for s in 0..256 {
        let f = norm[s];
        if f == 0 {
            continue;
        }
        let max_bits = TANS_LOG - (31 - (f as u32).leading_zeros());
        let threshold = (f as u32) << max_bits;
        sc.t_enc[s] = (cum as i32 - f as i32, (max_bits << 16) - threshold);
        next_occ[s] = cum;
        for _ in 0..f {
            spread[slot] = s as u8;
            slot = (slot + TANS_STEP) & TANS_MASK;
        }
        cum += f;
        syms[nsyms] = (s as u8, f);
        nsyms += 1;
    }
    for (st, &sym) in spread.iter().enumerate() {
        let idx = next_occ[sym as usize] as usize;
        next_occ[sym as usize] += 1;
        sc.t_state[idx] = (TANS_SIZE + st) as u16;
    }

    let lane_len = n / 4;
    let rem = n - lane_len * 4;
    for l in &mut sc.tlane {
        l.clear();
        l.reserve(lane_len + 16);
    }
    let mut st = [TANS_SIZE as u32; 4];
    let mut acc = [0u64; 4];
    let mut nb_acc = [0u32; 4];
    for c4 in plane[..lane_len * 4].chunks_exact(4).rev() {
        for k in 0..4 {
            let (cum_m_f, delta_nb) = sc.t_enc[c4[k] as usize];
            let nb = (st[k] + delta_nb) >> 16;
            let mask = (1u32 << nb) - 1;
            acc[k] |= ((st[k] & mask) as u64) << nb_acc[k];
            nb_acc[k] += nb;
            let idx = ((st[k] >> nb) as i32 + cum_m_f) as usize;
            st[k] = sc.t_state[idx] as u32;
            if nb_acc[k] >= 32 {
                sc.tlane[k].extend_from_slice(&(acc[k] as u32).to_le_bytes());
                acc[k] >>= 32;
                nb_acc[k] -= 32;
            }
        }
    }
    let mut rem_bits = [8u8; 4];
    for k in 0..4 {
        while nb_acc[k] >= 8 {
            sc.tlane[k].push(acc[k] as u8);
            acc[k] >>= 8;
            nb_acc[k] -= 8;
        }
        if nb_acc[k] > 0 {
            sc.tlane[k].push(acc[k] as u8);
            rem_bits[k] = nb_acc[k] as u8;
        }
        sc.tlane[k].reverse();
    }

    sc.body.clear();
    sc.body.push((nsyms - 1) as u8);
    for &(sym, f) in &syms[..nsyms] {
        sc.body.push(sym);
        write_varint(&mut sc.body, f as u64);
    }
    for &s in &st {
        sc.body.extend_from_slice(&((s - TANS_SIZE as u32) as u16).to_le_bytes());
    }
    sc.body.extend_from_slice(&rem_bits);
    for l in &sc.tlane {
        write_varint(&mut sc.body, l.len() as u64);
    }
    for l in &sc.tlane {
        sc.body.extend_from_slice(l);
    }
    sc.body.extend_from_slice(&plane[lane_len * 4..]);
    let _ = rem;
    if sc.body.len() + varint_len(sc.body.len() as u64) + 1 >= n {
        return false;
    }
    out.clear();
    out.push(PLANE_TANS4F);
    write_varint(out, sc.body.len() as u64);
    out.extend_from_slice(&sc.body);
    true
}

fn decode_tans4f(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if expected_len < 512 {
        return Err("tans4f expected_len too small".to_string());
    }
    let mut pos = 0usize;
    let nsyms = (read_u8_at(src, &mut pos)? as usize) + 1;
    if nsyms < 2 {
        return Err("invalid tans4f nsyms".to_string());
    }
    let mut spread = [0u8; TANS_SIZE];
    let mut norm = [0u16; 256];
    let mut seen = [false; 256];
    let mut slot = 0usize;
    let mut total_f = 0u32;
    for _ in 0..nsyms {
        let sym = read_u8_at(src, &mut pos)?;
        if seen[sym as usize] {
            return Err("duplicate tans4f symbol".to_string());
        }
        seen[sym as usize] = true;
        let f = u32::try_from(read_varint(src, &mut pos)?).map_err(|_| "invalid tans4f freq".to_string())?;
        if f == 0 || total_f + f > TANS_SIZE as u32 {
            return Err("invalid tans4f freq sum".to_string());
        }
        norm[sym as usize] = f as u16;
        for _ in 0..f {
            spread[slot] = sym;
            slot = (slot + TANS_STEP) & TANS_MASK;
        }
        total_f += f;
    }
    if total_f as usize != TANS_SIZE {
        return Err("tans4f freq sum != 1024".to_string());
    }
    let mut lut = [0u32; TANS_SIZE];
    let mut next_x = norm;
    for (st, &sym) in spread.iter().enumerate() {
        let x = next_x[sym as usize] as u32;
        next_x[sym as usize] += 1;
        let nb = TANS_LOG - (31 - x.leading_zeros());
        let base = (x << nb) - TANS_SIZE as u32;
        lut[st] = (base << 16) | (nb << 8) | (sym as u32);
    }

    let mut st = [0usize; 4];
    for s in &mut st {
        let v = read_u16_le(src, &mut pos)? as usize;
        if v >= TANS_SIZE {
            return Err("invalid tans4f init state".to_string());
        }
        *s = v;
    }
    let mut rem_bits = [0u8; 4];
    for r in &mut rem_bits {
        let v = read_u8_at(src, &mut pos)?;
        if v == 0 || v > 8 {
            return Err("invalid tans4f rem_bits".to_string());
        }
        *r = v;
    }
    let mut lens = [0usize; 4];
    let mut total_bytes = 0usize;
    for lslot in &mut lens {
        let l = usize::try_from(read_varint(src, &mut pos)?).map_err(|_| "tans4f len overflow".to_string())?;
        total_bytes = total_bytes.checked_add(l).ok_or_else(|| "tans4f stream overflow".to_string())?;
        *lslot = l;
    }
    let lane_len = expected_len / 4;
    let rem = expected_len - lane_len * 4;
    let data_end = pos.checked_add(total_bytes).ok_or_else(|| "tans4f data overflow".to_string())?;
    let rem_end = data_end.checked_add(rem).ok_or_else(|| "tans4f tail overflow".to_string())?;
    if rem_end != src.len() {
        return Err("tans4f stream length mismatch".to_string());
    }
    let mut sls: [&[u8]; 4] = [&[]; 4];
    let mut cur = pos;
    for k in 0..4 {
        sls[k] = &src[cur..cur + lens[k]];
        cur += lens[k];
    }
    let tail = &src[data_end..rem_end];

    let init_r = |sl: &[u8], rb: u8| -> (u64, u32, usize) {
        if sl.is_empty() { (0, 0, 0) } else { (sl[0] as u64, rb as u32, 1) }
    };
    let (mut r0, mut r1, mut r2, mut r3) = (
        init_r(sls[0], rem_bits[0]),
        init_r(sls[1], rem_bits[1]),
        init_r(sls[2], rem_bits[2]),
        init_r(sls[3], rem_bits[3]),
    );
    let (mut s0, mut s1, mut s2, mut s3) = (st[0], st[1], st[2], st[3]);
    let (sl0, sl1, sl2, sl3) = (sls[0], sls[1], sls[2], sls[3]);
    dst.resize(expected_len, 0);

    #[inline(always)]
    fn refill_be_fast(r: &mut (u64, u32, usize), sl: &[u8]) {
        if r.1 <= 55 {
            let take = ((63 - r.1) >> 3) as usize;
            let w = u64::from_be_bytes(sl[r.2..r.2 + 8].try_into().unwrap());
            r.0 = (r.0 << (take * 8)) | (w >> ((8 - take) * 8));
            r.2 += take;
            r.1 += (take as u32) * 8;
        }
    }
    #[inline(always)]
    fn read_be_fast(r: &mut (u64, u32, usize), nb: u32) -> usize {
        r.1 -= nb;
        ((r.0 >> r.1) & ((1u64 << nb) - 1)) as usize
    }
    #[inline(always)]
    fn step_be_safe(r: &mut (u64, u32, usize), sl: &[u8], st: &mut usize, lut: &[u32; TANS_SIZE]) -> Result<u8, String> {
        while r.1 <= 56 && r.2 < sl.len() {
            r.0 = (r.0 << 8) | (sl[r.2] as u64);
            r.2 += 1;
            r.1 += 8;
        }
        let e = lut[*st];
        let nb = (e >> 8) & 15;
        if r.1 < nb {
            return Err("tans4f bit underrun".to_string());
        }
        r.1 -= nb;
        let val = if nb == 0 { 0 } else { ((r.0 >> r.1) & ((1u64 << nb) - 1)) as usize };
        *st = (e >> 16) as usize + val;
        Ok(e as u8)
    }

    let mut i = 0usize;
    while i + 4 <= lane_len {
        let min_rem = (sl0.len() - r0.2)
            .min(sl1.len() - r1.2)
            .min(sl2.len() - r2.2)
            .min(sl3.len() - r3.2);
        if min_rem < 16 {
            break;
        }
        let batch = ((lane_len - i) / 4).min((min_rem - 8) / 8).max(1);
        for out16 in dst[i * 4..(i + batch * 4) * 4].chunks_exact_mut(16) {
            refill_be_fast(&mut r0, sl0);
            refill_be_fast(&mut r1, sl1);
            refill_be_fast(&mut r2, sl2);
            refill_be_fast(&mut r3, sl3);
            for q in 0..4 {
                let (e0, e1, e2, e3) = (lut[s0], lut[s1], lut[s2], lut[s3]);
                s0 = (e0 >> 16) as usize + read_be_fast(&mut r0, (e0 >> 8) & 15);
                s1 = (e1 >> 16) as usize + read_be_fast(&mut r1, (e1 >> 8) & 15);
                s2 = (e2 >> 16) as usize + read_be_fast(&mut r2, (e2 >> 8) & 15);
                s3 = (e3 >> 16) as usize + read_be_fast(&mut r3, (e3 >> 8) & 15);
                let w = (e0 & 0xFF) | ((e1 & 0xFF) << 8) | ((e2 & 0xFF) << 16) | ((e3 & 0xFF) << 24);
                out16[q * 4..q * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        i += batch * 4;
    }
    while i < lane_len {
        let o = i * 4;
        dst[o] = step_be_safe(&mut r0, sl0, &mut s0, &lut)?;
        dst[o + 1] = step_be_safe(&mut r1, sl1, &mut s1, &lut)?;
        dst[o + 2] = step_be_safe(&mut r2, sl2, &mut s2, &lut)?;
        dst[o + 3] = step_be_safe(&mut r3, sl3, &mut s3, &lut)?;
        i += 1;
    }
    for ((r, sl), s) in [((&r0, sl0), s0), ((&r1, sl1), s1), ((&r2, sl2), s2), ((&r3, sl3), s3)] {
        if r.2 != sl.len() || r.1 != 0 || s != 0 {
            return Err("tans4f corrupt final state or trailing bits".to_string());
        }
    }
    if rem > 0 {
        dst[lane_len * 4..].copy_from_slice(tail);
    }
    Ok(())
}

fn encode_best_plane(plane: &[u8], sc: &mut CodecScratch, out: &mut Vec<u8>) {
    if plane.is_empty() {
        out.push(PLANE_RAW);
        return;
    }
    let first = plane[0];
    if plane.iter().all(|&b| b == first) {
        out.push(PLANE_CONST);
        out.push(first);
        return;
    }
    let mut best_len = 1 + plane.len();
    let mut use_buf: u8 = 0; // 0 = raw, 1 = alt, 2 = alt2

    if plane.len() >= 64 {
        let (freq, nuniq, uniq) = histogram_256(plane);
        if (2..=4).contains(&nuniq) && encode_pack_pal(plane, &uniq[..nuniq], &mut sc.alt) && sc.alt.len() < best_len {
            best_len = sc.alt.len();
            use_buf = 1;
        }
        if nuniq >= 2 && plane.len() >= 512 {
            let mut a2 = std::mem::take(&mut sc.alt2);
            let mut c2 = std::mem::take(&mut sc.cand2);
            if encode_huff8(plane, &freq, sc, &mut a2) && a2.len() < best_len {
                best_len = a2.len();
                use_buf = 2;
            }
            if encode_tans4f(plane, &freq, sc, &mut c2) && c2.len() < best_len {
                std::mem::swap(&mut a2, &mut c2);
                best_len = a2.len();
                use_buf = 2;
            }
            sc.alt2 = a2;
            sc.cand2 = c2;
        }
    }
    let _ = best_len;
    match use_buf {
        1 => out.extend_from_slice(&sc.alt),
        2 => out.extend_from_slice(&sc.alt2),
        _ => {
            out.push(PLANE_RAW);
            out.extend_from_slice(plane);
        }
    }
}

fn decode_plane_into(src: &[u8], pos: &mut usize, expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    let tag = read_u8_at(src, pos)?;
    match tag {
        PLANE_RAW => {
            let end = pos.checked_add(expected_len).ok_or_else(|| "raw plane overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated raw plane".to_string())?;
            *pos = end;
            dst.clear();
            dst.extend_from_slice(sl);
            Ok(())
        }
        PLANE_CONST => {
            let b = read_u8_at(src, pos)?;
            dst.clear();
            dst.resize(expected_len, b);
            Ok(())
        }
        PLANE_PACK_PAL => {
            let clen = usize::try_from(read_varint(src, pos)?).map_err(|_| "pack_pal len overflow".to_string())?;
            let end = pos.checked_add(clen).ok_or_else(|| "pack_pal overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated pack_pal".to_string())?;
            *pos = end;
            decode_pack_pal(sl, expected_len, dst)
        }
        PLANE_HUFF8 => {
            let clen = usize::try_from(read_varint(src, pos)?).map_err(|_| "huff8 len overflow".to_string())?;
            let end = pos.checked_add(clen).ok_or_else(|| "huff8 overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated huff8".to_string())?;
            *pos = end;
            decode_huff8(sl, expected_len, dst)
        }
        PLANE_TANS4F => {
            let clen = usize::try_from(read_varint(src, pos)?).map_err(|_| "tans4f len overflow".to_string())?;
            let end = pos.checked_add(clen).ok_or_else(|| "tans4f overflow".to_string())?;
            let sl = src.get(*pos..end).ok_or_else(|| "truncated tans4f".to_string())?;
            *pos = end;
            decode_tans4f(sl, expected_len, dst)
        }
        _ => Err(format!("unknown PLW plane tag {tag}")),
    }
}

fn decode_zero_mask_count(mask: &[u8], n: usize) -> Result<usize, String> {
    let rem = n & 7;
    if rem != 0 {
        let last = *mask.last().ok_or_else(|| "empty zero mask".to_string())?;
        if (last >> rem) != 0 {
            return Err("nonzero padding bits in zero mask".to_string());
        }
    }
    let nz: usize = mask.iter().map(|b| b.count_ones() as usize).sum();
    if nz > n {
        return Err("zero mask count overflow".to_string());
    }
    Ok(nz)
}

// ---------------------------------------------------------------------------
// Dense plane-split tile codec (matches/beats PTN\x01 per tile!)
// ---------------------------------------------------------------------------

fn encode_dense_tile(raw: &[u8], dtype: Option<DType>, sc: &mut CodecScratch, out: &mut Vec<u8>) {
    out.clear();
    let Some(dt) = dtype else {
        out.push(0); // raw byte stream
        encode_best_plane(raw, sc, out);
        return;
    };
    let es = dt.elem_size();
    let n = raw.len() / es;
    match dt {
        DType::Bf16 => {
            let (p0, rest) = sc.p.split_at_mut(1);
            let p0 = &mut p0[0];
            let p1 = &mut rest[0];
            p0.resize(n, 0);
            p1.resize(n, 0);
            for (i, c) in raw.chunks_exact(2).enumerate() {
                let u = u16::from_le_bytes([c[0], c[1]]);
                p0[i] = ((u >> 7) & 0xFF) as u8;
                p1[i] = bf16_to_sm(u);
            }
            let p0_v = std::mem::take(&mut sc.p[0]);
            let p1_v = std::mem::take(&mut sc.p[1]);
            out.push(1);
            encode_best_plane(&p0_v, sc, out);
            encode_best_plane(&p1_v, sc, out);
            sc.p[0] = p0_v;
            sc.p[1] = p1_v;
        }
        DType::Fp16 => {
            let p2_len = (n * 3).div_ceil(8);
            sc.p[0].resize(n, 0);
            sc.p[1].resize(n, 0);
            sc.p[2].clear();
            sc.p[2].resize(p2_len, 0);
            let groups = n / 8;
            for g in 0..groups {
                let c16 = &raw[g * 16..g * 16 + 16];
                let mut w = 0u32;
                for k in 0..8 {
                    let u = u16::from_le_bytes([c16[k * 2], c16[k * 2 + 1]]);
                    sc.p[0][g * 8 + k] = ((u >> 10) & 0x1F) as u8;
                    sc.p[1][g * 8 + k] = u as u8;
                    let sm2 = (((u >> 15) & 1) << 2) | ((u >> 8) & 0x03);
                    w |= (sm2 as u32) << (k * 3);
                }
                let b = g * 3;
                sc.p[2][b] = w as u8;
                sc.p[2][b + 1] = (w >> 8) as u8;
                sc.p[2][b + 2] = (w >> 16) as u8;
            }
            let mut acc = 0u32;
            let mut abits = 0u32;
            let mut bi = groups * 3;
            for (j, c) in raw[groups * 16..].chunks_exact(2).enumerate() {
                let u = u16::from_le_bytes([c[0], c[1]]);
                sc.p[0][groups * 8 + j] = ((u >> 10) & 0x1F) as u8;
                sc.p[1][groups * 8 + j] = u as u8;
                let sm2 = (((u >> 15) & 1) << 2) | ((u >> 8) & 0x03);
                acc |= (sm2 as u32) << abits;
                abits += 3;
                while abits >= 8 {
                    sc.p[2][bi] = acc as u8;
                    bi += 1;
                    acc >>= 8;
                    abits -= 8;
                }
            }
            if abits > 0 {
                sc.p[2][bi] = acc as u8;
            }
            let (p0, p1, p2) = (
                std::mem::take(&mut sc.p[0]),
                std::mem::take(&mut sc.p[1]),
                std::mem::take(&mut sc.p[2]),
            );
            out.push(2);
            encode_best_plane(&p0, sc, out);
            encode_best_plane(&p1, sc, out);
            encode_best_plane(&p2, sc, out);
            sc.p[0] = p0;
            sc.p[1] = p1;
            sc.p[2] = p2;
        }
        DType::Fp32 => {
            let zeros = raw.chunks_exact(4).filter(|c| c == &[0, 0, 0, 0]).count();
            let strip = n >= 128 && zeros * 100 >= n * 8 && zeros < n;
            if strip {
                let nz = n - zeros;
                sc.zmask.clear();
                sc.zmask.resize(n.div_ceil(8), 0);
                for k in 0..4 {
                    sc.p[k].resize(nz, 0);
                }
                let mut wi = 0usize;
                for (i, c) in raw.chunks_exact(4).enumerate() {
                    let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if u != 0 {
                        sc.zmask[i >> 3] |= 1u8 << (i & 7);
                        let b = u.rotate_left(1).to_le_bytes();
                        for k in 0..4 {
                            sc.p[k][wi] = b[k];
                        }
                        wi += 1;
                    }
                }
                let zm = std::mem::take(&mut sc.zmask);
                let (p0, p1, p2, p3) = (
                    std::mem::take(&mut sc.p[0]),
                    std::mem::take(&mut sc.p[1]),
                    std::mem::take(&mut sc.p[2]),
                    std::mem::take(&mut sc.p[3]),
                );
                out.push(3 | DENSE_FLAG_ZERO_STRIP);
                encode_best_plane(&zm, sc, out);
                encode_best_plane(&p3, sc, out);
                encode_best_plane(&p2, sc, out);
                encode_best_plane(&p1, sc, out);
                encode_best_plane(&p0, sc, out);
                sc.zmask = zm;
                sc.p[0] = p0;
                sc.p[1] = p1;
                sc.p[2] = p2;
                sc.p[3] = p3;
            } else {
                for k in 0..4 {
                    sc.p[k].resize(n, 0);
                }
                for (i, c) in raw.chunks_exact(4).enumerate() {
                    let b = u32::from_le_bytes([c[0], c[1], c[2], c[3]]).rotate_left(1).to_le_bytes();
                    for k in 0..4 {
                        sc.p[k][i] = b[k];
                    }
                }
                let (p0, p1, p2, p3) = (
                    std::mem::take(&mut sc.p[0]),
                    std::mem::take(&mut sc.p[1]),
                    std::mem::take(&mut sc.p[2]),
                    std::mem::take(&mut sc.p[3]),
                );
                out.push(3);
                encode_best_plane(&p3, sc, out);
                encode_best_plane(&p2, sc, out);
                encode_best_plane(&p1, sc, out);
                encode_best_plane(&p0, sc, out);
                sc.p[0] = p0;
                sc.p[1] = p1;
                sc.p[2] = p2;
                sc.p[3] = p3;
            }
        }
        DType::Fp64 => {
            let zeros = raw.chunks_exact(8).filter(|c| c == &[0; 8]).count();
            let strip = n >= 128 && zeros * 100 >= n * 5 && zeros < n;
            if strip {
                let nz = n - zeros;
                sc.zmask.clear();
                sc.zmask.resize(n.div_ceil(8), 0);
                for k in 0..8 {
                    sc.p[k].resize(nz, 0);
                }
                let mut wi = 0usize;
                for (i, c) in raw.chunks_exact(8).enumerate() {
                    let u = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    if u != 0 {
                        sc.zmask[i >> 3] |= 1u8 << (i & 7);
                        let b = u.rotate_left(1).to_le_bytes();
                        for k in 0..8 {
                            sc.p[k][wi] = b[k];
                        }
                        wi += 1;
                    }
                }
                let zm = std::mem::take(&mut sc.zmask);
                let ps: [Vec<u8>; 8] = std::array::from_fn(|k| std::mem::take(&mut sc.p[k]));
                out.push(4 | DENSE_FLAG_ZERO_STRIP);
                encode_best_plane(&zm, sc, out);
                for k in (0..8).rev() {
                    encode_best_plane(&ps[k], sc, out);
                }
                sc.zmask = zm;
                sc.p = ps;
            } else {
                for k in 0..8 {
                    sc.p[k].resize(n, 0);
                }
                for (i, c) in raw.chunks_exact(8).enumerate() {
                    let b = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        .rotate_left(1)
                        .to_le_bytes();
                    for k in 0..8 {
                        sc.p[k][i] = b[k];
                    }
                }
                let ps: [Vec<u8>; 8] = std::array::from_fn(|k| std::mem::take(&mut sc.p[k]));
                out.push(4);
                for k in (0..8).rev() {
                    encode_best_plane(&ps[k], sc, out);
                }
                sc.p = ps;
            }
        }
    }
}

fn decode_dense_tile(src: &[u8], expected_len: usize, dtype: Option<DType>, dst: &mut Vec<u8>) -> Result<(), String> {
    let mut pos = 0usize;
    let mode = read_u8_at(src, &mut pos)?;
    let strip = (mode & DENSE_FLAG_ZERO_STRIP) != 0;
    let tag = mode & !DENSE_FLAG_ZERO_STRIP;
    if tag != dtype_to_u8(dtype) {
        return Err("dense tile dtype tag mismatch".to_string());
    }
    let Some(dt) = dtype else {
        if strip {
            return Err("zero-strip invalid on raw bytes tile".to_string());
        }
        decode_plane_into(src, &mut pos, expected_len, dst)?;
        if pos != src.len() {
            return Err("trailing bytes in dense raw tile".to_string());
        }
        return Ok(());
    };
    let es = dt.elem_size();
    if expected_len % es != 0 {
        return Err("dense tile length misaligned".to_string());
    }
    let n = expected_len / es;
    dst.clear();
    dst.resize(expected_len, 0);
    let mut bufs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut zm = Vec::new();
    match dt {
        DType::Bf16 => {
            if strip {
                return Err("zero-strip invalid on BF16 dense tile".to_string());
            }
            decode_plane_into(src, &mut pos, n, &mut bufs[0])?;
            decode_plane_into(src, &mut pos, n, &mut bufs[1])?;
            for i in 0..n {
                let u = bf16_from_exp_sm(bufs[0][i], bufs[1][i]);
                dst[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        DType::Fp16 => {
            if strip {
                return Err("zero-strip invalid on FP16 dense tile".to_string());
            }
            let p2_len = (n * 3).div_ceil(8);
            decode_plane_into(src, &mut pos, n, &mut bufs[0])?;
            decode_plane_into(src, &mut pos, n, &mut bufs[1])?;
            decode_plane_into(src, &mut pos, p2_len, &mut bufs[2])?;
            let groups = n / 8;
            for g in 0..groups {
                let b = g * 3;
                let w = (bufs[2][b] as u32) | ((bufs[2][b + 1] as u32) << 8) | ((bufs[2][b + 2] as u32) << 16);
                for k in 0..8 {
                    let sm2 = ((w >> (k * 3)) & 0x07) as u16;
                    let exp = (bufs[0][g * 8 + k] & 0x1F) as u16;
                    if bufs[0][g * 8 + k] > 0x1F {
                        return Err("fp16 exp out of range".to_string());
                    }
                    let lo = bufs[1][g * 8 + k] as u16;
                    let u = ((sm2 & 0x04) << 13) | (exp << 10) | ((sm2 & 0x03) << 8) | lo;
                    let oi = (g * 8 + k) * 2;
                    dst[oi..oi + 2].copy_from_slice(&u.to_le_bytes());
                }
            }
            let rem = n - groups * 8;
            if rem > 0 {
                let mut acc = 0u32;
                let mut abits = 0u32;
                let mut bi = groups * 3;
                for j in 0..rem {
                    while abits < 3 {
                        acc |= (*bufs[2].get(bi).ok_or_else(|| "truncated fp16 sm2".to_string())? as u32) << abits;
                        bi += 1;
                        abits += 8;
                    }
                    let sm2 = (acc & 0x07) as u16;
                    acc >>= 3;
                    abits -= 3;
                    let idx = groups * 8 + j;
                    if bufs[0][idx] > 0x1F {
                        return Err("fp16 tail exp out of range".to_string());
                    }
                    let exp = bufs[0][idx] as u16;
                    let lo = bufs[1][idx] as u16;
                    let u = ((sm2 & 0x04) << 13) | (exp << 10) | ((sm2 & 0x03) << 8) | lo;
                    dst[idx * 2..idx * 2 + 2].copy_from_slice(&u.to_le_bytes());
                }
                if bi != bufs[2].len() || acc != 0 {
                    return Err("corrupt fp16 sm2 tail padding".to_string());
                }
            }
        }
        DType::Fp32 => {
            if strip {
                decode_plane_into(src, &mut pos, n.div_ceil(8), &mut zm)?;
                let nz = decode_zero_mask_count(&zm, n)?;
                for k in (0..4).rev() {
                    decode_plane_into(src, &mut pos, nz, &mut bufs[k])?;
                }
                let mut ri = 0usize;
                for (i, d4) in dst.chunks_exact_mut(4).enumerate() {
                    if (zm[i >> 3] & (1u8 << (i & 7))) != 0 {
                        let r = u32::from_le_bytes([bufs[0][ri], bufs[1][ri], bufs[2][ri], bufs[3][ri]]);
                        d4.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                        ri += 1;
                    }
                }
            } else {
                for k in (0..4).rev() {
                    decode_plane_into(src, &mut pos, n, &mut bufs[k])?;
                }
                for (i, d4) in dst.chunks_exact_mut(4).enumerate() {
                    let r = u32::from_le_bytes([bufs[0][i], bufs[1][i], bufs[2][i], bufs[3][i]]);
                    d4.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                }
            }
        }
        DType::Fp64 => {
            if strip {
                decode_plane_into(src, &mut pos, n.div_ceil(8), &mut zm)?;
                let nz = decode_zero_mask_count(&zm, n)?;
                for k in (0..8).rev() {
                    decode_plane_into(src, &mut pos, nz, &mut bufs[k])?;
                }
                let mut ri = 0usize;
                for (i, d8) in dst.chunks_exact_mut(8).enumerate() {
                    if (zm[i >> 3] & (1u8 << (i & 7))) != 0 {
                        let r = u64::from_le_bytes([
                            bufs[0][ri], bufs[1][ri], bufs[2][ri], bufs[3][ri],
                            bufs[4][ri], bufs[5][ri], bufs[6][ri], bufs[7][ri],
                        ]);
                        d8.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                        ri += 1;
                    }
                }
            } else {
                for k in (0..8).rev() {
                    decode_plane_into(src, &mut pos, n, &mut bufs[k])?;
                }
                for (i, d8) in dst.chunks_exact_mut(8).enumerate() {
                    let r = u64::from_le_bytes([
                        bufs[0][i], bufs[1][i], bufs[2][i], bufs[3][i],
                        bufs[4][i], bufs[5][i], bufs[6][i], bufs[7][i],
                    ]);
                    d8.copy_from_slice(&r.rotate_right(1).to_le_bytes());
                }
            }
        }
    }
    if pos != src.len() {
        return Err("trailing bytes in dense tile".to_string());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Execution-first BF16 tile codecs: PEX-3 / PEX-4 and EXP3-8
// ---------------------------------------------------------------------------

/// Encodes a BF16 slice into fixed-width `k`-bit (`3` or `4`) exponent palette + sparse escapes.
/// Wire layout:
///   hdr[8]:       `k: u8`, `sub_log2: u8`, `reserved: u16 = 0`, `n_elems: u32`
///   sm[pad4(n)]:  contiguous `sm = ((u & 0x8000) >> 8) | (u & 0x7F)` bytes
///   esc_off:      `(n_sub + 1) * u32` prefix sum into escape entries
///   sub_pal:      `n_sub * (pal_len + 1)` bytes (`palette[0..pal_len]`, `0` pad)
///   codes:        packed fixed-width codes per sub-tile (padded to 4B)
///   esc_entries:  `(local_idx: u8/u16, raw_exp: u8)` sorted strictly by `local_idx`
pub fn encode_pex_bf16(raw: &[u8], k: u8, sub_elems_log2: u8, out: &mut Vec<u8>) -> Result<(), String> {
    if !matches!(k, 3 | 4) {
        return Err("PEX code width k must be 3 or 4".to_string());
    }
    if !(7..=16).contains(&sub_elems_log2) {
        return Err("PEX sub_elems_log2 must be in 7..=16".to_string());
    }
    if raw.len() % 2 != 0 {
        return Err("BF16 byte length must be even".to_string());
    }
    let n = raw.len() / 2;
    if n > u32::MAX as usize {
        return Err("PEX tile exceeds u32 element count".to_string());
    }
    let sub_elems = 1usize << sub_elems_log2;
    let pal_len = (1usize << k) - 1;
    let esc_code = pal_len as u8;
    let n_sub = n.div_ceil(sub_elems);
    let idx_u16 = sub_elems > 256;

    out.clear();
    out.push(k);
    out.push(sub_elems_log2);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());

    let mut exps = vec![0u8; n];
    for (i, c) in raw.chunks_exact(2).enumerate() {
        let u = u16::from_le_bytes([c[0], c[1]]);
        exps[i] = ((u >> 7) & 0xFF) as u8;
        out.push(bf16_to_sm(u));
    }
    while out.len() & 3 != 0 {
        out.push(0);
    }

    let esc_off_pos = out.len();
    out.resize(esc_off_pos + (n_sub + 1) * 4, 0);

    let mut pals = Vec::with_capacity(n_sub * (pal_len + 1));
    let mut codes = Vec::new();
    let mut esc_data = Vec::new();
    let mut esc_prefix = 0u32;

    for s in 0..n_sub {
        out[esc_off_pos + s * 4..esc_off_pos + s * 4 + 4].copy_from_slice(&esc_prefix.to_le_bytes());
        let start = s * sub_elems;
        let end = (start + sub_elems).min(n);
        let seg = &exps[start..end];

        let mut freq = [0u32; 256];
        for &e in seg {
            freq[e as usize] += 1;
        }
        let mut order: Vec<(u32, u8)> = freq
            .iter()
            .enumerate()
            .filter_map(|(e, &c)| (c > 0).then_some((c, e as u8)))
            .collect();
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut lut = [esc_code; 256];
        let mut pal = [0u8; 16];
        for (idx, &(_, e)) in order.iter().take(pal_len).enumerate() {
            pal[idx] = e;
            lut[e as usize] = idx as u8;
        }
        pals.extend_from_slice(&pal[..pal_len]);
        pals.push(0);

        if k == 3 {
            let mut i = 0usize;
            while i < seg.len() {
                let mut w = 0u32;
                let take = 8.min(seg.len() - i);
                for j in 0..take {
                    let e = seg[i + j];
                    let code = lut[e as usize];
                    w |= (code as u32) << (j * 3);
                    if code == esc_code {
                        if idx_u16 {
                            esc_data.extend_from_slice(&((i + j) as u16).to_le_bytes());
                        } else {
                            esc_data.push((i + j) as u8);
                        }
                        esc_data.push(e);
                        esc_prefix += 1;
                    }
                }
                let need_bytes = (take * 3).div_ceil(8);
                let b = w.to_le_bytes();
                codes.extend_from_slice(&b[..need_bytes]);
                i += take;
            }
        } else {
            let mut i = 0usize;
            while i < seg.len() {
                let e0 = seg[i];
                let c0 = lut[e0 as usize];
                if c0 == esc_code {
                    if idx_u16 {
                        esc_data.extend_from_slice(&(i as u16).to_le_bytes());
                    } else {
                        esc_data.push(i as u8);
                    }
                    esc_data.push(e0);
                    esc_prefix += 1;
                }
                let c1 = if i + 1 < seg.len() {
                    let e1 = seg[i + 1];
                    let c = lut[e1 as usize];
                    if c == esc_code {
                        if idx_u16 {
                            esc_data.extend_from_slice(&((i + 1) as u16).to_le_bytes());
                        } else {
                            esc_data.push((i + 1) as u8);
                        }
                        esc_data.push(e1);
                        esc_prefix += 1;
                    }
                    c
                } else {
                    0
                };
                codes.push(c0 | (c1 << 4));
                i += 2;
            }
        }
    }
    out[esc_off_pos + n_sub * 4..esc_off_pos + (n_sub + 1) * 4].copy_from_slice(&esc_prefix.to_le_bytes());
    out.extend_from_slice(&pals);
    out.extend_from_slice(&codes);
    while out.len() & 3 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&esc_data);
    Ok(())
}

/// Decodes a `Pex3`/`Pex4` BF16 tile with full bounds, padding, and escape-order verification.
pub fn decode_pex_bf16(src: &[u8], expected_len: usize, expected_k: u8, dst: &mut Vec<u8>) -> Result<(), String> {
    if expected_len % 2 != 0 {
        return Err("BF16 expected_len must be even".to_string());
    }
    let mut pos = 0usize;
    let k = read_u8_at(src, &mut pos)?;
    let sub_log2 = read_u8_at(src, &mut pos)?;
    let reserved = read_u16_le(src, &mut pos)?;
    let n_elems = read_u32_le(src, &mut pos)? as usize;
    if k != expected_k || !matches!(k, 3 | 4) || !(7..=16).contains(&sub_log2) || reserved != 0 {
        return Err("invalid PEX header".to_string());
    }
    if n_elems * 2 != expected_len {
        return Err("PEX element count mismatch".to_string());
    }
    let sm_end = pos.checked_add(n_elems).ok_or_else(|| "PEX sm overflow".to_string())?;
    let sm = src.get(pos..sm_end).ok_or_else(|| "truncated PEX sm plane".to_string())?;
    pos = sm_end;
    let sm_pad_end = align_up_u64(pos as u64, 4)? as usize;
    for &b in src.get(pos..sm_pad_end).ok_or_else(|| "truncated PEX sm padding".to_string())? {
        if b != 0 {
            return Err("nonzero PEX sm padding".to_string());
        }
    }
    pos = sm_pad_end;

    let sub_elems = 1usize << sub_log2;
    let pal_len = (1usize << k) - 1;
    let esc_code = pal_len as u8;
    let n_sub = n_elems.div_ceil(sub_elems);
    let idx_u16 = sub_elems > 256;
    let esc_entry_size = if idx_u16 { 3usize } else { 2usize };

    let off_bytes = (n_sub + 1).checked_mul(4).ok_or_else(|| "PEX esc_off overflow".to_string())?;
    let off_end = pos.checked_add(off_bytes).ok_or_else(|| "PEX esc_off overflow".to_string())?;
    let off_sl = src.get(pos..off_end).ok_or_else(|| "truncated PEX esc_off".to_string())?;
    pos = off_end;

    let pal_bytes = n_sub.checked_mul(pal_len + 1).ok_or_else(|| "PEX pal overflow".to_string())?;
    let pal_end = pos.checked_add(pal_bytes).ok_or_else(|| "PEX pal overflow".to_string())?;
    let pal_sl = src.get(pos..pal_end).ok_or_else(|| "truncated PEX palettes".to_string())?;
    pos = pal_end;

    let mut codes_bytes = 0usize;
    for s in 0..n_sub {
        let m = (n_elems - s * sub_elems).min(sub_elems);
        codes_bytes += if k == 3 {
            let full = m / 8;
            let rem = m % 8;
            full * 3 + (rem * 3).div_ceil(8)
        } else {
            m.div_ceil(2)
        };
    }
    let codes_end = pos.checked_add(codes_bytes).ok_or_else(|| "PEX codes overflow".to_string())?;
    let codes_sl = src.get(pos..codes_end).ok_or_else(|| "truncated PEX codes".to_string())?;
    pos = codes_end;

    let codes_pad_end = align_up_u64(pos as u64, 4)? as usize;
    for &b in src.get(pos..codes_pad_end).ok_or_else(|| "truncated PEX codes padding".to_string())? {
        if b != 0 {
            return Err("nonzero PEX codes padding".to_string());
        }
    }
    pos = codes_pad_end;

    let mut prev_esc = 0usize;
    for s in 0..=n_sub {
        let v = u32::from_le_bytes(off_sl[s * 4..s * 4 + 4].try_into().map_err(|_| "off slice".to_string())?) as usize;
        if s == 0 && v != 0 {
            return Err("PEX esc_off[0] must be 0".to_string());
        }
        if v < prev_esc {
            return Err("PEX esc_off not monotonic".to_string());
        }
        prev_esc = v;
    }
    let esc_bytes = prev_esc.checked_mul(esc_entry_size).ok_or_else(|| "PEX esc size overflow".to_string())?;
    if pos.checked_add(esc_bytes) != Some(src.len()) {
        return Err("PEX escape section length mismatch".to_string());
    }
    let esc_sl = &src[pos..];

    dst.resize(expected_len, 0);
    let mut cpos = 0usize;
    for s in 0..n_sub {
        let start = s * sub_elems;
        let m = (n_elems - start).min(sub_elems);
        let pal = &pal_sl[s * (pal_len + 1)..s * (pal_len + 1) + pal_len];
        if pal_sl[s * (pal_len + 1) + pal_len] != 0 {
            return Err("nonzero PEX palette pad byte".to_string());
        }
        let e_start = u32::from_le_bytes(off_sl[s * 4..s * 4 + 4].try_into().map_err(|_| "off".to_string())?) as usize;
        let e_end = u32::from_le_bytes(off_sl[(s + 1) * 4..(s + 1) * 4 + 4].try_into().map_err(|_| "off".to_string())?) as usize;
        let mut ei = e_start;

        let mut emit = |local_i: usize, code: u8, dst: &mut [u8]| -> Result<(), String> {
            let exp = if code == esc_code {
                if ei >= e_end {
                    return Err("PEX escape underrun".to_string());
                }
                let base = ei * esc_entry_size;
                let (eidx, ebyte) = if idx_u16 {
                    (u16::from_le_bytes([esc_sl[base], esc_sl[base + 1]]) as usize, esc_sl[base + 2])
                } else {
                    (esc_sl[base] as usize, esc_sl[base + 1])
                };
                if eidx != local_i {
                    return Err("PEX escape index mismatch".to_string());
                }
                ei += 1;
                ebyte
            } else {
                pal[code as usize]
            };
            let gi = start + local_i;
            let u = bf16_from_exp_sm(exp, sm[gi]);
            dst[gi * 2..gi * 2 + 2].copy_from_slice(&u.to_le_bytes());
            Ok(())
        };

        if k == 3 {
            let mut i = 0usize;
            while i < m {
                let take = 8.min(m - i);
                let need = (take * 3).div_ceil(8);
                let mut w = 0u32;
                for j in 0..need {
                    w |= (codes_sl[cpos + j] as u32) << (j * 8);
                }
                cpos += need;
                for j in 0..take {
                    let code = ((w >> (j * 3)) & 0x07) as u8;
                    emit(i + j, code, dst)?;
                }
                if take < 8 && (w >> (take * 3)) != 0 {
                    return Err("nonzero PEX-3 tail code bits".to_string());
                }
                i += take;
            }
        } else {
            let mut i = 0usize;
            while i < m {
                let byte = codes_sl[cpos];
                cpos += 1;
                emit(i, byte & 0x0F, dst)?;
                if i + 1 < m {
                    emit(i + 1, byte >> 4, dst)?;
                } else if (byte >> 4) != 0 {
                    return Err("nonzero PEX-4 tail nibble".to_string());
                }
                i += 2;
            }
        }
        if ei != e_end {
            return Err("unused PEX escape entries".to_string());
        }
    }
    Ok(())
}

/// Encodes a BF16 slice into byte-aligned triple-exponent LUT (`EXP3-8`, 255 top triples + escape 255).
/// Wire layout:
///   hdr[12]:       `sub_triples_log2: u8`, `esc_mode: u8` (0=seq 3B, 1=indexed 4B), `reserved: u16=0`,
///                  `n_elems: u32`, `lut_entries: u32` (`<= 255`)
///   lut[1024]:     `256 x u32` LE (`e0 | e1<<8 | e2<<16`, unused/255 = `0xFFFF_FFFF`)
///   sm[pad4(n)]:   contiguous `sm` plane
///   codes[pad4(nt)]: `ceil(n/3)` byte codes (`0..lut_entries`, or `255` escape)
///   esc_off:       `(n_sub + 1) * u32` prefix sum of escapes per sub-tile
///   esc_data:      `3 * total_esc` bytes (seq) or `4 * total_esc` bytes (`local_triple: u8, e0, e1, e2`)
pub fn encode_exp3_8_bf16(
    raw: &[u8],
    sub_triples_log2: u8,
    indexed_esc: bool,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if raw.len() % 2 != 0 {
        return Err("BF16 byte length must be even".to_string());
    }
    if !(5..=8).contains(&sub_triples_log2) && indexed_esc {
        return Err("indexed EXP3-8 sub_triples_log2 must be in 5..=8".to_string());
    }
    if !(5..=16).contains(&sub_triples_log2) {
        return Err("EXP3-8 sub_triples_log2 must be in 5..=16".to_string());
    }
    let n = raw.len() / 2;
    if n > u32::MAX as usize {
        return Err("EXP3-8 tile exceeds u32".to_string());
    }
    let n_triples = n.div_ceil(3);
    let sub_t = 1usize << sub_triples_log2;
    let n_sub = n_triples.div_ceil(sub_t);

    let mut exps = vec![0u8; n];
    let mut sm = Vec::with_capacity(n);
    for (i, c) in raw.chunks_exact(2).enumerate() {
        let u = u16::from_le_bytes([c[0], c[1]]);
        exps[i] = ((u >> 7) & 0xFF) as u8;
        sm.push(bf16_to_sm(u));
    }

    let mut counts: HashMap<u32, u32> = HashMap::new();
    for t in 0..n_triples {
        let i = t * 3;
        let e0 = exps[i] as u32;
        let e1 = exps.get(i + 1).copied().unwrap_or(0) as u32;
        let e2 = exps.get(i + 2).copied().unwrap_or(0) as u32;
        let key = e0 | (e1 << 8) | (e2 << 16);
        *counts.entry(key).or_insert(0) += 1;
    }
    let mut order: Vec<(u32, u32)> = counts.into_iter().map(|(k, c)| (c, k)).collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut lut = [0xFFFF_FFFFu32; 256];
    let mut map: HashMap<u32, u8> = HashMap::with_capacity(255);
    let lut_entries = order.len().min(255);
    for (idx, &(_, key)) in order.iter().take(lut_entries).enumerate() {
        lut[idx] = key;
        map.insert(key, idx as u8);
    }

    out.clear();
    out.push(sub_triples_log2);
    out.push(u8::from(indexed_esc));
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(lut_entries as u32).to_le_bytes());
    for &entry in &lut {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    out.extend_from_slice(&sm);
    while out.len() & 3 != 0 {
        out.push(0);
    }

    let mut codes = vec![0u8; n_triples];
    let mut esc_off = Vec::with_capacity(n_sub + 1);
    let mut esc_data = Vec::new();
    let mut esc_cnt = 0u32;
    for s in 0..n_sub {
        esc_off.push(esc_cnt);
        let t0 = s * sub_t;
        let t1 = (t0 + sub_t).min(n_triples);
        for t in t0..t1 {
            let i = t * 3;
            let e0 = exps[i];
            let e1 = exps.get(i + 1).copied().unwrap_or(0);
            let e2 = exps.get(i + 2).copied().unwrap_or(0);
            let key = (e0 as u32) | ((e1 as u32) << 8) | ((e2 as u32) << 16);
            if let Some(&c) = map.get(&key) {
                codes[t] = c;
            } else {
                codes[t] = 255;
                if indexed_esc {
                    esc_data.push((t - t0) as u8);
                }
                esc_data.push(e0);
                esc_data.push(e1);
                esc_data.push(e2);
                esc_cnt += 1;
            }
        }
    }
    esc_off.push(esc_cnt);

    out.extend_from_slice(&codes);
    while out.len() & 3 != 0 {
        out.push(0);
    }
    for v in esc_off {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&esc_data);
    Ok(())
}

/// Decodes an `EXP3-8` BF16 tile with full LUT, padding, and escape validation.
pub fn decode_exp3_8_bf16(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if expected_len % 2 != 0 {
        return Err("BF16 expected_len must be even".to_string());
    }
    let mut pos = 0usize;
    let sub_log2 = read_u8_at(src, &mut pos)?;
    let esc_mode = read_u8_at(src, &mut pos)?;
    let reserved = read_u16_le(src, &mut pos)?;
    let n_elems = read_u32_le(src, &mut pos)? as usize;
    let lut_entries = read_u32_le(src, &mut pos)? as usize;
    if reserved != 0
        || esc_mode > 1
        || !(5..=16).contains(&sub_log2)
        || (esc_mode == 1 && sub_log2 > 8)
        || lut_entries > 255
        || n_elems * 2 != expected_len
    {
        return Err("invalid EXP3-8 header".to_string());
    }
    let mut lut = [0u32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = read_u32_le(src, &mut pos)?;
        if i < lut_entries {
            if (v >> 24) != 0 {
                return Err("invalid EXP3-8 LUT entry high byte".to_string());
            }
        } else if v != 0xFFFF_FFFF {
            return Err("invalid EXP3-8 unused LUT sentinel".to_string());
        }
        *slot = v;
    }

    let sm_end = pos.checked_add(n_elems).ok_or_else(|| "EXP3-8 sm overflow".to_string())?;
    let sm = src.get(pos..sm_end).ok_or_else(|| "truncated EXP3-8 sm".to_string())?;
    pos = sm_end;
    let sm_pad = align_up_u64(pos as u64, 4)? as usize;
    for &b in src.get(pos..sm_pad).ok_or_else(|| "truncated EXP3-8 sm pad".to_string())? {
        if b != 0 {
            return Err("nonzero EXP3-8 sm pad".to_string());
        }
    }
    pos = sm_pad;

    let n_triples = n_elems.div_ceil(3);
    let codes_end = pos.checked_add(n_triples).ok_or_else(|| "EXP3-8 codes overflow".to_string())?;
    let codes = src.get(pos..codes_end).ok_or_else(|| "truncated EXP3-8 codes".to_string())?;
    pos = codes_end;
    let codes_pad = align_up_u64(pos as u64, 4)? as usize;
    for &b in src.get(pos..codes_pad).ok_or_else(|| "truncated EXP3-8 codes pad".to_string())? {
        if b != 0 {
            return Err("nonzero EXP3-8 codes pad".to_string());
        }
    }
    pos = codes_pad;

    let sub_t = 1usize << sub_log2;
    let n_sub = n_triples.div_ceil(sub_t);
    let off_bytes = (n_sub + 1).checked_mul(4).ok_or_else(|| "EXP3-8 esc_off overflow".to_string())?;
    let off_end = pos.checked_add(off_bytes).ok_or_else(|| "EXP3-8 esc_off overflow".to_string())?;
    let off_sl = src.get(pos..off_end).ok_or_else(|| "truncated EXP3-8 esc_off".to_string())?;
    pos = off_end;

    let mut prev = 0usize;
    for s in 0..=n_sub {
        let v = u32::from_le_bytes(off_sl[s * 4..s * 4 + 4].try_into().map_err(|_| "off".to_string())?) as usize;
        if s == 0 && v != 0 {
            return Err("EXP3-8 esc_off[0] must be 0".to_string());
        }
        if v < prev {
            return Err("EXP3-8 esc_off not monotonic".to_string());
        }
        prev = v;
    }
    let esc_sz = if esc_mode == 1 { 4usize } else { 3usize };
    let esc_bytes = prev.checked_mul(esc_sz).ok_or_else(|| "EXP3-8 esc overflow".to_string())?;
    if pos.checked_add(esc_bytes) != Some(src.len()) {
        return Err("EXP3-8 escape length mismatch".to_string());
    }
    let esc_sl = &src[pos..];

    dst.resize(expected_len, 0);
    for s in 0..n_sub {
        let t0 = s * sub_t;
        let t1 = (t0 + sub_t).min(n_triples);
        let e_start = u32::from_le_bytes(off_sl[s * 4..s * 4 + 4].try_into().map_err(|_| "off".to_string())?) as usize;
        let e_end = u32::from_le_bytes(off_sl[(s + 1) * 4..(s + 1) * 4 + 4].try_into().map_err(|_| "off".to_string())?) as usize;
        let mut ei = e_start;
        for t in t0..t1 {
            let c = codes[t] as usize;
            let (e0, e1, e2) = if c == 255 {
                if ei >= e_end {
                    return Err("EXP3-8 escape underrun".to_string());
                }
                let base = ei * esc_sz;
                let triple = if esc_mode == 1 {
                    if esc_sl[base] as usize != t - t0 {
                        return Err("EXP3-8 escape index mismatch".to_string());
                    }
                    (esc_sl[base + 1], esc_sl[base + 2], esc_sl[base + 3])
                } else {
                    (esc_sl[base], esc_sl[base + 1], esc_sl[base + 2])
                };
                ei += 1;
                triple
            } else if c < lut_entries {
                let v = lut[c];
                (v as u8, (v >> 8) as u8, (v >> 16) as u8)
            } else {
                return Err("EXP3-8 code out of LUT range".to_string());
            };
            let i = t * 3;
            let ex = [e0, e1, e2];
            for j in 0..3 {
                if i + j < n_elems {
                    let u = bf16_from_exp_sm(ex[j], sm[i + j]);
                    dst[(i + j) * 2..(i + j) * 2 + 2].copy_from_slice(&u.to_le_bytes());
                } else if ex[j] != 0 {
                    return Err("nonzero EXP3-8 tail exponent pad".to_string());
                }
            }
        }
        if ei != e_end {
            return Err("unused EXP3-8 escape entries".to_string());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Checkpoint delta residual transforms (Track E: exact reversible bijections)
// ---------------------------------------------------------------------------

fn apply_delta_forward(cur: &[u8], parent: &[u8], dtype: Option<DType>, codec: TileCodec, out: &mut Vec<u8>) {
    out.clear();
    out.resize(cur.len(), 0);
    match codec {
        TileCodec::DeltaXor => {
            for (d, (&c, &p)) in out.iter_mut().zip(cur.iter().zip(parent.iter())) {
                *d = c ^ p;
            }
        }
        TileCodec::DeltaInt => match dtype {
            Some(DType::Bf16 | DType::Fp16) => {
                for ((d, c), p) in out.chunks_exact_mut(2).zip(cur.chunks_exact(2)).zip(parent.chunks_exact(2)) {
                    let v = u16::from_le_bytes([c[0], c[1]]).wrapping_sub(u16::from_le_bytes([p[0], p[1]]));
                    d.copy_from_slice(&v.to_le_bytes());
                }
            }
            Some(DType::Fp32) => {
                for ((d, c), p) in out.chunks_exact_mut(4).zip(cur.chunks_exact(4)).zip(parent.chunks_exact(4)) {
                    let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        .wrapping_sub(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
                    d.copy_from_slice(&v.to_le_bytes());
                }
            }
            Some(DType::Fp64) => {
                for ((d, c), p) in out.chunks_exact_mut(8).zip(cur.chunks_exact(8)).zip(parent.chunks_exact(8)) {
                    let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        .wrapping_sub(u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]));
                    d.copy_from_slice(&v.to_le_bytes());
                }
            }
            None => {
                for (d, (&c, &p)) in out.iter_mut().zip(cur.iter().zip(parent.iter())) {
                    *d = c.wrapping_sub(p);
                }
            }
        },
        TileCodec::DeltaLaneSub => match dtype {
            Some(DType::Bf16) => {
                for ((d, c), p) in out.chunks_exact_mut(2).zip(cur.chunks_exact(2)).zip(parent.chunks_exact(2)) {
                    let uc = u16::from_le_bytes([c[0], c[1]]);
                    let up = u16::from_le_bytes([p[0], p[1]]);
                    let de = (((uc >> 7) & 0xFF) as u8).wrapping_sub(((up >> 7) & 0xFF) as u8);
                    let dsm = bf16_to_sm(uc).wrapping_sub(bf16_to_sm(up));
                    let enc = bf16_from_exp_sm(de, dsm);
                    d.copy_from_slice(&enc.to_le_bytes());
                }
            }
            Some(DType::Fp32) => {
                for ((d, c), p) in out.chunks_exact_mut(4).zip(cur.chunks_exact(4)).zip(parent.chunks_exact(4)) {
                    let rc = u32::from_le_bytes([c[0], c[1], c[2], c[3]]).rotate_left(1).to_le_bytes();
                    let rp = u32::from_le_bytes([p[0], p[1], p[2], p[3]]).rotate_left(1).to_le_bytes();
                    let diff = u32::from_le_bytes([
                        rc[0].wrapping_sub(rp[0]),
                        rc[1].wrapping_sub(rp[1]),
                        rc[2].wrapping_sub(rp[2]),
                        rc[3].wrapping_sub(rp[3]),
                    ])
                    .rotate_right(1);
                    d.copy_from_slice(&diff.to_le_bytes());
                }
            }
            _ => {
                for (d, (&c, &p)) in out.iter_mut().zip(cur.iter().zip(parent.iter())) {
                    *d = c.wrapping_sub(p);
                }
            }
        },
        _ => out.copy_from_slice(cur),
    }
}

fn apply_delta_inverse(res: &mut [u8], parent: &[u8], dtype: Option<DType>, codec: TileCodec) {
    match codec {
        TileCodec::DeltaXor => {
            for (r, &p) in res.iter_mut().zip(parent.iter()) {
                *r ^= p;
            }
        }
        TileCodec::DeltaInt => match dtype {
            Some(DType::Bf16 | DType::Fp16) => {
                for (r, p) in res.chunks_exact_mut(2).zip(parent.chunks_exact(2)) {
                    let v = u16::from_le_bytes([r[0], r[1]]).wrapping_add(u16::from_le_bytes([p[0], p[1]]));
                    r.copy_from_slice(&v.to_le_bytes());
                }
            }
            Some(DType::Fp32) => {
                for (r, p) in res.chunks_exact_mut(4).zip(parent.chunks_exact(4)) {
                    let v = u32::from_le_bytes([r[0], r[1], r[2], r[3]])
                        .wrapping_add(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
                    r.copy_from_slice(&v.to_le_bytes());
                }
            }
            Some(DType::Fp64) => {
                for (r, p) in res.chunks_exact_mut(8).zip(parent.chunks_exact(8)) {
                    let v = u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]])
                        .wrapping_add(u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]));
                    r.copy_from_slice(&v.to_le_bytes());
                }
            }
            None => {
                for (r, &p) in res.iter_mut().zip(parent.iter()) {
                    *r = r.wrapping_add(p);
                }
            }
        },
        TileCodec::DeltaLaneSub => match dtype {
            Some(DType::Bf16) => {
                for (r, p) in res.chunks_exact_mut(2).zip(parent.chunks_exact(2)) {
                    let ur = u16::from_le_bytes([r[0], r[1]]);
                    let up = u16::from_le_bytes([p[0], p[1]]);
                    let e = (((ur >> 7) & 0xFF) as u8).wrapping_add(((up >> 7) & 0xFF) as u8);
                    let sm = bf16_to_sm(ur).wrapping_add(bf16_to_sm(up));
                    let out = bf16_from_exp_sm(e, sm);
                    r.copy_from_slice(&out.to_le_bytes());
                }
            }
            Some(DType::Fp32) => {
                for (r, p) in res.chunks_exact_mut(4).zip(parent.chunks_exact(4)) {
                    let rr = u32::from_le_bytes([r[0], r[1], r[2], r[3]]).rotate_left(1).to_le_bytes();
                    let rp = u32::from_le_bytes([p[0], p[1], p[2], p[3]]).rotate_left(1).to_le_bytes();
                    let out = u32::from_le_bytes([
                        rr[0].wrapping_add(rp[0]),
                        rr[1].wrapping_add(rp[1]),
                        rr[2].wrapping_add(rp[2]),
                        rr[3].wrapping_add(rp[3]),
                    ])
                    .rotate_right(1);
                    r.copy_from_slice(&out.to_le_bytes());
                }
            }
            _ => {
                for (r, &p) in res.iter_mut().zip(parent.iter()) {
                    *r = r.wrapping_add(p);
                }
            }
        },
        _ => {}
    }
}

/// Matches `lab/living_weights/metal/rex_core.py` `MODE_*` tags byte-for-byte.
pub const REX_MODE_RAW: u8 = 0;
pub const REX_MODE_REX4_ILV64: u8 = 1;
pub const REX_MODE_REX4_ILV128: u8 = 2;
pub const REX_MODE_REX4_ILV512: u8 = 3;
pub const REX_MODE_REX3_ILV128: u8 = 4;
pub const REX_MODE_REX3_ILV512: u8 = 5;
pub const REX_HDR_SIZE: usize = 16;

fn best_contig_base(counts: &[u64; 256], width: usize) -> u8 {
    let mut sum = 0u64;
    for &c in &counts[..width] {
        sum += c;
    }
    let mut best_sum = sum;
    let mut best_b = 0usize;
    for b in 1..=(256 - width) {
        sum = sum - counts[b - 1] + counts[b + width - 1];
        if sum > best_sum {
            best_sum = sum;
            best_b = b;
        }
    }
    best_b as u8
}

#[inline]
fn rex_mode_params(mode: u8) -> Result<(bool, usize, usize), String> {
    match mode {
        REX_MODE_REX4_ILV64 => Ok((false, 64, 96)),
        REX_MODE_REX4_ILV128 => Ok((false, 128, 192)),
        REX_MODE_REX4_ILV512 => Ok((false, 512, 768)),
        REX_MODE_REX3_ILV128 => Ok((true, 128, 176)),
        REX_MODE_REX3_ILV512 => Ok((true, 512, 704)),
        _ => Err(format!("invalid REX mode {mode}")),
    }
}

fn select_rex_mode(k: usize, is_rex3: bool, prefer_512: bool) -> Option<u8> {
    if is_rex3 {
        if k == 0 || k % 128 != 0 {
            None
        } else if prefer_512 && k % 512 == 0 {
            Some(REX_MODE_REX3_ILV512)
        } else {
            Some(REX_MODE_REX3_ILV128)
        }
    } else if k == 0 || k % 64 != 0 {
        None
    } else if prefer_512 && k % 512 == 0 {
        Some(REX_MODE_REX4_ILV512)
    } else if k % 128 == 0 {
        Some(REX_MODE_REX4_ILV128)
    } else {
        Some(REX_MODE_REX4_ILV64)
    }
}

fn encode_rex_row(
    row_raw: &[u8],
    k: usize,
    is_rex3: bool,
    chunk_w: usize,
    base_exp: u8,
    row_stream: &mut Vec<u8>,
    esc_items_or_exps: &mut Vec<u8>,
) -> u32 {
    let chunks = k / chunk_w;
    let mut esc_in_row = 0u32;
    let width = if is_rex3 { 7i16 } else { 15i16 };
    let esc_code = width as u8;
    let base_i = base_exp as i16;
    row_stream.clear();

    for ch in 0..chunks {
        let base_col = ch * chunk_w;
        let seg = &row_raw[base_col * 2..(base_col + chunk_w) * 2];
        // 1. Contiguous sign+mantissa bytes (1 byte/weight).
        for c in seg.chunks_exact(2) {
            row_stream.push(bf16_to_sm(u16::from_le_bytes([c[0], c[1]])));
        }
        // 2. Codes packed identically to `rex_core.py`.
        if !is_rex3 {
            // REX-4: 8x 4-bit nibbles LSB-first per u32 LE (byte-identical for ILV64/128/512!).
            for (gi, g8) in seg.chunks_exact(16).enumerate() {
                let mut w = 0u32;
                for j in 0..8 {
                    let u = u16::from_le_bytes([g8[j * 2], g8[j * 2 + 1]]);
                    let e = ((u >> 7) & 0xFF) as u8;
                    let d = (e as i16) - base_i;
                    let code = if d >= 0 && d < width {
                        d as u8
                    } else {
                        let col = (base_col + gi * 8 + j) as u32;
                        let item = (col << 8) | (e as u32);
                        esc_items_or_exps.extend_from_slice(&item.to_le_bytes());
                        esc_in_row += 1;
                        esc_code
                    };
                    w |= (code as u32) << (j * 4);
                }
                row_stream.extend_from_slice(&w.to_le_bytes());
            }
        } else {
            // REX-3: 3 bit-planes (b0, b1, b2), chunk_w / 32 u32 words each.
            let pl_words = chunk_w / 32;
            let start = row_stream.len();
            row_stream.resize(start + pl_words * 3 * 4, 0);
            for (gi, g32) in seg.chunks_exact(64).enumerate() {
                let (mut b0, mut b1, mut b2) = (0u32, 0u32, 0u32);
                for j in 0..32 {
                    let u = u16::from_le_bytes([g32[j * 2], g32[j * 2 + 1]]);
                    let e = ((u >> 7) & 0xFF) as u8;
                    let d = (e as i16) - base_i;
                    let code = if d >= 0 && d < width {
                        d as u8
                    } else {
                        esc_items_or_exps.push(e);
                        esc_in_row += 1;
                        esc_code
                    };
                    let bit = 1u32 << j;
                    if code & 1 != 0 { b0 |= bit; }
                    if code & 2 != 0 { b1 |= bit; }
                    if code & 4 != 0 { b2 |= bit; }
                }
                let o0 = start + gi * 4;
                let o1 = start + (pl_words + gi) * 4;
                let o2 = start + (pl_words * 2 + gi) * 4;
                row_stream[o0..o0 + 4].copy_from_slice(&b0.to_le_bytes());
                row_stream[o1..o1 + 4].copy_from_slice(&b1.to_le_bytes());
                row_stream[o2..o2 + 4].copy_from_slice(&b2.to_le_bytes());
            }
        }
    }
    esc_in_row
}

/// Encodes a 2D BF16 matrix (`n` x `k`) into a zero-copy `REX-4` or `REX-3` warp-interleaved block
/// matching `lab/living_weights/metal/rex_core.py` byte-for-byte.
/// Wire layout:
///   hdr[16]: `mode: u8`, `base_exp: u8`, `reserved: u16=0`, `n: u32`, `k: u32`, `esc_count: u32`
///   stream:  exact `rex_core.py` `stream` bytes (16-byte aligned relative to block start!)
///   esc_off: `(n + 1) * u32` LE CSR prefix sum
///   esc:     `esc_count * 4` bytes (`(col<<8)|raw_exp` u32 LE) for REX-4, or `esc_count` raw bytes for REX-3
/// Returns `Ok(true)` if encoded as REX, `Ok(false)` if shape ineligible or compressed >= raw.
pub fn encode_rex_matrix_bf16(
    raw: &[u8],
    n: usize,
    k: usize,
    is_rex3: bool,
    prefer_512: bool,
    out: &mut Vec<u8>,
) -> Result<bool, String> {
    let expected = n.checked_mul(k).and_then(|v| v.checked_mul(2)).ok_or_else(|| "REX shape overflow".to_string())?;
    if raw.len() != expected {
        return Err("REX input length mismatch".to_string());
    }
    if n > u32::MAX as usize || k > u32::MAX as usize {
        return Err("REX dimension exceeds u32".to_string());
    }
    let Some(mode) = select_rex_mode(k, is_rex3, prefer_512) else {
        return Ok(false);
    };
    let (_, chunk_w, stride_b) = rex_mode_params(mode)?;
    let mut counts = [0u64; 256];
    for c in raw.chunks_exact(2) {
        let u = u16::from_le_bytes([c[0], c[1]]);
        counts[((u >> 7) & 0xFF) as usize] += 1;
    }
    let base_exp = best_contig_base(&counts, if is_rex3 { 7 } else { 15 });

    out.clear();
    out.reserve(REX_HDR_SIZE + n * (k / chunk_w) * stride_b + (n + 1) * 4);
    out.resize(REX_HDR_SIZE, 0);
    let mut esc_off = Vec::with_capacity(n + 1);
    let mut esc_data = Vec::new();
    let mut row_stream = Vec::with_capacity((k / chunk_w) * stride_b);
    let mut prefix = 0u32;
    for r in 0..n {
        esc_off.push(prefix);
        let row = &raw[r * k * 2..(r + 1) * k * 2];
        let added = encode_rex_row(row, k, is_rex3, chunk_w, base_exp, &mut row_stream, &mut esc_data);
        out.extend_from_slice(&row_stream);
        prefix = prefix.checked_add(added).ok_or_else(|| "REX escape count overflow".to_string())?;
    }
    esc_off.push(prefix);
    for v in esc_off {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&esc_data);
    if out.len() >= raw.len() {
        out.clear();
        return Ok(false);
    }
    out[0] = mode;
    out[1] = base_exp;
    out[4..8].copy_from_slice(&(n as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(k as u32).to_le_bytes());
    out[12..16].copy_from_slice(&prefix.to_le_bytes());
    Ok(true)
}

/// Decodes a `TileCodec::Rex` BF16 block with strict header, CSR, escape-order, and bounds checks.
pub fn decode_rex_matrix_bf16(src: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> Result<(), String> {
    if src.len() < REX_HDR_SIZE {
        return Err("truncated REX header".to_string());
    }
    let mode = src[0];
    let base_exp = src[1];
    if src[2] != 0 || src[3] != 0 {
        return Err("nonzero REX reserved bytes".to_string());
    }
    let n = u32::from_le_bytes([src[4], src[5], src[6], src[7]]) as usize;
    let k = u32::from_le_bytes([src[8], src[9], src[10], src[11]]) as usize;
    let esc_count = u32::from_le_bytes([src[12], src[13], src[14], src[15]]) as usize;
    let (is_rex3, chunk_w, stride_b) = rex_mode_params(mode)?;
    let expected = n.checked_mul(k).and_then(|v| v.checked_mul(2)).ok_or_else(|| "REX dims overflow".to_string())?;
    if expected != expected_len || k == 0 || k % chunk_w != 0 {
        return Err("REX shape/expected_len mismatch".to_string());
    }
    let chunks = k / chunk_w;
    let row_stride = chunks.checked_mul(stride_b).ok_or_else(|| "REX row stride overflow".to_string())?;
    let stream_bytes = n.checked_mul(row_stride).ok_or_else(|| "REX stream overflow".to_string())?;
    let off_bytes = (n + 1).checked_mul(4).ok_or_else(|| "REX esc_off overflow".to_string())?;
    let esc_sz = if is_rex3 { 1usize } else { 4usize };
    let esc_bytes = esc_count.checked_mul(esc_sz).ok_or_else(|| "REX esc_bytes overflow".to_string())?;
    let total = REX_HDR_SIZE
        .checked_add(stream_bytes)
        .and_then(|v| v.checked_add(off_bytes))
        .and_then(|v| v.checked_add(esc_bytes))
        .ok_or_else(|| "REX total overflow".to_string())?;
    if total != src.len() {
        return Err("REX payload length mismatch".to_string());
    }

    let stream = &src[REX_HDR_SIZE..REX_HDR_SIZE + stream_bytes];
    let off_sl = &src[REX_HDR_SIZE + stream_bytes..REX_HDR_SIZE + stream_bytes + off_bytes];
    let esc_sl = &src[REX_HDR_SIZE + stream_bytes + off_bytes..];

    let mut prev = 0usize;
    for r in 0..=n {
        let v = u32::from_le_bytes([off_sl[r * 4], off_sl[r * 4 + 1], off_sl[r * 4 + 2], off_sl[r * 4 + 3]]) as usize;
        if r == 0 && v != 0 {
            return Err("REX esc_off[0] must be 0".to_string());
        }
        if v < prev || v > esc_count {
            return Err("REX esc_off invalid".to_string());
        }
        prev = v;
    }
    if prev != esc_count {
        return Err("REX esc_off[n] != esc_count".to_string());
    }

    dst.resize(expected_len, 0);
    let esc_code = if is_rex3 { 7u8 } else { 15u8 };
    for r in 0..n {
        let r_stream = &stream[r * row_stride..(r + 1) * row_stride];
        let e_start = u32::from_le_bytes([off_sl[r * 4], off_sl[r * 4 + 1], off_sl[r * 4 + 2], off_sl[r * 4 + 3]]) as usize;
        let e_end = u32::from_le_bytes([off_sl[(r + 1) * 4], off_sl[(r + 1) * 4 + 1], off_sl[(r + 1) * 4 + 2], off_sl[(r + 1) * 4 + 3]]) as usize;
        let mut ei = e_start;
        let dst_row = &mut dst[r * k * 2..(r + 1) * k * 2];

        for ch in 0..chunks {
            let cp = &r_stream[ch * stride_b..(ch + 1) * stride_b];
            let sm = &cp[..chunk_w];
            let codes_bytes = &cp[chunk_w..];
            let col_base = ch * chunk_w;
            if !is_rex3 {
                for (gi, cb) in codes_bytes.chunks_exact(4).enumerate() {
                    let w = u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]);
                    for j in 0..8 {
                        let local = gi * 8 + j;
                        let col = col_base + local;
                        let code = ((w >> (j * 4)) & 0x0F) as u8;
                        let exp = if code == esc_code {
                            if ei >= e_end {
                                return Err("REX-4 escape underrun".to_string());
                            }
                            let item = u32::from_le_bytes([esc_sl[ei * 4], esc_sl[ei * 4 + 1], esc_sl[ei * 4 + 2], esc_sl[ei * 4 + 3]]);
                            ei += 1;
                            if (item >> 8) as usize != col {
                                return Err("REX-4 escape column mismatch".to_string());
                            }
                            (item & 0xFF) as u8
                        } else {
                            base_exp.wrapping_add(code)
                        };
                        let u = bf16_from_exp_sm(exp, sm[local]);
                        dst_row[col * 2..col * 2 + 2].copy_from_slice(&u.to_le_bytes());
                    }
                }
            } else {
                let pl_bytes = chunk_w / 8;
                let b0 = &codes_bytes[..pl_bytes];
                let b1 = &codes_bytes[pl_bytes..pl_bytes * 2];
                let b2 = &codes_bytes[pl_bytes * 2..pl_bytes * 3];
                for gi in 0..(chunk_w / 32) {
                    let w0 = u32::from_le_bytes([b0[gi * 4], b0[gi * 4 + 1], b0[gi * 4 + 2], b0[gi * 4 + 3]]);
                    let w1 = u32::from_le_bytes([b1[gi * 4], b1[gi * 4 + 1], b1[gi * 4 + 2], b1[gi * 4 + 3]]);
                    let w2 = u32::from_le_bytes([b2[gi * 4], b2[gi * 4 + 1], b2[gi * 4 + 2], b2[gi * 4 + 3]]);
                    for j in 0..32 {
                        let local = gi * 32 + j;
                        let col = col_base + local;
                        let code = (((w0 >> j) & 1) | (((w1 >> j) & 1) << 1) | (((w2 >> j) & 1) << 2)) as u8;
                        let exp = if code == esc_code {
                            if ei >= e_end {
                                return Err("REX-3 escape underrun".to_string());
                            }
                            let e = esc_sl[ei];
                            ei += 1;
                            e
                        } else {
                            base_exp.wrapping_add(code)
                        };
                        let u = bf16_from_exp_sm(exp, sm[local]);
                        dst_row[col * 2..col * 2 + 2].copy_from_slice(&u.to_le_bytes());
                    }
                }
            }
        }
        if ei != e_end {
            return Err("unused REX escape entries".to_string());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tile dispatch: encode / decode / storage-to-exec transcode
// ---------------------------------------------------------------------------

fn encode_tile(
    raw: &[u8],
    dtype: Option<DType>,
    profile: StorageProfile,
    sc: &mut CodecScratch,
    out: &mut Vec<u8>,
) -> Result<TileCodec, String> {
    if raw.is_empty() {
        out.clear();
        return Ok(TileCodec::Raw);
    }
    let first = raw[0];
    if !matches!(profile, StorageProfile::Raw) && raw.iter().all(|&b| b == first) {
        out.clear();
        out.push(first);
        return Ok(TileCodec::Const);
    }

    let mut best_codec = TileCodec::Raw;
    let mut best_len = raw.len();
    out.clear();

    let is_bf16 = dtype == Some(DType::Bf16);
    match profile {
        StorageProfile::Raw | StorageProfile::ExecRex4 { .. } | StorageProfile::ExecRex3 => {}
        StorageProfile::ExecPex3 { sub_elems_log2 } if is_bf16 => {
            encode_pex_bf16(raw, 3, sub_elems_log2, &mut sc.cand)?;
            if sc.cand.len() < best_len {
                best_codec = TileCodec::Pex3;
                best_len = sc.cand.len();
                std::mem::swap(out, &mut sc.cand);
            }
        }
        StorageProfile::ExecPex4 { sub_elems_log2 } if is_bf16 => {
            encode_pex_bf16(raw, 4, sub_elems_log2, &mut sc.cand)?;
            if sc.cand.len() < best_len {
                best_codec = TileCodec::Pex4;
                best_len = sc.cand.len();
                std::mem::swap(out, &mut sc.cand);
            }
        }
        StorageProfile::ExecExp3_8 { sub_triples_log2, indexed_esc } if is_bf16 => {
            encode_exp3_8_bf16(raw, sub_triples_log2, indexed_esc, &mut sc.cand)?;
            if sc.cand.len() < best_len {
                best_codec = TileCodec::Exp3_8;
                best_len = sc.cand.len();
                std::mem::swap(out, &mut sc.cand);
            }
        }
        StorageProfile::ExecAdaptive if is_bf16 => {
            encode_pex_bf16(raw, 3, 8, &mut sc.cand)?;
            if sc.cand.len() < best_len {
                best_codec = TileCodec::Pex3;
                best_len = sc.cand.len();
                std::mem::swap(out, &mut sc.cand);
            }
            encode_pex_bf16(raw, 4, 8, &mut sc.cand)?;
            if sc.cand.len() < best_len {
                best_codec = TileCodec::Pex4;
                best_len = sc.cand.len();
                std::mem::swap(out, &mut sc.cand);
            }
            encode_exp3_8_bf16(raw, 7, false, &mut sc.cand)?;
            if sc.cand.len() < best_len {
                best_codec = TileCodec::Exp3_8;
                best_len = sc.cand.len();
                std::mem::swap(out, &mut sc.cand);
            }
        }
        StorageProfile::Dense
        | StorageProfile::ExecPex3 { .. }
        | StorageProfile::ExecPex4 { .. }
        | StorageProfile::ExecExp3_8 { .. }
        | StorageProfile::ExecAdaptive => {
            // Non-BF16 tensors under exec profiles stay exact via Dense.
            let mut cand = std::mem::take(&mut sc.cand);
            encode_dense_tile(raw, dtype, sc, &mut cand);
            if cand.len() < best_len {
                best_codec = TileCodec::Dense;
                best_len = cand.len();
                std::mem::swap(out, &mut cand);
            }
            sc.cand = cand;
        }
    }

    let _ = best_len;
    if best_codec == TileCodec::Raw {
        out.clear();
        out.extend_from_slice(raw);
    }
    Ok(best_codec)
}

fn encode_delta_tile(
    cur: &[u8],
    parent: &[u8],
    dtype: Option<DType>,
    mode: DeltaMode,
    sc: &mut CodecScratch,
    out: &mut Vec<u8>,
) -> Result<(TileCodec, u8), String> {
    if cur.len() != parent.len() {
        return Err("delta parent tile length mismatch".to_string());
    }
    if cur.is_empty() {
        out.clear();
        return Ok((TileCodec::Raw, 0));
    }
    // Identical tile -> 1-byte DeltaXor/Const! Wait: emit Dense(CONST(0)) -> 2 bytes, or Const if raw identical.
    let mut best_codec = TileCodec::Raw;
    let mut best_flags = 0u8;
    let mut best_len = cur.len();
    out.clear();

    // Non-delta baselines (useful when parent completely changed).
    let first = cur[0];
    if cur.iter().all(|&b| b == first) {
        out.push(first);
        return Ok((TileCodec::Const, 0));
    }
    if mode == DeltaMode::Auto {
        let mut cand = std::mem::take(&mut sc.cand);
        encode_dense_tile(cur, dtype, sc, &mut cand);
        if cand.len() < best_len {
            best_codec = TileCodec::Dense;
            best_flags = 0;
            best_len = cand.len();
            std::mem::swap(out, &mut cand);
        }
        sc.cand = cand;
    }

    let modes: &[TileCodec] = match mode {
        DeltaMode::Auto => &[TileCodec::DeltaXor, TileCodec::DeltaInt, TileCodec::DeltaLaneSub],
        DeltaMode::Xor => &[TileCodec::DeltaXor],
        DeltaMode::IntSub => &[TileCodec::DeltaInt],
        DeltaMode::LaneSub => &[TileCodec::DeltaLaneSub],
    };
    for &dc in modes {
        apply_delta_forward(cur, parent, dtype, dc, &mut sc.tmp);
        if sc.tmp.iter().all(|&b| b == 0) {
            out.clear();
            out.push(0); // 1-byte marker for exact zero residual
            return Ok((dc, TILE_FLAG_DELTA));
        }
        let tmp_buf = std::mem::take(&mut sc.tmp);
        let mut cand = std::mem::take(&mut sc.cand);
        encode_dense_tile(&tmp_buf, dtype, sc, &mut cand);
        sc.tmp = tmp_buf;
        if cand.len() + 1 < best_len {
            out.clear();
            out.push(1); // 1-byte marker: dense residual payload follows
            out.extend_from_slice(&cand);
            best_codec = dc;
            best_flags = TILE_FLAG_DELTA;
            best_len = out.len();
        }
        sc.cand = cand;
    }

    let _ = best_len;
    if best_codec == TileCodec::Raw {
        out.clear();
        out.extend_from_slice(cur);
    }
    Ok((best_codec, best_flags))
}

fn decode_tile_into(
    stored: &[u8],
    entry: &TileEntry,
    expected_len: usize,
    dtype: Option<DType>,
    parent_raw: Option<&[u8]>,
    dst: &mut Vec<u8>,
) -> Result<(), String> {
    if crc32c(stored) != entry.stored_crc32c {
        return Err("tile stored CRC32C mismatch".to_string());
    }
    match entry.codec {
        TileCodec::Raw => {
            if entry.flags != 0 || stored.len() != expected_len {
                return Err("raw tile length or flags mismatch".to_string());
            }
            dst.clear();
            dst.extend_from_slice(stored);
        }
        TileCodec::Const => {
            if entry.flags != 0 || stored.len() != 1 {
                return Err("const tile length or flags mismatch".to_string());
            }
            dst.clear();
            dst.resize(expected_len, stored[0]);
        }
        TileCodec::Pex3 => {
            if entry.flags != 0 || dtype != Some(DType::Bf16) {
                return Err("PEX-3 tile dtype or flags invalid".to_string());
            }
            decode_pex_bf16(stored, expected_len, 3, dst)?;
        }
        TileCodec::Pex4 => {
            if entry.flags != 0 || dtype != Some(DType::Bf16) {
                return Err("PEX-4 tile dtype or flags invalid".to_string());
            }
            decode_pex_bf16(stored, expected_len, 4, dst)?;
        }
        TileCodec::Exp3_8 => {
            if entry.flags != 0 || dtype != Some(DType::Bf16) {
                return Err("EXP3-8 tile dtype or flags invalid".to_string());
            }
            decode_exp3_8_bf16(stored, expected_len, dst)?;
        }
        TileCodec::Dense => {
            if entry.flags != 0 {
                return Err("dense tile flags invalid".to_string());
            }
            decode_dense_tile(stored, expected_len, dtype, dst)?;
        }
        TileCodec::Rex => {
            if entry.flags != 0 || dtype != Some(DType::Bf16) {
                return Err("REX tile dtype or flags invalid".to_string());
            }
            decode_rex_matrix_bf16(stored, expected_len, dst)?;
        }
        TileCodec::DeltaXor | TileCodec::DeltaInt | TileCodec::DeltaLaneSub => {
            if entry.flags != TILE_FLAG_DELTA {
                return Err("delta tile missing delta flag".to_string());
            }
            let parent = parent_raw.ok_or_else(|| "delta tile requires parent bytes".to_string())?;
            if parent.len() != expected_len {
                return Err("delta parent length mismatch".to_string());
            }
            let (&tag, payload) = stored.split_first().ok_or_else(|| "empty delta tile".to_string())?;
            match tag {
                0 => {
                    if !payload.is_empty() {
                        return Err("trailing bytes in zero-delta tile".to_string());
                    }
                    dst.clear();
                    dst.extend_from_slice(parent);
                }
                1 => {
                    decode_dense_tile(payload, expected_len, dtype, dst)?;
                    apply_delta_inverse(dst, parent, dtype, entry.codec);
                }
                _ => return Err(format!("unknown delta tile tag {tag}")),
            }
        }
    }
    if dst.len() != expected_len {
        return Err("decoded tile length mismatch".to_string());
    }
    if crc32c(dst) != entry.raw_crc32c {
        return Err("tile decoded raw CRC32C mismatch".to_string());
    }
    Ok(())
}

/// Transcodes a high-density storage tile directly into an execution-first BF16 tile in RAM
/// without writing expanded weights to disk.
pub fn decode_from_storage_to_exec_tile(
    stored: &[u8],
    entry: &TileEntry,
    expected_len: usize,
    exec_profile: StorageProfile,
    out: &mut Vec<u8>,
) -> Result<TileCodec, String> {
    let mut raw = Vec::new();
    decode_tile_into(stored, entry, expected_len, Some(DType::Bf16), None, &mut raw)?;
    let mut sc = CodecScratch::new();
    encode_tile(&raw, Some(DType::Bf16), exec_profile, &mut sc, out)
}

// ---------------------------------------------------------------------------
// Header / Directory / Footer serialization
// ---------------------------------------------------------------------------

fn encode_header_bytes(hdr: &[u8], sc: &mut CodecScratch, out: &mut Vec<u8>) -> u8 {
    out.clear();
    if hdr.is_empty() {
        return 0;
    }
    let first = hdr[0];
    if hdr.iter().all(|&b| b == first) {
        out.push(first);
        return 3;
    }
    let mut best_codec = 0u8;
    let mut best_len = hdr.len();
    if hdr.len() >= 512 {
        let (freq, nuniq, _) = histogram_256(hdr);
        if nuniq >= 2 {
            let mut alt = std::mem::take(&mut sc.alt);
            if encode_huff8(hdr, &freq, sc, &mut alt) && alt.len() < best_len {
                best_codec = 1;
                best_len = alt.len();
                std::mem::swap(out, &mut alt);
            }
            if encode_tans4f(hdr, &freq, sc, &mut alt) && alt.len() < best_len {
                best_codec = 2;
                best_len = alt.len();
                std::mem::swap(out, &mut alt);
            }
            sc.alt = alt;
        }
    }
    let _ = best_len;
    if best_codec == 0 {
        out.clear();
        out.extend_from_slice(hdr);
    }
    best_codec
}

fn decode_header_bytes(stored: &[u8], codec: u8, expected_len: usize) -> Result<Vec<u8>, String> {
    let mut dst = Vec::new();
    match codec {
        0 => {
            if stored.len() != expected_len {
                return Err("raw header length mismatch".to_string());
            }
            dst.extend_from_slice(stored);
        }
        1 => {
            let mut pos = 0usize;
            if read_u8_at(stored, &mut pos)? != PLANE_HUFF8 {
                return Err("header codec tag mismatch (huff8)".to_string());
            }
            let clen = usize::try_from(read_varint(stored, &mut pos)?).map_err(|_| "hdr huff8 overflow".to_string())?;
            if pos.checked_add(clen) != Some(stored.len()) {
                return Err("hdr huff8 trailing bytes".to_string());
            }
            decode_huff8(&stored[pos..], expected_len, &mut dst)?;
        }
        2 => {
            let mut pos = 0usize;
            if read_u8_at(stored, &mut pos)? != PLANE_TANS4F {
                return Err("header codec tag mismatch (tans4f)".to_string());
            }
            let clen = usize::try_from(read_varint(stored, &mut pos)?).map_err(|_| "hdr tans4f overflow".to_string())?;
            if pos.checked_add(clen) != Some(stored.len()) {
                return Err("hdr tans4f trailing bytes".to_string());
            }
            decode_tans4f(&stored[pos..], expected_len, &mut dst)?;
        }
        3 => {
            if stored.len() != 1 {
                return Err("const header length mismatch".to_string());
            }
            dst.resize(expected_len, stored[0]);
        }
        _ => return Err(format!("unknown PLW header codec {codec}")),
    }
    Ok(dst)
}

fn serialize_file_header(
    flags: u16,
    align_bytes: u32,
    tile_bytes: u32,
    orig_file_len: u64,
    orig_hdr_len: u64,
    hdr_stored_off: u64,
    hdr_stored_len: u64,
    hdr_codec: u8,
    hdr_raw_crc: u32,
    hdr_stored_crc: u32,
) -> [u8; HEADER_SIZE] {
    let mut h = [0u8; HEADER_SIZE];
    h[0..4].copy_from_slice(MAGIC_LIVING);
    h[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    h[6..8].copy_from_slice(&flags.to_le_bytes());
    h[8..12].copy_from_slice(&align_bytes.to_le_bytes());
    h[12..16].copy_from_slice(&tile_bytes.to_le_bytes());
    h[16..24].copy_from_slice(&orig_file_len.to_le_bytes());
    h[24..32].copy_from_slice(&orig_hdr_len.to_le_bytes());
    h[32..40].copy_from_slice(&hdr_stored_off.to_le_bytes());
    h[40..48].copy_from_slice(&hdr_stored_len.to_le_bytes());
    h[48] = hdr_codec;
    h[52..56].copy_from_slice(&hdr_raw_crc.to_le_bytes());
    h[56..60].copy_from_slice(&hdr_stored_crc.to_le_bytes());
    let crc = crc32c(&h[0..60]);
    h[60..64].copy_from_slice(&crc.to_le_bytes());
    h
}

fn serialize_footer(
    dir_off: u64,
    dir_len: u64,
    dir_crc: u32,
    orig_file_crc: u32,
    orig_file_len: u64,
    flags: u16,
) -> [u8; FOOTER_SIZE] {
    let mut f = [0u8; FOOTER_SIZE];
    f[0..8].copy_from_slice(&dir_off.to_le_bytes());
    f[8..16].copy_from_slice(&dir_len.to_le_bytes());
    f[16..20].copy_from_slice(&dir_crc.to_le_bytes());
    f[20..24].copy_from_slice(&orig_file_crc.to_le_bytes());
    f[24..32].copy_from_slice(&orig_file_len.to_le_bytes());
    f[36..38].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    f[38..40].copy_from_slice(&flags.to_le_bytes());
    let crc = crc32c(&f[0..40]);
    f[40..44].copy_from_slice(&crc.to_le_bytes());
    f[44..48].copy_from_slice(FOOTER_MAGIC);
    f
}

fn serialize_directory(
    segs: &[SegmentInfo],
    tiles: &[TileEntry],
    parent_file_len: u64,
    parent_file_crc32c: u32,
    metadata: &[u8],
) -> Result<Vec<u8>, String> {
    if metadata.len() > MAX_META_BYTES {
        return Err("metadata exceeds limit".to_string());
    }
    let tensor_count = segs.iter().filter(|s| s.kind != SegKind::Gap).count();
    let mut d = Vec::with_capacity(32 + metadata.len() + segs.len() * 64 + tiles.len() * TILE_ENTRY_SIZE);
    d.extend_from_slice(&(segs.len() as u32).to_le_bytes());
    d.extend_from_slice(&(tiles.len() as u32).to_le_bytes());
    d.extend_from_slice(&(tensor_count as u32).to_le_bytes());
    d.extend_from_slice(&0u32.to_le_bytes());
    d.extend_from_slice(&parent_file_len.to_le_bytes());
    d.extend_from_slice(&parent_file_crc32c.to_le_bytes());
    d.extend_from_slice(&(metadata.len() as u32).to_le_bytes());
    d.extend_from_slice(metadata);

    for s in segs {
        if s.name.len() > MAX_TENSOR_NAME || s.shape.len() > MAX_NDIM || s.dtype_str.len() > 255 {
            return Err("segment metadata exceeds limits".to_string());
        }
        d.push(s.kind as u8);
        d.push(dtype_to_u8(s.dtype));
        d.push(s.shape.len() as u8);
        d.push(0);
        d.extend_from_slice(&s.order_idx.to_le_bytes());
        d.extend_from_slice(&s.raw_offset.to_le_bytes());
        d.extend_from_slice(&s.raw_len.to_le_bytes());
        d.extend_from_slice(&s.tile_start.to_le_bytes());
        d.extend_from_slice(&s.tile_count.to_le_bytes());
        d.extend_from_slice(&s.tile_elems.to_le_bytes());
        d.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
        d.extend_from_slice(s.name.as_bytes());
        for &dim in &s.shape {
            d.extend_from_slice(&dim.to_le_bytes());
        }
        d.push(s.dtype_str.len() as u8);
        d.extend_from_slice(s.dtype_str.as_bytes());
    }
    for t in tiles {
        d.extend_from_slice(&t.offset.to_le_bytes());
        d.extend_from_slice(&t.stored_len.to_le_bytes());
        d.push(t.codec as u8);
        d.push(t.flags);
        d.extend_from_slice(&0u16.to_le_bytes());
        d.extend_from_slice(&t.raw_crc32c.to_le_bytes());
        d.extend_from_slice(&t.stored_crc32c.to_le_bytes());
    }
    if d.len() > MAX_DIR_BYTES {
        return Err("directory exceeds limit".to_string());
    }
    Ok(d)
}

// ---------------------------------------------------------------------------
// Bounded-memory streaming encoders (.safetensors, raw blob, checkpoint delta)
// ---------------------------------------------------------------------------

fn stream_rex_segment<W: Write>(
    src: &mut File,
    p: &PlannedSeg,
    is_rex3: bool,
    prefer_512: bool,
    align: u64,
    wpos: &mut u64,
    pad_total: &mut u64,
    file_hasher: &mut Crc32cHasher,
    dst: &mut W,
) -> Result<(u32, TileEntry), String> {
    let n = usize::try_from(p.shape[0]).map_err(|_| "REX n overflow".to_string())?;
    let k = usize::try_from(p.shape[1]).map_err(|_| "REX k overflow".to_string())?;
    let mode = select_rex_mode(k, is_rex3, prefer_512).ok_or_else(|| "ineligible REX shape".to_string())?;
    let (_, chunk_w, stride_b) = rex_mode_params(mode)?;
    let row_bytes = k * 2;
    let width = if is_rex3 { 7usize } else { 15usize };
    let esc_sz = if is_rex3 { 1usize } else { 4usize };

    // Pass 1: streaming exponent histogram (bounded RAM = 1 row + 2 KiB counts!).
    let mut row_buf = vec![0u8; row_bytes];
    let mut counts = [0u64; 256];
    src.seek(SeekFrom::Start(p.raw_offset)).map_err(|e| e.to_string())?;
    for _ in 0..n {
        src.read_exact(&mut row_buf).map_err(|e| e.to_string())?;
        for c in row_buf.chunks_exact(2) {
            counts[((u16::from_le_bytes([c[0], c[1]]) >> 7) & 0xFF) as usize] += 1;
        }
    }
    let base_exp = best_contig_base(&counts, width);
    let total_elems = (n as u64) * (k as u64);
    let in_rng: u64 = counts[base_exp as usize..base_exp as usize + width].iter().sum();
    let esc_count = total_elems - in_rng;
    let stream_bytes = (n as u64) * ((k / chunk_w) as u64) * (stride_b as u64);
    let off_bytes = ((n as u64) + 1) * 4;
    let est_stored = (REX_HDR_SIZE as u64) + stream_bytes + off_bytes + esc_count * (esc_sz as u64);

    write_pad(dst, wpos, align, pad_total)?;
    let tile_off = *wpos;
    src.seek(SeekFrom::Start(p.raw_offset)).map_err(|e| e.to_string())?;

    let mut raw_hasher = Crc32cHasher::new();
    let mut stored_hasher = Crc32cHasher::new();
    if est_stored >= p.raw_len || esc_count > u32::MAX as u64 || est_stored > u32::MAX as u64 {
        // Automatic zero-overhead raw fallback (e.g. CSPRNG control: 16.00 b/w!).
        for _ in 0..n {
            src.read_exact(&mut row_buf).map_err(|e| e.to_string())?;
            raw_hasher.update(&row_buf);
            stored_hasher.update(&row_buf);
            file_hasher.update(&row_buf);
            dst.write_all(&row_buf).map_err(|e| e.to_string())?;
            *wpos += row_bytes as u64;
        }
        return Ok((
            u32::try_from(n * k).map_err(|_| "tile_elems overflow".to_string())?,
            TileEntry {
                offset: tile_off,
                stored_len: u32::try_from(p.raw_len).map_err(|_| "raw len overflow".to_string())?,
                codec: TileCodec::Raw,
                flags: 0,
                raw_crc32c: raw_hasher.finish(),
                stored_crc32c: stored_hasher.finish(),
            },
        ));
    }

    // Pass 2: stream REX header + row-by-row warp-interleaved stream, then CSR esc_off + escapes.
    let mut hdr = [0u8; REX_HDR_SIZE];
    hdr[0] = mode;
    hdr[1] = base_exp;
    hdr[4..8].copy_from_slice(&(n as u32).to_le_bytes());
    hdr[8..12].copy_from_slice(&(k as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(esc_count as u32).to_le_bytes());
    dst.write_all(&hdr).map_err(|e| e.to_string())?;
    stored_hasher.update(&hdr);
    *wpos += REX_HDR_SIZE as u64;

    let mut row_stream = Vec::with_capacity((k / chunk_w) * stride_b);
    let mut esc_off = Vec::with_capacity(n + 1);
    let mut esc_data = Vec::with_capacity((esc_count as usize).saturating_mul(esc_sz));
    let mut prefix = 0u32;
    for _ in 0..n {
        esc_off.push(prefix);
        src.read_exact(&mut row_buf).map_err(|e| e.to_string())?;
        raw_hasher.update(&row_buf);
        file_hasher.update(&row_buf);
        let added = encode_rex_row(&row_buf, k, is_rex3, chunk_w, base_exp, &mut row_stream, &mut esc_data);
        dst.write_all(&row_stream).map_err(|e| e.to_string())?;
        stored_hasher.update(&row_stream);
        *wpos += row_stream.len() as u64;
        prefix += added;
    }
    esc_off.push(prefix);
    let mut off_buf = Vec::with_capacity((n + 1) * 4);
    for v in esc_off {
        off_buf.extend_from_slice(&v.to_le_bytes());
    }
    dst.write_all(&off_buf).map_err(|e| e.to_string())?;
    stored_hasher.update(&off_buf);
    *wpos += off_buf.len() as u64;
    dst.write_all(&esc_data).map_err(|e| e.to_string())?;
    stored_hasher.update(&esc_data);
    *wpos += esc_data.len() as u64;

    Ok((
        u32::try_from(n * k).map_err(|_| "tile_elems overflow".to_string())?,
        TileEntry {
            offset: tile_off,
            stored_len: est_stored as u32,
            codec: TileCodec::Rex,
            flags: 0,
            raw_crc32c: raw_hasher.finish(),
            stored_crc32c: stored_hasher.finish(),
        },
    ))
}

fn encode_segments_stream<W: Write>(
    src: &mut File,
    mut parent: Option<&mut File>,
    plans: &[PlannedSeg],
    orig_hdr_len: u64,
    orig_file_len: u64,
    orig_hdr_bytes: &[u8],
    flags: u16,
    opts: EncodeOptions,
    delta_mode: Option<DeltaMode>,
    parent_file_len: u64,
    parent_file_crc32c: u32,
    metadata: &[u8],
    dst: &mut W,
) -> Result<EncodeSummary, String> {
    let align = opts.align_bytes as u64;
    let mut sc = CodecScratch::new();
    let mut hdr_enc = Vec::new();
    let hdr_codec = encode_header_bytes(orig_hdr_bytes, &mut sc, &mut hdr_enc);
    let hdr_raw_crc = crc32c(orig_hdr_bytes);
    let hdr_stored_crc = crc32c(&hdr_enc);
    let hdr_stored_off = align_up_u64(HEADER_SIZE as u64, align)?;
    let hdr_stored_len = hdr_enc.len() as u64;

    let file_hdr = serialize_file_header(
        flags,
        opts.align_bytes,
        opts.tile_bytes,
        orig_file_len,
        orig_hdr_len,
        hdr_stored_off,
        hdr_stored_len,
        hdr_codec,
        hdr_raw_crc,
        hdr_stored_crc,
    );
    dst.write_all(&file_hdr).map_err(|e| e.to_string())?;
    let mut wpos = HEADER_SIZE as u64;
    let mut pad_total = 0u64;
    write_pad(dst, &mut wpos, align, &mut pad_total)?;
    dst.write_all(&hdr_enc).map_err(|e| e.to_string())?;
    wpos += hdr_stored_len;

    let mut file_hasher = Crc32cHasher::new();
    file_hasher.update(orig_hdr_bytes);

    src.seek(SeekFrom::Start(orig_hdr_len)).map_err(|e| e.to_string())?;
    if let Some(pf) = parent.as_deref_mut() {
        pf.seek(SeekFrom::Start(orig_hdr_len)).map_err(|e| e.to_string())?;
    }

    let mut raw_buf = Vec::new();
    let mut parent_buf = Vec::new();
    let mut tile_enc = Vec::new();
    let mut segs = Vec::with_capacity(plans.len());
    let mut tiles = Vec::new();
    let mut breakdown = CodecBreakdown::default();

    for p in plans {
        let es = elem_size_opt(p.dtype);
        let rex_cfg = if delta_mode.is_none() && p.dtype == Some(DType::Bf16) && p.shape.len() == 2 && p.raw_len > 0 && p.raw_len <= MAX_SINGLE_MATRIX_BYTES as u64 {
            match opts.profile {
                StorageProfile::ExecRex4 { prefer_512 } => Some((false, prefer_512)),
                StorageProfile::ExecRex3 => Some((true, true)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((is_rex3, prefer_512)) = rex_cfg {
            let k = usize::try_from(p.shape[1]).unwrap_or(0);
            let n = usize::try_from(p.shape[0]).unwrap_or(0);
            if n > 0 && (n as u64) * (k as u64) * 2 == p.raw_len && select_rex_mode(k, is_rex3, prefer_512).is_some() {
                let tile_start = u32::try_from(tiles.len()).map_err(|_| "tile index overflow".to_string())?;
                let (tile_elems, entry) = stream_rex_segment(
                    src, p, is_rex3, prefer_512, align, &mut wpos, &mut pad_total, &mut file_hasher, dst,
                )?;
                breakdown.record(entry.codec, p.raw_len as usize, entry.stored_len as usize);
                tiles.push(entry);
                segs.push(SegmentInfo {
                    kind: p.kind,
                    dtype: p.dtype,
                    dtype_str: p.dtype_str.clone(),
                    name: p.name.clone(),
                    shape: p.shape.clone(),
                    order_idx: p.order_idx,
                    raw_offset: p.raw_offset,
                    raw_len: p.raw_len,
                    tile_start,
                    tile_count: 1,
                    tile_elems,
                });
                continue;
            }
        }
        let tile_elems = ((opts.tile_bytes as usize) / es).max(1);
        let tile_bytes = tile_elems * es;
        let tile_start = u32::try_from(tiles.len()).map_err(|_| "tile index overflow".to_string())?;
        let mut rem = p.raw_len;
        while rem > 0 {
            let take = rem.min(tile_bytes as u64) as usize;
            raw_buf.resize(take, 0);
            src.read_exact(&mut raw_buf).map_err(|e| e.to_string())?;
            file_hasher.update(&raw_buf);

            let (codec, tflags) = if let (Some(dm), Some(pf)) = (delta_mode, parent.as_deref_mut()) {
                parent_buf.resize(take, 0);
                pf.read_exact(&mut parent_buf).map_err(|e| e.to_string())?;
                encode_delta_tile(&raw_buf, &parent_buf, p.dtype, dm, &mut sc, &mut tile_enc)?
            } else {
                let c = encode_tile(&raw_buf, p.dtype, opts.profile, &mut sc, &mut tile_enc)?;
                (c, 0u8)
            };

            write_pad(dst, &mut wpos, align, &mut pad_total)?;
            let off = wpos;
            let raw_crc = crc32c(&raw_buf);
            let stored_crc = crc32c(&tile_enc);
            dst.write_all(&tile_enc).map_err(|e| e.to_string())?;
            wpos += tile_enc.len() as u64;
            breakdown.record(codec, take, tile_enc.len());
            tiles.push(TileEntry {
                offset: off,
                stored_len: u32::try_from(tile_enc.len()).map_err(|_| "tile stored len overflow".to_string())?,
                codec,
                flags: tflags,
                raw_crc32c: raw_crc,
                stored_crc32c: stored_crc,
            });
            if tiles.len() > MAX_TILES {
                return Err("tile count exceeds limit".to_string());
            }
            rem -= take as u64;
        }
        let tile_count = (tiles.len() as u32) - tile_start;
        segs.push(SegmentInfo {
            kind: p.kind,
            dtype: p.dtype,
            dtype_str: p.dtype_str.clone(),
            name: p.name.clone(),
            shape: p.shape.clone(),
            order_idx: p.order_idx,
            raw_offset: p.raw_offset,
            raw_len: p.raw_len,
            tile_start,
            tile_count,
            tile_elems: u32::try_from(tile_elems).map_err(|_| "tile_elems overflow".to_string())?,
        });
    }

    write_pad(dst, &mut wpos, align, &mut pad_total)?;
    let dir_off = wpos;
    let dir_bytes = serialize_directory(&segs, &tiles, parent_file_len, parent_file_crc32c, metadata)?;
    let dir_len = dir_bytes.len() as u64;
    let dir_crc = crc32c(&dir_bytes);
    dst.write_all(&dir_bytes).map_err(|e| e.to_string())?;
    wpos += dir_len;

    let orig_crc = file_hasher.finish();
    let footer = serialize_footer(dir_off, dir_len, dir_crc, orig_crc, orig_file_len, flags);
    dst.write_all(&footer).map_err(|e| e.to_string())?;
    wpos += FOOTER_SIZE as u64;
    dst.flush().map_err(|e| e.to_string())?;

    let tensor_count = segs.iter().filter(|s| s.kind != SegKind::Gap).count();
    Ok(EncodeSummary {
        orig_bytes: orig_file_len,
        archive_bytes: wpos,
        orig_crc32c: orig_crc,
        tensor_count,
        tile_count: tiles.len(),
        header_stored_bytes: hdr_stored_len,
        dir_bytes: dir_len,
        align_pad_bytes: pad_total,
        codecs: breakdown,
    })
}

fn read_safetensors_plan(src: &mut File) -> Result<(u64, u64, Vec<u8>, Vec<PlannedSeg>), String> {
    let file_len = src.metadata().map_err(|e| e.to_string())?.len();
    if file_len < 16 {
        return Err("safetensors file too small".to_string());
    }
    let mut len_buf = [0u8; 8];
    src.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    src.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
    let json_len = usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| "hdr len overflow".to_string())?;
    if json_len < 2 || json_len > MAX_HEADER_BYTES {
        return Err("safetensors JSON header size out of bounds".to_string());
    }
    let data_off = 8u64.checked_add(json_len as u64).ok_or_else(|| "data_off overflow".to_string())?;
    if data_off > file_len {
        return Err("safetensors JSON header truncated".to_string());
    }
    let mut hdr_bytes = vec![0u8; 8 + json_len];
    hdr_bytes[..8].copy_from_slice(&len_buf);
    src.read_exact(&mut hdr_bytes[8..]).map_err(|e| e.to_string())?;
    let plans = parse_safetensors_header(&hdr_bytes[8..], data_off, file_len)?;
    Ok((data_off, file_len, hdr_bytes, plans))
}

/// Stream-encodes a `.safetensors` file to a `PLW\x01` archive using strictly bounded RAM.
pub fn encode_safetensors_file(
    src_path: &Path,
    dst_path: &Path,
    opts: EncodeOptions,
    metadata: &[u8],
) -> Result<EncodeSummary, String> {
    validate_options(&opts)?;
    let mut src = File::open(src_path).map_err(|e| e.to_string())?;
    let (data_off, file_len, hdr_bytes, plans) = read_safetensors_plan(&mut src)?;
    let out_file = File::create(dst_path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, out_file);
    let summary = encode_segments_stream(
        &mut src,
        None,
        &plans,
        data_off,
        file_len,
        &hdr_bytes,
        FLAG_SAFETENSORS,
        opts,
        None,
        0,
        0,
        metadata,
        &mut writer,
    )?;
    writer.into_inner().map_err(|e| e.to_string())?.sync_data().map_err(|e| e.to_string())?;
    Ok(summary)
}

/// Stream-encodes a raw single tensor or opaque blob file into `PLW\x01`.
pub fn encode_raw_file(
    src_path: &Path,
    dst_path: &Path,
    dtype: Option<DType>,
    opts: EncodeOptions,
    metadata: &[u8],
) -> Result<EncodeSummary, String> {
    validate_options(&opts)?;
    let mut src = File::open(src_path).map_err(|e| e.to_string())?;
    let file_len = src.metadata().map_err(|e| e.to_string())?.len();
    if let Some(dt) = dtype {
        if file_len % (dt.elem_size() as u64) != 0 {
            return Err("raw tensor file length misaligned with dtype".to_string());
        }
    }
    let plans = vec![PlannedSeg {
        kind: if dtype.is_some() { SegKind::Tensor } else { SegKind::OpaqueTensor },
        dtype,
        dtype_str: dtype
            .map(|d| match d {
                DType::Bf16 => "BF16",
                DType::Fp16 => "F16",
                DType::Fp32 => "F32",
                DType::Fp64 => "F64",
            })
            .unwrap_or("U8")
            .to_string(),
        name: "data".to_string(),
        shape: vec![file_len / (elem_size_opt(dtype) as u64)],
        order_idx: 0,
        raw_offset: 0,
        raw_len: file_len,
    }];
    let out_file = File::create(dst_path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, out_file);
    let summary = encode_segments_stream(
        &mut src,
        None,
        &plans,
        0,
        file_len,
        &[],
        FLAG_RAW_BLOB,
        opts,
        None,
        0,
        0,
        metadata,
        &mut writer,
    )?;
    writer.into_inner().map_err(|e| e.to_string())?.sync_data().map_err(|e| e.to_string())?;
    Ok(summary)
}

fn stream_file_crc32c(f: &mut File) -> Result<(u64, u32), String> {
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut hasher = Crc32cHasher::new();
    let mut buf = vec![0u8; IO_BUF_BYTES];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hasher.finish()))
}

/// Stream-encodes a `.safetensors` checkpoint delta against an identical-layout parent `.safetensors` file.
pub fn encode_safetensors_delta_file(
    cur_path: &Path,
    parent_path: &Path,
    dst_path: &Path,
    mode: DeltaMode,
    opts: EncodeOptions,
    metadata: &[u8],
) -> Result<EncodeSummary, String> {
    validate_options(&opts)?;
    let mut cur = File::open(cur_path).map_err(|e| e.to_string())?;
    let mut parent = File::open(parent_path).map_err(|e| e.to_string())?;
    let (data_off, file_len, hdr_bytes, plans) = read_safetensors_plan(&mut cur)?;
    let (p_off, p_len, _p_hdr, p_plans) = read_safetensors_plan(&mut parent)?;
    // Allow differing JSON __metadata__ (e.g. step/timestamp) as long as header byte length and tensor layout match.
    if p_off != data_off || p_len != file_len || p_plans.len() != plans.len() {
        return Err("delta parent safetensors layout mismatch".to_string());
    }
    for (a, b) in plans.iter().zip(p_plans.iter()) {
        if a.kind != b.kind || a.name != b.name || a.raw_offset != b.raw_offset || a.raw_len != b.raw_len || a.dtype != b.dtype {
            return Err("delta parent tensor layout mismatch".to_string());
        }
    }
    let (parent_len, parent_crc) = stream_file_crc32c(&mut parent)?;
    let out_file = File::create(dst_path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, out_file);
    let summary = encode_segments_stream(
        &mut cur,
        Some(&mut parent),
        &plans,
        data_off,
        file_len,
        &hdr_bytes,
        FLAG_SAFETENSORS | FLAG_HAS_DELTA,
        opts,
        Some(mode),
        parent_len,
        parent_crc,
        metadata,
        &mut writer,
    )?;
    writer.into_inner().map_err(|e| e.to_string())?.sync_data().map_err(|e| e.to_string())?;
    Ok(summary)
}

// ---------------------------------------------------------------------------
// O(1) random-access reader & strictly bounded streaming decoder
// ---------------------------------------------------------------------------

pub struct LivingReader {
    file: File,
    pub header: LivingHeader,
    pub segments: Vec<SegmentInfo>,
    pub tiles: Vec<TileEntry>,
    name_to_seg: HashMap<String, usize>,
    scratch: Vec<u8>,
}

impl LivingReader {
    /// Opens a `PLW\x01` archive, verifying header, footer, directory CRC32C, and layout bounds.
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        if file_len < (HEADER_SIZE + FOOTER_SIZE) as u64 {
            return Err("PLW file too small".to_string());
        }

        let mut h = [0u8; HEADER_SIZE];
        read_exact_at(&mut file, 0, &mut h)?;
        if &h[0..4] != MAGIC_LIVING {
            return Err("bad PLW magic".to_string());
        }
        let version = u16::from_le_bytes([h[4], h[5]]);
        let flags = u16::from_le_bytes([h[6], h[7]]);
        if version != FORMAT_VERSION {
            return Err(format!("unsupported PLW version {version}"));
        }
        if flags & !(FLAG_SAFETENSORS | FLAG_HAS_DELTA | FLAG_RAW_BLOB) != 0 {
            return Err("unknown PLW header flags".to_string());
        }
        if h[49..52] != [0, 0, 0] {
            return Err("nonzero PLW header reserved bytes".to_string());
        }
        let hdr_crc = u32::from_le_bytes([h[60], h[61], h[62], h[63]]);
        if crc32c(&h[0..60]) != hdr_crc {
            return Err("PLW header CRC32C mismatch".to_string());
        }
        let align_bytes = u32::from_le_bytes([h[8], h[9], h[10], h[11]]);
        let default_tile_bytes = u32::from_le_bytes([h[12], h[13], h[14], h[15]]);
        if !align_bytes.is_power_of_two() || !(16..=4096).contains(&align_bytes) {
            return Err("invalid PLW align_bytes".to_string());
        }
        if default_tile_bytes < 64 || (default_tile_bytes as usize) > MAX_TILE_BYTES {
            return Err("invalid PLW default_tile_bytes".to_string());
        }
        let orig_file_len = u64::from_le_bytes(h[16..24].try_into().map_err(|_| "hdr".to_string())?);
        let orig_hdr_len = u64::from_le_bytes(h[24..32].try_into().map_err(|_| "hdr".to_string())?);
        let hdr_stored_off = u64::from_le_bytes(h[32..40].try_into().map_err(|_| "hdr".to_string())?);
        let hdr_stored_len = u64::from_le_bytes(h[40..48].try_into().map_err(|_| "hdr".to_string())?);
        let hdr_codec = h[48];
        let hdr_raw_crc32c = u32::from_le_bytes([h[52], h[53], h[54], h[55]]);
        let hdr_stored_crc32c = u32::from_le_bytes([h[56], h[57], h[58], h[59]]);
        if orig_hdr_len > orig_file_len || orig_hdr_len > (MAX_HEADER_BYTES as u64 + 8) {
            return Err("PLW orig_hdr_len out of bounds".to_string());
        }

        let mut f = [0u8; FOOTER_SIZE];
        read_exact_at(&mut file, file_len - FOOTER_SIZE as u64, &mut f)?;
        if &f[44..48] != FOOTER_MAGIC {
            return Err("bad PLW footer magic (truncated or corrupt write)".to_string());
        }
        let f_crc = u32::from_le_bytes([f[40], f[41], f[42], f[43]]);
        if crc32c(&f[0..40]) != f_crc {
            return Err("PLW footer CRC32C mismatch".to_string());
        }
        if f[32..36] != [0, 0, 0, 0] {
            return Err("nonzero PLW footer reserved bytes".to_string());
        }
        let dir_off = u64::from_le_bytes(f[0..8].try_into().map_err(|_| "ftr".to_string())?);
        let dir_len = u64::from_le_bytes(f[8..16].try_into().map_err(|_| "ftr".to_string())?);
        let dir_crc = u32::from_le_bytes([f[16], f[17], f[18], f[19]]);
        let orig_file_crc32c = u32::from_le_bytes([f[20], f[21], f[22], f[23]]);
        let f_orig_len = u64::from_le_bytes(f[24..32].try_into().map_err(|_| "ftr".to_string())?);
        let f_ver = u16::from_le_bytes([f[36], f[37]]);
        let f_flags = u16::from_le_bytes([f[38], f[39]]);
        if f_orig_len != orig_file_len || f_ver != version || f_flags != flags {
            return Err("PLW header/footer mismatch".to_string());
        }
        let align = align_bytes as u64;
        if hdr_stored_off != align_up_u64(HEADER_SIZE as u64, align)?
            || dir_off & (align - 1) != 0
            || dir_len > MAX_DIR_BYTES as u64
            || dir_off.checked_add(dir_len) != Some(file_len - FOOTER_SIZE as u64)
        {
            return Err("PLW directory bounds or alignment invalid".to_string());
        }
        let payload_start = hdr_stored_off
            .checked_add(hdr_stored_len)
            .ok_or_else(|| "PLW hdr end overflow".to_string())?;
        if payload_start > dir_off {
            return Err("PLW stored header overlaps directory".to_string());
        }

        let mut dir_bytes = vec![0u8; dir_len as usize];
        read_exact_at(&mut file, dir_off, &mut dir_bytes)?;
        if crc32c(&dir_bytes) != dir_crc {
            return Err("PLW directory CRC32C mismatch".to_string());
        }

        let mut p = 0usize;
        let seg_count = read_u32_le(&dir_bytes, &mut p)? as usize;
        let tile_count = read_u32_le(&dir_bytes, &mut p)? as usize;
        let _tensor_count = read_u32_le(&dir_bytes, &mut p)?;
        let dir_flags = read_u32_le(&dir_bytes, &mut p)?;
        if dir_flags != 0 || seg_count > MAX_SEGMENTS || tile_count > MAX_TILES {
            return Err("PLW directory counts or flags invalid".to_string());
        }
        let parent_file_len = read_u64_le(&dir_bytes, &mut p)?;
        let parent_file_crc32c = read_u32_le(&dir_bytes, &mut p)?;
        let meta_len = read_u32_le(&dir_bytes, &mut p)? as usize;
        if meta_len > MAX_META_BYTES {
            return Err("PLW metadata exceeds limit".to_string());
        }
        let meta_end = p.checked_add(meta_len).ok_or_else(|| "meta overflow".to_string())?;
        let metadata = dir_bytes.get(p..meta_end).ok_or_else(|| "truncated metadata".to_string())?.to_vec();
        p = meta_end;

        let mut segments = Vec::with_capacity(seg_count);
        let mut name_to_seg = HashMap::new();
        let mut expected_off = orig_hdr_len;
        let mut expected_tile = 0u32;
        for si in 0..seg_count {
            let kind = SegKind::from_u8(read_u8_at(&dir_bytes, &mut p)?)?;
            let dtype = dtype_from_u8(read_u8_at(&dir_bytes, &mut p)?)?;
            let ndim = read_u8_at(&dir_bytes, &mut p)? as usize;
            let res = read_u8_at(&dir_bytes, &mut p)?;
            if res != 0 || ndim > MAX_NDIM {
                return Err("invalid PLW segment flags or ndim".to_string());
            }
            let order_idx = read_u32_le(&dir_bytes, &mut p)?;
            let raw_offset = read_u64_le(&dir_bytes, &mut p)?;
            let raw_len = read_u64_le(&dir_bytes, &mut p)?;
            let tile_start = read_u32_le(&dir_bytes, &mut p)?;
            let tile_count_s = read_u32_le(&dir_bytes, &mut p)?;
            let tile_elems = read_u32_le(&dir_bytes, &mut p)?;
            let name_len = read_u32_le(&dir_bytes, &mut p)? as usize;
            if name_len > MAX_TENSOR_NAME {
                return Err("PLW segment name exceeds limit".to_string());
            }
            let name_end = p.checked_add(name_len).ok_or_else(|| "name overflow".to_string())?;
            let name = std::str::from_utf8(dir_bytes.get(p..name_end).ok_or_else(|| "truncated name".to_string())?)
                .map_err(|_| "invalid UTF-8 tensor name".to_string())?
                .to_string();
            p = name_end;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u64_le(&dir_bytes, &mut p)?);
            }
            let ds_len = read_u8_at(&dir_bytes, &mut p)? as usize;
            let ds_end = p.checked_add(ds_len).ok_or_else(|| "dtype_str overflow".to_string())?;
            let dtype_str = std::str::from_utf8(dir_bytes.get(p..ds_end).ok_or_else(|| "truncated dtype_str".to_string())?)
                .map_err(|_| "invalid UTF-8 dtype_str".to_string())?
                .to_string();
            p = ds_end;

            if raw_offset != expected_off {
                return Err("PLW segments not contiguous".to_string());
            }
            expected_off = expected_off.checked_add(raw_len).ok_or_else(|| "seg offset overflow".to_string())?;
            let es = elem_size_opt(dtype) as u64;
            let max_tb = if tile_count_s == 1 && dtype == Some(DType::Bf16) && shape.len() == 2 {
                MAX_SINGLE_MATRIX_BYTES as u64
            } else {
                MAX_TILE_BYTES as u64
            };
            if raw_len % es != 0 || tile_elems == 0 || (tile_elems as u64) * es > max_tb {
                return Err("PLW segment alignment or tile_elems invalid".to_string());
            }
            let expected_tc = raw_len.div_ceil((tile_elems as u64) * es);
            if tile_start != expected_tile || tile_count_s as u64 != expected_tc {
                return Err("PLW segment tile index mismatch".to_string());
            }
            expected_tile = expected_tile.checked_add(tile_count_s).ok_or_else(|| "tile sum overflow".to_string())?;
            if kind != SegKind::Gap {
                if name_to_seg.insert(name.clone(), si).is_some() {
                    return Err("duplicate tensor name in PLW directory".to_string());
                }
            }
            segments.push(SegmentInfo {
                kind,
                dtype,
                dtype_str,
                name,
                shape,
                order_idx,
                raw_offset,
                raw_len,
                tile_start,
                tile_count: tile_count_s,
                tile_elems,
            });
        }
        if expected_off != orig_file_len || expected_tile as usize != tile_count {
            return Err("PLW directory totals mismatch".to_string());
        }

        let mut tiles = Vec::with_capacity(tile_count);
        let mut cursor = payload_start;
        for _ in 0..tile_count {
            let offset = read_u64_le(&dir_bytes, &mut p)?;
            let stored_len = read_u32_le(&dir_bytes, &mut p)?;
            let codec = TileCodec::from_u8(read_u8_at(&dir_bytes, &mut p)?)?;
            let tflags = read_u8_at(&dir_bytes, &mut p)?;
            let res = read_u16_le(&dir_bytes, &mut p)?;
            let raw_crc32c = read_u32_le(&dir_bytes, &mut p)?;
            let stored_crc32c = read_u32_le(&dir_bytes, &mut p)?;
            if res != 0 || tflags & !TILE_FLAG_DELTA != 0 {
                return Err("invalid PLW tile flags or reserved bytes".to_string());
            }
            let expected_tile_off = align_up_u64(cursor, align)?;
            if offset != expected_tile_off
                || offset.checked_add(stored_len as u64).filter(|&end| end <= dir_off).is_none()
            {
                return Err("PLW tile offset or span invalid".to_string());
            }
            cursor = offset + stored_len as u64;
            tiles.push(TileEntry {
                offset,
                stored_len,
                codec,
                flags: tflags,
                raw_crc32c,
                stored_crc32c,
            });
        }
        if p != dir_bytes.len() {
            return Err("trailing bytes in PLW directory".to_string());
        }

        Ok(Self {
            file,
            header: LivingHeader {
                version,
                flags,
                align_bytes,
                default_tile_bytes,
                orig_file_len,
                orig_hdr_len,
                hdr_stored_off,
                hdr_stored_len,
                hdr_codec,
                hdr_raw_crc32c,
                hdr_stored_crc32c,
                orig_file_crc32c,
                dir_off,
                dir_len,
                parent_file_len,
                parent_file_crc32c,
                metadata,
            },
            segments,
            tiles,
            name_to_seg,
            scratch: Vec::new(),
        })
    }

    pub fn tensor_info(&self, name: &str) -> Option<&SegmentInfo> {
        self.name_to_seg.get(name).map(|&i| &self.segments[i])
    }

    pub fn read_raw_header(&mut self) -> Result<Vec<u8>, String> {
        let len = self.header.hdr_stored_len as usize;
        self.scratch.resize(len, 0);
        read_exact_at(&mut self.file, self.header.hdr_stored_off, &mut self.scratch)?;
        if crc32c(&self.scratch) != self.header.hdr_stored_crc32c {
            return Err("PLW stored header CRC32C mismatch".to_string());
        }
        let decoded = decode_header_bytes(&self.scratch, self.header.hdr_codec, self.header.orig_hdr_len as usize)?;
        if crc32c(&decoded) != self.header.hdr_raw_crc32c {
            return Err("PLW decoded header CRC32C mismatch".to_string());
        }
        Ok(decoded)
    }

    fn tile_raw_len(&self, seg: &SegmentInfo, local_tile: usize) -> usize {
        let tile_bytes = (seg.tile_elems as u64) * (elem_size_opt(seg.dtype) as u64);
        let start = (local_tile as u64) * tile_bytes;
        seg.raw_len.saturating_sub(start).min(tile_bytes) as usize
    }

    /// Reads the raw stored tile bytes (e.g. for direct upload to Metal GPU without CPU decoding!).
    pub fn read_encoded_tile(&mut self, name: &str, local_tile: usize, out: &mut Vec<u8>) -> Result<TileEntry, String> {
        let si = *self.name_to_seg.get(name).ok_or_else(|| format!("tensor not found: {name}"))?;
        let seg = &self.segments[si];
        if local_tile >= seg.tile_count as usize {
            return Err("tile index out of range".to_string());
        }
        let entry = self.tiles[seg.tile_start as usize + local_tile];
        out.resize(entry.stored_len as usize, 0);
        read_exact_at(&mut self.file, entry.offset, out)?;
        if crc32c(out) != entry.stored_crc32c {
            return Err("PLW tile stored CRC32C mismatch".to_string());
        }
        Ok(entry)
    }

    /// Decodes a range of tiles `[tile_start..tile_end)` of tensor `name` into a caller-reusable buffer.
    pub fn decode_tile_range(
        &mut self,
        name: &str,
        tile_start: usize,
        tile_end: usize,
        mut parent: Option<&mut File>,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let si = *self.name_to_seg.get(name).ok_or_else(|| format!("tensor not found: {name}"))?;
        let seg = self.segments[si].clone();
        if tile_start > tile_end || tile_end > seg.tile_count as usize {
            return Err("tile range out of bounds".to_string());
        }
        let tile_bytes = (seg.tile_elems as u64) * (elem_size_opt(seg.dtype) as u64);
        let mut total = 0usize;
        for lt in tile_start..tile_end {
            total += self.tile_raw_len(&seg, lt);
        }
        out.clear();
        out.reserve(total);
        let mut tile_out = Vec::new();
        let mut parent_buf = Vec::new();
        for lt in tile_start..tile_end {
            let entry = self.tiles[seg.tile_start as usize + lt];
            let expected = self.tile_raw_len(&seg, lt);
            self.scratch.resize(entry.stored_len as usize, 0);
            read_exact_at(&mut self.file, entry.offset, &mut self.scratch)?;
            let parent_slice = if (entry.flags & TILE_FLAG_DELTA) != 0 {
                let pf = parent.as_deref_mut().ok_or_else(|| "delta archive requires parent file".to_string())?;
                parent_buf.resize(expected, 0);
                read_exact_at(pf, seg.raw_offset + (lt as u64) * tile_bytes, &mut parent_buf)?;
                Some(parent_buf.as_slice())
            } else {
                None
            };
            decode_tile_into(&self.scratch, &entry, expected, seg.dtype, parent_slice, &mut tile_out)?;
            out.extend_from_slice(&tile_out);
        }
        Ok(())
    }

    /// Decodes a single named tensor into caller-reusable `out` with O(1) seek & zero full-model RAM.
    pub fn decode_tensor(&mut self, name: &str, parent: Option<&mut File>, out: &mut Vec<u8>) -> Result<(), String> {
        let tc = self.tensor_info(name).ok_or_else(|| format!("tensor not found: {name}"))?.tile_count as usize;
        self.decode_tile_range(name, 0, tc, parent, out)
    }

    /// Streams the entire original file byte-for-byte to `dst_path` using strictly bounded RAM.
    /// Verifies parent CRC32C (if delta) and full restored file CRC32C!
    pub fn restore_to_file(&mut self, dst_path: &Path, parent_path: Option<&Path>) -> Result<u32, String> {
        let mut parent_file = if (self.header.flags & FLAG_HAS_DELTA) != 0 {
            let pp = parent_path.ok_or_else(|| "delta archive requires parent_path".to_string())?;
            let mut pf = File::open(pp).map_err(|e| e.to_string())?;
            let (plen, pcrc) = stream_file_crc32c(&mut pf)?;
            if plen != self.header.parent_file_len || pcrc != self.header.parent_file_crc32c {
                return Err("delta parent file length or CRC32C mismatch".to_string());
            }
            Some(pf)
        } else {
            None
        };

        let out_file = File::create(dst_path).map_err(|e| e.to_string())?;
        let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, out_file);
        let mut hasher = Crc32cHasher::new();

        let hdr = self.read_raw_header()?;
        writer.write_all(&hdr).map_err(|e| e.to_string())?;
        hasher.update(&hdr);

        let mut tile_out = Vec::new();
        let mut parent_buf = Vec::new();
        let segs = self.segments.clone();
        for seg in &segs {
            let tile_bytes = (seg.tile_elems as u64) * (elem_size_opt(seg.dtype) as u64);
            for lt in 0..seg.tile_count as usize {
                let entry = self.tiles[seg.tile_start as usize + lt];
                let expected = self.tile_raw_len(seg, lt);
                self.scratch.resize(entry.stored_len as usize, 0);
                read_exact_at(&mut self.file, entry.offset, &mut self.scratch)?;
                let parent_slice = if (entry.flags & TILE_FLAG_DELTA) != 0 {
                    let pf = parent_file.as_mut().ok_or_else(|| "missing parent for delta tile".to_string())?;
                    parent_buf.resize(expected, 0);
                    read_exact_at(pf, seg.raw_offset + (lt as u64) * tile_bytes, &mut parent_buf)?;
                    Some(parent_buf.as_slice())
                } else {
                    None
                };
                decode_tile_into(&self.scratch, &entry, expected, seg.dtype, parent_slice, &mut tile_out)?;
                writer.write_all(&tile_out).map_err(|e| e.to_string())?;
                hasher.update(&tile_out);
            }
        }
        writer.flush().map_err(|e| e.to_string())?;
        let file = writer.into_inner().map_err(|e| e.to_string())?;
        file.sync_data().map_err(|e| e.to_string())?;

        let final_crc = hasher.finish();
        if final_crc != self.header.orig_file_crc32c {
            return Err("PLW full restored file CRC32C mismatch".to_string());
        }
        Ok(final_crc)
    }
}
