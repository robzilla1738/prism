//! Prism LZX (`.pzs` version 3): an LZ77 + Huffman stream codec built for
//! fast, table-driven decoding.
//!
//! Frame:
//! ```text
//! frame  := "PZS" 0x02  window_log:u8  flags:u8  content_size:varint  block*
//! block  := header:varint  body
//! header := (size << 3) | (last << 2) | type     type: 0 raw, 1 rle, 2 compressed
//! ```
//! A compressed block holds up to 128 KiB of output (`raw_size` varint
//! first), a literal section and a sequence section. Matches may reach back
//! `1 << window_log` bytes into earlier blocks.
//!
//! With flag bit 0 set the frame is segmented, so it can be encoded and
//! decoded on several threads:
//! ```text
//! after content_size: seg_log:u8  seg_csize:varint * nseg  (block* last)*nseg
//! ```
//! Segment k holds output bytes `k << seg_log ..` and its matches stay
//! inside it. Every segment but the last ends with a raw block of at least
//! 64 bytes, so a decoder's wild copies in one segment never reach the next.

pub mod bits;
pub mod huff;
pub mod seq;
pub mod enc;
pub mod dec;
pub mod opt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Corrupt(&'static str),
    TooLarge,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Corrupt(s) => write!(f, "corrupt LZX stream: {s}"),
            Error::TooLarge => write!(f, "LZX stream exceeds size limit"),
        }
    }
}
impl std::error::Error for Error {}

pub const MAGIC: [u8; 4] = *b"PZS\x03";
pub const BLOCK_MAX: usize = 128 * 1024;
pub const MIN_WINDOW_LOG: u8 = 10;
pub const MAX_WINDOW_LOG: u8 = 30;
/// Frame flag: the frame is split into independently decodable segments.
pub const FLAG_SEGMENTED: u8 = 1;
/// Allowed segment sizes, as a power of two.
pub const SEG_LOG_MIN: u32 = 17;
pub const SEG_LOG_MAX: u32 = 30;

pub fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let b = *data.get(*pos).ok_or(Error::Corrupt("truncated varint"))?;
        *pos += 1;
        if shift >= 64 {
            return Err(Error::Corrupt("varint overflow"));
        }
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

pub use dec::{decompress, decompress_into, decompress_into_mt};
pub use enc::{compress, compress_mt, compress_segmented, compress_with, parse_blocks, Params, Seq};
