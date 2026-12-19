//! Prism stream format (`.pzs`): a single-stream codec in the spirit of gzip,
//! Brotli and zstd, built on the same verified DAG frames as `.pzm` archives.
//!
//! Layout (all integers LEB128 varints unless noted):
//!
//! ```text
//! stream  := "PZS" 0x01  flags:u8  block_log:u8  block*  end
//! block   := raw_len (>= 1)  frame_len  frame[frame_len]  crc32_le(raw):u32
//! end     := 0x00  total_len  crc32_le(all raw bytes):u32
//! ```
//!
//! Every `frame` is an ordinary Prism cluster frame (a `DagRecipe` followed by
//! its payload) and is checked by the DAG verifier before it runs, so a hostile
//! stream cannot loop, recurse, or ask for more than `1 << block_log` bytes of
//! output per block. Blocks are independent, which makes the format seekable at
//! block boundaries and lets both sides use every core. Memory is bounded by
//! the block size on both sides: the decoder holds one block at a time and the
//! encoder holds one batch of blocks per worker.
//!
//! `flags` is reserved and must be zero. `block_log` is between
//! [`MIN_BLOCK_LOG`] and [`MAX_BLOCK_LOG`].

use std::io::{self, Read, Write};
use std::thread;

use prism_isa::{crc32_ieee, crc32_update, write_varint};

use crate::{classify_payload, encode_optimal_cluster_frame, StreamClass};

/// Stream magic: `PZS` and format version 1.
pub const STREAM_MAGIC: [u8; 4] = *b"PZS\x01";
/// Smallest block size, 64 KiB.
pub const MIN_BLOCK_LOG: u8 = 16;
/// Largest block size, 64 MiB.
pub const MAX_BLOCK_LOG: u8 = 26;

/// Settings for [`StreamEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamOptions {
    /// 1 (fastest) to 9 (smallest), like the archive levels.
    pub level: u8,
    /// Block size as a power of two; `None` picks one from the level.
    pub block_log: Option<u8>,
    /// Worker threads; `0` uses every available core.
    pub workers: usize,
}

impl Default for StreamOptions {
    fn default() -> Self {
        StreamOptions { level: 6, block_log: None, workers: 0 }
    }
}

/// Match-finder effort per level, shared with the archive packer.
pub fn chain_limit_for_level(level: u8) -> usize {
    match level.clamp(1, 9) {
        1..=2 => 8,
        3 => 16,
        4..=5 => 32,
        6 => 48,
        7 => 80,
        8 => 112,
        _ => 144,
    }
}

fn default_block_log(level: u8) -> u8 {
    match level.clamp(1, 9) {
        1..=3 => 20, // 1 MiB
        4..=6 => 22, // 4 MiB
        _ => 23,     // 8 MiB
    }
}

/// Compresses one block into a verified Prism frame.
pub fn encode_block(raw: &[u8], level: u8) -> Vec<u8> {
    let level = level.clamp(1, 9);
    let class = classify_payload(raw, "");
    let class = match class {
        // A standalone stream has no peeling context; treat any class that
        // needs side information as generic bytes.
        StreamClass::JpegDctGrid | StreamClass::ImagePixels => StreamClass::ProseAndCode,
        c => c,
    };
    encode_optimal_cluster_frame(raw, class, None, &[raw.len()], &[None], level, chain_limit_for_level(level))
}

/// Streaming encoder: write bytes in, a `.pzs` stream comes out of `inner`.
/// Call [`StreamEncoder::finish`] to write the end marker.
pub struct StreamEncoder<W: Write> {
    inner: W,
    level: u8,
    block_size: usize,
    workers: usize,
    pending: Vec<Vec<u8>>,
    current: Vec<u8>,
    total_len: u64,
    total_crc: u32,
}

impl<W: Write> StreamEncoder<W> {
    pub fn new(mut inner: W, opts: StreamOptions) -> io::Result<Self> {
        let level = opts.level.clamp(1, 9);
        let block_log = opts.block_log.unwrap_or_else(|| default_block_log(level));
        if !(MIN_BLOCK_LOG..=MAX_BLOCK_LOG).contains(&block_log) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "block_log out of range"));
        }
        let workers = if opts.workers == 0 {
            thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
        } else {
            opts.workers
        };
        inner.write_all(&STREAM_MAGIC)?;
        inner.write_all(&[0, block_log])?;
        let block_size = 1usize << block_log;
        Ok(StreamEncoder {
            inner,
            level,
            block_size,
            workers,
            pending: Vec::new(),
            current: Vec::with_capacity(block_size),
            total_len: 0,
            total_crc: 0,
        })
    }

    fn flush_pending(&mut self) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let blocks = std::mem::take(&mut self.pending);
        let level = self.level;
        let frames: Vec<Vec<u8>> = if blocks.len() == 1 || self.workers == 1 {
            blocks.iter().map(|b| encode_block(b, level)).collect()
        } else {
            thread::scope(|s| {
                let handles: Vec<_> =
                    blocks.iter().map(|b| s.spawn(move || encode_block(b, level))).collect();
                handles.into_iter().map(|h| h.join().expect("encoder thread panicked")).collect()
            })
        };
        let mut hdr = Vec::with_capacity(16);
        for (raw, frame) in blocks.iter().zip(frames) {
            hdr.clear();
            write_varint(raw.len() as u64, &mut hdr);
            write_varint(frame.len() as u64, &mut hdr);
            self.inner.write_all(&hdr)?;
            self.inner.write_all(&frame)?;
            self.inner.write_all(&crc32_ieee(raw).to_le_bytes())?;
            self.total_crc = crc32_update(self.total_crc, raw);
            self.total_len += raw.len() as u64;
        }
        Ok(())
    }

    fn push_block(&mut self) -> io::Result<()> {
        let full = std::mem::replace(&mut self.current, Vec::with_capacity(self.block_size));
        self.pending.push(full);
        if self.pending.len() >= self.workers {
            self.flush_pending()?;
        }
        Ok(())
    }

    /// Writes any buffered data and the end marker, and returns `inner`.
    pub fn finish(mut self) -> io::Result<W> {
        if !self.current.is_empty() {
            let last = std::mem::take(&mut self.current);
            self.pending.push(last);
        }
        self.flush_pending()?;
        let mut end = vec![0u8];
        write_varint(self.total_len, &mut end);
        end.extend_from_slice(&self.total_crc.to_le_bytes());
        self.inner.write_all(&end)?;
        self.inner.flush()?;
        Ok(self.inner)
    }
}

impl<W: Write> Write for StreamEncoder<W> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let n = buf.len();
        while !buf.is_empty() {
            let room = self.block_size - self.current.len();
            let take = room.min(buf.len());
            self.current.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.current.len() == self.block_size {
                self.push_block()?;
            }
        }
        Ok(n)
    }

    /// Data is only emitted in whole blocks; `flush` forwards to `inner` without
    /// cutting the current block short.
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn bad(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn read_varint_io<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut v: u64 = 0;
    for i in 0..10 {
        let mut b = [0u8; 1];
        r.read_exact(&mut b)?;
        let byte = b[0];
        if i == 9 && byte > 1 {
            return Err(bad("varint overflow"));
        }
        v |= ((byte & 0x7F) as u64) << (7 * i);
        if byte & 0x80 == 0 {
            if i > 0 && byte == 0 {
                return Err(bad("overlong varint"));
            }
            return Ok(v);
        }
    }
    Err(bad("varint overflow"))
}

/// Streaming decoder: reads a `.pzs` stream from `inner` and yields the
/// original bytes. Every block is checked against its CRC-32, and the end
/// marker against the total length and whole-stream CRC-32. Trailing bytes
/// after the end marker are left unread in `inner`.
pub struct StreamDecoder<R: Read> {
    inner: R,
    max_block: usize,
    out: Vec<u8>,
    pos: usize,
    total_len: u64,
    total_crc: u32,
    done: bool,
}

impl<R: Read> StreamDecoder<R> {
    pub fn new(mut inner: R) -> io::Result<Self> {
        let mut head = [0u8; 6];
        inner.read_exact(&mut head)?;
        if head[..4] != STREAM_MAGIC {
            return Err(bad("not a Prism stream"));
        }
        if head[4] != 0 {
            return Err(bad("unknown stream flags"));
        }
        if !(MIN_BLOCK_LOG..=MAX_BLOCK_LOG).contains(&head[5]) {
            return Err(bad("block size out of range"));
        }
        Ok(StreamDecoder {
            inner,
            max_block: 1usize << head[5],
            out: Vec::new(),
            pos: 0,
            total_len: 0,
            total_crc: 0,
            done: false,
        })
    }

    fn next_block(&mut self) -> io::Result<bool> {
        let raw_len = read_varint_io(&mut self.inner)?;
        if raw_len == 0 {
            let total = read_varint_io(&mut self.inner)?;
            let mut crc = [0u8; 4];
            self.inner.read_exact(&mut crc)?;
            if total != self.total_len || u32::from_le_bytes(crc) != self.total_crc {
                return Err(bad("stream length or checksum mismatch"));
            }
            self.done = true;
            return Ok(false);
        }
        if raw_len > self.max_block as u64 {
            return Err(bad("block larger than the stream's block size"));
        }
        let frame_len = read_varint_io(&mut self.inner)?;
        // A frame never needs to be much larger than its block: Identity
        // frames add a few bytes of recipe.
        if frame_len > raw_len + 4096 {
            return Err(bad("frame larger than its block"));
        }
        let mut frame = vec![0u8; frame_len as usize];
        self.inner.read_exact(&mut frame)?;
        let mut crc = [0u8; 4];
        self.inner.read_exact(&mut crc)?;
        let raw = prism_vm::execute_cluster_frame(&frame).map_err(|_| bad("corrupt block"))?;
        if raw.len() as u64 != raw_len || crc32_ieee(&raw) != u32::from_le_bytes(crc) {
            return Err(bad("block length or checksum mismatch"));
        }
        self.total_crc = crc32_update(self.total_crc, &raw);
        self.total_len += raw_len;
        self.out = raw;
        self.pos = 0;
        Ok(true)
    }

    /// Returns `inner`, positioned after the end marker once the stream has
    /// been read to its end.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: Read> Read for StreamDecoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.pos == self.out.len() {
            if self.done || !self.next_block()? {
                return Ok(0);
            }
        }
        let n = (self.out.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.out[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Compresses `data` into a complete `.pzs` stream.
pub fn compress(data: &[u8], opts: StreamOptions) -> io::Result<Vec<u8>> {
    let mut enc = StreamEncoder::new(Vec::new(), opts)?;
    enc.write_all(data)?;
    enc.finish()
}

/// Decompresses a complete `.pzs` stream.
pub fn decompress(stream: &[u8]) -> io::Result<Vec<u8>> {
    let mut dec = StreamDecoder::new(stream)?;
    let mut out = Vec::new();
    dec.read_to_end(&mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<u8> {
        let words = ["prism ", "stream ", "block ", "frame ", "zstd ", "brotli ", "gzip ", "\n"];
        let mut x = 0x1234_5678u32;
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            v.extend_from_slice(words[(x % 8) as usize].as_bytes());
            if x % 7 == 0 {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        v.truncate(n);
        v
    }

    #[test]
    fn roundtrips_at_every_level_and_size() {
        for &n in &[0usize, 1, 100, 65_536, 65_537, 300_000] {
            let data = sample(n);
            for level in [1u8, 3, 6, 9] {
                let opts = StreamOptions { level, block_log: Some(16), workers: 2 };
                let z = compress(&data, opts).unwrap();
                assert_eq!(decompress(&z).unwrap(), data, "n={n} level={level}");
                if n >= 65_536 {
                    assert!(z.len() < data.len() / 2, "n={n} level={level}: {}", z.len());
                }
            }
        }
    }

    #[test]
    fn small_reads_and_writes_match_one_shot() {
        let data = sample(200_000);
        let opts = StreamOptions { level: 4, block_log: Some(16), workers: 3 };
        let mut enc = StreamEncoder::new(Vec::new(), opts).unwrap();
        for piece in data.chunks(777) {
            enc.write_all(piece).unwrap();
        }
        let z = enc.finish().unwrap();
        assert_eq!(z, compress(&data, opts).unwrap());
        let mut dec = StreamDecoder::new(&z[..]).unwrap();
        let mut out = Vec::new();
        let mut buf = [0u8; 13];
        loop {
            let n = dec.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        assert_eq!(out, data);
    }

    #[test]
    fn trailing_bytes_are_left_for_the_caller() {
        let data = sample(5000);
        let mut z = compress(&data, StreamOptions::default()).unwrap();
        z.extend_from_slice(b"NEXT");
        let mut dec = StreamDecoder::new(&z[..]).unwrap();
        let mut out = Vec::new();
        dec.read_to_end(&mut out).unwrap();
        assert_eq!(out, data);
        let mut rest = Vec::new();
        dec.into_inner().read_to_end(&mut rest).unwrap();
        assert_eq!(rest, b"NEXT");
    }

    #[test]
    fn corrupted_or_truncated_streams_fail_cleanly() {
        let data = sample(150_000);
        let z = compress(&data, StreamOptions { level: 5, block_log: Some(16), workers: 1 }).unwrap();
        for cut in [0, 3, 5, 6, 7, 20, z.len() / 2, z.len() - 5, z.len() - 1] {
            assert!(decompress(&z[..cut]).is_err(), "cut at {cut}");
        }
        let mut x = 0x9E37_79B9u32;
        for _ in 0..300 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let mut bad = z.clone();
            let i = 6 + (x as usize % (bad.len() - 6));
            bad[i] ^= 1 << (x % 8);
            // Either detected, or (vanishingly unlikely) the same bytes.
            if let Ok(out) = decompress(&bad) {
                assert_eq!(out, data);
            }
        }
        let mut wrong = z.clone();
        wrong[4] = 1;
        assert!(decompress(&wrong).is_err());
        wrong = z.clone();
        wrong[5] = 40;
        assert!(decompress(&wrong).is_err());
    }

    #[test]
    fn rejects_oversized_block_claims_without_allocating() {
        let mut s = STREAM_MAGIC.to_vec();
        s.extend_from_slice(&[0, 16]);
        write_varint(1 << 17, &mut s); // raw_len above the 64 KiB block size
        write_varint(10, &mut s);
        assert!(decompress(&s).is_err());
        let mut s = STREAM_MAGIC.to_vec();
        s.extend_from_slice(&[0, 16]);
        write_varint(100, &mut s);
        write_varint(u64::MAX >> 1, &mut s); // absurd frame length
        assert!(decompress(&s).is_err());
    }
}
