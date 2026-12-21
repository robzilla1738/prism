#![forbid(unsafe_code)]

//! Unified BWT-based compressed storage + FM-index engine (`PSFM\x01`).
//!
//! Stores each block once as its Burrows-Wheeler Transform (`prism_lzx::v7::bwt_cm::bwt_forward`),
//! split into independently CRC32C-verified, entropy-coded mini-blocks carrying compact
//! local-alphabet frequency headers so:
//! - `count(pattern)` performs `O(|P|)` backward search with **0 document bytes decompressed**
//!   (for single-block documents up to `block_size`, default 4 MiB; multi-block seams check only
//!   `2*(|P|-1)` boundary bytes).
//! - `locate` / `extract_range` / `extract_snippet` run local LF walks using a compact bit-packed
//!   sampled `SA_inv` table (inverted into an in-memory `SA` lookup table on open, halving disk cost!).
//! - `search_wildcard` and `search_regex` (linear-time pure-Rust Thompson NFA) extract mandatory
//!   literal anchors to prefilter via FM-index backward search before exact verification.
//! - Every accessed header, metadata region, and mini-block is verified with hardware CRC32C.

use std::collections::{BTreeSet, HashMap};

use prism_lzx::v7::bwt_cm::bwt_forward;
use prism_lzx::v7::checksum::crc32c;
use prism_lzx::v7::col_entropy::{read_block_into, write_block_scratch, Scratch};
use prism_lzx::v7::frame::{read_varint, write_varint};

pub const PSFM_MAGIC: &[u8; 5] = b"PSFM\x01";
pub const DEFAULT_BLOCK_SIZE: usize = 4 * 1024 * 1024;
pub const DEFAULT_CHUNK_SIZE: usize = 16384;
pub const DEFAULT_SB_CHUNKS: usize = 8; // 8 * 16384 = 131072 BWT symbols per superblock

const TAG_RUN: u8 = 0;
const TAG_RLE: u8 = 1;
const TAG_MTF_RLE: u8 = 2;
const TAG_RAW: u8 = 3;

const MAX_REGEX_STATES: usize = 4096;
const MAX_REGEX_PATTERN: usize = 2048;
const NL_STRIDE: usize = 16384;
const MINI_RANK_STRIDE: usize = 128;
const DENSE_REGEX_FALLBACK_HITS: usize = 64;
const ILP_LANES: usize = 8;

#[inline]
fn count_byte_swar(slice: &[u8], byte: u8) -> usize {
    let needle = u64::from_ne_bytes([byte; 8]);
    let chunks = slice.chunks_exact(8);
    let rem = chunks.remainder();
    let mut acc = 0u64;
    let mut n_acc = 0u32;
    let mut count = 0usize;
    for c in chunks {
        let x = u64::from_ne_bytes(c.try_into().unwrap()) ^ needle;
        let z = !((x & 0x7f7f_7f7f_7f7f_7f7f).wrapping_add(0x7f7f_7f7f_7f7f_7f7f)
            | x
            | 0x7f7f_7f7f_7f7f_7f7f);
        acc += z >> 7;
        n_acc += 1;
        // Flush at 31 words so max byte-sum 31*8=248 < 256 (zero overflow across lanes).
        if n_acc == 31 {
            count += (acc.wrapping_mul(0x0101_0101_0101_0101) >> 56) as usize;
            acc = 0;
            n_acc = 0;
        }
    }
    if n_acc > 0 {
        count += (acc.wrapping_mul(0x0101_0101_0101_0101) >> 56) as usize;
    }
    for &b in rem {
        count += (b == byte) as usize;
    }
    count
}

/// Construction parameters for [`FmIndex`].
#[derive(Debug, Clone, Copy)]
pub struct FmIndexOptions {
    /// Maximum raw bytes per independent BWT block (`1024..=4 MiB`).
    pub block_size: usize,
    /// BWT symbols per independently compressed/verified mini-block (`512..=32768`).
    pub chunk_size: usize,
    /// Mini-blocks per cumulative `Occ` superblock checkpoint.
    pub sb_chunks: usize,
    /// Text-position sampling stride for `SA_inv` (`0` = adaptive for `< 5%` overhead).
    pub sa_stride: usize,
}

impl Default for FmIndexOptions {
    fn default() -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            chunk_size: DEFAULT_CHUNK_SIZE,
            sb_chunks: DEFAULT_SB_CHUNKS,
            sa_stride: 0,
        }
    }
}

/// Exact I/O and decompression accounting returned by every query.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueryStats {
    /// Serialized compressed bytes read (and CRC32C-verified) during this query.
    pub bytes_read: u64,
    /// Original document bytes reconstructed (strictly `0` for single-block `count`).
    pub bytes_decompressed: u64,
    /// Mini-blocks whose symbol-count header was summed without decoding payload.
    pub bwt_chunks_skipped: u64,
    /// Mini-blocks whose compressed payload was decoded.
    pub bwt_chunks_decoded: u64,
    /// Total LF-mapping steps executed during `locate` / `extract_range`.
    pub lf_steps: u64,
    /// Cross-block seam bytes checked (always `0` for single-block docs).
    pub boundary_bytes_checked: u64,
    /// Number of CRC32C integrity checks performed.
    pub crc_checks: u64,
}

impl QueryStats {
    pub fn merge(&mut self, other: QueryStats) {
        self.bytes_read = self.bytes_read.saturating_add(other.bytes_read);
        self.bytes_decompressed = self.bytes_decompressed.saturating_add(other.bytes_decompressed);
        self.bwt_chunks_skipped = self.bwt_chunks_skipped.saturating_add(other.bwt_chunks_skipped);
        self.bwt_chunks_decoded = self.bwt_chunks_decoded.saturating_add(other.bwt_chunks_decoded);
        self.lf_steps = self.lf_steps.saturating_add(other.lf_steps);
        self.boundary_bytes_checked = self
            .boundary_bytes_checked
            .saturating_add(other.boundary_bytes_checked);
        self.crc_checks = self.crc_checks.saturating_add(other.crc_checks);
    }
}

/// Honest byte-level breakdown of a serialized `PSFM\x01` archive.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FmIndexStats {
    pub raw_bytes: usize,
    pub total_bytes: usize,
    /// Pure compressed BWT chunk payloads (including per-chunk symbol palette needed for decoding).
    pub bwt_payload_bytes: usize,
    /// Per-chunk frequency counts stored solely to skip untouched chunks during `Occ`.
    pub chunk_occ_header_bytes: usize,
    pub chunk_crc_bytes: usize,
    pub super_occ_bytes: usize,
    pub chunk_dir_bytes: usize,
    pub sa_inv_bytes: usize,
    pub frame_and_block_header_bytes: usize,
    pub num_blocks: usize,
}

impl FmIndexStats {
    pub fn index_overhead_bytes(&self) -> usize {
        self.total_bytes.saturating_sub(self.bwt_payload_bytes)
    }

    pub fn index_overhead_pct(&self) -> f64 {
        if self.bwt_payload_bytes == 0 {
            0.0
        } else {
            (self.index_overhead_bytes() as f64) * 100.0 / (self.bwt_payload_bytes as f64)
        }
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.raw_bytes == 0 {
            0.0
        } else {
            (self.total_bytes as f64) / (self.raw_bytes as f64)
        }
    }
}

/// Match location with minimal extracted context snippet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snippet {
    /// Byte offset of the match start in the original document.
    pub match_offset: usize,
    /// Length of the matched span in bytes.
    pub match_len: usize,
    /// 1-based line number of `match_offset`.
    pub line: usize,
    /// Byte offset of `text[0]` in the original document.
    pub snippet_start: usize,
    /// Extracted bytes around the match (`[snippet_start .. snippet_start + text.len()]`).
    pub text: Vec<u8>,
}

/// Parsed in-memory handle over a serialized `PSFM\x01` archive.
#[derive(Debug, Clone)]
pub struct FmIndex {
    raw_len: usize,
    raw_crc32c: u32,
    stats: FmIndexStats,
    blocks: Vec<FmBlock>,
}

#[derive(Debug, Clone)]
struct FmBlock {
    raw_start: usize,
    raw_len: usize,
    pid: usize,
    chunk_size: usize,
    sb_chunks: usize,
    sa_stride: usize,
    sigma: usize,
    byte_to_sym: [u16; 256], // u16::MAX if absent
    sym_to_byte: Vec<u8>,
    c_table: Vec<usize>, // len = sigma + 1, c_table[0] = 1 (virtual sentinel at row 0)
    /// Cumulative occurrences at chunk indices `sb_chunks, 2*sb_chunks, ...`, flattened `[sb * sigma + sym]`.
    sb_occ: Vec<u32>,
    /// Bit-packed sampled `SA_inv[k]` -> BWT row `r` where `SA[r] == k * sa_stride`.
    sa_inv: Vec<u32>,
    /// Derived on open from `sa_inv`: sorted `(bwt_row, text_pos)` for fast binary-search LF stopping.
    sa_rows: Vec<(u32, u32)>,
    /// Cumulative `\n` count at raw offsets `NL_STRIDE, 2*NL_STRIDE, ...` (`< 0.1%` overhead).
    nl_checkpoints: Vec<u32>,
    chunk_offs: Vec<usize>,
    chunks_blob: Vec<u8>,
    meta_bytes_len: u64,
}

#[inline]
fn auto_sa_stride(n: usize) -> usize {
    if n >= 1024 * 1024 {
        1024
    } else if n >= 256 * 1024 {
        512
    } else if n >= 64 * 1024 {
        256
    } else if n >= 4096 {
        64
    } else {
        16
    }
}

#[inline]
fn bit_width_for_max(max_val: usize) -> u32 {
    if max_val == 0 {
        1
    } else {
        (usize::BITS - max_val.leading_zeros()).max(1)
    }
}

fn pack_bits(vals: &[u32], bits: u32, out: &mut Vec<u8>) {
    let mut acc: u64 = 0;
    let mut nbits: u32 = 0;
    let mask = if bits == 32 { u64::MAX } else { (1u64 << bits) - 1 };
    for &v in vals {
        acc |= ((v as u64) & mask) << nbits;
        nbits += bits;
        while nbits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            nbits -= 8;
        }
    }
    if nbits > 0 {
        out.push(acc as u8);
    }
}

fn unpack_bits(data: &[u8], count: usize, bits: u32) -> Result<Vec<u32>, String> {
    if bits == 0 || bits > 32 {
        return Err("invalid bit width in PSFM".to_string());
    }
    let need_bytes = (count as u64 * bits as u64).div_ceil(8) as usize;
    if data.len() < need_bytes {
        return Err("truncated bit-packed PSFM table".to_string());
    }
    let mut out = Vec::with_capacity(count);
    let mut acc: u64 = 0;
    let mut nbits: u32 = 0;
    let mut pos = 0usize;
    let mask = if bits == 32 { u64::MAX } else { (1u64 << bits) - 1 };
    for _ in 0..count {
        while nbits < bits {
            acc |= (data[pos] as u64) << nbits;
            pos += 1;
            nbits += 8;
        }
        out.push((acc & mask) as u32);
        acc >>= bits;
        nbits -= bits;
    }
    Ok(out)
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

fn encode_chunk(syms: &[u8], sc: &mut Scratch, out: &mut Vec<u8>) -> (usize, usize) {
    // Returns (bwt_payload_bytes, occ_header_bytes) excluding the 4-byte CRC32C.
    let clen = syms.len();
    debug_assert!(clen > 0);
    let first = syms[0];
    if syms.iter().all(|&s| s == first) {
        out.push(TAG_RUN);
        write_varint(out, first as u64);
        return (1 + varint_len(first as u64), 0);
    }

    let mut counts = [0u32; 256];
    for &s in syms {
        counts[s as usize] += 1;
    }
    let mut pal: Vec<(u8, u32)> = Vec::with_capacity(32);
    let mut sym_to_local = [0u8; 256];
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            sym_to_local[s] = pal.len() as u8;
            pal.push((s as u8, c));
        }
    }
    let k = pal.len();

    let mut pal_hdr = Vec::with_capacity(k * 2 + 2);
    write_varint(&mut pal_hdr, (k - 1) as u64);
    let mut prev = 0u16;
    for (i, &(sym, _)) in pal.iter().enumerate() {
        let delta = if i == 0 {
            sym as u16
        } else {
            (sym as u16) - prev - 1
        };
        write_varint(&mut pal_hdr, delta as u64);
        prev = sym as u16;
    }

    let mut cnt_hdr = Vec::with_capacity(k * 2);
    for &(_, c) in pal.iter().take(k - 1) {
        write_varint(&mut cnt_hdr, (c - 1) as u64);
    }

    // Candidate 1: RLE (local symbol stream + run-length-minus-1 byte stream, split at 256).
    let mut r_syms = Vec::with_capacity(clen / 2 + 1);
    let mut r_lens = Vec::with_capacity(clen / 2 + 1);
    let mut i = 0usize;
    while i < clen {
        let ls = sym_to_local[syms[i] as usize];
        let mut run = 1usize;
        while i + run < clen && run < 256 && sym_to_local[syms[i + run] as usize] == ls {
            run += 1;
        }
        r_syms.push(ls);
        r_lens.push((run - 1) as u8);
        i += run;
    }
    let mut cand_rle = Vec::with_capacity(clen / 2);
    write_varint(&mut cand_rle, r_syms.len() as u64);
    write_block_scratch(&mut cand_rle, &r_syms, false, false, sc);
    write_block_scratch(&mut cand_rle, &r_lens, false, false, sc);

    // Candidate 2: MTF-0 + RLE0 (bzip2-style bijective base-2 RUNA/RUNB over local palette).
    let mut mtf: Vec<u8> = (0..k).map(|x| x as u8).collect();
    let mut tokens: Vec<u8> = Vec::with_capacity(clen);
    let mut zero_run = 0usize;
    let flush_zeros = |zr: &mut usize, toks: &mut Vec<u8>| {
        while *zr > 0 {
            let z = *zr - 1;
            toks.push((z & 1) as u8);
            *zr = z >> 1;
        }
    };
    let mut mtf_ok = k < 256;
    if mtf_ok {
        for &s in syms {
            let ls = sym_to_local[s as usize];
            if mtf[0] == ls {
                zero_run += 1;
            } else {
                flush_zeros(&mut zero_run, &mut tokens);
                let mut pos = 1usize;
                while mtf[pos] != ls {
                    pos += 1;
                }
                for j in (1..=pos).rev() {
                    mtf[j] = mtf[j - 1];
                }
                mtf[0] = ls;
                if pos < 255 {
                    tokens.push((pos + 1) as u8);
                } else {
                    mtf_ok = false;
                    break;
                }
            }
        }
    }
    let mut cand_mtf = Vec::new();
    if mtf_ok {
        flush_zeros(&mut zero_run, &mut tokens);
        write_varint(&mut cand_mtf, tokens.len() as u64);
        write_block_scratch(&mut cand_mtf, &tokens, false, false, sc);
    }

    let mut best_tag = TAG_RAW;
    let mut best_body: &[u8] = syms;
    if cand_rle.len() < best_body.len() {
        best_tag = TAG_RLE;
        best_body = &cand_rle;
    }
    // Prefer fast MTF-free TAG_RLE unless MTF+RLE0 is strictly >15% smaller.
    let mtf_wins = if best_tag == TAG_RLE {
        cand_mtf.len().saturating_mul(100) < best_body.len().saturating_mul(85)
    } else {
        cand_mtf.len() < best_body.len()
    };
    if mtf_ok && mtf_wins {
        best_tag = TAG_MTF_RLE;
        best_body = &cand_mtf;
    }

    out.push(best_tag);
    out.extend_from_slice(&pal_hdr);
    out.extend_from_slice(&cnt_hdr);
    out.extend_from_slice(best_body);
    (1 + pal_hdr.len() + best_body.len(), cnt_hdr.len())
}

fn read_chunk_palette_full(chunk: &[u8]) -> Result<(usize, Vec<u8>), String> {
    let mut pos = 1usize;
    let k = usize::try_from(read_varint(chunk, &mut pos)?)
        .ok()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| "PSFM palette overflow".to_string())?;
    if k == 0 || k > 256 {
        return Err("PSFM palette out of bounds".to_string());
    }
    let mut pal = Vec::with_capacity(k);
    let mut prev = 0u16;
    for i in 0..k {
        let d = read_varint(chunk, &mut pos)?;
        let sym = if i == 0 { d } else { (prev as u64) + 1 + d };
        if sym > 255 {
            return Err("PSFM palette symbol out of range".to_string());
        }
        pal.push(sym as u8);
        prev = sym as u16;
    }
    for _ in 0..(k - 1) {
        let _ = read_varint(chunk, &mut pos)?;
    }
    Ok((pos, pal))
}

fn decode_chunk_full(
    chunk: &[u8],
    clen: usize,
    tok_buf: &mut Vec<u8>,
    len_buf: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let tag = *chunk.first().ok_or_else(|| "empty PSFM chunk".to_string())?;
    if tag == TAG_RUN {
        let mut pos = 1usize;
        let sym = read_varint(chunk, &mut pos)? as u8;
        if pos != chunk.len() {
            return Err("trailing bytes in TAG_RUN chunk".to_string());
        }
        out.resize(out.len() + clen, sym);
        return Ok(());
    }
    let (mut pos, pal) = read_chunk_palette_full(chunk)?;
    let k = pal.len();
    match tag {
        TAG_RAW => {
            let raw = chunk
                .get(pos..)
                .filter(|s| s.len() == clen)
                .ok_or_else(|| "corrupt PSFM TAG_RAW chunk".to_string())?;
            out.extend_from_slice(raw);
            Ok(())
        }
        TAG_RLE => {
            let nruns = usize::try_from(read_varint(chunk, &mut pos)?)
                .map_err(|_| "PSFM rle runs overflow".to_string())?;
            tok_buf.clear();
            tok_buf.reserve(nruns);
            read_block_into(chunk, &mut pos, nruns, tok_buf)?;
            len_buf.clear();
            len_buf.reserve(nruns);
            read_block_into(chunk, &mut pos, nruns, len_buf)?;
            if pos != chunk.len() {
                return Err("trailing bytes in PSFM TAG_RLE chunk".to_string());
            }
            let start = out.len();
            out.resize(start + clen, 0);
            let dst = &mut out[start..start + clen];
            let mut wp = 0usize;
            for (&ls, &lm1) in tok_buf.iter().zip(len_buf.iter()) {
                if (ls as usize) >= k {
                    return Err("PSFM rle sym OOB".to_string());
                }
                let run = lm1 as usize + 1;
                if wp + run > clen {
                    return Err("PSFM rle overrun".to_string());
                }
                let b = pal[ls as usize];
                if run == 1 {
                    dst[wp] = b;
                } else if run == 2 {
                    dst[wp] = b;
                    dst[wp + 1] = b;
                } else {
                    dst[wp..wp + run].fill(b);
                }
                wp += run;
            }
            if wp != clen {
                return Err("PSFM rle length mismatch".to_string());
            }
            Ok(())
        }
        TAG_MTF_RLE => {
            let ntok = usize::try_from(read_varint(chunk, &mut pos)?)
                .map_err(|_| "PSFM mtf ntok overflow".to_string())?;
            tok_buf.clear();
            tok_buf.reserve(ntok);
            read_block_into(chunk, &mut pos, ntok, tok_buf)?;
            if pos != chunk.len() {
                return Err("trailing bytes in PSFM TAG_MTF_RLE chunk".to_string());
            }
            // Store resolved bytes directly in `mtf` and keep `mtf[0..8]` packed in one u64
            // register so rank 1..7 updates execute in 3 ALU ops with zero memmove/indirection.
            let mut mtf = [0u8; 256];
            mtf[..k].copy_from_slice(&pal);
            let mut front = u64::from_le_bytes(mtf[..8].try_into().unwrap());
            let start = out.len();
            out.resize(start + clen, 0);
            let dst = &mut out[start..start + clen];
            let mut wp = 0usize;
            let tokens = tok_buf.as_slice();
            let mut ti = 0usize;
            while ti < tokens.len() {
                let t = tokens[ti];
                if t <= 1 {
                    let mut run = (t as usize) + 1;
                    ti += 1;
                    let mut mult = 2usize;
                    while ti < tokens.len() && tokens[ti] <= 1 {
                        run = run
                            .checked_add((tokens[ti] as usize + 1) * mult)
                            .ok_or_else(|| "PSFM rle0 overflow".to_string())?;
                        mult = mult.saturating_mul(2);
                        ti += 1;
                    }
                    if wp + run > clen {
                        return Err("PSFM mtf rle0 overrun".to_string());
                    }
                    let b0 = front as u8;
                    if run == 1 {
                        dst[wp] = b0;
                    } else if run == 2 {
                        dst[wp] = b0;
                        dst[wp + 1] = b0;
                    } else {
                        dst[wp..wp + run].fill(b0);
                    }
                    wp += run;
                } else {
                    let rank = (t - 1) as usize;
                    if rank >= k {
                        return Err("PSFM mtf rank OOB".to_string());
                    }
                    if wp >= clen {
                        return Err("PSFM mtf overrun".to_string());
                    }
                    let sym = if rank < 8 {
                        let sh = rank * 8;
                        let s = (front >> sh) as u8;
                        let lo_mask = (1u64 << sh) - 1;
                        let hi_mask = !((lo_mask << 8) | 0xFF);
                        front = (front & hi_mask) | ((front & lo_mask) << 8) | (s as u64);
                        s
                    } else {
                        mtf[..8].copy_from_slice(&front.to_le_bytes());
                        let s = mtf[rank];
                        mtf.copy_within(0..rank, 1);
                        mtf[0] = s;
                        front = u64::from_le_bytes(mtf[..8].try_into().unwrap());
                        s
                    };
                    dst[wp] = sym;
                    wp += 1;
                    ti += 1;
                }
            }
            if wp != clen {
                return Err("PSFM mtf length mismatch".to_string());
            }
            Ok(())
        }
        _ => Err(format!("unknown PSFM chunk tag {tag}")),
    }
}

struct CachedChunk {
    bytes: Vec<u8>,
    hits: u32,
    /// Built lazily on the 2nd rank lookup into this chunk (`count` pays 0 build cost).
    /// Flat layout `[checkpoint * sigma + sym]` at offsets `0, 256, 512, ..., bytes.len()`.
    mini_ranks: Option<Vec<u16>>,
    n_pts: usize,
}

impl CachedChunk {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            hits: 0,
            mini_ranks: None,
            n_pts: 0,
        }
    }

    fn build_mini_ranks(&mut self, sigma: usize) {
        let len = self.bytes.len();
        if sigma == 0 || len > u16::MAX as usize || len <= MINI_RANK_STRIDE {
            return;
        }
        let n_pts = len.div_ceil(MINI_RANK_STRIDE) + 1;
        let mut ranks = vec![0u16; n_pts * sigma];
        let mut cur = vec![0u16; sigma];
        let mut pt = 0usize;
        let mut off = 0usize;
        while off < len {
            ranks[pt * sigma..(pt + 1) * sigma].copy_from_slice(&cur);
            let end = (off + MINI_RANK_STRIDE).min(len);
            for &s in &self.bytes[off..end] {
                cur[s as usize] += 1;
            }
            off = end;
            pt += 1;
        }
        ranks[pt * sigma..(pt + 1) * sigma].copy_from_slice(&cur);
        self.mini_ranks = Some(ranks);
        self.n_pts = n_pts;
    }

    #[inline]
    fn rank_before(&mut self, sym: u8, local_pos: usize, sigma: usize) -> usize {
        self.hits = self.hits.saturating_add(1);
        if self.hits == 2 && self.mini_ranks.is_none() {
            self.build_mini_ranks(sigma);
        }
        if let Some(ranks) = &self.mini_ranks {
            let len = self.bytes.len();
            let s = sym as usize;
            let lo_pt = local_pos / MINI_RANK_STRIDE;
            let lo_off = lo_pt * MINI_RANK_STRIDE;
            let hi_pt = (lo_pt + 1).min(self.n_pts - 1);
            let hi_off = (hi_pt * MINI_RANK_STRIDE).min(len);
            if hi_off - local_pos < local_pos - lo_off {
                let base = ranks[hi_pt * sigma + s] as usize;
                base - count_byte_swar(&self.bytes[local_pos..hi_off], sym)
            } else {
                let base = ranks[lo_pt * sigma + s] as usize;
                base + count_byte_swar(&self.bytes[lo_off..local_pos], sym)
            }
        } else {
            count_byte_swar(&self.bytes[..local_pos], sym)
        }
    }
}

struct ChunkCache {
    /// Decoded full chunks cached only for the duration of a single query (CRC32C verified on insert!).
    decoded: Vec<Option<CachedChunk>>,
    /// Verified chunk palette/count summaries cached only for the duration of a single query.
    headers: HashMap<usize, Vec<(u8, u32)>>,
    /// Memoized cumulative `Occ` strictly before chunk `ci`, lazily allocated per symbol (`u32::MAX` = unset).
    occ_before: Vec<Vec<u32>>,
    /// Optional O(1) bitset over `sa_rows` built lazily only for multi-hit `locate`.
    sa_row_bits: Option<Vec<u64>>,
    tok_buf: Vec<u8>,
    len_buf: Vec<u8>,
    sigma: usize,
    n_chunks: usize,
}

impl ChunkCache {
    fn for_block(blk: &FmBlock) -> Self {
        let n_chunks = blk.chunk_offs.len() - 1;
        Self {
            decoded: (0..n_chunks).map(|_| None).collect(),
            headers: HashMap::new(),
            occ_before: (0..blk.sigma).map(|_| Vec::new()).collect(),
            sa_row_bits: None,
            tok_buf: Vec::new(),
            len_buf: Vec::new(),
            sigma: blk.sigma,
            n_chunks,
        }
    }

    fn ensure_sa_bits(&mut self, blk: &FmBlock) {
        if self.sa_row_bits.is_some() {
            return;
        }
        let words = (blk.raw_len + 1).div_ceil(64);
        let mut bits = vec![0u64; words];
        for &(r, _) in &blk.sa_rows {
            let ru = r as usize;
            bits[ru >> 6] |= 1u64 << (ru & 63);
        }
        self.sa_row_bits = Some(bits);
    }

    #[inline]
    fn has_sa_row(&self, row: usize) -> bool {
        match &self.sa_row_bits {
            Some(bits) => ((bits[row >> 6] >> (row & 63)) & 1) != 0,
            None => true,
        }
    }
}

fn read_chunk_palette_counts_all(chunk: &[u8], clen: usize) -> Result<Vec<(u8, u32)>, String> {
    let tag = *chunk.first().ok_or_else(|| "empty PSFM chunk".to_string())?;
    if tag == TAG_RUN {
        let mut pos = 1usize;
        let sym = read_varint(chunk, &mut pos)?;
        if pos != chunk.len() || sym > 255 {
            return Err("invalid PSFM TAG_RUN chunk".to_string());
        }
        return Ok(vec![(sym as u8, clen as u32)]);
    }
    let mut pos = 1usize;
    let k = usize::try_from(read_varint(chunk, &mut pos)?)
        .ok()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| "PSFM chunk palette overflow".to_string())?;
    if k == 0 || k > 256 {
        return Err("PSFM chunk palette out of bounds".to_string());
    }
    let mut syms = Vec::with_capacity(k);
    let mut prev = 0u16;
    for i in 0..k {
        let d = read_varint(chunk, &mut pos)?;
        let sym = if i == 0 { d } else { (prev as u64) + 1 + d };
        if sym > 255 {
            return Err("PSFM chunk palette symbol out of range".to_string());
        }
        syms.push(sym as u8);
        prev = sym as u16;
    }
    let mut out = Vec::with_capacity(k);
    let mut sum = 0u64;
    for i in 0..(k - 1) {
        let c = read_varint(chunk, &mut pos)?
            .checked_add(1)
            .ok_or_else(|| "PSFM chunk count overflow".to_string())?;
        sum = sum
            .checked_add(c)
            .ok_or_else(|| "PSFM chunk count sum overflow".to_string())?;
        out.push((syms[i], c as u32));
    }
    if sum >= clen as u64 {
        return Err("PSFM chunk counts exceed chunk length".to_string());
    }
    out.push((syms[k - 1], (clen as u64 - sum) as u32));
    Ok(out)
}

impl FmBlock {
    #[inline]
    fn bwt_pos(&self, row: usize) -> usize {
        if row <= self.pid { row } else { row - 1 }
    }

    #[inline]
    fn chunk_len(&self, ci: usize) -> usize {
        let start = ci * self.chunk_size;
        self.chunk_size.min(self.raw_len - start)
    }

    fn verified_chunk(&self, ci: usize, stats: &mut QueryStats) -> Result<&[u8], String> {
        let s = self.chunk_offs[ci];
        let e = self.chunk_offs[ci + 1];
        if e - s < 4 {
            return Err("truncated PSFM chunk CRC".to_string());
        }
        let raw = &self.chunks_blob[s..e];
        let payload = &raw[..raw.len() - 4];
        let want = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        let got = crc32c(payload);
        stats.crc_checks += 1;
        stats.bytes_read += raw.len() as u64;
        if got != want {
            return Err(format!(
                "PSFM chunk {ci} CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"
            ));
        }
        Ok(payload)
    }

    fn chunk_count_cached(
        &self,
        ci: usize,
        sym: u8,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<u32, String> {
        if let Some(hdr) = cache.headers.get(&ci) {
            return Ok(hdr
                .binary_search_by_key(&sym, |&(s, _)| s)
                .map(|i| hdr[i].1)
                .unwrap_or(0));
        }
        let chunk = self.verified_chunk(ci, stats)?;
        let hdr = read_chunk_palette_counts_all(chunk, self.chunk_len(ci))?;
        let cnt = hdr
            .binary_search_by_key(&sym, |&(s, _)| s)
            .map(|i| hdr[i].1)
            .unwrap_or(0);
        stats.bwt_chunks_skipped += 1;
        cache.headers.insert(ci, hdr);
        Ok(cnt)
    }

    fn ensure_chunk_decoded(
        &self,
        ci: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<(), String> {
        if cache.decoded[ci].is_none() {
            let chunk = self.verified_chunk(ci, stats)?;
            let clen = self.chunk_len(ci);
            let mut buf = Vec::with_capacity(clen);
            decode_chunk_full(chunk, clen, &mut cache.tok_buf, &mut cache.len_buf, &mut buf)?;
            stats.bwt_chunks_decoded += 1;
            cache.decoded[ci] = Some(CachedChunk::new(buf));
        }
        Ok(())
    }

    fn occ_only_cached(
        &self,
        sym: u8,
        bwt_idx: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<usize, String> {
        if bwt_idx == 0 {
            return Ok(0);
        }
        if bwt_idx > self.raw_len {
            return Err("PSFM occ index out of bounds".to_string());
        }
        let n_chunks = self.chunk_offs.len() - 1;
        let target_ci = if bwt_idx == self.raw_len {
            n_chunks - 1
        } else {
            bwt_idx / self.chunk_size
        };
        let local_pos = bwt_idx - target_ci * self.chunk_size;
        let base_occ = self.occ_before_chunk_cached(sym, target_ci, cache, stats)?;

        if local_pos == 0 {
            return Ok(base_occ);
        }
        let clen = self.chunk_len(target_ci);
        if local_pos == clen {
            let c = self.chunk_count_cached(target_ci, sym, cache, stats)?;
            return Ok(base_occ + c as usize);
        }
        self.ensure_chunk_decoded(target_ci, cache, stats)?;
        let sigma = cache.sigma;
        let local_occ = cache.decoded[target_ci]
            .as_mut()
            .unwrap()
            .rank_before(sym, local_pos, sigma);
        Ok(base_occ + local_occ)
    }

    fn lf_step_cached(
        &self,
        row: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<(usize, u8), String> {
        debug_assert!(row != self.pid);
        let bwt_idx = if row < self.pid { row } else { row - 1 };
        let target_ci = bwt_idx / self.chunk_size;
        let local_pos = bwt_idx - target_ci * self.chunk_size;
        self.ensure_chunk_decoded(target_ci, cache, stats)?;
        let sigma = cache.sigma;
        let (sym, local_occ) = {
            let ch = cache.decoded[target_ci].as_mut().unwrap();
            let sym = ch.bytes[local_pos];
            let local_occ = ch.rank_before(sym, local_pos, sigma);
            (sym, local_occ)
        };
        let base_occ = self.occ_before_chunk_cached(sym, target_ci, cache, stats)?;
        stats.lf_steps += 1;
        Ok((self.c_table[sym as usize] + base_occ + local_occ, sym))
    }

    fn occ_before_chunk_cached(
        &self,
        sym: u8,
        target_ci: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<usize, String> {
        let s = sym as usize;
        if let Some(&v) = cache.occ_before[s].get(target_ci) {
            if v != u32::MAX {
                return Ok(v as usize);
            }
        }
        let n_chunks = cache.n_chunks;
        let sb_lo = target_ci / self.sb_chunks;
        let sb_lo_ci = sb_lo * self.sb_chunks;
        let fwd_dist = target_ci - sb_lo_ci;
        let sb_hi = sb_lo + 1;
        let sb_hi_ci = sb_hi * self.sb_chunks;
        let num_stored_sb = self.sb_occ.len() / self.sigma;
        let has_hi = sb_hi <= num_stored_sb && sb_hi_ci < n_chunks;
        let bwd_dist = if has_hi {
            sb_hi_ci.saturating_sub(target_ci + 1)
        } else {
            usize::MAX
        };
        if cache.occ_before[s].is_empty() {
            cache.occ_before[s].resize(n_chunks, u32::MAX);
        }
        let val = if bwd_dist < fwd_dist {
            let mut acc = self.sb_occ[(sb_hi - 1) * self.sigma + s] as usize;
            for ci in (target_ci..sb_hi_ci).rev() {
                let c = self.chunk_count_cached(ci, sym, cache, stats)?;
                acc = acc
                    .checked_sub(c as usize)
                    .ok_or_else(|| "PSFM occ underflow".to_string())?;
                cache.occ_before[s][ci] = acc as u32;
            }
            acc
        } else {
            let mut acc = if sb_lo == 0 {
                0usize
            } else {
                self.sb_occ[(sb_lo - 1) * self.sigma + s] as usize
            };
            cache.occ_before[s][sb_lo_ci] = acc as u32;
            for ci in sb_lo_ci..target_ci {
                let c = self.chunk_count_cached(ci, sym, cache, stats)?;
                acc += c as usize;
                cache.occ_before[s][ci + 1] = acc as u32;
            }
            acc
        };
        cache.occ_before[s][target_ci] = val as u32;
        Ok(val)
    }

    fn backward_search(
        &self,
        pattern: &[u8],
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<(usize, usize), String> {
        stats.bytes_read += self.meta_bytes_len;
        if pattern.is_empty() || self.raw_len == 0 {
            return Ok((0, 0));
        }
        let mut lo = 0usize;
        let mut hi = self.raw_len + 1;
        for &b in pattern.iter().rev() {
            let sym = self.byte_to_sym[b as usize];
            if sym == u16::MAX {
                return Ok((0, 0));
            }
            let s = sym as u8;
            let a = self.occ_only_cached(s, self.bwt_pos(lo), cache, stats)?;
            let c = self.occ_only_cached(s, self.bwt_pos(hi), cache, stats)?;
            let base = self.c_table[s as usize];
            lo = base + a;
            hi = base + c;
            if lo >= hi {
                return Ok((0, 0));
            }
        }
        Ok((lo, hi))
    }

    fn locate_row(
        &self,
        mut row: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<usize, String> {
        let mut steps = 0usize;
        loop {
            if row == self.pid {
                return Ok(steps);
            }
            if row == 0 {
                return Ok(self.raw_len + steps);
            }
            if cache.has_sa_row(row) {
                if let Ok(idx) = self.sa_rows.binary_search_by_key(&(row as u32), |&(r, _)| r) {
                    return Ok(self.sa_rows[idx].1 as usize + steps);
                }
            }
            let (next_r, _) = self.lf_step_cached(row, cache, stats)?;
            row = next_r;
            steps += 1;
            if steps > self.raw_len + 1 {
                return Err("PSFM LF walk cycle detected (corrupt index)".to_string());
            }
        }
    }

    fn extract_range_cached(
        &self,
        start: usize,
        end: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<Vec<u8>, String> {
        let start = start.min(self.raw_len);
        let end = end.min(self.raw_len);
        if start >= end {
            return Ok(Vec::new());
        }
        let sample_idx = end.div_ceil(self.sa_stride);
        let (mut cur_pos, mut cur_row) = if sample_idx < self.sa_inv.len() {
            (sample_idx * self.sa_stride, self.sa_inv[sample_idx] as usize)
        } else {
            (self.raw_len, 0usize)
        };
        let mut buf = vec![0u8; end - start];
        while cur_pos > start {
            if cur_row == self.pid {
                return Err("PSFM extract_range hit sentinel prematurely".to_string());
            }
            let (next_r, sym) = self.lf_step_cached(cur_row, cache, stats)?;
            cur_row = next_r;
            cur_pos -= 1;
            if cur_pos < end {
                buf[cur_pos - start] = self.sym_to_byte[sym as usize];
            }
        }
        stats.bytes_decompressed += buf.len() as u64;
        Ok(buf)
    }

    fn extract_range(&self, start: usize, end: usize, stats: &mut QueryStats) -> Result<Vec<u8>, String> {
        let mut cache = ChunkCache::for_block(self);
        self.extract_range_cached(start, end, &mut cache, stats)
    }

    fn count_nl_before_cached(
        &self,
        end: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<usize, String> {
        let end = end.min(self.raw_len);
        if end == 0 {
            return Ok(0);
        }
        let idx = end / NL_STRIDE;
        let lo_off = idx * NL_STRIDE;
        let lo_cnt = if idx == 0 {
            0usize
        } else {
            self.nl_checkpoints[idx - 1] as usize
        };
        let fwd_dist = end - lo_off;
        if fwd_dist == 0 {
            return Ok(lo_cnt);
        }
        // Pick closer checkpoint (walk backward from `idx + 1` if strictly closer!).
        if idx < self.nl_checkpoints.len() {
            let hi_off = (idx + 1) * NL_STRIDE;
            let bwd_dist = hi_off - end;
            if bwd_dist < fwd_dist {
                let hi_cnt = self.nl_checkpoints[idx] as usize;
                let tail = self.extract_range_cached(end, hi_off, cache, stats)?;
                let sub = tail.iter().filter(|&&b| b == b'\n').count();
                return Ok(hi_cnt.saturating_sub(sub));
            }
        }
        let head = self.extract_range_cached(lo_off, end, cache, stats)?;
        Ok(lo_cnt + head.iter().filter(|&&b| b == b'\n').count())
    }

    fn decompress_all(&self) -> Result<Vec<u8>, String> {
        if self.raw_len == 0 {
            return Ok(Vec::new());
        }
        let n_chunks = self.chunk_offs.len() - 1;
        let mut stats = QueryStats::default();
        let mut bwt_sym = Vec::with_capacity(self.raw_len);
        let mut tok_buf = Vec::new();
        let mut len_buf = Vec::new();
        for ci in 0..n_chunks {
            let chunk = self.verified_chunk(ci, &mut stats)?;
            decode_chunk_full(chunk, self.chunk_len(ci), &mut tok_buf, &mut len_buf, &mut bwt_sym)?;
        }
        if bwt_sym.len() != self.raw_len {
            return Err("PSFM block BWT length mismatch".to_string());
        }
        let mut base = self.c_table.clone();
        let mut lf = vec![0u32; self.raw_len + 1];
        for (i, &s) in bwt_sym[..self.pid].iter().enumerate() {
            let nx = base[s as usize];
            base[s as usize] = nx + 1;
            lf[i] = ((nx as u32) << 8) | self.sym_to_byte[s as usize] as u32;
        }
        for (i, &s) in bwt_sym[self.pid..].iter().enumerate() {
            let nx = base[s as usize];
            base[s as usize] = nx + 1;
            lf[self.pid + 1 + i] = ((nx as u32) << 8) | self.sym_to_byte[s as usize] as u32;
        }
        let mut out = vec![0u8; self.raw_len];
        let n_samples = self.sa_inv.len();
        if n_samples >= ILP_LANES * 4 {
            // Reconstruct ILP_LANES segments in lockstep so L3/DRAM lf[] loads overlap.
            let mut pos = [0usize; ILP_LANES];
            let mut start_pos = [0usize; ILP_LANES];
            let mut row = [0usize; ILP_LANES];
            let mut want_row = [0usize; ILP_LANES];
            for lane in 0..ILP_LANES {
                let sk = lane * n_samples / ILP_LANES;
                let ek = (lane + 1) * n_samples / ILP_LANES;
                start_pos[lane] = sk * self.sa_stride;
                pos[lane] = if lane + 1 == ILP_LANES {
                    self.raw_len
                } else {
                    ek * self.sa_stride
                };
                row[lane] = if lane + 1 == ILP_LANES {
                    0
                } else {
                    self.sa_inv[ek] as usize
                };
                want_row[lane] = if lane == 0 {
                    self.pid
                } else {
                    self.sa_inv[sk] as usize
                };
            }
            let min_rem = (0..ILP_LANES).map(|l| pos[l] - start_pos[l]).min().unwrap_or(0);
            for _ in 0..min_rem {
                let e0 = lf[row[0]];
                let e1 = lf[row[1]];
                let e2 = lf[row[2]];
                let e3 = lf[row[3]];
                let e4 = lf[row[4]];
                let e5 = lf[row[5]];
                let e6 = lf[row[6]];
                let e7 = lf[row[7]];
                pos[0] -= 1; out[pos[0]] = e0 as u8; row[0] = (e0 >> 8) as usize;
                pos[1] -= 1; out[pos[1]] = e1 as u8; row[1] = (e1 >> 8) as usize;
                pos[2] -= 1; out[pos[2]] = e2 as u8; row[2] = (e2 >> 8) as usize;
                pos[3] -= 1; out[pos[3]] = e3 as u8; row[3] = (e3 >> 8) as usize;
                pos[4] -= 1; out[pos[4]] = e4 as u8; row[4] = (e4 >> 8) as usize;
                pos[5] -= 1; out[pos[5]] = e5 as u8; row[5] = (e5 >> 8) as usize;
                pos[6] -= 1; out[pos[6]] = e6 as u8; row[6] = (e6 >> 8) as usize;
                pos[7] -= 1; out[pos[7]] = e7 as u8; row[7] = (e7 >> 8) as usize;
            }
            for lane in 0..ILP_LANES {
                while pos[lane] > start_pos[lane] {
                    let e = lf[row[lane]];
                    pos[lane] -= 1;
                    out[pos[lane]] = e as u8;
                    row[lane] = (e >> 8) as usize;
                }
                if row[lane] != want_row[lane] {
                    return Err("PSFM primary index integrity check failed".to_string());
                }
            }
        } else {
            let mut r = 0usize;
            for p in (0..self.raw_len).rev() {
                let e = lf[r];
                out[p] = e as u8;
                r = (e >> 8) as usize;
            }
            if r != self.pid {
                return Err("PSFM primary index integrity check failed".to_string());
            }
        }
        Ok(out)
    }
}

fn build_block_bytes(raw: &[u8], opts: FmIndexOptions, sc: &mut Scratch) -> (Vec<u8>, FmIndexStats) {
    let n = raw.len();
    let chunk_size = opts.chunk_size.clamp(512, 32768);
    let sb_chunks = opts.sb_chunks.max(2);
    let sa_stride = if opts.sa_stride > 0 {
        opts.sa_stride.max(4)
    } else {
        auto_sa_stride(n)
    };

    let (bwt, pid_u32, _ckpts) = bwt_forward(raw);
    let pid = pid_u32 as usize;

    let mut global_hist = [0u32; 256];
    for &b in raw {
        global_hist[b as usize] += 1;
    }
    let mut bitmap = [0u8; 32];
    let mut byte_to_sym = [u16::MAX; 256];
    let mut sym_to_byte = Vec::new();
    let mut sym_freq = Vec::new();
    for (b, &cnt) in global_hist.iter().enumerate() {
        if cnt > 0 {
            let sid = sym_to_byte.len();
            bitmap[b >> 3] |= 1u8 << (b & 7);
            byte_to_sym[b] = sid as u16;
            sym_to_byte.push(b as u8);
            sym_freq.push(cnt);
        }
    }
    let sigma = sym_to_byte.len();
    let mut c_table = vec![0usize; sigma + 1];
    let mut acc = 1usize;
    for (s, &f) in sym_freq.iter().enumerate() {
        c_table[s] = acc;
        acc += f as usize;
    }
    c_table[sigma] = acc;

    let mut bwt_sym = Vec::with_capacity(n);
    for &b in &bwt {
        bwt_sym.push(byte_to_sym[b as usize] as u8);
    }

    let mut base = c_table.clone();
    let mut lf = vec![0u32; n + 1];
    for (i, &s) in bwt_sym[..pid].iter().enumerate() {
        let nx = base[s as usize];
        base[s as usize] = nx + 1;
        lf[i] = nx as u32;
    }
    for (i, &s) in bwt_sym[pid..].iter().enumerate() {
        let nx = base[s as usize];
        base[s as usize] = nx + 1;
        lf[pid + 1 + i] = nx as u32;
    }
    let n_samples = if n == 0 { 0 } else { n.div_ceil(sa_stride) };
    let mut sa_inv = vec![0u32; n_samples];
    let n_nl_ckpts = n / NL_STRIDE;
    let mut nl_counts = vec![0u32; n_nl_ckpts];
    let nl_sym = byte_to_sym[b'\n' as usize];
    let mut nl_seen = 0u32;
    let mut r = 0usize;
    for pos in (0..n).rev() {
        r = lf[r] as usize;
        if pos % sa_stride == 0 {
            sa_inv[pos / sa_stride] = r as u32;
        }
        if nl_sym != u16::MAX && raw[pos] == b'\n' {
            nl_seen += 1;
        }
        if pos > 0 && pos % NL_STRIDE == 0 {
            nl_counts[pos / NL_STRIDE - 1] = nl_seen;
        }
    }
    debug_assert_eq!(r, pid);
    // Convert suffix newline counts to prefix cumulative counts strictly before `k * NL_STRIDE`.
    let total_nl = nl_seen;
    for c in &mut nl_counts {
        *c = total_nl - *c;
    }

    let n_chunks = n.div_ceil(chunk_size);
    let mut chunk_lens = Vec::with_capacity(n_chunks);
    let mut chunks_blob = Vec::with_capacity(n / 3 + 64);
    let mut bwt_payload_bytes = 0usize;
    let mut chunk_occ_header_bytes = 0usize;
    let mut chunk_crc_bytes = 0usize;

    let mut running_occ = vec![0u32; sigma];
    let mut prev_sb_occ = vec![0u32; sigma];
    let mut sb_buf = Vec::new();
    let mut chunk_tmp = Vec::with_capacity(chunk_size + 64);

    for ci in 0..n_chunks {
        let start = ci * chunk_size;
        let end = (start + chunk_size).min(n);
        let slice = &bwt_sym[start..end];
        if ci > 0 && ci % sb_chunks == 0 {
            let bm_bytes = sigma.div_ceil(8);
            let bm_start = sb_buf.len();
            sb_buf.resize(bm_start + bm_bytes, 0);
            for s in 0..sigma {
                let d = running_occ[s] - prev_sb_occ[s];
                if d > 0 {
                    sb_buf[bm_start + (s >> 3)] |= 1u8 << (s & 7);
                    write_varint(&mut sb_buf, d as u64);
                    prev_sb_occ[s] = running_occ[s];
                }
            }
        }
        for &s in slice {
            running_occ[s as usize] += 1;
        }
        chunk_tmp.clear();
        let (pay_b, occ_b) = encode_chunk(slice, sc, &mut chunk_tmp);
        let csum = crc32c(&chunk_tmp);
        chunk_tmp.extend_from_slice(&csum.to_le_bytes());
        chunk_lens.push(chunk_tmp.len());
        chunks_blob.extend_from_slice(&chunk_tmp);
        bwt_payload_bytes += pay_b;
        chunk_occ_header_bytes += occ_b;
        chunk_crc_bytes += 4;
    }

    let mut out = Vec::with_capacity(chunks_blob.len() + sb_buf.len() + 256);
    write_varint(&mut out, pid as u64);
    write_varint(&mut out, chunk_size as u64);
    write_varint(&mut out, sb_chunks as u64);
    write_varint(&mut out, sa_stride as u64);
    write_varint(&mut out, bwt_payload_bytes as u64);
    write_varint(&mut out, chunk_occ_header_bytes as u64);
    out.extend_from_slice(&bitmap);
    for &f in &sym_freq {
        write_varint(&mut out, f as u64);
    }

    let sb_start = out.len();
    write_varint(&mut out, sb_buf.len() as u64);
    out.extend_from_slice(&sb_buf);
    let super_occ_bytes = out.len() - sb_start;

    let sa_start = out.len();
    let sa_bits = bit_width_for_max(n);
    out.push(sa_bits as u8);
    let mut sa_packed = Vec::new();
    pack_bits(&sa_inv, sa_bits, &mut sa_packed);
    write_varint(&mut out, sa_packed.len() as u64);
    out.extend_from_slice(&sa_packed);
    let sa_inv_bytes = out.len() - sa_start;

    let dir_start = out.len();
    write_varint(&mut out, n_chunks as u64);
    for &cl in &chunk_lens {
        write_varint(&mut out, cl as u64);
    }
    let chunk_dir_bytes = out.len() - dir_start;

    let nl_start = out.len();
    let mut prev_nl = 0u32;
    for &cnt in &nl_counts {
        write_varint(&mut out, (cnt - prev_nl) as u64);
        prev_nl = cnt;
    }
    let nl_bytes = out.len() - nl_start;

    let meta_crc = crc32c(&out);
    out.extend_from_slice(&meta_crc.to_le_bytes());
    let block_hdr_bytes = sb_start + nl_bytes + 4;

    out.extend_from_slice(&chunks_blob);

    let stats = FmIndexStats {
        raw_bytes: n,
        total_bytes: out.len(),
        bwt_payload_bytes,
        chunk_occ_header_bytes,
        chunk_crc_bytes,
        super_occ_bytes,
        chunk_dir_bytes,
        sa_inv_bytes,
        frame_and_block_header_bytes: block_hdr_bytes,
        num_blocks: 1,
    };
    (out, stats)
}

fn parse_block(raw_start: usize, raw_len: usize, data: &[u8]) -> Result<(FmBlock, FmIndexStats), String> {
    let mut pos = 0usize;
    let pid = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM pid overflow".to_string())?;
    if pid == 0 || pid > raw_len {
        return Err("PSFM pid out of bounds".to_string());
    }
    let chunk_size = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM chunk_size overflow".to_string())?;
    let sb_chunks = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM sb_chunks overflow".to_string())?;
    let sa_stride = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM sa_stride overflow".to_string())?;
    let bwt_payload_bytes = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM bwt_payload overflow".to_string())?;
    let chunk_occ_header_bytes = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM chunk_occ_hdr overflow".to_string())?;
    if chunk_size == 0 || sb_chunks == 0 || sa_stride == 0 {
        return Err("PSFM zero parameter".to_string());
    }
    let bm_end = pos
        .checked_add(32)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| "truncated PSFM bitmap".to_string())?;
    let bitmap = &data[pos..bm_end];
    pos = bm_end;

    let mut byte_to_sym = [u16::MAX; 256];
    let mut sym_to_byte = Vec::new();
    for b in 0..256usize {
        if (bitmap[b >> 3] & (1u8 << (b & 7))) != 0 {
            byte_to_sym[b] = sym_to_byte.len() as u16;
            sym_to_byte.push(b as u8);
        }
    }
    let sigma = sym_to_byte.len();
    if sigma == 0 {
        return Err("PSFM empty alphabet".to_string());
    }
    let mut c_table = vec![0usize; sigma + 1];
    let mut acc = 1usize;
    for s in 0..sigma {
        let f = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSFM freq overflow".to_string())?;
        c_table[s] = acc;
        acc = acc
            .checked_add(f)
            .ok_or_else(|| "PSFM freq sum overflow".to_string())?;
    }
    c_table[sigma] = acc;
    if acc != raw_len + 1 {
        return Err("PSFM frequency sum != block length".to_string());
    }

    let sb_start = pos;
    let sb_len = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM sb len overflow".to_string())?;
    let sb_end = pos
        .checked_add(sb_len)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| "truncated PSFM sb table".to_string())?;
    let sb_bytes = &data[pos..sb_end];
    pos = sb_end;
    let super_occ_bytes = pos - sb_start;

    let n_chunks = raw_len.div_ceil(chunk_size);
    let num_stored_sb = (n_chunks.saturating_sub(1)) / sb_chunks;
    let mut sb_occ = vec![0u32; num_stored_sb * sigma];
    let mut sbp = 0usize;
    let bm_bytes = sigma.div_ceil(8);
    let mut running = vec![0u32; sigma];
    for sb in 0..num_stored_sb {
        let bm_e = sbp
            .checked_add(bm_bytes)
            .filter(|&e| e <= sb_bytes.len())
            .ok_or_else(|| "truncated PSFM sb bitmap".to_string())?;
        let sbm = &sb_bytes[sbp..bm_e];
        sbp = bm_e;
        for s in 0..sigma {
            if (sbm[s >> 3] & (1u8 << (s & 7))) != 0 {
                let d = u32::try_from(read_varint(sb_bytes, &mut sbp)?)
                    .map_err(|_| "PSFM sb delta overflow".to_string())?;
                running[s] = running[s]
                    .checked_add(d)
                    .ok_or_else(|| "PSFM sb occ overflow".to_string())?;
            }
            sb_occ[sb * sigma + s] = running[s];
        }
    }
    if sbp != sb_bytes.len() {
        return Err("trailing bytes in PSFM sb table".to_string());
    }

    let sa_start = pos;
    let sa_bits = *data.get(pos).ok_or_else(|| "truncated PSFM sa_bits".to_string())? as u32;
    pos += 1;
    let sa_plen = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM sa len overflow".to_string())?;
    let sa_end = pos
        .checked_add(sa_plen)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| "truncated PSFM sa table".to_string())?;
    let n_samples = raw_len.div_ceil(sa_stride);
    let sa_inv = unpack_bits(&data[pos..sa_end], n_samples, sa_bits)?;
    pos = sa_end;
    let sa_inv_bytes = pos - sa_start;
    let mut sa_rows = Vec::with_capacity(n_samples);
    for (k, &row) in sa_inv.iter().enumerate() {
        if row as usize > raw_len {
            return Err("PSFM sa_inv row out of bounds".to_string());
        }
        sa_rows.push((row, (k * sa_stride) as u32));
    }
    sa_rows.sort_unstable_by_key(|&(r, _)| r);

    let dir_start = pos;
    let dir_cnt = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "PSFM dir count overflow".to_string())?;
    if dir_cnt != n_chunks {
        return Err("PSFM chunk dir count mismatch".to_string());
    }
    let mut chunk_offs = Vec::with_capacity(n_chunks + 1);
    chunk_offs.push(0usize);
    let mut cur = 0usize;
    for _ in 0..n_chunks {
        let cl = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSFM chunk len overflow".to_string())?;
        cur = cur
            .checked_add(cl)
            .ok_or_else(|| "PSFM chunks total overflow".to_string())?;
        chunk_offs.push(cur);
    }
    let chunk_dir_bytes = pos - dir_start;

    let nl_start = pos;
    let n_nl_ckpts = raw_len / NL_STRIDE;
    let mut nl_checkpoints = Vec::with_capacity(n_nl_ckpts);
    let mut prev_nl = 0u32;
    for _ in 0..n_nl_ckpts {
        let d = u32::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSFM nl delta overflow".to_string())?;
        prev_nl = prev_nl
            .checked_add(d)
            .ok_or_else(|| "PSFM nl sum overflow".to_string())?;
        nl_checkpoints.push(prev_nl);
    }
    let nl_bytes = pos - nl_start;

    let meta_end = pos;
    let crc_end = meta_end
        .checked_add(4)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| "truncated PSFM meta CRC".to_string())?;
    let want_crc = u32::from_le_bytes(data[meta_end..crc_end].try_into().unwrap());
    let got_crc = crc32c(&data[..meta_end]);
    if got_crc != want_crc {
        return Err(format!(
            "PSFM block metadata CRC32C mismatch (expected 0x{want_crc:08x}, got 0x{got_crc:08x})"
        ));
    }
    let chunks_end = crc_end
        .checked_add(cur)
        .filter(|&e| e == data.len())
        .ok_or_else(|| "PSFM chunks blob length mismatch".to_string())?;
    let chunks_blob = data[crc_end..chunks_end].to_vec();

    let stats = FmIndexStats {
        raw_bytes: raw_len,
        total_bytes: data.len(),
        bwt_payload_bytes,
        chunk_occ_header_bytes,
        chunk_crc_bytes: n_chunks * 4,
        super_occ_bytes,
        chunk_dir_bytes,
        sa_inv_bytes,
        frame_and_block_header_bytes: sb_start + nl_bytes + 4,
        num_blocks: 1,
    };

    let block = FmBlock {
        raw_start,
        raw_len,
        pid,
        chunk_size,
        sb_chunks,
        sa_stride,
        sigma,
        byte_to_sym,
        sym_to_byte,
        c_table,
        sb_occ,
        sa_inv,
        sa_rows,
        nl_checkpoints,
        chunk_offs,
        chunks_blob,
        meta_bytes_len: crc_end as u64,
    };
    Ok((block, stats))
}

impl FmIndex {
    /// Build a unified compressed `PSFM\x01` archive + index bytes from `input`.
    pub fn build(input: &[u8], opts: FmIndexOptions) -> (Vec<u8>, FmIndexStats) {
        let block_size = opts.block_size.clamp(1024, 4 * 1024 * 1024);
        let raw_crc = crc32c(input);
        let mut sc = Scratch::new();

        let mut block_blobs: Vec<Vec<u8>> = Vec::new();
        let mut block_raw_lens: Vec<usize> = Vec::new();
        let mut agg = FmIndexStats {
            raw_bytes: input.len(),
            ..FmIndexStats::default()
        };

        let mut off = 0usize;
        while off < input.len() {
            let end = (off + block_size).min(input.len());
            let (blob, bs) = build_block_bytes(&input[off..end], opts, &mut sc);
            block_raw_lens.push(end - off);
            agg.bwt_payload_bytes += bs.bwt_payload_bytes;
            agg.chunk_occ_header_bytes += bs.chunk_occ_header_bytes;
            agg.chunk_crc_bytes += bs.chunk_crc_bytes;
            agg.super_occ_bytes += bs.super_occ_bytes;
            agg.chunk_dir_bytes += bs.chunk_dir_bytes;
            agg.sa_inv_bytes += bs.sa_inv_bytes;
            agg.frame_and_block_header_bytes += bs.frame_and_block_header_bytes;
            agg.num_blocks += 1;
            block_blobs.push(blob);
            off = end;
        }

        let mut out = Vec::with_capacity(64 + block_blobs.iter().map(|b| b.len()).sum::<usize>());
        out.extend_from_slice(PSFM_MAGIC);
        write_varint(&mut out, input.len() as u64);
        write_varint(&mut out, block_size as u64);
        write_varint(&mut out, block_blobs.len() as u64);
        out.extend_from_slice(&raw_crc.to_le_bytes());
        for (rl, blob) in block_raw_lens.iter().zip(block_blobs.iter()) {
            write_varint(&mut out, *rl as u64);
            write_varint(&mut out, blob.len() as u64);
        }
        let hdr_crc = crc32c(&out);
        out.extend_from_slice(&hdr_crc.to_le_bytes());
        agg.frame_and_block_header_bytes += out.len();
        for blob in block_blobs {
            out.extend_from_slice(&blob);
        }
        agg.total_bytes = out.len();
        (out, agg)
    }

    /// Open and validate a serialized `PSFM\x01` buffer (verifying header & block-metadata CRC32Cs).
    pub fn open(data: &[u8]) -> Result<Self, String> {
        if data.len() < PSFM_MAGIC.len() + 8 || &data[..5] != PSFM_MAGIC {
            return Err("invalid PSFM magic".to_string());
        }
        let mut pos = 5usize;
        let raw_len = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSFM raw_len overflow".to_string())?;
        let _block_size = read_varint(data, &mut pos)?;
        let num_blocks = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSFM num_blocks overflow".to_string())?;
        let crc_end = pos
            .checked_add(4)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSFM raw_crc".to_string())?;
        let raw_crc32c = u32::from_le_bytes(data[pos..crc_end].try_into().unwrap());
        pos = crc_end;

        let mut dir = Vec::with_capacity(num_blocks);
        let mut sum_raw = 0usize;
        for _ in 0..num_blocks {
            let rl = usize::try_from(read_varint(data, &mut pos)?)
                .map_err(|_| "PSFM block raw_len overflow".to_string())?;
            let cl = usize::try_from(read_varint(data, &mut pos)?)
                .map_err(|_| "PSFM block comp_len overflow".to_string())?;
            if rl == 0 {
                return Err("PSFM empty block".to_string());
            }
            sum_raw = sum_raw
                .checked_add(rl)
                .ok_or_else(|| "PSFM raw sum overflow".to_string())?;
            dir.push((rl, cl));
        }
        if sum_raw != raw_len {
            return Err("PSFM block raw_len sum mismatch".to_string());
        }
        let hdr_crc_end = pos
            .checked_add(4)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSFM header CRC".to_string())?;
        let want_hdr_crc = u32::from_le_bytes(data[pos..hdr_crc_end].try_into().unwrap());
        let got_hdr_crc = crc32c(&data[..pos]);
        if got_hdr_crc != want_hdr_crc {
            return Err(format!(
                "PSFM header CRC32C mismatch (expected 0x{want_hdr_crc:08x}, got 0x{got_hdr_crc:08x})"
            ));
        }
        pos = hdr_crc_end;

        let mut blocks = Vec::with_capacity(num_blocks);
        let mut raw_start = 0usize;
        let mut stats = FmIndexStats {
            raw_bytes: raw_len,
            total_bytes: data.len(),
            frame_and_block_header_bytes: hdr_crc_end,
            num_blocks,
            ..FmIndexStats::default()
        };
        for (rl, cl) in dir {
            let bend = pos
                .checked_add(cl)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| "truncated PSFM block payload".to_string())?;
            let (blk, bs) = parse_block(raw_start, rl, &data[pos..bend])?;
            stats.bwt_payload_bytes += bs.bwt_payload_bytes;
            stats.chunk_occ_header_bytes += bs.chunk_occ_header_bytes;
            stats.chunk_crc_bytes += bs.chunk_crc_bytes;
            stats.super_occ_bytes += bs.super_occ_bytes;
            stats.chunk_dir_bytes += bs.chunk_dir_bytes;
            stats.sa_inv_bytes += bs.sa_inv_bytes;
            stats.frame_and_block_header_bytes += bs.frame_and_block_header_bytes;
            blocks.push(blk);
            raw_start += rl;
            pos = bend;
        }
        if pos != data.len() {
            return Err("trailing bytes in PSFM archive".to_string());
        }
        Ok(Self {
            raw_len,
            raw_crc32c,
            stats,
            blocks,
        })
    }

    pub fn raw_len(&self) -> usize {
        self.raw_len
    }

    pub fn stats(&self) -> FmIndexStats {
        self.stats
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Reconstruct the complete original document verbatim, verifying every chunk and global CRC32C.
    pub fn decompress_all(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(self.raw_len);
        for blk in &self.blocks {
            out.extend_from_slice(&blk.decompress_all()?);
        }
        if out.len() != self.raw_len {
            return Err("PSFM total decoded length mismatch".to_string());
        }
        let got = crc32c(&out);
        if got != self.raw_crc32c {
            return Err(format!(
                "PSFM content CRC32C mismatch (expected 0x{:08x}, got 0x{got:08x})",
                self.raw_crc32c
            ));
        }
        Ok(out)
    }

    /// Exact range extraction `[start .. end)` via local LF walk from sampled `SA_inv`.
    pub fn extract_range(&self, start: usize, end: usize) -> Result<(Vec<u8>, QueryStats), String> {
        let mut stats = QueryStats::default();
        let buf = self.extract_range_into(start, end, &mut stats)?;
        Ok((buf, stats))
    }

    fn extract_range_into(
        &self,
        start: usize,
        end: usize,
        stats: &mut QueryStats,
    ) -> Result<Vec<u8>, String> {
        let start = start.min(self.raw_len);
        let end = end.min(self.raw_len);
        if start >= end {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(end - start);
        for blk in &self.blocks {
            let b_end = blk.raw_start + blk.raw_len;
            if end <= blk.raw_start || start >= b_end {
                continue;
            }
            let ls = start.saturating_sub(blk.raw_start);
            let le = (end - blk.raw_start).min(blk.raw_len);
            out.extend_from_slice(&blk.extract_range(ls, le, stats)?);
        }
        Ok(out)
    }

    /// Exact occurrence count of `pattern` with **0 doc bytes decompressed** for single-block docs.
    pub fn count(&self, pattern: &[u8]) -> Result<(usize, QueryStats), String> {
        let mut stats = QueryStats::default();
        if pattern.is_empty() || self.raw_len == 0 || pattern.len() > self.raw_len {
            return Ok((0, stats));
        }
        let mut total = 0usize;
        for blk in &self.blocks {
            let mut cache = ChunkCache::for_block(blk);
            let (lo, hi) = blk.backward_search(pattern, &mut cache, &mut stats)?;
            total += hi - lo;
        }
        if self.blocks.len() > 1 && pattern.len() > 1 {
            for bi in 0..(self.blocks.len() - 1) {
                let boundary = self.blocks[bi].raw_start + self.blocks[bi].raw_len;
                let seam_s = boundary.saturating_sub(pattern.len() - 1);
                let seam_e = (boundary + pattern.len() - 1).min(self.raw_len);
                let seam = self.extract_range_into(seam_s, seam_e, &mut stats)?;
                stats.boundary_bytes_checked += seam.len() as u64;
                for off in find_all_naive(&seam, pattern) {
                    let gpos = seam_s + off;
                    if gpos < boundary && gpos + pattern.len() > boundary {
                        total += 1;
                    }
                }
            }
        }
        Ok((total, stats))
    }

    /// Exact sorted byte offsets of every match of `pattern` (including overlapping matches).
    pub fn locate(&self, pattern: &[u8], limit: Option<usize>) -> Result<(Vec<usize>, QueryStats), String> {
        let mut stats = QueryStats::default();
        if pattern.is_empty() || self.raw_len == 0 || pattern.len() > self.raw_len {
            return Ok((Vec::new(), stats));
        }
        let mut hits = Vec::new();
        for blk in &self.blocks {
            let mut cache = ChunkCache::for_block(blk);
            let (lo, hi) = blk.backward_search(pattern, &mut cache, &mut stats)?;
            if hi - lo >= 16 {
                cache.ensure_sa_bits(blk);
            }
            for row in lo..hi {
                if limit.is_some_and(|l| hits.len() >= l) && self.blocks.len() == 1 {
                    break;
                }
                let local_pos = blk.locate_row(row, &mut cache, &mut stats)?;
                hits.push(blk.raw_start + local_pos);
            }
        }
        if self.blocks.len() > 1 && pattern.len() > 1 {
            for bi in 0..(self.blocks.len() - 1) {
                let boundary = self.blocks[bi].raw_start + self.blocks[bi].raw_len;
                let seam_s = boundary.saturating_sub(pattern.len() - 1);
                let seam_e = (boundary + pattern.len() - 1).min(self.raw_len);
                let seam = self.extract_range_into(seam_s, seam_e, &mut stats)?;
                stats.boundary_bytes_checked += seam.len() as u64;
                for off in find_all_naive(&seam, pattern) {
                    let gpos = seam_s + off;
                    if gpos < boundary && gpos + pattern.len() > boundary {
                        hits.push(gpos);
                    }
                }
            }
        }
        hits.sort_unstable();
        hits.dedup();
        if let Some(l) = limit {
            hits.truncate(l);
        }
        Ok((hits, stats))
    }

    /// Extract a minimal tight snippet around `match_offset` with exact 1-based line number
    /// (uses `NL_STRIDE` checkpoints so computing `line` touches `<= 8 KiB` instead of `0..match_offset`).
    pub fn extract_snippet(
        &self,
        match_offset: usize,
        match_len: usize,
        context_bytes: usize,
    ) -> Result<(Snippet, QueryStats), String> {
        self.extract_snippet_opt(match_offset, match_len, context_bytes, true)
    }

    /// Extract a minimal tight snippet without computing line number (`line = 0`, minimal LF walk).
    pub fn extract_snippet_no_line(
        &self,
        match_offset: usize,
        match_len: usize,
        context_bytes: usize,
    ) -> Result<(Snippet, QueryStats), String> {
        self.extract_snippet_opt(match_offset, match_len, context_bytes, false)
    }

    fn extract_snippet_opt(
        &self,
        match_offset: usize,
        match_len: usize,
        context_bytes: usize,
        with_line: bool,
    ) -> Result<(Snippet, QueryStats), String> {
        let mut stats = QueryStats::default();
        let m_off = match_offset.min(self.raw_len);
        let m_end = m_off.saturating_add(match_len).min(self.raw_len);
        let s_start = m_off.saturating_sub(context_bytes);
        let s_end = m_end.saturating_add(context_bytes).min(self.raw_len);
        let text = self.extract_range_into(s_start, s_end, &mut stats)?;
        let line = if with_line {
            self.count_nl_before_global(m_off, &mut stats)? + 1
        } else {
            0
        };
        Ok((
            Snippet {
                match_offset: m_off,
                match_len: m_end - m_off,
                line,
                snippet_start: s_start,
                text,
            },
            stats,
        ))
    }

    /// Batch snippet extraction sharing one `ChunkCache` per block (and single-pass line index
    /// when a block has many hits).
    pub fn extract_snippets(
        &self,
        matches: &[(usize, usize)],
        context_bytes: usize,
    ) -> Result<(Vec<Snippet>, QueryStats), String> {
        let mut stats = QueryStats::default();
        let mut out = Vec::with_capacity(matches.len());
        let mut block_caches: Vec<ChunkCache> = self.blocks.iter().map(ChunkCache::for_block).collect();
        let mut full_blocks: Vec<Option<(Vec<u8>, Vec<usize>, usize)>> = vec![None; self.blocks.len()];
        let mut hits_per_block = vec![0usize; self.blocks.len()];
        for &(m_off, _) in matches {
            for (bi, blk) in self.blocks.iter().enumerate() {
                if m_off >= blk.raw_start && m_off < blk.raw_start + blk.raw_len {
                    hits_per_block[bi] += 1;
                    break;
                }
            }
        }
        for &(match_offset, match_len) in matches {
            let m_off = match_offset.min(self.raw_len);
            let m_end = m_off.saturating_add(match_len).min(self.raw_len);
            let s_start = m_off.saturating_sub(context_bytes);
            let s_end = m_end.saturating_add(context_bytes).min(self.raw_len);
            let owner = self.blocks.iter().position(|b| s_start >= b.raw_start && s_end <= b.raw_start + b.raw_len);
            if let Some(bi) = owner {
                let blk = &self.blocks[bi];
                if hits_per_block[bi] >= 16 {
                    if full_blocks[bi].is_none() {
                        let raw = blk.decompress_all()?;
                        stats.bytes_decompressed += raw.len() as u64;
                        stats.bytes_read += blk.chunks_blob.len() as u64;
                        stats.crc_checks += (blk.chunk_offs.len() - 1) as u64;
                        let li = build_line_index(&raw);
                        let mut prior_nl = 0usize;
                        for (pbi, pb) in self.blocks[..bi].iter().enumerate() {
                            prior_nl += pb.count_nl_before_cached(pb.raw_len, &mut block_caches[pbi], &mut stats)?;
                        }
                        full_blocks[bi] = Some((raw, li, prior_nl));
                    }
                    let (raw, li, prior_nl) = full_blocks[bi].as_ref().unwrap();
                    let line = prior_nl + offset_to_line(li, m_off - blk.raw_start);
                    out.push(Snippet {
                        match_offset: m_off,
                        match_len: m_end - m_off,
                        line,
                        snippet_start: s_start,
                        text: raw[s_start - blk.raw_start..s_end - blk.raw_start].to_vec(),
                    });
                    continue;
                }
                let ls = s_start - blk.raw_start;
                let le = s_end - blk.raw_start;
                let text = blk.extract_range_cached(ls, le, &mut block_caches[bi], &mut stats)?;
                let mut nl = blk.count_nl_before_cached(m_off - blk.raw_start, &mut block_caches[bi], &mut stats)?;
                for (pbi, pb) in self.blocks[..bi].iter().enumerate() {
                    nl += pb.count_nl_before_cached(pb.raw_len, &mut block_caches[pbi], &mut stats)?;
                }
                out.push(Snippet {
                    match_offset: m_off,
                    match_len: m_end - m_off,
                    line: nl + 1,
                    snippet_start: s_start,
                    text,
                });
                continue;
            }
            let (sn, st) = self.extract_snippet(match_offset, match_len, context_bytes)?;
            stats.merge(st);
            out.push(sn);
        }
        Ok((out, stats))
    }

    fn count_nl_before_global(&self, end: usize, stats: &mut QueryStats) -> Result<usize, String> {
        let mut n = 0usize;
        let end = end.min(self.raw_len);
        for blk in &self.blocks {
            if end <= blk.raw_start {
                break;
            }
            let le = (end - blk.raw_start).min(blk.raw_len);
            let mut cache = ChunkCache::for_block(blk);
            n += blk.count_nl_before_cached(le, &mut cache, stats)?;
        }
        Ok(n)
    }

    /// Locate phrase occurrences (exact when `case_sensitive`, or anchored ASCII case-insensitive).
    pub fn search_phrase(
        &self,
        phrase: &[u8],
        case_sensitive: bool,
        limit: Option<usize>,
    ) -> Result<(Vec<usize>, QueryStats), String> {
        if case_sensitive {
            return self.locate(phrase, limit);
        }
        let mut stats = QueryStats::default();
        if phrase.is_empty() || self.raw_len == 0 {
            return Ok((Vec::new(), stats));
        }
        let lower_p: Vec<u8> = phrase.iter().map(|b| b.to_ascii_lowercase()).collect();
        let anchor_len = phrase.len().min(3);
        let mut seeds: Vec<Vec<u8>> = vec![Vec::new()];
        for &b in &lower_p[..anchor_len] {
            if b.is_ascii_alphabetic() && seeds.len() <= 8 {
                let mut next = Vec::with_capacity(seeds.len() * 2);
                for s in seeds {
                    let mut a = s.clone();
                    a.push(b);
                    next.push(a);
                    let mut u = s;
                    u.push(b.to_ascii_uppercase());
                    next.push(u);
                }
                seeds = next;
            } else {
                for s in &mut seeds {
                    s.push(b);
                }
            }
        }
        let mut cands = BTreeSet::new();
        for seed in &seeds {
            let (pos, st) = self.locate(seed, None)?;
            stats.merge(st);
            for p in pos {
                cands.insert(p);
            }
        }
        let mut hits = Vec::new();
        for p in cands {
            if p + phrase.len() > self.raw_len {
                continue;
            }
            let win = self.extract_range_into(p, p + phrase.len(), &mut stats)?;
            if win.eq_ignore_ascii_case(phrase) {
                hits.push(p);
                if limit.is_some_and(|l| hits.len() >= l) {
                    break;
                }
            }
        }
        Ok((hits, stats))
    }

    /// Wildcard glob search (`*` matches 0+ non-newline bytes, `?` matches 1 non-newline byte).
    pub fn search_wildcard(
        &self,
        glob: &[u8],
        limit: Option<usize>,
    ) -> Result<(Vec<(usize, usize)>, QueryStats), String> {
        let re = wildcard_to_regex(glob);
        self.search_regex(&re, limit)
    }

    /// Pure-Rust linear-time Thompson NFA regex search with FM-index mandatory-literal prefiltering.
    /// Returns sorted `(start_offset, match_len)` pairs (leftmost non-overlapping per line).
    pub fn search_regex(
        &self,
        pattern: &str,
        limit: Option<usize>,
    ) -> Result<(Vec<(usize, usize)>, QueryStats), String> {
        let mut stats = QueryStats::default();
        if self.raw_len == 0 {
            return Ok((Vec::new(), stats));
        }
        let nfa = Nfa::compile(pattern)?;
        let mut nfa_sc = NfaScratch::new(nfa.states.len());
        let mut line_hits = Vec::new();
        if !nfa.anchors.is_empty() {
            let mut hits = Vec::new();
            for blk in &self.blocks {
                let mut cache = ChunkCache::for_block(blk);
                let mut best: Option<(&[u8], usize, usize)> = None;
                let mut block_possible = true;
                for lit in &nfa.anchors {
                    let (lo, hi) = blk.backward_search(lit, &mut cache, &mut stats)?;
                    if lo >= hi {
                        block_possible = false;
                        break;
                    }
                    let count = hi - lo;
                    let replace = match best {
                        None => true,
                        Some((bl, blo, bhi)) => {
                            let bcnt = bhi - blo;
                            count < bcnt || (count == bcnt && lit.len() > bl.len())
                        }
                    };
                    if replace {
                        best = Some((lit.as_slice(), lo, hi));
                    }
                }
                if !block_possible {
                    continue;
                }
                let (anchor, lo, hi) = best.unwrap();
                // When even the rarest mandatory literal is dense inside one block, one ILP
                // BWT inverse + anchor-prefiltered NFA scan beats hundreds of LF walks.
                if hi - lo > DENSE_REGEX_FALLBACK_HITS {
                    let raw = blk.decompress_all()?;
                    stats.bytes_decompressed += raw.len() as u64;
                    stats.bytes_read += blk.chunks_blob.len() as u64;
                    stats.crc_checks += (blk.chunk_offs.len() - 1) as u64;
                    let mut ls = 0usize;
                    for (i, &b) in raw.iter().enumerate() {
                        if b == b'\n' {
                            nfa.find_all_line_scratch(&raw[ls..i], &mut nfa_sc, &mut line_hits);
                            for &(ms, me) in &line_hits {
                                hits.push((blk.raw_start + ls + ms, me - ms));
                                if limit.is_some_and(|l| hits.len() >= l) {
                                    return Ok((hits, stats));
                                }
                            }
                            ls = i + 1;
                        }
                    }
                    if ls < raw.len() {
                        nfa.find_all_line_scratch(&raw[ls..], &mut nfa_sc, &mut line_hits);
                        for &(ms, me) in &line_hits {
                            hits.push((blk.raw_start + ls + ms, me - ms));
                            if limit.is_some_and(|l| hits.len() >= l) {
                                return Ok((hits, stats));
                            }
                        }
                    }
                    continue;
                }
                if hi - lo >= 16 {
                    cache.ensure_sa_bits(blk);
                }
                let mut cands = Vec::with_capacity(hi - lo);
                for row in lo..hi {
                    cands.push(blk.locate_row(row, &mut cache, &mut stats)?);
                }
                cands.sort_unstable();
                let mut seen_end = 0usize;
                let mut has_seen = false;
                for pos in cands {
                    if has_seen && pos < seen_end {
                        continue;
                    }
                    let win_s = pos.saturating_sub(128);
                    let win_e = (pos + anchor.len() + 128).min(blk.raw_len);
                    let win = blk.extract_range_cached(win_s, win_e, &mut cache, &mut stats)?;
                    let rel = pos - win_s;
                    let ls = match win[..rel].iter().rposition(|&b| b == b'\n') {
                        Some(p) => win_s + p + 1,
                        None if win_s == 0 => 0,
                        None => self.expand_line_left_cached(blk, win_s, &mut cache, &mut stats)?,
                    };
                    let le = match win[rel + anchor.len()..].iter().position(|&b| b == b'\n') {
                        Some(p) => pos + anchor.len() + p,
                        None if win_e == blk.raw_len => blk.raw_len,
                        None => self.expand_line_right_cached(blk, win_e, &mut cache, &mut stats)?,
                    };
                    if has_seen && ls < seen_end {
                        continue;
                    }
                    let owned;
                    let line: &[u8] = if ls >= win_s && le <= win_e {
                        &win[ls - win_s..le - win_s]
                    } else {
                        owned = blk.extract_range_cached(ls, le, &mut cache, &mut stats)?;
                        &owned
                    };
                    has_seen = true;
                    seen_end = le;
                    nfa.find_all_line_scratch(line, &mut nfa_sc, &mut line_hits);
                    for &(ms, me) in &line_hits {
                        hits.push((blk.raw_start + ls + ms, me - ms));
                        if limit.is_some_and(|l| hits.len() >= l) {
                            return Ok((hits, stats));
                        }
                    }
                }
            }
            if self.blocks.len() > 1 {
                for bi in 0..(self.blocks.len() - 1) {
                    let boundary = self.blocks[bi].raw_start + self.blocks[bi].raw_len;
                    let seam_s = boundary.saturating_sub(512);
                    let seam_e = (boundary + 512).min(self.raw_len);
                    let seam = self.extract_range_into(seam_s, seam_e, &mut stats)?;
                    nfa.find_all_line_scratch(&seam, &mut nfa_sc, &mut line_hits);
                    for &(ms, me) in &line_hits {
                        let gs = seam_s + ms;
                        let ge = seam_s + me;
                        if gs < boundary && ge > boundary {
                            hits.push((gs, ge - gs));
                        }
                    }
                }
                hits.sort_unstable();
                hits.dedup();
                if let Some(l) = limit {
                    hits.truncate(l);
                }
            }
            return Ok((hits, stats));
        }

        let mut hits = Vec::new();
        let mut off = 0usize;
        let mut carry: Vec<u8> = Vec::new();
        let mut carry_start = 0usize;
        while off < self.raw_len {
            let end = (off + 64 * 1024).min(self.raw_len);
            let chunk = self.extract_range_into(off, end, &mut stats)?;
            let mut pos = 0usize;
            for (i, &b) in chunk.iter().enumerate() {
                if b == b'\n' {
                    if !carry.is_empty() {
                        carry.extend_from_slice(&chunk[pos..i]);
                        nfa.find_all_line_scratch(&carry, &mut nfa_sc, &mut line_hits);
                        for &(ms, me) in &line_hits {
                            hits.push((carry_start + ms, me - ms));
                            if limit.is_some_and(|l| hits.len() >= l) {
                                return Ok((hits, stats));
                            }
                        }
                        carry.clear();
                    } else {
                        nfa.find_all_line_scratch(&chunk[pos..i], &mut nfa_sc, &mut line_hits);
                        for &(ms, me) in &line_hits {
                            hits.push((off + pos + ms, me - ms));
                            if limit.is_some_and(|l| hits.len() >= l) {
                                return Ok((hits, stats));
                            }
                        }
                    }
                    pos = i + 1;
                    carry_start = off + pos;
                }
            }
            if pos < chunk.len() {
                if carry.is_empty() {
                    carry_start = off + pos;
                }
                carry.extend_from_slice(&chunk[pos..]);
            }
            off = end;
        }
        if !carry.is_empty() {
            nfa.find_all_line_scratch(&carry, &mut nfa_sc, &mut line_hits);
            for &(ms, me) in &line_hits {
                hits.push((carry_start + ms, me - ms));
                if limit.is_some_and(|l| hits.len() >= l) {
                    break;
                }
            }
        }
        Ok((hits, stats))
    }

    fn expand_line_left_cached(
        &self,
        blk: &FmBlock,
        mut ls: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<usize, String> {
        let mut scanned = 0usize;
        while ls > 0 && scanned < 4096 {
            let ws = ls.saturating_sub(512);
            let buf = blk.extract_range_cached(ws, ls, cache, stats)?;
            if let Some(rel) = buf.iter().rposition(|&b| b == b'\n') {
                return Ok(ws + rel + 1);
            }
            scanned += ls - ws;
            ls = ws;
        }
        Ok(ls)
    }

    fn expand_line_right_cached(
        &self,
        blk: &FmBlock,
        mut le: usize,
        cache: &mut ChunkCache,
        stats: &mut QueryStats,
    ) -> Result<usize, String> {
        let mut scanned = 0usize;
        while le < blk.raw_len && scanned < 4096 {
            let we = (le + 512).min(blk.raw_len);
            let buf = blk.extract_range_cached(le, we, cache, stats)?;
            if let Some(rel) = buf.iter().position(|&b| b == b'\n') {
                return Ok(le + rel);
            }
            scanned += we - le;
            le = we;
        }
        Ok(le)
    }
}

fn find_all_naive(hay: &[u8], needle: &[u8]) -> Vec<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let first = needle[0];
    let mut i = 0usize;
    let lim = hay.len() - needle.len();
    while i <= lim {
        if hay[i] == first && &hay[i..i + needle.len()] == needle {
            out.push(i);
        }
        i += 1;
    }
    out
}

fn wildcard_to_regex(glob: &[u8]) -> String {
    let mut out = String::with_capacity(glob.len() * 2);
    for &b in glob {
        match b {
            b'*' => out.push_str(".*"),
            b'?' => out.push('.'),
            b'.' | b'+' | b'^' | b'$' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'|' | b'\\' => {
                out.push('\\');
                out.push(b as char);
            }
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c as char),
            raw => {
                use core::fmt::Write;
                let _ = write!(&mut out, "\\x{raw:02x}");
            }
        }
    }
    out
}

// ---------- Pure-Rust linear-time Thompson NFA regex engine ----------

#[derive(Debug, Clone)]
enum Ast {
    Empty,
    Byte(u8),
    Dot,
    Class { ranges: Vec<(u8, u8)>, negated: bool },
    AnchorStart,
    AnchorEnd,
    Seq(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat { inner: Box<Ast>, min: u8, max: Option<u8> },
}

struct RegexParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> RegexParser<'a> {
    fn parse(src: &'a str) -> Result<Ast, String> {
        if src.len() > MAX_REGEX_PATTERN {
            return Err("regex exceeds maximum pattern length".to_string());
        }
        let mut p = Self {
            src: src.as_bytes(),
            pos: 0,
        };
        let ast = p.parse_alt()?;
        if p.pos != p.src.len() {
            return Err("unexpected trailing token in regex".to_string());
        }
        Ok(ast)
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_alt(&mut self) -> Result<Ast, String> {
        let mut branches = vec![self.parse_seq()?];
        while self.peek() == Some(b'|') {
            self.pos += 1;
            branches.push(self.parse_seq()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Ast::Alt(branches))
        }
    }

    fn parse_seq(&mut self) -> Result<Ast, String> {
        let mut items = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'|' || b == b')' {
                break;
            }
            let atom = self.parse_atom()?;
            let rep = match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    Ast::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: None,
                    }
                }
                Some(b'+') => {
                    self.pos += 1;
                    Ast::Repeat {
                        inner: Box::new(atom),
                        min: 1,
                        max: None,
                    }
                }
                Some(b'?') => {
                    self.pos += 1;
                    Ast::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: Some(1),
                    }
                }
                _ => atom,
            };
            items.push(rep);
        }
        if items.is_empty() {
            Ok(Ast::Empty)
        } else if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(Ast::Seq(items))
        }
    }

    fn parse_atom(&mut self) -> Result<Ast, String> {
        let b = self.next().ok_or_else(|| "unexpected end of regex".to_string())?;
        match b {
            b'.' => Ok(Ast::Dot),
            b'^' => Ok(Ast::AnchorStart),
            b'$' => Ok(Ast::AnchorEnd),
            b'(' => {
                let inner = self.parse_alt()?;
                if self.next() != Some(b')') {
                    return Err("unclosed '(' in regex".to_string());
                }
                Ok(inner)
            }
            b'[' => self.parse_class(),
            b'\\' => self.parse_escape(),
            b'*' | b'+' | b'?' => Err("dangling quantifier in regex".to_string()),
            other => Ok(Ast::Byte(other)),
        }
    }

    fn parse_escape(&mut self) -> Result<Ast, String> {
        let e = self.next().ok_or_else(|| "trailing backslash in regex".to_string())?;
        Ok(match e {
            b'n' => Ast::Byte(b'\n'),
            b'r' => Ast::Byte(b'\r'),
            b't' => Ast::Byte(b'\t'),
            b'd' => Ast::Class {
                ranges: vec![(b'0', b'9')],
                negated: false,
            },
            b'D' => Ast::Class {
                ranges: vec![(b'0', b'9')],
                negated: true,
            },
            b'w' => Ast::Class {
                ranges: vec![(b'0', b'9'), (b'A', b'Z'), (b'_', b'_'), (b'a', b'z')],
                negated: false,
            },
            b'W' => Ast::Class {
                ranges: vec![(b'0', b'9'), (b'A', b'Z'), (b'_', b'_'), (b'a', b'z')],
                negated: true,
            },
            b's' => Ast::Class {
                ranges: vec![(b' ', b' '), (b'\t', b'\t'), (b'\r', b'\r'), (b'\n', b'\n')],
                negated: false,
            },
            b'S' => Ast::Class {
                ranges: vec![(b' ', b' '), (b'\t', b'\t'), (b'\r', b'\r'), (b'\n', b'\n')],
                negated: true,
            },
            b'x' => {
                let h1 = self.next().ok_or_else(|| "truncated \\x escape".to_string())?;
                let h2 = self.next().ok_or_else(|| "truncated \\x escape".to_string())?;
                let hex = |c: u8| -> Result<u8, String> {
                    match c {
                        b'0'..=b'9' => Ok(c - b'0'),
                        b'a'..=b'f' => Ok(c - b'a' + 10),
                        b'A'..=b'F' => Ok(c - b'A' + 10),
                        _ => Err("invalid hex digit in regex \\x".to_string()),
                    }
                };
                Ast::Byte((hex(h1)? << 4) | hex(h2)?)
            }
            other => Ast::Byte(other),
        })
    }

    fn parse_class(&mut self) -> Result<Ast, String> {
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while let Some(b) = self.peek() {
            if b == b']' && !ranges.is_empty() {
                self.pos += 1;
                return Ok(Ast::Class { ranges, negated });
            }
            self.pos += 1;
            let lo = if b == b'\\' {
                match self.parse_escape()? {
                    Ast::Byte(x) => x,
                    Ast::Class { ranges: sub, negated: false } => {
                        ranges.extend(sub);
                        continue;
                    }
                    _ => return Err("unsupported escape inside character class".to_string()),
                }
            } else {
                b
            };
            if self.peek() == Some(b'-') && self.src.get(self.pos + 1).is_some_and(|&c| c != b']') {
                self.pos += 1;
                let hi_b = self.next().ok_or_else(|| "unclosed character class".to_string())?;
                let hi = if hi_b == b'\\' {
                    match self.parse_escape()? {
                        Ast::Byte(x) => x,
                        _ => return Err("invalid range end in character class".to_string()),
                    }
                } else {
                    hi_b
                };
                if hi < lo {
                    return Err("inverted character class range".to_string());
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Err("unclosed '[' in regex".to_string())
    }
}

fn collect_mandatory_literals(ast: &Ast, out: &mut Vec<Vec<u8>>) {
    match ast {
        Ast::Byte(b) => out.push(vec![*b]),
        Ast::Seq(items) => {
            let mut cur = Vec::new();
            for item in items {
                match item {
                    Ast::Byte(b) => cur.push(*b),
                    other => {
                        if !cur.is_empty() {
                            out.push(core::mem::take(&mut cur));
                        }
                        collect_mandatory_literals(other, out);
                    }
                }
            }
            if !cur.is_empty() {
                out.push(cur);
            }
        }
        Ast::Repeat { inner, min: 1.., .. } => collect_mandatory_literals(inner, out),
        _ => {}
    }
}

fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    let nlen = needle.len();
    if nlen == 0 {
        return true;
    }
    if nlen > hay.len() {
        return false;
    }
    let first = needle[0];
    let limit = hay.len() - nlen;
    let mut i = 0usize;
    while i <= limit {
        if hay[i] == first && &hay[i..i + nlen] == needle {
            return true;
        }
        i += 1;
    }
    false
}

fn compute_start_mask(states: &[State], start: usize) -> ([bool; 256], bool) {
    let mut mask = [false; 256];
    let mut can_match_empty = false;
    let mut seen = vec![false; states.len()];
    let mut stack = vec![start];
    while let Some(st) = stack.pop() {
        if seen[st] {
            continue;
        }
        seen[st] = true;
        match &states[st] {
            State::Split(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            State::AnchorStart(n) | State::AnchorEnd(n) => stack.push(*n),
            State::Byte(c, _) => mask[*c as usize] = true,
            State::Dot(_) => {
                for b in 0..=255u8 {
                    if b != b'\n' {
                        mask[b as usize] = true;
                    }
                }
            }
            State::Class { ranges, negated, .. } => {
                for b in 0..=255u8 {
                    let hit = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
                    if hit != *negated {
                        mask[b as usize] = true;
                    }
                }
            }
            State::Match => can_match_empty = true,
        }
    }
    (mask, can_match_empty)
}

struct NfaScratch {
    cur: Vec<usize>,
    next: Vec<usize>,
    seeds: Vec<usize>,
    stack: Vec<usize>,
    seen: Vec<u32>,
    stamp: u32,
}

impl NfaScratch {
    fn new(n_states: usize) -> Self {
        Self {
            cur: Vec::with_capacity(16),
            next: Vec::with_capacity(16),
            seeds: Vec::with_capacity(16),
            stack: Vec::with_capacity(16),
            seen: vec![0u32; n_states],
            stamp: 1,
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        if self.stamp >= u32::MAX - 2 {
            self.seen.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.stamp
    }
}

#[derive(Debug, Clone)]
enum State {
    Byte(u8, usize),
    Dot(usize),
    Class { ranges: Vec<(u8, u8)>, negated: bool, next: usize },
    AnchorStart(usize),
    AnchorEnd(usize),
    Split(usize, usize),
    Match,
}

/// Pure-Rust linear-time Thompson NFA matcher.
#[derive(Debug, Clone)]
pub struct Nfa {
    states: Vec<State>,
    start: usize,
    anchors: Vec<Vec<u8>>,
    start_byte_ok: [bool; 256],
    can_match_empty: bool,
}

impl Nfa {
    pub fn compile(pattern: &str) -> Result<Self, String> {
        let ast = RegexParser::parse(pattern)?;
        let mut raw_anchors = Vec::new();
        collect_mandatory_literals(&ast, &mut raw_anchors);
        raw_anchors.retain(|a| !a.is_empty());
        if raw_anchors.iter().any(|a| a.len() >= 2) {
            raw_anchors.retain(|a| a.len() >= 2);
        }
        raw_anchors.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        raw_anchors.dedup();
        // Drop literals already subsumed as substrings of a longer mandatory literal.
        let mut anchors: Vec<Vec<u8>> = Vec::with_capacity(raw_anchors.len());
        for cand in raw_anchors {
            if !anchors.iter().any(|kept| contains_bytes(kept, &cand)) {
                anchors.push(cand);
            }
        }
        let mut states = Vec::new();
        let (start, ends) = compile_ast(&ast, &mut states)?;
        if states.len() > MAX_REGEX_STATES {
            return Err("regex NFA exceeds state limit".to_string());
        }
        let match_id = states.len();
        states.push(State::Match);
        patch(&mut states, &ends, match_id);
        let (start_byte_ok, can_match_empty) = compute_start_mask(&states, start);
        Ok(Self {
            states,
            start,
            anchors,
            start_byte_ok,
            can_match_empty,
        })
    }

    pub fn mandatory_literal(&self) -> Option<Vec<u8>> {
        self.anchors.first().cloned()
    }

    /// All mandatory literal fragments that must appear in every matching line.
    pub fn mandatory_literals(&self) -> &[Vec<u8>] {
        &self.anchors
    }

    /// Find all non-overlapping `(start, end)` matches within a single line (no `\n`).
    pub fn find_all_line(&self, line: &[u8]) -> Vec<(usize, usize)> {
        let mut sc = NfaScratch::new(self.states.len());
        let mut hits = Vec::new();
        self.find_all_line_scratch(line, &mut sc, &mut hits);
        hits
    }

    fn find_all_line_scratch(
        &self,
        line: &[u8],
        sc: &mut NfaScratch,
        hits: &mut Vec<(usize, usize)>,
    ) {
        hits.clear();
        for lit in &self.anchors {
            if !contains_bytes(line, lit) {
                return;
            }
        }
        let len = line.len();
        let mut from = 0usize;
        while from <= len {
            let mut found = None;
            let mut s = from;
            while s < len {
                if self.start_byte_ok[line[s] as usize] {
                    if let Some(e) = self.match_from_scratch(line, s, sc) {
                        found = Some((s, e));
                        break;
                    }
                }
                s += 1;
            }
            if found.is_none() && self.can_match_empty {
                if let Some(e) = self.match_from_scratch(line, len, sc) {
                    found = Some((len, e));
                }
            }
            match found {
                Some((ms, me)) => {
                    hits.push((ms, me));
                    from = if me > ms { me } else { ms + 1 };
                }
                None => break,
            }
        }
    }

    fn epsilon_closure_scratch(
        &self,
        line: &[u8],
        pos: usize,
        into_cur: bool,
        sc: &mut NfaScratch,
        stamp: u32,
    ) {
        while let Some(st) = sc.stack.pop() {
            if sc.seen[st] == stamp {
                continue;
            }
            sc.seen[st] = stamp;
            match self.states[st] {
                State::Split(a, b) => {
                    sc.stack.push(a);
                    sc.stack.push(b);
                }
                State::AnchorStart(n) => {
                    if pos == 0 {
                        sc.stack.push(n);
                    }
                }
                State::AnchorEnd(n) => {
                    if pos == line.len() {
                        sc.stack.push(n);
                    }
                }
                _ => {
                    if into_cur {
                        sc.cur.push(st);
                    } else {
                        sc.next.push(st);
                    }
                }
            }
        }
    }

    fn match_from_scratch(&self, line: &[u8], start: usize, sc: &mut NfaScratch) -> Option<usize> {
        sc.cur.clear();
        sc.stack.clear();
        sc.stack.push(self.start);
        let stamp = sc.next_stamp();
        self.epsilon_closure_scratch(line, start, true, sc, stamp);
        let mut best_end: Option<usize> =
            if sc.cur.iter().any(|&s| matches!(self.states[s], State::Match)) {
                Some(start)
            } else {
                None
            };
        let mut pos = start;
        while !sc.cur.is_empty() && pos < line.len() {
            let b = line[pos];
            sc.seeds.clear();
            for &st in &sc.cur {
                match &self.states[st] {
                    State::Byte(c, nx) if *c == b => sc.seeds.push(*nx),
                    State::Dot(nx) if b != b'\n' => sc.seeds.push(*nx),
                    State::Class { ranges, negated, next: nx } => {
                        let hit = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
                        if hit != *negated {
                            sc.seeds.push(*nx);
                        }
                    }
                    _ => {}
                }
            }
            if sc.seeds.is_empty() {
                break;
            }
            pos += 1;
            let nstamp = sc.next_stamp();
            sc.next.clear();
            sc.stack.clear();
            sc.stack.extend_from_slice(&sc.seeds);
            self.epsilon_closure_scratch(line, pos, false, sc, nstamp);
            if sc.next.iter().any(|&s| matches!(self.states[s], State::Match)) {
                best_end = Some(pos);
            }
            core::mem::swap(&mut sc.cur, &mut sc.next);
        }
        best_end
    }
}

#[derive(Clone, Copy)]
enum OutSlot {
    Next(usize),
    SplitA(usize),
    SplitB(usize),
}

fn patch(states: &mut [State], slots: &[OutSlot], target: usize) {
    for &slot in slots {
        match slot {
            OutSlot::Next(idx) => match &mut states[idx] {
                State::Byte(_, n)
                | State::Dot(n)
                | State::Class { next: n, .. }
                | State::AnchorStart(n)
                | State::AnchorEnd(n) => *n = target,
                _ => {}
            },
            OutSlot::SplitA(idx) => {
                if let State::Split(a, _) = &mut states[idx] {
                    *a = target;
                }
            }
            OutSlot::SplitB(idx) => {
                if let State::Split(_, b) = &mut states[idx] {
                    *b = target;
                }
            }
        }
    }
}

fn compile_ast(ast: &Ast, states: &mut Vec<State>) -> Result<(usize, Vec<OutSlot>), String> {
    if states.len() > MAX_REGEX_STATES {
        return Err("regex NFA exceeds state limit".to_string());
    }
    Ok(match ast {
        Ast::Empty => {
            let s = states.len();
            states.push(State::Split(usize::MAX, usize::MAX));
            (s, vec![OutSlot::SplitA(s)])
        }
        Ast::Byte(b) => {
            let s = states.len();
            states.push(State::Byte(*b, usize::MAX));
            (s, vec![OutSlot::Next(s)])
        }
        Ast::Dot => {
            let s = states.len();
            states.push(State::Dot(usize::MAX));
            (s, vec![OutSlot::Next(s)])
        }
        Ast::Class { ranges, negated } => {
            let s = states.len();
            states.push(State::Class {
                ranges: ranges.clone(),
                negated: *negated,
                next: usize::MAX,
            });
            (s, vec![OutSlot::Next(s)])
        }
        Ast::AnchorStart => {
            let s = states.len();
            states.push(State::AnchorStart(usize::MAX));
            (s, vec![OutSlot::Next(s)])
        }
        Ast::AnchorEnd => {
            let s = states.len();
            states.push(State::AnchorEnd(usize::MAX));
            (s, vec![OutSlot::Next(s)])
        }
        Ast::Seq(items) => {
            let mut it = items.iter();
            let first = it.next().unwrap();
            let (start, mut ends) = compile_ast(first, states)?;
            for item in it {
                let (ns, ne) = compile_ast(item, states)?;
                patch(states, &ends, ns);
                ends = ne;
            }
            (start, ends)
        }
        Ast::Alt(branches) => {
            let mut it = branches.iter();
            let (mut start, mut ends) = compile_ast(it.next().unwrap(), states)?;
            for br in it {
                let (bs, be) = compile_ast(br, states)?;
                let sp = states.len();
                states.push(State::Split(start, bs));
                start = sp;
                ends.extend(be);
            }
            (start, ends)
        }
        Ast::Repeat { inner, min, max } => match (*min, *max) {
            (0, Some(1)) => {
                let (is, mut ie) = compile_ast(inner, states)?;
                let sp = states.len();
                states.push(State::Split(is, usize::MAX));
                ie.push(OutSlot::SplitB(sp));
                (sp, ie)
            }
            (0, None) => {
                let (is, ie) = compile_ast(inner, states)?;
                let sp = states.len();
                states.push(State::Split(is, usize::MAX));
                patch(states, &ie, sp);
                (sp, vec![OutSlot::SplitB(sp)])
            }
            (1, None) => {
                let (is, ie) = compile_ast(inner, states)?;
                let sp = states.len();
                states.push(State::Split(is, usize::MAX));
                patch(states, &ie, sp);
                (is, vec![OutSlot::SplitB(sp)])
            }
            _ => return Err("unsupported regex repeat bounds".to_string()),
        },
    })
}

/// Convenience helper checking substring counts across pre-extracted slices.
pub fn count_exact_in_raw(hay: &[u8], needle: &[u8]) -> usize {
    find_all_naive(hay, needle).len()
}

/// Build an in-memory line-start offset index for fast multi-hit snippet extraction.
pub fn build_line_index(text: &[u8]) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (i, &b) in text.iter().enumerate() {
        if b == b'\n' && i + 1 < text.len() {
            starts.push(i + 1);
        }
    }
    starts
}

/// Convert a byte offset to a 1-based line number using [`build_line_index`].
pub fn offset_to_line(line_starts: &[usize], offset: usize) -> usize {
    match line_starts.binary_search(&offset) {
        Ok(i) => i + 1,
        Err(i) => i.max(1),
    }
}

/// Return a map of term -> byte offsets using `FmIndex`.
pub fn locate_terms(idx: &FmIndex, terms: &[Vec<u8>]) -> Result<(HashMap<Vec<u8>, Vec<usize>>, QueryStats), String> {
    let mut out = HashMap::with_capacity(terms.len());
    let mut stats = QueryStats::default();
    for t in terms {
        let (hits, st) = idx.locate(t, None)?;
        stats.merge(st);
        out.insert(t.clone(), hits);
    }
    Ok((out, stats))
}
