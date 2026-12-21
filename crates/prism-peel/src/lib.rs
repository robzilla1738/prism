#![forbid(unsafe_code)]

pub mod jpeg_peel;
pub mod pdf_peel;
pub mod tar_peel;

use prism_isa::{
    adler32, crc32_ieee, crc32_update, write_varint, zig_zag_encode, IsaError,
};
use prism_vm::deflate_replay::{
    replay_deflate_decode, replay_deflate_decode_with_scratch, reverse_bits16, CL_ORDER, DIST_BASE, DIST_EXTRA, LEN_BASE, LEN_EXTRA,
    PREDICTOR_PROFILES, DeflateToken, ReferenceLzPredictor,
};
use prism_vm::transforms::{paeth_predictor, ycocg8_encode};
use std::borrow::Cow;

pub use jpeg_peel::{
    jpeg_component_quant_tables, peel_jpeg_v2_verified, peel_jpeg_verified, JpegDctHint, JpegGridComponent, PeeledJpegData,
    PeeledJpegV2Data,
};
pub use pdf_peel::{
    find_pdf_jpeg_streams, peel_pdf_verified, peel_pdf_verified_capped, PeeledPdfContainer,
    PeeledPdfSegment,
};
pub use tar_peel::{peel_tar_verified, PeeledTarContainer, PeeledTarEntry};

/// Default safety ceiling for unbounded raw DEFLATE / zlib / gzip peeling.
const MAX_DEFLATE_PLAIN_BYTES: usize = 512 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Clean-Room RFC 1951 BitReader & Dynamic-Width Huffman LUT
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_off: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_off: 0,
        }
    }

    #[inline]
    fn bits_remaining(&self) -> usize {
        if self.byte_pos >= self.data.len() {
            0
        } else {
            (self.data.len() - self.byte_pos)
                .saturating_mul(8)
                .saturating_sub(self.bit_off as usize)
        }
    }

    #[inline]
    fn peek_bits(&self, n: u8) -> u32 {
        if n == 0 {
            return 0;
        }
        let mut acc = 0u64;
        let mut loaded = 0u32;
        let mut idx = self.byte_pos;
        let target = (n as u32) + (self.bit_off as u32);
        while loaded < target && idx < self.data.len() {
            acc |= (self.data[idx] as u64) << loaded;
            loaded += 8;
            idx += 1;
        }
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        ((acc >> self.bit_off) as u32) & mask
    }

    #[inline]
    fn consume_bits(&mut self, n: u8) -> Result<(), IsaError> {
        if (n as usize) > self.bits_remaining() {
            return Err(IsaError::UnexpectedEof);
        }
        let total = (self.bit_off as usize) + (n as usize);
        self.byte_pos += total >> 3;
        self.bit_off = (total & 7) as u8;
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, IsaError> {
        if n == 0 {
            return Ok(0);
        }
        if (n as usize) > self.bits_remaining() {
            return Err(IsaError::UnexpectedEof);
        }
        let v = self.peek_bits(n);
        self.consume_bits(n)?;
        Ok(v)
    }

    fn align_to_byte_recording(&mut self) -> Result<u8, IsaError> {
        if self.bit_off == 0 {
            return Ok(0);
        }
        let rem = 8 - self.bit_off;
        let pad = self.read_bits(rem)? as u8;
        Ok(pad)
    }

    fn read_bytes_aligned(&mut self, len: usize) -> Result<&'a [u8], IsaError> {
        debug_assert_eq!(self.bit_off, 0);
        if len > self.data.len().saturating_sub(self.byte_pos) {
            return Err(IsaError::UnexpectedEof);
        }
        let s = &self.data[self.byte_pos..self.byte_pos + len];
        self.byte_pos += len;
        Ok(s)
    }
}

/// Sized to exact `1 << max_len` (`32..=32768` entries instead of always 32768!), cutting per-block
/// table build overhead by 10x–60x on real PDFs and ZIPs with hundreds of small DEFLATE blocks.
struct HuffDec {
    max_bits: u8,
    lut: Vec<(u16, u8)>,
}

impl HuffDec {
    fn from_lengths(lengths: &[u8]) -> Result<Self, IsaError> {
        let mut bl_count = [0u16; 16];
        let mut max_bits = 1u8;
        for &l in lengths {
            if l > 15 {
                return Err(IsaError::CorruptStream("Huffman length > 15"));
            }
            if l > 0 {
                bl_count[l as usize] = bl_count[l as usize]
                    .checked_add(1)
                    .ok_or(IsaError::CorruptStream("Huffman count overflow"))?;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }
        // Reject oversubscribed trees per RFC 1951 (incomplete trees remain allowed).
        let mut left = 1i32;
        for bits in 1..=15 {
            left = left
                .checked_mul(2)
                .and_then(|v| v.checked_sub(bl_count[bits] as i32))
                .ok_or(IsaError::CorruptStream("Huffman table overflow"))?;
            if left < 0 {
                return Err(IsaError::CorruptStream("oversubscribed Huffman table"));
            }
        }
        let mut next_code = [0u16; 16];
        let mut code = 0u16;
        for bits in 1..=15 {
            code = code.wrapping_add(bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        let tab_size = 1usize << (max_bits as usize);
        let mut lut = vec![(0u16, 0u8); tab_size];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let c = next_code[l as usize];
                next_code[l as usize] = next_code[l as usize].wrapping_add(1);
                let rev = reverse_bits16(c, l) as usize;
                let step = 1usize << (l as usize);
                let mut slot = rev;
                while slot < tab_size {
                    lut[slot] = (sym as u16, l);
                    slot += step;
                }
            }
        }
        Ok(Self { max_bits, lut })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, IsaError> {
        let peek = br.peek_bits(self.max_bits) as usize;
        let (sym, len) = self.lut[peek];
        if len == 0 {
            return Err(IsaError::CorruptStream("unassigned Huffman code"));
        }
        br.consume_bits(len)?;
        Ok(sym)
    }
}

#[derive(Debug)]
enum TracedBlockKind {
    Stored {
        pad_bits: u8,
        nlen_xor: u16,
    },
    Fixed {
        tokens: Vec<DeflateToken>,
    },
    Dynamic {
        hlit_m257: u8,
        hdist_m1: u8,
        hclen_m4: u8,
        cl_raw: Vec<u8>,
        rle_ops: Vec<(u8, u8)>,
        tokens: Vec<DeflateToken>,
    },
}

#[derive(Debug)]
struct TracedBlock {
    bfinal: u8,
    plain_len: usize,
    kind: TracedBlockKind,
}

#[derive(Debug)]
struct TracedDeflate {
    plaintext: Vec<u8>,
    blocks: Vec<TracedBlock>,
    consumed_bytes: usize,
    tail_pad_bits: u8,
    tail_pad_len: u8,
}

#[cfg(test)]
fn trace_raw_deflate(stream: &[u8]) -> Result<TracedDeflate, IsaError> {
    trace_raw_deflate_bounded(stream, MAX_DEFLATE_PLAIN_BYTES)
}

fn trace_raw_deflate_bounded(stream: &[u8], max_plain_len: usize) -> Result<TracedDeflate, IsaError> {
    let mut br = BitReader::new(stream);
    let init_cap = stream
        .len()
        .saturating_mul(2)
        .min(max_plain_len)
        .min(64 * 1024 * 1024);
    let mut plaintext = Vec::with_capacity(init_cap);
    let mut blocks = Vec::new();
    // RFC 1951 fixed literal/dist tables never change between blocks, so build
    // the two LUTs at most once per stream instead of once per fixed block.
    let mut fixed_lit: Option<HuffDec> = None;
    let mut fixed_dist: Option<HuffDec> = None;

    loop {
        let bfinal = br.read_bits(1)? as u8;
        let btype = br.read_bits(2)? as u8;
        let block_start_plain = plaintext.len();

        let kind = match btype {
            0 => {
                let pad_bits = br.align_to_byte_recording()?;
                let hdr = br.read_bytes_aligned(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                let nlen_xor = nlen ^ (!len);
                if nlen_xor != 0 {
                    return Err(IsaError::CorruptStream("DEFLATE stored NLEN mismatch"));
                }
                let raw = br.read_bytes_aligned(len as usize)?;
                if raw.len() > max_plain_len.saturating_sub(plaintext.len()) {
                    return Err(IsaError::CorruptStream("DEFLATE output exceeds bound"));
                }
                plaintext.extend_from_slice(raw);
                TracedBlockKind::Stored { pad_bits, nlen_xor }
            }
            1 => {
                if fixed_lit.is_none() {
                    let mut ll = [0u8; 288];
                    ll[0..=143].fill(8);
                    ll[144..=255].fill(9);
                    ll[256..=279].fill(7);
                    ll[280..=287].fill(8);
                    fixed_lit = Some(HuffDec::from_lengths(&ll)?);
                }
                if fixed_dist.is_none() {
                    let dl = [5u8; 32];
                    fixed_dist = Some(HuffDec::from_lengths(&dl)?);
                }
                let (Some(lit_dec), Some(dist_dec)) = (fixed_lit.as_ref(), fixed_dist.as_ref()) else {
                    return Err(IsaError::CorruptStream("fixed Huffman table missing"));
                };
                let tokens = decode_huff_tokens(&mut br, lit_dec, dist_dec, &mut plaintext, max_plain_len)?;
                TracedBlockKind::Fixed { tokens }
            }
            2 => {
                let hlit_m257 = br.read_bits(5)? as u8;
                let hdist_m1 = br.read_bits(5)? as u8;
                let hclen_m4 = br.read_bits(4)? as u8;
                let hlit = (hlit_m257 as usize) + 257;
                let hdist = (hdist_m1 as usize) + 1;
                let hclen = (hclen_m4 as usize) + 4;
                if hlit > 286 || hdist > 32 {
                    return Err(IsaError::CorruptStream("invalid HLIT/HDIST"));
                }

                let mut cl_raw = Vec::with_capacity(hclen);
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    let v = br.read_bits(3)? as u8;
                    cl_raw.push(v);
                    cl_lens[CL_ORDER[i]] = v;
                }
                let cl_dec = HuffDec::from_lengths(&cl_lens)?;

                // Transient code-length scratch in a stack array (HLIT+HDIST <= 318);
                // only `rle_ops`/`cl_raw` below are retained in the traced block.
                let total_lens = hlit + hdist;
                let mut all_lens = [0u8; 286 + 32];
                let mut all_lens_len = 0usize;
                let mut rle_ops = Vec::with_capacity(total_lens);
                while all_lens_len < total_lens {
                    let sym = cl_dec.decode(&mut br)? as u8;
                    match sym {
                        0..=15 => {
                            all_lens[all_lens_len] = sym;
                            all_lens_len += 1;
                            rle_ops.push((sym, 0));
                        }
                        16 => {
                            if all_lens_len == 0 {
                                return Err(IsaError::CorruptStream("CL 16 without predecessor"));
                            }
                            let extra = br.read_bits(2)? as u8;
                            let prev = all_lens[all_lens_len - 1];
                            let repeat = 3 + extra as usize;
                            if all_lens_len + repeat > total_lens {
                                return Err(IsaError::CorruptStream("CL RLE overran HLIT+HDIST"));
                            }
                            for _ in 0..repeat {
                                all_lens[all_lens_len] = prev;
                                all_lens_len += 1;
                            }
                            rle_ops.push((16, extra));
                        }
                        17 => {
                            let extra = br.read_bits(3)? as u8;
                            let repeat = 3 + extra as usize;
                            if all_lens_len + repeat > total_lens {
                                return Err(IsaError::CorruptStream("CL RLE overran HLIT+HDIST"));
                            }
                            for _ in 0..repeat {
                                all_lens[all_lens_len] = 0;
                                all_lens_len += 1;
                            }
                            rle_ops.push((17, extra));
                        }
                        18 => {
                            let extra = br.read_bits(7)? as u8;
                            let repeat = 11 + extra as usize;
                            if all_lens_len + repeat > total_lens {
                                return Err(IsaError::CorruptStream("CL RLE overran HLIT+HDIST"));
                            }
                            for _ in 0..repeat {
                                all_lens[all_lens_len] = 0;
                                all_lens_len += 1;
                            }
                            rle_ops.push((18, extra));
                        }
                        _ => return Err(IsaError::CorruptStream("invalid CL symbol")),
                    }
                }
                if all_lens_len != total_lens {
                    return Err(IsaError::CorruptStream("CL RLE overran HLIT+HDIST"));
                }
                let lit_dec = HuffDec::from_lengths(&all_lens[..hlit])?;
                let dist_dec = HuffDec::from_lengths(&all_lens[hlit..])?;
                let tokens = decode_huff_tokens(&mut br, &lit_dec, &dist_dec, &mut plaintext, max_plain_len)?;
                TracedBlockKind::Dynamic {
                    hlit_m257,
                    hdist_m1,
                    hclen_m4,
                    cl_raw,
                    rle_ops,
                    tokens,
                }
            }
            _ => return Err(IsaError::CorruptStream("invalid DEFLATE block type 3")),
        };

        blocks.push(TracedBlock {
            bfinal,
            plain_len: plaintext.len() - block_start_plain,
            kind,
        });

        if bfinal == 1 {
            break;
        }
    }

    let tail_pad_len = if br.bit_off == 0 { 0 } else { 8 - br.bit_off };
    let tail_pad_bits = if tail_pad_len > 0 {
        br.read_bits(tail_pad_len)? as u8
    } else {
        0
    };

    Ok(TracedDeflate {
        plaintext,
        blocks,
        consumed_bytes: br.byte_pos,
        tail_pad_bits,
        tail_pad_len,
    })
}

fn decode_huff_tokens(
    br: &mut BitReader<'_>,
    lit_dec: &HuffDec,
    dist_dec: &HuffDec,
    plaintext: &mut Vec<u8>,
    max_plain_len: usize,
) -> Result<Vec<DeflateToken>, IsaError> {
    let mut tokens = Vec::with_capacity(256);
    loop {
        let sym = lit_dec.decode(br)?;
        if sym < 256 {
            if plaintext.len() >= max_plain_len {
                return Err(IsaError::CorruptStream("DEFLATE output exceeds bound"));
            }
            let b = sym as u8;
            plaintext.push(b);
            tokens.push(DeflateToken::Literal(b));
        } else if sym == 256 {
            break;
        } else if sym <= 285 {
            let lidx = (sym - 257) as usize;
            let lextra_bits = LEN_EXTRA[lidx];
            let lextra = br.read_bits(lextra_bits)? as u16;
            let len = LEN_BASE[lidx] + lextra;
            let alt_258 = sym == 284 && lextra == 31;

            let dsym = dist_dec.decode(br)? as usize;
            if dsym >= 30 {
                return Err(IsaError::CorruptStream("invalid DEFLATE distance symbol >= 30"));
            }
            let dextra = br.read_bits(DIST_EXTRA[dsym])? as u16;
            let dist = DIST_BASE[dsym] + dextra;
            if (dist as usize) > plaintext.len() {
                return Err(IsaError::CorruptStream("DEFLATE distance precedes window start"));
            }
            let ml = len as usize;
            if ml > max_plain_len.saturating_sub(plaintext.len()) {
                return Err(IsaError::CorruptStream("DEFLATE output exceeds bound"));
            }
            let start = plaintext.len() - (dist as usize);
            // Overlapping matches repeat the last `dist` bytes; copying in
            // `dist`-sized chunks via extend_from_within yields identical bytes.
            let mut produced = 0usize;
            while produced < ml {
                let chunk = (dist as usize).min(ml - produced);
                plaintext.extend_from_within(start + produced..start + produced + chunk);
                produced += chunk;
            }
            tokens.push(DeflateToken::Match { len, dist, alt_258 });
        } else {
            return Err(IsaError::CorruptStream("invalid DEFLATE literal/length symbol > 285"));
        }
    }
    Ok(tokens)
}

/// Fast 512-token profile selector using optional `zlib` `FLEVEL` (`0..=3`) priority ordering
/// and early exit on `>= 97%` exact token hit rate!
fn select_best_predictor_profile(
    traced: &TracedDeflate,
    flevel_hint: Option<u8>,
    pred: &mut ReferenceLzPredictor,
) -> (u8, usize) {
    let order: &[u8] = match flevel_hint {
        Some(0) => &[0, 1, 6, 10, 16, 2, 15, 3, 14, 5, 13, 8, 12, 4, 11, 9, 7, 18, 17, 19, 20, 21],
        Some(1) => &[16, 2, 10, 15, 1, 0, 14, 5, 6, 3, 13, 8, 4, 12, 11, 9, 7, 18, 19, 20, 21, 17],
        Some(3) => &[11, 12, 4, 9, 13, 3, 8, 14, 7, 5, 15, 2, 10, 16, 6, 1, 0, 17, 19, 20, 21, 18],
        _ => &[14, 13, 12, 11, 3, 8, 15, 5, 4, 9, 16, 2, 10, 6, 7, 0, 1, 18, 17, 19, 20, 21],
    };

    let mut best_id = order[0];
    let mut best_hits = 0usize;
    let mut best_pct = 0usize;
    // Tokens actually examined per profile (loop stops at 4096). A profile
    // whose hits plus all remaining tokens cannot exceed the incumbent best
    // can never replace it (ties keep the earlier profile), so abandoning it
    // early leaves (best_id, best_pct) bit-identical.
    let probe_total = traced
        .blocks
        .iter()
        .map(|blk| match &blk.kind {
            TracedBlockKind::Stored { .. } => 0,
            TracedBlockKind::Fixed { tokens } | TracedBlockKind::Dynamic { tokens, .. } => tokens.len(),
        })
        .sum::<usize>()
        .min(4096);

    for &pid in order {
        pred.reset(pid);
        let mut hits = 0usize;
        let mut checked = 0usize;
        let mut cur_end = 0usize;

        'outer: for blk in &traced.blocks {
            if hits + (probe_total - checked) <= best_hits {
                break 'outer;
            }
            cur_end += blk.plain_len;
            match &blk.kind {
                TracedBlockKind::Stored { .. } => {
                    pred.advance(&traced.plaintext, blk.plain_len);
                }
                TracedBlockKind::Fixed { tokens } | TracedBlockKind::Dynamic { tokens, .. } => {
                    for &tok in tokens {
                        if pred.predict(&traced.plaintext, cur_end) == tok {
                            hits += 1;
                        }
                        let step = match tok {
                            DeflateToken::Literal(_) => 1,
                            DeflateToken::Match { len, .. } => len as usize,
                        };
                        pred.advance(&traced.plaintext, step);
                        checked += 1;
                        if checked >= 4096 {
                            break 'outer;
                        }
                        if hits + (probe_total - checked) <= best_hits {
                            break 'outer;
                        }
                    }
                }
            }
        }
        if hits > best_hits {
            best_hits = hits;
            best_id = pid;
            best_pct = if checked > 0 { hits * 100 / checked } else { 100 };
            if best_pct >= 99 {
                break;
            }
        }
    }
    debug_assert!((best_id as usize) < PREDICTOR_PROFILES.len());
    (best_id, best_pct)
}

fn encode_raw_deflate_recipe(
    traced: &TracedDeflate,
    flevel_hint: Option<u8>,
    pred: &mut ReferenceLzPredictor,
    out: &mut Vec<u8>,
) {
    let (profile_id, _hit_pct) = select_best_predictor_profile(traced, flevel_hint, pred);
    out.push(profile_id);
    write_varint(traced.blocks.len() as u64, out);

    pred.reset(profile_id);
    let mut block_end = 0usize;

    for blk in &traced.blocks {
        block_end += blk.plain_len;
        let btype: u8 = match &blk.kind {
            TracedBlockKind::Stored { .. } => 0,
            TracedBlockKind::Fixed { .. } => 1,
            TracedBlockKind::Dynamic { .. } => 2,
        };
        out.push((blk.bfinal & 1) | (btype << 1));
        write_varint(blk.plain_len as u64, out);

        match &blk.kind {
            TracedBlockKind::Stored { pad_bits, nlen_xor } => {
                out.push(*pad_bits);
                out.extend_from_slice(&nlen_xor.to_le_bytes());
                pred.advance(&traced.plaintext, blk.plain_len);
            }
            TracedBlockKind::Fixed { tokens } => {
                encode_token_residuals(&traced.plaintext, block_end, tokens, pred, out);
            }
            TracedBlockKind::Dynamic {
                hlit_m257,
                hdist_m1,
                hclen_m4,
                cl_raw,
                rle_ops,
                tokens,
            } => {
                out.push(*hlit_m257);
                out.push(*hdist_m1);
                out.push(*hclen_m4);
                out.extend_from_slice(cl_raw);
                write_varint(rle_ops.len() as u64, out);
                for &(sym, extra) in rle_ops {
                    out.push(sym);
                    if sym >= 16 {
                        out.push(extra);
                    }
                }
                encode_token_residuals(&traced.plaintext, block_end, tokens, pred, out);
            }
        }
    }

    out.push(traced.tail_pad_bits);
    out.push(traced.tail_pad_len);
}

fn encode_token_residuals(
    plaintext: &[u8],
    block_end: usize,
    tokens: &[DeflateToken],
    pred: &mut ReferenceLzPredictor,
    out: &mut Vec<u8>,
) {
    let mut idx = 0usize;
    while idx < tokens.len() {
        let mut hit_run = 0usize;
        // `predict` is a pure query and the predictor is not advanced between
        // the hit-run probe and the miss handling below, so the probe's guess
        // for the mismatching token is reused instead of recomputed.
        let mut guess = DeflateToken::Literal(0);
        while idx < tokens.len() {
            guess = pred.predict(plaintext, block_end);
            if guess == tokens[idx] {
                hit_run += 1;
                let step = match tokens[idx] {
                    DeflateToken::Literal(_) => 1,
                    DeflateToken::Match { len, .. } => len as usize,
                };
                pred.advance(plaintext, step);
                idx += 1;
            } else {
                break;
            }
        }
        write_varint(hit_run as u64, out);

        if idx >= tokens.len() {
            break;
        }

        let actual = tokens[idx];
        match actual {
            DeflateToken::Literal(_) => {
                out.push(0);
                pred.advance(plaintext, 1);
            }
            DeflateToken::Match { len, dist, alt_258 } => {
                if !alt_258 {
                    if let DeflateToken::Match {
                        len: plen,
                        dist: pdist,
                        ..
                    } = guess
                    {
                        if pdist == dist {
                            out.push(1);
                            let diff = (len as i64) - (plen as i64);
                            write_varint(zig_zag_encode(diff), out);
                            pred.advance(plaintext, len as usize);
                            idx += 1;
                            continue;
                        }
                    }
                    // Tag 4: 1-byte Hash-Chain Rank (0..15) + short length for wild DEFLATE encoders!
                    if let Some(rank) = pred.find_chain_rank(plaintext, dist) {
                        out.push(4);
                        let l_minus_3 = len - 3;
                        if l_minus_3 < 15 {
                            out.push((rank << 4) | (l_minus_3 as u8));
                        } else {
                            out.push((rank << 4) | 15);
                            write_varint((len - 18) as u64, out);
                        }
                        pred.advance(plaintext, len as usize);
                        idx += 1;
                        continue;
                    }
                }
                out.push(if alt_258 { 3 } else { 2 });
                out.push((len - 3) as u8);
                write_varint((dist - 1) as u64, out);
                pred.advance(plaintext, len as usize);
            }
        }
        idx += 1;
    }
    if tokens.is_empty() {
        write_varint(0, out);
    }
}

// ---------------------------------------------------------------------------
// High-Level Verified Container Peelers
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct PeeledStream {
    pub plaintext: Vec<u8>,
    pub recipe: Vec<u8>,
}

pub fn peel_raw_deflate_verified(raw_deflate: &[u8]) -> Option<PeeledStream> {
    let mut pred = Box::new(ReferenceLzPredictor::new(3));
    peel_raw_deflate_with_scratch_bounded(raw_deflate, MAX_DEFLATE_PLAIN_BYTES, &mut pred)
}

/// `encode_raw_deflate_recipe` resets the predictor before every use, so one
/// scratch predictor (384 KiB of hash tables) can be reused across streams.
pub(crate) fn peel_raw_deflate_with_scratch_bounded(
    raw_deflate: &[u8],
    max_plain_len: usize,
    pred: &mut ReferenceLzPredictor,
) -> Option<PeeledStream> {
    let traced = trace_raw_deflate_bounded(raw_deflate, max_plain_len).ok()?;
    if traced.consumed_bytes != raw_deflate.len() || traced.plaintext.is_empty() {
        return None;
    }
    let mut recipe = Vec::with_capacity(256);
    recipe.push(1);
    encode_raw_deflate_recipe(&traced, None, pred, &mut recipe);

    let replayed = replay_deflate_decode(&traced.plaintext, &recipe, raw_deflate.len()).ok()?;
    if replayed == raw_deflate {
        Some(PeeledStream {
            plaintext: traced.plaintext,
            recipe,
        })
    } else {
        None
    }
}

pub fn peel_zlib_verified(zlib_bytes: &[u8]) -> Option<PeeledStream> {
    let mut pred = Box::new(ReferenceLzPredictor::new(3));
    peel_zlib_with_scratch(zlib_bytes, &mut pred)
}

pub(crate) fn peel_zlib_with_scratch(
    zlib_bytes: &[u8],
    pred: &mut ReferenceLzPredictor,
) -> Option<PeeledStream> {
    if zlib_bytes.len() < 8 {
        return None;
    }
    let cmf = zlib_bytes[0];
    let flg = zlib_bytes[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | (flg as u16)) % 31) != 0 {
        return None;
    }
    let hdr_len = if (flg & 0x20) != 0 { 6 } else { 2 };
    if zlib_bytes.len() <= hdr_len + 4 {
        return None;
    }
    let deflate_slice = &zlib_bytes[hdr_len..zlib_bytes.len() - 4];
    let traced = trace_raw_deflate_bounded(deflate_slice, MAX_DEFLATE_PLAIN_BYTES).ok()?;
    if traced.consumed_bytes != deflate_slice.len() || traced.plaintext.is_empty() {
        return None;
    }
    let expected_adler = u32::from_be_bytes([
        zlib_bytes[zlib_bytes.len() - 4],
        zlib_bytes[zlib_bytes.len() - 3],
        zlib_bytes[zlib_bytes.len() - 2],
        zlib_bytes[zlib_bytes.len() - 1],
    ]);
    if adler32(&traced.plaintext) != expected_adler {
        return None;
    }

    let mut recipe = Vec::with_capacity(256);
    recipe.push(2);
    write_varint(hdr_len as u64, &mut recipe);
    recipe.extend_from_slice(&zlib_bytes[..hdr_len]);
    encode_raw_deflate_recipe(&traced, Some(flg >> 6), pred, &mut recipe);

    let replayed = replay_deflate_decode_with_scratch(&traced.plaintext, &recipe, zlib_bytes.len(), pred).ok()?;
    if replayed == zlib_bytes {
        Some(PeeledStream {
            plaintext: traced.plaintext,
            recipe,
        })
    } else {
        None
    }
}

pub fn peel_gzip_verified(gz: &[u8]) -> Option<PeeledStream> {
    if gz.len() < 18 || gz[0] != 0x1F || gz[1] != 0x8B || gz[2] != 8 {
        return None;
    }
    let flg = gz[3];
    let xfl = gz[8];
    let mut cur = 10usize;
    if (flg & 0x04) != 0 {
        if cur.checked_add(2).map_or(true, |e| e > gz.len()) {
            return None;
        }
        let xlen = u16::from_le_bytes([gz[cur], gz[cur + 1]]) as usize;
        cur = cur.checked_add(2)?.checked_add(xlen)?;
        if cur > gz.len() {
            return None;
        }
    }
    if (flg & 0x08) != 0 {
        while cur < gz.len() && gz[cur] != 0 {
            cur += 1;
        }
        cur = cur.checked_add(1)?;
        if cur > gz.len() {
            return None;
        }
    }
    if (flg & 0x10) != 0 {
        while cur < gz.len() && gz[cur] != 0 {
            cur += 1;
        }
        cur = cur.checked_add(1)?;
        if cur > gz.len() {
            return None;
        }
    }
    if (flg & 0x02) != 0 {
        cur = cur.checked_add(2)?;
        if cur > gz.len() {
            return None;
        }
    }
    if cur.checked_add(8).map_or(true, |e| e > gz.len()) {
        return None;
    }
    let hdr = &gz[..cur];
    let deflate_and_tail = &gz[cur..];
    let traced = trace_raw_deflate_bounded(deflate_and_tail, MAX_DEFLATE_PLAIN_BYTES).ok()?;
    let footer_pos = cur.checked_add(traced.consumed_bytes)?;
    if footer_pos.checked_add(8) != Some(gz.len()) || traced.plaintext.is_empty() {
        return None;
    }
    let crc = u32::from_le_bytes([
        gz[footer_pos],
        gz[footer_pos + 1],
        gz[footer_pos + 2],
        gz[footer_pos + 3],
    ]);
    let isize = u32::from_le_bytes([
        gz[footer_pos + 4],
        gz[footer_pos + 5],
        gz[footer_pos + 6],
        gz[footer_pos + 7],
    ]);
    if crc32_ieee(&traced.plaintext) != crc || (traced.plaintext.len() as u32) != isize {
        return None;
    }

    let hint = if xfl == 4 {
        Some(0)
    } else if xfl == 2 {
        Some(3)
    } else {
        Some(2)
    };
    let mut pred = Box::new(ReferenceLzPredictor::new(3));
    let mut recipe = Vec::with_capacity(256);
    recipe.push(3);
    write_varint(hdr.len() as u64, &mut recipe);
    recipe.extend_from_slice(hdr);
    encode_raw_deflate_recipe(&traced, hint, &mut pred, &mut recipe);
    write_varint(0, &mut recipe);

    let replayed = replay_deflate_decode_with_scratch(&traced.plaintext, &recipe, gz.len(), &mut pred).ok()?;
    if replayed == gz {
        Some(PeeledStream {
            plaintext: traced.plaintext,
            recipe,
        })
    } else {
        None
    }
}

#[derive(Debug)]
pub struct PeeledPngData {
    pub bpp: u8,
    pub stride_bytes: u32,
    pub ycocg: bool,
    pub filters: Vec<u8>,
    pub pixels: Vec<u8>,
    pub recipe: Vec<u8>,
}

pub fn peel_png_verified(png: &[u8]) -> Option<PeeledPngData> {
    if png.len() < 45 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut cur = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;

    let mut pre_idat_end = None;
    let mut post_idat_start = None;
    let mut idat_sizes = Vec::new();
    let mut idat_ranges: Vec<(usize, usize)> = Vec::new();
    let mut in_idat = false;
    let mut finished_idat = false;
    let mut saw_ihdr = false;

    while cur.checked_add(12).map_or(false, |e| e <= png.len()) {
        let len = u32::from_be_bytes([png[cur], png[cur + 1], png[cur + 2], png[cur + 3]]) as usize;
        let chunk_end = cur.checked_add(12)?.checked_add(len)?;
        if chunk_end > png.len() {
            return None;
        }
        let ctype = &png[cur + 4..cur + 8];
        let cdata = &png[cur + 8..cur + 8 + len];
        let crc_stored = u32::from_be_bytes([
            png[cur + 8 + len],
            png[cur + 9 + len],
            png[cur + 10 + len],
            png[cur + 11 + len],
        ]);
        let mut crc_calc = crc32_update(0, ctype);
        crc_calc = crc32_update(crc_calc, cdata);
        if crc_calc != crc_stored {
            return None;
        }

        if ctype == b"IHDR" {
            if saw_ihdr || len != 13 {
                return None;
            }
            saw_ihdr = true;
            width = u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]);
            height = u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]);
            bit_depth = cdata[8];
            color_type = cdata[9];
            if cdata[10] != 0 || cdata[11] != 0 {
                return None;
            }
            interlace = cdata[12];
        } else if ctype == b"IDAT" {
            if finished_idat {
                return None;
            }
            if !in_idat {
                pre_idat_end = Some(cur);
                in_idat = true;
            }
            idat_sizes.push(len);
            idat_ranges.push((cur + 8, len));
        } else if in_idat {
            in_idat = false;
            finished_idat = true;
            post_idat_start = Some(cur);
        }
        cur = chunk_end;
    }

    if !saw_ihdr || cur != png.len() || bit_depth != 8 || interlace != 0 || width == 0 || height == 0 {
        return None;
    }
    let pre_end = pre_idat_end?;
    let post_start = post_idat_start?;
    let bpp: usize = match color_type {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        _ => return None,
    };
    let stride_bytes = (width as usize).checked_mul(bpp)?;
    if stride_bytes > u32::MAX as usize {
        return None;
    }

    // A single IDAT is already a contiguous zlib stream: borrow it instead of copying.
    let zlib_concat: Cow<[u8]> = if let [(start, len)] = idat_ranges.as_slice() {
        Cow::Borrowed(&png[*start..*start + *len])
    } else {
        let total_idat = idat_sizes
            .iter()
            .try_fold(0usize, |acc, &sz| acc.checked_add(sz))?;
        let mut concat = Vec::with_capacity(total_idat);
        for &(start, len) in &idat_ranges {
            concat.extend_from_slice(&png[start..start + len]);
        }
        Cow::Owned(concat)
    };

    if zlib_concat.len() < 8 {
        return None;
    }
    let cmf = zlib_concat[0];
    let flg = zlib_concat[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | (flg as u16)) % 31) != 0 {
        return None;
    }
    let zhdr_len = if (flg & 0x20) != 0 { 6 } else { 2 };
    if zlib_concat.len() <= zhdr_len + 4 {
        return None;
    }
    let deflate_slice = &zlib_concat[zhdr_len..zlib_concat.len() - 4];
    let expected_scanlines_len = (height as usize).checked_mul(stride_bytes.checked_add(1)?)?;
    // RFC 1951 caps raw DEFLATE expansion at ~1032:1, so reject impossible dimensions before inflating.
    let max_possible_plain = deflate_slice
        .len()
        .saturating_mul(1033)
        .saturating_add(1024);
    if expected_scanlines_len > max_possible_plain {
        return None;
    }
    let traced = trace_raw_deflate_bounded(deflate_slice, expected_scanlines_len).ok()?;
    if traced.consumed_bytes != deflate_slice.len() {
        return None;
    }
    if traced.plaintext.len() != expected_scanlines_len {
        return None;
    }

    let rows = height as usize;
    let mut filters = Vec::with_capacity(rows);
    let mut raw_pixels = vec![0u8; rows.checked_mul(stride_bytes)?];
    let mut prev_row = vec![0u8; stride_bytes];

    for r in 0..rows {
        let sbase = r * (1 + stride_bytes);
        let ftype = traced.plaintext[sbase];
        if ftype > 4 {
            return None;
        }
        filters.push(ftype);
        let src = &traced.plaintext[sbase + 1..sbase + 1 + stride_bytes];
        let dst = &mut raw_pixels[r * stride_bytes..(r + 1) * stride_bytes];
        match ftype {
            0 => dst.copy_from_slice(src),
            1 => {
                for x in 0..stride_bytes {
                    let a = if x >= bpp { dst[x - bpp] } else { 0 };
                    dst[x] = src[x].wrapping_add(a);
                }
            }
            2 => {
                for x in 0..stride_bytes {
                    dst[x] = src[x].wrapping_add(prev_row[x]);
                }
            }
            3 | 4 => {
                for x in 0..stride_bytes {
                    let a = if x >= bpp { dst[x - bpp] } else { 0 };
                    let b = prev_row[x];
                    let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
                    dst[x] = if ftype == 3 {
                        src[x].wrapping_add((((a as u16) + (b as u16)) >> 1) as u8)
                    } else {
                        src[x].wrapping_add(paeth_predictor(a, b, c))
                    };
                }
            }
            _ => return None,
        }
        prev_row.copy_from_slice(dst);
    }

    let ycocg = bpp == 3 || bpp == 4;
    let decorrelated_pixels = if ycocg {
        ycocg8_encode(&raw_pixels, bpp)
    } else {
        raw_pixels
    };

    let mut pred = Box::new(ReferenceLzPredictor::new(3));
    if png.len() > 262_144 && traced.blocks.len() >= 3 {
        // Probe middle block (with 32 KiB sliding-window warmup) so solid top borders don't mask noisy photos!
        let mid_idx = traced.blocks.len() / 2;
        let mid_plain_off: usize = traced.blocks[..mid_idx].iter().map(|b| b.plain_len).sum();
        let mid_end = mid_plain_off + traced.blocks[mid_idx].plain_len;
        let warm_start = mid_plain_off.saturating_sub(32768);
        let mut mid_best = 0usize;
        let mut mid_best_hits = 0usize;
        if let TracedBlockKind::Dynamic { ref tokens, .. } | TracedBlockKind::Fixed { ref tokens } = traced.blocks[mid_idx].kind {
            let probe_n = tokens.len().min(512);
            if probe_n >= 64 {
                for &pid in &[3u8, 8, 4, 9, 5, 0] {
                    pred.reset(pid);
                    // Fast-forward predictor position to warm_start, then warm 32 KiB window
                    if warm_start > 0 {
                        // Advance without hashing before warm_start by resetting on slice
                    }
                    let sub_plain = &traced.plaintext[warm_start..mid_end];
                    pred.advance(sub_plain, mid_plain_off - warm_start);
                    let mut hits = 0usize;
                    for (idx, &tok) in tokens[..probe_n].iter().enumerate() {
                        if pred.predict(sub_plain, sub_plain.len()) == tok {
                            hits += 1;
                        }
                        let step = match tok {
                            DeflateToken::Literal(_) => 1,
                            DeflateToken::Match { len, .. } => len as usize,
                        };
                        pred.advance(sub_plain, step);
                        // Cannot raise the incumbent percentage: abandon early.
                        if hits + (probe_n - idx - 1) <= mid_best_hits {
                            break;
                        }
                    }
                    mid_best_hits = mid_best_hits.max(hits);
                    mid_best = mid_best.max(hits * 100 / probe_n);
                    if mid_best >= 92 {
                        break;
                    }
                }
                if mid_best < 90 {
                    return None;
                }
            }
        }
    }
    let pre_idat = &png[8..pre_end];
    let post_idat = &png[post_start..];
    let mut recipe = Vec::with_capacity(pre_idat.len() + post_idat.len() + 256);
    recipe.push(4);
    write_varint(pre_idat.len() as u64, &mut recipe);
    recipe.extend_from_slice(pre_idat);
    write_varint(idat_sizes.len() as u64, &mut recipe);
    for &sz in &idat_sizes {
        write_varint(sz as u64, &mut recipe);
    }
    write_varint(post_idat.len() as u64, &mut recipe);
    recipe.extend_from_slice(post_idat);
    write_varint(zhdr_len as u64, &mut recipe);
    recipe.extend_from_slice(&zlib_concat[..zhdr_len]);
    encode_raw_deflate_recipe(&traced, Some(flg >> 6), &mut pred, &mut recipe);

    let replayed = replay_deflate_decode_with_scratch(&traced.plaintext, &recipe, png.len(), &mut pred).ok()?;
    if replayed != png {
        return None;
    }

    Some(PeeledPngData {
        bpp: bpp as u8,
        stride_bytes: stride_bytes as u32,
        ycocg,
        filters,
        pixels: decorrelated_pixels,
        recipe,
    })
}

#[derive(Debug)]
pub struct PeeledZipEntry {
    pub prefix_offset: u32,
    pub prefix_len: u32,
    pub is_deflated: bool,
    pub inner_bytes: Vec<u8>,
    pub deflate_recipe: Option<Vec<u8>>,
    pub compressed_len: u32,
}

#[derive(Debug)]
pub struct PeeledZipContainer {
    pub gap_blob: Vec<u8>,
    pub entries: Vec<PeeledZipEntry>,
    pub suffix_offset: u32,
    pub suffix_len: u32,
}

pub fn peel_zip_verified(zip: &[u8]) -> Option<PeeledZipContainer> {
    if zip.len() < 30 || zip.len() > u32::MAX as usize || &zip[..4] != b"PK\x03\x04" {
        return None;
    }
    let search_start = zip.len().saturating_sub(65557);
    let mut eocd_pos = None;
    for p in (search_start..=zip.len().saturating_sub(22)).rev() {
        if &zip[p..p + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([zip[p + 20], zip[p + 21]]) as usize;
            if p + 22 + comment_len == zip.len() {
                eocd_pos = Some(p);
                break;
            }
        }
    }
    let eocd = eocd_pos?;
    let total_entries = u16::from_le_bytes([zip[eocd + 10], zip[eocd + 11]]) as usize;
    let cd_size = u32::from_le_bytes([zip[eocd + 12], zip[eocd + 13], zip[eocd + 14], zip[eocd + 15]]) as usize;
    let cd_offset = u32::from_le_bytes([zip[eocd + 16], zip[eocd + 17], zip[eocd + 18], zip[eocd + 19]]) as usize;
    if total_entries == 0
        || total_entries == 0xFFFF
        || cd_offset.checked_add(cd_size)? > eocd
        || total_entries.checked_mul(46)? > cd_size
    {
        return None;
    }

    struct CdItem {
        lh_offset: usize,
        comp_size: usize,
        uncomp_size: usize,
        method: u16,
        crc32: u32,
        encrypted: bool,
    }
    let mut items = Vec::with_capacity(total_entries);
    let mut cur = cd_offset;
    for _ in 0..total_entries {
        if cur + 46 > eocd || &zip[cur..cur + 4] != b"PK\x01\x02" {
            return None;
        }
        let flags = u16::from_le_bytes([zip[cur + 8], zip[cur + 9]]);
        let method = u16::from_le_bytes([zip[cur + 10], zip[cur + 11]]);
        let crc = u32::from_le_bytes([zip[cur + 16], zip[cur + 17], zip[cur + 18], zip[cur + 19]]);
        let comp_size = u32::from_le_bytes([zip[cur + 20], zip[cur + 21], zip[cur + 22], zip[cur + 23]]) as usize;
        let uncomp_size = u32::from_le_bytes([zip[cur + 24], zip[cur + 25], zip[cur + 26], zip[cur + 27]]) as usize;
        let fname_len = u16::from_le_bytes([zip[cur + 28], zip[cur + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip[cur + 30], zip[cur + 31]]) as usize;
        let comm_len = u16::from_le_bytes([zip[cur + 32], zip[cur + 33]]) as usize;
        let lh_offset = u32::from_le_bytes([zip[cur + 42], zip[cur + 43], zip[cur + 44], zip[cur + 45]]) as usize;

        if comp_size == 0xFFFF_FFFF || lh_offset == 0xFFFF_FFFF {
            return None;
        }
        items.push(CdItem {
            lh_offset,
            comp_size,
            uncomp_size,
            method,
            crc32: crc,
            encrypted: (flags & 1) != 0,
        });
        cur = cur.checked_add(
            46usize
                .checked_add(fname_len)?
                .checked_add(extra_len)?
                .checked_add(comm_len)?,
        )?;
        if cur > eocd {
            return None;
        }
    }
    items.sort_by_key(|x| x.lh_offset);

    let mut gap_blob = Vec::new();
    let mut entries = Vec::with_capacity(items.len());
    let mut prev_end = 0usize;
    let mut peeled_any = false;
    // One scratch predictor serves every entry: recipe encoding resets it first.
    let mut pred_scratch = Box::new(ReferenceLzPredictor::new(3));

    for it in items {
        if it.lh_offset < prev_end || it.lh_offset.checked_add(30).map_or(true, |end| end > cd_offset) {
            return None;
        }
        if &zip[it.lh_offset..it.lh_offset + 4] != b"PK\x03\x04" {
            return None;
        }
        let l_fname = u16::from_le_bytes([zip[it.lh_offset + 26], zip[it.lh_offset + 27]]) as usize;
        let l_extra = u16::from_le_bytes([zip[it.lh_offset + 28], zip[it.lh_offset + 29]]) as usize;
        let data_start = it
            .lh_offset
            .checked_add(30)?
            .checked_add(l_fname)?
            .checked_add(l_extra)?;
        let data_end = data_start.checked_add(it.comp_size)?;
        if data_end > cd_offset {
            return None;
        }

        let prefix_offset = gap_blob.len() as u32;
        let prefix_len = (data_start - prev_end) as u32;
        gap_blob.extend_from_slice(&zip[prev_end..data_start]);

        let payload = &zip[data_start..data_end];
        if !it.encrypted && it.method == 8 && it.comp_size > 0 {
            if let Some(peeled) =
                peel_raw_deflate_with_scratch_bounded(payload, it.uncomp_size, &mut pred_scratch)
            {
                if peeled.plaintext.len() == it.uncomp_size && crc32_ieee(&peeled.plaintext) == it.crc32 {
                    peeled_any = true;
                    entries.push(PeeledZipEntry {
                        prefix_offset,
                        prefix_len,
                        is_deflated: true,
                        inner_bytes: peeled.plaintext,
                        deflate_recipe: Some(peeled.recipe),
                        compressed_len: it.comp_size as u32,
                    });
                    prev_end = data_end;
                    continue;
                }
            }
        } else if !it.encrypted && it.method == 0 && it.comp_size > 0 {
            peeled_any = true;
        }

        entries.push(PeeledZipEntry {
            prefix_offset,
            prefix_len,
            is_deflated: false,
            inner_bytes: payload.to_vec(),
            deflate_recipe: None,
            compressed_len: it.comp_size as u32,
        });
        prev_end = data_end;
    }

    if !peeled_any {
        return None;
    }

    let suffix_offset = gap_blob.len() as u32;
    let suffix_len = (zip.len() - prev_end) as u32;
    gap_blob.extend_from_slice(&zip[prev_end..]);

    Some(PeeledZipContainer {
        gap_blob,
        entries,
        suffix_offset,
        suffix_len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_isa::{adler32, crc32_ieee};

    /// Raw DEFLATE made of stored blocks (chunks of at most 65535 bytes).
    fn stored_deflate(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        if data.is_empty() {
            out.push(1); // BFINAL=1, BTYPE=0, zero padding
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(!0u16).to_le_bytes());
            return out;
        }
        let mut chunks = data.chunks(65535).peekable();
        while let Some(chunk) = chunks.next() {
            out.push(if chunks.peek().is_none() { 1 } else { 0 });
            let len = chunk.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(chunk);
        }
        out
    }

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        out.extend_from_slice(&stored_deflate(data));
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    fn gzip_stored(data: &[u8]) -> Vec<u8> {
        gzip_with_header(data, 0, &[])
    }

    fn gzip_with_header(data: &[u8], flg: u8, name: &[u8]) -> Vec<u8> {
        let mut out = vec![0x1F, 0x8B, 8, flg, 0, 0, 0, 0, 0, 255];
        out.extend_from_slice(name);
        if flg & 0x08 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&stored_deflate(data));
        out.extend_from_slice(&crc32_ieee(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    fn png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        let mut crc = crc32_update(0, ctype);
        crc = crc32_update(crc, data);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    fn png_with(width: u32, height: u32, color_type: u8, idat_payloads: &[&[u8]]) -> Vec<u8> {
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        for payload in idat_payloads {
            out.extend_from_slice(&png_chunk(b"IDAT", payload));
        }
        out.extend_from_slice(&png_chunk(b"IEND", &[]));
        out
    }

    fn zip_one_entry(method: u16, payload: &[u8], plaintext: &[u8], lh_override: Option<u32>, comp_override: Option<u32>, entries_override: Option<u16>) -> Vec<u8> {
        let name = b"a.txt";
        let crc = crc32_ieee(plaintext);
        let mut out = Vec::new();
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes()); // PK\x03\x04
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(comp_override.unwrap_or(payload.len() as u32)).to_le_bytes());
        out.extend_from_slice(&(plaintext.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(payload);
        let cd_offset = out.len() as u32;
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes()); // PK\x01\x02
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(comp_override.unwrap_or(payload.len() as u32)).to_le_bytes());
        out.extend_from_slice(&(plaintext.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&lh_override.unwrap_or(0).to_le_bytes());
        out.extend_from_slice(name);
        let cd_size = out.len() as u32 - cd_offset;
        out.extend_from_slice(&0x0605_4B50u32.to_le_bytes()); // PK\x05\x06
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&entries_override.unwrap_or(1).to_le_bytes());
        out.extend_from_slice(&entries_override.unwrap_or(1).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn overlapping_match_decodes_by_repeated_chunks() {
        // Fixed block: literals 'A','A', match(len=3, dist=1), end-of-block.
        // Canonical fixed codes: 'A'(65)=01110001 (len 8), 257=0000001 (len 7),
        // dist sym 0=00000 (len 5), 256=0000000 (len 7); 38 stream bits total.
        let traced = trace_raw_deflate(&[0x73, 0x74, 0x04, 0x02, 0x00]).expect("valid fixed stream");
        assert_eq!(traced.plaintext, b"AAAAA");
    }

    #[test]
    fn zlib_gzip_stored_roundtrip_and_truncations() {
        let payload = b"peel robustness payload, peel robustness payload!";
        let zl = zlib_stored(payload);
        let peeled = peel_zlib_verified(&zl).expect("stored zlib peels");
        assert_eq!(peeled.plaintext, payload);
        let gz = gzip_stored(payload);
        let peeled = peel_gzip_verified(&gz).expect("stored gzip peels");
        assert_eq!(peeled.plaintext, payload);
        for cut in 0..zl.len() {
            let _ = peel_zlib_verified(&zl[..cut]);
        }
        for cut in 0..gz.len() {
            let _ = peel_gzip_verified(&gz[..cut]);
        }
        // FNAME flag with an unterminated name running into EOF.
        let named = gzip_with_header(payload, 0x08, b"unterminated-name");
        let _ = peel_gzip_verified(&named[..named.len() - 20]);
        for pos in 0..zl.len() {
            let mut bad = zl.clone();
            bad[pos] ^= 0xFF;
            let _ = peel_zlib_verified(&bad);
        }
        for pos in 0..gz.len() {
            let mut bad = gz.clone();
            bad[pos] ^= 0xFF;
            let _ = peel_gzip_verified(&bad);
        }
        assert!(peel_zlib_verified(&zl[..zl.len() - 1]).is_none());
        assert!(peel_raw_deflate_verified(&[]).is_none());
        assert!(peel_zlib_verified(b"\x78\x20\x00\x00\x00\x00\x00\x00").is_none());
    }

    #[test]
    fn png_filters_single_and_multi_idat_and_truncations() {
        // 2x2 RGB: row 0 filter 0 (None), row 1 filter 2 (Up).
        let mut scanlines = Vec::new();
        scanlines.push(0u8);
        scanlines.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        scanlines.push(2u8);
        scanlines.extend_from_slice(&[1, 1, 1, 1, 1, 1]);
        let expected_rows: Vec<u8> = vec![10, 20, 30, 40, 50, 60, 11, 21, 31, 41, 51, 61];
        // RGB pixels are stored YCoCg-decorrelated in the peeled output.
        let expected_pixels = ycocg8_encode(&expected_rows, 3);
        let zl = zlib_stored(&scanlines);
        let png = png_with(2, 2, 2, &[&zl]);
        let peeled = peel_png_verified(&png).expect("single-IDAT PNG peels");
        assert_eq!(peeled.filters, vec![0, 2]);
        assert_eq!(peeled.pixels, expected_pixels);

        // Splitting the same zlib stream across IDATs must peel identically in content.
        let half = zl.len() / 2;
        let png2 = png_with(2, 2, 2, &[&zl[..half], &zl[half..]]);
        let peeled2 = peel_png_verified(&png2).expect("multi-IDAT PNG peels");
        assert_eq!(peeled2.pixels, expected_pixels);

        for cut in 0..png.len() {
            let _ = peel_png_verified(&png[..cut]);
        }
        for pos in 0..png.len() {
            let mut bad = png.clone();
            bad[pos] ^= 0xFF;
            let _ = peel_png_verified(&bad);
        }
        // FDICT zlib header claims 6 header bytes but the stream is only 8 long.
        let bogus_zl: &[u8] = &[0x78, 0x20, 0, 0, 0, 0, 0, 0];
        let bogus = png_with(2, 2, 2, &[bogus_zl]);
        assert!(peel_png_verified(&bogus).is_none());
        // Dimension bomb: IHDR claims maximal u32 dimensions over a tiny scanline set.
        let bomb = png_with(u32::MAX, u32::MAX, 2, &[&zl]);
        assert!(peel_png_verified(&bomb).is_none());
    }

    #[test]
    fn zip_deflated_entry_and_corrupt_offsets() {
        let plaintext = b"hello zip entry, hello zip entry, hello zip!";
        let payload = stored_deflate(plaintext);
        let zip = zip_one_entry(8, &payload, plaintext, None, None, None);
        let peeled = peel_zip_verified(&zip).expect("zip peels");
        assert_eq!(peeled.entries.len(), 1);
        assert!(peeled.entries[0].is_deflated);
        assert_eq!(peeled.entries[0].inner_bytes, plaintext);

        for cut in 0..zip.len() {
            let _ = peel_zip_verified(&zip[..cut]);
        }
        for pos in 0..zip.len() {
            let mut bad = zip.clone();
            bad[pos] ^= 0xFF;
            let _ = peel_zip_verified(&bad);
        }
        // ZIP64 sentinel compressed size and oversized local-header offset.
        let z64 = zip_one_entry(8, &payload, plaintext, None, Some(0xFFFF_FFFF), None);
        assert!(peel_zip_verified(&z64).is_none());
        let far = zip_one_entry(8, &payload, plaintext, Some(0xFFFF_FFF0), None, None);
        assert!(peel_zip_verified(&far).is_none());
        let many = zip_one_entry(8, &payload, plaintext, None, None, Some(0xFFFF));
        assert!(peel_zip_verified(&many).is_none());
    }
}
