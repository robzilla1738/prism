#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use prism_isa::{adler32, crc32_ieee, crc32_update, read_varint, zig_zag_decode, IsaError};

use crate::jpeg_replay::replay_jpeg_10streams;

pub const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
pub const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

pub const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
pub const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

pub const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeflateToken {
    Literal(u8),
    Match {
        len: u16,
        dist: u16,
        alt_258: bool,
    },
}

/// 22 deterministic Reference LZ77 Predictor Profiles covering `zlib` (`-1..-9`),
/// `miniz_oxide`/`libdeflate`, `libpng` `Z_FILTERED`, and Phase 2B `C03 v2`
/// cost/distance-aware lazy matching profiles (`17..=21`).
/// Indices `0..=10` are frozen for v1 archive replay compatibility.
pub const PREDICTOR_PROFILES: [(usize, usize, usize, usize, bool, usize); 22] = [
    (4, 0, 258, 4, false, 3),
    (8, 0, 258, 6, false, 3),
    (16, 8, 32, 258, false, 3),
    (128, 32, 128, 258, false, 3),
    (512, 258, 258, 258, false, 3),
    (64, 16, 64, 258, false, 3),
    (32, 16, 64, 258, true, 4),
    (128, 64, 258, 258, true, 4),
    (128, 32, 128, 258, false, 6),
    (512, 258, 258, 258, false, 6),
    (16, 8, 32, 258, false, 6),
    // Profiles 11..=16 (Phase 2B): exact zlib -9..-4 chain/lazy/nice tiers.
    (4096, 258, 258, 258, false, 3), // 11: zlib -9 (max chain, full lazy)
    (1024, 128, 258, 258, false, 3), // 12: zlib -8
    (256, 32, 128, 258, false, 3),   // 13: zlib -7
    (128, 16, 128, 258, false, 3),   // 14: zlib -6 (default)
    (32, 16, 128, 258, false, 3),    // 15: zlib -5
    (16, 4, 16, 258, false, 3),      // 16: zlib -4
    // Profiles 17..=21 (Phase 2B C03 v2): cost/distance-aware lazy matching.
    (4096, 258, 258, 258, false, 3), // 17: zlib-9 dist-ratio lazy (2x/4x)
    (128, 16, 128, 258, false, 3),   // 18: zlib-6 dist-ratio lazy (2x/4x)
    (256, 258, 258, 258, false, 3),  // 19: dist-ratio lazy, no TOO_FAR
    (256, 258, 258, 258, false, 3),  // 20: bit-cost lazy, no TOO_FAR
    (256, 258, 258, 258, false, 3),  // 21: aggressive dist-saving lazy, no TOO_FAR
];

/// Generation-tagged `ReferenceLzPredictor` so `reset()` runs in O(1) (zero 128 KiB memsets across
/// thousands of PDF `/FlateDecode` or ZIP entry streams!).
pub struct ReferenceLzPredictor {
    head: [i32; 32768],
    head_gen: [u16; 32768],
    prev: [i32; 32768],
    cur_gen: u16,
    chain_depth: usize,
    nice_len: usize,
    lazy_limit: usize,
    max_insert_len: usize,
    use_hash4: bool,
    min_accept_len: usize,
    good_len: usize,
    prev_len: usize,
    lazy_rule: u8,
    use_too_far: bool,
    pos: usize,
}

#[inline]
fn profile_good_len(profile_id: u8) -> usize {
    match profile_id {
        11 | 12 | 17 | 19 | 20 | 21 => 32,
        13 | 14 | 15 | 18 => 8,
        16 => 4,
        _ => usize::MAX,
    }
}

#[inline]
fn profile_lazy_rule(profile_id: u8) -> u8 {
    match profile_id {
        17 | 18 | 19 => 1, // dist-ratio lazy (2x/4x)
        20 => 2,           // bit-cost lazy
        21 => 3,           // aggressive dist-saving lazy
        _ => 0,            // standard length-only lazy
    }
}

#[inline]
fn profile_use_too_far(profile_id: u8) -> bool {
    !matches!(profile_id, 19..=21)
}

#[inline]
fn dist_bit_len(d: u16) -> u32 {
    if d <= 1 { 0 } else { 16 - (d - 1).leading_zeros() }
}

#[inline]
fn lazy_prefers_next(cl: u16, cd: u16, nl: u16, nd: u16, rule: u8) -> bool {
    match rule {
        0 => nl > cl,
        1 => {
            nl > cl
                || (nl == cl && (nd as u32) * 2 < (cd as u32))
                || (nl + 1 == cl && (nd as u32) * 4 < (cd as u32))
        }
        2 => {
            nl > cl
                || (nl == cl && nd < cd && dist_bit_len(nd) + 1 <= dist_bit_len(cd))
                || (nl + 1 == cl && (nd as u32) * 4 < (cd as u32))
        }
        3 => nl > cl || (nl + 1 >= cl && nd < cd),
        _ => nl > cl,
    }
}

impl ReferenceLzPredictor {
    pub fn new(profile_id: u8) -> Self {
        let (chain_depth, lazy_limit, nice_len, max_insert_len, use_hash4, min_accept_len) =
            PREDICTOR_PROFILES[(profile_id as usize).min(PREDICTOR_PROFILES.len() - 1)];
        Self {
            head: [-1i32; 32768],
            head_gen: [0u16; 32768],
            prev: [-1i32; 32768],
            cur_gen: 1,
            chain_depth,
            nice_len,
            lazy_limit,
            max_insert_len,
            use_hash4,
            min_accept_len,
            good_len: profile_good_len(profile_id),
            prev_len: 2,
            lazy_rule: profile_lazy_rule(profile_id),
            use_too_far: profile_use_too_far(profile_id),
            pos: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, profile_id: u8) {
        let (chain_depth, lazy_limit, nice_len, max_insert_len, use_hash4, min_accept_len) =
            PREDICTOR_PROFILES[(profile_id as usize).min(PREDICTOR_PROFILES.len() - 1)];
        if self.cur_gen == u16::MAX {
            self.head_gen.fill(0);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        self.chain_depth = chain_depth;
        self.lazy_limit = lazy_limit;
        self.nice_len = nice_len;
        self.max_insert_len = max_insert_len;
        self.use_hash4 = use_hash4;
        self.min_accept_len = min_accept_len;
        self.good_len = profile_good_len(profile_id);
        self.prev_len = 2;
        self.lazy_rule = profile_lazy_rule(profile_id);
        self.use_too_far = profile_use_too_far(profile_id);
        self.pos = 0;
    }

    #[inline]
    fn get_head(&self, h: usize) -> i32 {
        if self.head_gen[h] == self.cur_gen {
            self.head[h]
        } else {
            -1
        }
    }

    #[inline]
    fn set_head(&mut self, h: usize, val: i32) -> i32 {
        let old = if self.head_gen[h] == self.cur_gen {
            self.head[h]
        } else {
            self.head_gen[h] = self.cur_gen;
            -1
        };
        self.head[h] = val;
        old
    }

    #[inline]
    fn hash_at(&self, data: &[u8], p: usize) -> usize {
        if self.use_hash4 {
            if p + 4 <= data.len() {
                let v = u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
                ((v.wrapping_mul(0x1E35_A7BD)) >> 17) as usize
            } else {
                0
            }
        } else {
            (((data[p] as usize) << 10) ^ ((data[p + 1] as usize) << 5) ^ (data[p + 2] as usize))
                & 0x7FFF
        }
    }

    #[inline]
    fn fast_match_len(data: &[u8], a: usize, b: usize, start: usize, max_len: usize) -> usize {
        let mut ml = start;
        while ml + 8 <= max_len {
            let va = u64::from_le_bytes(data[a + ml..a + ml + 8].try_into().unwrap());
            let vb = u64::from_le_bytes(data[b + ml..b + ml + 8].try_into().unwrap());
            let diff = va ^ vb;
            if diff != 0 {
                return ml + (diff.trailing_zeros() as usize >> 3);
            }
            ml += 8;
        }
        while ml < max_len && data[a + ml] == data[b + ml] {
            ml += 1;
        }
        ml
    }

    fn best_match_at(&self, data: &[u8], p: usize, end: usize) -> Option<(u16, u16)> {
        let min_m = if self.use_hash4 { 4 } else { 3 };
        if p + min_m > end {
            return None;
        }
        let max_len = (end - p).min(258);
        let h = self.hash_at(data, p);
        let mut cand = self.get_head(h);
        let mut best_len = min_m - 1;
        let mut best_dist = 0usize;
        let mut steps = 0usize;
        let chain_cap = if self.prev_len >= self.good_len {
            (self.chain_depth >> 2).max(1)
        } else {
            self.chain_depth
        };

        while cand >= 0 && steps < chain_cap {
            let c = cand as usize;
            let dist = p - c;
            if dist == 0 || dist > 32768 {
                break;
            }
            let chk = best_len.min(max_len - 1);
            let prefix_ok = if self.use_hash4 {
                u32::from_le_bytes([data[c], data[c + 1], data[c + 2], data[c + 3]])
                    == u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]])
            } else {
                data[c] == data[p] && data[c + 1] == data[p + 1] && data[c + 2] == data[p + 2]
            };
            if data[c + chk] == data[p + chk] && prefix_ok {
                let ml = Self::fast_match_len(data, c, p, min_m, max_len);
                if ml > best_len {
                    best_len = ml;
                    best_dist = dist;
                    if best_len >= self.nice_len || best_len == max_len {
                        break;
                    }
                }
            }
            let next = self.prev[c & 0x7FFF];
            if next >= cand {
                break;
            }
            cand = next;
            steps += 1;
        }

        if best_len >= self.min_accept_len
            && best_len >= min_m
            && (!self.use_too_far || !(best_len == 3 && best_dist > 4096))
        {
            Some((best_len as u16, best_dist as u16))
        } else {
            None
        }
    }

    pub fn find_chain_rank(&self, data: &[u8], target_dist: u16) -> Option<u8> {
        let p = self.pos;
        let min_m = if self.use_hash4 { 4 } else { 3 };
        if p + min_m > data.len() {
            return None;
        }
        let h = self.hash_at(data, p);
        let mut cand = self.get_head(h);
        let mut rank = 0u8;
        while cand >= 0 && rank < 16 {
            let c = cand as usize;
            let dist = p - c;
            if dist == 0 || dist > 32768 {
                break;
            }
            if dist == (target_dist as usize) {
                return Some(rank);
            }
            let next = self.prev[c & 0x7FFF];
            if next >= cand {
                break;
            }
            cand = next;
            rank += 1;
        }
        None
    }

    pub fn dist_at_chain_rank(&self, data: &[u8], target_rank: u8) -> Result<u16, IsaError> {
        let p = self.pos;
        let min_m = if self.use_hash4 { 4 } else { 3 };
        if p + min_m > data.len() {
            return Err(IsaError::CorruptStream("chain rank out of bounds"));
        }
        let h = self.hash_at(data, p);
        let mut cand = self.get_head(h);
        let mut rank = 0u8;
        while cand >= 0 && rank <= target_rank {
            let c = cand as usize;
            let dist = p - c;
            if dist == 0 || dist > 32768 {
                break;
            }
            if rank == target_rank {
                return Ok(dist as u16);
            }
            let next = self.prev[c & 0x7FFF];
            if next >= cand {
                break;
            }
            cand = next;
            rank += 1;
        }
        Err(IsaError::CorruptStream("ReplayDeflate missing chain rank target"))
    }

    pub fn predict(&self, data: &[u8], block_end: usize) -> DeflateToken {
        let p = self.pos;
        if let Some((ml, dist)) = self.best_match_at(data, p, block_end) {
            if (ml as usize) < self.lazy_limit && p + 1 < block_end {
                if let Some((next_ml, next_dist)) = self.best_match_at(data, p + 1, block_end) {
                    if lazy_prefers_next(ml, dist, next_ml, next_dist, self.lazy_rule) {
                        return DeflateToken::Literal(data[p]);
                    }
                }
            }
            DeflateToken::Match {
                len: ml,
                dist,
                alt_258: false,
            }
        } else {
            DeflateToken::Literal(data[p])
        }
    }

    pub fn advance(&mut self, data: &[u8], step_bytes: usize) {
        if self.good_len != usize::MAX {
            self.prev_len = step_bytes.min(258);
        }
        let min_tail = if self.use_hash4 { 3 } else { 2 };
        let limit = data.len().saturating_sub(min_tail);
        if step_bytes > self.max_insert_len {
            let p = self.pos;
            if p < limit {
                let h = self.hash_at(data, p);
                self.prev[p & 0x7FFF] = self.set_head(h, p as i32);
            }
            self.pos += step_bytes;
            return;
        }
        for _ in 0..step_bytes {
            let p = self.pos;
            if p < limit {
                let h = self.hash_at(data, p);
                self.prev[p & 0x7FFF] = self.set_head(h, p as i32);
            }
            self.pos += 1;
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }
}

// ---------------------------------------------------------------------------
// LSB-first BitWriter & Canonical RFC 1951 Huffman Emitter
// ---------------------------------------------------------------------------

pub struct BitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_count: u32,
}

impl BitWriter {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn flush_bytes(&mut self) {
        while self.bit_count >= 8 {
            self.out.push(self.bit_buf as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
    }

    #[inline]
    pub fn write_bits(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = if nbits >= 32 { u32::MAX } else { (1u32 << nbits) - 1 };
        self.bit_buf |= ((val & mask) as u64) << self.bit_count;
        self.bit_count += nbits as u32;
        if self.bit_count >= 32 {
            self.out.extend_from_slice(&(self.bit_buf as u32).to_le_bytes());
            self.bit_buf >>= 32;
            self.bit_count -= 32;
        }
    }

    pub fn pad_to_byte_with(&mut self, pad_bits: u8) {
        self.flush_bytes();
        let rem = (self.bit_count & 7) as u8;
        if rem != 0 {
            let fill = 8 - rem;
            self.write_bits(pad_bits as u32, fill);
            self.flush_bytes();
        }
    }

    pub fn write_bytes_aligned(&mut self, bytes: &[u8]) {
        self.flush_bytes();
        debug_assert_eq!(self.bit_count, 0);
        self.out.extend_from_slice(bytes);
    }

    pub fn finish_with_tail(mut self, tail_pad_bits: u8, tail_pad_len: u8) -> Vec<u8> {
        if tail_pad_len > 0 {
            self.write_bits(tail_pad_bits as u32, tail_pad_len);
        }
        self.flush_bytes();
        if self.bit_count > 0 {
            self.out.push((self.bit_buf & 0xFF) as u8);
        }
        self.out
    }
}

/// Byte-wise bit-reversal table: `REV8[b]` is `b` with its 8 bits reversed.
const REV8: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut v = i;
        let mut r = 0u16;
        let mut k = 0;
        while k < 8 {
            r = (r << 1) | (v & 1) as u16;
            v >>= 1;
            k += 1;
        }
        t[i] = r;
        i += 1;
    }
    t
};

#[inline]
pub fn reverse_bits16(code: u16, len: u8) -> u16 {
    if len <= 8 {
        if len == 0 {
            return 0;
        }
        REV8[(code & 0xFF) as usize] >> (8 - len)
    } else if len <= 16 {
        (REV8[(code & 0xFF) as usize] << (len - 8)) | (REV8[((code >> 8) & 0xFF) as usize] >> (16 - len))
    } else {
        let mut c = code;
        let mut rev = 0u16;
        for _ in 0..len {
            rev = (rev << 1) | (c & 1);
            c >>= 1;
        }
        rev
    }
}

/// Compile-time canonical-code table builder mirroring `build_canonical_enc_codes`
/// for the fixed (BTYPE=01) RFC 1951 tables, which are rebuilt otherwise per block.
const fn build_codes_const<const N: usize>(lengths: &[u8; N]) -> [(u16, u8); N] {
    let mut bl_count = [0u16; 16];
    let mut i = 0usize;
    while i < N {
        if lengths[i] > 0 {
            bl_count[lengths[i] as usize] += 1;
        }
        i += 1;
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    let mut bits = 1usize;
    while bits <= 15 {
        code = code.wrapping_add(bl_count[bits - 1]) << 1;
        next_code[bits] = code;
        bits += 1;
    }
    let mut table = [(0u16, 0u8); N];
    let mut sym = 0usize;
    while sym < N {
        let l = lengths[sym];
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] = next_code[l as usize].wrapping_add(1);
            let mut rev = 0u16;
            let mut cc = c;
            let mut k = 0u8;
            while k < l {
                rev = (rev << 1) | (cc & 1);
                cc >>= 1;
                k += 1;
            }
            table[sym] = (rev, l);
        }
        sym += 1;
    }
    table
}

const FIXED_LIT_LENGTHS: [u8; 288] = {
    let mut ll = [0u8; 288];
    let mut i = 0usize;
    while i <= 143 {
        ll[i] = 8;
        i += 1;
    }
    while i <= 255 {
        ll[i] = 9;
        i += 1;
    }
    while i <= 279 {
        ll[i] = 7;
        i += 1;
    }
    while i <= 287 {
        ll[i] = 8;
        i += 1;
    }
    ll
};

const FIXED_LIT_CODES: [(u16, u8); 288] = build_codes_const(&FIXED_LIT_LENGTHS);
const FIXED_DIST_CODES: [(u16, u8); 32] = build_codes_const(&[5u8; 32]);

fn build_canonical_enc_codes_into(lengths: &[u8], table: &mut [(u16, u8)]) -> Result<(), IsaError> {
    let mut bl_count = [0u16; 16];
    for &l in lengths {
        if l > 15 {
            return Err(IsaError::CorruptStream("Huffman code length > 15"));
        }
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..=15 {
        code = code.wrapping_add(bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] = next_code[l as usize].wrapping_add(1);
            table[sym] = (reverse_bits16(c, l), l);
        } else {
            table[sym] = (0, 0);
        }
    }
    Ok(())
}

pub fn build_canonical_enc_codes(lengths: &[u8]) -> Result<Vec<(u16, u8)>, IsaError> {
    let mut table = vec![(0u16, 0u8); lengths.len()];
    build_canonical_enc_codes_into(lengths, &mut table)?;
    Ok(table)
}

#[inline]
pub fn encode_len_sym(len: u16, alt_258: bool) -> (usize, u32, u8) {
    if len == 258 {
        if alt_258 {
            return (284, 31, 5);
        } else {
            return (285, 0, 0);
        }
    }
    if !(3..=257).contains(&len) {
        return (285, 0, 0);
    }
    // Log2-mantissa tiers over `LEN_BASE` (brute-force verified against the
    // table scan in unit tests for every `len`/`alt_258` combination).
    let v = (len - 3) as u32;
    if v < 8 {
        (257 + v as usize, 0, 0)
    } else {
        let bits = 31 - v.leading_zeros();
        let n_extra = (bits - 2) as u8;
        let idx = 265 + ((bits - 3) as usize) * 4 + ((v >> n_extra) as usize) - 4;
        (idx, v & ((1u32 << n_extra) - 1), n_extra)
    }
}

#[inline]
pub fn encode_dist_sym(dist: u16) -> (usize, u32, u8) {
    if !(1..=32768).contains(&dist) {
        return (29, (dist - DIST_BASE[29]) as u32, DIST_EXTRA[29]);
    }
    // Log2-mantissa tiers over `DIST_BASE`, identical to the FieldLz v2
    // distance-slot scheme (brute-force verified in unit tests).
    let v = dist as u32 - 1;
    if v < 4 {
        (v as usize, 0, 0)
    } else {
        let bits = 31 - v.leading_zeros();
        let n_extra = (bits - 1) as u8;
        let mid = ((v >> n_extra) & 1) as usize;
        let idx = ((bits as usize) << 1) + mid;
        (idx, v & ((1u32 << n_extra) - 1), n_extra)
    }
}

/// Deterministic canonical length-limited Huffman code lengths (`max_bits <= 15`)
/// from empirical symbol frequencies (`C03 v3` empirical-tree predictor).
/// Tie-break: `(-freq, sym)`; Kraft overflow step preserves leaf count and
/// terminates strictly in `O(kraft - 2^max_bits)`.
pub fn predict_huffman_lengths(freqs: &[u32], max_bits: u8) -> Vec<u8> {
    let n = freqs.len();
    let mut lens = vec![0u8; n];
    let mut active: Vec<(u32, usize)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(sym, &f)| if f > 0 { Some((f, sym)) } else { None })
        .collect();
    if active.is_empty() {
        return lens;
    }
    if active.len() == 1 {
        lens[active[0].1] = 1;
        return lens;
    }
    // Build Huffman tree over active leaves using min-heap simulation on small sorted vec (<= 286).
    let mut left: Vec<usize> = vec![usize::MAX; active.len()];
    let mut right: Vec<usize> = vec![usize::MAX; active.len()];
    let mut leaf_sym: Vec<usize> = active.iter().map(|&(_, s)| s).collect();
    // (freq, tie_id, node_idx), sorted ascending so pop from end gets smallest by negating? Keep min at end.
    let mut queue: Vec<(u64, u32, usize)> = active
        .iter()
        .enumerate()
        .map(|(i, &(f, s))| (f as u64, s as u32, i))
        .collect();
    let mut next_tie = (n as u32).saturating_add(1);
    while queue.len() > 1 {
        queue.sort_unstable_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
        let (f1, _, n1) = queue.pop().unwrap();
        let (f2, _, n2) = queue.pop().unwrap();
        let id = left.len();
        left.push(n1);
        right.push(n2);
        leaf_sym.push(usize::MAX);
        queue.push((f1 + f2, next_tie, id));
        next_tie = next_tie.saturating_add(1);
    }
    let root = queue[0].2;
    let max_b = max_bits as usize;
    let mut bl_count = [0u32; 16];
    let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
    while let Some((node, depth)) = stack.pop() {
        let l = left[node];
        if l == usize::MAX {
            let d = depth.max(1).min(max_b);
            bl_count[d] += 1;
        } else {
            stack.push((l, depth + 1));
            stack.push((right[node], depth + 1));
        }
    }
    let limit = 1u64 << max_b;
    let mut kraft: u64 = (1..=max_b)
        .map(|b| (bl_count[b] as u64) << (max_b - b))
        .sum();
    while kraft > limit && bl_count[max_b] > 0 {
        let mut b = max_b - 1;
        while b >= 1 && bl_count[b] == 0 {
            b -= 1;
        }
        if b == 0 {
            break;
        }
        bl_count[b] -= 1;
        bl_count[b + 1] += 2;
        bl_count[max_b] -= 1;
        kraft -= 1;
    }
    // Assign shortest code lengths to highest-frequency symbols (`(-freq, sym)`).
    active.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut ai = 0usize;
    for len in 1..=max_b {
        for _ in 0..bl_count[len] {
            if ai >= active.len() {
                break;
            }
            lens[active[ai].1] = len as u8;
            ai += 1;
        }
    }
    lens
}

/// Deterministic greedy RFC 1951 CL-RLE encoder (`18/17/16/lit`) over `ll_lens || d_lens`.
pub fn encode_greedy_cl_rle(all_lens: &[u8]) -> Vec<(u8, u8)> {
    let mut ops = Vec::with_capacity(all_lens.len() / 2 + 4);
    let mut i = 0usize;
    let n = all_lens.len();
    while i < n {
        let v = all_lens[i];
        let mut run = 1usize;
        while i + run < n && all_lens[i + run] == v {
            run += 1;
        }
        if v == 0 {
            let mut rem = run;
            while rem >= 11 {
                let take = rem.min(138);
                ops.push((18, (take - 11) as u8));
                rem -= take;
            }
            while rem >= 3 {
                let take = rem.min(10);
                ops.push((17, (take - 3) as u8));
                rem -= take;
            }
            while rem > 0 {
                ops.push((0, 0));
                rem -= 1;
            }
        } else {
            ops.push((v, 0));
            let mut rem = run - 1;
            while rem >= 3 {
                let take = rem.min(6);
                ops.push((16, (take - 3) as u8));
                rem -= take;
            }
            while rem > 0 {
                ops.push((v, 0));
                rem -= 1;
            }
        }
        i += run;
    }
    ops
}

fn read_replay_token_stream(
    plaintext: &[u8],
    recipe: &[u8],
    cur: &mut usize,
    predictor: &mut ReferenceLzPredictor,
    block_end: usize,
    out_tokens: &mut Vec<DeflateToken>,
) -> Result<(), IsaError> {
    let mut pending_hits = usize::try_from(read_varint(recipe, cur)?)
        .map_err(|_| IsaError::CorruptStream("ReplayDeflate pending_hits overflow"))?;
    while predictor.pos() < block_end {
        let pred = predictor.predict(plaintext, block_end);
        let tok = if pending_hits > 0 {
            pending_hits -= 1;
            pred
        } else {
            if *cur >= recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let tag = recipe[*cur];
            *cur += 1;
            let actual = match tag {
                0 => DeflateToken::Literal(plaintext[predictor.pos()]),
                1 => {
                    let dlen = zig_zag_decode(read_varint(recipe, cur)?);
                    if let DeflateToken::Match { len, dist, .. } = pred {
                        let new_len = (len as i64)
                            .checked_add(dlen)
                            .ok_or(IsaError::CorruptStream("ReplayDeflate tag 1 length overflow"))?;
                        if !(3..=258).contains(&new_len) {
                            return Err(IsaError::CorruptStream("ReplayDeflate tag 1 length out of range"));
                        }
                        DeflateToken::Match {
                            len: new_len as u16,
                            dist,
                            alt_258: false,
                        }
                    } else {
                        return Err(IsaError::CorruptStream("ReplayDeflate tag 1 on literal"));
                    }
                }
                2 | 3 => {
                    if *cur >= recipe.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let len = (recipe[*cur] as u16) + 3;
                    *cur += 1;
                    let dist_raw = read_varint(recipe, cur)?;
                    let dist = u16::try_from(dist_raw)
                        .ok()
                        .and_then(|v| v.checked_add(1))
                        .ok_or(IsaError::CorruptStream("ReplayDeflate dist overflow"))?;
                    DeflateToken::Match {
                        len,
                        dist,
                        alt_258: tag == 3,
                    }
                }
                4 => {
                    if *cur >= recipe.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let packed = recipe[*cur];
                    *cur += 1;
                    let rank = packed >> 4;
                    let len_code = packed & 0x0F;
                    let len = if len_code < 15 {
                        3 + (len_code as u16)
                    } else {
                        let ex = u16::try_from(read_varint(recipe, cur)?)
                            .map_err(|_| IsaError::CorruptStream("ReplayDeflate len overflow"))?;
                        18u16
                            .checked_add(ex)
                            .ok_or(IsaError::CorruptStream("ReplayDeflate len overflow"))?
                    };
                    let dist = predictor.dist_at_chain_rank(plaintext, rank)?;
                    DeflateToken::Match {
                        len,
                        dist,
                        alt_258: false,
                    }
                }
                _ => return Err(IsaError::CorruptStream("unknown ReplayDeflate residual tag")),
            };
            if predictor.pos() + token_byte_len(actual) < block_end {
                pending_hits = usize::try_from(read_varint(recipe, cur)?)
                    .map_err(|_| IsaError::CorruptStream("ReplayDeflate pending_hits overflow"))?;
            }
            actual
        };
        predictor.advance(plaintext, token_byte_len(tok));
        out_tokens.push(tok);
    }
    Ok(())
}

fn emit_tokens(
    bw: &mut BitWriter,
    tokens: &[DeflateToken],
    lit_codes: &[(u16, u8)],
    dist_codes: &[(u16, u8)],
) -> Result<(), IsaError> {
    for &tok in tokens {
        match tok {
            DeflateToken::Literal(b) => {
                let (code, clen) = lit_codes[b as usize];
                if clen == 0 {
                    return Err(IsaError::CorruptStream("missing Huffman code for literal"));
                }
                bw.write_bits(code as u32, clen);
            }
            DeflateToken::Match { len, dist, alt_258 } => {
                let (lsym, lextra, lbits) = encode_len_sym(len, alt_258);
                let &(lc, ll) = lit_codes
                    .get(lsym)
                    .ok_or(IsaError::CorruptStream("missing Huffman code for length"))?;
                if ll == 0 {
                    return Err(IsaError::CorruptStream("missing Huffman code for length"));
                }
                bw.write_bits((lc as u32) | (lextra << ll), ll + lbits);
                let (dsym, dextra, dbits) = encode_dist_sym(dist);
                let &(dc, dl) = dist_codes
                    .get(dsym)
                    .ok_or(IsaError::CorruptStream("missing Huffman code for distance"))?;
                if dl == 0 {
                    return Err(IsaError::CorruptStream("missing Huffman code for distance"));
                }
                bw.write_bits((dc as u32) | (dextra << dl), dl + dbits);
            }
        }
    }
    let (eob_c, eob_l) = lit_codes[256];
    if eob_l == 0 {
        return Err(IsaError::CorruptStream("missing EOB 256 Huffman code"));
    }
    bw.write_bits(eob_c as u32, eob_l);
    Ok(())
}

pub fn replay_raw_deflate_with_scratch(
    plaintext: &[u8],
    recipe: &[u8],
    cur: &mut usize,
    predictor: &mut ReferenceLzPredictor,
) -> Result<Vec<u8>, IsaError> {
    replay_raw_deflate_inner(plaintext, recipe, cur, predictor, false)
}

fn replay_raw_deflate_inner(
    plaintext: &[u8],
    recipe: &[u8],
    cur: &mut usize,
    predictor: &mut ReferenceLzPredictor,
    emp_tree: bool,
) -> Result<Vec<u8>, IsaError> {
    if *cur >= recipe.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let profile_id = recipe[*cur];
    *cur += 1;
    let num_blocks = read_varint(recipe, cur)? as usize;

    predictor.reset(profile_id);
    let mut bw = BitWriter::with_capacity(plaintext.len() / 2 + 64);

    for _ in 0..num_blocks {
        if *cur >= recipe.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let bhdr = recipe[*cur];
        *cur += 1;
        let bfinal = bhdr & 1;
        let btype = (bhdr >> 1) & 3;
        let block_plain_len = read_varint(recipe, cur)? as usize;
        let block_end = predictor
            .pos()
            .checked_add(block_plain_len)
            .ok_or(IsaError::CorruptStream("ReplayDeflate block overflow"))?;
        if block_end > plaintext.len() {
            return Err(IsaError::CorruptStream("ReplayDeflate plaintext overrun"));
        }

        bw.write_bits(bfinal as u32, 1);
        bw.write_bits(btype as u32, 2);

        if btype == 0 {
            if *cur + 3 > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let pad_bits = recipe[*cur];
            let nlen_xor = u16::from_le_bytes([recipe[*cur + 1], recipe[*cur + 2]]);
            *cur += 3;
            bw.pad_to_byte_with(pad_bits);
            let len16 = block_plain_len as u16;
            let nlen16 = (!len16) ^ nlen_xor;
            bw.write_bytes_aligned(&len16.to_le_bytes());
            bw.write_bytes_aligned(&nlen16.to_le_bytes());
            let start = predictor.pos();
            bw.write_bytes_aligned(&plaintext[start..block_end]);
            predictor.advance(plaintext, block_plain_len);
            continue;
        }

        let mut dyn_lit_codes = [(0u16, 0u8); 288];
        let mut dyn_dist_codes = [(0u16, 0u8); 32];
        if btype == 2 && emp_tree {
            if cur.checked_add(3).map_or(true, |e| e > recipe.len()) {
                return Err(IsaError::UnexpectedEof);
            }
            let hlit = (recipe[*cur] as usize) + 257;
            let hdist = (recipe[*cur + 1] as usize) + 1;
            let hclen = (recipe[*cur + 2] as usize) + 4;
            *cur += 3;
            if hlit > 286 || hdist > 32 || hclen > 19 {
                return Err(IsaError::CorruptStream("invalid dynamic Huffman counts"));
            }
            let max_lens = hlit + hdist;
            let d_end = cur.checked_add(max_lens).ok_or(IsaError::UnexpectedEof)?;
            if d_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let ll_d_deltas = &recipe[*cur..d_end];
            *cur = d_end;
            if *cur >= recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let exact_rle = recipe[*cur];
            *cur += 1;
            let mut fb_ops: Vec<(u8, u8)> = Vec::new();
            match exact_rle {
                1 => {}
                0 => {
                    let n_rle = usize::try_from(read_varint(recipe, cur)?)
                        .map_err(|_| IsaError::CorruptStream("ReplayDeflate fb n_rle overflow"))?;
                    fb_ops.reserve(n_rle.min(512));
                    for _ in 0..n_rle {
                        if *cur >= recipe.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        let sym = recipe[*cur];
                        *cur += 1;
                        let ex = if sym >= 16 {
                            if *cur >= recipe.len() {
                                return Err(IsaError::UnexpectedEof);
                            }
                            let e = recipe[*cur];
                            *cur += 1;
                            e
                        } else {
                            0
                        };
                        fb_ops.push((sym, ex));
                    }
                }
                _ => return Err(IsaError::CorruptStream("invalid C03 v3 exact_rle flag")),
            }
            let cl_end = cur.checked_add(hclen).ok_or(IsaError::UnexpectedEof)?;
            if cl_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let cl_deltas = &recipe[*cur..cl_end];
            *cur = cl_end;

            let mut tokens = Vec::with_capacity(block_plain_len / 2 + 16);
            read_replay_token_stream(plaintext, recipe, cur, predictor, block_end, &mut tokens)?;

            let mut freq_ll = [0u32; 286];
            freq_ll[256] = 1;
            let mut freq_d = [0u32; 32];
            for &tok in &tokens {
                match tok {
                    DeflateToken::Literal(b) => freq_ll[b as usize] += 1,
                    DeflateToken::Match { len, dist, alt_258 } => {
                        let (lsym, _, _) = encode_len_sym(len, alt_258);
                        if lsym < hlit {
                            freq_ll[lsym] += 1;
                        }
                        let (dsym, _, _) = encode_dist_sym(dist);
                        if dsym < hdist {
                            freq_d[dsym] += 1;
                        }
                    }
                }
            }
            let pred_ll = predict_huffman_lengths(&freq_ll[..hlit], 15);
            let pred_d = predict_huffman_lengths(&freq_d[..hdist], 15);
            let mut all_lens = [0u8; 318];
            for i in 0..hlit {
                let d = ll_d_deltas[i];
                if d > 16 {
                    return Err(IsaError::CorruptStream("C03 v3 ll delta out of range"));
                }
                all_lens[i] = if d == 0 { pred_ll[i] } else { d - 1 };
            }
            for i in 0..hdist {
                let d = ll_d_deltas[hlit + i];
                if d > 16 {
                    return Err(IsaError::CorruptStream("C03 v3 dist delta out of range"));
                }
                all_lens[hlit + i] = if d == 0 { pred_d[i] } else { d - 1 };
            }
            let use_ops = if exact_rle == 1 {
                encode_greedy_cl_rle(&all_lens[..max_lens])
            } else {
                fb_ops
            };
            let mut cl_freq = [0u32; 19];
            for &(sym, _) in &use_ops {
                if (sym as usize) >= 19 {
                    return Err(IsaError::CorruptStream("C03 v3 CL sym out of range"));
                }
                cl_freq[sym as usize] += 1;
            }
            let pred_cl = predict_huffman_lengths(&cl_freq, 7);
            let mut cl_lens = [0u8; 19];
            for i in 0..hclen {
                let d = cl_deltas[i];
                if d > 8 {
                    return Err(IsaError::CorruptStream("C03 v3 CL delta out of range"));
                }
                let sym = CL_ORDER[i];
                cl_lens[sym] = if d == 0 { pred_cl[sym] } else { d - 1 };
            }
            let mut cl_codes = [(0u16, 0u8); 19];
            build_canonical_enc_codes_into(&cl_lens, &mut cl_codes)?;
            build_canonical_enc_codes_into(&all_lens[..hlit], &mut dyn_lit_codes[..hlit])?;
            build_canonical_enc_codes_into(&all_lens[hlit..max_lens], &mut dyn_dist_codes[..hdist])?;

            bw.write_bits((hlit - 257) as u32, 5);
            bw.write_bits((hdist - 1) as u32, 5);
            bw.write_bits((hclen - 4) as u32, 4);
            for i in 0..hclen {
                bw.write_bits(cl_lens[CL_ORDER[i]] as u32, 3);
            }
            for &(sym, ex) in &use_ops {
                let (c, cl) = cl_codes[sym as usize];
                if cl == 0 {
                    return Err(IsaError::CorruptStream("invalid CL RLE symbol"));
                }
                bw.write_bits(c as u32, cl);
                match sym {
                    16 => bw.write_bits(ex as u32, 2),
                    17 => bw.write_bits(ex as u32, 3),
                    18 => bw.write_bits(ex as u32, 7),
                    _ => {}
                }
            }
            emit_tokens(&mut bw, &tokens, &dyn_lit_codes[..hlit], &dyn_dist_codes[..hdist])?;
            continue;
        }

        let (lit_codes, dist_codes): (&[(u16, u8)], &[(u16, u8)]) = if btype == 1 {
            (&FIXED_LIT_CODES, &FIXED_DIST_CODES)
        } else if btype == 2 {
            if cur.checked_add(3).map_or(true, |e| e > recipe.len()) {
                return Err(IsaError::UnexpectedEof);
            }
            let hlit = (recipe[*cur] as usize) + 257;
            let hdist = (recipe[*cur + 1] as usize) + 1;
            let hclen = (recipe[*cur + 2] as usize) + 4;
            *cur += 3;
            if hlit > 286 || hdist > 32 || hclen > 19 {
                return Err(IsaError::CorruptStream("invalid dynamic Huffman counts"));
            }

            bw.write_bits((hlit - 257) as u32, 5);
            bw.write_bits((hdist - 1) as u32, 5);
            bw.write_bits((hclen - 4) as u32, 4);

            let mut cl_lens = [0u8; 19];
            if cur.checked_add(hclen).map_or(true, |e| e > recipe.len()) {
                return Err(IsaError::UnexpectedEof);
            }
            for i in 0..hclen {
                let l = recipe[*cur];
                *cur += 1;
                cl_lens[CL_ORDER[i]] = l;
                bw.write_bits(l as u32, 3);
            }
            let mut cl_codes = [(0u16, 0u8); 19];
            build_canonical_enc_codes_into(&cl_lens, &mut cl_codes)?;

            let rle_ops = usize::try_from(read_varint(recipe, cur)?)
                .map_err(|_| IsaError::CorruptStream("ReplayDeflate rle_ops overflow"))?;
            let max_lens = hlit + hdist;
            let mut all_lens = [0u8; 318];
            let mut all_len = 0usize;
            for _ in 0..rle_ops {
                if *cur >= recipe.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let sym = recipe[*cur] as usize;
                *cur += 1;
                if sym >= 19 || cl_codes[sym].1 == 0 {
                    return Err(IsaError::CorruptStream("invalid CL RLE symbol"));
                }
                bw.write_bits(cl_codes[sym].0 as u32, cl_codes[sym].1);
                match sym {
                    0..=15 => {
                        if all_len >= max_lens {
                            return Err(IsaError::CorruptStream("dynamic Huffman RLE count mismatch"));
                        }
                        all_lens[all_len] = sym as u8;
                        all_len += 1;
                    }
                    16 => {
                        if *cur >= recipe.len() || all_len == 0 {
                            return Err(IsaError::CorruptStream("invalid CL 16 repeat"));
                        }
                        let extra = recipe[*cur];
                        *cur += 1;
                        bw.write_bits(extra as u32, 2);
                        let prev = all_lens[all_len - 1];
                        let rep = (3 + extra) as usize;
                        if all_len + rep > max_lens {
                            return Err(IsaError::CorruptStream("dynamic Huffman RLE count mismatch"));
                        }
                        all_lens[all_len..all_len + rep].fill(prev);
                        all_len += rep;
                    }
                    17 => {
                        if *cur >= recipe.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        let extra = recipe[*cur];
                        *cur += 1;
                        bw.write_bits(extra as u32, 3);
                        let rep = (3 + extra) as usize;
                        if all_len + rep > max_lens {
                            return Err(IsaError::CorruptStream("dynamic Huffman RLE count mismatch"));
                        }
                        all_lens[all_len..all_len + rep].fill(0);
                        all_len += rep;
                    }
                    18 => {
                        if *cur >= recipe.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        let extra = recipe[*cur];
                        *cur += 1;
                        bw.write_bits(extra as u32, 7);
                        let rep = (11 + extra) as usize;
                        if all_len + rep > max_lens {
                            return Err(IsaError::CorruptStream("dynamic Huffman RLE count mismatch"));
                        }
                        all_lens[all_len..all_len + rep].fill(0);
                        all_len += rep;
                    }
                    _ => unreachable!(),
                }
            }
            if all_len != max_lens {
                return Err(IsaError::CorruptStream("dynamic Huffman RLE count mismatch"));
            }
            build_canonical_enc_codes_into(&all_lens[..hlit], &mut dyn_lit_codes[..hlit])?;
            build_canonical_enc_codes_into(&all_lens[hlit..max_lens], &mut dyn_dist_codes[..hdist])?;
            (&dyn_lit_codes[..hlit], &dyn_dist_codes[..hdist])
        } else {
            return Err(IsaError::CorruptStream("invalid DEFLATE BTYPE 3"));
        };

        let mut pending_hits = usize::try_from(read_varint(recipe, cur)?)
            .map_err(|_| IsaError::CorruptStream("ReplayDeflate pending_hits overflow"))?;
        while predictor.pos() < block_end {
            let pred = predictor.predict(plaintext, block_end);
            let tok = if pending_hits > 0 {
                pending_hits -= 1;
                pred
            } else {
                if *cur >= recipe.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let tag = recipe[*cur];
                *cur += 1;
                let actual = match tag {
                    0 => DeflateToken::Literal(plaintext[predictor.pos()]),
                    1 => {
                        let dlen = zig_zag_decode(read_varint(recipe, cur)?);
                        if let DeflateToken::Match { len, dist, .. } = pred {
                            let new_len = (len as i64)
                                .checked_add(dlen)
                                .ok_or(IsaError::CorruptStream("ReplayDeflate tag 1 length overflow"))?;
                            if !(3..=258).contains(&new_len) {
                                return Err(IsaError::CorruptStream("ReplayDeflate tag 1 length out of range"));
                            }
                            DeflateToken::Match {
                                len: new_len as u16,
                                dist,
                                alt_258: false,
                            }
                        } else {
                            return Err(IsaError::CorruptStream("ReplayDeflate tag 1 on literal"));
                        }
                    }
                    2 | 3 => {
                        if *cur >= recipe.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        let len = (recipe[*cur] as u16) + 3;
                        *cur += 1;
                        let dist_raw = read_varint(recipe, cur)?;
                        let dist = u16::try_from(dist_raw)
                            .ok()
                            .and_then(|v| v.checked_add(1))
                            .ok_or(IsaError::CorruptStream("ReplayDeflate dist overflow"))?;
                        DeflateToken::Match {
                            len,
                            dist,
                            alt_258: tag == 3,
                        }
                    }
                    4 => {
                        if *cur >= recipe.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        let packed = recipe[*cur];
                        *cur += 1;
                        let rank = packed >> 4;
                        let len_code = packed & 0x0F;
                        let len = if len_code < 15 {
                            3 + (len_code as u16)
                        } else {
                            let ex = u16::try_from(read_varint(recipe, cur)?)
                                .map_err(|_| IsaError::CorruptStream("ReplayDeflate len overflow"))?;
                            18u16
                                .checked_add(ex)
                                .ok_or(IsaError::CorruptStream("ReplayDeflate len overflow"))?
                        };
                        let dist = predictor.dist_at_chain_rank(plaintext, rank)?;
                        DeflateToken::Match {
                            len,
                            dist,
                            alt_258: false,
                        }
                    }
                    _ => return Err(IsaError::CorruptStream("unknown ReplayDeflate residual tag")),
                };
                if predictor.pos() + token_byte_len(actual) < block_end {
                    pending_hits = usize::try_from(read_varint(recipe, cur)?)
                        .map_err(|_| IsaError::CorruptStream("ReplayDeflate pending_hits overflow"))?;
                }
                actual
            };

            match tok {
                DeflateToken::Literal(b) => {
                    let (code, clen) = lit_codes[b as usize];
                    if clen == 0 {
                        return Err(IsaError::CorruptStream("missing Huffman code for literal"));
                    }
                    bw.write_bits(code as u32, clen);
                    predictor.advance(plaintext, 1);
                }
                DeflateToken::Match { len, dist, alt_258 } => {
                    let (lsym, lextra, lbits) = encode_len_sym(len, alt_258);
                    let &(lc, ll) = lit_codes
                        .get(lsym)
                        .ok_or(IsaError::CorruptStream("missing Huffman code for length"))?;
                    if ll == 0 {
                        return Err(IsaError::CorruptStream("missing Huffman code for length"));
                    }
                    let lcombined = (lc as u32) | (lextra << ll);
                    bw.write_bits(lcombined, ll + lbits);

                    let (dsym, dextra, dbits) = encode_dist_sym(dist);
                    let &(dc, dl) = dist_codes
                        .get(dsym)
                        .ok_or(IsaError::CorruptStream("missing Huffman code for distance"))?;
                    if dl == 0 {
                        return Err(IsaError::CorruptStream("missing Huffman code for distance"));
                    }
                    let dcombined = (dc as u32) | (dextra << dl);
                    bw.write_bits(dcombined, dl + dbits);
                    predictor.advance(plaintext, len as usize);
                }
            }
        }

        let (eob_c, eob_l) = lit_codes[256];
        if eob_l == 0 {
            return Err(IsaError::CorruptStream("missing EOB 256 Huffman code"));
        }
        bw.write_bits(eob_c as u32, eob_l);
    }

    if predictor.pos() != plaintext.len() {
        return Err(IsaError::CorruptStream("ReplayDeflate total plaintext mismatch"));
    }

    if *cur + 2 > recipe.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let tail_pad_bits = recipe[*cur];
    let tail_pad_len = recipe[*cur + 1];
    *cur += 2;
    Ok(bw.finish_with_tail(tail_pad_bits, tail_pad_len))
}

pub fn replay_raw_deflate(
    plaintext: &[u8],
    recipe: &[u8],
    cur: &mut usize,
) -> Result<Vec<u8>, IsaError> {
    let mut predictor = alloc::boxed::Box::new(ReferenceLzPredictor::new(0));
    replay_raw_deflate_with_scratch(plaintext, recipe, cur, &mut predictor)
}

#[inline]
fn token_byte_len(t: DeflateToken) -> usize {
    match t {
        DeflateToken::Literal(_) => 1,
        DeflateToken::Match { len, .. } => len as usize,
    }
}

pub fn replay_deflate_decode_with_scratch(
    canonical_plaintext: &[u8],
    recipe: &[u8],
    expected_len: usize,
    predictor: &mut ReferenceLzPredictor,
) -> Result<Vec<u8>, IsaError> {
    if recipe.is_empty() {
        return Err(IsaError::UnexpectedEof);
    }
    let env = recipe[0];
    let mut cur = 1usize;

    let out = match env {
        1 | 6 => replay_raw_deflate_inner(
            canonical_plaintext,
            recipe,
            &mut cur,
            predictor,
            env == 6,
        )?,
        2 | 7 => {
            let hdr_len = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("ReplayDeflate hdr_len overflow"))?;
            let hdr_end = cur.checked_add(hdr_len).ok_or(IsaError::UnexpectedEof)?;
            if hdr_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let hdr = &recipe[cur..hdr_end];
            cur = hdr_end;
            let raw = replay_raw_deflate_inner(
                canonical_plaintext,
                recipe,
                &mut cur,
                predictor,
                env == 7,
            )?;
            let mut z = Vec::with_capacity(hdr.len() + raw.len() + 4);
            z.extend_from_slice(hdr);
            z.extend_from_slice(&raw);
            z.extend_from_slice(&adler32(canonical_plaintext).to_be_bytes());
            z
        }
        3 | 8 => {
            let hdr_len = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("ReplayDeflate hdr_len overflow"))?;
            let hdr_end = cur.checked_add(hdr_len).ok_or(IsaError::UnexpectedEof)?;
            if hdr_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let hdr = &recipe[cur..hdr_end];
            cur = hdr_end;
            let raw = replay_raw_deflate_inner(
                canonical_plaintext,
                recipe,
                &mut cur,
                predictor,
                env == 8,
            )?;
            let trail_len = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("ReplayDeflate trail_len overflow"))?;
            let trail_end = cur.checked_add(trail_len).ok_or(IsaError::UnexpectedEof)?;
            if trail_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let extra_trail = &recipe[cur..trail_end];

            let mut gz = Vec::with_capacity(hdr.len() + raw.len() + 8 + extra_trail.len());
            gz.extend_from_slice(hdr);
            gz.extend_from_slice(&raw);
            gz.extend_from_slice(&crc32_ieee(canonical_plaintext).to_le_bytes());
            gz.extend_from_slice(&(canonical_plaintext.len() as u32).to_le_bytes());
            gz.extend_from_slice(extra_trail);
            gz
        }
        4 => {
            let pre_len = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("PNG pre_idat overflow"))?;
            let pre_end = cur.checked_add(pre_len).ok_or(IsaError::UnexpectedEof)?;
            if pre_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let pre_idat = &recipe[cur..pre_end];
            cur = pre_end;

            let idat_count = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("PNG idat_count overflow"))?;
            if idat_count > recipe.len().saturating_sub(cur) {
                return Err(IsaError::UnexpectedEof);
            }
            let mut idat_sizes = Vec::with_capacity(idat_count.min(4096));
            for _ in 0..idat_count {
                let sz = usize::try_from(read_varint(recipe, &mut cur)?)
                    .map_err(|_| IsaError::CorruptStream("PNG idat size overflow"))?;
                idat_sizes.push(sz);
            }

            let post_len = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("PNG post_idat overflow"))?;
            let post_end = cur.checked_add(post_len).ok_or(IsaError::UnexpectedEof)?;
            if post_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let post_idat = &recipe[cur..post_end];
            cur = post_end;

            let zhdr_len = usize::try_from(read_varint(recipe, &mut cur)?)
                .map_err(|_| IsaError::CorruptStream("PNG zhdr overflow"))?;
            let zhdr_end = cur.checked_add(zhdr_len).ok_or(IsaError::UnexpectedEof)?;
            if zhdr_end > recipe.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let zhdr = &recipe[cur..zhdr_end];
            cur = zhdr_end;

            let raw_deflate =
                replay_raw_deflate_with_scratch(canonical_plaintext, recipe, &mut cur, predictor)?;
            let mut zlib_stream = Vec::with_capacity(zhdr.len() + raw_deflate.len() + 4);
            zlib_stream.extend_from_slice(zhdr);
            zlib_stream.extend_from_slice(&raw_deflate);
            zlib_stream.extend_from_slice(&adler32(canonical_plaintext).to_be_bytes());

            let total_idat = idat_sizes
                .iter()
                .try_fold(0usize, |acc, &sz| acc.checked_add(sz))
                .ok_or(IsaError::CorruptStream("PNG IDAT split sum overflow"))?;
            if total_idat != zlib_stream.len() {
                return Err(IsaError::CorruptStream("PNG IDAT split sum mismatch"));
            }

            let mut png = Vec::with_capacity(expected_len.min(4 * 1024 * 1024));
            png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            png.extend_from_slice(pre_idat);
            let mut zoff = 0usize;
            for sz in idat_sizes {
                let chunk_data = &zlib_stream[zoff..zoff + sz];
                zoff += sz;
                png.extend_from_slice(&(sz as u32).to_be_bytes());
                png.extend_from_slice(b"IDAT");
                png.extend_from_slice(chunk_data);
                let mut crc = crc32_update(0, b"IDAT");
                crc = crc32_update(crc, chunk_data);
                png.extend_from_slice(&crc.to_be_bytes());
            }
            png.extend_from_slice(post_idat);
            png
        }
        5 => {
            let mut bcur = 0usize;
            let mut slices: [&[u8]; 10] = [&[]; 10];
            for slot in &mut slices {
                let slen = read_varint(canonical_plaintext, &mut bcur)? as usize;
                if bcur + slen > canonical_plaintext.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                *slot = &canonical_plaintext[bcur..bcur + slen];
                bcur += slen;
            }
            replay_jpeg_10streams(&slices, recipe, expected_len)?
        }
        _ => return Err(IsaError::CorruptStream("unknown ReplayDeflate envelope")),
    };

    if out.len() != expected_len {
        return Err(IsaError::CorruptStream("ReplayDeflate output length mismatch"));
    }
    Ok(out)
}

pub fn replay_deflate_decode(
    canonical_plaintext: &[u8],
    recipe: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut predictor = alloc::boxed::Box::new(ReferenceLzPredictor::new(0));
    replay_deflate_decode_with_scratch(canonical_plaintext, recipe, expected_len, &mut predictor)
}

#[cfg(test)]
mod perf_equivalence_tests {
    use super::*;
    use alloc::vec;

    fn naive_reverse(mut code: u16, len: u8) -> u16 {
        let mut rev = 0u16;
        for _ in 0..len {
            rev = (rev << 1) | (code & 1);
            code >>= 1;
        }
        rev
    }

    fn reference_len_sym(len: u16, alt_258: bool) -> (usize, u32, u8) {
        if len == 258 {
            return if alt_258 { (284, 31, 5) } else { (285, 0, 0) };
        }
        for i in 0..28 {
            let base = LEN_BASE[i];
            let next = LEN_BASE[i + 1];
            if len >= base && len < next {
                return (257 + i, (len - base) as u32, LEN_EXTRA[i]);
            }
        }
        (285, 0, 0)
    }

    fn reference_dist_sym(dist: u16) -> (usize, u32, u8) {
        for i in 0..30 {
            let base = DIST_BASE[i];
            let end = if i + 1 < 30 { DIST_BASE[i + 1] } else { 32769 };
            if dist >= base && dist < end {
                return (i, (dist - base) as u32, DIST_EXTRA[i]);
            }
        }
        (29, dist.wrapping_sub(DIST_BASE[29]) as u32, DIST_EXTRA[29])
    }

    #[test]
    fn reverse_bits16_matches_naive_for_all_codes_and_lengths() {
        for len in 0u8..=16 {
            for code in 0u32..65536 {
                let code = code as u16;
                assert_eq!(reverse_bits16(code, len), naive_reverse(code, len));
            }
        }
    }

    #[test]
    fn encode_len_and_dist_sym_match_table_scan() {
        for len in 0u16..=65535 {
            for alt in [false, true] {
                assert_eq!(encode_len_sym(len, alt), reference_len_sym(len, alt));
            }
        }
        for dist in 1u16..=65535 {
            assert_eq!(encode_dist_sym(dist), reference_dist_sym(dist));
        }
    }

    #[test]
    fn fixed_tables_match_canonical_builder() {
        let mut ll = vec![0u8; 288];
        ll[0..=143].fill(8);
        ll[144..=255].fill(9);
        ll[256..=279].fill(7);
        ll[280..=287].fill(8);
        assert_eq!(&FIXED_LIT_CODES[..], &build_canonical_enc_codes(&ll).unwrap()[..]);
        let dl = vec![5u8; 32];
        assert_eq!(&FIXED_DIST_CODES[..], &build_canonical_enc_codes(&dl).unwrap()[..]);
    }

    #[test]
    fn deflate_replay_rejects_idat_sum_overflow_and_corrupt_header() {
        // Envelope 4 (PNG): pre_len=0, idat_count=2, sizes=[usize::MAX, 1], post_len=0, zhdr_len=0
        let mut rec = vec![4u8, 0u8, 2u8];
        write_varint(u64::MAX, &mut rec);
        write_varint(1, &mut rec);
        rec.extend_from_slice(&[0u8, 0u8, 0u8, 0u8, 0u8, 0u8]);
        assert!(replay_deflate_decode(&[], &rec, 16).is_err());

        // Huge idat_count rejected against remaining bytes without spinning
        let mut rec2 = vec![4u8, 0u8];
        write_varint(1_000_000, &mut rec2);
        assert!(replay_deflate_decode(&[], &rec2, 16).is_err());
    }

    #[test]
    fn bitwriter_bulk_flush_matches_byte_by_byte() {
        let mut bw = BitWriter::with_capacity(64);
        let mut ref_buf: Vec<u8> = Vec::new();
        let mut r_acc: u64 = 0;
        let mut r_bits: u32 = 0;
        let pairs = [(0x5u32, 3u8), (0x1FF, 9), (0xABCD, 16), (0x7F, 7), (0x1, 1), (0x1234, 13), (0x0, 5), (0xFFFF, 16)];
        for &(val, nb) in &pairs {
            bw.write_bits(val, nb);
            r_acc |= ((val & ((1u32 << nb) - 1)) as u64) << r_bits;
            r_bits += nb as u32;
            while r_bits >= 8 {
                ref_buf.push((r_acc & 0xFF) as u8);
                r_acc >>= 8;
                r_bits -= 8;
            }
        }
        let got = bw.finish_with_tail(0b101, 3);
        r_acc |= (0b101u64) << r_bits;
        r_bits += 3;
        while r_bits >= 8 {
            ref_buf.push((r_acc & 0xFF) as u8);
            r_acc >>= 8;
            r_bits -= 8;
        }
        if r_bits > 0 {
            ref_buf.push((r_acc & 0xFF) as u8);
        }
        assert_eq!(got, ref_buf);
    }

    use prism_isa::write_varint;
}
