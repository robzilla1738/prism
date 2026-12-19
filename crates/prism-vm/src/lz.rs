#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use prism_isa::{read_varint, write_varint, IsaError};
use crate::rans::{
    context_table_for_mode, estimate_rans_bytes, ilog2_x256, unpack_multi_rans_arena16,
    CTX_MODE_LEX16,
};

#[derive(Debug, Clone)]
pub struct FieldLzStreams {
    pub literals: Vec<u8>,
    pub tokens: Vec<u8>,
    pub extras: Vec<u8>,
    pub offsets: Vec<u8>,
}

/// Disaggregated 5-stream `FieldLz` Mode 1 (`params = [1]`) separating log2 distance slots
/// from raw extra distance bits and expanding inline match lengths `3..=9` (`ml_code 0..=6`).
#[derive(Debug, Clone)]
pub struct FieldLzV2Streams {
    pub literals: Vec<u8>,
    pub tokens: Vec<u8>,
    pub extras: Vec<u8>,
    pub dist_slots: Vec<u8>,
    pub dist_extra_bits: Vec<u8>,
}

const HASH_BITS_V1: usize = 16;
const HASH_SIZE_V1: usize = 1 << HASH_BITS_V1;
const HASH_BITS_V2: usize = 18;
const HASH_SIZE_V2: usize = 1 << HASH_BITS_V2;
const HASH8_BITS: usize = 18;
const HASH8_SIZE: usize = 1 << HASH8_BITS;
const HASH3_BITS: usize = 16;
const HASH3_SIZE: usize = 1 << HASH3_BITS;
const MAX_OFFSET: usize = 16_777_215;

#[inline]
fn eq3(data: &[u8], a: usize, b: usize) -> bool {
    data[a] == data[b] && data[a + 1] == data[b + 1] && data[a + 2] == data[b + 2]
}

#[inline]
fn eq4(data: &[u8], a: usize, b: usize) -> bool {
    u32::from_le_bytes([data[a], data[a + 1], data[a + 2], data[a + 3]])
        == u32::from_le_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]])
}

#[inline]
fn eq8(data: &[u8], a: usize, b: usize) -> bool {
    u64::from_le_bytes(data[a..a + 8].try_into().unwrap())
        == u64::from_le_bytes(data[b..b + 8].try_into().unwrap())
}

#[inline]
fn eq12(data: &[u8], a: usize, b: usize) -> bool {
    eq8(data, a, b) && eq4(data, a + 8, b + 8)
}

#[inline]
fn hash4_16(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH_BITS_V1)) as usize
}

#[inline]
fn hash4_18(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH_BITS_V2)) as usize
}

#[inline]
fn hash8_18(data: &[u8], pos: usize) -> usize {
    let v = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
    ((v.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - HASH8_BITS)) as usize
}

#[inline]
fn hash12_18(data: &[u8], pos: usize) -> usize {
    let lo = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
    let hi = u32::from_le_bytes([data[pos + 8], data[pos + 9], data[pos + 10], data[pos + 11]]) as u64;
    let h = lo.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ hi.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> (64 - HASH8_BITS)) as usize
}

#[inline]
fn hash3_16(data: &[u8], pos: usize) -> usize {
    let v = (data[pos] as u32) | ((data[pos + 1] as u32) << 8) | ((data[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH3_BITS)) as usize
}

#[inline]
fn match_len(data: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    let mut len = 0usize;
    while len + 8 <= max_len {
        let va = u64::from_le_bytes(data[a + len..a + len + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(data[b + len..b + len + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return len + (diff.trailing_zeros() as usize >> 3);
        }
        len += 8;
    }
    while len < max_len && data[a + len] == data[b + len] {
        len += 1;
    }
    len
}

/// One direct-mapped LCP cache entry, keyed by match distance (`b - a`).
/// `lcp` is the `min(true_lcp, cap)` result of a query at absolute `b`;
/// `lcp == cap` means the scan stopped at the cap, not at a mismatch.
#[derive(Clone, Copy)]
struct LcpEntry {
    dist: usize,
    pos: usize,
    lcp: usize,
    cap: usize,
}

/// Exact `match_len(data, a, b, cap)` (requires `b > a`) accelerated by the
/// suffix-LCP identity `lcp(pos) = lcp(pos') - (pos - pos')` for a previous
/// query at the same distance. A mismatch-terminated entry yields the new
/// length directly; a cap-terminated entry proves a known-equal prefix that
/// only needs scanning from its end. Misses fall back to a full scan.
/// Every path returns exactly what `match_len` returns for the same inputs.
#[inline]
fn match_len_cached(data: &[u8], a: usize, b: usize, cap: usize, cache: &mut [LcpEntry]) -> usize {
    let dist = b - a;
    let idx = dist & (cache.len() - 1);
    let e = cache[idx];
    if e.dist == dist && e.pos <= b {
        let k = b - e.pos;
        if e.lcp >= k {
            if e.lcp < e.cap {
                let res = (e.lcp - k).min(cap);
                cache[idx] = LcpEntry { dist, pos: b, lcp: res, cap };
                return res;
            } else if e.cap - k >= cap {
                cache[idx] = LcpEntry { dist, pos: b, lcp: cap, cap };
                return cap;
            } else {
                let known = e.cap - k;
                let res = known + match_len(data, a + known, b + known, cap - known);
                cache[idx] = LcpEntry { dist, pos: b, lcp: res, cap };
                return res;
            }
        }
    }
    let res = match_len(data, a, b, cap);
    cache[idx] = LcpEntry { dist, pos: b, lcp: res, cap };
    res
}

// ---------------------------------------------------------------------------
// Log2-Mantissa Distance Slot Encoding (`dist >= 1` -> `(slot: 0..48, nbits, extra)`)
// ---------------------------------------------------------------------------

#[inline]
pub fn encode_dist_slot(dist: usize) -> (u8, u8, u32) {
    let v = (dist - 1) as u32;
    if v < 4 {
        (v as u8, 0, 0)
    } else {
        let bits = 31 - v.leading_zeros(); // >= 2
        let n_extra = (bits - 1) as u8;
        let mid = ((v >> n_extra) & 1) as u8;
        let slot = ((bits as u8) << 1) + mid;
        let extra = v & ((1u32 << n_extra) - 1);
        (slot, n_extra, extra)
    }
}

const DIST_SLOT_LUT: [(u32, u8); 50] = {
    let mut t = [(0u32, 0u8); 50];
    let mut s = 0usize;
    while s < 50 {
        if s < 4 {
            t[s] = (s as u32, 0);
        } else {
            let bits = (s >> 1) as u32;
            let mid = (s & 1) as u32;
            let n_extra = (bits - 1) as u8;
            let base = (2 | mid) << n_extra;
            t[s] = (base, n_extra);
        }
        s += 1;
    }
    t
};

#[inline]
pub fn decode_dist_slot_header(slot: u8) -> Result<(u32, u8), IsaError> {
    DIST_SLOT_LUT
        .get(slot as usize)
        .copied()
        .ok_or(IsaError::CorruptStream("FieldLZ v2 invalid distance slot >= 50"))
}

struct LsbBitWriter {
    out: Vec<u8>,
    acc: u64,
    bits: u8,
}

impl LsbBitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn push(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        self.acc |= ((val as u64) & ((1u64 << nbits) - 1)) << self.bits;
        self.bits += nbits;
        while self.bits >= 8 {
            self.out.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.acc & 0xFF) as u8);
        }
        self.out
    }
}

struct LsbBitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u8,
}

impl<'a> LsbBitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn read(&mut self, nbits: u8) -> Result<u32, IsaError> {
        if nbits == 0 {
            return Ok(0);
        }
        if self.bits < nbits {
            if self.bits <= 32 && self.pos + 4 <= self.buf.len() {
                let w = u32::from_le_bytes([
                    self.buf[self.pos],
                    self.buf[self.pos + 1],
                    self.buf[self.pos + 2],
                    self.buf[self.pos + 3],
                ]) as u64;
                self.acc |= w << self.bits;
                self.pos += 4;
                self.bits += 32;
            } else {
                while self.bits < nbits {
                    if self.pos >= self.buf.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    self.acc |= (self.buf[self.pos] as u64) << self.bits;
                    self.pos += 1;
                    self.bits += 8;
                }
            }
        }
        let val = (self.acc & ((1u64 << nbits) - 1)) as u32;
        self.acc >>= nbits;
        self.bits -= nbits;
        Ok(val)
    }
}

// ---------------------------------------------------------------------------
// FieldLz v2 Deterministic Sequence Emitter & Decoder (`params = [1]`, 5 inputs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct LzSeq {
    lit_len: usize,
    match_len: usize, // 0 for final literal tail
    match_dist: usize,
}

fn emit_v2_sequences(input: &[u8], seqs: &[LzSeq]) -> FieldLzV2Streams {
    let mut literals = Vec::with_capacity(input.len() / 4 + 16);
    let mut tokens = Vec::with_capacity(seqs.len() + 2);
    let mut extras = Vec::with_capacity(seqs.len() / 4 + 8);
    let mut dist_slots = Vec::with_capacity(seqs.len() + 2);
    let mut bit_writer = LsbBitWriter::with_capacity(seqs.len() + 8);
    let mut rep = [1usize, 4, 8, 16];
    let mut cur = 0usize;

    for seq in seqs {
        let lit_len = seq.lit_len;
        if lit_len > 0 {
            literals.extend_from_slice(&input[cur..cur + lit_len]);
            cur += lit_len;
        }
        let lit_code = if lit_len < 3 { lit_len as u8 } else { 3 };

        if seq.match_len == 0 {
            tokens.push((lit_code << 6) | (7 << 3));
            if lit_len >= 3 {
                write_varint((lit_len - 3) as u64, &mut extras);
            }
            break;
        }

        let ml = seq.match_len;
        let dist = seq.match_dist;
        cur += ml;

        // Check repeat-4 LRU deterministically so encoder & decoder never diverge!
        let mut rep_hit: Option<usize> = None;
        for (r_idx, &r_off) in rep.iter().enumerate() {
            if r_off == dist {
                rep_hit = Some(r_idx);
                break;
            }
        }

        let off_code = if let Some(r_idx) = rep_hit {
            let used = rep[r_idx];
            for k in (1..=r_idx).rev() {
                rep[k] = rep[k - 1];
            }
            rep[0] = used;
            r_idx as u8
        } else {
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = dist;
            let (slot, nbits, extra) = encode_dist_slot(dist);
            dist_slots.push(slot);
            bit_writer.push(extra, nbits);
            4u8
        };

        let ml_m3 = ml - 3;
        let ml_code = if ml_m3 < 7 { ml_m3 as u8 } else { 7 };

        tokens.push((lit_code << 6) | (off_code << 3) | ml_code);
        if lit_len >= 3 {
            write_varint((lit_len - 3) as u64, &mut extras);
        }
        if ml_m3 >= 7 {
            write_varint((ml_m3 - 7) as u64, &mut extras);
        }
    }

    if cur < input.len() {
        let lit_len = input.len() - cur;
        literals.extend_from_slice(&input[cur..]);
        let lit_code = if lit_len < 3 { lit_len as u8 } else { 3 };
        tokens.push((lit_code << 6) | (7 << 3));
        if lit_len >= 3 {
            write_varint((lit_len - 3) as u64, &mut extras);
        }
    }

    FieldLzV2Streams {
        literals,
        tokens,
        extras,
        dist_slots,
        dist_extra_bits: bit_writer.finish(),
    }
}

/// Ultra-fast single-pass direct-mapped `FieldLz` v2 encoder (`--level 1..=4`, >150 MiB/s in safe Rust).
pub fn field_lz_encode_v2_fast(input: &[u8]) -> FieldLzV2Streams {
    let n = input.len();
    if n < 8 {
        return emit_v2_sequences(
            input,
            &[LzSeq {
                lit_len: n,
                match_len: 0,
                match_dist: 0,
            }],
        );
    }

    let mut head = vec![u32::MAX; HASH_SIZE_V1];
    let mut rep0 = 1usize;
    let mut seqs = Vec::with_capacity(n / 12 + 8);
    let mut anchor = 0usize;
    let mut pos = 0usize;
    let limit = n - 4;

    while pos < limit {
        // Fast check repeat_0
        if rep0 <= pos && eq4(input, pos - rep0, pos) {
            let ml = 4 + match_len(input, pos - rep0 + 4, pos + 4, (n - pos) - 4);
            let h = hash4_16(input, pos);
            head[h] = pos as u32;
            seqs.push(LzSeq {
                lit_len: pos - anchor,
                match_len: ml,
                match_dist: rep0,
            });
            pos += ml;
            anchor = pos;
            continue;
        }

        let h = hash4_16(input, pos);
        let cand_u32 = head[h];
        head[h] = pos as u32;

        if cand_u32 != u32::MAX {
            let cand = cand_u32 as usize;
            let dist = pos - cand;
            if dist > 0 && dist <= MAX_OFFSET && eq4(input, cand, pos) {
                let ml = 4 + match_len(input, cand + 4, pos + 4, (n - pos) - 4);
                rep0 = dist;
                seqs.push(LzSeq {
                    lit_len: pos - anchor,
                    match_len: ml,
                    match_dist: dist,
                });
                if pos + 2 < limit {
                    head[hash4_16(input, pos + 2)] = (pos + 2) as u32;
                }
                pos += ml;
                anchor = pos;
                continue;
            }
        }
        pos += 1 + ((pos - anchor) >> 6);
    }

    if anchor < n {
        seqs.push(LzSeq {
            lit_len: n - anchor,
            match_len: 0,
            match_dist: 0,
        });
    }
    emit_v2_sequences(input, &seqs)
}

#[derive(Clone)]
struct PriceModel {
    lit: [[u16; 256]; 16],
    tok: [u16; 256],
    dsl: [u16; 50],
    ext: [u16; 256],
    dbi_scale: u16,
}

impl PriceModel {
    fn from_raw_sample(input: &[u8]) -> Self {
        let lex_tab = context_table_for_mode(CTX_MODE_LEX16);
        let mut ctx_counts = [[1u32; 256]; 16];
        let mut ctx_totals = [256u32; 16];
        let n = input.len();
        let sample_step = (n / 65536).max(1);
        let mut sp = 1usize;
        while sp < n {
            let c = lex_tab[input[sp - 1] as usize] as usize;
            ctx_counts[c][input[sp] as usize] += 4;
            ctx_totals[c] += 4;
            sp += sample_step;
        }
        let mut lit = [[128u16; 256]; 16];
        for c in 0..16 {
            let tot_l2 = ilog2_x256(ctx_totals[c]);
            for b in 0..256 {
                let diff_x256 = tot_l2.saturating_sub(ilog2_x256(ctx_counts[c][b]));
                lit[c][b] = ((diff_x256 >> 4) as u16).clamp(6, 180);
            }
        }
        Self {
            lit,
            tok: [80u16; 256],
            dsl: [72u16; 50],
            ext: [64u16; 256],
            dbi_scale: 16,
        }
    }

    fn from_streams(input: &[u8], streams: &FieldLzV2Streams) -> Self {
        let lex_tab = context_table_for_mode(CTX_MODE_LEX16);
        let mut lit_ctx = [[1u32; 256]; 16];
        let mut lit_ctx_tot = [256u32; 16];
        let mut lit_o0 = [1u32; 256];
        let mut lit_o0_tot = 256u32;
        let mut out_pos = 0usize;
        let mut ext_cur = 0usize;
        for &tok in &streams.tokens {
            let lit_code = (tok >> 6) & 0x03;
            let off_code = (tok >> 3) & 0x07;
            let ml_code = tok & 0x07;
            let lit_len = if lit_code < 3 {
                lit_code as usize
            } else {
                3 + (read_varint(&streams.extras, &mut ext_cur).unwrap_or(0) as usize)
            };
            let end_l = (out_pos + lit_len).min(input.len());
            while out_pos < end_l {
                let b = input[out_pos];
                let prev = if out_pos > 0 { input[out_pos - 1] } else { 0 };
                let c = lex_tab[prev as usize] as usize;
                lit_ctx[c][b as usize] += 4;
                lit_ctx_tot[c] += 4;
                lit_o0[b as usize] += 4;
                lit_o0_tot += 4;
                out_pos += 1;
            }
            if off_code == 7 {
                break;
            }
            let ml = if ml_code < 7 {
                3 + (ml_code as usize)
            } else {
                10 + (read_varint(&streams.extras, &mut ext_cur).unwrap_or(0) as usize)
            };
            out_pos = out_pos.saturating_add(ml);
        }

        let mut lit = [[128u16; 256]; 16];
        if streams.literals.len() >= 1024 {
            for c in 0..16 {
                let tot_l2 = ilog2_x256(lit_ctx_tot[c]);
                for b in 0..256 {
                    let diff_x256 = tot_l2.saturating_sub(ilog2_x256(lit_ctx[c][b]));
                    lit[c][b] = ((diff_x256 >> 4) as u16).clamp(4, 180);
                }
            }
        } else {
            let tot_l2 = ilog2_x256(lit_o0_tot);
            let mut row = [128u16; 256];
            for b in 0..256 {
                let diff_x256 = tot_l2.saturating_sub(ilog2_x256(lit_o0[b]));
                row[b] = ((diff_x256 >> 4) as u16).clamp(4, 180);
            }
            lit.fill(row);
        }

        let build_hist_price = |data: &[u8], out: &mut [u16], default_cost: u16| {
            if data.is_empty() {
                out.fill(default_cost);
                return;
            }
            let cap = out.len();
            let mut cnt = vec![1u32; cap];
            let mut tot = cap as u32;
            for &b in data {
                let idx = b as usize;
                if idx < cap {
                    cnt[idx] += 4;
                    tot += 4;
                }
            }
            let tot_l2 = ilog2_x256(tot);
            for i in 0..cap {
                let diff_x256 = tot_l2.saturating_sub(ilog2_x256(cnt[i]));
                out[i] = ((diff_x256 >> 4) as u16).clamp(4, 192);
            }
        };

        let mut tok = [80u16; 256];
        let mut dsl = [72u16; 50];
        let mut ext = [64u16; 256];
        build_hist_price(&streams.tokens, &mut tok, 80);
        build_hist_price(&streams.dist_slots, &mut dsl, 72);
        build_hist_price(&streams.extras, &mut ext, 64);

        Self {
            lit,
            tok,
            dsl,
            ext,
            dbi_scale: 16,
        }
    }

    #[inline]
    fn varint_ext_cost(&self, mut v: usize) -> u32 {
        if v < 128 {
            return self.ext[v] as u32;
        }
        let mut cost = 0u32;
        while v >= 128 {
            cost += self.ext[(v & 0x7F) | 0x80] as u32;
            v >>= 7;
        }
        cost + (self.ext[v] as u32)
    }

    #[inline]
    fn match_cost(&self, lit_run: usize, off_code: usize, ml: usize, dist_slot: u8, nbits: u8) -> u32 {
        let lit_code = lit_run.min(3);
        let ml_code = (ml - 3).min(7);
        let tok_idx = (lit_code << 6) | (off_code << 3) | ml_code;
        let mut c = self.tok[tok_idx] as u32;
        if ml >= 10 {
            c += self.varint_ext_cost(ml - 10);
        }
        if off_code == 4 {
            let ds = self.dsl.get(dist_slot as usize).copied().unwrap_or(96) as u32;
            c += ds + (nbits as u32) * (self.dbi_scale as u32);
        }
        c
    }
}

#[inline]
fn estimate_v2_streams_bytes(s: &FieldLzV2Streams) -> usize {
    estimate_rans_bytes(&s.literals)
        + estimate_rans_bytes(&s.tokens)
        + estimate_rans_bytes(&s.extras)
        + estimate_rans_bytes(&s.dist_slots)
        + s.dist_extra_bits.len()
}

fn field_lz_lazy_v2(
    input: &[u8],
    price: &PriceModel,
    chain_limit: usize,
    head4: &mut [u32],
    prev4: &mut [u32],
    head3: &mut [u32],
    head8: &mut [u32],
    chain_mask: usize,
) -> FieldLzV2Streams {
    let n = input.len();
    let lex_tab = context_table_for_mode(CTX_MODE_LEX16);
    let mut seqs = Vec::with_capacity(n / 10 + 16);
    let mut rep = [1usize, 4, 8, 16];
    let mut anchor = 0usize;
    let mut pos = 0usize;
    let limit = n.saturating_sub(4);
    let limit8 = n.saturating_sub(8);

    let insert_at = |p: usize, h4: &mut [u32], p4: &mut [u32], h3: &mut [u32], h8: &mut [u32]| {
        if p < limit {
            let idx4 = hash4_18(input, p);
            p4[p & chain_mask] = h4[idx4];
            h4[idx4] = p as u32;
            h3[hash3_16(input, p)] = p as u32;
            if p < limit8 {
                h8[hash8_18(input, p)] = p as u32;
            }
        }
    };

    while pos < limit {
        let max_ml = n - pos;
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let mut best_score: i32 = 0;

        let l_cost_here = {
            let prev_b = if pos > 0 { input[pos - 1] } else { 0 };
            price.lit[lex_tab[prev_b as usize] as usize][input[pos] as usize] as i32
        };

        for (r_idx, &r_off) in rep.iter().enumerate() {
            if r_off > 0 && r_off <= pos {
                let c = pos - r_off;
                if eq3(input, c, pos) {
                    let ml = 3 + match_len(input, c + 3, pos + 3, max_ml - 3);
                    let est_saved = (ml as i32) * l_cost_here - (72 + (r_idx as i32) * 12);
                    if est_saved > best_score {
                        best_score = est_saved;
                        best_len = ml;
                        best_dist = r_off;
                    }
                }
            }
        }

        let c3_u32 = head3[hash3_16(input, pos)];
        if best_len < 4 && c3_u32 != u32::MAX {
            let c3 = c3_u32 as usize;
            let dist = pos - c3;
            if dist > 0 && dist <= 2048 && eq3(input, c3, pos) {
                let (_, nb, _) = encode_dist_slot(dist);
                let est_saved = 3 * l_cost_here - (116 + (nb as i32) * 16);
                if est_saved > best_score {
                    best_score = est_saved;
                    best_len = 3;
                    best_dist = dist;
                }
            }
        }

        // Direct-mapped 8-byte hash table jumps past common 4-byte prefixes (`    `, `the `, etc.)
        if pos < limit8 && best_len < 96 {
            let h8 = hash8_18(input, pos);
            let c8_u32 = head8[h8];
            head8[h8] = pos as u32;
            if c8_u32 != u32::MAX {
                let c8 = c8_u32 as usize;
                let dist = pos - c8;
                if dist > 0 && dist <= MAX_OFFSET && eq8(input, c8, pos) {
                    let ml = 8 + match_len(input, c8 + 8, pos + 8, max_ml - 8);
                    let (_, nb, _) = encode_dist_slot(dist);
                    let m_cost = 116 + (nb as i32) * 16 + if ml >= 10 { 20 } else { 0 };
                    let est_saved = (ml as i32) * l_cost_here - m_cost;
                    if est_saved > best_score {
                        best_score = est_saved;
                        best_len = ml;
                        best_dist = dist;
                    }
                }
            }
        }

        let idx4 = hash4_18(input, pos);
        let mut cand_u32 = head4[idx4];
        prev4[pos & chain_mask] = cand_u32;
        head4[idx4] = pos as u32;
        head3[hash3_16(input, pos)] = pos as u32;

        if best_len < 96 {
            let mut steps = 0usize;
            while cand_u32 != u32::MAX && steps < chain_limit {
                let c = cand_u32 as usize;
                let dist = pos - c;
                if dist == 0 || dist > MAX_OFFSET {
                    break;
                }
                let chk = best_len.saturating_sub(1);
                if input[c + chk] == input[pos + chk] && eq4(input, c, pos) {
                    let ml = 4 + match_len(input, c + 4, pos + 4, max_ml - 4);
                    if ml > best_len {
                        let (_, nb, _) = encode_dist_slot(dist);
                        let m_cost = 116 + (nb as i32) * 16 + if ml >= 10 { 20 } else { 0 };
                        let est_saved = (ml as i32) * l_cost_here - m_cost;
                        if est_saved > best_score {
                            best_score = est_saved;
                            best_len = ml;
                            best_dist = dist;
                            if best_len >= 160 {
                                break;
                            }
                        }
                    }
                }
                let nxt = prev4[c & chain_mask];
                if nxt >= cand_u32 {
                    break;
                }
                cand_u32 = nxt;
                steps += 1;
            }
        }

        if best_len >= 3 && best_score > 0 {
            if best_len < 32 && pos + 1 < limit {
                let np = pos + 1;
                let check_cand = |nc_u32: u32| -> bool {
                    if nc_u32 != u32::MAX {
                        let nc = nc_u32 as usize;
                        let ndist = np - nc;
                        if ndist > 0 && ndist <= MAX_OFFSET && eq4(input, nc, np) {
                            let nml = 4 + match_len(input, nc + 4, np + 4, (n - np) - 4);
                            let (_, nnb, _) = encode_dist_slot(ndist);
                            let n_saved = (nml as i32) * l_cost_here - (116 + (nnb as i32) * 16) - l_cost_here;
                            return n_saved > best_score + 16;
                        }
                    }
                    false
                };
                if (np < limit8 && check_cand(head8[hash8_18(input, np)]))
                    || check_cand(head4[hash4_18(input, np)])
                {
                    pos += 1;
                    continue;
                }
            }

            if let Some(r_idx) = rep.iter().position(|&r| r == best_dist) {
                let used = rep[r_idx];
                for k in (1..=r_idx).rev() {
                    rep[k] = rep[k - 1];
                }
                rep[0] = used;
            } else {
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = best_dist;
            }

            seqs.push(LzSeq {
                lit_len: pos - anchor,
                match_len: best_len,
                match_dist: best_dist,
            });

            let end_m = pos + best_len;
            for k in (pos + 1)..end_m.min(limit) {
                insert_at(k, head4, prev4, head3, head8);
            }
            pos = end_m;
            anchor = pos;
        } else {
            pos += 1;
        }
    }
    if anchor < n {
        seqs.push(LzSeq {
            lit_len: n - anchor,
            match_len: 0,
            match_dist: 0,
        });
    }
    emit_v2_sequences(input, &seqs)
}

#[allow(clippy::too_many_arguments)]
fn field_lz_dp_v2_pass(
    input: &[u8],
    price: &PriceModel,
    chain_limit: usize,
    head4: &mut [u32],
    prev4: &mut [u32],
    head3: &mut [u32],
    head8: &mut [u32],
    head12: &mut [u32],
    prev12: &mut [u32],
    chain_mask: usize,
    lcp_cache: &mut [LcpEntry],
) -> FieldLzV2Streams {
    const DP_BLOCK: usize = 64 * 1024;
    #[derive(Clone, Copy)]
    struct DpNode {
        cost: u32,
        parent: u32,
        ml: u32,
        dist: u32,
        rep: [u32; 4],
        lit_run: u16,
    }

    let n = input.len();
    let lex_tab = context_table_for_mode(CTX_MODE_LEX16);
    let mut dp = vec![
        DpNode {
            cost: u32::MAX,
            parent: 0,
            ml: 0,
            dist: 0,
            rep: [1, 4, 8, 16],
            lit_run: 0,
        };
        DP_BLOCK + 1
    ];

    let mut all_seqs: Vec<LzSeq> = Vec::with_capacity(n / 10 + 16);
    let mut carry_rep = [1u32, 4, 8, 16];
    let mut blk_start = 0usize;
    let limit = n.saturating_sub(4);
    let limit8 = n.saturating_sub(8);
    let limit12 = n.saturating_sub(12);
    let chain12_limit = chain_limit.clamp(64, 144);
    let lit_ext_zero = price.ext[0] as u32;

    while blk_start < n {
        let blk_len = (n - blk_start).min(DP_BLOCK);
        if blk_len >= 16384 {
            let probe = field_lz_encode_v2_fast(&input[blk_start..blk_start + 8192]);
            if probe.literals.len() > 8040 && probe.tokens.len() < 18 {
                let mut p = blk_start;
                while p + 16 < (blk_start + blk_len).min(limit) {
                    let idx4 = hash4_18(input, p);
                    prev4[p & chain_mask] = head4[idx4];
                    head4[idx4] = p as u32;
                    if p < limit12 {
                        let idx12 = hash12_18(input, p);
                        prev12[p & chain_mask] = head12[idx12];
                        head12[idx12] = p as u32;
                    }
                    p += 16;
                }
                if let Some(last) = all_seqs.last_mut() {
                    if last.match_len == 0 {
                        last.lit_len += blk_len;
                    } else {
                        all_seqs.push(LzSeq { lit_len: blk_len, match_len: 0, match_dist: 0 });
                    }
                } else {
                    all_seqs.push(LzSeq { lit_len: blk_len, match_len: 0, match_dist: 0 });
                }
                blk_start += blk_len;
                continue;
            }
        }
        for item in &mut dp[..=blk_len] {
            item.cost = u32::MAX;
        }
        dp[0] = DpNode {
            cost: 0,
            parent: 0,
            ml: 0,
            dist: 0,
            rep: carry_rep,
            lit_run: 0,
        };

        for rel in 0..blk_len {
            let cur_node = dp[rel];
            if cur_node.cost == u32::MAX {
                continue;
            }
            let pos = blk_start + rel;
            let max_blk_ml = blk_len - rel;
            let cur_lr = cur_node.lit_run as usize;
            let lit_ext_already = if cur_lr >= 3 { lit_ext_zero } else { 0 };
            let lit_ext_exact = if cur_lr >= 3 { price.varint_ext_cost(cur_lr - 3) } else { 0 };
            let base_match_prefix = cur_node
                .cost
                .saturating_add(lit_ext_exact)
                .saturating_sub(lit_ext_already);

            // (A) Literal step `rel -> rel + 1`
            let prev_b = if pos > 0 { input[pos - 1] } else { 0 };
            let lc = price.lit[lex_tab[prev_b as usize] as usize][input[pos] as usize] as u32;
            let lit_extra_penalty = if cur_lr == 2 { lit_ext_zero } else { 0 };
            let next_lit_cost = cur_node.cost + lc + lit_extra_penalty;
            if next_lit_cost < dp[rel + 1].cost {
                dp[rel + 1] = DpNode {
                    cost: next_lit_cost,
                    parent: rel as u32,
                    ml: 0,
                    dist: 0,
                    rep: cur_node.rep,
                    lit_run: cur_node.lit_run.saturating_add(1),
                };
            }

            // (B) Repeat-4 LRU matches at `pos`
            let mut max_rep_ml = 0usize;
            if max_blk_ml >= 3 {
                for r_idx in 0..4 {
                    let r_off = cur_node.rep[r_idx] as usize;
                    if r_off > 0 && r_off <= pos {
                        let c = pos - r_off;
                        if eq3(input, c, pos) {
                            let ml = 3 + match_len_cached(input, c + 3, pos + 3, max_blk_ml - 3, lcp_cache);
                            max_rep_ml = max_rep_ml.max(ml);
                            let mut next_rep = cur_node.rep;
                            let used = next_rep[r_idx];
                            for k in (1..=r_idx).rev() {
                                next_rep[k] = next_rep[k - 1];
                            }
                            next_rep[0] = used;

                            let mut try_ml = 3usize;
                            while try_ml <= ml {
                                let mc = base_match_prefix + price.match_cost(cur_lr, r_idx, try_ml, 0, 0);
                                if mc < dp[rel + try_ml].cost {
                                    dp[rel + try_ml] = DpNode {
                                        cost: mc,
                                        parent: rel as u32,
                                        ml: try_ml as u32,
                                        dist: r_off as u32,
                                        rep: next_rep,
                                        lit_run: 0,
                                    };
                                }
                                if try_ml == ml {
                                    break;
                                }
                                try_ml = if try_ml < 9 {
                                    try_ml + 1
                                } else if try_ml + 1 < ml && try_ml < 10 {
                                    ml - 1
                                } else {
                                    ml
                                };
                            }
                        }
                    }
                }
            }

            if pos < limit && max_blk_ml >= 3 {
                let h3 = hash3_16(input, pos);
                let c3_u32 = head3[h3];
                head3[h3] = pos as u32;

                let h4 = hash4_18(input, pos);
                let mut cand4 = head4[h4];
                prev4[pos & chain_mask] = cand4;
                head4[h4] = pos as u32;

                let c8_direct = if pos < limit8 {
                    let h8 = hash8_18(input, pos);
                    let c8 = head8[h8];
                    head8[h8] = pos as u32;
                    c8
                } else {
                    u32::MAX
                };

                let cand12_init = if pos < limit12 {
                    let h12 = hash12_18(input, pos);
                    let c12 = head12[h12];
                    prev12[pos & chain_mask] = c12;
                    head12[h12] = pos as u32;
                    c12
                } else {
                    u32::MAX
                };

                if max_rep_ml >= 48 {
                    continue;
                }

                let lit_code = cur_lr.min(3);
                let new_tok_prefix = (lit_code << 6) | (4 << 3);
                let next_rep_tail = [0u32, cur_node.rep[0], cur_node.rep[1], cur_node.rep[2]];
                let relax_match = |dp: &mut [DpNode], ml: usize, dist: usize, min_try: usize| {
                    let (slot, nbits, _) = encode_dist_slot(dist);
                    let ds_cost = price.dsl.get(slot as usize).copied().unwrap_or(96) as u32
                        + (nbits as u32) * (price.dbi_scale as u32);
                    let mut nr = next_rep_tail;
                    nr[0] = dist as u32;
                    let mut try_ml = min_try;
                    while try_ml <= ml {
                        let ml_code = (try_ml - 3).min(7);
                        let mut mc = base_match_prefix + ds_cost + (price.tok[new_tok_prefix | ml_code] as u32);
                        if try_ml >= 10 {
                            mc += price.varint_ext_cost(try_ml - 10);
                        }
                        if mc < dp[rel + try_ml].cost {
                            dp[rel + try_ml] = DpNode {
                                cost: mc,
                                parent: rel as u32,
                                ml: try_ml as u32,
                                dist: dist as u32,
                                rep: nr,
                                lit_run: 0,
                            };
                        }
                        if try_ml == ml {
                            break;
                        }
                        try_ml = if try_ml < 9 || (try_ml < 24 && ml <= 48) {
                            try_ml + 1
                        } else if try_ml + 1 < ml && try_ml < 25 {
                            ml - 1
                        } else {
                            ml
                        };
                    }
                };

                if c3_u32 != u32::MAX {
                    let c3 = c3_u32 as usize;
                    let d3 = pos - c3;
                    if d3 > 0 && d3 <= 2048 && eq3(input, c3, pos) {
                        relax_match(&mut dp, 3, d3, 3);
                    }
                }

                // Direct-mapped 8-byte hit (zero chain walk cost).
                let mut longest_hi = 7usize;
                if c8_direct != u32::MAX && max_blk_ml >= 8 {
                    let c = c8_direct as usize;
                    let dist = pos - c;
                    if dist > 0 && dist <= MAX_OFFSET && eq8(input, c, pos) {
                        let ml = 8 + match_len_cached(input, c + 8, pos + 8, max_blk_ml - 8, lcp_cache);
                        relax_match(&mut dp, ml, dist, 8);
                        longest_hi = ml;
                    }
                }

                // 12-byte hash chain skips common 4-byte and 8-byte prefixes (single words, indentation, JSON keys)
                // to reach full-window multi-word / multi-token matches in minimal steps.
                let mut longest12 = 11usize;
                if pos < limit12 && max_blk_ml >= 12 && longest_hi < 192 {
                    let mut cand12 = cand12_init;
                    let mut steps = 0usize;
                    while cand12 != u32::MAX && steps < chain12_limit {
                        let c = cand12 as usize;
                        let dist = pos - c;
                        if dist == 0 || dist > MAX_OFFSET {
                            break;
                        }
                        let chk = longest12.min(max_blk_ml - 1);
                        if input[c + chk] == input[pos + chk] && eq12(input, c, pos) {
                            let ml = 12 + match_len_cached(input, c + 12, pos + 12, max_blk_ml - 12, lcp_cache);
                            if ml > longest12 {
                                relax_match(&mut dp, ml, dist, (longest12 + 1).max(12));
                                longest12 = ml;
                                if longest12 > longest_hi {
                                    longest_hi = longest12;
                                }
                                if longest12 >= 192 || longest12 == max_blk_ml {
                                    break;
                                }
                            }
                        }
                        let nxt = prev12[c & chain_mask];
                        if nxt >= cand12 {
                            break;
                        }
                        cand12 = nxt;
                        steps += 1;
                    }
                }

                if max_blk_ml >= 4 && longest_hi < 32 {
                    let cap4 = if longest_hi >= 16 {
                        (chain_limit / 4).clamp(16, 24)
                    } else {
                        (chain_limit / 2).clamp(24, 64)
                    };
                    let mut longest4 = 3usize;
                    let mut steps = 0usize;
                    while cand4 != u32::MAX && steps < cap4 {
                        let c = cand4 as usize;
                        let dist = pos - c;
                        if dist == 0 || dist > MAX_OFFSET {
                            break;
                        }
                        let chk = longest4.min(max_blk_ml - 1);
                        if input[c + chk] == input[pos + chk] && eq4(input, c, pos) {
                            let ml = 4 + match_len_cached(input, c + 4, pos + 4, max_blk_ml - 4, lcp_cache);
                            if ml > longest4 {
                                relax_match(&mut dp, ml, dist, (longest4 + 1).max(4));
                                longest4 = ml;
                                if longest4 >= 192 || longest4 == max_blk_ml {
                                    break;
                                }
                            }
                        }
                        let nxt = prev4[c & chain_mask];
                        if nxt >= cand4 {
                            break;
                        }
                        cand4 = nxt;
                        steps += 1;
                    }
                }
            }
        }

        // Backtrack optimal path from `blk_len` -> `0`
        carry_rep = dp[blk_len].rep;
        let mut rev_steps: Vec<(u32, u32)> = Vec::new();
        let mut cur = blk_len;
        while cur > 0 {
            let nd = dp[cur];
            rev_steps.push((nd.ml, nd.dist));
            cur = nd.parent as usize;
        }
        rev_steps.reverse();

        let mut pending_lits = 0usize;
        for (ml, dist) in rev_steps {
            if ml == 0 {
                pending_lits += 1;
            } else {
                all_seqs.push(LzSeq {
                    lit_len: pending_lits,
                    match_len: ml as usize,
                    match_dist: dist as usize,
                });
                pending_lits = 0;
            }
        }
        if pending_lits > 0 {
            // Merge trailing literals with next block or final tail!
            if blk_start + blk_len == n {
                all_seqs.push(LzSeq {
                    lit_len: pending_lits,
                    match_len: 0,
                    match_dist: 0,
                });
            } else {
                // Rewind `blk_start`? No, emit only at archive end by carrying `pending_lits`?
                // Even simpler: if we emit a trailing literal run only at EOF, carry `unanchored_lits` across blocks!
                all_seqs.push(LzSeq {
                    lit_len: pending_lits,
                    match_len: 0,
                    match_dist: 0,
                });
            }
        }

        blk_start += blk_len;
    }

    // Coalesce any block-boundary literal-only `match_len == 0` entries into the following match's `lit_len`!
    let mut merged: Vec<LzSeq> = Vec::with_capacity(all_seqs.len());
    let mut carry_lits = 0usize;
    for s in all_seqs {
        if s.match_len == 0 {
            carry_lits += s.lit_len;
        } else {
            merged.push(LzSeq {
                lit_len: carry_lits + s.lit_len,
                match_len: s.match_len,
                match_dist: s.match_dist,
            });
            carry_lits = 0;
        }
    }
    if carry_lits > 0 {
        merged.push(LzSeq {
            lit_len: carry_lits,
            match_len: 0,
            match_dist: 0,
        });
    }

    emit_v2_sequences(input, &merged)
}

/// High-density `FieldLz` v2 encoder with `262,144`-bucket 4-byte + 8-byte hash chains, `65,536`-bucket
/// 3-byte short-distance hash table, and Iterative Price-Guided Optimal DP Parsing over `64 KiB` windows.
pub fn field_lz_encode_v2_optimal(input: &[u8], chain_limit: usize, use_optimal_dp: bool) -> FieldLzV2Streams {
    let n = input.len();
    if n < 8 {
        return emit_v2_sequences(
            input,
            &[LzSeq {
                lit_len: n,
                match_len: 0,
                match_dist: 0,
            }],
        );
    }

    let mut head4 = vec![u32::MAX; HASH_SIZE_V2];
    let mut head3 = vec![u32::MAX; HASH3_SIZE];
    let mut head8 = vec![u32::MAX; HASH8_SIZE];
    let ring_len = n.next_power_of_two().clamp(1024, 1 << 22);
    let chain_mask = ring_len - 1;
    let mut prev4 = vec![u32::MAX; ring_len];

    let init_price = PriceModel::from_raw_sample(input);
    let lazy_streams = field_lz_lazy_v2(
        input,
        &init_price,
        if use_optimal_dp { chain_limit.min(32) } else { chain_limit },
        &mut head4,
        &mut prev4,
        &mut head3,
        &mut head8,
        chain_mask,
    );
    if !use_optimal_dp {
        return lazy_streams;
    }

    let mut head12 = vec![u32::MAX; HASH8_SIZE];
    let mut prev12 = vec![u32::MAX; ring_len];
    let mut lcp_cache = vec![
        LcpEntry {
            dist: 0,
            pos: 0,
            lcp: 0,
            cap: 0,
        };
        16384
    ];

    let mut best_streams = lazy_streams;
    let mut best_est = estimate_v2_streams_bytes(&best_streams);
    let mut cur_price = PriceModel::from_streams(input, &best_streams);

    let max_dp_passes = if chain_limit >= 144 && n <= 1024 * 1024 { 2 } else { 1 };
    for pass in 0..max_dp_passes {
        head4.fill(u32::MAX);
        head3.fill(u32::MAX);
        head8.fill(u32::MAX);
        head12.fill(u32::MAX);
        prev4.fill(u32::MAX);
        prev12.fill(u32::MAX);
        for e in &mut lcp_cache {
            *e = LcpEntry {
                dist: 0,
                pos: 0,
                lcp: 0,
                cap: 0,
            };
        }
        let cand = field_lz_dp_v2_pass(
            input,
            &cur_price,
            chain_limit,
            &mut head4,
            &mut prev4,
            &mut head3,
            &mut head8,
            &mut head12,
            &mut prev12,
            chain_mask,
            &mut lcp_cache,
        );
        let cand_est = estimate_v2_streams_bytes(&cand);
        if cand_est < best_est {
            best_est = cand_est;
            best_streams = cand;
            if pass + 1 < max_dp_passes {
                cur_price = PriceModel::from_streams(input, &best_streams);
            }
        } else {
            break;
        }
    }

    best_streams
}

#[inline]
fn copy_match_bytes(out: &mut [u8], out_pos: usize, dist: usize, ml: usize) {
    let start = out_pos - dist;
    if dist >= ml {
        out.copy_within(start..start + ml, out_pos);
    } else if dist == 1 {
        let b = out[start];
        out[out_pos..out_pos + ml].fill(b);
    } else {
        out.copy_within(start..start + dist, out_pos);
        let mut copied = dist;
        while copied < ml {
            let step = copied.min(ml - copied);
            out.copy_within(out_pos..out_pos + step, out_pos + copied);
            copied += step;
        }
    }
}

/// Fast vectorized `FieldLz` v2 decoder (`params = [1]`, 5 inputs: `[Literals, Tokens, Extras, DistSlots, DistExtraBits]`).
pub fn field_lz_decode_v2(
    literals: &[u8],
    tokens: &[u8],
    extras: &[u8],
    dist_slots: &[u8],
    dist_extra_bits: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut out = vec![0u8; expected_len];
    let mut out_pos = 0usize;
    let mut lit_cur = 0usize;
    let mut ext_cur = 0usize;
    let mut slot_cur = 0usize;
    let mut bit_reader = LsbBitReader::new(dist_extra_bits);
    let mut rep = [1usize, 4, 8, 16];

    for &tok in tokens {
        let lit_code = (tok >> 6) & 0x03;
        let off_code = (tok >> 3) & 0x07;
        let ml_code = tok & 0x07;

        let lit_len = if lit_code < 3 {
            lit_code as usize
        } else {
            let ex = usize::try_from(read_varint(extras, &mut ext_cur)?)
                .map_err(|_| IsaError::CorruptStream("FieldLZ v2 lit_len overflow"))?;
            3usize
                .checked_add(ex)
                .ok_or(IsaError::CorruptStream("FieldLZ v2 lit_len overflow"))?
        };

        if lit_len > 0 {
            let lit_end = lit_cur
                .checked_add(lit_len)
                .ok_or(IsaError::CorruptStream("FieldLZ v2 literal overrun"))?;
            let out_end = out_pos
                .checked_add(lit_len)
                .ok_or(IsaError::CorruptStream("FieldLZ v2 literal overrun"))?;
            if lit_end > literals.len() || out_end > expected_len {
                return Err(IsaError::CorruptStream("FieldLZ v2 literal overrun"));
            }
            if lit_len <= 16 && lit_cur + 16 <= literals.len() && out_pos + 16 <= expected_len {
                // Fixed-size copy; bytes past `out_end` are rewritten later.
                out[out_pos..out_pos + 16].copy_from_slice(&literals[lit_cur..lit_cur + 16]);
            } else {
                out[out_pos..out_end].copy_from_slice(&literals[lit_cur..lit_end]);
            }
            lit_cur = lit_end;
            out_pos = out_end;
        }

        if off_code == 7 {
            break;
        }

        let ml = if ml_code < 7 {
            3 + (ml_code as usize)
        } else {
            let ex = usize::try_from(read_varint(extras, &mut ext_cur)?)
                .map_err(|_| IsaError::CorruptStream("FieldLZ v2 match_len overflow"))?;
            10usize
                .checked_add(ex)
                .ok_or(IsaError::CorruptStream("FieldLZ v2 match_len overflow"))?
        };

        let dist = match off_code {
            0 => rep[0],
            1 => {
                let d = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            2 => {
                let d = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            3 => {
                let d = rep[3];
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            4 => {
                if slot_cur >= dist_slots.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let slot = dist_slots[slot_cur];
                slot_cur += 1;
                let (base, nbits) = decode_dist_slot_header(slot)?;
                let extra = bit_reader.read(nbits)?;
                let d = (base + extra + 1) as usize;
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            _ => return Err(IsaError::CorruptStream("FieldLZ v2 invalid off_code")),
        };

        let out_end = out_pos
            .checked_add(ml)
            .ok_or(IsaError::CorruptStream("FieldLZ v2 match overrun"))?;
        if dist == 0 || dist > out_pos || out_end > expected_len {
            return Err(IsaError::CorruptStream("FieldLZ v2 invalid match distance or overrun"));
        }

        copy_match_fast(&mut out, out_pos, dist, ml);
        out_pos = out_end;
    }

    if out_pos != expected_len {
        return Err(IsaError::CorruptStream("FieldLZ v2 decoded length mismatch"));
    }
    Ok(out)
}

/// Like [`copy_match_bytes`], but copies far matches in fixed 16-byte steps
/// when there is room, which avoids a `memmove` call per short match. Bytes
/// written past `out_pos + ml` are overwritten by later output, and the
/// decoder checks that every byte of `out` is produced exactly once.
#[inline(always)]
fn copy_match_fast(out: &mut [u8], out_pos: usize, dist: usize, ml: usize) {
    let padded = (ml + 15) & !15;
    if dist >= 16 && out_pos + padded <= out.len() {
        let mut i = 0;
        while i < ml {
            let dst = out_pos + i;
            let (head, tail) = out.split_at_mut(dst);
            tail[..16].copy_from_slice(&head[dst - dist..dst - dist + 16]);
            i += 16;
        }
    } else {
        copy_match_bytes(out, out_pos, dist, ml);
    }
}

// ---------------------------------------------------------------------------
// Legacy FieldLz Mode 0 (`params = []`, 4 inputs) — Preserved 100% Intact
// ---------------------------------------------------------------------------

pub fn field_lz_encode(input: &[u8], chain_limit: usize) -> FieldLzStreams {
    let n = input.len();
    let mut literals = Vec::with_capacity(n / 3 + 16);
    let mut tokens = Vec::with_capacity(n / 8 + 16);
    let mut extras = Vec::with_capacity(n / 32 + 16);
    let mut offsets = Vec::with_capacity(n / 8 + 16);

    if n < 8 {
        if n > 0 {
            literals.extend_from_slice(input);
            let lit_code = if n < 7 { n as u8 } else { 7 };
            tokens.push((lit_code << 5) | (7 << 2));
            if n >= 7 {
                write_varint((n - 7) as u64, &mut extras);
            }
        }
        return FieldLzStreams {
            literals,
            tokens,
            extras,
            offsets,
        };
    }

    let mut head = vec![u32::MAX; HASH_SIZE_V1];
    let ring_len = n.next_power_of_two().clamp(1024, 1 << 21);
    let chain_mask = ring_len - 1;
    let mut prev = vec![u32::MAX; ring_len];
    let mut rep = [1usize, 4, 8, 16];

    let mut anchor = 0usize;
    let mut pos = 0usize;
    let limit = n.saturating_sub(4);

    while pos < limit {
        let max_ml = n - pos;
        let mut best_len = 0usize;
        let mut best_rep_idx: Option<usize> = None;
        let mut best_offset = 0usize;

        for (r_idx, &r_off) in rep.iter().enumerate() {
            if r_off > 0 && r_off <= pos {
                let cand = pos - r_off;
                if input[cand] == input[pos]
                    && input[cand + 1] == input[pos + 1]
                    && input[cand + 2] == input[pos + 2]
                {
                    let ml = 3 + match_len(input, cand + 3, pos + 3, max_ml - 3);
                    if ml > best_len {
                        best_len = ml;
                        best_rep_idx = Some(r_idx);
                        best_offset = r_off;
                    }
                }
            }
        }

        let h = hash4_16(input, pos);
        let mut cand_u32 = head[h];
        prev[pos & chain_mask] = cand_u32;
        head[h] = pos as u32;

        if best_len < 48 {
            let mut steps = 0usize;
            while cand_u32 != u32::MAX && steps < chain_limit {
                let cand = cand_u32 as usize;
                let dist = pos - cand;
                if dist == 0 || dist > 16_843_008 {
                    break;
                }
                if input[cand + best_len.saturating_sub(1)] == input[pos + best_len.saturating_sub(1)]
                    && input[cand] == input[pos]
                    && input[cand + 1] == input[pos + 1]
                    && input[cand + 2] == input[pos + 2]
                    && input[cand + 3] == input[pos + 3]
                {
                    let ml = 4 + match_len(input, cand + 4, pos + 4, max_ml - 4);
                    let effective_gain = if best_rep_idx.is_some() {
                        ml > best_len + 1
                    } else {
                        ml > best_len && (ml >= 5 || dist <= 65792)
                    };
                    if effective_gain {
                        best_len = ml;
                        best_rep_idx = None;
                        best_offset = dist;
                        if best_len >= 128 {
                            break;
                        }
                    }
                }
                let next_u32 = prev[cand & chain_mask];
                if next_u32 >= cand_u32 {
                    break;
                }
                cand_u32 = next_u32;
                steps += 1;
            }
        }

        if best_len >= 3 && (best_rep_idx.is_some() || best_len >= 4) {
            if best_len < 16 && pos + 1 < limit {
                let next_pos = pos + 1;
                let nh = hash4_16(input, next_pos);
                let ncand = head[nh];
                if ncand != u32::MAX {
                    let c = ncand as usize;
                    let dist = next_pos - c;
                    if dist > 0 && dist <= 16_843_008 && input[c..c + 4] == input[next_pos..next_pos + 4] {
                        let nml = 4 + match_len(input, c + 4, next_pos + 4, (n - next_pos) - 4);
                        if nml > best_len + 2 {
                            pos += 1;
                            continue;
                        }
                    }
                }
            }

            let lit_len = pos - anchor;
            literals.extend_from_slice(&input[anchor..pos]);
            let lit_code = if lit_len < 7 { lit_len as u8 } else { 7 };

            let off_code = if let Some(r_idx) = best_rep_idx {
                let used = rep[r_idx];
                for k in (1..=r_idx).rev() {
                    rep[k] = rep[k - 1];
                }
                rep[0] = used;
                r_idx as u8
            } else {
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = best_offset;
                if best_offset <= 256 {
                    offsets.push((best_offset - 1) as u8);
                    4
                } else if best_offset <= 65792 {
                    let v = (best_offset - 257) as u16;
                    offsets.extend_from_slice(&v.to_le_bytes());
                    5
                } else {
                    let v = (best_offset - 65793) as u32;
                    offsets.push((v & 0xFF) as u8);
                    offsets.push(((v >> 8) & 0xFF) as u8);
                    offsets.push(((v >> 16) & 0xFF) as u8);
                    6
                }
            };

            let ml_minus_3 = best_len - 3;
            let ml_code = if ml_minus_3 < 3 { ml_minus_3 as u8 } else { 3 };

            tokens.push((lit_code << 5) | (off_code << 2) | ml_code);
            if lit_len >= 7 {
                write_varint((lit_len - 7) as u64, &mut extras);
            }
            if ml_minus_3 >= 3 {
                write_varint((ml_minus_3 - 3) as u64, &mut extras);
            }

            let match_end = pos + best_len;
            let step = if best_len > 96 { 8 } else if best_len > 24 { 3 } else { 1 };
            let mut k = pos + 1;
            while k < match_end.min(limit) {
                let kh = hash4_16(input, k);
                prev[k & chain_mask] = head[kh];
                head[kh] = k as u32;
                k += step;
            }
            pos = match_end;
            anchor = pos;
        } else {
            pos += 1;
        }
    }

    if anchor < n {
        let lit_len = n - anchor;
        literals.extend_from_slice(&input[anchor..n]);
        let lit_code = if lit_len < 7 { lit_len as u8 } else { 7 };
        tokens.push((lit_code << 5) | (7 << 2));
        if lit_len >= 7 {
            write_varint((lit_len - 7) as u64, &mut extras);
        }
    }

    FieldLzStreams {
        literals,
        tokens,
        extras,
        offsets,
    }
}

pub fn field_lz_decode(
    literals: &[u8],
    tokens: &[u8],
    extras: &[u8],
    offsets: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut out = vec![0u8; expected_len];
    let mut out_pos = 0usize;
    let mut lit_cur = 0usize;
    let mut ext_cur = 0usize;
    let mut off_cur = 0usize;
    let mut rep = [1usize, 4, 8, 16];

    for &tok in tokens {
        let lit_code = (tok >> 5) & 0x07;
        let off_code = (tok >> 2) & 0x07;
        let ml_code = tok & 0x03;

        let lit_len = if lit_code < 7 {
            lit_code as usize
        } else {
            let ex = usize::try_from(read_varint(extras, &mut ext_cur)?)
                .map_err(|_| IsaError::CorruptStream("FieldLZ lit_len overflow"))?;
            7usize
                .checked_add(ex)
                .ok_or(IsaError::CorruptStream("FieldLZ lit_len overflow"))?
        };

        if lit_len > 0 {
            let lit_end = lit_cur
                .checked_add(lit_len)
                .ok_or(IsaError::CorruptStream("FieldLZ literal overrun"))?;
            let out_end = out_pos
                .checked_add(lit_len)
                .ok_or(IsaError::CorruptStream("FieldLZ literal overrun"))?;
            if lit_end > literals.len() || out_end > expected_len {
                return Err(IsaError::CorruptStream("FieldLZ literal overrun"));
            }
            if lit_len == 1 {
                out[out_pos] = literals[lit_cur];
            } else if lit_len == 2 {
                out[out_pos] = literals[lit_cur];
                out[out_pos + 1] = literals[lit_cur + 1];
            } else {
                out[out_pos..out_end].copy_from_slice(&literals[lit_cur..lit_end]);
            }
            lit_cur = lit_end;
            out_pos = out_end;
        }

        if off_code == 7 {
            break;
        }

        let ml = if ml_code < 3 {
            3 + (ml_code as usize)
        } else {
            let ex = usize::try_from(read_varint(extras, &mut ext_cur)?)
                .map_err(|_| IsaError::CorruptStream("FieldLZ match_len overflow"))?;
            6usize
                .checked_add(ex)
                .ok_or(IsaError::CorruptStream("FieldLZ match_len overflow"))?
        };

        let dist = match off_code {
            0 => rep[0],
            1 => {
                let d = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            2 => {
                let d = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            3 => {
                let d = rep[3];
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            4 => {
                if off_cur >= offsets.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let d = (offsets[off_cur] as usize) + 1;
                off_cur += 1;
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            5 => {
                if off_cur + 2 > offsets.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let v = u16::from_le_bytes([offsets[off_cur], offsets[off_cur + 1]]) as usize;
                off_cur += 2;
                let d = v + 257;
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            6 => {
                if off_cur + 3 > offsets.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let v = (offsets[off_cur] as usize)
                    | ((offsets[off_cur + 1] as usize) << 8)
                    | ((offsets[off_cur + 2] as usize) << 16);
                off_cur += 3;
                let d = v + 65793;
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            _ => unreachable!(),
        };

        let out_end = out_pos
            .checked_add(ml)
            .ok_or(IsaError::CorruptStream("FieldLZ match overrun"))?;
        if dist == 0 || dist > out_pos || out_end > expected_len {
            return Err(IsaError::CorruptStream("FieldLZ invalid match distance or overrun"));
        }

        copy_match_bytes(&mut out, out_pos, dist, ml);
        out_pos = out_end;
    }

    if out_pos != expected_len {
        return Err(IsaError::CorruptStream("FieldLZ decoded length mismatch"));
    }
    Ok(out)
}

pub fn pack_truectx_lz_literals(raw_input: &[u8], tokens: &[u8], extras: &[u8], ctx_mode: u8) -> Vec<u8> {
    let tab = context_table_for_mode(ctx_mode);
    let mut buckets: Vec<Vec<u8>> = vec![Vec::new(); 16];
    let mut out_pos = 0usize;
    let mut ext_cur = 0usize;

    for &tok in tokens {
        let lit_code = (tok >> 6) & 0x03;
        let off_code = (tok >> 3) & 0x07;
        let ml_code = tok & 0x07;

        let lit_len = if lit_code < 3 {
            lit_code as usize
        } else {
            3 + (read_varint(extras, &mut ext_cur).unwrap_or(0) as usize)
        };
        for _ in 0..lit_len {
            let prev_b = if out_pos > 0 { raw_input[out_pos - 1] } else { 0 };
            let c = tab[prev_b as usize] as usize;
            buckets[c].push(raw_input[out_pos]);
            out_pos += 1;
        }
        if off_code == 7 {
            break;
        }
        let ml = if ml_code < 7 {
            3 + (ml_code as usize)
        } else {
            10 + (read_varint(extras, &mut ext_cur).unwrap_or(0) as usize)
        };
        out_pos += ml;
    }
    crate::rans::pack_multi_rans_buckets(&buckets)
}

pub fn field_lz_decode_v2_truectx(
    lit_packed_16: &[u8],
    ctx_mode: u8,
    tokens: &[u8],
    extras: &[u8],
    dist_slots: &[u8],
    dist_extra_bits: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let (lit_arena, lit_starts, lit_ends) = unpack_multi_rans_arena16(lit_packed_16, expected_len)?;
    let tab = context_table_for_mode(ctx_mode);
    let mut lit_curs = lit_starts;

    let mut out = vec![0u8; expected_len];
    let mut out_pos = 0usize;
    let mut ext_cur = 0usize;
    let mut slot_cur = 0usize;
    let mut bit_reader = LsbBitReader::new(dist_extra_bits);
    let mut rep = [1usize, 4, 8, 16];

    for &tok in tokens {
        let lit_code = (tok >> 6) & 0x03;
        let off_code = (tok >> 3) & 0x07;
        let ml_code = tok & 0x07;

        let lit_len = if lit_code < 3 {
            lit_code as usize
        } else {
            let ex = usize::try_from(read_varint(extras, &mut ext_cur)?)
                .map_err(|_| IsaError::CorruptStream("FieldLZ v2 truectx lit_len overflow"))?;
            3usize
                .checked_add(ex)
                .ok_or(IsaError::CorruptStream("FieldLZ v2 truectx lit_len overflow"))?
        };

        let lit_out_end = out_pos
            .checked_add(lit_len)
            .ok_or(IsaError::CorruptStream("FieldLZ v2 truectx literal overrun"))?;
        if lit_out_end > expected_len {
            return Err(IsaError::CorruptStream("FieldLZ v2 truectx literal overrun"));
        }
        let mut prev_b = if out_pos > 0 { out[out_pos - 1] } else { 0 };
        for slot in &mut out[out_pos..lit_out_end] {
            let c = tab[prev_b as usize] as usize;
            let cur = lit_curs[c];
            if cur >= lit_ends[c] {
                return Err(IsaError::CorruptStream("FieldLZ v2 truectx bucket overrun"));
            }
            let b = lit_arena[cur];
            lit_curs[c] = cur + 1;
            *slot = b;
            prev_b = b;
        }
        out_pos = lit_out_end;

        if off_code == 7 {
            break;
        }

        let ml = if ml_code < 7 {
            3 + (ml_code as usize)
        } else {
            let ex = usize::try_from(read_varint(extras, &mut ext_cur)?)
                .map_err(|_| IsaError::CorruptStream("FieldLZ v2 truectx match_len overflow"))?;
            10usize
                .checked_add(ex)
                .ok_or(IsaError::CorruptStream("FieldLZ v2 truectx match_len overflow"))?
        };

        let dist = match off_code {
            0 => rep[0],
            1 => {
                let d = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            2 => {
                let d = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            3 => {
                let d = rep[3];
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            4 => {
                if slot_cur >= dist_slots.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let slot = dist_slots[slot_cur];
                slot_cur += 1;
                let (base, nbits) = decode_dist_slot_header(slot)?;
                let extra = bit_reader.read(nbits)?;
                let d = (base + extra + 1) as usize;
                rep[3] = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            _ => return Err(IsaError::CorruptStream("FieldLZ v2 invalid off_code")),
        };

        let out_end = out_pos
            .checked_add(ml)
            .ok_or(IsaError::CorruptStream("FieldLZ v2 match overrun"))?;
        if dist == 0 || dist > out_pos || out_end > expected_len {
            return Err(IsaError::CorruptStream("FieldLZ v2 invalid match distance or overrun"));
        }

        copy_match_fast(&mut out, out_pos, dist, ml);
        out_pos = out_end;
    }

    if out_pos != expected_len {
        return Err(IsaError::CorruptStream("FieldLZ v2 truectx length mismatch"));
    }
    Ok(out)
}

#[cfg(test)]
mod perf_equivalence_tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn match_len_cached_matches_plain_match_len() {
        // Deterministic pseudo-random corpus with long periodic runs, the
        // shape that makes the DP parser rescan huge matches repeatedly.
        let mut data: Vec<u8> = Vec::new();
        let mut state = 0x243F_6A88u32;
        let mut next = move || {
            state = state.wrapping_mul(0x2545_F491).wrapping_add(1);
            (state >> 24) as u8
        };
        for chunk in 0..600usize {
            let period = 3 + (chunk % 97);
            let base: Vec<u8> = (0..period).map(|_| if chunk % 3 == 0 { next() % 5 } else { next() }).collect();
            for _ in 0..40 {
                data.extend_from_slice(&base);
            }
        }
        let n = data.len();
        let mut cache = vec![
            LcpEntry {
                dist: 0,
                pos: 0,
                lcp: 0,
                cap: 0
            };
            128
        ];
        let dists = [1usize, 3, 7, 16, 97, 193, 4096, 16384];
        let mut pos = 0usize;
        while pos + 8 < n {
            for &dist in &dists {
                if dist <= pos {
                    for (skip, cap) in [(0usize, n - pos), (3, n - pos - 3), (4, n - pos - 4)] {
                        if pos + skip + cap > n {
                            continue;
                        }
                        let a = pos - dist + skip;
                        let b = pos + skip;
                        assert_eq!(
                            match_len_cached(&data, a, b, cap, &mut cache),
                            match_len(&data, a, b, cap),
                            "dist={dist} pos={pos} skip={skip} cap={cap}"
                        );
                    }
                }
            }
            pos += 1 + (pos % 13);
        }
    }

    #[test]
    fn optimal_dp_roundtrips_on_periodic_data() {
        let mut data: Vec<u8> = Vec::new();
        for _ in 0..2000 {
            data.extend_from_slice(b"the quick brown fox jumps over the lazy dog. ");
        }
        for use_dp in [true, false] {
            let streams = field_lz_encode_v2_optimal(&data, 144, use_dp);
            let decoded = field_lz_decode_v2(
                &streams.literals,
                &streams.tokens,
                &streams.extras,
                &streams.dist_slots,
                &streams.dist_extra_bits,
                data.len(),
            )
            .unwrap();
            assert_eq!(decoded, data);
        }
        let fast = field_lz_encode_v2_fast(&data);
        let decoded = field_lz_decode_v2(
            &fast.literals,
            &fast.tokens,
            &fast.extras,
            &fast.dist_slots,
            &fast.dist_extra_bits,
            data.len(),
        )
        .unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn dist_slot_lut_roundtrips_up_to_max_offset() {
        let mut d = 1usize;
        while d <= MAX_OFFSET {
            let (slot, nbits, extra) = encode_dist_slot(d);
            let (base, dec_nb) = decode_dist_slot_header(slot).unwrap();
            assert_eq!(dec_nb, nbits);
            assert_eq!((base + extra + 1) as usize, d);
            if d < 128 {
                d += 1;
            } else {
                d = (d * 3) / 2;
            }
        }
        let (slot, nbits, extra) = encode_dist_slot(MAX_OFFSET);
        let (base, dec_nb) = decode_dist_slot_header(slot).unwrap();
        assert_eq!(dec_nb, nbits);
        assert_eq!((base + extra + 1) as usize, MAX_OFFSET);
        assert!(decode_dist_slot_header(50).is_err());
        assert!(decode_dist_slot_header(255).is_err());
    }

    #[test]
    fn lz_edge_cases_empty_tiny_overlap_and_multiblock_dp() {
        // Empty and tiny (1..63 B)
        for len in 0..=64 {
            let data: Vec<u8> = (0..len).map(|i| (i * 13 + 5) as u8).collect();
            for s in [
                field_lz_encode_v2_fast(&data),
                field_lz_encode_v2_optimal(&data, 48, false),
                field_lz_encode_v2_optimal(&data, 144, true),
            ] {
                let dec = field_lz_decode_v2(
                    &s.literals,
                    &s.tokens,
                    &s.extras,
                    &s.dist_slots,
                    &s.dist_extra_bits,
                    data.len(),
                )
                .unwrap();
                assert_eq!(dec, data, "len={len}");
            }
            let s1 = field_lz_encode(&data, 32);
            assert_eq!(
                field_lz_decode(&s1.literals, &s1.tokens, &s1.extras, &s1.offsets, data.len()).unwrap(),
                data
            );
        }

        // Overlapping matches (dist == 1, 2, 3, 5)
        for period in [1usize, 2, 3, 5] {
            let mut pat = Vec::new();
            for i in 0..1024 {
                pat.push(b'A' + (i % period) as u8);
            }
            let s = field_lz_encode_v2_optimal(&pat, 144, true);
            assert_eq!(
                field_lz_decode_v2(&s.literals, &s.tokens, &s.extras, &s.dist_slots, &s.dist_extra_bits, pat.len()).unwrap(),
                pat
            );
            let tc = pack_truectx_lz_literals(&pat, &s.tokens, &s.extras, CTX_MODE_LEX16);
            assert_eq!(
                field_lz_decode_v2_truectx(&tc, CTX_MODE_LEX16, &s.tokens, &s.extras, &s.dist_slots, &s.dist_extra_bits, pat.len()).unwrap(),
                pat
            );
        }

        // Multi-block DP (> 128 KiB) with repeating pattern + varying tail
        let mut big = Vec::with_capacity(140_000);
        for i in 0..2800usize {
            big.extend_from_slice(b"structural archive telemetry record ");
            big.extend_from_slice(alloc::format!("{i:05}\n").as_bytes());
        }
        let s = field_lz_encode_v2_optimal(&big, 144, true);
        assert_eq!(
            field_lz_decode_v2(&s.literals, &s.tokens, &s.extras, &s.dist_slots, &s.dist_extra_bits, big.len()).unwrap(),
            big
        );
    }

    #[test]
    fn lz_decoders_reject_corrupt_streams() {
        // Invalid off_code = 5 in v2
        assert!(field_lz_decode_v2(&[], &[5 << 3], &[], &[], &[], 10).is_err());
        // dist_slot >= 50
        assert!(field_lz_decode_v2(&[b'x'], &[(1 << 6) | (4 << 3)], &[], &[50], &[], 4).is_err());
        // dist > out_pos
        assert!(field_lz_decode_v2(&[b'x'], &[(1 << 6) | (4 << 3)], &[], &[2], &[], 4).is_err());
        // lit_len varint overflow (u64::MAX)
        let mut ov = Vec::new();
        write_varint(u64::MAX, &mut ov);
        assert!(field_lz_decode_v2(&[], &[3 << 6], &ov, &[], &[], 10).is_err());
        assert!(field_lz_decode(&[], &[7 << 5], &ov, &[], 10).is_err());
        // Truncated truectx header
        assert!(field_lz_decode_v2_truectx(&[], 1, &[1 << 6], &[], &[], &[], 1).is_err());
    }
}
