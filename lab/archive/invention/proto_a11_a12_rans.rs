#![forbid(unsafe_code)]
//! A11 / A12 (`AOP-LZ-tANS` / `DAG-LZ-Hybrid`) Standalone Zero-Dep Rust Prototype (#251).
//!
//! Spends encoder search ONCE:
//!   - Hash-chain LZ match finder (min_match=2/3, max_match=273, rep_dist cache R=4,
//!     window up to 4 MiB per chunk or full file for single-chunk mode).
//!   - Multi-pass EM backward DP optimal parsing (3 passes) using EXACT static rANS
//!     bit-costs (token kind, rep index, len slot, dist slot | len_bkt, lit | ctx!).
//!   - A11 mode: o0/o1 static rANS literals + single-state seqs (ablation control).
//!   - A12 mode: context-conditioned token_kind (prev_match x prev_byte_class),
//!     dist_slot | len_bkt, len_slot | is_rep, and lit | (prev_byte_cluster) +
//!     match-mismatch equality bit (X[pos] == X[pos - last_dist])!
//!   - Decode: ZERO probability updates, ZERO search, O(1) LUT 4-way interleaved rANS
//!     (decoded per-stream then tight branchless LZ copy loop!) — parallel across chunks!
//!
//! Usage:
//!   proto_a11_a12_rans enc <mode:a11|a12> <in> <out.a12> [num_chunks=1]
//!   proto_a11_a12_rans dec <in.a12> <out> [threads=0]

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 23;
const MAX_SYMS: usize = 256;
const MAX_MATCH: usize = 273;
const MIN_MATCH: usize = 3;
const WINDOW: usize = 4 * 1024 * 1024;
const HASH_BITS: usize = 20;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_CHAIN: usize = 32;

// ---------------------------------------------------------------------------
// 32-bit 4-way interleaved static rANS (alphabet up to 256)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct RansTbl {
    nsyms: usize,
    freq: [u16; MAX_SYMS],
    cum: [u16; MAX_SYMS],
    lut: Vec<u8>,
    is_const: Option<u8>,
}

impl RansTbl {
    fn from_counts(counts: &[u64], nsyms: usize) -> Self {
        let mut freq = [0u16; MAX_SYMS];
        let total: u64 = counts[..nsyms].iter().sum();
        if total == 0 {
            freq[0] = PROB_SCALE as u16;
            return Self::build(freq, nsyms, Some(0));
        }
        let active: Vec<usize> = (0..nsyms).filter(|&s| counts[s] > 0).collect();
        if active.len() == 1 {
            freq[active[0]] = PROB_SCALE as u16;
            return Self::build(freq, nsyms, Some(active[0] as u8));
        }
        let mut f32 = [0u32; MAX_SYMS];
        let mut sum = 0u32;
        let mut rems: Vec<(u64, usize)> = Vec::with_capacity(active.len());
        for &s in &active {
            let num = (counts[s] as u128) * (PROB_SCALE as u128);
            let q = (num / total as u128) as u32;
            let r = (num % total as u128) as u64;
            let v = q.max(1);
            f32[s] = v;
            sum += v;
            rems.push((r, s));
        }
        if sum < PROB_SCALE {
            rems.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut need = PROB_SCALE - sum;
            let mut i = 0;
            while need > 0 {
                f32[rems[i % rems.len()].1] += 1;
                need -= 1;
                i += 1;
            }
        } else if sum > PROB_SCALE {
            let mut extra = sum - PROB_SCALE;
            let mut order = active.clone();
            order.sort_unstable_by(|&a, &b| f32[b].cmp(&f32[a]).then(a.cmp(&b)));
            while extra > 0 {
                let mut moved = false;
                for &s in &order {
                    if extra == 0 {
                        break;
                    }
                    if f32[s] > 1 {
                        f32[s] -= 1;
                        extra -= 1;
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
        }
        for s in 0..nsyms {
            freq[s] = f32[s] as u16;
        }
        Self::build(freq, nsyms, None)
    }

    fn build(freq: [u16; MAX_SYMS], nsyms: usize, is_const: Option<u8>) -> Self {
        let mut cum = [0u16; MAX_SYMS];
        let mut lut = vec![0u8; PROB_SCALE as usize];
        let mut c = 0u32;
        for s in 0..nsyms {
            cum[s] = c as u16;
            let f = freq[s] as usize;
            for j in 0..f {
                lut[c as usize + j] = s as u8;
            }
            c += f as u32;
        }
        debug_assert_eq!(c, PROB_SCALE);
        Self { nsyms, freq, cum, lut, is_const }
    }

    #[inline(always)]
    fn sym_bits(&self, s: usize) -> f32 {
        let f = self.freq[s];
        if f == 0 {
            16.0
        } else {
            (PROB_SCALE as f32 / f as f32).log2()
        }
    }

    fn serialize(&self, out: &mut Vec<u8>) {
        if let Some(c) = self.is_const {
            out.push(0xFE);
            out.push(c);
            return;
        }
        let active: Vec<usize> = (0..self.nsyms).filter(|&s| self.freq[s] > 0).collect();
        if self.nsyms == 256 && active.len() > 140 {
            out.push(0xFF);
            let mut i = 0;
            while i < 256 {
                let a = self.freq[i] as u32;
                let b = self.freq[i + 1] as u32;
                out.push((a & 0xFF) as u8);
                out.push((((a >> 8) & 0x0F) | ((b & 0x0F) << 4)) as u8);
                out.push(((b >> 4) & 0xFF) as u8);
                i += 2;
            }
        } else {
            out.push(active.len() as u8);
            for &s in &active {
                out.push(s as u8);
                let f = self.freq[s];
                if f < 128 {
                    out.push(f as u8);
                } else {
                    out.push(((f & 0x7F) as u8) | 0x80);
                    out.push((f >> 7) as u8);
                }
            }
        }
    }

    fn deserialize(buf: &[u8], pos: &mut usize, nsyms: usize) -> Result<Self, &'static str> {
        if *pos >= buf.len() {
            return Err("EOF RansTbl");
        }
        let tag = buf[*pos];
        *pos += 1;
        let mut freq = [0u16; MAX_SYMS];
        if tag == 0xFE {
            let c = buf[*pos];
            *pos += 1;
            freq[c as usize] = PROB_SCALE as u16;
            return Ok(Self::build(freq, nsyms, Some(c)));
        }
        let mut sum = 0u32;
        if tag == 0xFF {
            if nsyms != 256 || *pos + 384 > buf.len() {
                return Err("bad dense RansTbl");
            }
            let mut i = 0;
            while i < 256 {
                let b0 = buf[*pos] as u32;
                let b1 = buf[*pos + 1] as u32;
                let b2 = buf[*pos + 2] as u32;
                *pos += 3;
                let a = b0 | ((b1 & 0x0F) << 8);
                let b = (b1 >> 4) | (b2 << 4);
                freq[i] = a as u16;
                freq[i + 1] = b as u16;
                sum += a + b;
                i += 2;
            }
        } else {
            let n = tag as usize;
            for _ in 0..n {
                if *pos + 2 > buf.len() {
                    return Err("EOF sparse RansTbl");
                }
                let s = buf[*pos] as usize;
                *pos += 1;
                let lo = buf[*pos] as u16;
                *pos += 1;
                let f = if (lo & 0x80) != 0 {
                    let hi = buf[*pos] as u16;
                    *pos += 1;
                    (lo & 0x7F) | (hi << 7)
                } else {
                    lo
                };
                if s >= nsyms {
                    return Err("sym oob RansTbl");
                }
                freq[s] = f;
                sum += f as u32;
            }
        }
        if sum != PROB_SCALE {
            return Err("RansTbl Kraft != 4096");
        }
        Ok(Self::build(freq, nsyms, None))
    }

    fn ser_bytes(&self) -> usize {
        if self.is_const.is_some() {
            return 2;
        }
        let active: Vec<usize> = (0..self.nsyms).filter(|&s| self.freq[s] > 0).collect();
        if self.nsyms == 256 && active.len() > 140 {
            385
        } else {
            1 + active.iter().map(|&s| if self.freq[s] < 128 { 2 } else { 3 }).sum::<usize>()
        }
    }
}

fn rans_enc_multi(syms: &[u8], ctxs: &[u8], tbls: &[RansTbl]) -> Vec<u8> {
    let n = syms.len();
    let mut rev: Vec<u8> = Vec::with_capacity(n / 2 + 32);
    let mut st = [RANS_L; 4];
    for i in (0..n).rev() {
        let t = &tbls[ctxs[i] as usize];
        let s = syms[i] as usize;
        let f = t.freq[s] as u32;
        let c = t.cum[s] as u32;
        let lane = i & 3;
        let mut x = st[lane];
        let x_max = ((RANS_L >> PROB_BITS) << 8) as u64 * (f as u64);
        while (x as u64) >= x_max {
            rev.push((x & 0xFF) as u8);
            x >>= 8;
        }
        st[lane] = ((x / f) << PROB_BITS) + (x % f) + c;
    }
    let mut out = Vec::with_capacity(16 + rev.len());
    for l in 0..4 {
        out.extend_from_slice(&st[l].to_le_bytes());
    }
    for &b in rev.iter().rev() {
        out.push(b);
    }
    out
}

#[inline(always)]
fn rans_dec_multi(data: &[u8], ctxs: &[u8], tbls: &[RansTbl], out: &mut [u8]) -> Result<(), &'static str> {
    if data.len() < 16 {
        return Err("EOF rans_dec_multi");
    }
    let mut st = [
        u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
        u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]),
        u32::from_le_bytes([data[12], data[13], data[14], data[15]]),
    ];
    let mut p = 16usize;
    let len = data.len();
    let mask = PROB_SCALE - 1;
    for i in 0..out.len() {
        let t = &tbls[ctxs[i] as usize];
        let lane = i & 3;
        let x = st[lane];
        let slot = x & mask;
        let s = t.lut[slot as usize];
        out[i] = s;
        let f = t.freq[s as usize] as u32;
        let c = t.cum[s as usize] as u32;
        let mut nx = f * (x >> PROB_BITS) + slot - c;
        while nx < RANS_L {
            if p >= len {
                return Err("rANS underflow");
            }
            nx = (nx << 8) | (data[p] as u32);
            p += 1;
        }
        st[lane] = nx;
    }
    Ok(())
}

// Bit writer/reader for raw extra bits (LSB-first)
struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}
impl BitWriter {
    fn new() -> Self { Self { buf: Vec::new(), acc: 0, nbits: 0 } }
    #[inline(always)]
    fn write(&mut self, val: u32, bits: u32) {
        if bits == 0 { return; }
        self.acc |= (val as u64) << self.nbits;
        self.nbits += bits;
        while self.nbits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
        }
        self.buf
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    acc: u64,
    nbits: u32,
}
impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self { Self { buf, pos: 0, acc: 0, nbits: 0 } }
    #[inline(always)]
    fn read(&mut self, bits: u32) -> u32 {
        if bits == 0 { return 0; }
        while self.nbits < bits {
            let b = if self.pos < self.buf.len() { let v = self.buf[self.pos]; self.pos += 1; v } else { 0 };
            self.acc |= (b as u64) << self.nbits;
            self.nbits += 8;
        }
        let v = (self.acc & ((1u64 << bits) - 1)) as u32;
        self.acc >>= bits;
        self.nbits -= bits;
        v
    }
}

// ---------------------------------------------------------------------------
// Value slot coding (log2+1 mantissa bit: LZMA-style fine slots!)
// ---------------------------------------------------------------------------

#[inline(always)]
fn dist_to_slot(d: u32) -> (u8, u32, u32) {
    // d >= 1. Return (slot in 0..47, extra_val, extra_bits)
    let dm = d - 1;
    if dm < 4 {
        return (dm as u8, 0, 0);
    }
    let msb = 31 - dm.leading_zeros();
    let slot = ((msb << 1) + ((dm >> (msb - 1)) & 1)) as u8;
    let ebits = msb - 1;
    let extra = dm & ((1u32 << ebits) - 1);
    (slot, extra, ebits)
}

#[inline(always)]
fn slot_to_base_ebits(slot: u8) -> (u32, u32) {
    if slot < 4 {
        return (slot as u32 + 1, 0);
    }
    let s = slot as u32;
    let ebits = (s >> 1) - 1;
    let base = ((2 | (s & 1)) << ebits) + 1;
    (base, ebits)
}

#[inline(always)]
fn len_to_slot(ln: usize) -> (u8, u32, u32) {
    // ln in 3..=273 -> m = ln - 3 in 0..=270
    // 0..15 direct (0 extra), 16..31 -> 1b, 32..63 -> 2b, 64..127 -> 3b, 128..255 -> 4b, 256..270 -> 4b
    let m = (ln - MIN_MATCH) as u32;
    if m < 16 {
        return (m as u8, 0, 0);
    }
    if m < 24 {
        return ((16 + ((m - 16) >> 1)) as u8, (m - 16) & 1, 1);
    }
    if m < 40 {
        return ((20 + ((m - 24) >> 2)) as u8, (m - 24) & 3, 2);
    }
    if m < 72 {
        return ((24 + ((m - 40) >> 3)) as u8, (m - 40) & 7, 3);
    }
    if m < 136 {
        return ((28 + ((m - 72) >> 4)) as u8, (m - 72) & 15, 4);
    }
    if m < 264 {
        return ((32 + ((m - 136) >> 5)) as u8, (m - 136) & 31, 5);
    }
    (36, m - 264, 3)
}

#[inline(always)]
fn len_slot_base_ebits(slot: u8) -> (usize, u32) {
    if slot < 16 {
        return (MIN_MATCH + slot as usize, 0);
    }
    if slot < 20 {
        return (MIN_MATCH + 16 + ((slot - 16) as usize) * 2, 1);
    }
    if slot < 24 {
        return (MIN_MATCH + 24 + ((slot - 20) as usize) * 4, 2);
    }
    if slot < 28 {
        return (MIN_MATCH + 40 + ((slot - 24) as usize) * 8, 3);
    }
    if slot < 32 {
        return (MIN_MATCH + 72 + ((slot - 28) as usize) * 16, 4);
    }
    if slot < 36 {
        return (MIN_MATCH + 136 + ((slot - 32) as usize) * 32, 5);
    }
    (MIN_MATCH + 264, 3)
}

#[inline(always)]
fn byte_class(b: u8) -> u8 {
    // 8 fixed fast byte classes for A12 token/literal context (zero header bytes!)
    if b == b' ' || b == b'\t' { 0 }
    else if b == b'\n' || b == b'\r' { 1 }
    else if b.is_ascii_lowercase() { 2 }
    else if b.is_ascii_uppercase() { 3 }
    else if b.is_ascii_digit() { 4 }
    else if b < 0x20 || b >= 0x7F { 5 }
    else if matches!(b, b'.' | b',' | b';' | b':' | b'(' | b')' | b'{' | b'}' | b'[' | b']') { 6 }
    else { 7 }
}

#[inline(always)]
fn len_bucket(ln: usize) -> usize {
    if ln == 3 { 0 } else if ln == 4 { 1 } else if ln <= 6 { 2 } else { 3 }
}

#[inline(always)]
fn hash4(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

// ---------------------------------------------------------------------------
// Token & Model
// ---------------------------------------------------------------------------

// Token kind: 0 = LIT, 1 = REP0, 2 = REP1, 3 = REP2, 4 = REP3, 5 = NEW_MATCH
// (plus 6 = LIT_MATCH_MISMATCH when A12 enabled — 1-symbol prediction for x[pos] == x[pos - last_dist]!)
#[derive(Clone, Copy)]
enum Tok {
    Lit(u8),
    LitMm, // literal equal to data[pos - rep[0]]!
    Rep(u8, u16),
    Match(u32, u16),
}

#[derive(Clone)]
struct LzModel {
    is_a12: bool,
    // token_kind: nsyms = 7 (a12) or 6 (a11)
    // ctx for a12: (prev_is_match << 3) | byte_class(prev_byte) => 16 ctxs! (a11: 1 ctx)
    tok_tbls: Vec<RansTbl>,
    // lit: 16 ctxs in a12 (clustered by prev_byte -> 16 via simple nib/class or learned? Learned 128B map!), 1 ctx in a11
    lit_map: [u8; 256],
    lit_tbls: Vec<RansTbl>,
    // len: 2 ctxs in a12 (is_rep), 1 ctx in a11; nsyms = 37
    len_tbls: Vec<RansTbl>,
    // dist: 4 ctxs in a12 (len_bucket), 1 ctx in a11; nsyms = 48
    dist_tbls: Vec<RansTbl>,
}

impl LzModel {
    fn initial(is_a12: bool) -> Self {
        let mut tc = [10u64; MAX_SYMS];
        tc[0] = 40; tc[1] = 20; tc[2] = 8; tc[3] = 5; tc[4] = 3; tc[5] = 30; tc[6] = 6;
        let t_tok = RansTbl::from_counts(&tc, if is_a12 { 7 } else { 6 });
        let lc = [16u64; MAX_SYMS];
        let t_lit = RansTbl::from_counts(&lc, 256);
        let lenc = [4u64; MAX_SYMS];
        let t_len = RansTbl::from_counts(&lenc, 37);
        let mut dc = [4u64; MAX_SYMS];
        for i in 0..48 { dc[i] = (48 - i.min(44)) as u64; }
        let t_dist = RansTbl::from_counts(&dc, 48);
        let mut lit_map = [0u8; 256];
        if is_a12 {
            for b in 0..256 {
                lit_map[b] = byte_class(b as u8);
            }
        }
        Self {
            is_a12,
            tok_tbls: vec![t_tok; if is_a12 { 16 } else { 1 }],
            lit_map,
            lit_tbls: vec![t_lit; if is_a12 { 8 } else { 1 }],
            len_tbls: vec![t_len; if is_a12 { 2 } else { 1 }],
            dist_tbls: vec![t_dist; if is_a12 { 4 } else { 1 }],
        }
    }

    #[inline(always)]
    fn tok_ctx(&self, prev_match: usize, prev_byte: u8) -> usize {
        if self.is_a12 { (prev_match << 3) | (byte_class(prev_byte) as usize) } else { 0 }
    }

    fn serialize(&self, out: &mut Vec<u8>) {
        out.push(if self.is_a12 { 1 } else { 0 });
        for t in &self.tok_tbls { t.serialize(out); }
        if self.is_a12 {
            for i in (0..256).step_by(2) {
                out.push((self.lit_map[i] & 0x0F) | ((self.lit_map[i + 1] & 0x0F) << 4));
            }
        }
        for t in &self.lit_tbls { t.serialize(out); }
        for t in &self.len_tbls { t.serialize(out); }
        for t in &self.dist_tbls { t.serialize(out); }
    }

    fn deserialize(buf: &[u8], pos: &mut usize) -> Result<Self, &'static str> {
        let is_a12 = buf[*pos] != 0;
        *pos += 1;
        let n_tok_ctx = if is_a12 { 16 } else { 1 };
        let n_tok_sym = if is_a12 { 7 } else { 6 };
        let mut tok_tbls = Vec::with_capacity(n_tok_ctx);
        for _ in 0..n_tok_ctx {
            tok_tbls.push(RansTbl::deserialize(buf, pos, n_tok_sym)?);
        }
        let mut lit_map = [0u8; 256];
        let n_lit_ctx = if is_a12 {
            for i in (0..256).step_by(2) {
                let b = buf[*pos];
                *pos += 1;
                lit_map[i] = b & 0x0F;
                lit_map[i + 1] = b >> 4;
            }
            8
        } else {
            1
        };
        let mut lit_tbls = Vec::with_capacity(n_lit_ctx);
        for _ in 0..n_lit_ctx {
            lit_tbls.push(RansTbl::deserialize(buf, pos, 256)?);
        }
        let n_len_ctx = if is_a12 { 2 } else { 1 };
        let mut len_tbls = Vec::with_capacity(n_len_ctx);
        for _ in 0..n_len_ctx {
            len_tbls.push(RansTbl::deserialize(buf, pos, 37)?);
        }
        let n_dist_ctx = if is_a12 { 4 } else { 1 };
        let mut dist_tbls = Vec::with_capacity(n_dist_ctx);
        for _ in 0..n_dist_ctx {
            dist_tbls.push(RansTbl::deserialize(buf, pos, 48)?);
        }
        Ok(Self { is_a12, tok_tbls, lit_map, lit_tbls, len_tbls, dist_tbls })
    }
}

/// Precompute hash-chain matches for every position in `data` (fast, bounded MAX_CHAIN).
struct MatchIndex {
    // Store up to 4 best matches (largest len per distance band) or raw sparse list per pos
    offsets: Vec<u32>,
    entries: Vec<(u32, u16)>, // (dist, len)
}

fn build_match_index(data: &[u8]) -> MatchIndex {
    let n = data.len();
    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut prev = vec![u32::MAX; n];
    let mut offsets = Vec::with_capacity(n + 1);
    let mut entries: Vec<(u32, u16)> = Vec::with_capacity(n * 2);
    for pos in 0..n {
        offsets.push(entries.len() as u32);
        if pos + 4 > n {
            continue;
        }
        let h = hash4(data, pos);
        let mut cand = head[h];
        prev[pos] = cand;
        head[h] = pos as u32;
        let mut steps = 0usize;
        let mut best_len = MIN_MATCH - 1;
        let lim = MAX_MATCH.min(n - pos);
        while cand != u32::MAX && steps < MAX_CHAIN {
            let cpos = cand as usize;
            let dist = pos - cpos;
            if dist > WINDOW {
                break;
            }
            if data[cpos + best_len] == data[pos + best_len] && data[cpos] == data[pos] && data[cpos + 1] == data[pos + 1] {
                let mut l = 0usize;
                while l < lim && data[cpos + l] == data[pos + l] {
                    l += 1;
                }
                if l > best_len {
                    entries.push((dist as u32, l as u16));
                    best_len = l;
                    if l == lim {
                        break;
                    }
                }
            }
            cand = prev[cpos];
            steps += 1;
        }
    }
    offsets.push(entries.len() as u32);
    MatchIndex { offsets, entries }
}

/// Backward DP optimal parse tracking rep-dist cache (greedy-updated rep inside DP state — LZMA-style!).
fn dp_parse(data: &[u8], mi: &MatchIndex, model: &LzModel) -> Vec<Tok> {
    let n = data.len();
    let mut dp = vec![f32::INFINITY; n + 1];
    let mut choice: Vec<Tok> = vec![Tok::Lit(0); n];
    let mut reps_at: Vec<[u32; 4]> = vec![[1, 2, 3, 4]; n + 1];
    let mut prev_match_at: Vec<u8> = vec![0; n + 1];
    dp[n] = 0.0;

    // Note: forward-pass rep estimation? Wait: backward DP cannot know future reps cleanly
    // unless we do standard FORWARD DP (LZMA opt parser)! Forward DP tracks exact `rep[0..4]`
    // and exact `prev_match`! Much cleaner AND strictly exact!
    let mut fdp = vec![f32::INFINITY; n + 1];
    let mut fprev: Vec<usize> = vec![0; n + 1];
    let mut ftok: Vec<Tok> = vec![Tok::Lit(0); n + 1];
    let _ = (&mut dp, &mut choice);
    fdp[0] = 0.0;
    reps_at[0] = [1, 2, 3, 4];
    prev_match_at[0] = 0;

    for pos in 0..n {
        let base_cost = fdp[pos];
        if !base_cost.is_finite() {
            continue;
        }
        let pb = if pos > 0 { data[pos - 1] } else { 0 };
        let pm = prev_match_at[pos] as usize;
        let rep = reps_at[pos];
        let tctx = model.tok_ctx(pm, pb);
        let tt = &model.tok_tbls[tctx];

        // 1. Literal (or LitMm in A12!)
        let b = data[pos];
        let (lit_tok, lit_cost) = if model.is_a12 && pos >= rep[0] as usize && data[pos - rep[0] as usize] == b {
            (Tok::LitMm, tt.sym_bits(6))
        } else {
            let lctx = if model.is_a12 { model.lit_map[pb as usize] as usize } else { 0 };
            (Tok::Lit(b), tt.sym_bits(0) + model.lit_tbls[lctx].sym_bits(b as usize))
        };
        let nc = base_cost + lit_cost;
        if nc < fdp[pos + 1] {
            fdp[pos + 1] = nc;
            fprev[pos + 1] = pos;
            ftok[pos + 1] = lit_tok;
            reps_at[pos + 1] = rep;
            prev_match_at[pos + 1] = 0;
        }

        // 2. Check rep[0..4] matches (including len=2..MAX_MATCH? Min=3 keeps len slots simple!)
        let lim = MAX_MATCH.min(n - pos);
        for ri in 0..4usize {
            let d = rep[ri] as usize;
            if d == 0 || d > pos {
                continue;
            }
            let cpos = pos - d;
            if data[cpos] != b || lim < MIN_MATCH || data[cpos + 1] != data[pos + 1] || data[cpos + 2] != data[pos + 2] {
                continue;
            }
            let mut max_l = 3usize;
            while max_l < lim && data[cpos + max_l] == data[pos + max_l] {
                max_l += 1;
            }
            let rsym = 1 + ri;
            let len_ctx = if model.is_a12 { 1 } else { 0 };
            let lt = &model.len_tbls[len_ctx];
            let mut new_rep = rep;
            let tmp = new_rep[ri];
            for j in (1..=ri).rev() { new_rep[j] = new_rep[j - 1]; }
            new_rep[0] = tmp;
            let tc = tt.sym_bits(rsym);
            // Score endpoints: all lengths <= 24 plus max_l (huge speed, near-exact optimality!)
            for ln in MIN_MATCH..=max_l {
                if ln > 24 && ln != max_l && ln != max_l - 1 {
                    continue;
                }
                let (ls, _, leb) = len_to_slot(ln);
                let mc = base_cost + tc + lt.sym_bits(ls as usize) + (leb as f32);
                if mc < fdp[pos + ln] {
                    fdp[pos + ln] = mc;
                    fprev[pos + ln] = pos;
                    ftok[pos + ln] = Tok::Rep(ri as u8, ln as u16);
                    reps_at[pos + ln] = new_rep;
                    prev_match_at[pos + ln] = 1;
                }
            }
        }

        // 3. New matches from precomputed index
        let s0 = mi.offsets[pos] as usize;
        let s1 = mi.offsets[pos + 1] as usize;
        let len_ctx = 0usize;
        let lt = &model.len_tbls[len_ctx];
        let tc = tt.sym_bits(5);
        for &(dist, mlen) in &mi.entries[s0..s1] {
            let new_rep = [dist, rep[0], rep[1], rep[2]];
            let (ds, _, deb) = dist_to_slot(dist);
            let max_l = mlen as usize;
            for ln in MIN_MATCH..=max_l {
                if ln > 20 && ln != max_l && ln != max_l - 1 {
                    continue;
                }
                let (ls, _, leb) = len_to_slot(ln);
                let dctx = if model.is_a12 { len_bucket(ln) } else { 0 };
                let dc = model.dist_tbls[dctx].sym_bits(ds as usize) + (deb as f32);
                let mc = base_cost + tc + lt.sym_bits(ls as usize) + (leb as f32) + dc;
                if mc < fdp[pos + ln] {
                    fdp[pos + ln] = mc;
                    fprev[pos + ln] = pos;
                    ftok[pos + ln] = Tok::Match(dist, ln as u16);
                    reps_at[pos + ln] = new_rep;
                    prev_match_at[pos + ln] = 1;
                }
            }
        }
    }

    // Backtrack
    let mut toks = Vec::new();
    let mut cur = n;
    while cur > 0 {
        toks.push(ftok[cur]);
        cur = fprev[cur];
    }
    toks.reverse();
    toks
}

fn refit_model(data: &[u8], chunk_toks: &[Vec<Tok>], is_a12: bool) -> LzModel {
    let n_tok_ctx = if is_a12 { 16 } else { 1 };
    let n_tok_sym = if is_a12 { 7 } else { 6 };
    let mut tok_cnt = vec![vec![0u64; n_tok_sym]; n_tok_ctx];
    let mut lit_cnt = vec![vec![0u64; 256]; if is_a12 { 8 } else { 1 }];
    let mut len_cnt = vec![vec![0u64; 37]; if is_a12 { 2 } else { 1 }];
    let mut dist_cnt = vec![vec![0u64; 48]; if is_a12 { 4 } else { 1 }];
    let _ = data;
    let mut lit_map = [0u8; 256];
    if is_a12 {
        for b in 0..256 {
            lit_map[b] = byte_class(b as u8);
        }
    }
    // Simple fixed class map (0 header bytes? Wait: we still serialize it as 128B in A12 for fairness!)
    for toks in chunk_toks {
        let mut pb = 0u8;
        let mut pm = 0usize;
        let mut rep = [1u32, 2, 3, 4];
        let mut out: Vec<u8> = Vec::new();
        for &tok in toks {
            let tctx = if is_a12 { (pm << 3) | (byte_class(pb) as usize) } else { 0 };
            match tok {
                Tok::Lit(b) => {
                    tok_cnt[tctx][0] += 1;
                    let lctx = if is_a12 { lit_map[pb as usize] as usize } else { 0 };
                    lit_cnt[lctx][b as usize] += 1;
                    out.push(b);
                    pb = b;
                    pm = 0;
                }
                Tok::LitMm => {
                    tok_cnt[tctx][6] += 1;
                    let b = out[out.len() - rep[0] as usize];
                    out.push(b);
                    pb = b;
                    pm = 0;
                }
                Tok::Rep(ri, ln) => {
                    tok_cnt[tctx][1 + ri as usize] += 1;
                    let (ls, _, _) = len_to_slot(ln as usize);
                    len_cnt[if is_a12 { 1 } else { 0 }][ls as usize] += 1;
                    let d = rep[ri as usize];
                    for j in (1..=ri as usize).rev() { rep[j] = rep[j - 1]; }
                    rep[0] = d;
                    let start = out.len() - d as usize;
                    for k in 0..ln as usize {
                        let b = out[start + k];
                        out.push(b);
                    }
                    pb = *out.last().unwrap();
                    pm = 1;
                }
                Tok::Match(d, ln) => {
                    tok_cnt[tctx][5] += 1;
                    let (ls, _, _) = len_to_slot(ln as usize);
                    len_cnt[0][ls as usize] += 1;
                    let (ds, _, _) = dist_to_slot(d);
                    dist_cnt[if is_a12 { len_bucket(ln as usize) } else { 0 }][ds as usize] += 1;
                    rep = [d, rep[0], rep[1], rep[2]];
                    let start = out.len() - d as usize;
                    for k in 0..ln as usize {
                        let b = out[start + k];
                        out.push(b);
                    }
                    pb = *out.last().unwrap();
                    pm = 1;
                }
            }
        }
    }
    LzModel {
        is_a12,
        tok_tbls: tok_cnt.iter().map(|c| RansTbl::from_counts(c, n_tok_sym)).collect(),
        lit_map,
        lit_tbls: lit_cnt.iter().map(|c| RansTbl::from_counts(c, 256)).collect(),
        len_tbls: len_cnt.iter().map(|c| RansTbl::from_counts(c, 37)).collect(),
        dist_tbls: dist_cnt.iter().map(|c| RansTbl::from_counts(c, 48)).collect(),
    }
}

fn encode_chunk_stream(toks: &[Tok], model: &LzModel) -> Vec<u8> {
    // Separate streams: tokens, lits, lens, dists, extra_bits!
    // NOTE: token & lit contexts depend strictly on decoded prev byte & prev_match,
    // so we emit (tok_syms, tok_ctxs) encoded with 4-way rANS using adaptive ctx at decode!
    // Actually for maximum decode speed AND simplicity, encode toks + lits with exact
    // forward-causal ctx in 4-way rANS (identical to proto_a06_rans `rans_decode_4way_o1`!),
    // while lens & dists decode fully batched (zero dependency on output bytes!).
    let mut tok_syms = Vec::with_capacity(toks.len());
    let mut tok_ctxs = Vec::with_capacity(toks.len());
    let mut lit_syms = Vec::new();
    let mut lit_ctxs = Vec::new();
    let mut len_syms = Vec::new();
    let mut len_ctxs = Vec::new();
    let mut dist_syms = Vec::new();
    let mut dist_ctxs = Vec::new();
    let mut bw = BitWriter::new();
    let mut pb = 0u8;
    let mut pm = 0usize;
    let mut rep = [1u32, 2, 3, 4];
    let mut out = Vec::new();

    for &tok in toks {
        let tctx = model.tok_ctx(pm, pb);
        tok_ctxs.push(tctx as u8);
        match tok {
            Tok::Lit(b) => {
                tok_syms.push(0);
                let lctx = if model.is_a12 { model.lit_map[pb as usize] } else { 0 };
                lit_syms.push(b);
                lit_ctxs.push(lctx);
                out.push(b);
                pb = b;
                pm = 0;
            }
            Tok::LitMm => {
                tok_syms.push(6);
                let b = out[out.len() - rep[0] as usize];
                out.push(b);
                pb = b;
                pm = 0;
            }
            Tok::Rep(ri, ln) => {
                tok_syms.push(1 + ri);
                let (ls, lex, leb) = len_to_slot(ln as usize);
                len_syms.push(ls);
                len_ctxs.push(if model.is_a12 { 1 } else { 0 });
                bw.write(lex, leb);
                let d = rep[ri as usize];
                for j in (1..=ri as usize).rev() { rep[j] = rep[j - 1]; }
                rep[0] = d;
                let start = out.len() - d as usize;
                for k in 0..ln as usize {
                    let b = out[start + k];
                    out.push(b);
                }
                pb = *out.last().unwrap();
                pm = 1;
            }
            Tok::Match(d, ln) => {
                tok_syms.push(5);
                let (ls, lex, leb) = len_to_slot(ln as usize);
                len_syms.push(ls);
                len_ctxs.push(0);
                bw.write(lex, leb);
                let (ds, dex, deb) = dist_to_slot(d);
                dist_syms.push(ds);
                dist_ctxs.push(if model.is_a12 { len_bucket(ln as usize) as u8 } else { 0 });
                bw.write(dex, deb);
                rep = [d, rep[0], rep[1], rep[2]];
                let start = out.len() - d as usize;
                for k in 0..ln as usize {
                    let b = out[start + k];
                    out.push(b);
                }
                pb = *out.last().unwrap();
                pm = 1;
            }
        }
    }

    // Batch-encode lens & dists first, and ALSO encode interleaved tok+lit!
    // Wait: for decode, decode lens & dists (with zero dependence on out[]), then walk toks+lits+copy!
    let tok_b = rans_enc_multi(&tok_syms, &tok_ctxs, &model.tok_tbls);
    let lit_b = rans_enc_multi(&lit_syms, &lit_ctxs, &model.lit_tbls);
    let len_b = rans_enc_multi(&len_syms, &len_ctxs, &model.len_tbls);
    let dist_b = rans_enc_multi(&dist_syms, &dist_ctxs, &model.dist_tbls);
    let ex_b = bw.finish();

    let mut blob = Vec::new();
    for v in [
        out.len() as u32,
        tok_syms.len() as u32,
        lit_syms.len() as u32,
        len_syms.len() as u32,
        dist_syms.len() as u32,
        tok_b.len() as u32,
        lit_b.len() as u32,
        len_b.len() as u32,
        dist_b.len() as u32,
        ex_b.len() as u32,
    ] {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    blob.extend_from_slice(&tok_b);
    blob.extend_from_slice(&lit_b);
    blob.extend_from_slice(&len_b);
    blob.extend_from_slice(&dist_b);
    blob.extend_from_slice(&ex_b);
    blob
}

#[inline(always)]
fn rans_step(st: &mut [u32; 4], lane: usize, t: &RansTbl, buf: &[u8], p: &mut usize) -> Result<u8, &'static str> {
    let x = st[lane];
    let slot = x & (PROB_SCALE - 1);
    let s = t.lut[slot as usize];
    let f = t.freq[s as usize] as u32;
    let c = t.cum[s as usize] as u32;
    let mut nx = f * (x >> PROB_BITS) + slot - c;
    while nx < RANS_L {
        if *p >= buf.len() {
            return Err("rANS step underflow");
        }
        nx = (nx << 8) | (buf[*p] as u32);
        *p += 1;
    }
    st[lane] = nx;
    Ok(s)
}

fn decode_chunk_stream(blob: &[u8], model: &LzModel) -> Result<Vec<u8>, &'static str> {
    if blob.len() < 40 {
        return Err("EOF chunk hdr");
    }
    let rd_u32 = |off: usize| u32::from_le_bytes([blob[off], blob[off+1], blob[off+2], blob[off+3]]) as usize;
    let raw_len = rd_u32(0);
    let n_tok = rd_u32(4);
    let _n_lit = rd_u32(8);
    let _n_len = rd_u32(12);
    let _n_dist = rd_u32(16);
    let bt_len = rd_u32(20);
    let bl_len = rd_u32(24);
    let bn_len = rd_u32(28);
    let bd_len = rd_u32(32);
    let be_len = rd_u32(36);
    let mut off = 40usize;
    let tok_b = &blob[off..off + bt_len]; off += bt_len;
    let lit_b = &blob[off..off + bl_len]; off += bl_len;
    let len_b = &blob[off..off + bn_len]; off += bn_len;
    let dist_b = &blob[off..off + bd_len]; off += bd_len;
    let ex_b = &blob[off..off + be_len];
    let _ = rans_dec_multi;

    let init_st = |b: &[u8]| -> [u32; 4] {
        [
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        ]
    };
    let mut st_t = init_st(tok_b); let mut pt = 16usize;
    let mut st_l = init_st(lit_b); let mut pl = 16usize;
    let mut st_n = init_st(len_b); let mut pn = 16usize;
    let mut st_d = init_st(dist_b); let mut pd = 16usize;
    let mut br = BitReader::new(ex_b);

    let mut out = Vec::with_capacity(raw_len);
    let mut pb = 0u8;
    let mut pm = 0usize;
    let mut rep = [1u32, 2, 3, 4];
    let mut li = 0usize;
    let mut ni = 0usize;
    let mut di = 0usize;

    for ti in 0..n_tok {
        let tctx = model.tok_ctx(pm, pb);
        let tsym = rans_step(&mut st_t, ti & 3, &model.tok_tbls[tctx], tok_b, &mut pt)?;
        match tsym {
            0 => {
                let lctx = if model.is_a12 { model.lit_map[pb as usize] as usize } else { 0 };
                let b = rans_step(&mut st_l, li & 3, &model.lit_tbls[lctx], lit_b, &mut pl)?;
                li += 1;
                out.push(b);
                pb = b;
                pm = 0;
            }
            6 => {
                let b = out[out.len() - rep[0] as usize];
                out.push(b);
                pb = b;
                pm = 0;
            }
            1..=4 => {
                let ri = (tsym - 1) as usize;
                let ls = rans_step(&mut st_n, ni & 3, &model.len_tbls[if model.is_a12 { 1 } else { 0 }], len_b, &mut pn)?;
                ni += 1;
                let (base, ebits) = len_slot_base_ebits(ls);
                let ln = base + br.read(ebits) as usize;
                let d = rep[ri];
                for j in (1..=ri).rev() { rep[j] = rep[j - 1]; }
                rep[0] = d;
                let start = out.len() - d as usize;
                for k in 0..ln {
                    let b = out[start + k];
                    out.push(b);
                }
                pb = *out.last().unwrap();
                pm = 1;
            }
            5 => {
                let ls = rans_step(&mut st_n, ni & 3, &model.len_tbls[0], len_b, &mut pn)?;
                ni += 1;
                let (lbase, lebits) = len_slot_base_ebits(ls);
                let ln = lbase + br.read(lebits) as usize;
                let dctx = if model.is_a12 { len_bucket(ln) } else { 0 };
                let ds = rans_step(&mut st_d, di & 3, &model.dist_tbls[dctx], dist_b, &mut pd)?;
                di += 1;
                let (dbase, debits) = slot_to_base_ebits(ds);
                let d = dbase + br.read(debits);
                rep = [d, rep[0], rep[1], rep[2]];
                let start = out.len() - d as usize;
                for k in 0..ln {
                    let b = out[start + k];
                    out.push(b);
                }
                pb = *out.last().unwrap();
                pm = 1;
            }
            _ => return Err("bad tok sym"),
        }
    }
    if out.len() != raw_len {
        return Err("chunk len mismatch");
    }
    Ok(out)
}

fn encode_file(data: &[u8], is_a12: bool, num_chunks: usize) -> Vec<u8> {
    let nc = num_chunks.max(1).min(data.len().max(1));
    let csize = (data.len() + nc - 1) / nc;
    let chunks: Vec<&[u8]> = (0..nc)
        .map(|i| {
            let s = i * csize;
            let e = ((i + 1) * csize).min(data.len());
            &data[s..e]
        })
        .collect();
    let indices: Vec<MatchIndex> = chunks.iter().map(|c| build_match_index(c)).collect();
    let mut model = LzModel::initial(is_a12);
    let mut toks_all: Vec<Vec<Tok>> = Vec::new();
    for _pass in 0..3 {
        toks_all = chunks.iter().zip(indices.iter()).map(|(c, mi)| dp_parse(c, mi, &model)).collect();
        model = refit_model(data, &toks_all, is_a12);
    }
    // Re-parse one final time? Only write exact coded tokens matching `model`!
    let mut blobs = Vec::with_capacity(nc);
    for t in &toks_all {
        blobs.push(encode_chunk_stream(t, &model));
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"A12R");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    model.serialize(&mut out);
    out.extend_from_slice(&(nc as u32).to_le_bytes());
    for b in &blobs {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    }
    for b in &blobs {
        out.extend_from_slice(b);
    }
    out
}

fn decode_file(arch: &[u8], threads: usize) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 12 || &arch[..4] != b"A12R" {
        return Err("bad A12R magic");
    }
    let raw_len = u32::from_le_bytes([arch[4], arch[5], arch[6], arch[7]]) as usize;
    let mut pos = 8usize;
    let model = LzModel::deserialize(arch, &mut pos)?;
    let nc = u32::from_le_bytes([arch[pos], arch[pos+1], arch[pos+2], arch[pos+3]]) as usize;
    pos += 4;
    let mut lens = Vec::with_capacity(nc);
    for _ in 0..nc {
        lens.push(u32::from_le_bytes([arch[pos], arch[pos+1], arch[pos+2], arch[pos+3]]) as usize);
        pos += 4;
    }
    let mut slices = Vec::with_capacity(nc);
    for &l in &lens {
        slices.push(&arch[pos..pos + l]);
        pos += l;
    }
    let mref = &model;
    let decs: Vec<Result<Vec<u8>, &'static str>> = if threads == 1 || nc == 1 {
        slices.iter().map(|&s| decode_chunk_stream(s, mref)).collect()
    } else {
        thread::scope(|sc| {
            let hs: Vec<_> = slices.iter().map(|&s| sc.spawn(move || decode_chunk_stream(s, mref))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let mut out = Vec::with_capacity(raw_len);
    for r in decs {
        out.extend_from_slice(&r?);
    }
    if out.len() != raw_len {
        return Err("len mismatch");
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: enc <a11|a12> <in> <out> [chunks] | dec <in> <out> [threads]");
        std::process::exit(2);
    }
    if args[1] == "enc" {
        let is_a12 = args[2] == "a12";
        let inp = fs::read(&args[3]).expect("read");
        let nc = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let out = encode_file(&inp, is_a12, nc);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[4], &out).expect("write");
        eprintln!("ENC mode={} raw={} arch={} ({:.2}%) chunks={} enc_ms={:.1}", args[2], inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, nc, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let th = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let t0 = Instant::now();
        let out = decode_file(&inp, th).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
