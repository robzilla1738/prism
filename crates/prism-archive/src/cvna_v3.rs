#![forbid(unsafe_code)]
//! Cycle 2 Target 2 (#264): `CVNA v2` — Zero-Schema Columnar CSV Compressor
//!
//! Prior-art / novelty status (#262/#265): **ENGINEERING_ONLY (NO_NOVELTY)**.
//! Credits: RadixZip (Vo & Manku VLDB 2007, US 8,010,510 B1 counsel flag) + PBWT (2014)
//! for zero-perm-bit progressive column sort; ALP (SIGMOD 2024) / BtrBlocks (SIGMOD 2023) /
//! FastLanes (PVLDB 2023) / Parquet DELTA_BINARY_PACKED for exact decimal/timestamp deltas;
//! C-Store/Corra/BtrBlocks for exact functional-dependency & additive cross-column residuals;
//! Oodle Kraken/LZNA for DP+rANS.
//!
//! Zero dataset-specific rules, zero hardcoded schemas/dicts. 100% byte-for-byte reversible.
//! Flat-arena decoder (`ColData`) avoids per-cell heap allocations for fast parallel restore.
//!
//! Usage:
//!   proto_cvna_v2 enc <in.csv> <out.cv2>
//!   proto_cvna_v2 dec <in.cv2> <out.csv>

use std::collections::HashMap;
use std::thread;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 23;
const MAX_SYMS: usize = 256;
const MIN_MATCH: usize = 2;
const MAX_MATCH: usize = 273;
const WINDOW: usize = 512 * 1024;
const HASH_BITS: usize = 18;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_CHAIN: usize = 48;

// ---------------------------------------------------------------------------
// Flat-arena column storage (zero per-cell heap allocations!)
// ---------------------------------------------------------------------------
#[derive(Clone)]
struct ColData {
    data: Vec<u8>,
    offs: Vec<u32>,
}
impl ColData {
    fn with_capacity(m: usize, bytes: usize) -> Self {
        let mut offs = Vec::with_capacity(m + 1);
        offs.push(0);
        Self { data: Vec::with_capacity(bytes), offs }
    }
    #[inline(always)]
    fn push(&mut self, s: &[u8]) {
        self.data.extend_from_slice(s);
        self.offs.push(self.data.len() as u32);
    }
    #[inline(always)]
    fn get(&self, i: usize) -> &[u8] {
        &self.data[self.offs[i] as usize..self.offs[i + 1] as usize]
    }
    #[inline(always)]
    fn len(&self) -> usize {
        self.offs.len() - 1
    }
    fn reorder_from_perm(sorted: &ColData, perm: &[usize]) -> ColData {
        let m = sorted.len();
        let mut lens = vec![0u32; m];
        for i in 0..m {
            lens[perm[i]] = sorted.offs[i + 1] - sorted.offs[i];
        }
        let mut offs = Vec::with_capacity(m + 1);
        offs.push(0);
        let mut acc = 0u32;
        for i in 0..m {
            acc += lens[i];
            offs.push(acc);
        }
        let mut data = vec![0u8; acc as usize];
        for i in 0..m {
            let r = perm[i];
            let dst = offs[r] as usize;
            let src = sorted.get(i);
            data[dst..dst + src.len()].copy_from_slice(src);
        }
        ColData { data, offs }
    }
}

// ---------------------------------------------------------------------------
// Static rANS (12-bit, 4-way interleaved)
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
        let tot: u64 = counts[..nsyms].iter().sum();
        if tot == 0 {
            freq[0] = PROB_SCALE as u16;
            return Self::build(freq, nsyms, Some(0));
        }
        let act: Vec<usize> = (0..nsyms).filter(|&s| counts[s] > 0).collect();
        if act.len() == 1 {
            freq[act[0]] = PROB_SCALE as u16;
            return Self::build(freq, nsyms, Some(act[0] as u8));
        }
        let mut f32 = [0u32; MAX_SYMS];
        let mut sum = 0u32;
        let mut rems = Vec::with_capacity(act.len());
        for &s in &act {
            let num = (counts[s] as u128) * (PROB_SCALE as u128);
            let v = ((num / tot as u128) as u32).max(1);
            f32[s] = v;
            sum += v;
            rems.push(((num % tot as u128) as u64, s));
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
            let mut ex = sum - PROB_SCALE;
            let mut ord = act.clone();
            ord.sort_unstable_by(|&a, &b| f32[b].cmp(&f32[a]).then(a.cmp(&b)));
            while ex > 0 {
                for &s in &ord {
                    if ex == 0 {
                        break;
                    }
                    if f32[s] > 1 {
                        f32[s] -= 1;
                        ex -= 1;
                    }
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
            for j in 0..freq[s] as usize {
                lut[c as usize + j] = s as u8;
            }
            c += freq[s] as u32;
        }
        Self { nsyms, freq, cum, lut, is_const }
    }
    #[inline(always)]
    fn sym_bits(&self, s: usize) -> f32 {
        let f = self.freq[s];
        if f == 0 { 16.0 } else { (PROB_SCALE as f32 / f as f32).log2() }
    }
    fn ser(&self, out: &mut Vec<u8>) {
        if let Some(c) = self.is_const {
            out.push(0xFE);
            out.push(c);
            return;
        }
        let act: Vec<usize> = (0..self.nsyms).filter(|&s| self.freq[s] > 0).collect();
        if self.nsyms == 256 && act.len() > 140 {
            out.push(0xFF);
            for i in (0..256).step_by(2) {
                let a = self.freq[i] as u32;
                let b = self.freq[i + 1] as u32;
                out.push((a & 0xFF) as u8);
                out.push((((a >> 8) & 0x0F) | ((b & 0x0F) << 4)) as u8);
                out.push(((b >> 4) & 0xFF) as u8);
            }
        } else {
            out.push(act.len() as u8);
            for &s in &act {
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
    fn deser(buf: &[u8], pos: &mut usize, nsyms: usize) -> Result<Self, &'static str> {
        let tag = *buf.get(*pos).ok_or("cvn2 table EOF")?;
        *pos += 1;
        let mut freq = [0u16; MAX_SYMS];
        if tag == 0xFE {
            let c = *buf.get(*pos).ok_or("cvn2 const EOF")?;
            *pos += 1;
            if (c as usize) >= nsyms { return Err("cvn2 const sym oob"); }
            freq[c as usize] = PROB_SCALE as u16;
            return Ok(Self::build(freq, nsyms, Some(c)));
        }
        let mut sum = 0u32;
        if tag == 0xFF {
            if nsyms != 256 || pos.checked_add(384).is_none_or(|e| e > buf.len()) {
                return Err("cvn2 dense table EOF");
            }
            for i in (0..256).step_by(2) {
                let b0 = buf[*pos] as u32;
                let b1 = buf[*pos + 1] as u32;
                let b2 = buf[*pos + 2] as u32;
                *pos += 3;
                let a = b0 | ((b1 & 0x0F) << 8);
                let b = (b1 >> 4) | (b2 << 4);
                freq[i] = a as u16;
                freq[i + 1] = b as u16;
                sum += a + b;
            }
        } else {
            for _ in 0..(tag as usize) {
                let s = *buf.get(*pos).ok_or("cvn2 sym EOF")? as usize;
                *pos += 1;
                if s >= nsyms { return Err("cvn2 sym oob"); }
                let lo = *buf.get(*pos).ok_or("cvn2 freq EOF")? as u16;
                *pos += 1;
                let f = if (lo & 0x80) != 0 {
                    let hi = *buf.get(*pos).ok_or("cvn2 freq hi EOF")? as u16;
                    *pos += 1;
                    (lo & 0x7F) | (hi << 7)
                } else {
                    lo
                };
                if f == 0 { return Err("cvn2 zero freq"); }
                freq[s] = f;
                sum += f as u32;
            }
        }
        if sum != PROB_SCALE {
            return Err("Kraft != 4096");
        }
        Ok(Self::build(freq, nsyms, None))
    }
}

fn rans_enc(syms: &[u8], ctxs: &[u8], tbls: &[RansTbl]) -> Vec<u8> {
    let mut rev = Vec::with_capacity(syms.len() / 2 + 16);
    let mut st = [RANS_L; 4];
    for i in (0..syms.len()).rev() {
        let t = &tbls[ctxs[i] as usize];
        let s = syms[i] as usize;
        let f = t.freq[s] as u32;
        let c = t.cum[s] as u32;
        let l = i & 3;
        let mut x = st[l];
        let xm = ((RANS_L >> PROB_BITS) << 8) as u64 * f as u64;
        while (x as u64) >= xm {
            rev.push((x & 0xFF) as u8);
            x >>= 8;
        }
        st[l] = ((x / f) << PROB_BITS) + (x % f) + c;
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
fn rans_step(st: &mut [u32; 4], lane: usize, t: &RansTbl, d: &[u8], p: &mut usize) -> Result<u8, &'static str> {
    let x = st[lane];
    let slot = x & (PROB_SCALE - 1);
    let s = t.lut[slot as usize];
    let f = t.freq[s as usize] as u32;
    let c = t.cum[s as usize] as u32;
    if f == 0 { return Err("rANS zero freq"); }
    let mut nx = f.checked_mul(x >> PROB_BITS).and_then(|v| v.checked_add(slot)).and_then(|v| v.checked_sub(c)).ok_or("rANS overflow")?;
    while nx < RANS_L {
        if *p >= d.len() {
            return Err("rANS EOF");
        }
        nx = (nx << 8) | d[*p] as u32;
        *p += 1;
    }
    st[lane] = nx;
    Ok(s)
}

#[inline(always)]
fn init_rans(x: &[u8]) -> Result<[u32; 4], &'static str> {
    if x.len() < 16 { return Err("rANS init EOF"); }
    Ok([
        u32::from_le_bytes([x[0], x[1], x[2], x[3]]),
        u32::from_le_bytes([x[4], x[5], x[6], x[7]]),
        u32::from_le_bytes([x[8], x[9], x[10], x[11]]),
        u32::from_le_bytes([x[12], x[13], x[14], x[15]]),
    ])
}

// ---------------------------------------------------------------------------
// Bitstream & varints
// ---------------------------------------------------------------------------
#[inline(always)]
fn dist_to_slot(d: u32) -> (u8, u32, u32) {
    let dm = d - 1;
    if dm < 4 {
        return (dm as u8, 0, 0);
    }
    let msb = 31 - dm.leading_zeros();
    (((msb << 1) + ((dm >> (msb - 1)) & 1)) as u8, dm & ((1u32 << (msb - 1)) - 1), msb - 1)
}
#[inline(always)]
fn slot_to_be(s: u8) -> (u32, u32) {
    if s < 4 {
        return (s as u32 + 1, 0);
    }
    let eb = (s as u32 >> 1) - 1;
    (((2 | (s as u32 & 1)) << eb) + 1, eb)
}
#[inline(always)]
fn len_to_slot(ln: usize) -> (u8, u32, u32) {
    let m = (ln - MIN_MATCH) as u32;
    if m < 16 {
        (m as u8, 0, 0)
    } else if m < 24 {
        ((16 + ((m - 16) >> 1)) as u8, (m - 16) & 1, 1)
    } else if m < 40 {
        ((20 + ((m - 24) >> 2)) as u8, (m - 24) & 3, 2)
    } else if m < 72 {
        ((24 + ((m - 40) >> 3)) as u8, (m - 40) & 7, 3)
    } else if m < 136 {
        ((28 + ((m - 72) >> 4)) as u8, (m - 72) & 15, 4)
    } else if m < 264 {
        ((32 + ((m - 136) >> 5)) as u8, (m - 136) & 31, 5)
    } else {
        (36, m - 264, 4)
    }
}
#[inline(always)]
fn len_slot_be(s: u8) -> (usize, u32) {
    if s < 16 {
        (MIN_MATCH + s as usize, 0)
    } else if s < 20 {
        (MIN_MATCH + 16 + (s as usize - 16) * 2, 1)
    } else if s < 24 {
        (MIN_MATCH + 24 + (s as usize - 20) * 4, 2)
    } else if s < 28 {
        (MIN_MATCH + 40 + (s as usize - 24) * 8, 3)
    } else if s < 32 {
        (MIN_MATCH + 72 + (s as usize - 28) * 16, 4)
    } else if s < 36 {
        (MIN_MATCH + 136 + (s as usize - 32) * 32, 5)
    } else {
        (MIN_MATCH + 264, 4)
    }
}

struct BW { b: Vec<u8>, a: u64, n: u32 }
impl BW {
    fn new() -> Self { Self { b: Vec::new(), a: 0, n: 0 } }
    #[inline(always)]
    fn put(&mut self, v: u32, bits: u32) {
        if bits == 0 { return; }
        self.a |= (v as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.b.push((self.a & 0xFF) as u8);
            self.a >>= 8;
            self.n -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 { self.b.push((self.a & 0xFF) as u8); }
        self.b
    }
}
struct BR<'a> { b: &'a [u8], p: usize, a: u64, n: u32 }
impl<'a> BR<'a> {
    fn new(b: &'a [u8]) -> Self { Self { b, p: 0, a: 0, n: 0 } }
    #[inline(always)]
    fn get(&mut self, bits: u32) -> u32 {
        if bits == 0 { return 0; }
        while self.n < bits {
            let x = if self.p < self.b.len() {
                let v = self.b[self.p];
                self.p += 1;
                v
            } else {
                0
            };
            self.a |= (x as u64) << self.n;
            self.n += 8;
        }
        let v = (self.a & ((1u64 << bits) - 1)) as u32;
        self.a >>= bits;
        self.n -= bits;
        v
    }
}

#[inline(always)]
fn put_uvarint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push(((v & 0x7F) | 0x80) as u8);
        v >>= 7;
    }
    out.push(v as u8);
}
#[inline(always)]
fn get_uvarint(b: &[u8], p: &mut usize) -> usize {
    let mut v = 0usize;
    let mut sh = 0u32;
    loop {
        let Some(&x) = b.get(*p) else { return v; };
        *p += 1;
        if sh < usize::BITS {
            v |= ((x & 0x7F) as usize).wrapping_shl(sh);
        }
        if (x & 0x80) == 0 || sh >= 63 { return v; }
        sh += 7;
    }
}

// Fast compact signed-i128 stream: 1-byte tag for [-120..+120] + separate LE byte planes!
fn enc_i128_deltas(vals: &[i128]) -> Vec<u8> {
    let mut tags = Vec::with_capacity(vals.len());
    let mut b16_0 = Vec::new(); let mut b16_1 = Vec::new();
    let mut b32 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut b64 = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut b128 = Vec::new();
    for &d in vals {
        if d >= -120 && d <= 120 {
            tags.push((d + 120) as u8);
        } else if d >= i16::MIN as i128 && d <= i16::MAX as i128 {
            tags.push(241);
            let bs = (d as i16).to_le_bytes();
            b16_0.push(bs[0]); b16_1.push(bs[1]);
        } else if d >= i32::MIN as i128 && d <= i32::MAX as i128 {
            tags.push(242);
            let bs = (d as i32).to_le_bytes();
            for j in 0..4 { b32[j].push(bs[j]); }
        } else if d >= i64::MIN as i128 && d <= i64::MAX as i128 {
            tags.push(243);
            let bs = (d as i64).to_le_bytes();
            for j in 0..8 { b64[j].push(bs[j]); }
        } else {
            tags.push(244);
            b128.extend_from_slice(&d.to_le_bytes());
        }
    }
    let raw_planes: [&[u8]; 16] = [
        &tags, &b16_0, &b16_1,
        &b32[0], &b32[1], &b32[2], &b32[3],
        &b64[0], &b64[1], &b64[2], &b64[3], &b64[4], &b64[5], &b64[6], &b64[7],
        &b128,
    ];
    let mut mask = 0u16;
    let mut non_empty: Vec<Vec<u8>> = Vec::new();
    for (i, pl) in raw_planes.iter().enumerate() {
        if !pl.is_empty() {
            mask |= 1u16 << i;
            non_empty.push(enc_best(pl));
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(&mask.to_le_bytes());
    for p in &non_empty { put_uvarint(&mut out, p.len()); }
    for p in &non_empty { out.extend_from_slice(p); }
    out
}

fn dec_i128_deltas(buf: &[u8], m: usize) -> Result<Vec<i128>, &'static str> {
    if buf.len() < 2 { return Err("delta hdr EOF"); }
    let mask = u16::from_le_bytes([buf[0], buf[1]]);
    let mut p = 2;
    let mut lens = [0usize; 16];
    for i in 0..16 {
        if (mask & (1u16 << i)) != 0 { lens[i] = get_uvarint(buf, &mut p); }
    }
    let mut parts: Vec<Vec<u8>> = Vec::with_capacity(16);
    for i in 0..16 {
        if (mask & (1u16 << i)) != 0 {
            let end = p.checked_add(lens[i]).ok_or("delta len overflow")?;
            let sl = buf.get(p..end).ok_or("delta part EOF")?;
            parts.push(dec_best(sl)?);
            p = end;
        } else {
            parts.push(Vec::new());
        }
    }
    let tags = &parts[0];
    if tags.len() != m { return Err("delta tag len"); }
    let (mut p16, mut p32, mut p64, mut p128) = (0usize, 0usize, 0usize, 0usize);
    let mut out = Vec::with_capacity(m);
    for &t in tags {
        if t <= 240 {
            out.push(t as i128 - 120);
        } else if t == 241 {
            let a = *parts[1].get(p16).ok_or("d16 EOF")?;
            let b = *parts[2].get(p16).ok_or("d16 EOF")?;
            p16 += 1;
            out.push(i16::from_le_bytes([a, b]) as i128);
        } else if t == 242 {
            let v = i32::from_le_bytes([
                *parts[3].get(p32).ok_or("d32 EOF")?,
                *parts[4].get(p32).ok_or("d32 EOF")?,
                *parts[5].get(p32).ok_or("d32 EOF")?,
                *parts[6].get(p32).ok_or("d32 EOF")?,
            ]) as i128;
            p32 += 1;
            out.push(v);
        } else if t == 243 {
            let mut bs = [0u8; 8];
            for j in 0..8 { bs[j] = *parts[7 + j].get(p64).ok_or("d64 EOF")?; }
            p64 += 1;
            out.push(i64::from_le_bytes(bs) as i128);
        } else if t == 244 {
            let end = p128.checked_add(16).ok_or("d128 overflow")?;
            let sl = parts[15].get(p128..end).ok_or("d128 EOF")?;
            let mut bs = [0u8; 16];
            bs.copy_from_slice(sl);
            p128 = end;
            out.push(i128::from_le_bytes(bs));
        } else {
            return Err("bad delta tag");
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Byte-stream entropy backends: o0, RLE0+o0, A12, o1 (top-31 ctx), o1-full(<=256? no, o1-32!)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
enum Tok { Lit(u8), LitMm, Rep(u8, u16), Match(u32, u16) }

fn enc_o0(d: &[u8]) -> Vec<u8> {
    let mut c = [0u64; 256];
    for &b in d { c[b as usize] += 1; }
    let t = RansTbl::from_counts(&c, 256);
    let mut out = vec![0u8];
    t.ser(&mut out);
    let body = rans_enc(d, &vec![0; d.len()], &[t]);
    out.extend_from_slice(&(d.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn enc_rle0(d: &[u8]) -> Vec<u8> {
    let mut sy = Vec::with_capacity(d.len());
    let mut rn = Vec::new();
    let mut i = 0;
    while i < d.len() {
        if d[i] == 0 {
            let mut j = i + 1;
            while j < d.len() && d[j] == 0 { j += 1; }
            let mut rem = j - i;
            while rem > 0 {
                let tk = rem.min(256);
                sy.push(0);
                rn.push((tk - 1) as u8);
                rem -= tk;
            }
            i = j;
        } else {
            sy.push(d[i]);
            i += 1;
        }
    }
    let mut c1 = [0u64; 256];
    for &b in &sy { c1[b as usize] += 1; }
    let mut c2 = [0u64; 256];
    for &b in &rn { c2[b as usize] += 1; }
    let t1 = RansTbl::from_counts(&c1, 256);
    let t2 = RansTbl::from_counts(&c2, 256);
    let b1 = rans_enc(&sy, &vec![0; sy.len()], &[t1.clone()]);
    let b2 = if rn.is_empty() { Vec::new() } else { rans_enc(&rn, &vec![0; rn.len()], &[t2.clone()]) };
    let mut out = vec![1u8];
    t1.ser(&mut out);
    t2.ser(&mut out);
    for v in [d.len(), sy.len(), rn.len(), b1.len(), b2.len()] {
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
    out.extend_from_slice(&b1);
    out.extend_from_slice(&b2);
    out
}

fn enc_o1(d: &[u8]) -> Vec<u8> {
    // Top-31 previous byte symbols get dedicated context 0..30; all others share context 31.
    // Charges 100% of ctx map (32 B) + all 32 sparse tables!
    let mut fc = [0u64; 256];
    for &b in d { fc[b as usize] += 1; }
    let mut ord: Vec<usize> = (0..256).filter(|&s| fc[s] > 0).collect();
    ord.sort_unstable_by(|&a, &b| fc[b].cmp(&fc[a]));
    let nctx = ord.len().min(31) + 1;
    let mut cmap = [0u8; 256];
    let mut top = Vec::with_capacity(nctx - 1);
    for b in 0..256 { cmap[b] = (nctx - 1) as u8; }
    for (ci, &s) in ord.iter().take(nctx - 1).enumerate() {
        cmap[s] = ci as u8;
        top.push(s as u8);
    }
    let mut ctxs = Vec::with_capacity(d.len());
    let mut cnts = vec![[0u64; 256]; nctx];
    let mut prev = 0u8;
    for &b in d {
        let c = cmap[prev as usize];
        ctxs.push(c);
        cnts[c as usize][b as usize] += 1;
        prev = b;
    }
    let tbls: Vec<RansTbl> = (0..nctx).map(|c| RansTbl::from_counts(&cnts[c], 256)).collect();
    let body = rans_enc(d, &ctxs, &tbls);
    let mut out = vec![5u8, top.len() as u8];
    out.extend_from_slice(&top);
    for t in &tbls { t.ser(&mut out); }
    out.extend_from_slice(&(d.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn enc_a12(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut head4 = vec![u32::MAX; HASH_SIZE];
    let mut prev4 = vec![u32::MAX; n];
    let mut head2 = vec![u32::MAX; 65536];
    let mut offsets = Vec::with_capacity(n + 1);
    let mut entries: Vec<(u32, u16)> = Vec::with_capacity(n * 2);
    for pos in 0..n {
        offsets.push(entries.len() as u32);
        if pos + 2 <= n {
            let k2 = ((data[pos] as usize) << 8) | data[pos + 1] as usize;
            let c2 = head2[k2];
            head2[k2] = pos as u32;
            if c2 != u32::MAX && pos - c2 as usize <= 512 {
                let lim = MAX_MATCH.min(n - pos);
                let mut l = 2;
                while l < lim && data[c2 as usize + l] == data[pos + l] { l += 1; }
                entries.push(((pos - c2 as usize) as u32, l as u16));
            }
        }
        if pos + 4 <= n {
            let v = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
            let h = (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize;
            let mut c = head4[h];
            prev4[pos] = c;
            head4[h] = pos as u32;
            let mut st = 0;
            let mut bl = 3;
            let lim = MAX_MATCH.min(n - pos);
            while c != u32::MAX && st < MAX_CHAIN {
                let cp = c as usize;
                let d = pos - cp;
                if d > WINDOW { break; }
                if data[cp + bl] == data[pos + bl] && data[cp] == data[pos] && data[cp + 1] == data[pos + 1] {
                    let mut l = 0;
                    while l < lim && data[cp + l] == data[pos + l] { l += 1; }
                    if l > bl {
                        entries.push((d as u32, l as u16));
                        bl = l;
                        if l == lim { break; }
                    }
                }
                c = prev4[cp];
                st += 1;
            }
        }
    }
    offsets.push(entries.len() as u32);
    let mut tok_t = vec![RansTbl::from_counts(&[40, 20, 8, 5, 3, 30, 6], 7); 2];
    let mut lit_t = RansTbl::from_counts(&[16u64; 256], 256);
    let mut len_t = vec![RansTbl::from_counts(&[4u64; 37], 37); 2];
    let mut dst_t = vec![RansTbl::from_counts(&(0..48).map(|i| (48 - i.min(44)) as u64).collect::<Vec<_>>(), 48); 2];
    let mut toks = Vec::new();
    for _ in 0..2 {
        let mut fdp = vec![f32::INFINITY; n + 1];
        let mut fprev = vec![0usize; n + 1];
        let mut ftok = vec![Tok::Lit(0); n + 1];
        let mut reps = vec![[1u32, 2, 3, 4]; n + 1];
        let mut pma = vec![0u8; n + 1];
        fdp[0] = 0.0;
        for pos in 0..n {
            let base = fdp[pos];
            if !base.is_finite() { continue; }
            let rep = reps[pos];
            let tt = &tok_t[pma[pos] as usize];
            let b = data[pos];
            let (lt, lc) = if pos >= rep[0] as usize && data[pos - rep[0] as usize] == b {
                (Tok::LitMm, tt.sym_bits(6))
            } else {
                (Tok::Lit(b), tt.sym_bits(0) + lit_t.sym_bits(b as usize))
            };
            if base + lc < fdp[pos + 1] {
                fdp[pos + 1] = base + lc; fprev[pos + 1] = pos; ftok[pos + 1] = lt; reps[pos + 1] = rep; pma[pos + 1] = 0;
            }
            let lim = MAX_MATCH.min(n - pos);
            if lim >= MIN_MATCH {
                for ri in 0..4usize {
                    let d = rep[ri] as usize;
                    if d == 0 || d > pos { continue; }
                    let cp = pos - d;
                    if data[cp] != b || data[cp + 1] != data[pos + 1] { continue; }
                    let mut ml = 2;
                    while ml < lim && data[cp + ml] == data[pos + ml] { ml += 1; }
                    let mut nr = rep;
                    let tmp = nr[ri];
                    for j in (1..=ri).rev() { nr[j] = nr[j - 1]; }
                    nr[0] = tmp;
                    let tc = tt.sym_bits(1 + ri);
                    for ln in MIN_MATCH..=ml {
                        if ln > 16 && ln != ml && ln != ml - 1 { continue; }
                        let (ls, _, leb) = len_to_slot(ln);
                        let mc = base + tc + len_t[1].sym_bits(ls as usize) + leb as f32;
                        if mc < fdp[pos + ln] {
                            fdp[pos + ln] = mc; fprev[pos + ln] = pos; ftok[pos + ln] = Tok::Rep(ri as u8, ln as u16); reps[pos + ln] = nr; pma[pos + ln] = 1;
                        }
                    }
                }
            }
            let tc = tt.sym_bits(5);
            for &(d, ml0) in &entries[offsets[pos] as usize..offsets[pos + 1] as usize] {
                let nr = [d, rep[0], rep[1], rep[2]];
                let (ds, _, deb) = dist_to_slot(d);
                let ml = ml0 as usize;
                for ln in MIN_MATCH..=ml {
                    if ln > 16 && ln != ml && ln != ml - 1 { continue; }
                    let (ls, _, leb) = len_to_slot(ln);
                    let mc = base + tc + len_t[0].sym_bits(ls as usize) + leb as f32 + dst_t[if ln <= 3 { 0 } else { 1 }].sym_bits(ds as usize) + deb as f32;
                    if mc < fdp[pos + ln] {
                        fdp[pos + ln] = mc; fprev[pos + ln] = pos; ftok[pos + ln] = Tok::Match(d, ln as u16); reps[pos + ln] = nr; pma[pos + ln] = 1;
                    }
                }
            }
        }
        toks.clear();
        let mut cur = n;
        while cur > 0 { toks.push(ftok[cur]); cur = fprev[cur]; }
        toks.reverse();
        let mut tcnt = [[0u64; 7]; 2];
        let mut lcnt = [0u64; 256];
        let mut ncnt = [[0u64; 37]; 2];
        let mut dcnt = [[0u64; 48]; 2];
        let mut pm = 0usize;
        let mut rep = [1u32, 2, 3, 4];
        for &tk in &toks {
            match tk {
                Tok::Lit(b) => { tcnt[pm][0] += 1; lcnt[b as usize] += 1; pm = 0; }
                Tok::LitMm => { tcnt[pm][6] += 1; pm = 0; }
                Tok::Rep(ri, ln) => {
                    tcnt[pm][1 + ri as usize] += 1;
                    ncnt[1][len_to_slot(ln as usize).0 as usize] += 1;
                    let d = rep[ri as usize];
                    for j in (1..=ri as usize).rev() { rep[j] = rep[j - 1]; }
                    rep[0] = d;
                    pm = 1;
                }
                Tok::Match(d, ln) => {
                    tcnt[pm][5] += 1;
                    ncnt[0][len_to_slot(ln as usize).0 as usize] += 1;
                    dcnt[if ln <= 3 { 0 } else { 1 }][dist_to_slot(d).0 as usize] += 1;
                    rep = [d, rep[0], rep[1], rep[2]];
                    pm = 1;
                }
            }
        }
        tok_t = vec![RansTbl::from_counts(&tcnt[0], 7), RansTbl::from_counts(&tcnt[1], 7)];
        lit_t = RansTbl::from_counts(&lcnt, 256);
        len_t = vec![RansTbl::from_counts(&ncnt[0], 37), RansTbl::from_counts(&ncnt[1], 37)];
        dst_t = vec![RansTbl::from_counts(&dcnt[0], 48), RansTbl::from_counts(&dcnt[1], 48)];
    }
    let mut ts = Vec::new();
    let mut tc = Vec::new();
    let mut ls = Vec::new();
    let mut l_ctx = Vec::new();
    let mut ns = Vec::new();
    let mut nc = Vec::new();
    let mut ds = Vec::new();
    let mut dc = Vec::new();
    let mut bw = BW::new();
    let mut pm = 0usize;
    let mut rep = [1u32, 2, 3, 4];
    let mut prev_b = 0u8;
    for &tk in &toks {
        tc.push(pm as u8);
        match tk {
            Tok::Lit(b) => { ts.push(0); ls.push(b); l_ctx.push(prev_b); prev_b = b; pm = 0; }
            Tok::LitMm => { ts.push(6); pm = 0; }
            Tok::Rep(ri, ln) => {
                ts.push(1 + ri);
                let (s, ex, eb) = len_to_slot(ln as usize);
                ns.push(s); nc.push(1); bw.put(ex, eb);
                let d = rep[ri as usize];
                for j in (1..=ri as usize).rev() { rep[j] = rep[j - 1]; }
                rep[0] = d;
                pm = 1;
            }
            Tok::Match(d, ln) => {
                ts.push(5);
                let (s, ex, eb) = len_to_slot(ln as usize);
                ns.push(s); nc.push(0); bw.put(ex, eb);
                let (ds0, dex, deb) = dist_to_slot(d);
                ds.push(ds0); dc.push(if ln <= 3 { 0 } else { 1 }); bw.put(dex, deb);
                rep = [d, rep[0], rep[1], rep[2]];
                pm = 1;
            }
        }
    }
    let _ = l_ctx;
    let tb = rans_enc(&ts, &tc, &tok_t);
    let lb = rans_enc(&ls, &vec![0; ls.len()], &[lit_t.clone()]);
    let nb = rans_enc(&ns, &nc, &len_t);
    let db = rans_enc(&ds, &dc, &dst_t);
    let eb = bw.finish();
    let mut out = vec![2u8];
    for t in &tok_t { t.ser(&mut out); }
    lit_t.ser(&mut out);
    for t in &len_t { t.ser(&mut out); }
    for t in &dst_t { t.ser(&mut out); }
    for v in [n, ts.len(), tb.len(), lb.len(), nb.len(), db.len(), eb.len()] {
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
    out.extend_from_slice(&tb);
    out.extend_from_slice(&lb);
    out.extend_from_slice(&nb);
    out.extend_from_slice(&db);
    out.extend_from_slice(&eb);
    out
}

fn enc_best(d: &[u8]) -> Vec<u8> {
    if d.is_empty() { return vec![3u8]; }
    let a = enc_o0(d);
    let b = enc_rle0(d);
    let mut best = if b.len() < a.len() { b } else { a };
    if d.len() >= 256 {
        let o1 = enc_o1(d);
        if o1.len() < best.len() { best = o1; }
    }
    if d.len() >= 128 {
        let c = enc_a12(d);
        if c.len() < best.len() { best = c; }
    }
    if 5 + d.len() < best.len() {
        let mut r = vec![4u8];
        r.extend_from_slice(&(d.len() as u32).to_le_bytes());
        r.extend_from_slice(d);
        return r;
    }
    best
}

fn dec_best(buf: &[u8]) -> Result<Vec<u8>, &'static str> {
    let tag = *buf.first().ok_or("dec_best empty")?;
    let rd_checked = |o: usize| -> Result<usize, &'static str> {
        let e = o.checked_add(4).ok_or("u32 overflow")?;
        let s = buf.get(o..e).ok_or("u32 EOF")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    const MAX_STREAM: usize = 64 * 1024 * 1024;
    match tag {
        3 => Ok(Vec::new()),
        4 => {
            let n = rd_checked(1)?;
            let end = 5usize.checked_add(n).ok_or("raw overflow")?;
            Ok(buf.get(5..end).ok_or("raw EOF")?.to_vec())
        }
        0 => {
            let mut p = 1;
            let t = RansTbl::deser(buf, &mut p, 256)?;
            let n = rd_checked(p)?;
            p += 4;
            if n > MAX_STREAM { return Err("o0 cap"); }
            let d = buf.get(p..).ok_or("o0 EOF")?;
            let mut st = init_rans(d)?;
            let mut dp = 16;
            let mut out = vec![0u8; n];
            for i in 0..n { out[i] = rans_step(&mut st, i & 3, &t, d, &mut dp)?; }
            Ok(out)
        }
        1 => {
            let mut p = 1;
            let t1 = RansTbl::deser(buf, &mut p, 256)?;
            let t2 = RansTbl::deser(buf, &mut p, 256)?;
            let target = rd_checked(p)?; let n1 = rd_checked(p + 4)?; let n2 = rd_checked(p + 8)?;
            let l1 = rd_checked(p + 12)?; let l2 = rd_checked(p + 16)?;
            p += 20;
            if target > MAX_STREAM || n1 > target || n2 > target { return Err("rle0 cap"); }
            let e1 = p.checked_add(l1).ok_or("rle0 overflow")?;
            let e2 = e1.checked_add(l2).ok_or("rle0 overflow")?;
            let b1 = buf.get(p..e1).ok_or("rle0 b1 EOF")?;
            let b2 = buf.get(e1..e2).ok_or("rle0 b2 EOF")?;
            let mut s1 = init_rans(b1)?; let mut p1 = 16;
            let mut sy = vec![0u8; n1];
            for i in 0..n1 { sy[i] = rans_step(&mut s1, i & 3, &t1, b1, &mut p1)?; }
            let rn = if n2 == 0 {
                Vec::new()
            } else {
                let mut s2 = init_rans(b2)?; let mut p2 = 16;
                let mut v = vec![0u8; n2];
                for i in 0..n2 { v[i] = rans_step(&mut s2, i & 3, &t2, b2, &mut p2)?; }
                v
            };
            let mut out = Vec::with_capacity(target);
            let mut rp = 0;
            for b in sy {
                if b == 0 {
                    let cnt = *rn.get(rp).ok_or("rle0 rn EOF")? as usize + 1;
                    rp += 1;
                    if out.len().saturating_add(cnt) > target { return Err("rle0 overflow"); }
                    out.resize(out.len() + cnt, 0);
                } else {
                    if out.len() >= target { return Err("rle0 lit overflow"); }
                    out.push(b);
                }
            }
            if out.len() != target { return Err("rle0 len"); }
            Ok(out)
        }
        5 => {
            let nt = *buf.get(1).ok_or("o1 hdr EOF")? as usize;
            let mut p: usize = 2;
            let nctx = nt + 1;
            if p.checked_add(nt).is_none_or(|e| e > buf.len()) { return Err("o1 cmap EOF"); }
            let mut cmap = [nt as u8; 256];
            for ci in 0..nt { cmap[buf[p + ci] as usize] = ci as u8; }
            p += nt;
            let mut tbls = Vec::with_capacity(nctx);
            for _ in 0..nctx { tbls.push(RansTbl::deser(buf, &mut p, 256)?); }
            let n = rd_checked(p)?;
            p += 4;
            if n > MAX_STREAM { return Err("o1 cap"); }
            let d = buf.get(p..).ok_or("o1 EOF")?;
            let mut st = init_rans(d)?;
            let mut dp = 16;
            let mut out = vec![0u8; n];
            let mut prev = 0u8;
            for i in 0..n {
                let c = cmap[prev as usize] as usize;
                let b = rans_step(&mut st, i & 3, &tbls[c], d, &mut dp)?;
                out[i] = b;
                prev = b;
            }
            Ok(out)
        }
        2 => {
            let mut p = 1;
            let tok_t = [RansTbl::deser(buf, &mut p, 7)?, RansTbl::deser(buf, &mut p, 7)?];
            let lit_t = RansTbl::deser(buf, &mut p, 256)?;
            let len_t = [RansTbl::deser(buf, &mut p, 37)?, RansTbl::deser(buf, &mut p, 37)?];
            let dst_t = [RansTbl::deser(buf, &mut p, 48)?, RansTbl::deser(buf, &mut p, 48)?];
            let raw_len = rd_checked(p)?; let ntok = rd_checked(p + 4)?;
            let tl = rd_checked(p + 8)?; let ll = rd_checked(p + 12)?;
            let nl = rd_checked(p + 16)?; let dl = rd_checked(p + 20)?; let el = rd_checked(p + 24)?;
            p += 28;
            if raw_len > MAX_STREAM || ntok > raw_len { return Err("a12 cap"); }
            let take = |pos: &mut usize, ln: usize| -> Result<&[u8], &'static str> {
                let e = pos.checked_add(ln).ok_or("a12 overflow")?;
                let s = buf.get(*pos..e).ok_or("a12 EOF")?;
                *pos = e; Ok(s)
            };
            let tb = take(&mut p, tl)?; let lb = take(&mut p, ll)?;
            let nb = take(&mut p, nl)?; let db = take(&mut p, dl)?; let eb = take(&mut p, el)?;
            let mut st_t = init_rans(tb)?; let mut pt = 16;
            let mut st_l = init_rans(lb)?; let mut pl = 16;
            let mut st_n = init_rans(nb)?; let mut pn = 16;
            let mut st_d = init_rans(db)?; let mut pd = 16;
            let mut br = BR::new(eb);
            let mut out = Vec::with_capacity(raw_len);
            let mut pm = 0usize;
            let mut rep = [1u32, 2, 3, 4];
            let (mut li, mut ni, mut di) = (0usize, 0usize, 0usize);
            for ti in 0..ntok {
                match rans_step(&mut st_t, ti & 3, &tok_t[pm], tb, &mut pt)? {
                    0 => {
                        let b = rans_step(&mut st_l, li & 3, &lit_t, lb, &mut pl)?; li += 1;
                        if out.len() >= raw_len { return Err("a12 lit oob"); }
                        out.push(b); pm = 0;
                    }
                    6 => {
                        let d = rep[0] as usize;
                        if d == 0 || d > out.len() || out.len() >= raw_len { return Err("a12 litmm oob"); }
                        let b = out[out.len() - d]; out.push(b); pm = 0;
                    }
                    ts @ 1..=4 => {
                        let ri = (ts - 1) as usize;
                        let ls = rans_step(&mut st_n, ni & 3, &len_t[1], nb, &mut pn)?; ni += 1;
                        if ls > 36 { return Err("a12 ls oob"); }
                        let (b0, eb0) = len_slot_be(ls);
                        let ln = b0 + br.get(eb0) as usize;
                        let d = rep[ri];
                        if d == 0 || d as usize > out.len() || out.len().saturating_add(ln) > raw_len { return Err("a12 rep oob"); }
                        for j in (1..=ri).rev() { rep[j] = rep[j - 1]; }
                        rep[0] = d;
                        let st = out.len() - d as usize;
                        for k in 0..ln { let x = out[st + k]; out.push(x); }
                        pm = 1;
                    }
                    5 => {
                        let ls = rans_step(&mut st_n, ni & 3, &len_t[0], nb, &mut pn)?; ni += 1;
                        if ls > 36 { return Err("a12 ls oob"); }
                        let (b0, eb0) = len_slot_be(ls);
                        let ln = b0 + br.get(eb0) as usize;
                        let ds = rans_step(&mut st_d, di & 3, &dst_t[usize::from(ln > 3)], db, &mut pd)?; di += 1;
                        if ds >= 48 { return Err("a12 ds oob"); }
                        let (db0, deb) = slot_to_be(ds);
                        let d = db0.saturating_add(br.get(deb));
                        if d == 0 || d as usize > out.len() || out.len().saturating_add(ln) > raw_len { return Err("a12 m oob"); }
                        rep = [d, rep[0], rep[1], rep[2]];
                        let st = out.len() - d as usize;
                        for k in 0..ln { let x = out[st + k]; out.push(x); }
                        pm = 1;
                    }
                    _ => return Err("tok"),
                }
            }
            if out.len() != raw_len { return Err("a12 len"); }
            Ok(out)
        }
        _ => Err("bad enc_best tag"),
    }
}

// ---------------------------------------------------------------------------
// Stack-buffer exact decimal / prefix-decimal / ISO-8601 parsing & formatting
// ---------------------------------------------------------------------------
const POW10: [i128; 10] = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000];

#[inline(always)]
fn write_u128_stack(mut v: u128, buf: &mut [u8; 40]) -> usize {
    if v == 0 { buf[39] = b'0'; return 39; }
    let mut i = 40;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    i
}

#[inline(always)]
fn minimal_nfrac(val: i128, max_sc: u8) -> u8 {
    if max_sc == 0 { return 0; }
    let mut fp = val.unsigned_abs() % (POW10[max_sc as usize] as u128);
    if fp == 0 { return 0; }
    let mut nf = max_sc;
    while nf > 0 && fp % 10 == 0 { fp /= 10; nf -= 1; }
    nf
}

// Parses decimal with 0..=max_sc fractional digits, returns (scaled_val, nfrac_0_to_max_sc).
fn parse_dec_var(cell: &[u8], max_sc: u8) -> Option<(i128, u8)> {
    if cell.is_empty() || cell.len() > 30 { return None; }
    let (neg, body) = if cell[0] == b'-' { (true, &cell[1..]) } else { (false, cell) };
    if body.is_empty() { return None; }
    let (ip, fp, nf) = if let Some(dot) = body.iter().position(|&b| b == b'.') {
        let f = &body[dot + 1..];
        if f.is_empty() || f.len() > max_sc as usize { return None; }
        (&body[..dot], f, f.len() as u8)
    } else {
        (body, &[][..], 0u8)
    };
    if ip.is_empty() || (ip.len() > 1 && ip[0] == b'0') { return None; }
    let mut mag: i128 = 0;
    for &b in ip {
        if !b.is_ascii_digit() { return None; }
        mag = mag.checked_mul(10)?.checked_add((b - b'0') as i128)?;
    }
    if max_sc > 0 {
        mag = mag.checked_mul(POW10[max_sc as usize])?;
    }
    if !fp.is_empty() {
        let mut fmag: i128 = 0;
        for &b in fp {
            if !b.is_ascii_digit() { return None; }
            fmag = fmag.checked_mul(10)?.checked_add((b - b'0') as i128)?;
        }
        mag = mag.checked_add(fmag.checked_mul(POW10[(max_sc - nf) as usize])?)?;
    }
    if neg && mag == 0 { return None; }
    Some((if neg { -mag } else { mag }, nf))
}

#[inline(always)]
fn fmt_dec_var(val: i128, max_sc: u8, nf: u8, out: &mut Vec<u8>) {
    if val == i128::MIN { return; }
    let neg = val < 0;
    let mag = if neg { (-val) as u128 } else { val as u128 };
    if neg { out.push(b'-'); }
    let mut buf = [0u8; 40];
    if max_sc == 0 {
        let st = write_u128_stack(mag, &mut buf);
        out.extend_from_slice(&buf[st..]);
        return;
    }
    let mul = POW10[max_sc as usize] as u128;
    let ip = mag / mul;
    let st = write_u128_stack(ip, &mut buf);
    out.extend_from_slice(&buf[st..]);
    if nf > 0 {
        out.push(b'.');
        let fp = (mag % mul) / (POW10[(max_sc - nf) as usize] as u128);
        let fst = write_u128_stack(fp, &mut buf);
        let digits = 40 - fst;
        for _ in digits..(nf as usize) { out.push(b'0'); }
        out.extend_from_slice(&buf[fst..]);
    }
}

fn detect_pref_and_scale(vals: &[&[u8]]) -> Option<(Vec<u8>, u8)> {
    // Detect optional constant ASCII non-digit prefix (e.g. "Q", "$", etc., length 0..=8) + max_sc (0..=6)!
    let mut non_empty: Vec<&[u8]> = vals.iter().copied().filter(|v| !v.is_empty()).take(512).collect();
    if non_empty.len() < 16 { return None; }
    // Check prefix of non-digits/non-minus shared by >=80% of sample
    let mut pref: Vec<u8> = Vec::new();
    let f0 = non_empty[0];
    for &b in f0.iter().take(8) {
        if b.is_ascii_digit() || b == b'-' { break; }
        let idx = pref.len();
        let match_cnt = non_empty.iter().filter(|v| v.len() > idx && v[idx] == b).count();
        if match_cnt * 10 >= non_empty.len() * 8 { pref.push(b); } else { break; }
    }
    for try_pref in [pref.as_slice(), &[][..]] {
        let pl = try_pref.len();
        let mut sc_hist = [0usize; 7];
        let mut ok = 0usize;
        for v in &non_empty {
            if v.len() <= pl || &v[..pl] != try_pref { continue; }
            let body = &v[pl..];
            if let Some(dot) = body.iter().position(|&b| b == b'.') {
                let sc = body.len() - dot - 1;
                if sc <= 6 && parse_dec_var(body, sc as u8).is_some() { sc_hist[sc] += 1; ok += 1; }
            } else if parse_dec_var(body, 0).is_some() {
                sc_hist[0] += 1; ok += 1;
            }
        }
        if ok * 10 >= non_empty.len() * 6 {
            // Choose smallest max_sc covering >= 90% of parsed values (keeps scale tight; high-precision outliers become exc!)
            let mut cum = 0usize;
            for sc in 0..=6u8 {
                cum += sc_hist[sc as usize];
                if cum * 10 >= ok * 9 {
                    return Some((try_pref.to_vec(), sc));
                }
            }
            return Some((try_pref.to_vec(), 4));
        }
        if try_pref.is_empty() { break; }
    }
    non_empty.clear();
    None
}

// ISO-8601 exact civil-date <-> days-from-epoch (Howard Hinnant algorithm)
#[inline(always)]
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = m as u64;
    let d = d as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe as i64 - 719468
}
#[inline(always)]
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }, m as u32, d as u32)
}
#[inline(always)]
fn d2(b: &[u8]) -> Option<u32> {
    if b[0].is_ascii_digit() && b[1].is_ascii_digit() { Some(((b[0] - b'0') * 10 + (b[1] - b'0')) as u32) } else { None }
}
#[inline(always)]
fn d4(b: &[u8]) -> Option<i64> {
    if b[0].is_ascii_digit() && b[1].is_ascii_digit() && b[2].is_ascii_digit() && b[3].is_ascii_digit() {
        Some(((b[0]-b'0') as i64)*1000 + ((b[1]-b'0') as i64)*100 + ((b[2]-b'0') as i64)*10 + (b[3]-b'0') as i64)
    } else { None }
}
fn parse_iso_ts(cell: &[u8], sep: u8, tz_z: bool, frac_digits: u8) -> Option<i64> {
    let base = 19usize;
    let need = base + (if frac_digits > 0 { 1 + frac_digits as usize } else { 0 }) + (if tz_z { 1 } else { 0 });
    if cell.len() != need { return None; }
    if cell[4] != b'-' || cell[7] != b'-' || cell[10] != sep || cell[13] != b':' || cell[16] != b':' { return None; }
    let yr = d4(&cell[0..4])?;
    let mo = d2(&cell[5..7])?; let dy = d2(&cell[8..10])?;
    let hh = d2(&cell[11..13])?; let mm = d2(&cell[14..16])?; let ss = d2(&cell[17..19])?;
    if !(1..=12).contains(&mo) || !(1..=31).contains(&dy) || hh > 23 || mm > 59 || ss > 59 { return None; }
    let mut t = (days_from_civil(yr, mo, dy) * 86400 + hh as i64 * 3600 + mm as i64 * 60 + ss as i64) * 1000;
    let mut p = 19;
    if frac_digits > 0 {
        if cell[p] != b'.' { return None; }
        p += 1;
        let mut ms = 0i64;
        for _ in 0..frac_digits {
            if !cell[p].is_ascii_digit() { return None; }
            ms = ms * 10 + (cell[p] - b'0') as i64;
            p += 1;
        }
        if frac_digits == 1 { ms *= 100; } else if frac_digits == 2 { ms *= 10; }
        t += ms;
    }
    if tz_z && cell[p] != b'Z' { return None; }
    // Verify round-trip matches exact calendar date (guards e.g. Feb 30!)
    let mut chk = Vec::with_capacity(28);
    fmt_iso_ts(t, sep, tz_z, frac_digits, &mut chk);
    if chk.as_slice() != cell { return None; }
    Some(t)
}
#[inline(always)]
fn push2(out: &mut Vec<u8>, v: u32) {
    out.push(b'0' + (v / 10) as u8);
    out.push(b'0' + (v % 10) as u8);
}
#[inline(always)]
fn fmt_iso_ts(t_ms: i64, sep: u8, tz_z: bool, frac_digits: u8, out: &mut Vec<u8>) {
    let sec = t_ms.div_euclid(1000);
    let ms = (t_ms - sec * 1000) as u32;
    let days = sec.div_euclid(86400);
    let sod = (sec - days * 86400) as u32;
    let (yr, mo, dy) = civil_from_days(days);
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;
    out.push(b'0' + ((yr / 1000) % 10) as u8);
    out.push(b'0' + ((yr / 100) % 10) as u8);
    out.push(b'0' + ((yr / 10) % 10) as u8);
    out.push(b'0' + (yr % 10) as u8);
    out.push(b'-'); push2(out, mo); out.push(b'-'); push2(out, dy);
    out.push(sep); push2(out, hh); out.push(b':'); push2(out, mm); out.push(b':'); push2(out, ss);
    if frac_digits == 3 {
        out.push(b'.');
        out.push(b'0' + (ms / 100) as u8);
        out.push(b'0' + ((ms / 10) % 10) as u8);
        out.push(b'0' + (ms % 10) as u8);
    } else if frac_digits == 2 {
        out.push(b'.'); push2(out, ms / 10);
    } else if frac_digits == 1 {
        out.push(b'.'); out.push(b'0' + (ms / 100) as u8);
    }
    if tz_z { out.push(b'Z'); }
}
fn detect_iso_ts(vals: &[&[u8]]) -> Option<(u8, bool, u8)> {
    let mut samp = vals.iter().copied().filter(|v| v.len() >= 19 && v.len() <= 24).take(128).peekable();
    let f = *samp.peek()?;
    let sep = f[10];
    if sep != b' ' && sep != b'T' { return None; }
    let tz_z = *f.last()? == b'Z';
    let core = f.len() - if tz_z { 1 } else { 0 };
    let fd = if core == 19 { 0u8 } else if core >= 21 && core <= 23 && f[19] == b'.' { (core - 20) as u8 } else { return None; };
    let mut ok = 0; let mut tot = 0;
    for v in samp { tot += 1; if parse_iso_ts(v, sep, tz_z, fd).is_some() { ok += 1; } }
    if tot >= 16 && ok * 10 >= tot * 8 { Some((sep, tz_z, fd)) } else { None }
}

// ---------------------------------------------------------------------------
// CSV parsing (RFC-4180 quote-preserving)
// ---------------------------------------------------------------------------
fn split_csv_lines(data: &[u8]) -> (u8, Vec<(&[u8], &[u8])>) {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut in_q = false;
    for (i, &b) in data.iter().enumerate() {
        if b == b'"' { in_q = !in_q; }
        else if b == b'\n' && !in_q {
            if i > start && data[i - 1] == b'\r' { lines.push((&data[start..i - 1], &data[i - 1..i + 1])); }
            else { lines.push((&data[start..i], &data[i..i + 1])); }
            start = i + 1;
        }
    }
    if start < data.len() { lines.push((&data[start..], &[][..])); }
    let mut best_d = b',';
    let mut best_sc = 0usize;
    for d in [b',', b'\t', b';', b'|'] {
        let mut cnt: HashMap<usize, usize> = HashMap::new();
        for &(ln, _) in lines.iter().take(64) {
            let c = split_row(ln, d).len();
            if c >= 2 { *cnt.entry(c).or_insert(0) += 1; }
        }
        let sc = cnt.values().copied().max().unwrap_or(0);
        if sc > best_sc { best_sc = sc; best_d = d; }
    }
    (best_d, lines)
}
fn split_row(line: &[u8], delim: u8) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut s = 0;
    let mut in_q = false;
    for (i, &b) in line.iter().enumerate() {
        if b == b'"' { in_q = !in_q; }
        else if b == delim && !in_q { out.push(&line[s..i]); s = i + 1; }
    }
    out.push(&line[s..]);
    out
}

// ---------------------------------------------------------------------------
// Per-column encoder (Modes: 0=Dict+d1, 1=LCP, 2=VarDec+Pref+Linear, 3=Raw, 4=ISO-TS,
//                     5=Copy/PrefFromCol, 6=FuncLookup)
// ---------------------------------------------------------------------------
#[derive(Clone)]
struct NumMeta {
    is_ts: bool,
    pref: Vec<u8>,
    max_sc: u8,
    sep: u8,
    tz_z: bool,
    fd: u8,
    vals: Vec<Option<i128>>, // original row order!
}

fn enc_mode2_from_vals(
    vals: &[&[u8]],
    pref: &[u8],
    max_sc: u8,
    pred_kind: u8, // 0=d1, 1=sub col_p, 2=sub (col_a + col_b), 3=sub linear (a*col_p+b)/256
    pred_refs: &[u8],
    pred_ab: (i64, i64),
    pred_vals: &[i128],
) -> Vec<u8> {
    let m = vals.len();
    let mut deltas = Vec::with_capacity(m);
    let mut nfrac = Vec::with_capacity(m);
    let mut exc_idx_d = Vec::new();
    let mut exc_raw = Vec::new();
    let mut prev = 0i128;
    let mut last_exc_i = 0usize;
    let mut n_exc = 0usize;
    let mut chk = Vec::with_capacity(32);
    let pl = pref.len();
    for (i, &v) in vals.iter().enumerate() {
        if v.is_empty() {
            deltas.push(0);
            nfrac.push(0xFE);
            continue;
        }
        let parsed = if v.len() > pl && &v[..pl] == pref {
            parse_dec_var(&v[pl..], max_sc).filter(|&(iv, nf)| {
                chk.clear();
                fmt_dec_var(iv, max_sc, nf, &mut chk);
                chk.as_slice() == &v[pl..]
            })
        } else {
            None
        };
        if let Some((iv, nf)) = parsed {
            let pr = if pred_kind == 0 { prev } else { pred_vals[i] };
            deltas.push(iv - pr);
            // Predict nfrac using minimal_nfrac(iv): 0x00 means minimal (no trailing zeros)!
            let mnf = minimal_nfrac(iv, max_sc);
            nfrac.push(if nf == mnf { 0 } else { nf + 1 });
            prev = iv;
        } else {
            deltas.push(0);
            nfrac.push(0xFF);
            put_uvarint(&mut exc_idx_d, i - last_exc_i);
            last_exc_i = i;
            put_uvarint(&mut exc_raw, v.len());
            exc_raw.extend_from_slice(v);
            n_exc += 1;
        }
    }
    let ed = enc_i128_deltas(&deltas);
    let enf = enc_best(&nfrac);
    let eei = enc_best(&exc_idx_d);
    let eer = enc_best(&exc_raw);
    let mut out = vec![max_sc, pl as u8];
    out.extend_from_slice(pref);
    out.push(pred_kind);
    out.push(pred_refs.len() as u8);
    out.extend_from_slice(pred_refs);
    if pred_kind == 3 {
        out.extend_from_slice(&pred_ab.0.to_le_bytes());
        out.extend_from_slice(&pred_ab.1.to_le_bytes());
    }
    for x in [n_exc, ed.len(), enf.len(), eei.len(), eer.len()] {
        out.extend_from_slice(&(x as u32).to_le_bytes());
    }
    out.extend_from_slice(&ed);
    out.extend_from_slice(&enf);
    out.extend_from_slice(&eei);
    out.extend_from_slice(&eer);
    out
}

fn enc_mode4_from_vals(
    vals: &[&[u8]],
    sep: u8,
    tz_z: bool,
    fd: u8,
    pred_col: Option<u8>, // None = d1, Some(p) = sub col_p!
    pred_vals: &[i128],
) -> Vec<u8> {
    let m = vals.len();
    let mut deltas = Vec::with_capacity(m);
    let mut flags = Vec::with_capacity(m);
    let mut exc_idx_d = Vec::new();
    let mut exc_raw = Vec::new();
    let mut prev = 0i128;
    let mut last_exc_i = 0usize;
    let mut n_exc = 0usize;
    let unit: i128 = if fd == 0 { 1000 } else { 1 };
    let mut use_unit = unit > 1;
    if use_unit {
        for (i, &v) in vals.iter().enumerate() {
            if v.is_empty() { continue; }
            if let Some(t) = parse_iso_ts(v, sep, tz_z, fd) {
                let pr = if pred_col.is_some() { pred_vals[i] } else { 0 };
                if (t as i128) % unit != 0 || pr % unit != 0 { use_unit = false; break; }
            }
        }
    }
    let eff_unit = if use_unit { unit } else { 1 };
    for (i, &v) in vals.iter().enumerate() {
        if v.is_empty() {
            deltas.push(0); flags.push(1); continue;
        }
        if let Some(t) = parse_iso_ts(v, sep, tz_z, fd) {
            let ti = t as i128;
            let pr = if pred_col.is_some() { pred_vals[i] } else { prev };
            deltas.push((ti - pr) / eff_unit);
            flags.push(0);
            prev = ti;
        } else {
            deltas.push(0); flags.push(2);
            put_uvarint(&mut exc_idx_d, i - last_exc_i);
            last_exc_i = i;
            put_uvarint(&mut exc_raw, v.len());
            exc_raw.extend_from_slice(v);
            n_exc += 1;
        }
    }
    let ed = enc_i128_deltas(&deltas);
    let ef = enc_best(&flags);
    let eei = enc_best(&exc_idx_d);
    let eer = enc_best(&exc_raw);
    let mut out = vec![sep, if tz_z { 1 } else { 0 }, fd, (if pred_col.is_some() { 1 } else { 0 }) | (if use_unit { 2 } else { 0 })];
    if let Some(p) = pred_col { out.push(p); }
    for x in [n_exc, ed.len(), ef.len(), eei.len(), eer.len()] {
        out.extend_from_slice(&(x as u32).to_le_bytes());
    }
    out.extend_from_slice(&ed); out.extend_from_slice(&ef); out.extend_from_slice(&eei); out.extend_from_slice(&eer);
    out
}

fn enc_lcp_strings(vals: &[&[u8]]) -> Vec<u8> {
    let m = vals.len();
    let mut lcps = vec![0u8; m];
    let mut slens = Vec::with_capacity(m);
    let mut suff = Vec::new();
    let mut pv: &[u8] = &[];
    for (i, &v) in vals.iter().enumerate() {
        let mut lcp = 0usize;
        let lim = pv.len().min(v.len()).min(255);
        while lcp < lim && pv[lcp] == v[lcp] { lcp += 1; }
        lcps[i] = lcp as u8;
        put_uvarint(&mut slens, v.len() - lcp);
        suff.extend_from_slice(&v[lcp..]);
        pv = v;
    }
    let e_lc = enc_best(&lcps);
    let e_sl = enc_best(&slens);
    let e_sf = enc_best(&suff);
    let mut b1 = Vec::new();
    for x in [e_lc.len(), e_sl.len(), e_sf.len()] { b1.extend_from_slice(&(x as u32).to_le_bytes()); }
    b1.extend_from_slice(&e_lc); b1.extend_from_slice(&e_sl); b1.extend_from_slice(&e_sf);
    b1
}

fn encode_col_standalone(
    vals: &[&[u8]],
    dict_info: Option<(&[Vec<u8>], &[u32])>,
) -> ((u8, Vec<u8>), Option<NumMeta>) {
    let m = vals.len();
    let mut cands: Vec<(u8, Vec<u8>)> = Vec::new();

    // 3 = Raw
    let mut r_len = Vec::with_capacity(m);
    let mut r_dat = Vec::new();
    for &v in vals { put_uvarint(&mut r_len, v.len()); r_dat.extend_from_slice(v); }
    let e_rl = enc_best(&r_len);
    let e_rd = enc_best(&r_dat);
    let mut b3 = Vec::new();
    for x in [e_rl.len(), e_rd.len()] { b3.extend_from_slice(&(x as u32).to_le_bytes()); }
    b3.extend_from_slice(&e_rl); b3.extend_from_slice(&e_rd);
    cands.push((3, b3));

    // 1 = LCP
    cands.push((1, enc_lcp_strings(vals)));

    // 0 = Dict + d1
    if let Some((dict, s_ids)) = dict_info {
        let k = dict.len();
        let mut dbuf = Vec::new();
        put_uvarint(&mut dbuf, k);
        let mut prev_s: &[u8] = &[];
        for s in dict {
            let mut lcp = 0usize;
            while lcp < prev_s.len() && lcp < s.len() && lcp < 255 && prev_s[lcp] == s[lcp] { lcp += 1; }
            dbuf.push(lcp as u8);
            put_uvarint(&mut dbuf, s.len() - lcp);
            dbuf.extend_from_slice(&s[lcp..]);
            prev_s = s;
        }
        let ed = enc_best(&dbuf);
        let mut b0 = Vec::new();
        if k == 1 {
            b0.push(0); b0.extend_from_slice(&(ed.len() as u32).to_le_bytes()); b0.extend_from_slice(&ed);
        } else if k <= 256 {
            let mut d1 = vec![0u8; m]; let mut pv = 0u8;
            for i in 0..m { let v = s_ids[i] as u8; d1[i] = v.wrapping_sub(pv); pv = v; }
            let ei = enc_best(&d1);
            b0.push(1);
            b0.extend_from_slice(&(ed.len() as u32).to_le_bytes());
            b0.extend_from_slice(&(ei.len() as u32).to_le_bytes());
            b0.extend_from_slice(&ed); b0.extend_from_slice(&ei);
        } else {
            let mut hi = vec![0u8; m]; let mut lo = vec![0u8; m]; let mut pv = 0u16;
            for i in 0..m {
                let v = s_ids[i] as u16;
                let dv = v.wrapping_sub(pv);
                hi[i] = (dv >> 8) as u8; lo[i] = (dv & 0xFF) as u8; pv = v;
            }
            let eh = enc_best(&hi); let el = enc_best(&lo);
            b0.push(2);
            b0.extend_from_slice(&(ed.len() as u32).to_le_bytes());
            b0.extend_from_slice(&(eh.len() as u32).to_le_bytes());
            b0.extend_from_slice(&(el.len() as u32).to_le_bytes());
            b0.extend_from_slice(&ed); b0.extend_from_slice(&eh); b0.extend_from_slice(&el);
        }
        cands.push((0, b0));
    }

    let mut num_meta: Option<NumMeta> = None;

    // 4 = ISO-8601 Timestamp Delta
    if let Some((sep, tz_z, fd)) = detect_iso_ts(vals) {
        let mut parsed = Vec::with_capacity(m);
        let mut ok = 0;
        for &v in vals {
            let p = parse_iso_ts(v, sep, tz_z, fd).map(|t| t as i128);
            if p.is_some() { ok += 1; }
            parsed.push(p);
        }
        if ok * 10 >= m * 6 {
            cands.push((4, enc_mode4_from_vals(vals, sep, tz_z, fd, None, &[])));
            num_meta = Some(NumMeta { is_ts: true, pref: Vec::new(), max_sc: 0, sep, tz_z, fd, vals: parsed });
        }
    }

    // 2 = Exact Variable-Precision Decimal + Optional Const Prefix
    if num_meta.is_none() {
        if let Some((pref, max_sc)) = detect_pref_and_scale(vals) {
            let pl = pref.len();
            let mut parsed = Vec::with_capacity(m);
            let mut ok = 0;
            let mut chk = Vec::with_capacity(32);
            for &v in vals {
                let p = if v.len() > pl && &v[..pl] == pref.as_slice() {
                    parse_dec_var(&v[pl..], max_sc).filter(|&(iv, nf)| {
                        chk.clear(); fmt_dec_var(iv, max_sc, nf, &mut chk); chk.as_slice() == &v[pl..]
                    }).map(|(iv, _)| iv)
                } else { None };
                if p.is_some() { ok += 1; }
                parsed.push(p);
            }
            if ok * 10 >= m * 5 {
                cands.push((2, enc_mode2_from_vals(vals, &pref, max_sc, 0, &[], (0, 0), &[])));
                // Also try Mode 7: raw LE u32 byte-planes (NO delta!) when max_sc == 0 (crushes random IDs like Q1050185!)
                if max_sc == 0 && ok >= 16 {
                    let mut flags = Vec::with_capacity(m);
                    let mut bp = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                    let mut exc_raw = Vec::new();
                    let mut all_u32 = true;
                    for &v in vals {
                        if v.is_empty() { flags.push(1u8); }
                        else if v.len() > pl && &v[..pl] == pref.as_slice() {
                            if let Some((iv, _)) = parse_dec_var(&v[pl..], 0) {
                                if iv >= 0 && iv <= u32::MAX as i128 {
                                    chk.clear(); fmt_dec_var(iv, 0, 0, &mut chk);
                                    if chk.as_slice() == &v[pl..] {
                                        let bs = (iv as u32).to_le_bytes();
                                        flags.push(0u8);
                                        for j in 0..4 { bp[j].push(bs[j]); }
                                        continue;
                                    }
                                }
                            }
                            flags.push(2u8); put_uvarint(&mut exc_raw, v.len()); exc_raw.extend_from_slice(v);
                        } else {
                            flags.push(2u8); put_uvarint(&mut exc_raw, v.len()); exc_raw.extend_from_slice(v);
                        }
                    }
                    if all_u32 {
                        let ef = enc_best(&flags);
                        let e0 = enc_best(&bp[0]); let e1 = enc_best(&bp[1]);
                        let e2 = enc_best(&bp[2]); let e3 = enc_best(&bp[3]);
                        let ee = enc_best(&exc_raw);
                        let mut b7 = vec![pl as u8];
                        b7.extend_from_slice(&pref);
                        for x in [ef.len(), e0.len(), e1.len(), e2.len(), e3.len(), ee.len()] {
                            b7.extend_from_slice(&(x as u32).to_le_bytes());
                        }
                        b7.extend_from_slice(&ef); b7.extend_from_slice(&e0); b7.extend_from_slice(&e1);
                        b7.extend_from_slice(&e2); b7.extend_from_slice(&e3); b7.extend_from_slice(&ee);
                        cands.push((7, b7));
                    }
                    all_u32 = false; let _ = all_u32;
                }
                num_meta = Some(NumMeta { is_ts: false, pref, max_sc, sep: 0, tz_z: false, fd: 0, vals: parsed });
            }
        }
    }

    let best = cands.into_iter().min_by_key(|(_, b)| b.len()).unwrap();
    (best, num_meta)
}

fn fit_linear_i128(xs: &[Option<i128>], ys: &[Option<i128>]) -> Option<(i64, i64)> {
    let mut n = 0f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0f64, 0f64, 0f64, 0f64);
    let step = (xs.len() / 2048).max(1);
    for i in (0..xs.len()).step_by(step) {
        if let (Some(x), Some(y)) = (xs[i], ys[i]) {
            let xf = x as f64; let yf = y as f64;
            sx += xf; sy += yf; sxx += xf * xf; sxy += xf * yf; n += 1.0;
        }
    }
    if n < 32.0 { return None; }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-6 { return None; }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;
    let a = (slope * 256.0).round();
    let b = intercept.round();
    if a.abs() > 1e12 || b.abs() > 1e15 { return None; }
    Some((a as i64, b as i64))
}

fn try_cross_column_improvements(
    si: usize,
    c: usize,
    best_cur: &mut (u8, Vec<u8>),
    sorted_vals: &[&[u8]],
    col_order: &[usize],
    rows: &[Vec<&[u8]>],
    perm: &[usize],
    num_metas: &[Option<NumMeta>], // indexed by original col idx, already decoded!
    dict_small: &[Option<(Vec<Vec<u8>>, Vec<u32>)>], // indexed by orig col idx
) {
    let m = sorted_vals.len();
    let samp_n = m.min(512);

    // P1 & P2: Copy or Prefix-Strip from earlier column p
    for &p in &col_order[..si] {
        let mut eq_cnt = 0usize;
        let mut pf_cnt = 0usize;
        for i in 0..samp_n {
            let r = perm[i];
            let pv = rows[r][p];
            let cv = rows[r][c];
            if cv == pv { eq_cnt += 1; }
            if !pv.is_empty() && cv.starts_with(pv) { pf_cnt += 1; }
        }
        if eq_cnt * 10 >= samp_n * 6 {
            let mut flags = Vec::with_capacity(m);
            let mut exc_raw = Vec::new();
            for i in 0..m {
                let r = perm[i];
                if rows[r][c] == rows[r][p] { flags.push(0u8); }
                else { flags.push(1u8); put_uvarint(&mut exc_raw, rows[r][c].len()); exc_raw.extend_from_slice(rows[r][c]); }
            }
            let ef = enc_best(&flags);
            let ee = enc_best(&exc_raw);
            let mut b5 = vec![0u8, p as u8]; // tag 0 = exact copy
            b5.extend_from_slice(&(ef.len() as u32).to_le_bytes());
            b5.extend_from_slice(&(ee.len() as u32).to_le_bytes());
            b5.extend_from_slice(&ef); b5.extend_from_slice(&ee);
            if b5.len() < best_cur.1.len() { *best_cur = (5, b5); }
        }
        if pf_cnt * 10 >= samp_n * 8 && eq_cnt < samp_n * 98 / 100 {
            let mut ok = vec![0u8; m];
            let mut suffs: Vec<&[u8]> = Vec::with_capacity(m);
            let mut exc_raw = Vec::new();
            for i in 0..m {
                let r = perm[i];
                let pv = rows[r][p];
                let cv = rows[r][c];
                if !pv.is_empty() && cv.starts_with(pv) { ok[i] = 0; suffs.push(&cv[pv.len()..]); }
                else { ok[i] = 1; suffs.push(b""); put_uvarint(&mut exc_raw, cv.len()); exc_raw.extend_from_slice(cv); }
            }
            let eok = enc_best(&ok);
            let esf = enc_lcp_strings(&suffs);
            let ee = enc_best(&exc_raw);
            let mut b5 = vec![1u8, p as u8]; // tag 1 = prefix strip
            for x in [eok.len(), esf.len(), ee.len()] { b5.extend_from_slice(&(x as u32).to_le_bytes()); }
            b5.extend_from_slice(&eok); b5.extend_from_slice(&esf); b5.extend_from_slice(&ee);
            if b5.len() < best_cur.1.len() { *best_cur = (5, b5); }
        }
    }

    // P3: Functional Lookup `col_c = mode(col_c | col_p)` for earlier low-card dict cols (`k <= 512`)
    for &p in &col_order[..si] {
        let Some((ref pdict, ref pids)) = dict_small[p] else { continue; };
        let k = pdict.len();
        if k < 2 || k > 512 { continue; }
        // Fast purity check on full col (single pass)
        let mut hists: Vec<HashMap<&[u8], usize>> = vec![HashMap::new(); k];
        for r in 0..m {
            let id = pids[r] as usize;
            *hists[id].entry(rows[r][c]).or_insert(0) += 1;
        }
        let mut modes: Vec<&[u8]> = vec![b""; k];
        let mut hits = 0usize;
        for id in 0..k {
            if let Some((&val, &cnt)) = hists[id].iter().max_by_key(|&(_, cnt)| *cnt) {
                modes[id] = val; hits += cnt;
            }
        }
        if hits * 10 < m * 7 { continue; }
        let mut flags = vec![0u8; m];
        let mut exc_raw = Vec::new();
        for i in 0..m {
            let r = perm[i];
            let pred = modes[pids[r] as usize];
            if rows[r][c] == pred { flags[i] = 0; }
            else { flags[i] = 1; put_uvarint(&mut exc_raw, rows[r][c].len()); exc_raw.extend_from_slice(rows[r][c]); }
        }
        let tbuf = enc_lcp_strings(&modes);
        let ef = enc_best(&flags);
        let ee = enc_best(&exc_raw);
        let mut b6 = vec![p as u8];
        b6.extend_from_slice(&(k as u16).to_le_bytes());
        for x in [tbuf.len(), ef.len(), ee.len()] { b6.extend_from_slice(&(x as u32).to_le_bytes()); }
        b6.extend_from_slice(&tbuf); b6.extend_from_slice(&ef); b6.extend_from_slice(&ee);
        if b6.len() < best_cur.1.len() { *best_cur = (6, b6); }
    }

    // P4: Cross-column numeric / timestamp residual prediction!
    let Some(ref my_m) = num_metas[c] else { return; };
    if my_m.is_ts {
        for &p in &col_order[..si] {
            let Some(ref pm) = num_metas[p] else { continue; };
            if !pm.is_ts { continue; }
            let mut pvals = vec![0i128; m];
            for i in 0..m { pvals[i] = pm.vals[perm[i]].unwrap_or(0); }
            let cand = enc_mode4_from_vals(sorted_vals, my_m.sep, my_m.tz_z, my_m.fd, Some(p as u8), &pvals);
            if cand.len() < best_cur.1.len() { *best_cur = (4, cand); }
        }
    } else {
        // Test 1-col diff (scaled to my_m.max_sc!) + linear (a*x+b)/256 + 2-col sum (only same scale!)
        let earlier_nums: Vec<usize> = col_order[..si]
            .iter().copied()
            .filter(|&p| matches!(num_metas[p], Some(ref pm) if !pm.is_ts && pm.max_sc <= my_m.max_sc))
            .collect();
        for &p in &earlier_nums {
            let pm = num_metas[p].as_ref().unwrap();
            let scale_mul = POW10[(my_m.max_sc - pm.max_sc) as usize];
            if pm.max_sc == my_m.max_sc {
                let mut pvals = vec![0i128; m];
                for i in 0..m { pvals[i] = pm.vals[perm[i]].unwrap_or(0); }
                let cand = enc_mode2_from_vals(sorted_vals, &my_m.pref, my_m.max_sc, 1, &[p as u8], (0, 0), &pvals);
                if cand.len() < best_cur.1.len() { *best_cur = (2, cand); }
            }
            // Linear residual: (a * (p*mul) + b) >> 8
            let xs_s: Vec<Option<i128>> = pm.vals.iter().map(|o| o.map(|v| v * scale_mul)).collect();
            if let Some((a, b)) = fit_linear_i128(&xs_s, &my_m.vals) {
                let mut pvals = vec![0i128; m];
                for i in 0..m {
                    let x = xs_s[perm[i]].unwrap_or(0);
                    pvals[i] = ((a as i128).saturating_mul(x).saturating_add(b as i128)) / 256;
                }
                let cand = enc_mode2_from_vals(sorted_vals, &my_m.pref, my_m.max_sc, 3, &[p as u8], (a, b), &pvals);
                if cand.len() < best_cur.1.len() { *best_cur = (2, cand); }
            }
        }
        // Test 2-col sum (e.g., total - (fare + tip)) — cap at 12 pairs for speed!
        let mut pairs = 0;
        for ai in 0..earlier_nums.len() {
            let a = earlier_nums[ai];
            let am = num_metas[a].as_ref().unwrap();
            if am.max_sc != my_m.max_sc { continue; }
            for bi in (ai + 1)..earlier_nums.len() {
                if pairs >= 12 { break; }
                let b = earlier_nums[bi];
                let bm = num_metas[b].as_ref().unwrap();
                if bm.max_sc != my_m.max_sc { continue; }
                pairs += 1;
                let mut pvals = vec![0i128; m];
                for i in 0..m {
                    let r = perm[i];
                    pvals[i] = am.vals[r].unwrap_or(0).saturating_add(bm.vals[r].unwrap_or(0));
                }
                let cand = enc_mode2_from_vals(sorted_vals, &my_m.pref, my_m.max_sc, 2, &[a as u8, b as u8], (0, 0), &pvals);
                if cand.len() < best_cur.1.len() { *best_cur = (2, cand); }
            }
        }
    }
}

fn build_archive_for_order(
    data: &[u8],
    delim: u8,
    tot_lines: usize,
    rows: &[Vec<&[u8]>],
    ends: &[&[u8]],
    patch_i: &[u32],
    patch_b: &[Vec<u8>],
    dicts: &[Option<(Vec<Vec<u8>>, Vec<u32>)>],
    col_order: &[usize],
    use_sort: bool,
    max_keys: usize,
) -> Vec<u8> {
    let m = rows.len();
    let ncols = col_order.len();
    let mut perm: Vec<usize> = (0..m).collect();
    let mut is_key_col = vec![false; ncols];
    let mut perms_per_step: Vec<Vec<usize>> = Vec::with_capacity(ncols);
    let mut keys_used = 0usize;
    for &c in col_order {
        perms_per_step.push(perm.clone());
        if use_sort && keys_used < max_keys {
            if let Some((ref d, ref ids)) = dicts[c] {
                let k = d.len();
                if k > 1 && k <= 4096 {
                    let mut cnt = vec![0usize; k];
                    for &r in &perm { cnt[ids[r] as usize] += 1; }
                    let mut off = vec![0usize; k];
                    let mut s = 0;
                    for i in 0..k { off[i] = s; s += cnt[i]; }
                    let mut np = vec![0usize; m];
                    for &r in &perm { let id = ids[r] as usize; np[off[id]] = r; off[id] += 1; }
                    perm = np;
                    keys_used += 1;
                    is_key_col[c] = true;
                }
            }
        }
    }

    // Pass 1: encode standalone columns in parallel (also extracts NumMeta!)
    let stage1: Vec<((u8, Vec<u8>), Option<NumMeta>)> = thread::scope(|sc| {
        let hs: Vec<_> = col_order.iter().enumerate().map(|(si, &c)| {
            let pr = &perms_per_step[si];
            let vals: Vec<&[u8]> = pr.iter().map(|&r| rows[r][c]).collect();
            let di: Option<(&[Vec<u8>], Vec<u32>)> = dicts[c].as_ref().map(|(d, ids)| (d.as_slice(), pr.iter().map(|&r| ids[r]).collect()));
            sc.spawn(move || encode_col_standalone(&vals, di.as_ref().map(|(d, s)| (*d, s.as_slice()))))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut enc_cols: Vec<(u8, Vec<u8>)> = Vec::with_capacity(ncols);
    let mut num_metas: Vec<Option<NumMeta>> = vec![None; ncols];
    for (si, (enc, nm)) in stage1.into_iter().enumerate() {
        if matches!(enc.0, 2 | 4) {
            if let Some(mut meta) = nm {
                // `meta.vals` was computed in `perms_per_step[si]` order — remap to ORIGINAL row order!
                let mut orig_v = vec![None; m];
                for (i, &r) in perms_per_step[si].iter().enumerate() { orig_v[r] = meta.vals[i]; }
                meta.vals = orig_v;
                num_metas[col_order[si]] = Some(meta);
            }
        }
        enc_cols.push(enc);
    }

    // Pass 2: cross-column redundancy improvements in parallel (reads only earlier col_order[..si]!)
    let mut improved: Vec<(u8, Vec<u8>)> = thread::scope(|sc| {
        let hs: Vec<_> = col_order.iter().enumerate().map(|(si, &c)| {
            let pr = &perms_per_step[si];
            let mut cur = enc_cols[si].clone();
            let nm_ref = &num_metas;
            let ds_ref = dicts;
            sc.spawn(move || {
                if si > 0 {
                    let svals: Vec<&[u8]> = pr.iter().map(|&r| rows[r][c]).collect();
                    try_cross_column_improvements(si, c, &mut cur, &svals, col_order, rows, pr, nm_ref, ds_ref);
                }
                cur
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // Guarantee every Mode 2/4 numeric cross-column reference points to a column that stayed Mode 2/4!
    let mut final_mode = vec![0u8; ncols];
    for (si, &c) in col_order.iter().enumerate() { final_mode[c] = improved[si].0; }
    for si in 0..ncols {
        let (mode, ref buf) = improved[si];
        if matches!(mode, 2 | 4) {
            let deps = dec_col_dep_meta(mode, buf);
            if deps.iter().any(|&p| !matches!(final_mode[p], 2 | 4)) {
                improved[si] = enc_cols[si].clone();
                final_mode[col_order[si]] = improved[si].0;
            }
        }
    }
    enc_cols = improved;

    let end_bytes: Vec<u8> = ends.iter().map(|e| if e.len() == 2 { 1 } else if e.len() == 1 { 0 } else { 2 }).collect();
    let u_end = if !end_bytes.is_empty() && end_bytes.iter().all(|&x| x == end_bytes[0]) { end_bytes[0] } else { 0xFF };
    let mut out = Vec::new();
    out.extend_from_slice(b"CVN2");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(tot_lines as u32).to_le_bytes());
    out.extend_from_slice(&(m as u32).to_le_bytes());
    out.push(delim);
    out.extend_from_slice(&(ncols as u16).to_le_bytes());
    out.push(u_end);
    if u_end == 0xFF {
        let ee = enc_best(&end_bytes);
        out.extend_from_slice(&(ee.len() as u32).to_le_bytes());
        out.extend_from_slice(&ee);
    }
    out.extend_from_slice(&(patch_i.len() as u32).to_le_bytes());
    for (&li, pb) in patch_i.iter().zip(patch_b.iter()) {
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        out.extend_from_slice(pb);
    }
    for (si, &c) in col_order.iter().enumerate() {
        out.push(c as u8);
        out.push(if is_key_col[c] { 1 } else { 0 });
        out.push(enc_cols[si].0);
        out.extend_from_slice(&(enc_cols[si].1.len() as u32).to_le_bytes());
    }
    for (_, b) in &enc_cols { out.extend_from_slice(b); }
    out
}

fn encode_cvna_v2(data: &[u8]) -> Vec<u8> {
    let (delim, lines) = split_csv_lines(data);
    let parsed: Vec<(Vec<&[u8]>, &[u8])> = lines.iter().map(|&(ln, en)| (split_row(ln, delim), en)).collect();
    let mut cnts: HashMap<usize, usize> = HashMap::new();
    for (r, _) in &parsed { if r.len() >= 2 { *cnts.entry(r.len()).or_insert(0) += 1; } }
    let ncols = cnts.into_iter().max_by_key(|&(_, c)| c).map(|(k, _)| k).unwrap_or(0);
    if ncols == 0 || ncols > 250 {
        let mut r = Vec::with_capacity(8 + data.len());
        r.extend_from_slice(b"CVN2"); r.extend_from_slice(&u32::MAX.to_le_bytes()); r.extend_from_slice(data); return r;
    }
    let mut rows = Vec::new(); let mut ends = Vec::new();
    let mut patch_i = Vec::new(); let mut patch_b = Vec::new();
    for (li, (r, en)) in parsed.iter().enumerate() {
        if r.len() == ncols { rows.push(r.clone()); ends.push(*en); }
        else {
            patch_i.push(li as u32);
            let (ln, e) = lines[li];
            let mut f = ln.to_vec(); f.extend_from_slice(e);
            patch_b.push(f);
        }
    }
    let m = rows.len();
    let mut dicts: Vec<Option<(Vec<Vec<u8>>, Vec<u32>)>> = Vec::with_capacity(ncols);
    let mut uniq_cnt = vec![usize::MAX; ncols];
    for c in 0..ncols {
        let mut mp: HashMap<&[u8], u32> = HashMap::new();
        let mut dv: Vec<&[u8]> = Vec::new();
        let mut ids = Vec::with_capacity(m);
        for r in 0..m {
            let cell = rows[r][c];
            let id = if let Some(&id) = mp.get(cell) { id } else { let id = dv.len() as u32; dv.push(cell); mp.insert(cell, id); id };
            ids.push(id);
        }
        if dv.len() <= 16384 && dv.len() * 2 <= m.max(1) {
            uniq_cnt[c] = dv.len();
            let mut ord: Vec<usize> = (0..dv.len()).collect();
            ord.sort_by(|&a, &b| dv[a].cmp(dv[b]));
            let mut remap = vec![0u32; dv.len()];
            let mut sdict = Vec::with_capacity(dv.len());
            for (ni, &oi) in ord.iter().enumerate() { remap[oi] = ni as u32; sdict.push(dv[oi].to_vec()); }
            for id in &mut ids { *id = remap[*id as usize]; }
            dicts.push(Some((sdict, ids)));
        } else { dicts.push(None); }
    }

    // Order A: Natural row order (0 sort keys), columns ordered (low-card first for functional deps, then rest!)
    let mut ord_low: Vec<usize> = (0..ncols).collect();
    ord_low.sort_by_key(|&c| (uniq_cnt[c], c));
    let arch_a = build_archive_for_order(data, delim, lines.len(), &rows, &ends, &patch_i, &patch_b, &dicts, &ord_low, false, 0);

    // Order B: Progressive RadixZip sort (up to 6 low-card keys!)
    let arch_b = build_archive_for_order(data, delim, lines.len(), &rows, &ends, &patch_i, &patch_b, &dicts, &ord_low, true, 6);

    // Order C: Original column order, natural row order (exposes x before y, fare/tip before total, net before id!)
    let ord_orig: Vec<usize> = (0..ncols).collect();
    let arch_c = build_archive_for_order(data, delim, lines.len(), &rows, &ends, &patch_i, &patch_b, &dicts, &ord_orig, false, 0);

    // Order D: Original column order with 2 low-card keys? Better: low-card keys FIRST then orig numeric order!
    let mut best = if arch_b.len() < arch_a.len() { arch_b } else { arch_a };
    if arch_c.len() < best.len() { best = arch_c; }
    // Also test a 1-key progressive sort on the single lowest-cardinality non-const column (often keeps secondary monotonicity!)
    let arch_d = build_archive_for_order(data, delim, lines.len(), &rows, &ends, &patch_i, &patch_b, &dicts, &ord_low, true, 2);
    if arch_d.len() < best.len() { best = arch_d; }

    best
}

// ---------------------------------------------------------------------------
// Fast flat-arena decoder
// ---------------------------------------------------------------------------
fn dec_lcp_to_coldata(buf: &[u8], m: usize) -> Result<ColData, &'static str> {
    let rd = |o: usize| -> Result<usize, &'static str> {
        let e = o.checked_add(4).ok_or("lcp u32 oob")?;
        let s = buf.get(o..e).ok_or("lcp u32 EOF")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    let l1 = rd(0)?; let l2 = rd(4)?; let l3 = rd(8)?;
    let e1 = 12usize.checked_add(l1).ok_or("lcp e1")?;
    let e2 = e1.checked_add(l2).ok_or("lcp e2")?;
    let e3 = e2.checked_add(l3).ok_or("lcp e3")?;
    let lc = dec_best(buf.get(12..e1).ok_or("lcp s1 EOF")?)?;
    let sl = dec_best(buf.get(e1..e2).ok_or("lcp s2 EOF")?)?;
    let sf = dec_best(buf.get(e2..e3).ok_or("lcp s3 EOF")?)?;
    if lc.len() < m { return Err("lcp lc short"); }
    let mut out = ColData::with_capacity(m, sf.len().saturating_add(m.saturating_mul(2)));
    let (mut sp, mut fp) = (0usize, 0usize);
    let mut prev_start = 0usize;
    let mut prev_len = 0usize;
    for i in 0..m {
        let lcp = lc[i] as usize;
        if lcp > prev_len { return Err("lcp prefix oob"); }
        let rem = get_uvarint(&sl, &mut sp);
        let fend = fp.checked_add(rem).ok_or("lcp rem oob")?;
        let tail = sf.get(fp..fend).ok_or("lcp sf EOF")?;
        let ns = out.data.len();
        out.data.reserve(lcp.saturating_add(rem));
        for k in 0..lcp {
            let b = out.data[prev_start + k];
            out.data.push(b);
        }
        out.data.extend_from_slice(tail);
        fp = fend;
        prev_start = ns;
        prev_len = lcp + rem;
        out.offs.push(out.data.len() as u32);
    }
    Ok(out)
}

fn dec_col_dep_meta(mode: u8, buf: &[u8]) -> Vec<usize> {
    match mode {
        5 => buf.get(1).map(|&v| vec![v as usize]).unwrap_or_default(),
        6 => buf.first().map(|&v| vec![v as usize]).unwrap_or_default(),
        4 => if buf.get(3).is_some_and(|&v| (v & 1) == 1) {
            buf.get(4).map(|&v| vec![v as usize]).unwrap_or_default()
        } else { Vec::new() },
        2 => {
            let Some(&pl_b) = buf.get(1) else { return Vec::new(); };
            let pl = pl_b as usize;
            let Some(&pk) = buf.get(2 + pl) else { return Vec::new(); };
            let Some(&nr_b) = buf.get(3 + pl) else { return Vec::new(); };
            let nr = nr_b as usize;
            if pk == 0 || 4 + pl + nr > buf.len() { return Vec::new(); }
            (0..nr).map(|i| buf[4 + pl + i] as usize).collect()
        }
        _ => Vec::new(),
    }
}

fn dec_col_independent(mode: u8, buf: &[u8], m: usize) -> Result<ColData, &'static str> {
    let rd = |o: usize| -> Result<usize, &'static str> {
        let e = o.checked_add(4).ok_or("indep u32 oob")?;
        let s = buf.get(o..e).ok_or("indep u32 EOF")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    match mode {
        3 => {
            let l1 = rd(0)?; let l2 = rd(4)?;
            let e1 = 8usize.checked_add(l1).ok_or("m3 e1")?;
            let e2 = e1.checked_add(l2).ok_or("m3 e2")?;
            let rl = dec_best(buf.get(8..e1).ok_or("m3 s1")?)?;
            let rdb = dec_best(buf.get(e1..e2).ok_or("m3 s2")?)?;
            let mut out = ColData::with_capacity(m, rdb.len());
            let (mut lp, mut dp) = (0usize, 0usize);
            for _ in 0..m {
                let cl = get_uvarint(&rl, &mut lp);
                let end = dp.checked_add(cl).ok_or("m3 dp oob")?;
                out.push(rdb.get(dp..end).ok_or("m3 rdb EOF")?);
                dp = end;
            }
            Ok(out)
        }
        1 => dec_lcp_to_coldata(buf, m),
        7 => {
            let pl = *buf.first().ok_or("m7 pl EOF")? as usize;
            let pref_end = 1usize.checked_add(pl).ok_or("m7 pref oob")?;
            let pref = buf.get(1..pref_end).ok_or("m7 pref EOF")?;
            let mut p = pref_end;
            let lf = rd(p)?; let l0 = rd(p + 4)?; let l1 = rd(p + 8)?;
            let l2 = rd(p + 12)?; let l3 = rd(p + 16)?; let le = rd(p + 20)?;
            p += 24;
            let take = |pos: &mut usize, ln: usize| -> Result<&[u8], &'static str> {
                let e = pos.checked_add(ln).ok_or("m7 oob")?;
                let s = buf.get(*pos..e).ok_or("m7 EOF")?;
                *pos = e; Ok(s)
            };
            let fl = dec_best(take(&mut p, lf)?)?;
            let b0 = dec_best(take(&mut p, l0)?)?;
            let b1 = dec_best(take(&mut p, l1)?)?;
            let b2 = dec_best(take(&mut p, l2)?)?;
            let b3 = dec_best(take(&mut p, l3)?)?;
            let er = dec_best(take(&mut p, le)?)?;
            if fl.len() < m { return Err("m7 fl short"); }
            let mut out = ColData::with_capacity(m, m.saturating_mul(8));
            let (mut ni, mut ep) = (0usize, 0usize);
            for i in 0..m {
                match fl[i] {
                    1 => out.push(b""),
                    2 => {
                        let ln = get_uvarint(&er, &mut ep);
                        let end = ep.checked_add(ln).ok_or("m7 er oob")?;
                        out.push(er.get(ep..end).ok_or("m7 er EOF")?);
                        ep = end;
                    }
                    _ => {
                        let v = u32::from_le_bytes([
                            *b0.get(ni).ok_or("m7 b0 EOF")?,
                            *b1.get(ni).ok_or("m7 b1 EOF")?,
                            *b2.get(ni).ok_or("m7 b2 EOF")?,
                            *b3.get(ni).ok_or("m7 b3 EOF")?,
                        ]) as u128;
                        ni += 1;
                        out.data.extend_from_slice(pref);
                        let mut stack = [0u8; 40];
                        let st = write_u128_stack(v, &mut stack);
                        out.data.extend_from_slice(&stack[st..]);
                        out.offs.push(out.data.len() as u32);
                    }
                }
            }
            Ok(out)
        }
        0 => {
            let tag = *buf.first().ok_or("m0 tag EOF")?;
            let mut p = 1usize;
            let dl = rd(p)?;
            p += 4;
            let (dbuf, s_ids) = if tag == 0 {
                let end = p.checked_add(dl).ok_or("m0 e0")?;
                (dec_best(buf.get(p..end).ok_or("m0 db EOF")?)?, vec![0u32; m])
            } else if tag == 1 {
                let il = rd(p)?; p += 4;
                let e1 = p.checked_add(dl).ok_or("m0 e1")?;
                let e2 = e1.checked_add(il).ok_or("m0 e2")?;
                let db = dec_best(buf.get(p..e1).ok_or("m0 db1 EOF")?)?;
                let d1 = dec_best(buf.get(e1..e2).ok_or("m0 d1 EOF")?)?;
                if d1.len() < m { return Err("m0 d1 short"); }
                let mut v = vec![0u32; m]; let mut pv = 0u8;
                for i in 0..m { pv = pv.wrapping_add(d1[i]); v[i] = pv as u32; }
                (db, v)
            } else {
                let hl = rd(p)?; let ll = rd(p + 4)?; p += 8;
                let e1 = p.checked_add(dl).ok_or("m0 e1")?;
                let e2 = e1.checked_add(hl).ok_or("m0 e2")?;
                let e3 = e2.checked_add(ll).ok_or("m0 e3")?;
                let db = dec_best(buf.get(p..e1).ok_or("m0 db2 EOF")?)?;
                let hi = dec_best(buf.get(e1..e2).ok_or("m0 hi EOF")?)?;
                let lo = dec_best(buf.get(e2..e3).ok_or("m0 lo EOF")?)?;
                if hi.len() < m || lo.len() < m { return Err("m0 hi/lo short"); }
                let mut v = vec![0u32; m]; let mut pv = 0u16;
                for i in 0..m { pv = pv.wrapping_add(((hi[i] as u16) << 8) | lo[i] as u16); v[i] = pv as u32; }
                (db, v)
            };
            let mut dp = 0usize;
            let k = get_uvarint(&dbuf, &mut dp);
            if k > dbuf.len().saturating_add(1) { return Err("m0 dict k oob"); }
            let mut dict = ColData::with_capacity(k, dbuf.len().saturating_mul(2));
            let mut prev_s = 0usize;
            let mut prev_len = 0usize;
            for _ in 0..k {
                let lcp = *dbuf.get(dp).ok_or("m0 lcp EOF")? as usize; dp += 1;
                if lcp > prev_len { return Err("m0 lcp oob"); }
                let sl = get_uvarint(&dbuf, &mut dp);
                let end = dp.checked_add(sl).ok_or("m0 sl oob")?;
                let tail = dbuf.get(dp..end).ok_or("m0 dbuf EOF")?;
                dp = end;
                let ns = dict.data.len();
                for j in 0..lcp { let b = dict.data[prev_s + j]; dict.data.push(b); }
                dict.data.extend_from_slice(tail);
                prev_s = ns;
                prev_len = lcp + sl;
                dict.offs.push(dict.data.len() as u32);
            }
            let mut out = ColData::with_capacity(m, m.saturating_mul(8));
            for id in s_ids {
                if (id as usize) >= k { return Err("m0 dict id oob"); }
                out.push(dict.get(id as usize));
            }
            Ok(out)
        }
        _ => Err("not independent"),
    }
}

fn dec_col_mode2(buf: &[u8], m: usize, perm: &[usize], decoded_nums: &[Option<Vec<Option<i128>>>], decoded_scales: &[u8]) -> Result<(ColData, Vec<Option<i128>>, u8), &'static str> {
    if buf.len() < 4 { return Err("m2 hdr EOF"); }
    let max_sc = buf[0];
    if (max_sc as usize) >= POW10.len() { return Err("m2 max_sc oob"); }
    let pl = buf[1] as usize;
    let pref_end = 2usize.checked_add(pl).ok_or("m2 pref oob")?;
    let pref = buf.get(2..pref_end).ok_or("m2 pref EOF")?;
    let mut p = pref_end;
    let pred_kind = *buf.get(p).ok_or("m2 pk EOF")?;
    let nr = *buf.get(p + 1).ok_or("m2 nr EOF")? as usize;
    p += 2;
    let refs_end = p.checked_add(nr).ok_or("m2 refs oob")?;
    let refs = buf.get(p..refs_end).ok_or("m2 refs EOF")?;
    p = refs_end;
    let (a, b) = if pred_kind == 3 {
        let ab = buf.get(p..p.checked_add(16).ok_or("m2 ab oob")?).ok_or("m2 ab EOF")?;
        p += 16;
        (
            i64::from_le_bytes(ab[0..8].try_into().unwrap()),
            i64::from_le_bytes(ab[8..16].try_into().unwrap()),
        )
    } else { (0, 0) };
    let rd = |o: usize| -> Result<usize, &'static str> {
        let e = o.checked_add(4).ok_or("m2 u32 oob")?;
        let s = buf.get(o..e).ok_or("m2 u32 EOF")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    let n_exc = rd(p)?; let l1 = rd(p + 4)?; let l2 = rd(p + 8)?; let l3 = rd(p + 12)?; let l4 = rd(p + 16)?;
    p += 20;
    let take = |pos: &mut usize, ln: usize| -> Result<&[u8], &'static str> {
        let e = pos.checked_add(ln).ok_or("m2 oob")?;
        let s = buf.get(*pos..e).ok_or("m2 EOF")?;
        *pos = e; Ok(s)
    };
    let deltas = dec_i128_deltas(take(&mut p, l1)?, m)?;
    let nfrac = dec_best(take(&mut p, l2)?)?;
    let eidx = dec_best(take(&mut p, l3)?)?;
    let eraw = dec_best(take(&mut p, l4)?)?;
    if nfrac.len() < m || n_exc > m { return Err("m2 nfrac/exc oob"); }
    let (mut ep, mut rp, mut last_i) = (0usize, 0usize, 0usize);
    let mut excs: Vec<(usize, &[u8])> = Vec::with_capacity(n_exc);
    for _ in 0..n_exc {
        last_i = last_i.saturating_add(get_uvarint(&eidx, &mut ep));
        let ln = get_uvarint(&eraw, &mut rp);
        let end = rp.checked_add(ln).ok_or("m2 eraw oob")?;
        excs.push((last_i, eraw.get(rp..end).ok_or("m2 eraw EOF")?));
        rp = end;
    }
    let mut out = ColData::with_capacity(m, m.saturating_mul(8));
    let mut my_orig_nums = vec![None; m];
    let mut prev = 0i128; let mut ei = 0usize;
    for i in 0..m {
        let nf_code = nfrac[i];
        if nf_code == 0xFE {
            out.push(b"");
        } else if nf_code == 0xFF {
            out.push(excs.get(ei).ok_or("m2 exc oob")?.1);
            ei += 1;
        } else {
            let pr = match pred_kind {
                0 => prev,
                1 => {
                    let pc = *refs.first().ok_or("m2 ref0 EOF")? as usize;
                    decoded_nums.get(pc).and_then(|o| o.as_ref()).and_then(|v| v.get(perm[i]).copied()).ok_or("m2 ref1 bad")?.unwrap_or(0)
                }
                2 => {
                    let pa = *refs.first().ok_or("m2 refa EOF")? as usize;
                    let pb = *refs.get(1).ok_or("m2 refb EOF")? as usize;
                    let va = decoded_nums.get(pa).and_then(|o| o.as_ref()).and_then(|v| v.get(perm[i]).copied()).ok_or("m2 refa bad")?.unwrap_or(0);
                    let vb = decoded_nums.get(pb).and_then(|o| o.as_ref()).and_then(|v| v.get(perm[i]).copied()).ok_or("m2 refb bad")?.unwrap_or(0);
                    va.saturating_add(vb)
                }
                3 => {
                    let pc = *refs.first().ok_or("m2 refc EOF")? as usize;
                    let sc_p = *decoded_scales.get(pc).ok_or("m2 scale oob")?;
                    let diff = max_sc.checked_sub(sc_p).ok_or("m2 scale diff")? as usize;
                    let scale_mul = *POW10.get(diff).ok_or("m2 pow10 oob")?;
                    let x0 = decoded_nums.get(pc).and_then(|o| o.as_ref()).and_then(|v| v.get(perm[i]).copied()).ok_or("m2 refc bad")?.unwrap_or(0);
                    let x = x0.saturating_mul(scale_mul);
                    ((a as i128).saturating_mul(x).saturating_add(b as i128)) / 256
                }
                _ => return Err("bad pred_kind"),
            };
            let iv = pr.wrapping_add(deltas[i]);
            let nf = if nf_code == 0 { minimal_nfrac(iv, max_sc) } else { nf_code - 1 };
            if nf > max_sc { return Err("m2 nf oob"); }
            out.data.extend_from_slice(pref);
            fmt_dec_var(iv, max_sc, nf, &mut out.data);
            out.offs.push(out.data.len() as u32);
            my_orig_nums[perm[i]] = Some(iv);
            prev = iv;
        }
    }
    Ok((out, my_orig_nums, max_sc))
}

fn dec_col_mode4(buf: &[u8], m: usize, perm: &[usize], decoded_nums: &[Option<Vec<Option<i128>>>]) -> Result<(ColData, Vec<Option<i128>>), &'static str> {
    if buf.len() < 4 { return Err("m4 hdr EOF"); }
    let sep = buf[0]; let tz_z = buf[1] != 0; let fd = buf[2];
    if fd > 9 { return Err("m4 fd oob"); }
    let has_p = (buf[3] & 1) != 0; let eff_unit: i128 = if (buf[3] & 2) != 0 { 1000 } else { 1 };
    let mut p = 4usize;
    let pcol = if has_p {
        let v = *buf.get(p).ok_or("m4 pcol EOF")? as usize;
        p += 1; Some(v)
    } else { None };
    let rd = |o: usize| -> Result<usize, &'static str> {
        let e = o.checked_add(4).ok_or("m4 u32 oob")?;
        let s = buf.get(o..e).ok_or("m4 u32 EOF")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    let n_exc = rd(p)?; let l1 = rd(p + 4)?; let l2 = rd(p + 8)?; let l3 = rd(p + 12)?; let l4 = rd(p + 16)?; p += 20;
    let take = |pos: &mut usize, ln: usize| -> Result<&[u8], &'static str> {
        let e = pos.checked_add(ln).ok_or("m4 oob")?;
        let s = buf.get(*pos..e).ok_or("m4 EOF")?;
        *pos = e; Ok(s)
    };
    let deltas = dec_i128_deltas(take(&mut p, l1)?, m)?;
    let flags = dec_best(take(&mut p, l2)?)?;
    let eidx = dec_best(take(&mut p, l3)?)?;
    let eraw = dec_best(take(&mut p, l4)?)?;
    if flags.len() < m || n_exc > m { return Err("m4 flags/exc oob"); }
    let (mut ep, mut rp, mut last_i) = (0usize, 0usize, 0usize);
    let mut excs: Vec<(usize, &[u8])> = Vec::with_capacity(n_exc);
    for _ in 0..n_exc {
        last_i = last_i.saturating_add(get_uvarint(&eidx, &mut ep));
        let ln = get_uvarint(&eraw, &mut rp);
        let end = rp.checked_add(ln).ok_or("m4 eraw oob")?;
        excs.push((last_i, eraw.get(rp..end).ok_or("m4 eraw EOF")?));
        rp = end;
    }
    let mut out = ColData::with_capacity(m, m.saturating_mul(22));
    let mut my_orig = vec![None; m];
    let mut prev = 0i128; let mut ei = 0usize;
    for i in 0..m {
        match flags[i] {
            1 => out.push(b""),
            2 => { out.push(excs.get(ei).ok_or("m4 exc oob")?.1); ei += 1; }
            _ => {
                let pr = if let Some(pc) = pcol {
                    decoded_nums.get(pc).and_then(|o| o.as_ref()).and_then(|v| v.get(perm[i]).copied()).ok_or("m4 pcol bad")?.unwrap_or(0)
                } else { prev };
                let iv = pr.wrapping_add(deltas[i].wrapping_mul(eff_unit));
                fmt_iso_ts(iv as i64, sep, tz_z, fd, &mut out.data);
                out.offs.push(out.data.len() as u32);
                my_orig[perm[i]] = Some(iv);
                prev = iv;
            }
        }
    }
    Ok((out, my_orig))
}

fn decode_cvna_v2(arch: &[u8]) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 20 || &arch[..4] != b"CVN2" { return Err("bad CVN2"); }
    let rd = |o: usize| -> Result<usize, &'static str> {
        let e = o.checked_add(4).ok_or("cvn2 u32 oob")?;
        let s = arch.get(o..e).ok_or("cvn2 u32 EOF")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    let raw_len = rd(4)?;
    if raw_len == u32::MAX as usize { return Ok(arch[8..].to_vec()); }
    if raw_len > 64 * 1024 * 1024 { return Err("cvn2 raw_len cap"); }
    let tot_lines = rd(8)?; let m = rd(12)?;
    let delim = arch[16]; let ncols = u16::from_le_bytes([arch[17], arch[18]]) as usize;
    if ncols == 0 || ncols > 4096 || m > tot_lines || tot_lines > raw_len.saturating_add(1) {
        return Err("cvn2 geometry oob");
    }
    let u_end = arch[19]; let mut p = 20usize;
    let ends: Vec<u8> = if u_end != 0xFF { vec![u_end; m] } else {
        let el = rd(p)?; p += 4;
        let end = p.checked_add(el).ok_or("cvn2 ends oob")?;
        let v = dec_best(arch.get(p..end).ok_or("cvn2 ends EOF")?)?;
        if v.len() < m { return Err("cvn2 ends short"); }
        p = end; v
    };
    let np = rd(p)?; p += 4;
    if np > tot_lines { return Err("cvn2 np oob"); }
    let mut patches = Vec::with_capacity(np);
    for _ in 0..np {
        let li = rd(p)?; let ln = rd(p + 4)?; p += 8;
        let end = p.checked_add(ln).ok_or("cvn2 patch oob")?;
        patches.push((li, arch.get(p..end).ok_or("cvn2 patch EOF")?));
        p = end;
    }
    let mut metas = Vec::with_capacity(ncols);
    let mut seen_c = vec![false; ncols];
    for _ in 0..ncols {
        let mb = arch.get(p..p.checked_add(7).ok_or("cvn2 meta oob")?).ok_or("cvn2 meta EOF")?;
        let col_i = mb[0] as usize;
        if col_i >= ncols || seen_c[col_i] { return Err("cvn2 bad col perm"); }
        seen_c[col_i] = true;
        metas.push((col_i, mb[1] != 0, mb[2], rd(p + 3)?));
        p += 7;
    }
    let mut slices = Vec::with_capacity(ncols);
    for &(_, _, _, ln) in &metas {
        let end = p.checked_add(ln).ok_or("cvn2 slice oob")?;
        slices.push(arch.get(p..end).ok_or("cvn2 slice EOF")?);
        p = end;
    }
    if p != arch.len() { return Err("cvn2 trailing bytes"); }

    let is_indep: Vec<bool> = metas.iter().zip(slices.iter()).map(|(&(_, _, mode, _), &sl)| {
        matches!(mode, 0 | 1 | 3 | 7) || (dec_col_dep_meta(mode, sl).is_empty() && matches!(mode, 2 | 4))
    }).collect();

    let mut orig_cols: Vec<Option<ColData>> = vec![None; ncols];
    let mut orig_nums: Vec<Option<Vec<Option<i128>>>> = vec![None; ncols];
    let mut orig_scales: Vec<u8> = vec![0u8; ncols];
    let mut sorted_dec: Vec<Option<ColData>> = vec![None; ncols];

    let indep_res: Vec<(usize, Result<(ColData, Option<Vec<Option<i128>>>), &'static str>)> = thread::scope(|sc| {
        let hs: Vec<_> = (0..ncols).filter(|&si| is_indep[si] && matches!(metas[si].2, 0 | 1 | 3 | 7)).map(|si| {
            let mode = metas[si].2; let sl = slices[si];
            sc.spawn(move || (si, dec_col_independent(mode, sl, m).map(|c| (c, None))))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or((0, Err("cvn2 worker panic")))).collect()
    });
    for (si, r) in indep_res { sorted_dec[si] = Some(r?.0); }

    let mut perm: Vec<usize> = (0..m).collect();
    for (si, &(c, is_key, mode, _)) in metas.iter().enumerate() {
        let sl = slices[si];
        let oc = if let Some(sc) = sorted_dec[si].take() {
            ColData::reorder_from_perm(&sc, &perm)
        } else {
            let sc = match mode {
                2 => {
                    let (cd, nm, sc) = dec_col_mode2(sl, m, &perm, &orig_nums, &orig_scales)?;
                    orig_nums[c] = Some(nm);
                    orig_scales[c] = sc;
                    cd
                }
                4 => {
                    let (cd, nm) = dec_col_mode4(sl, m, &perm, &orig_nums)?;
                    orig_nums[c] = Some(nm);
                    cd
                }
                5 => {
                    if sl.len() < 10 { return Err("m5 hdr EOF"); }
                    let tag = sl[0]; let pc = sl[1] as usize;
                    let pcol = orig_cols.get(pc).and_then(|o| o.as_ref()).ok_or("m5 pcol missing")?;
                    if tag == 0 {
                        let l1 = rd_sl(sl, 2)?; let l2 = rd_sl(sl, 6)?;
                        let e1 = 10usize.checked_add(l1).ok_or("m5 e1")?;
                        let e2 = e1.checked_add(l2).ok_or("m5 e2")?;
                        let fl = dec_best(sl.get(10..e1).ok_or("m5 s1")?)?;
                        let er = dec_best(sl.get(e1..e2).ok_or("m5 s2")?)?;
                        if fl.len() < m { return Err("m5 fl short"); }
                        let mut out = ColData::with_capacity(m, m.saturating_mul(6)); let mut rp = 0usize;
                        for i in 0..m {
                            if fl[i] == 0 { out.push(pcol.get(perm[i])); }
                            else {
                                let ln = get_uvarint(&er, &mut rp);
                                let end = rp.checked_add(ln).ok_or("m5 er oob")?;
                                out.push(er.get(rp..end).ok_or("m5 er EOF")?);
                                rp = end;
                            }
                        }
                        out
                    } else {
                        if sl.len() < 14 { return Err("m5t1 hdr EOF"); }
                        let l1 = rd_sl(sl, 2)?; let l2 = rd_sl(sl, 6)?; let l3 = rd_sl(sl, 10)?;
                        let e1 = 14usize.checked_add(l1).ok_or("m5t1 e1")?;
                        let e2 = e1.checked_add(l2).ok_or("m5t1 e2")?;
                        let e3 = e2.checked_add(l3).ok_or("m5t1 e3")?;
                        let ok = dec_best(sl.get(14..e1).ok_or("m5t1 s1")?)?;
                        let suffs = dec_lcp_to_coldata(sl.get(e1..e2).ok_or("m5t1 s2")?, m)?;
                        let er = dec_best(sl.get(e2..e3).ok_or("m5t1 s3")?)?;
                        if ok.len() < m { return Err("m5t1 ok short"); }
                        let mut out = ColData::with_capacity(m, m.saturating_mul(10)); let mut rp = 0usize;
                        for i in 0..m {
                            if ok[i] == 0 {
                                out.data.extend_from_slice(pcol.get(perm[i]));
                                out.data.extend_from_slice(suffs.get(i));
                                out.offs.push(out.data.len() as u32);
                            } else {
                                let ln = get_uvarint(&er, &mut rp);
                                let end = rp.checked_add(ln).ok_or("m5t1 er oob")?;
                                out.push(er.get(rp..end).ok_or("m5t1 er EOF")?);
                                rp = end;
                            }
                        }
                        out
                    }
                }
                6 => {
                    if sl.len() < 15 { return Err("m6 hdr EOF"); }
                    let pc = sl[0] as usize;
                    let k = u16::from_le_bytes([sl[1], sl[2]]) as usize;
                    let l1 = rd_sl(sl, 3)?; let l2 = rd_sl(sl, 7)?; let l3 = rd_sl(sl, 11)?;
                    let e1 = 15usize.checked_add(l1).ok_or("m6 e1")?;
                    let e2 = e1.checked_add(l2).ok_or("m6 e2")?;
                    let e3 = e2.checked_add(l3).ok_or("m6 e3")?;
                    let tcol = dec_lcp_to_coldata(sl.get(15..e1).ok_or("m6 s1")?, k)?;
                    let fl = dec_best(sl.get(e1..e2).ok_or("m6 s2")?)?;
                    let er = dec_best(sl.get(e2..e3).ok_or("m6 s3")?)?;
                    if fl.len() < m { return Err("m6 fl short"); }
                    let pcol = orig_cols.get(pc).and_then(|o| o.as_ref()).ok_or("m6 pcol missing")?;
                    let mut uniq: Vec<&[u8]> = (0..m).map(|r| pcol.get(r)).collect();
                    uniq.sort_unstable(); uniq.dedup();
                    let mp: HashMap<&[u8], usize> = uniq.iter().enumerate().map(|(i, &s)| (s, i)).collect();
                    let mut out = ColData::with_capacity(m, m.saturating_mul(8)); let mut rp = 0usize;
                    for i in 0..m {
                        if fl[i] == 0 {
                            let tid = *mp.get(pcol.get(perm[i])).ok_or("m6 mp missing")?;
                            if tid >= k { return Err("m6 tid oob"); }
                            out.push(tcol.get(tid));
                        } else {
                            let ln = get_uvarint(&er, &mut rp);
                            let end = rp.checked_add(ln).ok_or("m6 er oob")?;
                            out.push(er.get(rp..end).ok_or("m6 er EOF")?);
                            rp = end;
                        }
                    }
                    out
                }
                _ => return Err("bad mode"),
            };
            ColData::reorder_from_perm(&sc, &perm)
        };
        if is_key {
            let mut uniq: Vec<&[u8]> = (0..m).map(|r| oc.get(r)).collect();
            uniq.sort_unstable(); uniq.dedup();
            let mp: HashMap<&[u8], usize> = uniq.iter().enumerate().map(|(i, &s)| (s, i)).collect();
            let k = uniq.len();
            let mut cnt = vec![0usize; k];
            let ids: Vec<usize> = (0..m).map(|r| mp[oc.get(r)]).collect();
            for &r in &perm { cnt[ids[r]] += 1; }
            let mut off = vec![0usize; k]; let mut s = 0;
            for i in 0..k { off[i] = s; s += cnt[i]; }
            let mut np = vec![0usize; m];
            for &r in &perm { let id = ids[r]; np[off[id]] = r; off[id] += 1; }
            perm = np;
        }
        orig_cols[c] = Some(oc);
    }

    let mut out = Vec::with_capacity(raw_len);
    let mut gi = 0usize; let mut pi = 0usize;
    for li in 0..tot_lines {
        if pi < patches.len() && patches[pi].0 == li {
            out.extend_from_slice(patches[pi].1);
            pi += 1;
        } else {
            if gi >= m { return Err("cvn2 row oob"); }
            for c in 0..ncols {
                if c > 0 { out.push(delim); }
                out.extend_from_slice(orig_cols[c].as_ref().ok_or("cvn2 missing col")?.get(gi));
            }
            if ends[gi] == 0 { out.push(b'\n'); } else if ends[gi] == 1 { out.extend_from_slice(b"\r\n"); }
            gi += 1;
        }
    }
    if out.len() != raw_len { return Err("cvn2 len mismatch"); }
    Ok(out)
}

#[inline(always)]
fn rd_sl(b: &[u8], o: usize) -> Result<usize, &'static str> {
    let e = o.checked_add(4).ok_or("rd_sl oob")?;
    let s = b.get(o..e).ok_or("rd_sl EOF")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
}


pub fn encode_cvna_v3_payload(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 1024 || data.len() > 32 * 1024 * 1024 {
        return None;
    }
    let out = encode_cvna_v2(data);
    if out.len() >= 8 && &out[..4] == b"CVN2" && out.len() < data.len() {
        let raw_len = u32::from_le_bytes([out[4], out[5], out[6], out[7]]);
        if raw_len != u32::MAX {
            return Some(out);
        }
    }
    None
}

pub fn decode_cvna_v3_payload(arch: &[u8], expected_len: usize) -> Result<Vec<u8>, prism_isa::IsaError> {
    if arch.len() < 8 || &arch[..4] != b"CVN2" {
        return Err(prism_isa::IsaError::CorruptStream("invalid CVN2 header"));
    }
    let raw_len = u32::from_le_bytes([arch[4], arch[5], arch[6], arch[7]]) as usize;
    if raw_len == u32::MAX as usize || raw_len != expected_len || (raw_len as u64) > crate::limits::MAX_CLUSTER_UNCOMP_BYTES {
        return Err(prism_isa::IsaError::CorruptStream("CVN2 orig_len mismatch"));
    }
    let out = decode_cvna_v2(arch).map_err(prism_isa::IsaError::CorruptStream)?;
    if out.len() != expected_len {
        return Err(prism_isa::IsaError::CorruptStream("CVN2 decoded length mismatch"));
    }
    Ok(out)
}
