#![forbid(unsafe_code)]

//! Blind `A06 + A12 v4` structured-binary transform + fast 4-lane rANS/LZ decoder
//! (`ENGINEERING_ONLY / NO_NOVELTY`; credits: `RadixZip` VLDB 2007 / `PBWT` 2014 /
//! `US 8,010,510 B1` counsel awareness flag).
//!
//! - Blindly discovers stride `B in {2,3,4,6,8,9,12,16}` and phase `skip` (charging dense table cost).
//! - Blindly orders columns by H0 entropy; screens each column for `RLE0(d1)`, `o0`, `nibble`,
//!   `raw`, `A12(d1)`, and `A12(raw)`.
//! - Hardened decoder: zero panics, checked arithmetic/bounds, rejects duplicate `order` perms,
//!   bad `Kraft != 4096`, invalid match distances, or `orig_len` mismatches.

use std::thread;

use prism_isa::IsaError;

use crate::limits::MAX_CLUSTER_UNCOMP_BYTES;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 23;
const MAX_SYMS: usize = 256;
const MIN_MATCH: usize = 2;
const MAX_MATCH: usize = 273;
const WINDOW: usize = 1024 * 1024;
const HASH_BITS: usize = 19;
const MAX_CHAIN: usize = 64;
const MAX_A06_BYTES: usize = 64 * 1024 * 1024;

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
        let mut f32_a = [0u32; MAX_SYMS];
        let mut sum = 0u32;
        let mut rems = Vec::with_capacity(act.len());
        for &s in &act {
            let num = (counts[s] as u128) * (PROB_SCALE as u128);
            let v = ((num / tot as u128) as u32).max(1);
            f32_a[s] = v;
            sum += v;
            rems.push(((num % tot as u128) as u64, s));
        }
        if sum < PROB_SCALE {
            rems.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut need = PROB_SCALE - sum;
            let mut i = 0;
            while need > 0 {
                f32_a[rems[i % rems.len()].1] += 1;
                need -= 1;
                i += 1;
            }
        } else if sum > PROB_SCALE {
            let mut ex = sum - PROB_SCALE;
            let mut ord = act.clone();
            ord.sort_unstable_by(|&a, &b| f32_a[b].cmp(&f32_a[a]).then(a.cmp(&b)));
            while ex > 0 {
                for &s in &ord {
                    if ex == 0 {
                        break;
                    }
                    if f32_a[s] > 1 {
                        f32_a[s] -= 1;
                        ex -= 1;
                    }
                }
            }
        }
        for s in 0..nsyms {
            freq[s] = f32_a[s] as u16;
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
        Self {
            nsyms,
            freq,
            cum,
            lut,
            is_const,
        }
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

    fn deser(buf: &[u8], pos: &mut usize, nsyms: usize) -> Result<Self, IsaError> {
        let tag = *buf.get(*pos).ok_or(IsaError::UnexpectedEof)?;
        *pos += 1;
        let mut freq = [0u16; MAX_SYMS];
        if tag == 0xFE {
            let c = *buf.get(*pos).ok_or(IsaError::UnexpectedEof)?;
            *pos += 1;
            if (c as usize) >= nsyms {
                return Err(IsaError::CorruptStream("A06 const sym out of range"));
            }
            freq[c as usize] = PROB_SCALE as u16;
            return Ok(Self::build(freq, nsyms, Some(c)));
        }
        let mut sum = 0u32;
        if tag == 0xFF {
            if nsyms != 256 || pos.checked_add(384).is_none_or(|e| e > buf.len()) {
                return Err(IsaError::UnexpectedEof);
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
                let s = *buf.get(*pos).ok_or(IsaError::UnexpectedEof)? as usize;
                *pos += 1;
                if s >= nsyms {
                    return Err(IsaError::CorruptStream("A06 sym out of range"));
                }
                let lo = *buf.get(*pos).ok_or(IsaError::UnexpectedEof)? as u16;
                *pos += 1;
                let f = if (lo & 0x80) != 0 {
                    let hi = *buf.get(*pos).ok_or(IsaError::UnexpectedEof)? as u16;
                    *pos += 1;
                    (lo & 0x7F) | (hi << 7)
                } else {
                    lo
                };
                if f == 0 {
                    return Err(IsaError::CorruptStream("A06 zero freq entry"));
                }
                freq[s] = f;
                sum += f as u32;
            }
        }
        if sum != PROB_SCALE {
            return Err(IsaError::CorruptStream("A06 Kraft sum != 4096"));
        }
        Ok(Self::build(freq, nsyms, None))
    }
}

fn rd_u32(buf: &[u8], off: usize) -> Result<usize, IsaError> {
    let end = off.checked_add(4).ok_or(IsaError::UnexpectedEof)?;
    let s = buf.get(off..end).ok_or(IsaError::UnexpectedEof)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
}

fn init_rans(x: &[u8]) -> Result<[u32; 4], IsaError> {
    if x.len() < 16 {
        return Err(IsaError::UnexpectedEof);
    }
    Ok([
        u32::from_le_bytes([x[0], x[1], x[2], x[3]]),
        u32::from_le_bytes([x[4], x[5], x[6], x[7]]),
        u32::from_le_bytes([x[8], x[9], x[10], x[11]]),
        u32::from_le_bytes([x[12], x[13], x[14], x[15]]),
    ])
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
    for s in st {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &b in rev.iter().rev() {
        out.push(b);
    }
    out
}

#[inline(always)]
fn rans_step(
    st: &mut [u32; 4],
    lane: usize,
    t: &RansTbl,
    d: &[u8],
    p: &mut usize,
) -> Result<u8, IsaError> {
    let x = st[lane];
    let slot = x & (PROB_SCALE - 1);
    let s = t.lut[slot as usize];
    let f = t.freq[s as usize] as u32;
    let c = t.cum[s as usize] as u32;
    if f == 0 {
        return Err(IsaError::CorruptStream("A06 rANS zero freq"));
    }
    let mut nx = f
        .checked_mul(x >> PROB_BITS)
        .and_then(|v| v.checked_add(slot))
        .and_then(|v| v.checked_sub(c))
        .ok_or(IsaError::CorruptStream("A06 rANS state overflow"))?;
    while nx < RANS_L {
        let b = *d.get(*p).ok_or(IsaError::UnexpectedEof)?;
        *p += 1;
        nx = (nx << 8) | b as u32;
    }
    st[lane] = nx;
    Ok(s)
}

#[inline(always)]
fn dist_to_slot(d: u32) -> (u8, u32, u32) {
    let dm = d - 1;
    if dm < 4 {
        return (dm as u8, 0, 0);
    }
    let msb = 31 - dm.leading_zeros();
    (
        ((msb << 1) + ((dm >> (msb - 1)) & 1)) as u8,
        dm & ((1u32 << (msb - 1)) - 1),
        msb - 1,
    )
}

#[inline(always)]
fn slot_to_be(s: u8) -> Result<(u32, u32), IsaError> {
    if s < 4 {
        return Ok((s as u32 + 1, 0));
    }
    if s >= 48 {
        return Err(IsaError::CorruptStream("A06 dist slot out of range"));
    }
    let eb = (s as u32 >> 1) - 1;
    Ok((((2 | (s as u32 & 1)) << eb) + 1, eb))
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
fn len_slot_be(s: u8) -> Result<(usize, u32), IsaError> {
    Ok(if s < 16 {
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
    } else if s == 36 {
        (MIN_MATCH + 264, 4)
    } else {
        return Err(IsaError::CorruptStream("A06 len slot out of range"));
    })
}

struct BW {
    b: Vec<u8>,
    a: u64,
    n: u32,
}
impl BW {
    fn new() -> Self {
        Self {
            b: Vec::new(),
            a: 0,
            n: 0,
        }
    }
    #[inline(always)]
    fn put(&mut self, v: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        self.a |= (v as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.b.push((self.a & 0xFF) as u8);
            self.a >>= 8;
            self.n -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.b.push((self.a & 0xFF) as u8);
        }
        self.b
    }
}

struct BR<'a> {
    b: &'a [u8],
    p: usize,
    a: u64,
    n: u32,
}
impl<'a> BR<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self {
            b,
            p: 0,
            a: 0,
            n: 0,
        }
    }
    #[inline(always)]
    fn get(&mut self, bits: u32) -> u32 {
        if bits == 0 {
            return 0;
        }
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

#[derive(Clone, Copy)]
enum Tok {
    Lit(u8),
    LitMm,
    Rep(u8, u16),
    Match(u32, u16),
}

fn enc_a12_compact(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let hbits = (n.max(16).next_power_of_two().trailing_zeros() + 2).clamp(11, HASH_BITS as u32);
    let hsz = 1usize << hbits;
    let mut head4 = vec![u32::MAX; hsz];
    let mut prev4 = vec![u32::MAX; n];
    let mut head2 = vec![u32::MAX; 65536];
    let mut offsets = Vec::with_capacity(n + 1);
    let mut entries: Vec<(u32, u16)> = Vec::with_capacity(n.saturating_mul(2));
    for pos in 0..n {
        offsets.push(entries.len() as u32);
        if pos + 2 <= n {
            let k2 = ((data[pos] as usize) << 8) | data[pos + 1] as usize;
            let c2 = head2[k2];
            head2[k2] = pos as u32;
            if c2 != u32::MAX && pos - c2 as usize <= 512 {
                let lim = MAX_MATCH.min(n - pos);
                let mut l = 2;
                while l < lim && data[c2 as usize + l] == data[pos + l] {
                    l += 1;
                }
                entries.push(((pos - c2 as usize) as u32, l as u16));
            }
        }
        if pos + 4 <= n {
            let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
            let h = (v.wrapping_mul(0x9E37_79B1) >> (32 - hbits)) as usize;
            let mut c = head4[h];
            prev4[pos] = c;
            head4[h] = pos as u32;
            let mut st = 0;
            let mut bl = 3;
            let lim = MAX_MATCH.min(n - pos);
            while c != u32::MAX && st < MAX_CHAIN {
                let cp = c as usize;
                let d = pos - cp;
                if d > WINDOW {
                    break;
                }
                if data[cp + bl] == data[pos + bl]
                    && data[cp] == data[pos]
                    && data[cp + 1] == data[pos + 1]
                {
                    let mut l = 0;
                    while l < lim && data[cp + l] == data[pos + l] {
                        l += 1;
                    }
                    if l > bl {
                        entries.push((d as u32, l as u16));
                        bl = l;
                        if l == lim {
                            break;
                        }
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
    let mut dst_t = vec![
        RansTbl::from_counts(
            &(0..48).map(|i| (48 - i.min(44)) as u64).collect::<Vec<_>>(),
            48,
        );
        2
    ];
    let mut toks = Vec::new();
    for _ in 0..3 {
        let mut fdp = vec![f32::INFINITY; n + 1];
        let mut fprev = vec![0usize; n + 1];
        let mut ftok = vec![Tok::Lit(0); n + 1];
        let mut reps = vec![[1u32, 2, 3, 4]; n + 1];
        let mut pma = vec![0u8; n + 1];
        fdp[0] = 0.0;
        for pos in 0..n {
            let base = fdp[pos];
            if !base.is_finite() {
                continue;
            }
            let rep = reps[pos];
            let tt = &tok_t[pma[pos] as usize];
            let b = data[pos];
            let (lt, lc) = if pos >= rep[0] as usize && data[pos - rep[0] as usize] == b {
                (Tok::LitMm, tt.sym_bits(6))
            } else {
                (Tok::Lit(b), tt.sym_bits(0) + lit_t.sym_bits(b as usize))
            };
            if base + lc < fdp[pos + 1] {
                fdp[pos + 1] = base + lc;
                fprev[pos + 1] = pos;
                ftok[pos + 1] = lt;
                reps[pos + 1] = rep;
                pma[pos + 1] = 0;
            }
            let lim = MAX_MATCH.min(n - pos);
            if lim >= MIN_MATCH {
                for ri in 0..4usize {
                    let d = rep[ri] as usize;
                    if d == 0 || d > pos {
                        continue;
                    }
                    let cp = pos - d;
                    if data[cp] != b || data[cp + 1] != data[pos + 1] {
                        continue;
                    }
                    let mut ml = 2;
                    while ml < lim && data[cp + ml] == data[pos + ml] {
                        ml += 1;
                    }
                    let mut nr = rep;
                    let tmp = nr[ri];
                    for j in (1..=ri).rev() {
                        nr[j] = nr[j - 1];
                    }
                    nr[0] = tmp;
                    let tc = tt.sym_bits(1 + ri);
                    for ln in MIN_MATCH..=ml {
                        if ln > 20 && ln != ml && ln != ml - 1 {
                            continue;
                        }
                        let (ls, _, leb) = len_to_slot(ln);
                        let mc = base + tc + len_t[1].sym_bits(ls as usize) + leb as f32;
                        if mc < fdp[pos + ln] {
                            fdp[pos + ln] = mc;
                            fprev[pos + ln] = pos;
                            ftok[pos + ln] = Tok::Rep(ri as u8, ln as u16);
                            reps[pos + ln] = nr;
                            pma[pos + ln] = 1;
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
                    if ln > 16 && ln != ml && ln != ml - 1 {
                        continue;
                    }
                    let (ls, _, leb) = len_to_slot(ln);
                    let mc = base
                        + tc
                        + len_t[0].sym_bits(ls as usize)
                        + leb as f32
                        + dst_t[usize::from(ln > 3)].sym_bits(ds as usize)
                        + deb as f32;
                    if mc < fdp[pos + ln] {
                        fdp[pos + ln] = mc;
                        fprev[pos + ln] = pos;
                        ftok[pos + ln] = Tok::Match(d, ln as u16);
                        reps[pos + ln] = nr;
                        pma[pos + ln] = 1;
                    }
                }
            }
        }
        toks.clear();
        let mut cur = n;
        while cur > 0 {
            toks.push(ftok[cur]);
            cur = fprev[cur];
        }
        toks.reverse();
        let mut tcnt = [[0u64; 7]; 2];
        let mut lcnt = [0u64; 256];
        let mut ncnt = [[0u64; 37]; 2];
        let mut dcnt = [[0u64; 48]; 2];
        let mut pm = 0usize;
        let mut rep = [1u32, 2, 3, 4];
        for &tk in &toks {
            match tk {
                Tok::Lit(b) => {
                    tcnt[pm][0] += 1;
                    lcnt[b as usize] += 1;
                    pm = 0;
                }
                Tok::LitMm => {
                    tcnt[pm][6] += 1;
                    pm = 0;
                }
                Tok::Rep(ri, ln) => {
                    tcnt[pm][1 + ri as usize] += 1;
                    ncnt[1][len_to_slot(ln as usize).0 as usize] += 1;
                    let d = rep[ri as usize];
                    for j in (1..=ri as usize).rev() {
                        rep[j] = rep[j - 1];
                    }
                    rep[0] = d;
                    pm = 1;
                }
                Tok::Match(d, ln) => {
                    tcnt[pm][5] += 1;
                    ncnt[0][len_to_slot(ln as usize).0 as usize] += 1;
                    dcnt[usize::from(ln > 3)][dist_to_slot(d).0 as usize] += 1;
                    rep = [d, rep[0], rep[1], rep[2]];
                    pm = 1;
                }
            }
        }
        tok_t = vec![
            RansTbl::from_counts(&tcnt[0], 7),
            RansTbl::from_counts(&tcnt[1], 7),
        ];
        lit_t = RansTbl::from_counts(&lcnt, 256);
        len_t = vec![
            RansTbl::from_counts(&ncnt[0], 37),
            RansTbl::from_counts(&ncnt[1], 37),
        ];
        dst_t = vec![
            RansTbl::from_counts(&dcnt[0], 48),
            RansTbl::from_counts(&dcnt[1], 48),
        ];
    }
    let mut ts = Vec::new();
    let mut tc = Vec::new();
    let mut ls = Vec::new();
    let mut ns = Vec::new();
    let mut nc = Vec::new();
    let mut ds = Vec::new();
    let mut dc = Vec::new();
    let mut bw = BW::new();
    let mut pm = 0usize;
    let mut rep = [1u32, 2, 3, 4];
    for &tk in &toks {
        tc.push(pm as u8);
        match tk {
            Tok::Lit(b) => {
                ts.push(0);
                ls.push(b);
                pm = 0;
            }
            Tok::LitMm => {
                ts.push(6);
                pm = 0;
            }
            Tok::Rep(ri, ln) => {
                ts.push(1 + ri);
                let (s, ex, eb) = len_to_slot(ln as usize);
                ns.push(s);
                nc.push(1);
                bw.put(ex, eb);
                let d = rep[ri as usize];
                for j in (1..=ri as usize).rev() {
                    rep[j] = rep[j - 1];
                }
                rep[0] = d;
                pm = 1;
            }
            Tok::Match(d, ln) => {
                ts.push(5);
                let (s, ex, eb) = len_to_slot(ln as usize);
                ns.push(s);
                nc.push(0);
                bw.put(ex, eb);
                let (ds0, dex, deb) = dist_to_slot(d);
                ds.push(ds0);
                dc.push(u8::from(ln > 3));
                bw.put(dex, deb);
                rep = [d, rep[0], rep[1], rep[2]];
                pm = 1;
            }
        }
    }
    let tb = rans_enc(&ts, &tc, &tok_t);
    let lb = rans_enc(&ls, &vec![0; ls.len()], &[lit_t.clone()]);
    let nb = rans_enc(&ns, &nc, &len_t);
    let db = rans_enc(&ds, &dc, &dst_t);
    let eb = bw.finish();
    let mut out = Vec::new();
    for t in &tok_t {
        t.ser(&mut out);
    }
    lit_t.ser(&mut out);
    for t in &len_t {
        t.ser(&mut out);
    }
    for t in &dst_t {
        t.ser(&mut out);
    }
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

fn dec_a12_compact(buf: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    let mut p = 0;
    let tok_t = [RansTbl::deser(buf, &mut p, 7)?, RansTbl::deser(buf, &mut p, 7)?];
    let lit_t = RansTbl::deser(buf, &mut p, 256)?;
    let len_t = [RansTbl::deser(buf, &mut p, 37)?, RansTbl::deser(buf, &mut p, 37)?];
    let dst_t = [RansTbl::deser(buf, &mut p, 48)?, RansTbl::deser(buf, &mut p, 48)?];
    let raw_len = rd_u32(buf, p)?;
    let ntok = rd_u32(buf, p + 4)?;
    let tl = rd_u32(buf, p + 8)?;
    let ll = rd_u32(buf, p + 12)?;
    let nl = rd_u32(buf, p + 16)?;
    let dl = rd_u32(buf, p + 20)?;
    let el = rd_u32(buf, p + 24)?;
    p = p.checked_add(28).ok_or(IsaError::UnexpectedEof)?;
    if raw_len != expected_len || (raw_len as u64) > MAX_CLUSTER_UNCOMP_BYTES || ntok > raw_len {
        return Err(IsaError::CorruptStream("A06 A12 header mismatch"));
    }
    let slice_take = |pos: &mut usize, len: usize| -> Result<&[u8], IsaError> {
        let end = pos.checked_add(len).ok_or(IsaError::UnexpectedEof)?;
        let s = buf.get(*pos..end).ok_or(IsaError::UnexpectedEof)?;
        *pos = end;
        Ok(s)
    };
    let tb = slice_take(&mut p, tl)?;
    let lb = slice_take(&mut p, ll)?;
    let nb = slice_take(&mut p, nl)?;
    let db = slice_take(&mut p, dl)?;
    let eb = slice_take(&mut p, el)?;
    if p != buf.len() {
        return Err(IsaError::CorruptStream("A06 A12 trailing bytes"));
    }
    let mut st_t = init_rans(tb)?;
    let mut pt = 16;
    let mut st_l = init_rans(lb)?;
    let mut pl = 16;
    let mut st_n = init_rans(nb)?;
    let mut pn = 16;
    let mut st_d = init_rans(db)?;
    let mut pd = 16;
    let mut br = BR::new(eb);
    let mut out = Vec::with_capacity(raw_len);
    let mut pm = 0usize;
    let mut rep = [1u32, 2, 3, 4];
    let (mut li, mut ni, mut di) = (0usize, 0usize, 0usize);
    for ti in 0..ntok {
        match rans_step(&mut st_t, ti & 3, &tok_t[pm], tb, &mut pt)? {
            0 => {
                let b = rans_step(&mut st_l, li & 3, &lit_t, lb, &mut pl)?;
                li += 1;
                if out.len() >= raw_len {
                    return Err(IsaError::CorruptStream("A06 A12 literal overflow"));
                }
                out.push(b);
                pm = 0;
            }
            6 => {
                let d = rep[0] as usize;
                if d == 0 || d > out.len() || out.len() >= raw_len {
                    return Err(IsaError::CorruptStream("A06 A12 LitMm invalid offset"));
                }
                let b = out[out.len() - d];
                out.push(b);
                pm = 0;
            }
            ts @ 1..=4 => {
                let ri = (ts - 1) as usize;
                let ls = rans_step(&mut st_n, ni & 3, &len_t[1], nb, &mut pn)?;
                ni += 1;
                let (b0, eb0) = len_slot_be(ls)?;
                let ln = b0 + br.get(eb0) as usize;
                let d = rep[ri];
                if d == 0 || (d as usize) > out.len() || out.len().saturating_add(ln) > raw_len {
                    return Err(IsaError::CorruptStream("A06 A12 rep bounds error"));
                }
                for j in (1..=ri).rev() {
                    rep[j] = rep[j - 1];
                }
                rep[0] = d;
                let st = out.len() - d as usize;
                for k in 0..ln {
                    let x = out[st + k];
                    out.push(x);
                }
                pm = 1;
            }
            5 => {
                let ls = rans_step(&mut st_n, ni & 3, &len_t[0], nb, &mut pn)?;
                ni += 1;
                let (b0, eb0) = len_slot_be(ls)?;
                let ln = b0 + br.get(eb0) as usize;
                let ds = rans_step(&mut st_d, di & 3, &dst_t[usize::from(ln > 3)], db, &mut pd)?;
                di += 1;
                let (db0, deb) = slot_to_be(ds)?;
                let d = db0.saturating_add(br.get(deb));
                if d == 0 || (d as usize) > out.len() || out.len().saturating_add(ln) > raw_len {
                    return Err(IsaError::CorruptStream("A06 A12 match bounds error"));
                }
                rep = [d, rep[0], rep[1], rep[2]];
                let st = out.len() - d as usize;
                for k in 0..ln {
                    let x = out[st + k];
                    out.push(x);
                }
                pm = 1;
            }
            _ => return Err(IsaError::CorruptStream("A06 A12 bad token")),
        }
    }
    if out.len() != raw_len {
        return Err(IsaError::CorruptStream("A06 A12 length mismatch"));
    }
    Ok(out)
}

fn delta_enc(s: &[u8]) -> Vec<u8> {
    let mut o = vec![0u8; s.len()];
    let mut p = 0u8;
    for i in 0..s.len() {
        o[i] = s[i].wrapping_sub(p);
        p = s[i];
    }
    o
}
fn delta_dec(s: &[u8]) -> Vec<u8> {
    let mut o = vec![0u8; s.len()];
    let mut p = 0u8;
    for i in 0..s.len() {
        p = p.wrapping_add(s[i]);
        o[i] = p;
    }
    o
}

fn rle0_enc(d: &[u8]) -> Vec<u8> {
    let mut sy = Vec::with_capacity(d.len());
    let mut rn = Vec::new();
    let mut i = 0;
    while i < d.len() {
        if d[i] == 0 {
            let mut j = i + 1;
            while j < d.len() && d[j] == 0 {
                j += 1;
            }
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
    for &b in &sy {
        c1[b as usize] += 1;
    }
    let mut c2 = [0u64; 256];
    for &b in &rn {
        c2[b as usize] += 1;
    }
    let t1 = RansTbl::from_counts(&c1, 256);
    let t2 = RansTbl::from_counts(&c2, 256);
    let b1 = rans_enc(&sy, &vec![0; sy.len()], &[t1.clone()]);
    let b2 = if rn.is_empty() {
        Vec::new()
    } else {
        rans_enc(&rn, &vec![0; rn.len()], &[t2.clone()])
    };
    let mut out = Vec::new();
    t1.ser(&mut out);
    t2.ser(&mut out);
    for v in [d.len(), sy.len(), rn.len(), b1.len(), b2.len()] {
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
    out.extend_from_slice(&b1);
    out.extend_from_slice(&b2);
    out
}

fn rle0_dec(buf: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    let mut p = 0;
    let t1 = RansTbl::deser(buf, &mut p, 256)?;
    let t2 = RansTbl::deser(buf, &mut p, 256)?;
    let target = rd_u32(buf, p)?;
    let n1 = rd_u32(buf, p + 4)?;
    let n2 = rd_u32(buf, p + 8)?;
    let l1 = rd_u32(buf, p + 12)?;
    let l2 = rd_u32(buf, p + 16)?;
    p = p.checked_add(20).ok_or(IsaError::UnexpectedEof)?;
    if target != expected_len || n1 > target || n2 > target {
        return Err(IsaError::CorruptStream("A06 rle0 header mismatch"));
    }
    let e1 = p.checked_add(l1).ok_or(IsaError::UnexpectedEof)?;
    let e2 = e1.checked_add(l2).ok_or(IsaError::UnexpectedEof)?;
    if e2 != buf.len() {
        return Err(IsaError::CorruptStream("A06 rle0 length mismatch"));
    }
    let b1 = &buf[p..e1];
    let b2 = &buf[e1..e2];
    let mut s1 = init_rans(b1)?;
    let mut p1 = 16;
    let mut sy = vec![0u8; n1];
    for (i, slot) in sy.iter_mut().enumerate() {
        *slot = rans_step(&mut s1, i & 3, &t1, b1, &mut p1)?;
    }
    let rn = if n2 == 0 {
        Vec::new()
    } else {
        let mut s2 = init_rans(b2)?;
        let mut p2 = 16;
        let mut v = vec![0u8; n2];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = rans_step(&mut s2, i & 3, &t2, b2, &mut p2)?;
        }
        v
    };
    let mut out = Vec::with_capacity(target);
    let mut rp = 0usize;
    for b in sy {
        if b == 0 {
            let cnt = *rn.get(rp).ok_or(IsaError::CorruptStream("A06 rle0 missing run"))? as usize + 1;
            rp += 1;
            if out.len().saturating_add(cnt) > target {
                return Err(IsaError::CorruptStream("A06 rle0 expansion overflow"));
            }
            out.resize(out.len() + cnt, 0);
        } else {
            if out.len() >= target {
                return Err(IsaError::CorruptStream("A06 rle0 lit overflow"));
            }
            out.push(b);
        }
    }
    if out.len() != target || rp != rn.len() {
        return Err(IsaError::CorruptStream("A06 rle0 final length mismatch"));
    }
    Ok(out)
}

fn h0_bytes(col: &[u8]) -> f64 {
    let mut c = [0u64; 256];
    for &b in col {
        c[b as usize] += 1;
    }
    let n = col.len() as f64;
    if n <= 0.0 {
        return 0.0;
    }
    let ln = n.log2();
    c.iter()
        .filter(|&&v| v > 0)
        .map(|&v| (v as f64) * (ln - (v as f64).log2()))
        .sum::<f64>()
        / 8.0
}

fn stable_sort_u8(perm: &[u32], col: &[u8]) -> Vec<u32> {
    let mut cnt = [0usize; 256];
    for &r in perm {
        cnt[col[r as usize] as usize] += 1;
    }
    let mut off = [0usize; 256];
    let mut s = 0;
    for b in 0..256 {
        off[b] = s;
        s += cnt[b];
    }
    let mut out = vec![0u32; perm.len()];
    for &r in perm {
        let b = col[r as usize] as usize;
        out[off[b]] = r;
        off[b] += 1;
    }
    out
}

fn o0_enc(d: &[u8]) -> Vec<u8> {
    let mut c = [0u64; 256];
    for &b in d {
        c[b as usize] += 1;
    }
    let t = RansTbl::from_counts(&c, 256);
    let body = rans_enc(d, &vec![0; d.len()], &[t.clone()]);
    let mut out = Vec::new();
    t.ser(&mut out);
    out.extend_from_slice(&(d.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn o0_dec(buf: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    let mut p = 0;
    let t = RansTbl::deser(buf, &mut p, 256)?;
    let n = rd_u32(buf, p)?;
    p = p.checked_add(4).ok_or(IsaError::UnexpectedEof)?;
    if n != expected_len {
        return Err(IsaError::CorruptStream("A06 o0 length mismatch"));
    }
    let d = &buf[p..];
    let mut st = init_rans(d)?;
    let mut dp = 16;
    let mut out = vec![0u8; n];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = rans_step(&mut st, i & 3, &t, d, &mut dp)?;
    }
    Ok(out)
}

fn nibble_enc(d: &[u8]) -> Vec<u8> {
    let n = d.len();
    let hi: Vec<u8> = d.iter().map(|&b| b >> 4).collect();
    let lo: Vec<u8> = d.iter().map(|&b| b & 0xF).collect();
    let pack4 = |v: &[u8]| -> Vec<u8> {
        let mut p = vec![0u8; v.len().div_ceil(2)];
        for (i, &x) in v.iter().enumerate() {
            if i & 1 == 0 {
                p[i >> 1] = x;
            } else {
                p[i >> 1] |= x << 4;
            }
        }
        p
    };
    let h_r = o0_enc(&hi);
    let h_p = pack4(&hi);
    let l_r = o0_enc(&lo);
    let l_p = pack4(&lo);
    let (hm, hb) = if h_r.len() < h_p.len() { (1u8, h_r) } else { (0u8, h_p) };
    let (lm, lb) = if l_r.len() < l_p.len() { (1u8, l_r) } else { (0u8, l_p) };
    let mut out = vec![hm, lm];
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&lb);
    out
}

fn nibble_dec(buf: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    if buf.len() < 10 {
        return Err(IsaError::UnexpectedEof);
    }
    let hm = buf[0];
    let lm = buf[1];
    let n = rd_u32(buf, 2)?;
    let hl = rd_u32(buf, 6)?;
    if n != expected_len || 10usize.checked_add(hl).is_none_or(|e| e > buf.len()) {
        return Err(IsaError::CorruptStream("A06 nibble header mismatch"));
    }
    let hb = &buf[10..10 + hl];
    let lb = &buf[10 + hl..];
    let unpack4 = |b: &[u8]| -> Result<Vec<u8>, IsaError> {
        let need = n.div_ceil(2);
        if b.len() != need {
            return Err(IsaError::CorruptStream("A06 nibble packed length mismatch"));
        }
        Ok((0..n)
            .map(|i| if i & 1 == 0 { b[i >> 1] & 0xF } else { b[i >> 1] >> 4 })
            .collect())
    };
    let hi = match hm {
        1 => o0_dec(hb, n)?,
        0 => unpack4(hb)?,
        _ => return Err(IsaError::CorruptStream("A06 bad nibble mode")),
    };
    let lo = match lm {
        1 => o0_dec(lb, n)?,
        0 => unpack4(lb)?,
        _ => return Err(IsaError::CorruptStream("A06 bad nibble mode")),
    };
    Ok((0..n).map(|i| (hi[i] << 4) | lo[i]).collect())
}

fn blind_stride_and_phase(data: &[u8]) -> (usize, usize) {
    let sample = data.len().min(262_144);
    let base_b = (h0_bytes(&data[..sample]) + 385.0).min(sample as f64);
    let body_start = if data.len() <= 32_768 {
        0usize
    } else {
        128usize.min(data.len() / 8)
    };
    let mut best_stride = 1usize;
    let mut best_save = 0.0f64;
    let mut best_ph = 0usize;
    for stride in [2usize, 3, 4, 6, 8, 9, 12, 16] {
        if sample < stride * 128 + body_start {
            continue;
        }
        let m = (sample - body_start) / stride;
        let mut tot = 0.0;
        for c in 0..stride {
            let col: Vec<u8> = (0..m).map(|r| data[body_start + r * stride + c]).collect();
            let act = {
                let mut seen = [false; 256];
                for &b in &col {
                    seen[b as usize] = true;
                }
                seen.iter().filter(|&&x| x).count()
            };
            let tbl_c = if act <= 1 {
                2.0
            } else if act > 140 {
                385.0
            } else {
                (1 + act * 3) as f64
            };
            let hi: Vec<u8> = col.iter().map(|&b| b >> 4).collect();
            let hi_act = {
                let mut s = [false; 16];
                for &x in &hi {
                    s[x as usize] = true;
                }
                s.iter().filter(|&&x| x).count()
            };
            let nib_est =
                (h0_bytes(&hi) + (1 + hi_act * 3) as f64).min(m as f64 * 0.5) + m as f64 * 0.5;
            tot += (h0_bytes(&col) + tbl_c).min(m as f64).min(nib_est);
        }
        let est_scaled = base_b * (m * stride) as f64 / sample as f64;
        let save = est_scaled - tot;
        if save > best_save + 64.0 {
            best_save = save;
            best_stride = stride;
        }
    }
    if best_stride == 1 {
        return (1, 0);
    }
    for d in [2usize, 3, 4, 6, 8] {
        if d < best_stride && best_stride % d == 0 {
            let m = (sample - body_start) / d;
            let mut tot = 0.0;
            for c in 0..d {
                let col: Vec<u8> = (0..m).map(|r| data[body_start + r * d + c]).collect();
                let act = {
                    let mut seen = [false; 256];
                    for &b in &col {
                        seen[b as usize] = true;
                    }
                    seen.iter().filter(|&&x| x).count()
                };
                let tbl_c = if act <= 1 {
                    2.0
                } else if act > 140 {
                    385.0
                } else {
                    (1 + act * 3) as f64
                };
                tot += (h0_bytes(&col) + tbl_c).min(m as f64);
            }
            let est_scaled = base_b * (m * d) as f64 / sample as f64;
            if (est_scaled - tot) >= best_save * 0.94 {
                best_stride = d;
                break;
            }
        }
    }
    let m_ph = ((sample - body_start) / best_stride).min(16_384);
    let mut bh = f64::MAX;
    for ph in 0..best_stride {
        let s = body_start + ph;
        if s + m_ph * best_stride > sample {
            continue;
        }
        let pcols: Vec<Vec<u8>> = (0..best_stride)
            .map(|c| (0..m_ph).map(|r| data[s + r * best_stride + c]).collect())
            .collect();
        let mut ord: Vec<usize> = (0..best_stride).collect();
        ord.sort_by(|&a, &b| h0_bytes(&pcols[a]).total_cmp(&h0_bytes(&pcols[b])));
        let mut perm: Vec<u32> = (0..m_ph as u32).collect();
        let mut h = 0.0;
        let max_steps = best_stride.min(4);
        for step in 0..max_steps {
            let c = ord[step];
            let sc: Vec<u8> = perm.iter().map(|&r| pcols[c][r as usize]).collect();
            let d = delta_enc(&sc);
            h += h0_bytes(&d);
            if step + 1 < max_steps {
                perm = stable_sort_u8(&perm, &pcols[c]);
            }
        }
        if h < bh {
            bh = h;
            best_ph = s % best_stride;
        }
    }
    (best_stride, best_ph)
}

fn encode_with_zmask(
    data: &[u8],
    stride: usize,
    skip: usize,
    try_zmask: bool,
    deadline: Option<std::time::Instant>,
) -> Option<Vec<u8>> {
    let n_all = (data.len().checked_sub(skip)?) / stride;
    if n_all == 0 {
        return None;
    }
    let tail = &data[skip + n_all * stride..];
    if skip > 255 || tail.len() > 255 {
        return None;
    }
    let mut zmask = vec![0u8; n_all];
    let mut zcnt = 0usize;
    if try_zmask {
        for r in 0..n_all {
            let b = skip + r * stride;
            if data[b..b + stride].iter().all(|&x| x == 0) {
                zmask[r] = 1;
                zcnt += 1;
            }
        }
    }
    let use_zmask = try_zmask && zcnt * 100 >= n_all;
    if try_zmask && !use_zmask {
        // Identical to the try_zmask=false pass; bail out instead of doubling encoder time.
        return None;
    }
    let n = if use_zmask { n_all - zcnt } else { n_all };
    if n == 0 {
        return None;
    }
    let zmask_comp = if use_zmask {
        let a = rle0_enc(&zmask);
        let b = o0_enc(&zmask);
        if b.len() < a.len() {
            let mut v = vec![1u8];
            v.extend_from_slice(&b);
            v
        } else {
            let mut v = vec![0u8];
            v.extend_from_slice(&a);
            v
        }
    } else {
        Vec::new()
    };
    let mut cols: Vec<Vec<u8>> = (0..stride).map(|_| Vec::with_capacity(n)).collect();
    for r in 0..n_all {
        if use_zmask && zmask[r] == 1 {
            continue;
        }
        let b = skip + r * stride;
        for c in 0..stride {
            cols[c].push(data[b + c]);
        }
    }
    let mut order: Vec<usize> = (0..stride).collect();
    order.sort_by(|&a, &b| h0_bytes(&cols[a]).total_cmp(&h0_bytes(&cols[b])));

    let mut perm: Vec<u32> = (0..n as u32).collect();
    let mut chunks: Vec<(u8, Vec<u8>)> = Vec::with_capacity(stride);
    for (step, &c) in order.iter().enumerate() {
        if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
            return None;
        }
        let sc: Vec<u8> = perm.iter().map(|&r| cols[c][r as usize]).collect();
        let d = delta_enc(&sc);
        let mut best = (0u8, rle0_enc(&d));
        let o0_sc = o0_enc(&sc);
        if o0_sc.len() < best.1.len() {
            best = (4u8, o0_sc);
        }
        let nb_sc = nibble_enc(&sc);
        if nb_sc.len() < best.1.len() {
            best = (5u8, nb_sc);
        }
        if sc.len() < best.1.len() {
            best = (3u8, sc.clone());
        }
        if best.1.len() < (n * 94) / 100
            && n >= 256
            && best.0 != 3
            && !deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
        {
            let a_raw = enc_a12_compact(&sc);
            let a_d = enc_a12_compact(&d);
            if a_d.len() < a_raw.len() && a_d.len() < best.1.len() {
                best = (1u8, a_d);
            } else if a_raw.len() < best.1.len() {
                best = (2u8, a_raw);
            }
        }
        chunks.push(best);
        if step + 1 < stride {
            perm = stable_sort_u8(&perm, &cols[c]);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"A6B3");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.push(stride as u8);
    out.push(skip as u8);
    out.push(tail.len() as u8);
    out.push(u8::from(use_zmask));
    out.extend_from_slice(&data[..skip]);
    out.extend_from_slice(tail);
    if use_zmask {
        out.extend_from_slice(&(zmask_comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&zmask_comp);
    }
    for &c in &order {
        out.push(c as u8);
    }
    for (m, b) in &chunks {
        out.push(*m);
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    }
    for (_, b) in &chunks {
        out.extend_from_slice(b);
    }
    Some(out)
}

/// Blindly encode a structured binary payload (`A6B3`), returning `None` if no stride
/// beats raw input length (caller retains its existing best frame).
#[cfg(test)]
pub fn encode_a06_a12_payload(data: &[u8]) -> Option<Vec<u8>> {
    encode_a06_a12_payload_with_deadline(data, None)
}

/// Same as `encode_a06_a12_payload`, aborting cleanly if `deadline` elapses.
pub fn encode_a06_a12_payload_with_deadline(
    data: &[u8],
    deadline: Option<std::time::Instant>,
) -> Option<Vec<u8>> {
    if data.len() < 512 || data.len() > MAX_A06_BYTES {
        return None;
    }
    if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
        return None;
    }
    let (stride, skip) = blind_stride_and_phase(data);
    if stride == 1 {
        return None;
    }
    let a = encode_with_zmask(data, stride, skip, false, deadline)?;
    let b = encode_with_zmask(data, stride, skip, true, deadline);
    let best = match b {
        Some(bv) if bv.len() < a.len() => bv,
        _ => a,
    };
    if best.len() < data.len() {
        Some(best)
    } else {
        None
    }
}

/// Hardened decoder for `A6B3` payloads wrapped inside `PZX1(XFORM_A06_A12)`.
pub fn decode_a06_a12_payload(arch: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    if arch.len() < 12 || &arch[..4] != b"A6B3" {
        return Err(IsaError::CorruptStream("invalid A6B3 header"));
    }
    let raw_len = rd_u32(arch, 4)?;
    if raw_len != expected_len || (raw_len as u64) > MAX_CLUSTER_UNCOMP_BYTES {
        return Err(IsaError::CorruptStream("A6B3 orig_len mismatch"));
    }
    let stride = arch[8] as usize;
    let skip = arch[9] as usize;
    let tl = arch[10] as usize;
    let use_zmask = arch[11] != 0;
    if !(2..=16).contains(&stride) || skip.saturating_add(tl) > raw_len {
        return Err(IsaError::CorruptStream("A6B3 bad geometry"));
    }
    let mut p = 12usize;
    let hdr_end = p.checked_add(skip).ok_or(IsaError::UnexpectedEof)?;
    let tail_end = hdr_end.checked_add(tl).ok_or(IsaError::UnexpectedEof)?;
    if tail_end > arch.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let hdr = &arch[p..hdr_end];
    let tail = &arch[hdr_end..tail_end];
    p = tail_end;

    let body_bytes = raw_len - skip - tl;
    if body_bytes % stride != 0 {
        return Err(IsaError::CorruptStream("A6B3 body not divisible by stride"));
    }
    let n_all = body_bytes / stride;
    let zmask = if use_zmask {
        let zl = rd_u32(arch, p)?;
        p = p.checked_add(4).ok_or(IsaError::UnexpectedEof)?;
        if zl == 0 || p.checked_add(zl).is_none_or(|e| e > arch.len()) {
            return Err(IsaError::UnexpectedEof);
        }
        let zt = arch[p];
        let payload = &arch[p + 1..p + zl];
        let z = match zt {
            1 => o0_dec(payload, n_all)?,
            0 => rle0_dec(payload, n_all)?,
            _ => return Err(IsaError::CorruptStream("A6B3 bad zmask mode")),
        };
        p += zl;
        z
    } else {
        Vec::new()
    };
    let zcnt = if use_zmask {
        zmask.iter().filter(|&&x| x != 0).count()
    } else {
        0
    };
    let n = n_all.checked_sub(zcnt).ok_or(IsaError::CorruptStream("A6B3 zcnt overflow"))?;
    if p.checked_add(stride).is_none_or(|e| e > arch.len()) {
        return Err(IsaError::UnexpectedEof);
    }
    let mut seen = [false; 16];
    let mut order = Vec::with_capacity(stride);
    for &b in &arch[p..p + stride] {
        let c = b as usize;
        if c >= stride || seen[c] {
            return Err(IsaError::CorruptStream("A6B3 invalid column permutation"));
        }
        seen[c] = true;
        order.push(c);
    }
    p += stride;

    let mut metas = Vec::with_capacity(stride);
    for _ in 0..stride {
        let mode = *arch.get(p).ok_or(IsaError::UnexpectedEof)?;
        let ln = rd_u32(arch, p + 1)?;
        p = p.checked_add(5).ok_or(IsaError::UnexpectedEof)?;
        metas.push((mode, ln));
    }
    let mut slices = Vec::with_capacity(stride);
    for &(_, ln) in &metas {
        let end = p.checked_add(ln).ok_or(IsaError::UnexpectedEof)?;
        if end > arch.len() {
            return Err(IsaError::UnexpectedEof);
        }
        slices.push(&arch[p..end]);
        p = end;
    }
    if p != arch.len() {
        return Err(IsaError::CorruptStream("A6B3 trailing bytes"));
    }

    let dec_cols: Vec<Result<Vec<u8>, IsaError>> = if n < 4096 || stride <= 2 {
        (0..stride)
            .map(|i| decode_one_col(metas[i].0, slices[i], n))
            .collect()
    } else {
        thread::scope(|sc| {
            let hs: Vec<_> = (0..stride)
                .map(|i| {
                    let (m, sl) = (metas[i].0, slices[i]);
                    sc.spawn(move || decode_one_col(m, sl, n))
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap_or(Err(IsaError::CorruptStream("A6B3 worker panicked"))))
                .collect()
        })
    };

    let mut sorted_cols = Vec::with_capacity(stride);
    for r in dec_cols {
        sorted_cols.push(r?);
    }
    let mut cols: Vec<Vec<u8>> = vec![vec![0u8; n]; stride];
    let mut perm: Vec<u32> = (0..n as u32).collect();
    for step in 0..stride {
        let c = order[step];
        let sc = &sorted_cols[step];
        for i in 0..n {
            cols[c][perm[i] as usize] = sc[i];
        }
        if step + 1 < stride {
            perm = stable_sort_u8(&perm, &cols[c]);
        }
    }
    let mut out = Vec::with_capacity(raw_len);
    out.extend_from_slice(hdr);
    let mut nz_i = 0usize;
    for r in 0..n_all {
        if use_zmask && zmask[r] != 0 {
            out.resize(out.len() + stride, 0);
        } else {
            for col in &cols {
                out.push(col[nz_i]);
            }
            nz_i += 1;
        }
    }
    out.extend_from_slice(tail);
    if out.len() != raw_len {
        return Err(IsaError::CorruptStream("A6B3 final length mismatch"));
    }
    Ok(out)
}

fn decode_one_col(mode: u8, sl: &[u8], n: usize) -> Result<Vec<u8>, IsaError> {
    match mode {
        0 => Ok(delta_dec(&rle0_dec(sl, n)?)),
        1 => Ok(delta_dec(&dec_a12_compact(sl, n)?)),
        2 => dec_a12_compact(sl, n),
        3 => {
            if sl.len() != n {
                return Err(IsaError::CorruptStream("A6B3 raw col length mismatch"));
            }
            Ok(sl.to_vec())
        }
        4 => o0_dec(sl, n),
        5 => nibble_dec(sl, n),
        _ => Err(IsaError::CorruptStream("A6B3 unknown col mode")),
    }
}
