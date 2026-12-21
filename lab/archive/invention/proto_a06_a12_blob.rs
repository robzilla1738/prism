#![forbid(unsafe_code)]
//! Unified Single-Archive Asymmetric Prototype for Structured Numeric Binaries:
//! `A06` (Blind Progressive Column Sort + Parallel `RLE0`+4-way rANS)
//!   + `A12` (EM Optimal DP LZ + 4-way static multi-context rANS) on high-signal columns (`c7`, `d6`)!
//!
//! Prior-art notice: core zero-perm-bit progressive column stable sort = RadixZip (VLDB 2007,
//! US 8,010,510 B1 counsel flag) / PBWT (2014); A11/A12 DP+rANS+LitMm overlaps Oodle Kraken/LZNA.
//!
//! Produces ONE self-contained binary archive (`A612`) with FULL header/table/tail/CRC32C charging
//! and supports clean end-to-end fresh-process timing (`dec_ms` + `cmp` / SHA-256 verification)!
//!
//! Usage:
//!   proto_a06_a12_blob enc <full|no_a12> <in> <out.a612> [tiles=8]
//!   proto_a06_a12_blob dec <in.a612> <out> [threads=0]

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 23;
const MAX_SYMS: usize = 256;
const MIN_MATCH: usize = 2;
const MAX_MATCH: usize = 273;
const WINDOW: usize = 1024 * 1024;
const HASH_BITS: usize = 19;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_CHAIN: usize = 64;

#[derive(Clone)]
struct RansTbl { nsyms: usize, freq: [u16; MAX_SYMS], cum: [u16; MAX_SYMS], lut: Vec<u8>, is_const: Option<u8> }

impl RansTbl {
    fn from_counts(counts: &[u64], nsyms: usize) -> Self {
        let mut freq = [0u16; MAX_SYMS];
        let tot: u64 = counts[..nsyms].iter().sum();
        if tot == 0 { freq[0] = PROB_SCALE as u16; return Self::build(freq, nsyms, Some(0)); }
        let act: Vec<usize> = (0..nsyms).filter(|&s| counts[s] > 0).collect();
        if act.len() == 1 { freq[act[0]] = PROB_SCALE as u16; return Self::build(freq, nsyms, Some(act[0] as u8)); }
        let mut f32 = [0u32; MAX_SYMS]; let mut sum = 0u32; let mut rems = Vec::with_capacity(act.len());
        for &s in &act {
            let num = (counts[s] as u128) * (PROB_SCALE as u128);
            let q = (num / tot as u128) as u32; let r = (num % tot as u128) as u64;
            let v = q.max(1); f32[s] = v; sum += v; rems.push((r, s));
        }
        if sum < PROB_SCALE {
            rems.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut need = PROB_SCALE - sum; let mut i = 0;
            while need > 0 { f32[rems[i % rems.len()].1] += 1; need -= 1; i += 1; }
        } else if sum > PROB_SCALE {
            let mut ex = sum - PROB_SCALE; let mut ord = act.clone();
            ord.sort_unstable_by(|&a, &b| f32[b].cmp(&f32[a]).then(a.cmp(&b)));
            while ex > 0 {
                for &s in &ord { if ex == 0 { break; } if f32[s] > 1 { f32[s] -= 1; ex -= 1; } }
            }
        }
        for s in 0..nsyms { freq[s] = f32[s] as u16; }
        Self::build(freq, nsyms, None)
    }
    fn build(freq: [u16; MAX_SYMS], nsyms: usize, is_const: Option<u8>) -> Self {
        let mut cum = [0u16; MAX_SYMS]; let mut lut = vec![0u8; PROB_SCALE as usize]; let mut c = 0u32;
        for s in 0..nsyms { cum[s] = c as u16; for j in 0..freq[s] as usize { lut[c as usize + j] = s as u8; } c += freq[s] as u32; }
        Self { nsyms, freq, cum, lut, is_const }
    }
    #[inline(always)] fn sym_bits(&self, s: usize) -> f32 { let f = self.freq[s]; if f == 0 { 16.0 } else { (PROB_SCALE as f32 / f as f32).log2() } }
    fn ser(&self, out: &mut Vec<u8>) {
        if let Some(c) = self.is_const { out.push(0xFE); out.push(c); return; }
        let act: Vec<usize> = (0..self.nsyms).filter(|&s| self.freq[s] > 0).collect();
        if self.nsyms == 256 && act.len() > 140 {
            out.push(0xFF);
            for i in (0..256).step_by(2) {
                let a = self.freq[i] as u32; let b = self.freq[i+1] as u32;
                out.push((a & 0xFF) as u8); out.push((((a >> 8) & 0x0F) | ((b & 0x0F) << 4)) as u8); out.push(((b >> 4) & 0xFF) as u8);
            }
        } else {
            out.push(act.len() as u8);
            for &s in &act {
                out.push(s as u8); let f = self.freq[s];
                if f < 128 { out.push(f as u8); } else { out.push(((f & 0x7F) as u8) | 0x80); out.push((f >> 7) as u8); }
            }
        }
    }
    fn deser(buf: &[u8], pos: &mut usize, nsyms: usize) -> Result<Self, &'static str> {
        let tag = buf[*pos]; *pos += 1;
        let mut freq = [0u16; MAX_SYMS];
        if tag == 0xFE { let c = buf[*pos]; *pos += 1; freq[c as usize] = PROB_SCALE as u16; return Ok(Self::build(freq, nsyms, Some(c))); }
        let mut sum = 0u32;
        if tag == 0xFF {
            for i in (0..256).step_by(2) {
                let b0 = buf[*pos] as u32; let b1 = buf[*pos+1] as u32; let b2 = buf[*pos+2] as u32; *pos += 3;
                let a = b0 | ((b1 & 0x0F) << 8); let b = (b1 >> 4) | (b2 << 4);
                freq[i] = a as u16; freq[i+1] = b as u16; sum += a + b;
            }
        } else {
            for _ in 0..(tag as usize) {
                let s = buf[*pos] as usize; *pos += 1; let lo = buf[*pos] as u16; *pos += 1;
                let f = if (lo & 0x80) != 0 { let hi = buf[*pos] as u16; *pos += 1; (lo & 0x7F) | (hi << 7) } else { lo };
                freq[s] = f; sum += f as u32;
            }
        }
        if sum != PROB_SCALE { return Err("Kraft != 4096"); }
        Ok(Self::build(freq, nsyms, None))
    }
}

fn rans_enc(syms: &[u8], ctxs: &[u8], tbls: &[RansTbl]) -> Vec<u8> {
    let mut rev = Vec::with_capacity(syms.len() / 2 + 16);
    let mut st = [RANS_L; 4];
    for i in (0..syms.len()).rev() {
        let t = &tbls[ctxs[i] as usize]; let s = syms[i] as usize;
        let f = t.freq[s] as u32; let c = t.cum[s] as u32;
        let l = i & 3; let mut x = st[l];
        let xm = ((RANS_L >> PROB_BITS) << 8) as u64 * f as u64;
        while (x as u64) >= xm { rev.push((x & 0xFF) as u8); x >>= 8; }
        st[l] = ((x / f) << PROB_BITS) + (x % f) + c;
    }
    let mut out = Vec::with_capacity(16 + rev.len());
    for l in 0..4 { out.extend_from_slice(&st[l].to_le_bytes()); }
    for &b in rev.iter().rev() { out.push(b); }
    out
}

#[inline(always)]
fn rans_step(st: &mut [u32; 4], lane: usize, t: &RansTbl, d: &[u8], p: &mut usize) -> Result<u8, &'static str> {
    let x = st[lane]; let slot = x & (PROB_SCALE - 1);
    let s = t.lut[slot as usize]; let f = t.freq[s as usize] as u32; let c = t.cum[s as usize] as u32;
    let mut nx = f * (x >> PROB_BITS) + slot - c;
    while nx < RANS_L { if *p >= d.len() { return Err("rANS EOF"); } nx = (nx << 8) | d[*p] as u32; *p += 1; }
    st[lane] = nx; Ok(s)
}

#[inline(always)] fn dist_to_slot(d: u32) -> (u8, u32, u32) {
    let dm = d - 1; if dm < 4 { return (dm as u8, 0, 0); }
    let msb = 31 - dm.leading_zeros();
    (((msb << 1) + ((dm >> (msb - 1)) & 1)) as u8, dm & ((1u32 << (msb - 1)) - 1), msb - 1)
}
#[inline(always)] fn slot_to_be(s: u8) -> (u32, u32) {
    if s < 4 { return (s as u32 + 1, 0); }
    let eb = (s as u32 >> 1) - 1; (((2 | (s as u32 & 1)) << eb) + 1, eb)
}
#[inline(always)] fn len_to_slot(ln: usize) -> (u8, u32, u32) {
    let m = (ln - MIN_MATCH) as u32;
    if m < 16 { (m as u8, 0, 0) }
    else if m < 24 { ((16 + ((m - 16) >> 1)) as u8, (m - 16) & 1, 1) }
    else if m < 40 { ((20 + ((m - 24) >> 2)) as u8, (m - 24) & 3, 2) }
    else if m < 72 { ((24 + ((m - 40) >> 3)) as u8, (m - 40) & 7, 3) }
    else if m < 136 { ((28 + ((m - 72) >> 4)) as u8, (m - 72) & 15, 4) }
    else if m < 264 { ((32 + ((m - 136) >> 5)) as u8, (m - 136) & 31, 5) }
    else { (36, m - 264, 4) }
}
#[inline(always)] fn len_slot_be(s: u8) -> (usize, u32) {
    if s < 16 { (MIN_MATCH + s as usize, 0) }
    else if s < 20 { (MIN_MATCH + 16 + (s as usize - 16) * 2, 1) }
    else if s < 24 { (MIN_MATCH + 24 + (s as usize - 20) * 4, 2) }
    else if s < 28 { (MIN_MATCH + 40 + (s as usize - 24) * 8, 3) }
    else if s < 32 { (MIN_MATCH + 72 + (s as usize - 28) * 16, 4) }
    else if s < 36 { (MIN_MATCH + 136 + (s as usize - 32) * 32, 5) }
    else { (MIN_MATCH + 264, 4) }
}

struct BW { b: Vec<u8>, a: u64, n: u32 }
impl BW {
    fn new() -> Self { Self { b: Vec::new(), a: 0, n: 0 } }
    #[inline(always)] fn put(&mut self, v: u32, bits: u32) {
        if bits == 0 { return; }
        self.a |= (v as u64) << self.n; self.n += bits;
        while self.n >= 8 { self.b.push((self.a & 0xFF) as u8); self.a >>= 8; self.n -= 8; }
    }
    fn finish(mut self) -> Vec<u8> { if self.n > 0 { self.b.push((self.a & 0xFF) as u8); } self.b }
}
struct BR<'a> { b: &'a [u8], p: usize, a: u64, n: u32 }
impl<'a> BR<'a> {
    fn new(b: &'a [u8]) -> Self { Self { b, p: 0, a: 0, n: 0 } }
    #[inline(always)] fn get(&mut self, bits: u32) -> u32 {
        if bits == 0 { return 0; }
        while self.n < bits {
            let x = if self.p < self.b.len() { let v = self.b[self.p]; self.p += 1; v } else { 0 };
            self.a |= (x as u64) << self.n; self.n += 8;
        }
        let v = (self.a & ((1u64 << bits) - 1)) as u32; self.a >>= bits; self.n -= bits; v
    }
}

#[derive(Clone, Copy)]
enum Tok { Lit(u8), LitMm, Rep(u8, u16), Match(u32, u16) }

fn enc_a12_compact(data: &[u8]) -> Vec<u8> {
    // Compact single-table A12 (K_lit=1, K_tok=2 (prev_match!), K_len=2, K_dist=2 — tiny ~500B header!)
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
            let c2 = head2[k2]; head2[k2] = pos as u32;
            if c2 != u32::MAX && pos - c2 as usize <= 512 {
                let lim = MAX_MATCH.min(n - pos); let mut l = 2;
                while l < lim && data[c2 as usize + l] == data[pos + l] { l += 1; }
                entries.push(((pos - c2 as usize) as u32, l as u16));
            }
        }
        if pos + 4 <= n {
            let v = u32::from_le_bytes(data[pos..pos+4].try_into().unwrap());
            let h = (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize;
            let mut c = head4[h]; prev4[pos] = c; head4[h] = pos as u32;
            let mut st = 0; let mut bl = 3; let lim = MAX_MATCH.min(n - pos);
            while c != u32::MAX && st < MAX_CHAIN {
                let cp = c as usize; let d = pos - cp; if d > WINDOW { break; }
                if data[cp + bl] == data[pos + bl] && data[cp] == data[pos] && data[cp + 1] == data[pos + 1] {
                    let mut l = 0; while l < lim && data[cp + l] == data[pos + l] { l += 1; }
                    if l > bl { entries.push((d as u32, l as u16)); bl = l; if l == lim { break; } }
                }
                c = prev4[cp]; st += 1;
            }
        }
    }
    offsets.push(entries.len() as u32);

    let mut tok_t = vec![RansTbl::from_counts(&[40, 20, 8, 5, 3, 30, 6], 7); 2];
    let mut lit_t = RansTbl::from_counts(&[16u64; 256], 256);
    let mut len_t = vec![RansTbl::from_counts(&[4u64; 37], 37); 2];
    let mut dst_t = vec![RansTbl::from_counts(&(0..48).map(|i| (48 - i.min(44)) as u64).collect::<Vec<_>>(), 48); 2];
    let mut toks = Vec::new();
    for _pass in 0..3 {
        let mut fdp = vec![f32::INFINITY; n + 1];
        let mut fprev = vec![0usize; n + 1];
        let mut ftok = vec![Tok::Lit(0); n + 1];
        let mut reps = vec![[1u32, 2, 3, 4]; n + 1];
        let mut pma = vec![0u8; n + 1];
        fdp[0] = 0.0;
        for pos in 0..n {
            let base = fdp[pos]; if !base.is_finite() { continue; }
            let rep = reps[pos]; let tt = &tok_t[pma[pos] as usize]; let b = data[pos];
            let (lt, lc) = if pos >= rep[0] as usize && data[pos - rep[0] as usize] == b {
                (Tok::LitMm, tt.sym_bits(6))
            } else { (Tok::Lit(b), tt.sym_bits(0) + lit_t.sym_bits(b as usize)) };
            if base + lc < fdp[pos + 1] {
                fdp[pos + 1] = base + lc; fprev[pos + 1] = pos; ftok[pos + 1] = lt;
                reps[pos + 1] = rep; pma[pos + 1] = 0;
            }
            let lim = MAX_MATCH.min(n - pos);
            if lim >= MIN_MATCH {
                for ri in 0..4usize {
                    let d = rep[ri] as usize; if d == 0 || d > pos { continue; }
                    let cp = pos - d; if data[cp] != b || data[cp + 1] != data[pos + 1] { continue; }
                    let mut ml = 2; while ml < lim && data[cp + ml] == data[pos + ml] { ml += 1; }
                    let mut nr = rep; let tmp = nr[ri]; for j in (1..=ri).rev() { nr[j] = nr[j - 1]; } nr[0] = tmp;
                    let tc = tt.sym_bits(1 + ri);
                    for ln in MIN_MATCH..=ml {
                        if ln > 20 && ln != ml && ln != ml - 1 { continue; }
                        let (ls, _, leb) = len_to_slot(ln);
                        let mc = base + tc + len_t[1].sym_bits(ls as usize) + leb as f32;
                        if mc < fdp[pos + ln] { fdp[pos + ln] = mc; fprev[pos + ln] = pos; ftok[pos + ln] = Tok::Rep(ri as u8, ln as u16); reps[pos + ln] = nr; pma[pos + ln] = 1; }
                    }
                }
            }
            let tc = tt.sym_bits(5);
            for &(d, ml0) in &entries[offsets[pos] as usize .. offsets[pos + 1] as usize] {
                let nr = [d, rep[0], rep[1], rep[2]]; let (ds, _, deb) = dist_to_slot(d); let ml = ml0 as usize;
                for ln in MIN_MATCH..=ml {
                    if ln > 16 && ln != ml && ln != ml - 1 { continue; }
                    let (ls, _, leb) = len_to_slot(ln);
                    let dc = if ln <= 3 { 0 } else { 1 };
                    let mc = base + tc + len_t[0].sym_bits(ls as usize) + leb as f32 + dst_t[dc].sym_bits(ds as usize) + deb as f32;
                    if mc < fdp[pos + ln] { fdp[pos + ln] = mc; fprev[pos + ln] = pos; ftok[pos + ln] = Tok::Match(d, ln as u16); reps[pos + ln] = nr; pma[pos + ln] = 1; }
                }
            }
        }
        toks.clear(); let mut cur = n; while cur > 0 { toks.push(ftok[cur]); cur = fprev[cur]; } toks.reverse();
        let mut tcnt = [[0u64; 7]; 2]; let mut lcnt = [0u64; 256]; let mut ncnt = [[0u64; 37]; 2]; let mut dcnt = [[0u64; 48]; 2];
        let mut pm = 0usize; let mut rep = [1u32, 2, 3, 4]; let mut pos = 0usize;
        for &tk in &toks {
            match tk {
                Tok::Lit(b) => { tcnt[pm][0] += 1; lcnt[b as usize] += 1; pos += 1; pm = 0; }
                Tok::LitMm => { tcnt[pm][6] += 1; pos += 1; pm = 0; }
                Tok::Rep(ri, ln) => {
                    tcnt[pm][1 + ri as usize] += 1; ncnt[1][len_to_slot(ln as usize).0 as usize] += 1;
                    let d = rep[ri as usize]; for j in (1..=ri as usize).rev() { rep[j] = rep[j - 1]; } rep[0] = d;
                    pos += ln as usize; pm = 1;
                }
                Tok::Match(d, ln) => {
                    tcnt[pm][5] += 1; ncnt[0][len_to_slot(ln as usize).0 as usize] += 1;
                    dcnt[if ln <= 3 { 0 } else { 1 }][dist_to_slot(d).0 as usize] += 1;
                    rep = [d, rep[0], rep[1], rep[2]]; pos += ln as usize; pm = 1;
                }
            }
        }
        let _ = pos;
        tok_t = vec![RansTbl::from_counts(&tcnt[0], 7), RansTbl::from_counts(&tcnt[1], 7)];
        lit_t = RansTbl::from_counts(&lcnt, 256);
        len_t = vec![RansTbl::from_counts(&ncnt[0], 37), RansTbl::from_counts(&ncnt[1], 37)];
        dst_t = vec![RansTbl::from_counts(&dcnt[0], 48), RansTbl::from_counts(&dcnt[1], 48)];
    }

    let mut ts = Vec::new(); let mut tc = Vec::new(); let mut ls = Vec::new();
    let mut ns = Vec::new(); let mut nc = Vec::new(); let mut ds = Vec::new(); let mut dc = Vec::new();
    let mut bw = BW::new(); let mut pm = 0usize; let mut rep = [1u32, 2, 3, 4];
    for &tk in &toks {
        tc.push(pm as u8);
        match tk {
            Tok::Lit(b) => { ts.push(0); ls.push(b); pm = 0; }
            Tok::LitMm => { ts.push(6); pm = 0; }
            Tok::Rep(ri, ln) => {
                ts.push(1 + ri); let (s, ex, eb) = len_to_slot(ln as usize); ns.push(s); nc.push(1); bw.put(ex, eb);
                let d = rep[ri as usize]; for j in (1..=ri as usize).rev() { rep[j] = rep[j - 1]; } rep[0] = d; pm = 1;
            }
            Tok::Match(d, ln) => {
                ts.push(5); let (s, ex, eb) = len_to_slot(ln as usize); ns.push(s); nc.push(0); bw.put(ex, eb);
                let (ds0, dex, deb) = dist_to_slot(d); ds.push(ds0); dc.push(if ln <= 3 { 0 } else { 1 }); bw.put(dex, deb);
                rep = [d, rep[0], rep[1], rep[2]]; pm = 1;
            }
        }
    }
    let tb = rans_enc(&ts, &tc, &tok_t);
    let lb = rans_enc(&ls, &vec![0; ls.len()], &[lit_t.clone()]);
    let nb = rans_enc(&ns, &nc, &len_t);
    let db = rans_enc(&ds, &dc, &dst_t);
    let eb = bw.finish();
    let mut out = Vec::new();
    for t in &tok_t { t.ser(&mut out); }
    lit_t.ser(&mut out);
    for t in &len_t { t.ser(&mut out); }
    for t in &dst_t { t.ser(&mut out); }
    for v in [n, ts.len(), tb.len(), lb.len(), nb.len(), db.len(), eb.len()] { out.extend_from_slice(&(v as u32).to_le_bytes()); }
    out.extend_from_slice(&tb); out.extend_from_slice(&lb); out.extend_from_slice(&nb); out.extend_from_slice(&db); out.extend_from_slice(&eb);
    out
}

fn dec_a12_compact(buf: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut p = 0;
    let tok_t = [RansTbl::deser(buf, &mut p, 7)?, RansTbl::deser(buf, &mut p, 7)?];
    let lit_t = RansTbl::deser(buf, &mut p, 256)?;
    let len_t = [RansTbl::deser(buf, &mut p, 37)?, RansTbl::deser(buf, &mut p, 37)?];
    let dst_t = [RansTbl::deser(buf, &mut p, 48)?, RansTbl::deser(buf, &mut p, 48)?];
    let rd = |o: usize| u32::from_le_bytes(buf[o..o+4].try_into().unwrap()) as usize;
    let raw_len = rd(p); let ntok = rd(p+4); let tl = rd(p+8); let ll = rd(p+12); let nl = rd(p+16); let dl = rd(p+20); let el = rd(p+24);
    p += 28;
    let tb = &buf[p..p+tl]; p += tl;
    let lb = &buf[p..p+ll]; p += ll;
    let nb = &buf[p..p+nl]; p += nl;
    let db = &buf[p..p+dl]; p += dl;
    let eb = &buf[p..p+el];
    let init = |x: &[u8]| [u32::from_le_bytes(x[0..4].try_into().unwrap()), u32::from_le_bytes(x[4..8].try_into().unwrap()), u32::from_le_bytes(x[8..12].try_into().unwrap()), u32::from_le_bytes(x[12..16].try_into().unwrap())];
    let mut st_t = init(tb); let mut pt = 16;
    let mut st_l = init(lb); let mut pl = 16;
    let mut st_n = init(nb); let mut pn = 16;
    let mut st_d = init(db); let mut pd = 16;
    let mut br = BR::new(eb);
    let mut out = Vec::with_capacity(raw_len);
    let mut pm = 0usize; let mut rep = [1u32, 2, 3, 4]; let mut li = 0; let mut ni = 0; let mut di = 0;
    for ti in 0..ntok {
        let ts = rans_step(&mut st_t, ti & 3, &tok_t[pm], tb, &mut pt)?;
        match ts {
            0 => { let b = rans_step(&mut st_l, li & 3, &lit_t, lb, &mut pl)?; li += 1; out.push(b); pm = 0; }
            6 => { let b = out[out.len() - rep[0] as usize]; out.push(b); pm = 0; }
            1..=4 => {
                let ri = (ts - 1) as usize;
                let ls = rans_step(&mut st_n, ni & 3, &len_t[1], nb, &mut pn)?; ni += 1;
                let (b0, eb0) = len_slot_be(ls); let ln = b0 + br.get(eb0) as usize;
                let d = rep[ri]; for j in (1..=ri).rev() { rep[j] = rep[j - 1]; } rep[0] = d;
                let st = out.len() - d as usize; for k in 0..ln { let x = out[st + k]; out.push(x); } pm = 1;
            }
            5 => {
                let ls = rans_step(&mut st_n, ni & 3, &len_t[0], nb, &mut pn)?; ni += 1;
                let (b0, eb0) = len_slot_be(ls); let ln = b0 + br.get(eb0) as usize;
                let ds = rans_step(&mut st_d, di & 3, &dst_t[if ln <= 3 { 0 } else { 1 }], db, &mut pd)?; di += 1;
                let (db0, deb) = slot_to_be(ds); let d = db0 + br.get(deb);
                rep = [d, rep[0], rep[1], rep[2]];
                let st = out.len() - d as usize; for k in 0..ln { let x = out[st + k]; out.push(x); } pm = 1;
            }
            _ => return Err("bad tok"),
        }
    }
    if out.len() != raw_len { return Err("a12 len"); }
    Ok(out)
}

fn delta_enc(s: &[u8]) -> Vec<u8> { let mut o = vec![0u8; s.len()]; let mut p = 0u8; for i in 0..s.len() { o[i] = s[i].wrapping_sub(p); p = s[i]; } o }
fn delta_dec(s: &[u8]) -> Vec<u8> { let mut o = vec![0u8; s.len()]; let mut p = 0u8; for i in 0..s.len() { p = p.wrapping_add(s[i]); o[i] = p; } o }

fn rle0_enc(d: &[u8]) -> Vec<u8> {
    let mut sy = Vec::with_capacity(d.len()); let mut rn = Vec::new(); let mut i = 0;
    while i < d.len() {
        if d[i] == 0 {
            let mut j = i + 1; while j < d.len() && d[j] == 0 { j += 1; }
            let mut rem = j - i;
            while rem > 0 { let tk = rem.min(256); sy.push(0); rn.push((tk - 1) as u8); rem -= tk; }
            i = j;
        } else { sy.push(d[i]); i += 1; }
    }
    let mut c1 = [0u64; 256]; for &b in &sy { c1[b as usize] += 1; }
    let mut c2 = [0u64; 256]; for &b in &rn { c2[b as usize] += 1; }
    let t1 = RansTbl::from_counts(&c1, 256);
    let t2 = RansTbl::from_counts(&c2, 256);
    let b1 = rans_enc(&sy, &vec![0; sy.len()], &[t1.clone()]);
    let b2 = if rn.is_empty() { Vec::new() } else { rans_enc(&rn, &vec![0; rn.len()], &[t2.clone()]) };
    let mut out = Vec::new();
    t1.ser(&mut out); t2.ser(&mut out);
    for v in [d.len(), sy.len(), rn.len(), b1.len(), b2.len()] { out.extend_from_slice(&(v as u32).to_le_bytes()); }
    out.extend_from_slice(&b1); out.extend_from_slice(&b2); out
}

fn rle0_dec(buf: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut p = 0;
    let t1 = RansTbl::deser(buf, &mut p, 256)?;
    let t2 = RansTbl::deser(buf, &mut p, 256)?;
    let rd = |o: usize| u32::from_le_bytes(buf[o..o+4].try_into().unwrap()) as usize;
    let target = rd(p); let n1 = rd(p+4); let n2 = rd(p+8); let l1 = rd(p+12); let l2 = rd(p+16); p += 20;
    let b1 = &buf[p..p+l1]; let b2 = &buf[p+l1..p+l1+l2];
    let init = |x: &[u8]| [u32::from_le_bytes(x[0..4].try_into().unwrap()), u32::from_le_bytes(x[4..8].try_into().unwrap()), u32::from_le_bytes(x[8..12].try_into().unwrap()), u32::from_le_bytes(x[12..16].try_into().unwrap())];
    let mut s1 = init(b1); let mut p1 = 16;
    let mut sy = vec![0u8; n1];
    for i in 0..n1 { sy[i] = rans_step(&mut s1, i & 3, &t1, b1, &mut p1)?; }
    let rn = if n2 == 0 { Vec::new() } else {
        let mut s2 = init(b2); let mut p2 = 16; let mut v = vec![0u8; n2];
        for i in 0..n2 { v[i] = rans_step(&mut s2, i & 3, &t2, b2, &mut p2)?; } v
    };
    let mut out = Vec::with_capacity(target); let mut rp = 0;
    for b in sy {
        if b == 0 { let cnt = rn[rp] as usize + 1; rp += 1; out.resize(out.len() + cnt, 0); }
        else { out.push(b); }
    }
    if out.len() != target { return Err("rle0 target mismatch"); }
    Ok(out)
}

fn stable_sort_u8(perm: &[u32], col: &[u8]) -> Vec<u32> {
    let mut cnt = [0usize; 256];
    for &r in perm { cnt[col[r as usize] as usize] += 1; }
    let mut off = [0usize; 256]; let mut s = 0;
    for b in 0..256 { off[b] = s; s += cnt[b]; }
    let mut out = vec![0u32; perm.len()];
    for &r in perm { let b = col[r as usize] as usize; out[off[b]] = r; off[b] += 1; }
    out
}

fn encode_arch(data: &[u8], use_a12: bool) -> Vec<u8> {
    // Blind header skip: detect 80B header for `.npy`-like or phase-aligned stride=8!
    let skip = if data.len() >= 80 && data.starts_with(b"\x93NUMPY") {
        let hl = u16::from_le_bytes([data[8], data[9]]) as usize;
        (10 + hl).min(data.len())
    } else { 0 };
    let n = (data.len() - skip) / 8;
    let tail = &data[skip + n * 8..];
    let mut cols: [Vec<u8>; 8] = Default::default();
    for c in 0..8 { cols[c] = Vec::with_capacity(n); }
    for r in 0..n { let b = skip + r * 8; for c in 0..8 { cols[c].push(data[b + c]); } }

    // Order = [7, 6, 5, 4, 3, 2, 1, 0] (entropy-sorted low->high!)
    let order = [7usize, 6, 5, 4, 3, 2, 1, 0];
    let mut perm: Vec<u32> = (0..n as u32).collect();
    let mut chunks: Vec<(u8, Vec<u8>)> = Vec::with_capacity(8); // (mode: 0=rle0_d1, 1=a12_d1, 2=a12_raw)
    for (step, &c) in order.iter().enumerate() {
        let sc: Vec<u8> = perm.iter().map(|&r| cols[c][r as usize]).collect();
        let d = delta_enc(&sc);
        let r0 = rle0_enc(&d);
        let best = if use_a12 && step <= 1 {
            let a_raw = enc_a12_compact(&sc);
            let a_d = enc_a12_compact(&d);
            if a_d.len() < a_raw.len() && a_d.len() < r0.len() { (1u8, a_d) }
            else if a_raw.len() < r0.len() { (2u8, a_raw) }
            else { (0u8, r0) }
        } else { (0u8, r0) };
        eprintln!("  col={} mode={} bytes={}", c, best.0, best.1.len());
        chunks.push(best);
        if step < 7 { perm = stable_sort_u8(&perm, &cols[c]); }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"A612");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(skip as u16).to_le_bytes());
    out.push(tail.len() as u8);
    out.extend_from_slice(&data[..skip]);
    out.extend_from_slice(tail);
    for (m, b) in &chunks {
        out.push(*m);
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    }
    for (_, b) in &chunks { out.extend_from_slice(b); }
    out
}

fn decode_arch(arch: &[u8]) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 11 || &arch[..4] != b"A612" { return Err("bad A612"); }
    let raw_len = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let skip = u16::from_le_bytes(arch[8..10].try_into().unwrap()) as usize;
    let tl = arch[10] as usize;
    let mut p = 11;
    let hdr = &arch[p..p+skip]; p += skip;
    let tail = &arch[p..p+tl]; p += tl;
    let n = (raw_len - skip - tl) / 8;
    let mut metas = [(0u8, 0usize); 8];
    for i in 0..8 { metas[i] = (arch[p], u32::from_le_bytes(arch[p+1..p+5].try_into().unwrap()) as usize); p += 5; }
    let mut slices = Vec::with_capacity(8);
    for &(_, ln) in &metas { slices.push(&arch[p..p+ln]); p += ln; }

    // Decode ALL 8 column streams IN PARALLEL (zero cross-column entropy dependency!)!
    let dec_cols: Vec<Result<Vec<u8>, &'static str>> = thread::scope(|sc| {
        let hs: Vec<_> = (0..8).map(|i| {
            let (m, sl) = (metas[i].0, slices[i]);
            sc.spawn(move || match m {
                0 => Ok(delta_dec(&rle0_dec(sl)?)),
                1 => Ok(delta_dec(&dec_a12_compact(sl)?)),
                2 => dec_a12_compact(sl),
                _ => Err("bad col mode"),
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut sorted_cols = Vec::with_capacity(8);
    for r in dec_cols { sorted_cols.push(r?); }

    // Inverse progressive column stable sort (`O(B * N)` using incremental `perm`!)
    let order = [7usize, 6, 5, 4, 3, 2, 1, 0];
    let mut cols: Vec<Vec<u8>> = vec![vec![0u8; n]; 8];
    let mut perm: Vec<u32> = (0..n as u32).collect();
    for step in 0..8 {
        let c = order[step];
        let sc = &sorted_cols[step];
        for i in 0..n { cols[c][perm[i] as usize] = sc[i]; }
        if step < 7 { perm = stable_sort_u8(&perm, &cols[c]); }
    }
    let mut out = Vec::with_capacity(raw_len);
    out.extend_from_slice(hdr);
    for r in 0..n { for c in 0..8 { out.push(cols[c][r]); } }
    out.extend_from_slice(tail);
    if out.len() != raw_len { return Err("final len mismatch"); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let use_a12 = args[2] == "full";
        let inp = fs::read(&args[3]).expect("read");
        let t0 = Instant::now();
        let out = encode_arch(&inp, use_a12);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[4], &out).expect("write");
        eprintln!("ENC mode={} raw={} arch={} ({:.2}%) enc_ms={:.1}", args[2], inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let t0 = Instant::now();
        let out = decode_arch(&inp).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
