#![forbid(unsafe_code)]
//! Cycle 2 Target 2 (#264): `CCST-VL + Exact Fixed-Scale Int/Decimal Delta + Dict + LCP + Parallel A12`
//!
//! Prior-art / novelty status (#262): **ENGINEERING_ONLY (NO_NOVELTY)**.
//! Credits: RadixZip (Vo & Manku VLDB 2007, US 8,010,510 B1 counsel flag) + PBWT (2014) for
//! progressive column stable sort; ALP (SIGMOD 2024) / BtrBlocks (SIGMOD 2023) / FastLanes (PVLDB 2023) /
//! Parquet DELTA_BINARY_PACKED for exact fixed-scale int/decimal delta; Oodle Kraken/LZNA for DP+rANS.
//!
//! Goal: Beat BOTH `7zz-fb273` (1,481,384 B) AND `ZPAQ -m5` (1,044,533 B) on all 5 real
//! `ordinary_folder` CSVs (7.60 MB) while decoding >= 300 MB/s in safe parallel Rust!
//!
//! Usage:
//!   proto_ccst_vl_num_a12 enc <in.csv> <out.cvna> [max_cols_a12=all]
//!   proto_ccst_vl_num_a12 dec <in.cvna> <out.csv>

use std::collections::HashMap;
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
const WINDOW: usize = 512 * 1024;
const HASH_BITS: usize = 18;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_CHAIN: usize = 48;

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
            let v = ((num / tot as u128) as u32).max(1);
            f32[s] = v; sum += v; rems.push(((num % tot as u128) as u64, s));
        }
        if sum < PROB_SCALE {
            rems.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut need = PROB_SCALE - sum; let mut i = 0;
            while need > 0 { f32[rems[i % rems.len()].1] += 1; need -= 1; i += 1; }
        } else if sum > PROB_SCALE {
            let mut ex = sum - PROB_SCALE; let mut ord = act.clone();
            ord.sort_unstable_by(|&a, &b| f32[b].cmp(&f32[a]).then(a.cmp(&b)));
            while ex > 0 { for &s in &ord { if ex == 0 { break; } if f32[s] > 1 { f32[s] -= 1; ex -= 1; } } }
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
        let tag = buf[*pos]; *pos += 1; let mut freq = [0u16; MAX_SYMS];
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
    if m < 16 { (m as u8, 0, 0) } else if m < 24 { ((16+((m-16)>>1)) as u8,(m-16)&1,1) }
    else if m < 40 { ((20+((m-24)>>2)) as u8,(m-24)&3,2) } else if m < 72 { ((24+((m-40)>>3)) as u8,(m-40)&7,3) }
    else if m < 136 { ((28+((m-72)>>4)) as u8,(m-72)&15,4) } else if m < 264 { ((32+((m-136)>>5)) as u8,(m-136)&31,5) }
    else { (36, m - 264, 4) }
}
#[inline(always)] fn len_slot_be(s: u8) -> (usize, u32) {
    if s < 16 { (MIN_MATCH+s as usize, 0) } else if s < 20 { (MIN_MATCH+16+(s as usize-16)*2, 1) }
    else if s < 24 { (MIN_MATCH+24+(s as usize-20)*4, 2) } else if s < 28 { (MIN_MATCH+40+(s as usize-24)*8, 3) }
    else if s < 32 { (MIN_MATCH+72+(s as usize-28)*16, 4) } else if s < 36 { (MIN_MATCH+136+(s as usize-32)*32, 5) }
    else { (MIN_MATCH+264, 4) }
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

fn put_uvarint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 { out.push(((v & 0x7F) | 0x80) as u8); v >>= 7; }
    out.push(v as u8);
}
fn get_uvarint(b: &[u8], p: &mut usize) -> usize {
    let mut v = 0usize; let mut sh = 0;
    loop { let x = b[*p]; *p += 1; v |= ((x & 0x7F) as usize) << sh; if (x & 0x80) == 0 { return v; } sh += 7; }
}
fn put_zz_i128(out: &mut Vec<u8>, v: i128) {
    let mut zz: u128 = if v >= 0 { (v as u128) << 1 } else { ((-v) as u128).wrapping_shl(1) - 1 };
    while zz >= 0x80 { out.push(((zz & 0x7F) | 0x80) as u8); zz >>= 7; }
    out.push(zz as u8);
}
fn get_zz_i128(b: &[u8], p: &mut usize) -> i128 {
    let mut zz = 0u128; let mut sh = 0;
    loop { let x = b[*p]; *p += 1; zz |= ((x & 0x7F) as u128) << sh; if (x & 0x80) == 0 { break; } sh += 7; }
    if (zz & 1) == 0 { (zz >> 1) as i128 } else { -(((zz >> 1) + 1) as i128) }
}

// Fast compact byte-stream coder: picks smallest of o0 rANS vs RLE0+o0 rANS vs A12!
#[derive(Clone, Copy)]
enum Tok { Lit(u8), LitMm, Rep(u8, u16), Match(u32, u16) }

fn enc_o0(d: &[u8]) -> Vec<u8> {
    let mut c = [0u64; 256]; for &b in d { c[b as usize] += 1; }
    let t = RansTbl::from_counts(&c, 256);
    let mut out = vec![0u8]; t.ser(&mut out);
    let body = rans_enc(d, &vec![0; d.len()], &[t]);
    out.extend_from_slice(&(d.len() as u32).to_le_bytes());
    out.extend_from_slice(&body); out
}
fn enc_rle0(d: &[u8]) -> Vec<u8> {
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
    let t1 = RansTbl::from_counts(&c1, 256); let t2 = RansTbl::from_counts(&c2, 256);
    let b1 = rans_enc(&sy, &vec![0; sy.len()], &[t1.clone()]);
    let b2 = if rn.is_empty() { Vec::new() } else { rans_enc(&rn, &vec![0; rn.len()], &[t2.clone()]) };
    let mut out = vec![1u8]; t1.ser(&mut out); t2.ser(&mut out);
    for v in [d.len(), sy.len(), rn.len(), b1.len(), b2.len()] { out.extend_from_slice(&(v as u32).to_le_bytes()); }
    out.extend_from_slice(&b1); out.extend_from_slice(&b2); out
}
fn enc_a12(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut head4 = vec![u32::MAX; HASH_SIZE]; let mut prev4 = vec![u32::MAX; n];
    let mut head2 = vec![u32::MAX; 65536];
    let mut offsets = Vec::with_capacity(n + 1); let mut entries: Vec<(u32, u16)> = Vec::with_capacity(n * 2);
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
    for _ in 0..2 {
        let mut fdp = vec![f32::INFINITY; n + 1]; let mut fprev = vec![0usize; n + 1];
        let mut ftok = vec![Tok::Lit(0); n + 1]; let mut reps = vec![[1u32,2,3,4]; n + 1]; let mut pma = vec![0u8; n + 1];
        fdp[0] = 0.0;
        for pos in 0..n {
            let base = fdp[pos]; if !base.is_finite() { continue; }
            let rep = reps[pos]; let tt = &tok_t[pma[pos] as usize]; let b = data[pos];
            let (lt, lc) = if pos >= rep[0] as usize && data[pos - rep[0] as usize] == b { (Tok::LitMm, tt.sym_bits(6)) }
            else { (Tok::Lit(b), tt.sym_bits(0) + lit_t.sym_bits(b as usize)) };
            if base + lc < fdp[pos + 1] { fdp[pos+1]=base+lc; fprev[pos+1]=pos; ftok[pos+1]=lt; reps[pos+1]=rep; pma[pos+1]=0; }
            let lim = MAX_MATCH.min(n - pos);
            if lim >= MIN_MATCH {
                for ri in 0..4usize {
                    let d = rep[ri] as usize; if d == 0 || d > pos { continue; }
                    let cp = pos - d; if data[cp] != b || data[cp+1] != data[pos+1] { continue; }
                    let mut ml = 2; while ml < lim && data[cp+ml] == data[pos+ml] { ml += 1; }
                    let mut nr = rep; let tmp = nr[ri]; for j in (1..=ri).rev() { nr[j]=nr[j-1]; } nr[0]=tmp;
                    let tc = tt.sym_bits(1+ri);
                    for ln in MIN_MATCH..=ml {
                        if ln > 16 && ln != ml && ln != ml - 1 { continue; }
                        let (ls,_,leb)=len_to_slot(ln);
                        let mc=base+tc+len_t[1].sym_bits(ls as usize)+leb as f32;
                        if mc<fdp[pos+ln]{fdp[pos+ln]=mc;fprev[pos+ln]=pos;ftok[pos+ln]=Tok::Rep(ri as u8,ln as u16);reps[pos+ln]=nr;pma[pos+ln]=1;}
                    }
                }
            }
            let tc = tt.sym_bits(5);
            for &(d, ml0) in &entries[offsets[pos] as usize .. offsets[pos+1] as usize] {
                let nr=[d,rep[0],rep[1],rep[2]]; let (ds,_,deb)=dist_to_slot(d); let ml=ml0 as usize;
                for ln in MIN_MATCH..=ml {
                    if ln > 16 && ln != ml && ln != ml - 1 { continue; }
                    let (ls,_,leb)=len_to_slot(ln);
                    let mc=base+tc+len_t[0].sym_bits(ls as usize)+leb as f32+dst_t[if ln<=3{0}else{1}].sym_bits(ds as usize)+deb as f32;
                    if mc<fdp[pos+ln]{fdp[pos+ln]=mc;fprev[pos+ln]=pos;ftok[pos+ln]=Tok::Match(d,ln as u16);reps[pos+ln]=nr;pma[pos+ln]=1;}
                }
            }
        }
        toks.clear(); let mut cur = n; while cur > 0 { toks.push(ftok[cur]); cur = fprev[cur]; } toks.reverse();
        let mut tcnt=[[0u64;7];2]; let mut lcnt=[0u64;256]; let mut ncnt=[[0u64;37];2]; let mut dcnt=[[0u64;48];2];
        let mut pm=0usize; let mut rep=[1u32,2,3,4];
        for &tk in &toks { match tk {
            Tok::Lit(b)=>{tcnt[pm][0]+=1;lcnt[b as usize]+=1;pm=0;}
            Tok::LitMm=>{tcnt[pm][6]+=1;pm=0;}
            Tok::Rep(ri,ln)=>{tcnt[pm][1+ri as usize]+=1;ncnt[1][len_to_slot(ln as usize).0 as usize]+=1;let d=rep[ri as usize];for j in (1..=ri as usize).rev(){rep[j]=rep[j-1];}rep[0]=d;pm=1;}
            Tok::Match(d,ln)=>{tcnt[pm][5]+=1;ncnt[0][len_to_slot(ln as usize).0 as usize]+=1;dcnt[if ln<=3{0}else{1}][dist_to_slot(d).0 as usize]+=1;rep=[d,rep[0],rep[1],rep[2]];pm=1;}
        }}
        tok_t=vec![RansTbl::from_counts(&tcnt[0],7),RansTbl::from_counts(&tcnt[1],7)];
        lit_t=RansTbl::from_counts(&lcnt,256);
        len_t=vec![RansTbl::from_counts(&ncnt[0],37),RansTbl::from_counts(&ncnt[1],37)];
        dst_t=vec![RansTbl::from_counts(&dcnt[0],48),RansTbl::from_counts(&dcnt[1],48)];
    }
    let mut ts=Vec::new(); let mut tc=Vec::new(); let mut ls=Vec::new();
    let mut ns=Vec::new(); let mut nc=Vec::new(); let mut ds=Vec::new(); let mut dc=Vec::new();
    let mut bw=BW::new(); let mut pm=0usize; let mut rep=[1u32,2,3,4];
    for &tk in &toks { tc.push(pm as u8); match tk {
        Tok::Lit(b)=>{ts.push(0);ls.push(b);pm=0;}
        Tok::LitMm=>{ts.push(6);pm=0;}
        Tok::Rep(ri,ln)=>{ts.push(1+ri);let (s,ex,eb)=len_to_slot(ln as usize);ns.push(s);nc.push(1);bw.put(ex,eb);let d=rep[ri as usize];for j in (1..=ri as usize).rev(){rep[j]=rep[j-1];}rep[0]=d;pm=1;}
        Tok::Match(d,ln)=>{ts.push(5);let (s,ex,eb)=len_to_slot(ln as usize);ns.push(s);nc.push(0);bw.put(ex,eb);let (ds0,dex,deb)=dist_to_slot(d);ds.push(ds0);dc.push(if ln<=3{0}else{1});bw.put(dex,deb);rep=[d,rep[0],rep[1],rep[2]];pm=1;}
    }}
    let tb=rans_enc(&ts,&tc,&tok_t); let lb=rans_enc(&ls,&vec![0;ls.len()],&[lit_t.clone()]);
    let nb=rans_enc(&ns,&nc,&len_t); let db=rans_enc(&ds,&dc,&dst_t); let eb=bw.finish();
    let mut out=vec![2u8];
    for t in &tok_t{t.ser(&mut out);} lit_t.ser(&mut out); for t in &len_t{t.ser(&mut out);} for t in &dst_t{t.ser(&mut out);}
    for v in [n,ts.len(),tb.len(),lb.len(),nb.len(),db.len(),eb.len()]{out.extend_from_slice(&(v as u32).to_le_bytes());}
    out.extend_from_slice(&tb); out.extend_from_slice(&lb); out.extend_from_slice(&nb); out.extend_from_slice(&db); out.extend_from_slice(&eb); out
}
fn enc_best(d: &[u8]) -> Vec<u8> {
    if d.is_empty() { return vec![3u8]; }
    let a = enc_o0(d); let b = enc_rle0(d);
    let mut best = if b.len() < a.len() { b } else { a };
    if d.len() >= 128 { let c = enc_a12(d); if c.len() < best.len() { best = c; } }
    if 5 + d.len() < best.len() {
        let mut r = vec![4u8]; r.extend_from_slice(&(d.len() as u32).to_le_bytes()); r.extend_from_slice(d); return r;
    }
    best
}
fn dec_best(buf: &[u8]) -> Result<Vec<u8>, &'static str> {
    match buf[0] {
        3 => Ok(Vec::new()),
        4 => { let n = u32::from_le_bytes(buf[1..5].try_into().unwrap()) as usize; Ok(buf[5..5+n].to_vec()) }
        0 => {
            let mut p = 1; let t = RansTbl::deser(buf, &mut p, 256)?;
            let n = u32::from_le_bytes(buf[p..p+4].try_into().unwrap()) as usize; p += 4;
            let d = &buf[p..];
            let mut st = [u32::from_le_bytes(d[0..4].try_into().unwrap()),u32::from_le_bytes(d[4..8].try_into().unwrap()),u32::from_le_bytes(d[8..12].try_into().unwrap()),u32::from_le_bytes(d[12..16].try_into().unwrap())];
            let mut dp = 16; let mut out = vec![0u8; n];
            for i in 0..n { out[i] = rans_step(&mut st, i & 3, &t, d, &mut dp)?; } Ok(out)
        }
        1 => {
            let mut p = 1; let t1 = RansTbl::deser(buf, &mut p, 256)?; let t2 = RansTbl::deser(buf, &mut p, 256)?;
            let rd = |o: usize| u32::from_le_bytes(buf[o..o+4].try_into().unwrap()) as usize;
            let target=rd(p);let n1=rd(p+4);let n2=rd(p+8);let l1=rd(p+12);let l2=rd(p+16);p+=20;
            let b1=&buf[p..p+l1];let b2=&buf[p+l1..p+l1+l2];
            let init=|x:&[u8]|[u32::from_le_bytes(x[0..4].try_into().unwrap()),u32::from_le_bytes(x[4..8].try_into().unwrap()),u32::from_le_bytes(x[8..12].try_into().unwrap()),u32::from_le_bytes(x[12..16].try_into().unwrap())];
            let mut s1=init(b1);let mut p1=16;let mut sy=vec![0u8;n1];for i in 0..n1{sy[i]=rans_step(&mut s1,i&3,&t1,b1,&mut p1)?;}
            let rn=if n2==0{Vec::new()}else{let mut s2=init(b2);let mut p2=16;let mut v=vec![0u8;n2];for i in 0..n2{v[i]=rans_step(&mut s2,i&3,&t2,b2,&mut p2)?;}v};
            let mut out=Vec::with_capacity(target);let mut rp=0;
            for b in sy{if b==0{let cnt=rn[rp] as usize+1;rp+=1;out.resize(out.len()+cnt,0);}else{out.push(b);}}
            if out.len()!=target{return Err("rle0 len");} Ok(out)
        }
        2 => {
            let mut p = 1;
            let tok_t=[RansTbl::deser(buf,&mut p,7)?,RansTbl::deser(buf,&mut p,7)?];
            let lit_t=RansTbl::deser(buf,&mut p,256)?;
            let len_t=[RansTbl::deser(buf,&mut p,37)?,RansTbl::deser(buf,&mut p,37)?];
            let dst_t=[RansTbl::deser(buf,&mut p,48)?,RansTbl::deser(buf,&mut p,48)?];
            let rd=|o:usize|u32::from_le_bytes(buf[o..o+4].try_into().unwrap()) as usize;
            let raw_len=rd(p);let ntok=rd(p+4);let tl=rd(p+8);let ll=rd(p+12);let nl=rd(p+16);let dl=rd(p+20);let el=rd(p+24);p+=28;
            let tb=&buf[p..p+tl];p+=tl;let lb=&buf[p..p+ll];p+=ll;let nb=&buf[p..p+nl];p+=nl;let db=&buf[p..p+dl];p+=dl;let eb=&buf[p..p+el];
            let init=|x:&[u8]|[u32::from_le_bytes(x[0..4].try_into().unwrap()),u32::from_le_bytes(x[4..8].try_into().unwrap()),u32::from_le_bytes(x[8..12].try_into().unwrap()),u32::from_le_bytes(x[12..16].try_into().unwrap())];
            let mut st_t=init(tb);let mut pt=16;let mut st_l=init(lb);let mut pl=16;let mut st_n=init(nb);let mut pn=16;let mut st_d=init(db);let mut pd=16;
            let mut br=BR::new(eb);let mut out=Vec::with_capacity(raw_len);let mut pm=0usize;let mut rep=[1u32,2,3,4];let (mut li,mut ni,mut di)=(0,0,0);
            for ti in 0..ntok { match rans_step(&mut st_t,ti&3,&tok_t[pm],tb,&mut pt)? {
                0=>{let b=rans_step(&mut st_l,li&3,&lit_t,lb,&mut pl)?;li+=1;out.push(b);pm=0;}
                6=>{let b=out[out.len()-rep[0] as usize];out.push(b);pm=0;}
                ts @ 1..=4=>{let ri=(ts-1) as usize;let ls=rans_step(&mut st_n,ni&3,&len_t[1],nb,&mut pn)?;ni+=1;let (b0,eb0)=len_slot_be(ls);let ln=b0+br.get(eb0) as usize;let d=rep[ri];for j in (1..=ri).rev(){rep[j]=rep[j-1];}rep[0]=d;let st=out.len()-d as usize;for k in 0..ln{let x=out[st+k];out.push(x);}pm=1;}
                5=>{let ls=rans_step(&mut st_n,ni&3,&len_t[0],nb,&mut pn)?;ni+=1;let (b0,eb0)=len_slot_be(ls);let ln=b0+br.get(eb0) as usize;let ds=rans_step(&mut st_d,di&3,&dst_t[if ln<=3{0}else{1}],db,&mut pd)?;di+=1;let (db0,deb)=slot_to_be(ds);let d=db0+br.get(deb);rep=[d,rep[0],rep[1],rep[2]];let st=out.len()-d as usize;for k in 0..ln{let x=out[st+k];out.push(x);}pm=1;}
                _=>return Err("tok"),
            }}
            if out.len()!=raw_len{return Err("a12 len");} Ok(out)
        }
        _ => Err("bad enc_best tag"),
    }
}

// ---------------------------------------------------------------------------
// Exact fixed-scale integer/decimal parsing & formatting (100% lossless!)
// ---------------------------------------------------------------------------

fn parse_fixed_exact(cell: &[u8], scale: u8) -> Option<i128> {
    if cell.is_empty() || cell.len() > 30 { return None; }
    let (neg, body) = if cell[0] == b'-' { (true, &cell[1..]) } else { (false, cell) };
    if body.is_empty() { return None; }
    let mut mag: i128 = 0;
    let mul = 10i128.pow(scale as u32);
    if scale == 0 {
        if body.len() > 1 && body[0] == b'0' { return None; }
        for &b in body { if !b.is_ascii_digit() { return None; } mag = mag.checked_mul(10)?.checked_add((b - b'0') as i128)?; }
        if neg && mag == 0 { return None; }
        Some(if neg { -mag } else { mag })
    } else {
        // Accept BOTH exact `scale` frac digits OR shorter frac digits? Keep fixed `scale` so round-trip is trivial!
        let dot = body.iter().position(|&b| b == b'.')?;
        let ip = &body[..dot]; let fp = &body[dot + 1..];
        if ip.is_empty() || fp.len() != scale as usize { return None; }
        if ip.len() > 1 && ip[0] == b'0' { return None; }
        for &b in ip { if !b.is_ascii_digit() { return None; } mag = mag.checked_mul(10)?.checked_add((b - b'0') as i128)?; }
        mag = mag.checked_mul(mul)?;
        let mut fmag: i128 = 0;
        for &b in fp { if !b.is_ascii_digit() { return None; } fmag = fmag.checked_mul(10)?.checked_add((b - b'0') as i128)?; }
        mag = mag.checked_add(fmag)?;
        if neg && mag == 0 { return None; }
        Some(if neg { -mag } else { mag })
    }
}

fn fmt_fixed_exact(val: i128, scale: u8, out: &mut Vec<u8>) {
    if scale == 0 {
        out.extend_from_slice(val.to_string().as_bytes());
    } else {
        let neg = val < 0;
        let mag = if neg { (-val) as u128 } else { val as u128 };
        let mul = 10u128.pow(scale as u32);
        let ip = mag / mul; let fp = mag % mul;
        if neg { out.push(b'-'); }
        out.extend_from_slice(ip.to_string().as_bytes());
        out.push(b'.');
        let fs = fp.to_string();
        for _ in 0..(scale as usize - fs.len()) { out.push(b'0'); }
        out.extend_from_slice(fs.as_bytes());
    }
}

fn detect_fixed_scale(vals: &[&[u8]]) -> Option<u8> {
    // Check sample of first 256 non-empty values for dominant exact fixed scale (0..=8)
    let mut scale_cnt = [0usize; 9];
    let mut seen = 0usize;
    for &v in vals.iter().take(512) {
        if v.is_empty() { continue; }
        seen += 1;
        if let Some(dot) = v.iter().position(|&b| b == b'.') {
            let sc = v.len() - dot - 1;
            if sc <= 8 && parse_fixed_exact(v, sc as u8).is_some() { scale_cnt[sc] += 1; }
        } else if parse_fixed_exact(v, 0).is_some() {
            scale_cnt[0] += 1;
        }
    }
    if seen < 16 { return None; }
    let (best_sc, &cnt) = scale_cnt.iter().enumerate().max_by_key(|&(_, c)| *c)?;
    if cnt * 10 >= seen * 7 { Some(best_sc as u8) } else { None }
}

fn split_csv_lines(data: &[u8]) -> (u8, Vec<(&[u8], &[u8])>) {
    let mut lines = Vec::new(); let mut start = 0; let mut in_q = false;
    for (i, &b) in data.iter().enumerate() {
        if b == b'"' { in_q = !in_q; }
        else if b == b'\n' && !in_q {
            if i > start && data[i - 1] == b'\r' { lines.push((&data[start..i - 1], &data[i - 1..i + 1])); }
            else { lines.push((&data[start..i], &data[i..i + 1])); }
            start = i + 1;
        }
    }
    if start < data.len() { lines.push((&data[start..], &[][..])); }
    let mut best_d = b','; let mut best_sc = 0usize;
    for d in [b',', b'\t', b';', b'|'] {
        let mut cnt: HashMap<usize, usize> = HashMap::new();
        for &(ln, _) in lines.iter().take(64) { let c = split_row(ln, d).len(); if c >= 2 { *cnt.entry(c).or_insert(0) += 1; } }
        let sc = cnt.values().copied().max().unwrap_or(0);
        if sc > best_sc { best_sc = sc; best_d = d; }
    }
    (best_d, lines)
}
fn split_row(line: &[u8], delim: u8) -> Vec<&[u8]> {
    let mut out = Vec::new(); let mut s = 0; let mut in_q = false;
    for (i, &b) in line.iter().enumerate() {
        if b == b'"' { in_q = !in_q; }
        else if b == delim && !in_q { out.push(&line[s..i]); s = i + 1; }
    }
    out.push(&line[s..]); out
}

fn encode_col_best(vals: &[&[u8]], dict_info: Option<(&[Vec<u8>], &[u32])>) -> (u8, Vec<u8>) {
    // Compare:
    //   0 = Dict + d1 (sorted front-coded dict!)
    //   1 = LCP front-coded (separated lcps, slens, suffs!)
    //   2 = Exact Fixed-Scale Int/Decimal Delta (zigzag varint + sparse exc list! — ALP/DELTA_BINARY_PACKED style)
    //   3 = Raw len-prefixed
    //   4 = Int/Decimal byte-plane delta (for even better numeric compression!) — folded into Mode 2 w/ separated streams!
    let m = vals.len();
    let mut cands: Vec<(u8, Vec<u8>)> = Vec::new();

    // Candidate 3: Raw
    let mut r_len = Vec::with_capacity(m); let mut r_dat = Vec::new();
    for &v in vals { put_uvarint(&mut r_len, v.len()); r_dat.extend_from_slice(v); }
    let e_rl = enc_best(&r_len); let e_rd = enc_best(&r_dat);
    let mut b3 = Vec::new();
    for x in [e_rl.len(), e_rd.len()] { b3.extend_from_slice(&(x as u32).to_le_bytes()); }
    b3.extend_from_slice(&e_rl); b3.extend_from_slice(&e_rd);
    cands.push((3, b3));

    // Candidate 1: LCP
    let mut lcps = vec![0u8; m]; let mut slens = Vec::with_capacity(m); let mut suff = Vec::new();
    let mut pv: &[u8] = &[];
    for (i, &v) in vals.iter().enumerate() {
        let mut lcp = 0usize; let lim = pv.len().min(v.len()).min(255);
        while lcp < lim && pv[lcp] == v[lcp] { lcp += 1; }
        lcps[i] = lcp as u8; put_uvarint(&mut slens, v.len() - lcp); suff.extend_from_slice(&v[lcp..]); pv = v;
    }
    let e_lc = enc_best(&lcps); let e_sl = enc_best(&slens); let e_sf = enc_best(&suff);
    let mut b1 = Vec::new();
    for x in [e_lc.len(), e_sl.len(), e_sf.len()] { b1.extend_from_slice(&(x as u32).to_le_bytes()); }
    b1.extend_from_slice(&e_lc); b1.extend_from_slice(&e_sl); b1.extend_from_slice(&e_sf);
    cands.push((1, b1));

    // Candidate 0: Dict + d1 (byte-split for >256)
    if let Some((dict, s_ids)) = dict_info {
        let k = dict.len();
        let mut dbuf = Vec::new(); put_uvarint(&mut dbuf, k);
        let mut prev_s: &[u8] = &[];
        for s in dict {
            let mut lcp = 0usize; while lcp < prev_s.len() && lcp < s.len() && lcp < 255 && prev_s[lcp] == s[lcp] { lcp += 1; }
            dbuf.push(lcp as u8); put_uvarint(&mut dbuf, s.len() - lcp); dbuf.extend_from_slice(&s[lcp..]); prev_s = s;
        }
        let ed = enc_best(&dbuf);
        let mut b0 = Vec::new();
        if k == 1 {
            b0.push(0); b0.extend_from_slice(&(ed.len() as u32).to_le_bytes()); b0.extend_from_slice(&ed);
        } else if k <= 256 {
            let mut d1 = vec![0u8; m]; let mut pv = 0u8;
            for i in 0..m { let v = s_ids[i] as u8; d1[i] = v.wrapping_sub(pv); pv = v; }
            let ei = enc_best(&d1);
            b0.push(1); b0.extend_from_slice(&(ed.len() as u32).to_le_bytes()); b0.extend_from_slice(&(ei.len() as u32).to_le_bytes());
            b0.extend_from_slice(&ed); b0.extend_from_slice(&ei);
        } else {
            let mut hi = vec![0u8; m]; let mut lo = vec![0u8; m]; let mut pv = 0u16;
            for i in 0..m { let v = s_ids[i] as u16; let dv = v.wrapping_sub(pv); hi[i] = (dv >> 8) as u8; lo[i] = (dv & 0xFF) as u8; pv = v; }
            let eh = enc_best(&hi); let el = enc_best(&lo);
            b0.push(2); b0.extend_from_slice(&(ed.len() as u32).to_le_bytes());
            b0.extend_from_slice(&(eh.len() as u32).to_le_bytes()); b0.extend_from_slice(&(el.len() as u32).to_le_bytes());
            b0.extend_from_slice(&ed); b0.extend_from_slice(&eh); b0.extend_from_slice(&el);
        }
        cands.push((0, b0));
    }

    // Candidate 2: Exact Fixed-Scale Int/Decimal Delta!
    if let Some(sc) = detect_fixed_scale(vals) {
        let mut diffs = Vec::with_capacity(m * 2);
        let mut exc_idx = Vec::new();
        let mut exc_raw = Vec::new();
        let mut prev = 0i128;
        let mut n_exc = 0usize;
        let mut chk = Vec::with_capacity(32);
        for (i, &v) in vals.iter().enumerate() {
            let ok_val = parse_fixed_exact(v, sc).filter(|&iv| {
                chk.clear(); fmt_fixed_exact(iv, sc, &mut chk); chk.as_slice() == v
            });
            if let Some(iv) = ok_val {
                put_zz_i128(&mut diffs, iv - prev);
                prev = iv;
            } else {
                // Use sentinel delta=0? No: store exact 1-bit/sparse exception list so delta=0 stays free!
                put_zz_i128(&mut diffs, 0);
                put_uvarint(&mut exc_idx, i);
                put_uvarint(&mut exc_raw, v.len());
                exc_raw.extend_from_slice(v);
                n_exc += 1;
            }
        }
        let edf = enc_best(&diffs);
        let eei = enc_best(&exc_idx);
        let eer = enc_best(&exc_raw);
        let mut b2 = vec![sc];
        for x in [n_exc, edf.len(), eei.len(), eer.len()] { b2.extend_from_slice(&(x as u32).to_le_bytes()); }
        b2.extend_from_slice(&edf); b2.extend_from_slice(&eei); b2.extend_from_slice(&eer);
        cands.push((2, b2));
    }

    cands.into_iter().min_by_key(|(_, b)| b.len()).unwrap()
}

fn decode_col(mode: u8, buf: &[u8], m: usize) -> Result<Vec<Vec<u8>>, &'static str> {
    match mode {
        3 => {
            let l1 = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
            let l2 = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
            let rl = dec_best(&buf[8..8+l1])?; let rd = dec_best(&buf[8+l1..8+l1+l2])?;
            let (mut lp, mut dp) = (0, 0); let mut out = Vec::with_capacity(m);
            for _ in 0..m { let cl = get_uvarint(&rl, &mut lp); out.push(rd[dp..dp+cl].to_vec()); dp += cl; }
            Ok(out)
        }
        1 => {
            let l1 = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
            let l2 = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
            let l3 = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
            let lc = dec_best(&buf[12..12+l1])?; let sl = dec_best(&buf[12+l1..12+l1+l2])?; let sf = dec_best(&buf[12+l1+l2..12+l1+l2+l3])?;
            let (mut sp, mut fp) = (0, 0); let mut out = Vec::with_capacity(m); let mut pv = Vec::new();
            for i in 0..m {
                let lcp = lc[i] as usize; let rem = get_uvarint(&sl, &mut sp);
                let mut v = Vec::with_capacity(lcp + rem);
                v.extend_from_slice(&pv[..lcp]); v.extend_from_slice(&sf[fp..fp+rem]); fp += rem;
                pv = v.clone(); out.push(v);
            }
            Ok(out)
        }
        0 => {
            let tag = buf[0]; let mut p = 1;
            let dl = u32::from_le_bytes(buf[p..p+4].try_into().unwrap()) as usize; p += 4;
            let (s_ids, dbuf) = if tag == 0 {
                (vec![0u32; m], dec_best(&buf[p..p+dl])?)
            } else if tag == 1 {
                let il = u32::from_le_bytes(buf[p..p+4].try_into().unwrap()) as usize; p += 4;
                let dbuf = dec_best(&buf[p..p+dl])?; p += dl;
                let d1 = dec_best(&buf[p..p+il])?;
                let mut v = vec![0u32; m]; let mut pv = 0u8;
                for i in 0..m { pv = pv.wrapping_add(d1[i]); v[i] = pv as u32; }
                (v, dbuf)
            } else {
                let hl = u32::from_le_bytes(buf[p..p+4].try_into().unwrap()) as usize; p += 4;
                let ll = u32::from_le_bytes(buf[p..p+4].try_into().unwrap()) as usize; p += 4;
                let dbuf = dec_best(&buf[p..p+dl])?; p += dl;
                let hi = dec_best(&buf[p..p+hl])?; p += hl;
                let lo = dec_best(&buf[p..p+ll])?;
                let mut v = vec![0u32; m]; let mut pv = 0u16;
                for i in 0..m { pv = pv.wrapping_add(((hi[i] as u16) << 8) | lo[i] as u16); v[i] = pv as u32; }
                (v, dbuf)
            };
            let mut dp = 0; let k = get_uvarint(&dbuf, &mut dp);
            let mut dict = Vec::with_capacity(k); let mut pv = Vec::new();
            for _ in 0..k {
                let lcp = dbuf[dp] as usize; dp += 1; let sl = get_uvarint(&dbuf, &mut dp);
                let mut s = Vec::with_capacity(lcp + sl); s.extend_from_slice(&pv[..lcp]); s.extend_from_slice(&dbuf[dp..dp+sl]); dp += sl;
                pv = s.clone(); dict.push(s);
            }
            Ok(s_ids.into_iter().map(|id| dict[id as usize].clone()).collect())
        }
        2 => {
            let sc = buf[0];
            let rd = |o: usize| u32::from_le_bytes(buf[o..o+4].try_into().unwrap()) as usize;
            let n_exc = rd(1); let l1 = rd(5); let l2 = rd(9); let l3 = rd(13);
            let diffs = dec_best(&buf[17..17+l1])?;
            let eidx = dec_best(&buf[17+l1..17+l1+l2])?;
            let eraw = dec_best(&buf[17+l1+l2..17+l1+l2+l3])?;
            let mut excs: Vec<(usize, &[u8])> = Vec::with_capacity(n_exc);
            let (mut ep, mut rp) = (0, 0);
            for _ in 0..n_exc {
                let idx = get_uvarint(&eidx, &mut ep);
                let ln = get_uvarint(&eraw, &mut rp);
                excs.push((idx, &eraw[rp..rp+ln])); rp += ln;
            }
            let mut out = Vec::with_capacity(m);
            let (mut dp, mut ei) = (0, 0); let mut prev = 0i128; let mut tmp = Vec::with_capacity(32);
            for i in 0..m {
                let d = get_zz_i128(&diffs, &mut dp);
                if ei < n_exc && excs[ei].0 == i {
                    out.push(excs[ei].1.to_vec()); ei += 1;
                } else {
                    prev += d; tmp.clear(); fmt_fixed_exact(prev, sc, &mut tmp); out.push(tmp.clone());
                }
            }
            Ok(out)
        }
        _ => Err("bad col mode"),
    }
}

fn encode_cvna(data: &[u8]) -> Vec<u8> {
    let (delim, lines) = split_csv_lines(data);
    let parsed: Vec<(Vec<&[u8]>, &[u8])> = lines.iter().map(|&(ln, en)| (split_row(ln, delim), en)).collect();
    let mut cnts: HashMap<usize, usize> = HashMap::new();
    for (r, _) in &parsed { if r.len() >= 2 { *cnts.entry(r.len()).or_insert(0) += 1; } }
    let ncols = cnts.into_iter().max_by_key(|&(_, c)| c).map(|(k, _)| k).unwrap_or(0);
    let mut rows = Vec::new(); let mut ends = Vec::new();
    let mut patch_i = Vec::new(); let mut patch_b = Vec::new();
    for (li, (r, en)) in parsed.iter().enumerate() {
        if r.len() == ncols { rows.push(r.clone()); ends.push(*en); }
        else { patch_i.push(li as u32); let (ln, e) = lines[li]; let mut f = ln.to_vec(); f.extend_from_slice(e); patch_b.push(f); }
    }
    let m = rows.len();
    // Build dict candidates for sorting (up to 64K uniq & <= m/2)
    let mut dicts: Vec<Option<(Vec<Vec<u8>>, Vec<u32>)>> = Vec::with_capacity(ncols);
    let mut uniq_cnt = vec![usize::MAX; ncols];
    for c in 0..ncols {
        let mut mp: HashMap<&[u8], u32> = HashMap::new(); let mut dv: Vec<&[u8]> = Vec::new(); let mut ids = Vec::with_capacity(m);
        for r in 0..m {
            let cell = rows[r][c];
            let id = if let Some(&id) = mp.get(cell) { id } else { let id = dv.len() as u32; dv.push(cell); mp.insert(cell, id); id };
            ids.push(id);
        }
        if dv.len() <= 16384 && dv.len() * 2 <= m.max(1) {
            uniq_cnt[c] = dv.len();
            let mut ord: Vec<usize> = (0..dv.len()).collect();
            ord.sort_by(|&a, &b| dv[a].cmp(dv[b]));
            let mut remap = vec![0u32; dv.len()]; let mut sdict = Vec::with_capacity(dv.len());
            for (ni, &oi) in ord.iter().enumerate() { remap[oi] = ni as u32; sdict.push(dv[oi].to_vec()); }
            for id in &mut ids { *id = remap[*id as usize]; }
            dicts.push(Some((sdict, ids)));
        } else { dicts.push(None); }
    }
    // Sort order: lowest-cardinality dict columns first (zero-perm RadixZip progressive sort!), then remaining!
    let mut col_order: Vec<usize> = (0..ncols).collect();
    col_order.sort_by_key(|&c| (uniq_cnt[c], c));

    // Precompute sorted row permutation sequence (key column IDs!) for parallel column encoding!
    let mut perms_per_step: Vec<Vec<usize>> = Vec::with_capacity(ncols);
    let mut perm: Vec<usize> = (0..m).collect();
    let mut keys_used = 0usize;
    let mut is_key_col = vec![false; ncols];
    let mut key_ks = vec![0usize; ncols];
    for &c in &col_order {
        perms_per_step.push(perm.clone());
        if keys_used < 6 {
            if let Some((ref d, ref ids)) = dicts[c] {
                let k = d.len();
                if k > 1 && k <= 4096 {
                    let mut cnt = vec![0usize; k]; for &r in &perm { cnt[ids[r] as usize] += 1; }
                    let mut off = vec![0usize; k]; let mut s = 0; for i in 0..k { off[i] = s; s += cnt[i]; }
                    let mut np = vec![0usize; m]; for &r in &perm { let id = ids[r] as usize; np[off[id]] = r; off[id] += 1; }
                    perm = np; keys_used += 1; is_key_col[c] = true; key_ks[c] = k;
                }
            }
        }
    }

    // Encode ALL columns IN PARALLEL!
    let enc_cols: Vec<(u8, Vec<u8>)> = thread::scope(|sc| {
        let hs: Vec<_> = col_order.iter().enumerate().map(|(si, &c)| {
            let pr = &perms_per_step[si];
            let vals: Vec<&[u8]> = pr.iter().map(|&r| rows[r][c]).collect();
            let di: Option<(&[Vec<u8>], Vec<u32>)> = dicts[c].as_ref().map(|(d, ids)| (d.as_slice(), pr.iter().map(|&r| ids[r]).collect()));
            sc.spawn(move || encode_col_best(&vals, di.as_ref().map(|(d, s)| (*d, s.as_slice()))))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let end_bytes: Vec<u8> = ends.iter().map(|e| if e.len() == 2 { 1 } else if e.len() == 1 { 0 } else { 2 }).collect();
    let u_end = if end_bytes.iter().all(|&x| x == end_bytes[0]) { end_bytes[0] } else { 0xFF };
    let mut out = Vec::new();
    out.extend_from_slice(b"CVNA");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lines.len() as u32).to_le_bytes());
    out.extend_from_slice(&(m as u32).to_le_bytes());
    out.push(delim);
    out.extend_from_slice(&(ncols as u16).to_le_bytes());
    out.push(u_end);
    if u_end == 0xFF { let ee = enc_best(&end_bytes); out.extend_from_slice(&(ee.len() as u32).to_le_bytes()); out.extend_from_slice(&ee); }
    out.extend_from_slice(&(patch_i.len() as u32).to_le_bytes());
    for (&li, pb) in patch_i.iter().zip(patch_b.iter()) {
        out.extend_from_slice(&li.to_le_bytes()); out.extend_from_slice(&(pb.len() as u32).to_le_bytes()); out.extend_from_slice(pb);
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

fn decode_cvna(arch: &[u8]) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 20 || &arch[..4] != b"CVNA" { return Err("bad CVNA"); }
    let rd = |o: usize| u32::from_le_bytes(arch[o..o+4].try_into().unwrap()) as usize;
    let raw_len = rd(4); let tot_lines = rd(8); let m = rd(12);
    let delim = arch[16]; let ncols = u16::from_le_bytes(arch[17..19].try_into().unwrap()) as usize;
    let u_end = arch[19]; let mut p = 20;
    let ends: Vec<u8> = if u_end != 0xFF { vec![u_end; m] } else {
        let el = rd(p); p += 4; let v = dec_best(&arch[p..p+el])?; p += el; v
    };
    let np = rd(p); p += 4;
    let mut patches = Vec::with_capacity(np);
    for _ in 0..np { let li = rd(p); let ln = rd(p+4); p += 8; patches.push((li, &arch[p..p+ln])); p += ln; }
    let mut metas = Vec::with_capacity(ncols);
    for _ in 0..ncols { metas.push((arch[p] as usize, arch[p+1] != 0, arch[p+2], rd(p+3))); p += 7; }
    let mut slices = Vec::with_capacity(ncols);
    for &(_, _, _, ln) in &metas { slices.push(&arch[p..p+ln]); p += ln; }

    // Step 1: Decompress ALL column blobs IN PARALLEL (zero cross-column entropy dep!)
    let dec_cols: Vec<Result<Vec<Vec<u8>>, &'static str>> = thread::scope(|sc| {
        let hs: Vec<_> = metas.iter().zip(slices.iter()).map(|(&(_, _, mode, _), &sl)| {
            sc.spawn(move || decode_col(mode, sl, m))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Step 2: Inverse progressive zero-perm-bit stable sort (`O(keys * m)`!)
    let mut cols: Vec<Vec<Vec<u8>>> = vec![Vec::new(); ncols];
    let mut perm: Vec<usize> = (0..m).collect();
    for (si, &(c, is_key, _, _)) in metas.iter().enumerate() {
        let svals = dec_cols[si].as_ref().map_err(|e| *e)?;
        let mut orig_vals = vec![Vec::new(); m];
        for i in 0..m { orig_vals[perm[i]] = svals[i].clone(); }
        if is_key {
            // Stable counting sort on decoded byte slices by dict order -> identical lexicographic order!
            let mut uniq: Vec<&[u8]> = orig_vals.iter().map(|v| v.as_slice()).collect();
            uniq.sort_unstable(); uniq.dedup();
            let mp: HashMap<&[u8], usize> = uniq.iter().enumerate().map(|(i, &s)| (s, i)).collect();
            let k = uniq.len();
            let mut cnt = vec![0usize; k];
            let ids: Vec<usize> = orig_vals.iter().map(|v| mp[v.as_slice()]).collect();
            for &r in &perm { cnt[ids[r]] += 1; }
            let mut off = vec![0usize; k]; let mut s = 0; for i in 0..k { off[i] = s; s += cnt[i]; }
            let mut np = vec![0usize; m]; for &r in &perm { let id = ids[r]; np[off[id]] = r; off[id] += 1; }
            perm = np;
        }
        cols[c] = orig_vals;
    }

    let mut out = Vec::with_capacity(raw_len);
    let mut gi = 0; let mut pi = 0;
    for li in 0..tot_lines {
        if pi < patches.len() && patches[pi].0 == li { out.extend_from_slice(patches[pi].1); pi += 1; }
        else {
            for c in 0..ncols { if c > 0 { out.push(delim); } out.extend_from_slice(&cols[c][gi]); }
            if ends[gi] == 0 { out.push(b'\n'); } else if ends[gi] == 1 { out.extend_from_slice(b"\r\n"); }
            gi += 1;
        }
    }
    if out.len() != raw_len { return Err("cvna len mismatch"); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let inp = fs::read(&args[2]).expect("read");
        let t0 = Instant::now();
        let out = encode_cvna(&inp);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("ENC raw={} arch={} ({:.2}%) enc_ms={:.1}", inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let t0 = Instant::now();
        let out = decode_cvna(&inp).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
