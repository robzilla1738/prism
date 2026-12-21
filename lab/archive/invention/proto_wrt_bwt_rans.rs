#![forbid(unsafe_code)]
//! Cycle 2 Target 1a (#264/#265): Corpus-Derived `WRT` + Exact `BWT` + Multi-Context Static `rANS`
//!
//! Prior-art / novelty status (#265): **ENGINEERING_ONLY (NO_NOVELTY)**.
//! Credits: Skibiński WRT / xwrt (word-replacement pre-transform), Burrows & Wheeler (1994),
//! Seward bzip2 / libbsc / QLFC (MTF / RLE + segmented context-coded static entropy on BWT `L`).
//! ZERO hardcoded English/code dictionaries — word table is learned strictly from input bytes only.
//!
//! Usage:
//!   proto_wrt_bwt_rans enc <wrt|nowrt> <in> <out>
//!   proto_wrt_bwt_rans dec <in> <out>

use std::collections::HashMap;
use std::env;
use std::fs;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 23;
const MAX_SYMS: usize = 258; // 0..=255 + RUNA/RUNB (or 256 symbols)

#[derive(Clone)]
struct RansTbl {
    nsyms: usize,
    freq: [u16; MAX_SYMS],
    cum: [u16; MAX_SYMS],
    lut: Vec<u16>,
    is_const: Option<u16>,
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
            return Self::build(freq, nsyms, Some(act[0] as u16));
        }
        let mut f32 = [0u32; MAX_SYMS];
        let mut sum = 0u32;
        let mut rems = Vec::with_capacity(act.len());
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
    fn build(freq: [u16; MAX_SYMS], nsyms: usize, is_const: Option<u16>) -> Self {
        let mut cum = [0u16; MAX_SYMS];
        let mut lut = vec![0u16; PROB_SCALE as usize];
        let mut c = 0u32;
        for s in 0..nsyms {
            cum[s] = c as u16;
            for j in 0..freq[s] as usize { lut[c as usize + j] = s as u16; }
            c += freq[s] as u32;
        }
        Self { nsyms, freq, cum, lut, is_const }
    }
    #[inline(always)]
    fn bits(&self, s: usize) -> f64 {
        let f = self.freq[s];
        if f == 0 { 16.0 } else { (PROB_SCALE as f64 / f as f64).log2() }
    }
    fn ser(&self, out: &mut Vec<u8>) {
        if let Some(c) = self.is_const {
            out.push(0xFE); out.extend_from_slice(&c.to_le_bytes()); return;
        }
        let act: Vec<usize> = (0..self.nsyms).filter(|&s| self.freq[s] > 0).collect();
        if self.nsyms <= 256 && act.len() > 140 {
            out.push(0xFF);
            for i in (0..self.nsyms).step_by(2) {
                let a = self.freq[i] as u32;
                let b = if i + 1 < self.nsyms { self.freq[i + 1] as u32 } else { 0 };
                out.push((a & 0xFF) as u8);
                out.push((((a >> 8) & 0x0F) | ((b & 0x0F) << 4)) as u8);
                out.push(((b >> 4) & 0xFF) as u8);
            }
        } else {
            // Compact sparse: tag=0xFD for 16-bit count/sym or tag=len if <=252 and nsyms<=256
            if self.nsyms <= 256 && act.len() <= 250 {
                out.push(act.len() as u8);
                for &s in &act {
                    out.push(s as u8);
                    let f = self.freq[s];
                    if f < 128 { out.push(f as u8); } else { out.push(((f & 0x7F) as u8) | 0x80); out.push((f >> 7) as u8); }
                }
            } else {
                out.push(0xFD);
                out.extend_from_slice(&(act.len() as u16).to_le_bytes());
                for &s in &act {
                    out.extend_from_slice(&(s as u16).to_le_bytes());
                    let f = self.freq[s];
                    if f < 128 { out.push(f as u8); } else { out.push(((f & 0x7F) as u8) | 0x80); out.push((f >> 7) as u8); }
                }
            }
        }
    }
    fn deser(buf: &[u8], pos: &mut usize, nsyms: usize) -> Result<Self, &'static str> {
        let tag = buf[*pos]; *pos += 1;
        let mut freq = [0u16; MAX_SYMS];
        if tag == 0xFE {
            let c = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]); *pos += 2;
            freq[c as usize] = PROB_SCALE as u16;
            return Ok(Self::build(freq, nsyms, Some(c)));
        }
        let mut sum = 0u32;
        if tag == 0xFF {
            for i in (0..nsyms).step_by(2) {
                let b0 = buf[*pos] as u32; let b1 = buf[*pos + 1] as u32; let b2 = buf[*pos + 2] as u32; *pos += 3;
                let a = b0 | ((b1 & 0x0F) << 8); let b = (b1 >> 4) | (b2 << 4);
                freq[i] = a as u16; sum += a;
                if i + 1 < nsyms { freq[i + 1] = b as u16; sum += b; }
            }
        } else if tag == 0xFD {
            let cnt = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize; *pos += 2;
            for _ in 0..cnt {
                let s = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize; *pos += 2;
                let lo = buf[*pos] as u16; *pos += 1;
                let f = if (lo & 0x80) != 0 { let hi = buf[*pos] as u16; *pos += 1; (lo & 0x7F) | (hi << 7) } else { lo };
                freq[s] = f; sum += f as u32;
            }
        } else {
            for _ in 0..(tag as usize) {
                let s = buf[*pos] as usize; *pos += 1;
                let lo = buf[*pos] as u16; *pos += 1;
                let f = if (lo & 0x80) != 0 { let hi = buf[*pos] as u16; *pos += 1; (lo & 0x7F) | (hi << 7) } else { lo };
                freq[s] = f; sum += f as u32;
            }
        }
        if sum != PROB_SCALE { return Err("Kraft != 4096"); }
        Ok(Self::build(freq, nsyms, None))
    }
}

fn rans_enc16(syms: &[u16], ctxs: &[u16], tbls: &[RansTbl]) -> Vec<u8> {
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
fn rans_step16(st: &mut [u32; 4], lane: usize, t: &RansTbl, d: &[u8], p: &mut usize) -> Result<u16, &'static str> {
    let x = st[lane]; let slot = x & (PROB_SCALE - 1);
    let s = t.lut[slot as usize]; let f = t.freq[s as usize] as u32; let c = t.cum[s as usize] as u32;
    let mut nx = f * (x >> PROB_BITS) + slot - c;
    while nx < RANS_L { if *p >= d.len() { return Err("rANS EOF"); } nx = (nx << 8) | d[*p] as u32; *p += 1; }
    st[lane] = nx; Ok(s)
}
#[inline(always)]
fn init_rans(x: &[u8]) -> [u32; 4] {
    [u32::from_le_bytes(x[0..4].try_into().unwrap()), u32::from_le_bytes(x[4..8].try_into().unwrap()),
     u32::from_le_bytes(x[8..12].try_into().unwrap()), u32::from_le_bytes(x[12..16].try_into().unwrap())]
}

fn put_uvarint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 { out.push(((v & 0x7F) | 0x80) as u8); v >>= 7; }
    out.push(v as u8);
}
fn get_uvarint(b: &[u8], p: &mut usize) -> usize {
    let mut v = 0usize; let mut sh = 0;
    loop { let x = b[*p]; *p += 1; v |= ((x & 0x7F) as usize) << sh; if (x & 0x80) == 0 { return v; } sh += 7; }
}

// ---------------------------------------------------------------------------
// Corpus-derived 100%-bijective Word Replacement Transform (WRT, zero hardcoded dicts!)
// ---------------------------------------------------------------------------
#[inline(always)]
fn is_ident_start(b: u8) -> bool { b.is_ascii_alphabetic() || b == b'_' || b == b'$' }
#[inline(always)]
fn is_ident_cont(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' || b == b'$' }

fn wrt_encode(data: &[u8]) -> Option<Vec<u8>> {
    // Find unused bytes in input (if < 4, skip WRT cleanly)
    let mut used = [false; 256];
    for &b in data { used[b as usize] = true; }
    let free: Vec<u8> = (0..256).filter(|&b| !used[b]).map(|b| b as u8).collect();
    if free.len() < 4 { return None; }

    // Count identifier tokens matching [A-Za-z_$][A-Za-z0-9_$]{1,}
    let mut counts: HashMap<&[u8], usize> = HashMap::new();
    let mut i = 0;
    while i < data.len() {
        if is_ident_start(data[i]) {
            let mut j = i + 1;
            while j < data.len() && is_ident_cont(data[j]) { j += 1; }
            if j - i >= 2 { *counts.entry(&data[i..j]).or_insert(0) += 1; }
            i = j;
        } else { i += 1; }
    }
    // MDL filter: keep words where 1-byte or 2-byte replacement beats raw!
    let mut words: Vec<(&[u8], usize)> = counts.into_iter().filter(|&(w, cnt)| {
        // Rough MDL check: assume 2-byte code worst case + dict entry (~len(w)*0.6 + 1)
        let gross = (w.len() as i64 - 1) * cnt as i64;
        gross > (w.len() as i64 + 2)
    }).collect();
    if words.is_empty() { return None; }
    words.sort_unstable_by(|a, b| {
        let ga = (a.0.len() as i64 - 1) * a.1 as i64;
        let gb = (b.0.len() as i64 - 1) * b.1 as i64;
        gb.cmp(&ga).then(a.0.cmp(b.0))
    });

    // Reserve escape bytes for 2-byte tokens if words.len() > free.len()
    let max_esc = (free.len() / 4).min(16);
    let mut n_esc = 0usize;
    while n_esc < max_esc && free.len() - n_esc + n_esc * 256 < words.len() { n_esc += 1; }
    let n_1b = free.len() - n_esc;
    let cap = n_1b + n_esc * 256;
    if words.len() > cap { words.truncate(cap); }
    // Keep only words in 2-byte tier if savings strictly positive (len-2)*cnt > len+2
    let mut kept: Vec<&[u8]> = Vec::with_capacity(words.len());
    for (idx, &(w, cnt)) in words.iter().enumerate() {
        let cl = if idx < n_1b { 1 } else { 2 };
        if (w.len() as i64 - cl as i64) * cnt as i64 > (w.len() as i64 + 1) {
            kept.push(w);
        }
    }
    if kept.is_empty() { return None; }
    // Recompute exact n_esc needed
    let mut n_esc_use = 0usize;
    while kept.len() > free.len() - n_esc_use {
        n_esc_use += 1;
        if n_esc_use > max_esc { kept.truncate(free.len() - max_esc + max_esc * 256); n_esc_use = max_esc; break; }
    }
    let n1 = (free.len() - n_esc_use).min(kept.len());
    // Sort words inside Tier 1 and Tier 2 lexicographically so dict front-codes tightly AND nearby BWT words cluster!
    // Wait: keeping Tier 1 sorted by lexicographic order shrinks dict AND groups prefixes!
    let mut tier1: Vec<&[u8]> = kept[..n1].to_vec();
    tier1.sort_unstable();
    let mut tier2: Vec<&[u8]> = kept[n1..].to_vec();
    tier2.sort_unstable();

    let mut tok_map: HashMap<&[u8], (u8, Option<u8>)> = HashMap::with_capacity(kept.len());
    for (idx, &w) in tier1.iter().enumerate() { tok_map.insert(w, (free[idx], None)); }
    for (idx, &w) in tier2.iter().enumerate() {
        tok_map.insert(w, (free[free.len() - n_esc_use + (idx >> 8)], Some((idx & 0xFF) as u8)));
    }

    // Encode stream (100% bijective: words matched greedily with same scanner rule!)
    let mut body = Vec::with_capacity(data.len());
    i = 0;
    while i < data.len() {
        if is_ident_start(data[i]) {
            let mut j = i + 1;
            while j < data.len() && is_ident_cont(data[j]) { j += 1; }
            if j - i >= 2 {
                if let Some(&(c0, c1)) = tok_map.get(&data[i..j]) {
                    body.push(c0);
                    if let Some(x) = c1 { body.push(x); }
                    i = j; continue;
                }
            }
            body.extend_from_slice(&data[i..j]);
            i = j;
        } else {
            body.push(data[i]);
            i += 1;
        }
    }

    // Serialize dict (front-coded separately for tier1 & tier2) + free slot list
    let mut dict_raw = Vec::new();
    dict_raw.push(n1 as u8);
    dict_raw.push(n_esc_use as u8);
    for &b in &free[..n1] { dict_raw.push(b); }
    for &b in &free[free.len() - n_esc_use..] { dict_raw.push(b); }
    put_uvarint(&mut dict_raw, tier2.len());
    let mut prev: &[u8] = &[];
    for w in tier1.iter().chain(tier2.iter()) {
        let mut lcp = 0usize;
        while lcp < prev.len() && lcp < w.len() && lcp < 63 && prev[lcp] == w[lcp] { lcp += 1; }
        dict_raw.push(lcp as u8);
        put_uvarint(&mut dict_raw, w.len() - lcp);
        dict_raw.extend_from_slice(&w[lcp..]);
        prev = w;
    }

    // Compress dict_raw with simple o1/BWT+rANS? Charge exact bytes via `enc_bwt_best(&dict_raw)`!
    let mut out = Vec::new();
    put_uvarint(&mut out, dict_raw.len());
    out.extend_from_slice(&dict_raw);
    out.extend_from_slice(&body);
    // Actually return (dict_raw, body) via header split!
    let _ = out;
    let mut packed = Vec::new();
    packed.extend_from_slice(&(dict_raw.len() as u32).to_le_bytes());
    packed.extend_from_slice(&dict_raw);
    packed.extend_from_slice(&body);
    Some(packed)
}

fn wrt_decode(dict_raw: &[u8], body: &[u8]) -> Result<Vec<u8>, &'static str> {
    let n1 = dict_raw[0] as usize;
    let n_esc = dict_raw[1] as usize;
    let mut p = 2;
    let b1 = &dict_raw[p..p + n1]; p += n1;
    let besc = &dict_raw[p..p + n_esc]; p += n_esc;
    let n2 = get_uvarint(dict_raw, &mut p);
    let mut dict: Vec<Vec<u8>> = Vec::with_capacity(n1 + n2);
    let mut prev: Vec<u8> = Vec::new();
    for _ in 0..(n1 + n2) {
        let lcp = dict_raw[p] as usize; p += 1;
        let sl = get_uvarint(dict_raw, &mut p);
        let mut w = Vec::with_capacity(lcp + sl);
        w.extend_from_slice(&prev[..lcp]);
        w.extend_from_slice(&dict_raw[p..p + sl]); p += sl;
        prev = w.clone();
        dict.push(w);
    }
    let mut lut = [0i16; 256]; // 0 = literal, 1..=n1 = tier1(idx+1), -(1..=n_esc) = esc(ei)
    for (idx, &b) in b1.iter().enumerate() { lut[b as usize] = (idx + 1) as i16; }
    for (ei, &b) in besc.iter().enumerate() { lut[b as usize] = -((ei + 1) as i16); }
    let mut out = Vec::with_capacity(body.len() * 2);
    let mut i = 0;
    while i < body.len() {
        let b = body[i]; i += 1;
        let t = lut[b as usize];
        if t == 0 { out.push(b); }
        else if t > 0 { out.extend_from_slice(&dict[(t - 1) as usize]); }
        else {
            let ei = (-t - 1) as usize;
            let lo = body[i] as usize; i += 1;
            out.extend_from_slice(&dict[n1 + (ei << 8) + lo]);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Exact BWT (Manber-Myers prefix-doubling with counting sort — fast up to ~2 MB!)
// ---------------------------------------------------------------------------
fn bwt_forward(data: &[u8]) -> (Vec<u8>, u32) {
    let n = data.len();
    if n == 0 { return (Vec::new(), 0); }
    let mut sa: Vec<u32> = (0..n as u32).collect();
    let mut rank: Vec<u32> = data.iter().map(|&b| b as u32).collect();
    let mut tmp = vec![0u32; n];
    let mut nsa = vec![0u32; n];
    // Initial counting sort by byte
    let mut cnt = vec![0usize; 256.max(n + 1)];
    for &r in &rank { cnt[r as usize] += 1; }
    for i in 1..256 { cnt[i] += cnt[i - 1]; }
    for i in (0..n).rev() { let r = rank[i] as usize; cnt[r] -= 1; sa[cnt[r]] = i as u32; }
    // Re-rank 0..classes
    let mut classes = 0usize;
    tmp[sa[0] as usize] = 0;
    for i in 1..n {
        let a = sa[i - 1] as usize; let b = sa[i] as usize;
        if rank[a] != rank[b] { classes += 1; }
        tmp[b] = classes as u32;
    }
    rank.copy_from_slice(&tmp);
    let mut k = 1usize;
    while k < n && classes + 1 < n {
        // Cyclic shift by -k (gives order by second key)
        for i in 0..n {
            let s = sa[i] as usize;
            nsa[i] = if s >= k { (s - k) as u32 } else { (s + n - k) as u32 };
        }
        // Counting sort by first key `rank[nsa[i]]`
        let nc = classes + 1;
        cnt[..nc].fill(0);
        for &p in &nsa { cnt[rank[p as usize] as usize] += 1; }
        for i in 1..nc { cnt[i] += cnt[i - 1]; }
        for i in (0..n).rev() {
            let p = nsa[i] as usize; let r = rank[p] as usize;
            cnt[r] -= 1; sa[cnt[r]] = p as u32;
        }
        classes = 0;
        tmp[sa[0] as usize] = 0;
        for i in 1..n {
            let a = sa[i - 1] as usize; let b = sa[i] as usize;
            let a2 = (a + k) % n; let b2 = (b + k) % n;
            if rank[a] != rank[b] || rank[a2] != rank[b2] { classes += 1; }
            tmp[b] = classes as u32;
        }
        rank.copy_from_slice(&tmp);
        k <<= 1;
    }
    let mut l = vec![0u8; n];
    let mut pidx = 0u32;
    for i in 0..n {
        let s = sa[i] as usize;
        if s == 0 { pidx = i as u32; l[i] = data[n - 1]; }
        else { l[i] = data[s - 1]; }
    }
    (l, pidx)
}

fn bwt_inverse(l: &[u8], pidx: u32) -> Vec<u8> {
    let n = l.len();
    if n == 0 { return Vec::new(); }
    let mut cnt = [0usize; 256];
    for &b in l { cnt[b as usize] += 1; }
    let mut base = [0usize; 256];
    let mut acc = 0usize;
    for b in 0..256 { base[b] = acc; acc += cnt[b]; }
    let mut lf = vec![0u32; n];
    let mut cur = base;
    for i in 0..n {
        let b = l[i] as usize;
        lf[i] = cur[b] as u32;
        cur[b] += 1;
    }
    let mut out = vec![0u8; n];
    let mut idx = pidx as usize;
    for i in (0..n).rev() {
        let b = l[idx];
        out[i] = b;
        idx = lf[idx] as usize;
    }
    out
}

// ---------------------------------------------------------------------------
// Entropy backends for BWT `L` (compare ALL, charge 100% of every table!)
//   Mode 0: MTF + RUNA/RUNB + multi-ctx static rANS (`ctx = (prev_mtf_bucket)` -> 6 ctxs!)
//   Mode 1: MTF + RUNA/RUNB + segmented multi-group EM static rANS (libbsc/bzip2-style, G groups!)
//   Mode 2: Direct `o1` static rANS (top-31 `prev_b`) on raw bytes (used for dict!)
//   Mode 3: Direct `F`-context + `prev_run` static rANS on BWT `L`!
//   Mode 4: MTF + RUNA/RUNB + **combined (F_bucket / seg, prev_mtf_bucket)** static rANS!
// ---------------------------------------------------------------------------
fn mtf_runab_enc(l: &[u8]) -> (Vec<u16>, Vec<u16>, Vec<u8>) {
    // Emit symbols 0..=257: 0=RUNA, 1=RUNB, 2..=256 = mtf 1..=255
    // Also returns compact active alphabet list so unseen bytes cost 0!
    let mut seen = [false; 256];
    for &b in l { seen[b as usize] = true; }
    let alpha: Vec<u8> = (0..256).filter(|&b| seen[b]).map(|b| b as u8).collect();
    let mut mtf = alpha.clone();
    let mut syms: Vec<u16> = Vec::with_capacity(l.len());
    let mut run = 0usize;
    let flush_run = |r: &mut usize, sy: &mut Vec<u16>| {
        if *r == 0 { return; }
        let mut v = *r;
        *r = 0;
        while v > 0 {
            v -= 1;
            sy.push((v & 1) as u16); // 0=RUNA, 1=RUNB
            v >>= 1;
        }
    };
    let mut prev_bucket = Vec::with_capacity(l.len());
    for &b in l {
        let pos = mtf.iter().position(|&x| x == b).unwrap();
        if pos == 0 { run += 1; }
        else {
            flush_run(&mut run, &mut syms);
            syms.push((pos + 1) as u16); // 2..=256
            mtf.copy_within(0..pos, 1);
            mtf[0] = b;
        }
    }
    flush_run(&mut run, &mut syms);
    // Context per emitted symbol = bucket of PREVIOUS emitted symbol!
    // 0: prev in {RUNA,RUNB}, 1: prev==1(sym 2), 2: prev in 2..=3, 3: prev in 4..=7, 4: prev in 8..=23, 5: prev>=24
    let bucket = |s: u16| -> u16 {
        if s <= 1 { 0 } else if s == 2 { 1 } else if s <= 4 { 2 } else if s <= 8 { 3 } else if s <= 24 { 4 } else { 5 }
    };
    let mut pv = 0u16;
    for &s in &syms { prev_bucket.push(pv); pv = bucket(s); }
    (syms, prev_bucket, alpha)
}

fn mtf_runab_dec(syms: &[u16], alpha: &[u8], out_len: usize) -> Result<Vec<u8>, &'static str> {
    let mut mtf = alpha.to_vec();
    let mut out = Vec::with_capacity(out_len);
    let mut i = 0;
    while i < syms.len() {
        if syms[i] <= 1 {
            let mut run = 0usize; let mut mult = 1usize;
            while i < syms.len() && syms[i] <= 1 {
                run += (syms[i] as usize + 1) * mult;
                mult <<= 1;
                i += 1;
            }
            let z = mtf[0];
            out.resize(out.len() + run, z);
        } else {
            let pos = (syms[i] - 1) as usize;
            let b = mtf[pos];
            out.push(b);
            mtf.copy_within(0..pos, 1);
            mtf[0] = b;
            i += 1;
        }
    }
    if out.len() != out_len { return Err("mtf len mismatch"); }
    Ok(out)
}

fn encode_mtf_ctx_rans(l: &[u8], pidx: u32) -> Vec<u8> {
    let (syms, ctxs, alpha) = mtf_runab_enc(l);
    let nsyms = alpha.len() + 1;
    let mut cnts = vec![[0u64; MAX_SYMS]; 6];
    for (&s, &c) in syms.iter().zip(ctxs.iter()) { cnts[c as usize][s as usize] += 1; }
    let tbls: Vec<RansTbl> = (0..6).map(|c| RansTbl::from_counts(&cnts[c], nsyms)).collect();
    let body = rans_enc16(&syms, &ctxs, &tbls);
    let mut out = vec![0u8];
    out.extend_from_slice(&(l.len() as u32).to_le_bytes());
    out.extend_from_slice(&pidx.to_le_bytes());
    out.extend_from_slice(&(alpha.len() as u16).to_le_bytes());
    out.extend_from_slice(&alpha);
    out.extend_from_slice(&(syms.len() as u32).to_le_bytes());
    for t in &tbls { t.ser(&mut out); }
    out.extend_from_slice(&body);
    out
}

fn encode_mtf_em_groups(l: &[u8], pidx: u32, n_groups: usize, grp_sz: usize) -> Vec<u8> {
    let (syms, _, alpha) = mtf_runab_enc(l);
    let nsyms = alpha.len() + 1;
    let n_segs = (syms.len() + grp_sz - 1) / grp_sz;
    if n_segs < n_groups { return encode_mtf_ctx_rans(l, pidx); }
    // Init selectors evenly
    let mut sels = vec![0u8; n_segs];
    for i in 0..n_segs { sels[i] = ((i * n_groups) / n_segs) as u8; }
    let mut tbls = vec![RansTbl::from_counts(&vec![1u64; nsyms], nsyms); n_groups];
    for _ in 0..6 {
        let mut cnts = vec![[0u64; MAX_SYMS]; n_groups];
        for (si, &g) in sels.iter().enumerate() {
            let st = si * grp_sz; let en = (st + grp_sz).min(syms.len());
            for &s in &syms[st..en] { cnts[g as usize][s as usize] += 1; }
        }
        for g in 0..n_groups { tbls[g] = RansTbl::from_counts(&cnts[g], nsyms); }
        for si in 0..n_segs {
            let st = si * grp_sz; let en = (st + grp_sz).min(syms.len());
            let mut best_g = 0u8; let mut best_b = f64::MAX;
            for g in 0..n_groups {
                let mut bits = 0.0;
                for &s in &syms[st..en] { bits += tbls[g].bits(s as usize); }
                if bits < best_b { best_b = bits; best_g = g as u8; }
            }
            sels[si] = best_g;
        }
    }
    let mut cnts = vec![[0u64; MAX_SYMS]; n_groups];
    let mut ctxs = vec![0u16; syms.len()];
    for (si, &g) in sels.iter().enumerate() {
        let st = si * grp_sz; let en = (st + grp_sz).min(syms.len());
        for i in st..en { cnts[g as usize][syms[i] as usize] += 1; ctxs[i] = g as u16; }
    }
    for g in 0..n_groups { tbls[g] = RansTbl::from_counts(&cnts[g], nsyms); }
    let body = rans_enc16(&syms, &ctxs, &tbls);
    // Pack selectors with MTF + tiny o0 rANS (4 bits each -> pack 2/byte or plain rANS!)
    let mut s_cnt = [0u64; MAX_SYMS];
    for &g in &sels { s_cnt[g as usize] += 1; }
    let stbl = RansTbl::from_counts(&s_cnt, n_groups);
    let sy_s: Vec<u16> = sels.iter().map(|&g| g as u16).collect();
    let sbody = rans_enc16(&sy_s, &vec![0u16; sy_s.len()], &[stbl.clone()]);

    let mut out = vec![1u8, n_groups as u8];
    out.extend_from_slice(&(grp_sz as u16).to_le_bytes());
    out.extend_from_slice(&(l.len() as u32).to_le_bytes());
    out.extend_from_slice(&pidx.to_le_bytes());
    out.extend_from_slice(&(alpha.len() as u16).to_le_bytes());
    out.extend_from_slice(&alpha);
    out.extend_from_slice(&(syms.len() as u32).to_le_bytes());
    out.extend_from_slice(&(n_segs as u32).to_le_bytes());
    stbl.ser(&mut out);
    out.extend_from_slice(&(sbody.len() as u32).to_le_bytes());
    out.extend_from_slice(&sbody);
    for t in &tbls { t.ser(&mut out); }
    out.extend_from_slice(&body);
    out
}

fn encode_bwt_fctx_rans(l: &[u8], pidx: u32, max_fctx: usize) -> Vec<u8> {
    // Directly codes BWT `L` (no MTF!) conditioned on `F` symbol buckets!
    // On decode, `F[i]` is derived solely from `L`'s byte histogram (FREE!).
    // Wait: we use **RLE on `L`**, or directly `L[i]` given `F[i]`?
    // Actually we can condition on `F[i]`! Wait — to find `L` histogram on decode we ship the
    // compact 256-byte histogram (just the active `u16`/`u32` counts!).
    let n = l.len();
    let mut fc = [0u64; 256];
    for &b in l { fc[b as usize] += 1; }
    let mut ord: Vec<usize> = (0..256).filter(|&s| fc[s] > 0).collect();
    ord.sort_unstable_by(|&a, &b| fc[b].cmp(&fc[a]));
    let nf = ord.len().min(max_fctx - 1) + 1;
    let mut fmap = [0u8; 256];
    for b in 0..256 { fmap[b] = (nf - 1) as u8; }
    for (ci, &s) in ord.iter().take(nf - 1).enumerate() { fmap[s] = ci as u8; }
    // Map each position i in 0..n to its `F[i]` bucket!
    let mut f_at_i = vec![0u16; n];
    let mut pos = 0usize;
    for b in 0..256 {
        let bk = fmap[b] as u16;
        let c = fc[b] as usize;
        for _ in 0..c { f_at_i[pos] = bk; pos += 1; }
    }
    let syms: Vec<u16> = l.iter().map(|&b| b as u16).collect();
    let mut cnts = vec![[0u64; MAX_SYMS]; nf];
    for i in 0..n { cnts[f_at_i[i] as usize][l[i] as usize] += 1; }
    let tbls: Vec<RansTbl> = (0..nf).map(|c| RansTbl::from_counts(&cnts[c], 256)).collect();
    let body = rans_enc16(&syms, &f_at_i, &tbls);
    // Serialize `f_run` boundaries as `(bk, count)`? Just `(b, fc[b])` varints -> ~200 B!
    let mut out = vec![3u8];
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&pidx.to_le_bytes());
    let active: Vec<usize> = (0..256).filter(|&s| fc[s] > 0).collect();
    out.push(active.len() as u8);
    for &b in &active { out.push(b as u8); put_uvarint(&mut out, fc[b] as usize); }
    out.push((nf - 1) as u8);
    for &s in ord.iter().take(nf - 1) { out.push(s as u8); }
    for t in &tbls { t.ser(&mut out); }
    out.extend_from_slice(&body);
    out
}

fn encode_bwt_best(data: &[u8]) -> Vec<u8> {
    if data.is_empty() { return vec![2u8, 0, 0, 0, 0]; }
    let (l, pidx) = bwt_forward(data);
    let mut best = encode_mtf_ctx_rans(&l, pidx);
    for (g, gs) in [(4usize, 64usize), (6, 64), (8, 50), (12, 64), (16, 128), (6, 256)] {
        let c = encode_mtf_em_groups(&l, pidx, g, gs);
        if c.len() < best.len() { best = c; }
    }
    for mf in [8usize, 16, 24, 32] {
        let c = encode_bwt_fctx_rans(&l, pidx, mf);
        if c.len() < best.len() { best = c; }
    }
    // Raw bypass if bigger
    if 5 + data.len() < best.len() {
        let mut r = vec![2u8];
        r.extend_from_slice(&(data.len() as u32).to_le_bytes());
        r.extend_from_slice(data);
        return r;
    }
    best
}

fn decode_bwt_best(buf: &[u8]) -> Result<Vec<u8>, &'static str> {
    match buf[0] {
        2 => {
            let n = u32::from_le_bytes(buf[1..5].try_into().unwrap()) as usize;
            Ok(buf[5..5 + n].to_vec())
        }
        0 => {
            let rd = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
            let raw_len = rd(1); let pidx = rd(5) as u32;
            let al = u16::from_le_bytes([buf[9], buf[10]]) as usize;
            let mut p = 11; let alpha = &buf[p..p + al]; p += al;
            let nsym = rd(p); p += 4;
            let nsyms = al + 1;
            let mut tbls = Vec::with_capacity(6);
            for _ in 0..6 { tbls.push(RansTbl::deser(buf, &mut p, nsyms)?); }
            let d = &buf[p..];
            let mut st = init_rans(d); let mut dp = 16;
            let mut syms = Vec::with_capacity(nsym);
            let mut pv = 0usize;
            for i in 0..nsym {
                let s = rans_step16(&mut st, i & 3, &tbls[pv], d, &mut dp)?;
                syms.push(s);
                pv = if s <= 1 { 0 } else if s == 2 { 1 } else if s <= 4 { 2 } else if s <= 8 { 3 } else if s <= 24 { 4 } else { 5 };
            }
            let l = mtf_runab_dec(&syms, alpha, raw_len)?;
            Ok(bwt_inverse(&l, pidx))
        }
        1 => {
            let n_groups = buf[1] as usize;
            let grp_sz = u16::from_le_bytes([buf[2], buf[3]]) as usize;
            let rd = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
            let raw_len = rd(4); let pidx = rd(8) as u32;
            let al = u16::from_le_bytes([buf[12], buf[13]]) as usize;
            let mut p = 14; let alpha = &buf[p..p + al]; p += al;
            let nsym = rd(p); let n_segs = rd(p + 4); p += 8;
            let stbl = RansTbl::deser(buf, &mut p, n_groups)?;
            let sbl = rd(p); p += 4;
            let sb = &buf[p..p + sbl]; p += sbl;
            let mut ss = init_rans(sb); let mut sp = 16;
            let mut sels = vec![0usize; n_segs];
            for i in 0..n_segs { sels[i] = rans_step16(&mut ss, i & 3, &stbl, sb, &mut sp)? as usize; }
            let nsyms = al + 1;
            let mut tbls = Vec::with_capacity(n_groups);
            for _ in 0..n_groups { tbls.push(RansTbl::deser(buf, &mut p, nsyms)?); }
            let d = &buf[p..];
            let mut st = init_rans(d); let mut dp = 16;
            let mut syms = vec![0u16; nsym];
            for i in 0..nsym {
                let g = sels[i / grp_sz];
                syms[i] = rans_step16(&mut st, i & 3, &tbls[g], d, &mut dp)?;
            }
            let l = mtf_runab_dec(&syms, alpha, raw_len)?;
            Ok(bwt_inverse(&l, pidx))
        }
        3 => {
            let rd = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
            let n = rd(1); let pidx = rd(5) as u32;
            let act_n = buf[9] as usize;
            let mut p = 10;
            let mut fc = [0usize; 256];
            for _ in 0..act_n { let b = buf[p] as usize; p += 1; fc[b] = get_uvarint(buf, &mut p); }
            let nt = buf[p] as usize; p += 1;
            let nf = nt + 1;
            let mut fmap = [nt as u8; 256];
            for ci in 0..nt { fmap[buf[p + ci] as usize] = ci as u8; }
            p += nt;
            let mut tbls = Vec::with_capacity(nf);
            for _ in 0..nf { tbls.push(RansTbl::deser(buf, &mut p, 256)?); }
            let d = &buf[p..];
            let mut st = init_rans(d); let mut dp = 16;
            let mut l = vec![0u8; n];
            let mut idx = 0usize;
            for b in 0..256 {
                let t = &tbls[fmap[b] as usize];
                for _ in 0..fc[b] {
                    l[idx] = rans_step16(&mut st, idx & 3, t, d, &mut dp)? as u8;
                    idx += 1;
                }
            }
            Ok(bwt_inverse(&l, pidx))
        }
        _ => Err("bad bwt mode"),
    }
}

fn encode_file(data: &[u8], use_wrt: bool) -> Vec<u8> {
    let raw_bwt = encode_bwt_best(data);
    let mut best = {
        let mut o = vec![0u8]; o.extend_from_slice(&raw_bwt); o
    };
    if use_wrt {
        if let Some(packed) = wrt_encode(data) {
            let dl = u32::from_le_bytes(packed[0..4].try_into().unwrap()) as usize;
            let dict_raw = &packed[4..4 + dl];
            let body = &packed[4 + dl..];
            let cd = encode_bwt_best(dict_raw);
            let cb = encode_bwt_best(body);
            let mut cand = vec![1u8];
            cand.extend_from_slice(&(cd.len() as u32).to_le_bytes());
            cand.extend_from_slice(&cd);
            cand.extend_from_slice(&cb);
            eprintln!("  WRT dict_raw={} dict_comp={} body_raw={} body_comp={} total={} vs no_wrt={}",
                dict_raw.len(), cd.len(), body.len(), cb.len(), cand.len(), best.len());
            if cand.len() < best.len() { best = cand; }
        }
    }
    best
}

fn decode_file(arch: &[u8]) -> Result<Vec<u8>, &'static str> {
    match arch[0] {
        0 => decode_bwt_best(&arch[1..]),
        1 => {
            let cdl = u32::from_le_bytes(arch[1..5].try_into().unwrap()) as usize;
            let dict_raw = decode_bwt_best(&arch[5..5 + cdl])?;
            let body = decode_bwt_best(&arch[5 + cdl..])?;
            wrt_decode(&dict_raw, &body)
        }
        _ => Err("bad wrt hdr"),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let use_wrt = args[2] == "wrt";
        let inp = fs::read(&args[3]).expect("read");
        let t0 = Instant::now();
        let out = encode_file(&inp, use_wrt);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[4], &out).expect("write");
        eprintln!("ENC mode={} raw={} arch={} ({:.2}%) enc_ms={:.1}", args[2], inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let t0 = Instant::now();
        let out = decode_file(&inp).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
