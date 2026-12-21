#![forbid(unsafe_code)]
//! A08 (`F-SLP-SIMD`) `[PURE-ASYM]` Standalone Zero-Dep Safe Rust Prototype (#251/#255/#256).
//!
//! ZERO context mixing, ZERO LZ sliding window, ZERO BWT, ZERO format peeling, ZERO dedup!
//! Fixes `#255` Kraft impossibility: uses L = 16384 (14-bit) static 4-way rANS with
//! alphabet <= 2048 (Tier 0: 0..255, Tier 1: <=1024 flat 2..16B strings, Tier 2: <=768 macros!).
//! Directly tests `#256` narrow delta vs FSST / GLZA / Re-Pair:
//!   - `noholes`: depth-bounded (<=4) flat Tier-1 + concatenated Tier-2 grammar (Re-Pair/FSST control)
//!   - `holes`  : adds parameterized 1-byte hole Tier-2 macros `(a, *, b)` with separate param stream!
//!
//! Usage:
//!   proto_a08_fslp_simd enc <noholes|holes> <in> <out.a08> [chunks=1]
//!   proto_a08_fslp_simd dec <in.a08> <out> [threads=0]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 14;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 16384 — Kraft-safe for <= 2048 symbols!
const RANS_L: u64 = 1u64 << 31; // 64-bit state for 14-bit precision (overflow-free!)
const MAX_T1: usize = 1024;
const MAX_T2: usize = 768;
const MAX_ALPHA: usize = 256 + MAX_T1 + MAX_T2; // 2048

#[derive(Clone)]
struct Rans14 {
    nsyms: usize,
    freq: Vec<u16>,
    cum: Vec<u16>,
    lut: Vec<u16>,
}

impl Rans14 {
    fn from_counts(counts: &[u64], nsyms: usize) -> Self {
        let tot: u64 = counts[..nsyms].iter().sum();
        let mut freq = vec![0u16; nsyms];
        if tot == 0 {
            freq[0] = PROB_SCALE as u16;
            return Self::build(freq);
        }
        let active: Vec<usize> = (0..nsyms).filter(|&s| counts[s] > 0).collect();
        if active.len() == 1 {
            freq[active[0]] = PROB_SCALE as u16;
            return Self::build(freq);
        }
        let mut f32 = vec![0u32; nsyms];
        let mut sum = 0u32;
        let mut rems = Vec::with_capacity(active.len());
        for &s in &active {
            let num = (counts[s] as u128) * (PROB_SCALE as u128);
            let q = (num / tot as u128) as u32;
            let r = (num % tot as u128) as u64;
            let v = q.max(1);
            f32[s] = v; sum += v; rems.push((r, s));
        }
        if sum < PROB_SCALE {
            rems.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut need = PROB_SCALE - sum;
            let mut i = 0;
            while need > 0 { f32[rems[i % rems.len()].1] += 1; need -= 1; i += 1; }
        } else if sum > PROB_SCALE {
            let mut extra = sum - PROB_SCALE;
            let mut ord = active.clone();
            ord.sort_unstable_by(|&a, &b| f32[b].cmp(&f32[a]).then(a.cmp(&b)));
            while extra > 0 {
                for &s in &ord {
                    if extra == 0 { break; }
                    if f32[s] > 1 { f32[s] -= 1; extra -= 1; }
                }
            }
        }
        for s in 0..nsyms { freq[s] = f32[s] as u16; }
        Self::build(freq)
    }

    fn build(freq: Vec<u16>) -> Self {
        let nsyms = freq.len();
        let mut cum = vec![0u16; nsyms];
        let mut lut = vec![0u16; PROB_SCALE as usize];
        let mut c = 0u32;
        for s in 0..nsyms {
            cum[s] = c as u16;
            let f = freq[s] as usize;
            for j in 0..f { lut[c as usize + j] = s as u16; }
            c += f as u32;
        }
        debug_assert_eq!(c, PROB_SCALE);
        Self { nsyms, freq, cum, lut }
    }

    fn serialize(&self, out: &mut Vec<u8>) {
        let active: Vec<usize> = (0..self.nsyms).filter(|&s| self.freq[s] > 0).collect();
        out.extend_from_slice(&(self.nsyms as u16).to_le_bytes());
        out.extend_from_slice(&(active.len() as u16).to_le_bytes());
        for &s in &active {
            out.extend_from_slice(&(s as u16).to_le_bytes());
            out.extend_from_slice(&self.freq[s].to_le_bytes());
        }
    }

    fn deserialize(buf: &[u8], pos: &mut usize) -> Result<Self, &'static str> {
        let nsyms = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize;
        let na = u16::from_le_bytes([buf[*pos + 2], buf[*pos + 3]]) as usize;
        *pos += 4;
        let mut freq = vec![0u16; nsyms];
        let mut sum = 0u32;
        for _ in 0..na {
            let s = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize;
            let f = u16::from_le_bytes([buf[*pos + 2], buf[*pos + 3]]);
            *pos += 4;
            if s >= nsyms { return Err("sym oob"); }
            freq[s] = f; sum += f as u32;
        }
        if sum != PROB_SCALE { return Err("Kraft != 16384"); }
        Ok(Self::build(freq))
    }
}

fn rans14_enc(syms: &[u16], tbl: &Rans14) -> Vec<u8> {
    let mut rev = Vec::with_capacity(syms.len() + 32);
    let mut st = [RANS_L; 4];
    for i in (0..syms.len()).rev() {
        let s = syms[i] as usize;
        let f = tbl.freq[s] as u64;
        let c = tbl.cum[s] as u64;
        assert!(f > 0);
        let lane = i & 3;
        let mut x = st[lane];
        let x_max = ((RANS_L >> PROB_BITS) << 16) * f;
        while x >= x_max {
            rev.push((x & 0xFF) as u8);
            rev.push(((x >> 8) & 0xFF) as u8);
            x >>= 16;
        }
        st[lane] = ((x / f) << PROB_BITS) + (x % f) + c;
    }
    let mut out = Vec::with_capacity(32 + rev.len());
    for l in 0..4 { out.extend_from_slice(&st[l].to_le_bytes()); }
    for &b in rev.iter().rev() { out.push(b); }
    out
}

fn rans14_dec(data: &[u8], n: usize, tbl: &Rans14) -> Result<Vec<u16>, &'static str> {
    if data.len() < 32 { return Err("EOF rans14"); }
    let mut st = [
        u64::from_le_bytes(data[0..8].try_into().unwrap()),
        u64::from_le_bytes(data[8..16].try_into().unwrap()),
        u64::from_le_bytes(data[16..24].try_into().unwrap()),
        u64::from_le_bytes(data[24..32].try_into().unwrap()),
    ];
    let mut p = 32usize;
    let mut out = vec![0u16; n];
    let mask = (PROB_SCALE - 1) as u64;
    for i in 0..n {
        let lane = i & 3;
        let x = st[lane];
        let slot = x & mask;
        let s = tbl.lut[slot as usize];
        out[i] = s;
        let f = tbl.freq[s as usize] as u64;
        let c = tbl.cum[s as usize] as u64;
        let mut nx = f * (x >> PROB_BITS) + slot - c;
        while nx < RANS_L {
            if p + 1 >= data.len() { return Err("rans14 underflow"); }
            let w = (data[p + 1] as u64) | ((data[p] as u64) << 8);
            p += 2;
            nx = (nx << 16) | w;
        }
        st[lane] = nx;
    }
    Ok(out)
}

/// Macro definition:
///   - Tier 1 (id 256..256+t1.len()): flat byte string len 2..=16 (packed contiguous in arena!)
///   - Tier 2 (id 256+t1.len()..): either (a, b) [has_hole=0] OR (a, *, b) [has_hole=1, 1B hole from param stream!]
#[derive(Clone, Copy)]
struct T2Rule {
    a: u16,
    b: u16,
    has_hole: u8,
}

fn expand_len_capped(id: u16, t1: &[Vec<u8>], t2: &[T2Rule], base_t2: usize, depth: u8) -> Option<(usize, u8)> {
    if depth > 4 { return None; }
    let i = id as usize;
    if i < 256 { return Some((1, depth)); }
    if i < base_t2 { return Some((t1[i - 256].len(), depth)); }
    let r = t2[i - base_t2];
    let (la, da) = expand_len_capped(r.a, t1, t2, base_t2, depth + 1)?;
    let (lb, db) = expand_len_capped(r.b, t1, t2, base_t2, depth + 1)?;
    let tot = la + lb + r.has_hole as usize;
    if tot > 64 { None } else { Some((tot, da.max(db))) }
}

fn encode_a08(data: &[u8], use_holes: bool, nc: usize) -> Vec<u8> {
    // Work on single sequence of symbols (with chunk boundaries preserved as sentinel 0xFFFF during pairing!)
    let mut seq: Vec<u16> = Vec::with_capacity(data.len() + nc);
    let cs = (data.len() + nc.max(1) - 1) / nc.max(1);
    for ci in 0..nc.max(1) {
        let s = ci * cs;
        let e = ((ci + 1) * cs).min(data.len());
        if ci > 0 { seq.push(u16::MAX); }
        for &b in &data[s..e] { seq.push(b as u16); }
    }

    let mut t1: Vec<Vec<u8>> = Vec::new();
    let mut t2: Vec<T2Rule> = Vec::new();

    // Helper: materialize flat byte string for Tier-1 candidate (only flat bytes, len <= 16!)
    let try_flat = |sym: u16, t1: &[Vec<u8>]| -> Option<Vec<u8>> {
        if sym < 256 { Some(vec![sym as u8]) }
        else if (sym as usize) < 256 + t1.len() { Some(t1[sym as usize - 256].clone()) }
        else { None }
    };

    // Pass 1: Bounded Re-Pair building flat Tier-1 (up to MAX_T1 entries, each 2..=16 B!)
    while t1.len() < MAX_T1 {
        let mut pairs: HashMap<u32, usize> = HashMap::new();
        let mut i = 0;
        while i + 1 < seq.len() {
            let a = seq[i]; let b = seq[i + 1];
            if a != u16::MAX && b != u16::MAX {
                *pairs.entry(((a as u32) << 16) | b as u32).or_insert(0) += 1;
            }
            i += 1;
        }
        let mut best_k = 0u32; let mut best_c = 0usize;
        for (&k, &c) in &pairs {
            if c < 4 { continue; }
            let a = (k >> 16) as u16; let b = (k & 0xFFFF) as u16;
            if let (Some(fa), Some(fb)) = (try_flat(a, &t1), try_flat(b, &t1)) {
                if fa.len() + fb.len() <= 16 {
                    // MDL gain proxy: (c - 1) * 1.2B - (fa.len() + fb.len() + 2)B
                    let gain = (c as isize) * 12 - ((fa.len() + fb.len() + 5) as isize) * 10;
                    if gain > 0 && c > best_c {
                        best_c = c; best_k = k;
                    }
                }
            }
        }
        if best_c == 0 { break; }
        let a = (best_k >> 16) as u16; let b = (best_k & 0xFFFF) as u16;
        let mut s = try_flat(a, &t1).unwrap();
        s.extend_from_slice(&try_flat(b, &t1).unwrap());
        let nid = (256 + t1.len()) as u16;
        t1.push(s);
        let mut nseq = Vec::with_capacity(seq.len());
        let mut j = 0;
        while j < seq.len() {
            if j + 1 < seq.len() && seq[j] == a && seq[j + 1] == b {
                nseq.push(nid); j += 2;
            } else {
                nseq.push(seq[j]); j += 1;
            }
        }
        seq = nseq;
    }

    let base_t2 = 256 + t1.len();
    // Pass 2: Tier-2 macros — compare best pair (a, b) AND (if use_holes) best 1-byte hole triple (a, byte, b)!
    // Track hole parameters inline via a parallel vector!
    let mut param_map: Vec<Vec<u8>> = vec![Vec::new(); seq.len()];
    let _ = &mut param_map;
    // Simpler: store params emitted per token position (when a hole rule is created, attach its byte to that pos!)
    // Actually keep seq_params: Vec<Option<u8>>? No — a Tier-2 rule can combine two earlier rules that each have holes,
    // so attach `Vec<u8>`? Even simpler: keep a flat `params` pool via index range `(p_off, p_len)`?
    // Simplest & zero bug: allow `has_hole=1` ONLY when `a < base_t2 && b < base_t2` (so hole byte is always strictly in middle!),
    // meaning `seq_hole: Vec<u16>` (0x100 = no hole, 0..255 = literal hole byte)!
    let mut seq_hole: Vec<u16> = vec![0x100; seq.len()];
    while t2.len() < MAX_T2 {
        let mut pairs: HashMap<u32, usize> = HashMap::new();
        for i in 0..seq.len().saturating_sub(1) {
            let a = seq[i]; let b = seq[i + 1];
            if a != u16::MAX && b != u16::MAX && seq_hole[i] == 0x100 && seq_hole[i + 1] == 0x100 {
                *pairs.entry(((a as u32) << 16) | b as u32).or_insert(0) += 1;
            }
        }
        let mut best_score = 0isize;
        let mut best_rule: Option<T2Rule> = None;
        for (&k, &c) in &pairs {
            if c < 4 { continue; }
            let a = (k >> 16) as u16; let b = (k & 0xFFFF) as u16;
            if expand_len_capped(a, &t1, &t2, base_t2, 0).is_none() || expand_len_capped(b, &t1, &t2, base_t2, 0).is_none() {
                continue;
            }
            let sc = (c as isize - 1) * 12 - 50; // ~1.2B/occ - 5B def
            if sc > best_score { best_score = sc; best_rule = Some(T2Rule { a, b, has_hole: 0 }); }
        }
        if use_holes {
            let mut triples: HashMap<u32, usize> = HashMap::new();
            for i in 0..seq.len().saturating_sub(2) {
                let a = seq[i]; let mid = seq[i + 1]; let b = seq[i + 2];
                if a != u16::MAX && b != u16::MAX && mid < 256 && seq_hole[i] == 0x100 && seq_hole[i + 2] == 0x100
                    && (a as usize) < base_t2 && (b as usize) < base_t2
                {
                    *triples.entry(((a as u32) << 16) | b as u32).or_insert(0) += 1;
                }
            }
            for (&k, &c) in &triples {
                if c < 5 { continue; }
                let a = (k >> 16) as u16; let b = (k & 0xFFFF) as u16;
                // Replacing (a, mid, b) -> (rule, hole=mid) saves ~1.2B/occ (mid still costs ~1B in param stream!)
                let sc = (c as isize - 1) * 12 - 60;
                if sc > best_score { best_score = sc; best_rule = Some(T2Rule { a, b, has_hole: 1 }); }
            }
        }
        let Some(rule) = best_rule else { break; };
        let nid = (base_t2 + t2.len()) as u16;
        t2.push(rule);
        let mut nseq = Vec::with_capacity(seq.len());
        let mut nhole = Vec::with_capacity(seq.len());
        let mut j = 0;
        while j < seq.len() {
            if rule.has_hole == 0 {
                if j + 1 < seq.len() && seq[j] == rule.a && seq[j + 1] == rule.b
                    && seq_hole[j] == 0x100 && seq_hole[j + 1] == 0x100
                {
                    nseq.push(nid); nhole.push(0x100); j += 2;
                } else {
                    nseq.push(seq[j]); nhole.push(seq_hole[j]); j += 1;
                }
            } else {
                if j + 2 < seq.len() && seq[j] == rule.a && seq[j + 1] < 256 && seq[j + 2] == rule.b
                    && seq_hole[j] == 0x100 && seq_hole[j + 2] == 0x100
                {
                    nseq.push(nid); nhole.push(seq[j + 1]); j += 3;
                } else {
                    nseq.push(seq[j]); nhole.push(seq_hole[j]); j += 1;
                }
            }
        }
        seq = nseq; seq_hole = nhole;
    }

    // Split back into chunks at u16::MAX sentinels
    let mut chunk_syms: Vec<Vec<u16>> = Vec::new();
    let mut chunk_params: Vec<Vec<u16>> = Vec::new();
    let mut cur_s = Vec::new();
    let mut cur_p = Vec::new();
    for (&s, &h) in seq.iter().zip(seq_hole.iter()) {
        if s == u16::MAX {
            chunk_syms.push(cur_s); chunk_params.push(cur_p);
            cur_s = Vec::new(); cur_p = Vec::new();
        } else {
            cur_s.push(s);
            if h < 256 { cur_p.push(h); }
        }
    }
    chunk_syms.push(cur_s); chunk_params.push(cur_p);

    let alpha = base_t2 + t2.len();
    debug_assert!(alpha <= MAX_ALPHA);
    let mut r_cnt = vec![0u64; alpha];
    let mut p_cnt = vec![0u64; 256];
    for cs in &chunk_syms { for &s in cs { r_cnt[s as usize] += 1; } }
    for cp in &chunk_params { for &p in cp { p_cnt[p as usize] += 1; } }
    let r_tbl = Rans14::from_counts(&r_cnt, alpha);
    let p_tbl = Rans14::from_counts(&p_cnt, 256);

    // Serialize header + flat Tier-1 arena + Tier-2 rules + tables + parallel chunks
    let mut out = Vec::new();
    out.extend_from_slice(b"A08G");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(t1.len() as u16).to_le_bytes());
    for s in &t1 { out.push(s.len() as u8); out.extend_from_slice(s); }
    out.extend_from_slice(&(t2.len() as u16).to_le_bytes());
    for r in &t2 {
        out.extend_from_slice(&r.a.to_le_bytes());
        out.extend_from_slice(&r.b.to_le_bytes());
        out.push(r.has_hole);
    }
    let dict_bytes = out.len();
    r_tbl.serialize(&mut out);
    p_tbl.serialize(&mut out);
    let tbl_bytes = out.len() - dict_bytes;
    let n_ch = chunk_syms.len();
    out.extend_from_slice(&(n_ch as u32).to_le_bytes());
    let mut blobs = Vec::with_capacity(n_ch);
    for (cs, cp) in chunk_syms.iter().zip(chunk_params.iter()) {
        let rb = rans14_enc(cs, &r_tbl);
        let pb = if cp.is_empty() { Vec::new() } else { rans14_enc(cp, &p_tbl) };
        let mut bl = Vec::with_capacity(16 + rb.len() + pb.len());
        bl.extend_from_slice(&(cs.len() as u32).to_le_bytes());
        bl.extend_from_slice(&(cp.len() as u32).to_le_bytes());
        bl.extend_from_slice(&(rb.len() as u32).to_le_bytes());
        bl.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        bl.extend_from_slice(&rb);
        bl.extend_from_slice(&pb);
        blobs.push(bl);
    }
    for bl in &blobs { out.extend_from_slice(&(bl.len() as u32).to_le_bytes()); }
    for bl in &blobs { out.extend_from_slice(bl); }
    let n_holes = t2.iter().filter(|r| r.has_hole != 0).count();
    eprintln!("  A08 dict={} B tbl={} B T1={} T2={} (holes={}) n_params={}",
        dict_bytes, tbl_bytes, t1.len(), t2.len(), n_holes, chunk_params.iter().map(|v| v.len()).sum::<usize>());
    out
}

fn expand_sym(sym: u16, t1: &[Vec<u8>], t2: &[T2Rule], base_t2: usize, params: &[u16], pp: &mut usize, out: &mut Vec<u8>) -> Result<(), &'static str> {
    let i = sym as usize;
    if i < 256 {
        out.push(sym as u8);
    } else if i < base_t2 {
        out.extend_from_slice(&t1[i - 256]);
    } else {
        let r = t2[i - base_t2];
        expand_sym(r.a, t1, t2, base_t2, params, pp, out)?;
        if r.has_hole != 0 {
            if *pp >= params.len() { return Err("hole param EOF"); }
            out.push(params[*pp] as u8);
            *pp += 1;
        }
        expand_sym(r.b, t1, t2, base_t2, params, pp, out)?;
    }
    Ok(())
}

fn decode_a08(arch: &[u8], threads: usize) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 12 || &arch[..4] != b"A08G" { return Err("bad A08G"); }
    let raw_len = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let mut pos = 8;
    let nt1 = u16::from_le_bytes(arch[pos..pos+2].try_into().unwrap()) as usize; pos += 2;
    let mut t1 = Vec::with_capacity(nt1);
    for _ in 0..nt1 { let l = arch[pos] as usize; pos += 1; t1.push(arch[pos..pos+l].to_vec()); pos += l; }
    let nt2 = u16::from_le_bytes(arch[pos..pos+2].try_into().unwrap()) as usize; pos += 2;
    let mut t2 = Vec::with_capacity(nt2);
    for _ in 0..nt2 {
        let a = u16::from_le_bytes(arch[pos..pos+2].try_into().unwrap());
        let b = u16::from_le_bytes(arch[pos+2..pos+4].try_into().unwrap());
        let has_hole = arch[pos+4]; pos += 5;
        t2.push(T2Rule { a, b, has_hole });
    }
    let base_t2 = 256 + nt1;
    let r_tbl = Rans14::deserialize(arch, &mut pos)?;
    let p_tbl = Rans14::deserialize(arch, &mut pos)?;
    let nc = u32::from_le_bytes(arch[pos..pos+4].try_into().unwrap()) as usize; pos += 4;
    let mut lens = Vec::with_capacity(nc);
    for _ in 0..nc { lens.push(u32::from_le_bytes(arch[pos..pos+4].try_into().unwrap()) as usize); pos += 4; }
    let mut slices = Vec::with_capacity(nc);
    for &l in &lens { slices.push(&arch[pos..pos+l]); pos += l; }

    let (t1r, t2r, rr, pr) = (&t1, &t2, &r_tbl, &p_tbl);
    let dec_c = |bl: &[u8]| -> Result<Vec<u8>, &'static str> {
        let ns = u32::from_le_bytes(bl[0..4].try_into().unwrap()) as usize;
        let np = u32::from_le_bytes(bl[4..8].try_into().unwrap()) as usize;
        let rl = u32::from_le_bytes(bl[8..12].try_into().unwrap()) as usize;
        let pl = u32::from_le_bytes(bl[12..16].try_into().unwrap()) as usize;
        let syms = rans14_dec(&bl[16..16+rl], ns, rr)?;
        let params = if np == 0 { Vec::new() } else { rans14_dec(&bl[16+rl..16+rl+pl], np, pr)? };
        let mut out = Vec::with_capacity(ns * 4);
        let mut pp = 0usize;
        for &s in &syms { expand_sym(s, t1r, t2r, base_t2, &params, &mut pp, &mut out)?; }
        Ok(out)
    };
    let outs: Vec<Result<Vec<u8>, &'static str>> = if threads == 1 || nc == 1 {
        slices.iter().map(|&s| dec_c(s)).collect()
    } else {
        thread::scope(|sc| {
            let hs: Vec<_> = slices.iter().map(|&s| sc.spawn(move || dec_c(s))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let mut out = Vec::with_capacity(raw_len);
    for r in outs { out.extend_from_slice(&r?); }
    if out.len() != raw_len { return Err("len mismatch"); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let holes = args[2] == "holes";
        let inp = fs::read(&args[3]).expect("read");
        let nc = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let out = encode_a08(&inp, holes, nc);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[4], &out).expect("write");
        eprintln!("ENC mode={} raw={} arch={} ({:.2}%) nc={} enc_ms={:.1}", args[2], inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, nc, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let th = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let t0 = Instant::now();
        let out = decode_a08(&inp, th).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
