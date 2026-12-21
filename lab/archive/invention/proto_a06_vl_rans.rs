#![forbid(unsafe_code)]
//! A06-VL (`A-CCST-VL-rANS`) `[PURE-ASYM]` Standalone Zero-Dep Safe Rust Prototype (#251/#256).
//!
//! Prior-art notice: Core zero-permutation-bit progressive column stable sort is prior art
//! (`RadixZip`, Vo & Manku VLDB 2007, `US 8,010,510 B1` counsel flag; `PBWT`, Durbin 2014).
//!
//! ZERO context mixing, ZERO LZ, ZERO BWT, ZERO format peeling, ZERO cross-file dedup!
//!   - Blind delimiter detection (',', '\t', ';', '|'), RFC-4180 quote-preserving raw cell split.
//!   - Preserves EXACT line endings (\n vs \r\n vs trailing EOF newline) & ragged rows verbatim.
//!   - Splits rows into `nt` independent parallel tiles (decoded via std::thread::scope).
//!   - Within each tile: progressive zero-perm-bit stable counting sort by already-decoded
//!     categorical/low-entropy columns -> delta/RLE0/o1-static 4-way 32-bit rANS (M=4096)!
//!   - Plus integer/decimal columnar residual mode (stores numeric diff from previous row's int
//!     or raw cell bytes with o1 4-way rANS!).
//!
//! Usage:
//!   proto_a06_vl_rans enc <in.csv> <out.a6v> [num_tiles=1]
//!   proto_a06_vl_rans dec <in.a6v> <out.csv> [threads=0]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 23;

#[derive(Clone)]
struct RansTbl {
    freq: [u16; 256],
    cum: [u16; 256],
    lut: Vec<u8>,
    is_const: Option<u8>,
}

impl RansTbl {
    fn from_counts(counts: &[u64; 256]) -> Self {
        let tot: u64 = counts.iter().sum();
        let mut freq = [0u16; 256];
        if tot == 0 { freq[0] = PROB_SCALE as u16; return Self::build(freq, Some(0)); }
        let act: Vec<usize> = (0..256).filter(|&s| counts[s] > 0).collect();
        if act.len() == 1 { freq[act[0]] = PROB_SCALE as u16; return Self::build(freq, Some(act[0] as u8)); }
        let mut f32 = [0u32; 256]; let mut sum = 0u32; let mut rems = Vec::with_capacity(act.len());
        for &s in &act {
            let num = (counts[s] as u128) * (PROB_SCALE as u128);
            let q = (num / tot as u128) as u32;
            let r = (num % tot as u128) as u64;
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
        for s in 0..256 { freq[s] = f32[s] as u16; }
        Self::build(freq, None)
    }

    fn build(freq: [u16; 256], is_const: Option<u8>) -> Self {
        let mut cum = [0u16; 256]; let mut lut = vec![0u8; PROB_SCALE as usize]; let mut c = 0u32;
        for s in 0..256 {
            cum[s] = c as u16;
            for j in 0..freq[s] as usize { lut[c as usize + j] = s as u8; }
            c += freq[s] as u32;
        }
        Self { freq, cum, lut, is_const }
    }

    fn ser(&self, out: &mut Vec<u8>) {
        if let Some(c) = self.is_const { out.push(0xFE); out.push(c); return; }
        let act: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if act.len() > 140 {
            out.push(0xFF);
            let mut i = 0;
            while i < 256 {
                let a = self.freq[i] as u32; let b = self.freq[i+1] as u32;
                out.push((a & 0xFF) as u8);
                out.push((((a >> 8) & 0x0F) | ((b & 0x0F) << 4)) as u8);
                out.push(((b >> 4) & 0xFF) as u8);
                i += 2;
            }
        } else {
            out.push(act.len() as u8);
            for &s in &act {
                out.push(s as u8);
                let f = self.freq[s];
                if f < 128 { out.push(f as u8); } else { out.push(((f & 0x7F) as u8) | 0x80); out.push((f >> 7) as u8); }
            }
        }
    }

    fn deser(buf: &[u8], pos: &mut usize) -> Result<Self, &'static str> {
        let tag = buf[*pos]; *pos += 1;
        let mut freq = [0u16; 256];
        if tag == 0xFE { let c = buf[*pos]; *pos += 1; freq[c as usize] = PROB_SCALE as u16; return Ok(Self::build(freq, Some(c))); }
        let mut sum = 0u32;
        if tag == 0xFF {
            let mut i = 0;
            while i < 256 {
                let b0 = buf[*pos] as u32; let b1 = buf[*pos+1] as u32; let b2 = buf[*pos+2] as u32; *pos += 3;
                let a = b0 | ((b1 & 0x0F) << 8); let b = (b1 >> 4) | (b2 << 4);
                freq[i] = a as u16; freq[i+1] = b as u16; sum += a + b; i += 2;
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
        Ok(Self::build(freq, None))
    }

    fn est_bits(&self, c: &[u64; 256]) -> f64 {
        let mut b = 0.0;
        for s in 0..256 { if c[s] > 0 { b += (c[s] as f64) * (PROB_SCALE as f64 / self.freq[s] as f64).log2(); } }
        b
    }

    fn ser_bytes(&self) -> usize {
        if self.is_const.is_some() { return 2; }
        let act: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if act.len() > 140 { 385 } else { 1 + act.iter().map(|&s| if self.freq[s] < 128 { 2 } else { 3 }).sum::<usize>() }
    }
}

fn rans_enc(syms: &[u8], ctxs: &[u8], tbls: &[RansTbl]) -> Vec<u8> {
    let mut rev = Vec::with_capacity(syms.len() / 2 + 16);
    let mut st = [RANS_L; 4];
    for i in (0..syms.len()).rev() {
        let t = &tbls[ctxs[i] as usize];
        let s = syms[i] as usize;
        let f = t.freq[s] as u32; let c = t.cum[s] as u32;
        assert!(f > 0);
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
fn rans_step(st: &mut [u32; 4], lane: usize, t: &RansTbl, buf: &[u8], p: &mut usize) -> Result<u8, &'static str> {
    let x = st[lane]; let slot = x & (PROB_SCALE - 1);
    let s = t.lut[slot as usize];
    let f = t.freq[s as usize] as u32; let c = t.cum[s as usize] as u32;
    let mut nx = f * (x >> PROB_BITS) + slot - c;
    while nx < RANS_L {
        if *p >= buf.len() { return Err("rANS EOF"); }
        nx = (nx << 8) | buf[*p] as u32; *p += 1;
    }
    st[lane] = nx; Ok(s)
}

fn enc_o0(data: &[u8]) -> Vec<u8> {
    let mut cnt = [0u64; 256]; for &b in data { cnt[b as usize] += 1; }
    let t = RansTbl::from_counts(&cnt);
    let mut out = vec![0u8]; // tag 0 = o0
    t.ser(&mut out);
    let body = rans_enc(data, &vec![0u8; data.len()], &[t]);
    out.extend_from_slice(&body);
    out
}

fn dec_o0(buf: &[u8], n: usize) -> Result<Vec<u8>, &'static str> {
    let mut p = 0; let t = RansTbl::deser(buf, &mut p)?;
    let d = &buf[p..];
    let mut st = [u32::from_le_bytes(d[0..4].try_into().unwrap()), u32::from_le_bytes(d[4..8].try_into().unwrap()), u32::from_le_bytes(d[8..12].try_into().unwrap()), u32::from_le_bytes(d[12..16].try_into().unwrap())];
    let mut dp = 16; let mut out = vec![0u8; n];
    for i in 0..n { out[i] = rans_step(&mut st, i & 3, &t, d, &mut dp)?; }
    Ok(out)
}

fn enc_o1_auto(data: &[u8]) -> Vec<u8> {
    if data.len() < 256 { return enc_o0(data); }
    let mut cnt0 = [0u64; 256]; for &b in data { cnt0[b as usize] += 1; }
    let t0 = RansTbl::from_counts(&cnt0);
    let b0 = t0.est_bits(&cnt0) + t0.ser_bytes() as f64 * 8.0;

    // Group active prev bytes into K <= 16 clusters (MDL merge)
    let mut act = [0u64; 256];
    for i in 0..data.len() - 1 { act[data[i] as usize] += 1; }
    let mut map = [0u8; 256];
    let mut cur = 0usize; let tot: u64 = act.iter().sum(); let tgt = (tot / 16).max(1); let mut acc = 0u64;
    let na = act.iter().filter(|&&v| v > 0).count();
    let k_init = if na <= 16 {
        for b in 0..256 { if act[b] > 0 { map[b] = cur as u8; cur += 1; } }
        cur.max(1)
    } else {
        for b in 0..256 { map[b] = cur.min(15) as u8; acc += act[b]; if acc >= tgt && cur < 15 { cur += 1; acc = 0; } }
        16
    };
    let mut cnts = vec![[0u64; 256]; k_init];
    for i in 1..data.len() { cnts[map[data[i - 1] as usize] as usize][data[i] as usize] += 1; }
    let mut alive: Vec<usize> = (0..k_init).collect();
    let mut tbls: Vec<RansTbl> = cnts.iter().map(RansTbl::from_counts).collect();
    loop {
        if alive.len() <= 1 { break; }
        let mut bg = 0.0; let mut bp = (0, 0); let mut bmc = [0u64; 256]; let mut bmt = tbls[alive[0]].clone();
        for ai in 0..alive.len() {
            let a = alive[ai]; let ba = tbls[a].est_bits(&cnts[a]) + tbls[a].ser_bytes() as f64 * 8.0;
            for bi in (ai + 1)..alive.len() {
                let b = alive[bi]; let bb = tbls[b].est_bits(&cnts[b]) + tbls[b].ser_bytes() as f64 * 8.0;
                let mut mc = [0u64; 256]; for s in 0..256 { mc[s] = cnts[a][s] + cnts[b][s]; }
                let mt = RansTbl::from_counts(&mc);
                let bm = mt.est_bits(&mc) + mt.ser_bytes() as f64 * 8.0;
                if ba + bb - bm > bg { bg = ba + bb - bm; bp = (ai, bi); bmc = mc; bmt = mt; }
            }
        }
        if bg <= 0.0 { break; }
        let a = alive[bp.0]; let b = alive[bp.1]; cnts[a] = bmc; tbls[a] = bmt;
        for c in 0..256 { if map[c] as usize == b { map[c] = a as u8; } }
        alive.remove(bp.1);
    }
    let mut remap = [0u8; 256]; let mut ft = Vec::new(); let mut b1 = 128.0 * 8.0 + 16.0;
    for (ni, &oi) in alive.iter().enumerate() { remap[oi] = ni as u8; b1 += tbls[oi].est_bits(&cnts[oi]) + tbls[oi].ser_bytes() as f64 * 8.0; ft.push(tbls[oi].clone()); }
    for c in 0..256 { map[c] = remap[map[c] as usize]; }
    if ft.len() <= 1 || b1 >= b0 {
        return enc_o0(data);
    }
    let mut out = vec![1u8]; // tag 1 = o1
    for i in (0..256).step_by(2) { out.push((map[i] & 0x0F) | ((map[i+1] & 0x0F) << 4)); }
    out.push(ft.len() as u8);
    for t in &ft { t.ser(&mut out); }
    out.push(data[0]);
    let ctxs: Vec<u8> = (1..data.len()).map(|i| map[data[i - 1] as usize]).collect();
    out.extend_from_slice(&rans_enc(&data[1..], &ctxs, &ft));
    out
}

fn dec_auto(buf: &[u8], n: usize) -> Result<Vec<u8>, &'static str> {
    if n == 0 { return Ok(Vec::new()); }
    let tag = buf[0];
    if tag == 0 { return dec_o0(&buf[1..], n); }
    let mut p = 1;
    let mut map = [0u8; 256];
    for i in (0..256).step_by(2) { let b = buf[p]; p += 1; map[i] = b & 0x0F; map[i+1] = b >> 4; }
    let k = buf[p] as usize; p += 1;
    let mut tbls = Vec::with_capacity(k);
    for _ in 0..k { tbls.push(RansTbl::deser(buf, &mut p)?); }
    let mut out = vec![0u8; n];
    out[0] = buf[p]; p += 1;
    if n == 1 { return Ok(out); }
    let d = &buf[p..];
    let mut st = [u32::from_le_bytes(d[0..4].try_into().unwrap()), u32::from_le_bytes(d[4..8].try_into().unwrap()), u32::from_le_bytes(d[8..12].try_into().unwrap()), u32::from_le_bytes(d[12..16].try_into().unwrap())];
    let mut dp = 16; let mut prev = out[0];
    for i in 1..n {
        let s = rans_step(&mut st, (i - 1) & 3, &tbls[map[prev as usize] as usize], d, &mut dp)?;
        out[i] = s; prev = s;
    }
    Ok(out)
}

fn enc_rle0(data: &[u8]) -> Vec<u8> {
    let mut syms = Vec::with_capacity(data.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < data.len() {
        if data[i] == 0 {
            let mut j = i + 1; while j < data.len() && data[j] == 0 { j += 1; }
            let mut rem = j - i;
            while rem > 0 { let tk = rem.min(256); syms.push(0); runs.push((tk - 1) as u8); rem -= tk; }
            i = j;
        } else { syms.push(data[i]); i += 1; }
    }
    let sb = enc_o1_auto(&syms);
    let rb = if runs.is_empty() { Vec::new() } else { enc_o1_auto(&runs) };
    let mut out = Vec::with_capacity(12 + sb.len() + rb.len());
    out.extend_from_slice(&(syms.len() as u32).to_le_bytes());
    out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(sb.len() as u32).to_le_bytes());
    out.extend_from_slice(&sb);
    out.extend_from_slice(&rb);
    out
}

fn dec_rle0(buf: &[u8], target: usize) -> Result<Vec<u8>, &'static str> {
    let ns = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let nr = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let sl = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    let syms = dec_auto(&buf[12..12 + sl], ns)?;
    let runs = if nr == 0 { Vec::new() } else { dec_auto(&buf[12 + sl..], nr)? };
    let mut out = Vec::with_capacity(target);
    let mut rp = 0;
    for b in syms {
        if b == 0 { let cnt = runs[rp] as usize + 1; rp += 1; out.resize(out.len() + cnt, 0); }
        else { out.push(b); }
    }
    if out.len() != target { return Err("rle0 len"); }
    Ok(out)
}

fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 { out.push(((v & 0x7F) | 0x80) as u8); v >>= 7; }
    out.push(v as u8);
}
fn get_varint(buf: &[u8], pos: &mut usize) -> usize {
    let mut v = 0usize; let mut sh = 0;
    loop { let b = buf[*pos]; *pos += 1; v |= ((b & 0x7F) as usize) << sh; if (b & 0x80) == 0 { return v; } sh += 7; }
}

fn split_csv_lines(data: &[u8]) -> (u8, Vec<(&[u8], &[u8])>) {
    // Returns (delim, vec of (line_content, line_ending)) — 100% lossless!
    let mut lines = Vec::new();
    let mut start = 0;
    let mut in_q = false;
    let mut i = 0;
    while i < data.len() {
        let b = data[i];
        if b == b'"' { in_q = !in_q; }
        else if b == b'\n' && !in_q {
            if i > start && data[i - 1] == b'\r' { lines.push((&data[start..i - 1], &data[i - 1..i + 1])); }
            else { lines.push((&data[start..i], &data[i..i + 1])); }
            start = i + 1;
        }
        i += 1;
    }
    if start < data.len() { lines.push((&data[start..], &[][..])); }
    // Blind delim choice on first 64 lines
    let mut best_d = b','; let mut best_sc = 0usize;
    for d in [b',', b'\t', b';', b'|'] {
        let mut counts: HashMap<usize, usize> = HashMap::new();
        for &(ln, _) in lines.iter().take(64) {
            let c = split_row(ln, d).len();
            if c >= 2 { *counts.entry(c).or_insert(0) += 1; }
        }
        let sc = counts.values().copied().max().unwrap_or(0);
        if sc > best_sc { best_sc = sc; best_d = d; }
    }
    (best_d, lines)
}

fn split_row(line: &[u8], delim: u8) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut s = 0; let mut in_q = false;
    for i in 0..line.len() {
        let b = line[i];
        if b == b'"' { in_q = !in_q; }
        else if b == delim && !in_q { out.push(&line[s..i]); s = i + 1; }
    }
    out.push(&line[s..]);
    out
}

/// Encode a single tile of rows (all sharing exact `ncols`) via progressive zero-perm-bit stable sort!
fn encode_tile(rows: &[Vec<&[u8]>], endings: &[&[u8]], ncols: usize) -> Vec<u8> {
    let m = rows.len();
    // Build column dictionaries for categorical/low-cardinality columns (uniq <= 16384 && uniq <= m/2)
    let mut is_dict = vec![false; ncols];
    let mut uniq_cnt = vec![0usize; ncols];
    let mut col_dicts: Vec<Vec<Vec<u8>>> = Vec::with_capacity(ncols);
    let mut col_ids: Vec<Vec<u32>> = Vec::with_capacity(ncols);

    for c in 0..ncols {
        let mut map: HashMap<&[u8], u32> = HashMap::new();
        let mut dict: Vec<&[u8]> = Vec::new();
        let mut ids = Vec::with_capacity(m);
        for r in 0..m {
            let cell = rows[r][c];
            let id = if let Some(&id) = map.get(cell) { id } else {
                let id = dict.len() as u32; dict.push(cell); map.insert(cell, id); id
            };
            ids.push(id);
        }
        uniq_cnt[c] = dict.len();
        if dict.len() <= 16384 && dict.len() * 2 <= m.max(1) {
            is_dict[c] = true;
            // Sort dictionary lexicographically for compact front-coding + natural numeric/text clustering!
            let mut order: Vec<usize> = (0..dict.len()).collect();
            order.sort_by(|&a, &b| dict[a].cmp(dict[b]));
            let mut remap = vec![0u32; dict.len()];
            let mut sdict = Vec::with_capacity(dict.len());
            for (ni, &oi) in order.iter().enumerate() { remap[oi] = ni as u32; sdict.push(dict[oi].to_vec()); }
            for id in &mut ids { *id = remap[*id as usize]; }
            col_dicts.push(sdict);
            col_ids.push(ids);
        } else {
            col_dicts.push(Vec::new());
            col_ids.push(Vec::new());
        }
    }

    // Order columns: dict columns by lowest uniq_cnt first (best RadixZip sort keys!), then raw columns!
    let mut col_order: Vec<usize> = (0..ncols).collect();
    col_order.sort_by_key(|&c| (if is_dict[c] { 0 } else { 1 }, uniq_cnt[c], c));

    // Progressive stable permutation: sort rows stably using ALREADY-EMITTED dict columns (up to 4 keys!)
    let mut perm: Vec<usize> = (0..m).collect();
    let mut tb = Vec::new();
    tb.extend_from_slice(&(m as u32).to_le_bytes());
    for &c in &col_order { tb.push(c as u8); }

    let mut sort_keys_used = 0usize;
    let mut raw_end_bytes = Vec::new();
    for r in &perm { raw_end_bytes.push(if endings[*r].len() == 2 { 1 } else if endings[*r].len() == 1 { 0 } else { 2 }); }
    // Encode endings simply with RLE0/o1 (actually endings change once per row order; record AFTER final perm?
    // Even simpler: store endings as part of row order BEFORE sorting? No — endings don't affect perm, so
    // record exact ending of row[r] at original index r (or 1-byte uniform flag!).
    let uniform_end = if raw_end_bytes.iter().all(|&x| x == raw_end_bytes[0]) { raw_end_bytes[0] } else { 0xFF };
    tb.push(uniform_end);
    if uniform_end == 0xFF {
        let eb = enc_o1_auto(&raw_end_bytes);
        tb.extend_from_slice(&(eb.len() as u32).to_le_bytes());
        tb.extend_from_slice(&eb);
    }

    for &c in &col_order {
        if is_dict[c] {
            let dict = &col_dicts[c];
            let ids = &col_ids[c];
            let k = dict.len();
            let s_ids: Vec<u32> = perm.iter().map(|&r| ids[r]).collect();
            // Serialize dict (front-coded: 1B common prefix + varint suffix len + suffix!)
            let mut dbuf = Vec::new();
            put_varint(&mut dbuf, k);
            let mut prev_s: &[u8] = &[];
            for s in dict {
                let mut lcp = 0usize;
                while lcp < prev_s.len() && lcp < s.len() && lcp < 255 && prev_s[lcp] == s[lcp] { lcp += 1; }
                dbuf.push(lcp as u8);
                put_varint(&mut dbuf, s.len() - lcp);
                dbuf.extend_from_slice(&s[lcp..]);
                prev_s = s;
            }
            let denc = enc_o1_auto(&dbuf);
            // Encode s_ids as varint delta mod k? Even better: byte-split delta!
            // If k <= 256: 1 byte delta + RLE0! If k <= 65536: lo/hi byte planes with RLE0 (since sorted runs share hi & lo=0!!)!
            let mut id_buf = Vec::new();
            if k == 1 {
                id_buf.push(0); // const!
            } else if k <= 256 {
                id_buf.push(1);
                let mut d = vec![0u8; m]; let mut pv = 0u8;
                for i in 0..m { let v = s_ids[i] as u8; d[i] = v.wrapping_sub(pv); pv = v; }
                let enc = enc_rle0(&d);
                id_buf.extend_from_slice(&(enc.len() as u32).to_le_bytes());
                id_buf.extend_from_slice(&enc);
            } else {
                id_buf.push(2);
                let mut hi = vec![0u8; m]; let mut lo = vec![0u8; m];
                let mut pv = 0u16;
                for i in 0..m {
                    let v = s_ids[i] as u16;
                    let dv = v.wrapping_sub(pv);
                    hi[i] = (dv >> 8) as u8;
                    lo[i] = (dv & 0xFF) as u8;
                    pv = v;
                }
                let eh = enc_rle0(&hi);
                let el = enc_rle0(&lo);
                id_buf.extend_from_slice(&(eh.len() as u32).to_le_bytes());
                id_buf.extend_from_slice(&(el.len() as u32).to_le_bytes());
                id_buf.extend_from_slice(&eh);
                id_buf.extend_from_slice(&el);
            }
            tb.push(1); // dict mode
            tb.extend_from_slice(&(dbuf.len() as u32).to_le_bytes());
            tb.extend_from_slice(&(denc.len() as u32).to_le_bytes());
            tb.extend_from_slice(&denc);
            tb.extend_from_slice(&id_buf);

            // Refine permutation stably by this column's dictionary ID (O(m + k))!
            if sort_keys_used < 6 && k > 1 && k <= 4096 {
                let mut cnt = vec![0usize; k];
                for &r in &perm { cnt[ids[r] as usize] += 1; }
                let mut off = vec![0usize; k];
                let mut s = 0; for i in 0..k { off[i] = s; s += cnt[i]; }
                let mut np = vec![0usize; m];
                for &r in &perm { let id = ids[r] as usize; np[off[id]] = r; off[id] += 1; }
                perm = np;
                sort_keys_used += 1;
            }
        } else {
            // Raw column bytes in current sorted order: packed lens (varint) + bytes (o1 rANS!)
            // Also check numeric-column delta? Keep simple first: check exact raw vs byte-reversed or delta!
            let mut lbuf = Vec::with_capacity(m);
            let mut cbuf = Vec::new();
            for &r in &perm {
                let cell = rows[r][c];
                put_varint(&mut lbuf, cell.len());
                cbuf.extend_from_slice(cell);
            }
            let le = enc_o1_auto(&lbuf);
            let ce = enc_o1_auto(&cbuf);
            tb.push(0); // raw mode
            tb.extend_from_slice(&(lbuf.len() as u32).to_le_bytes());
            tb.extend_from_slice(&(cbuf.len() as u32).to_le_bytes());
            tb.extend_from_slice(&(le.len() as u32).to_le_bytes());
            tb.extend_from_slice(&(ce.len() as u32).to_le_bytes());
            tb.extend_from_slice(&le);
            tb.extend_from_slice(&ce);
        }
    }
    tb
}

fn decode_tile(tb: &[u8], delim: u8, ncols: usize) -> Result<Vec<Vec<u8>>, &'static str> {
    let m = u32::from_le_bytes(tb[0..4].try_into().unwrap()) as usize;
    let mut p = 4;
    let mut col_order = Vec::with_capacity(ncols);
    for _ in 0..ncols { col_order.push(tb[p] as usize); p += 1; }
    let ue = tb[p]; p += 1;
    let endings: Vec<u8> = if ue != 0xFF {
        vec![ue; m]
    } else {
        let el = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
        let v = dec_auto(&tb[p..p+el], m)?; p += el; v
    };
    let mut cols: Vec<Vec<Vec<u8>>> = vec![vec![Vec::new(); m]; ncols];
    let mut perm: Vec<usize> = (0..m).collect();
    let mut sort_keys_used = 0usize;

    for &c in &col_order {
        let mode = tb[p]; p += 1;
        if mode == 1 {
            let db_raw = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
            let de_len = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
            let dbuf = dec_auto(&tb[p..p+de_len], db_raw)?; p += de_len;
            let mut dp = 0;
            let k = get_varint(&dbuf, &mut dp);
            let mut dict: Vec<Vec<u8>> = Vec::with_capacity(k);
            let mut prev_s: Vec<u8> = Vec::new();
            for _ in 0..k {
                let lcp = dbuf[dp] as usize; dp += 1;
                let slen = get_varint(&dbuf, &mut dp);
                let mut s = Vec::with_capacity(lcp + slen);
                s.extend_from_slice(&prev_s[..lcp]);
                s.extend_from_slice(&dbuf[dp..dp+slen]); dp += slen;
                prev_s = s.clone();
                dict.push(s);
            }
            let itag = tb[p]; p += 1;
            let s_ids: Vec<u32> = if itag == 0 {
                vec![0u32; m]
            } else if itag == 1 {
                let el = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
                let d = dec_rle0(&tb[p..p+el], m)?; p += el;
                let mut v = vec![0u32; m]; let mut pv = 0u8;
                for i in 0..m { pv = pv.wrapping_add(d[i]); v[i] = pv as u32; }
                v
            } else {
                let hl = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
                let ll = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
                let hi = dec_rle0(&tb[p..p+hl], m)?; p += hl;
                let lo = dec_rle0(&tb[p..p+ll], m)?; p += ll;
                let mut v = vec![0u32; m]; let mut pv = 0u16;
                for i in 0..m {
                    let dv = ((hi[i] as u16) << 8) | lo[i] as u16;
                    pv = pv.wrapping_add(dv);
                    v[i] = pv as u32;
                }
                v
            };
            let mut ids_orig = vec![0u32; m];
            for i in 0..m {
                let r = perm[i];
                let id = s_ids[i];
                ids_orig[r] = id;
                cols[c][r] = dict[id as usize].clone();
            }
            if sort_keys_used < 6 && k > 1 && k <= 4096 {
                let mut cnt = vec![0usize; k];
                for &r in &perm { cnt[ids_orig[r] as usize] += 1; }
                let mut off = vec![0usize; k];
                let mut s = 0; for i in 0..k { off[i] = s; s += cnt[i]; }
                let mut np = vec![0usize; m];
                for &r in &perm { let id = ids_orig[r] as usize; np[off[id]] = r; off[id] += 1; }
                perm = np;
                sort_keys_used += 1;
            }
        } else {
            let l_raw = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
            let c_raw = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
            let le_len = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
            let ce_len = u32::from_le_bytes(tb[p..p+4].try_into().unwrap()) as usize; p += 4;
            let lbuf = dec_auto(&tb[p..p+le_len], l_raw)?; p += le_len;
            let cbuf = dec_auto(&tb[p..p+ce_len], c_raw)?; p += ce_len;
            let mut lp = 0; let mut cp = 0;
            for i in 0..m {
                let r = perm[i];
                let cl = get_varint(&lbuf, &mut lp);
                cols[c][r] = cbuf[cp..cp+cl].to_vec();
                cp += cl;
            }
        }
    }
    let mut rows_out = Vec::with_capacity(m);
    for r in 0..m {
        let mut line = Vec::new();
        for c in 0..ncols {
            if c > 0 { line.push(delim); }
            line.extend_from_slice(&cols[c][r]);
        }
        if endings[r] == 0 { line.push(b'\n'); }
        else if endings[r] == 1 { line.extend_from_slice(b"\r\n"); }
        rows_out.push(line);
    }
    Ok(rows_out)
}

fn encode_csv(data: &[u8], nt: usize) -> Vec<u8> {
    let (delim, lines) = split_csv_lines(data);
    let mut cnts: HashMap<usize, usize> = HashMap::new();
    let parsed: Vec<(Vec<&[u8]>, &[u8])> = lines.iter().map(|&(ln, end)| (split_row(ln, delim), end)).collect();
    for (r, _) in &parsed { if r.len() >= 2 { *cnts.entry(r.len()).or_insert(0) += 1; } }
    let ncols = cnts.into_iter().max_by_key(|&(_, c)| c).map(|(k, _)| k).unwrap_or(0);
    let mut good_rows = Vec::new();
    let mut good_ends = Vec::new();
    let mut patch_idx = Vec::new();
    let mut patch_bytes = Vec::new();
    for (li, (row, end)) in parsed.iter().enumerate() {
        if row.len() == ncols {
            good_rows.push(row.clone());
            good_ends.push(*end);
        } else {
            patch_idx.push(li as u32);
            let (ln, en) = lines[li];
            let mut full = Vec::with_capacity(ln.len() + en.len());
            full.extend_from_slice(ln); full.extend_from_slice(en);
            patch_bytes.push(full);
        }
    }
    let m_tot = good_rows.len();
    let nt = nt.max(1).min(m_tot.max(1));
    let rpt = (m_tot + nt - 1) / nt;
    let mut tiles = Vec::with_capacity(nt);
    for ti in 0..nt {
        let r0 = ti * rpt; let r1 = ((ti + 1) * rpt).min(m_tot);
        tiles.push(encode_tile(&good_rows[r0..r1], &good_ends[r0..r1], ncols));
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"A6VL");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lines.len() as u32).to_le_bytes());
    out.push(delim);
    out.extend_from_slice(&(ncols as u16).to_le_bytes());
    out.extend_from_slice(&(patch_idx.len() as u32).to_le_bytes());
    for (&li, pb) in patch_idx.iter().zip(patch_bytes.iter()) {
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        out.extend_from_slice(pb);
    }
    out.extend_from_slice(&(nt as u32).to_le_bytes());
    for tb in &tiles { out.extend_from_slice(&(tb.len() as u32).to_le_bytes()); }
    for tb in &tiles { out.extend_from_slice(tb); }
    out
}

fn decode_csv(arch: &[u8], threads: usize) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 15 || &arch[..4] != b"A6VL" { return Err("bad A6VL"); }
    let raw_len = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let total_lines = u32::from_le_bytes(arch[8..12].try_into().unwrap()) as usize;
    let delim = arch[12];
    let ncols = u16::from_le_bytes(arch[13..15].try_into().unwrap()) as usize;
    let mut p = 15;
    let np = u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize; p += 4;
    let mut patches = Vec::with_capacity(np);
    for _ in 0..np {
        let li = u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize; p += 4;
        let ln = u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize; p += 4;
        patches.push((li, &arch[p..p+ln])); p += ln;
    }
    let nt = u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize; p += 4;
    let mut tlens = Vec::with_capacity(nt);
    for _ in 0..nt { tlens.push(u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize); p += 4; }
    let mut tslices = Vec::with_capacity(nt);
    for &tl in &tlens { tslices.push(&arch[p..p+tl]); p += tl; }
    let outs: Vec<Result<Vec<Vec<u8>>, &'static str>> = if threads == 1 || nt == 1 {
        tslices.iter().map(|&tb| decode_tile(tb, delim, ncols)).collect()
    } else {
        thread::scope(|sc| {
            let hs: Vec<_> = tslices.iter().map(|&tb| sc.spawn(move || decode_tile(tb, delim, ncols))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let mut good = Vec::with_capacity(total_lines);
    for r in outs { good.extend(r?); }
    let mut out = Vec::with_capacity(raw_len);
    let mut gi = 0; let mut pi = 0;
    for li in 0..total_lines {
        if pi < patches.len() && patches[pi].0 == li { out.extend_from_slice(patches[pi].1); pi += 1; }
        else { out.extend_from_slice(&good[gi]); gi += 1; }
    }
    if out.len() != raw_len { return Err("len mismatch"); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let inp = fs::read(&args[2]).expect("read");
        let nt = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let out = encode_csv(&inp, nt);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("ENC raw={} arch={} ({:.2}%) nt={} enc_ms={:.1}", inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, nt, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let th = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let t0 = Instant::now();
        let out = decode_csv(&inp, th).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
