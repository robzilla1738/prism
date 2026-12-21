#![forbid(unsafe_code)]
//! A05 (`MR-BWT-Par`) Standalone Zero-Dep Safe Rust Prototype (#251/#255/#256).
//!
//! Tests whether L1d/L2-resident micro-BWT tiles (len <= 65536, storing `len-1` as u16 per #255!)
//! + shared cross-tile static 4-way rANS context buckets (ZERO adaptive CM!) + parallel tile decode
//! can close the gap to `ZPAQ`/`PAQ8PX`/`cmix` on `16 KB`–`1 MB` text/code while decoding FASTER
//! than `7zz`!
//!
//! Clean modes for ablation:
//!   - `bwt_mtf_rle` : BWT -> MTF -> zero-run RLE (0=RUNA, 1=RUNB bzip2-style!) -> static 4-way rANS
//!   - `bwt_ctx`     : BWT -> shared K<=16-bucket static rANS conditioned on preceding `F` symbol!
//!   - `bwt_both`    : picks best per archive!
//!
//! Usage:
//!   proto_a05_mrbwt enc <mtf|ctx> <in> <out.a05> [tile_size=16384]
//!   proto_a05_mrbwt dec <in.a05> <out> [threads=0]

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 23;

#[derive(Clone)]
struct RansTbl { freq: [u16; 256], cum: [u16; 256], lut: Vec<u8>, is_const: Option<u8> }
impl RansTbl {
    fn from_counts(counts: &[u64; 256]) -> Self {
        let mut freq = [0u16; 256];
        let tot: u64 = counts.iter().sum();
        if tot == 0 { freq[0] = PROB_SCALE as u16; return Self::build(freq, Some(0)); }
        let act: Vec<usize> = (0..256).filter(|&s| counts[s] > 0).collect();
        if act.len() == 1 { freq[act[0]] = PROB_SCALE as u16; return Self::build(freq, Some(act[0] as u8)); }
        let mut f32 = [0u32; 256]; let mut sum = 0u32; let mut rems = Vec::with_capacity(act.len());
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
        for s in 0..256 { freq[s] = f32[s] as u16; }
        Self::build(freq, None)
    }
    fn build(freq: [u16; 256], is_const: Option<u8>) -> Self {
        let mut cum = [0u16; 256]; let mut lut = vec![0u8; PROB_SCALE as usize]; let mut c = 0u32;
        for s in 0..256 { cum[s] = c as u16; for j in 0..freq[s] as usize { lut[c as usize + j] = s as u8; } c += freq[s] as u32; }
        Self { freq, cum, lut, is_const }
    }
    fn est_bits(&self, c: &[u64; 256]) -> f64 {
        let mut b = 0.0; for s in 0..256 { if c[s] > 0 { b += (c[s] as f64) * (PROB_SCALE as f64 / self.freq[s] as f64).log2(); } } b
    }
    fn ser_bytes(&self) -> usize {
        if self.is_const.is_some() { return 2; }
        let act: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if act.len() > 140 { 385 } else { 1 + act.iter().map(|&s| if self.freq[s] < 128 { 2 } else { 3 }).sum::<usize>() }
    }
    fn ser(&self, out: &mut Vec<u8>) {
        if let Some(c) = self.is_const { out.push(0xFE); out.push(c); return; }
        let act: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if act.len() > 140 {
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
    fn deser(buf: &[u8], pos: &mut usize) -> Result<Self, &'static str> {
        let tag = buf[*pos]; *pos += 1; let mut freq = [0u16; 256];
        if tag == 0xFE { let c = buf[*pos]; *pos += 1; freq[c as usize] = PROB_SCALE as u16; return Ok(Self::build(freq, Some(c))); }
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
        Ok(Self::build(freq, None))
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

/// Fast safe cyclic BWT via prefix-doubling suffix sort for n <= 65536 (encoder only!).
fn bwt_encode(data: &[u8]) -> (Vec<u8>, u16) {
    let n = data.len();
    if n <= 1 { return (data.to_vec(), 0); }
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<u32> = data.iter().map(|&b| b as u32).collect();
    let mut tmp = vec![0u32; n];
    let mut k = 1usize;
    while k < n {
        let rk = &rank;
        sa.sort_unstable_by_key(|&i| (rk[i], rk[(i + k) % n]));
        tmp[sa[0]] = 0;
        let mut classes = 1u32;
        for i in 1..n {
            let a = sa[i - 1]; let b = sa[i];
            if rk[a] != rk[b] || rk[(a + k) % n] != rk[(b + k) % n] { classes += 1; }
            tmp[b] = classes - 1;
        }
        rank.copy_from_slice(&tmp);
        if classes as usize == n { break; }
        k <<= 1;
    }
    let mut l_col = vec![0u8; n];
    let mut primary = 0u16;
    for (i, &pos) in sa.iter().enumerate() {
        l_col[i] = data[(pos + n - 1) % n];
        if pos == 0 { primary = i as u16; }
    }
    (l_col, primary)
}

/// Cache-friendly u16 LF inverse BWT for n <= 65536 (LF fits in 128 KiB L2, 32 KiB L1d at 16 KiB tiles!).
fn bwt_decode_u16(l_col: &[u8], primary: u16) -> Vec<u8> {
    let n = l_col.len();
    if n <= 1 { return l_col.to_vec(); }
    let mut cnt = [0u32; 256];
    for &b in l_col { cnt[b as usize] += 1; }
    let mut base = [0u32; 256]; let mut s = 0u32;
    for b in 0..256 { base[b] = s; s += cnt[b]; }
    // LF[i] maps row i in F-sorted order to row of L[i] in F! (Exact standard reverse walk!)
    let mut lf = vec![0u16; n];
    for i in 0..n {
        let b = l_col[i] as usize;
        lf[i] = base[b] as u16;
        base[b] += 1;
    }
    let mut out = vec![0u8; n];
    let mut idx = primary as usize;
    for pos in (0..n).rev() {
        out[pos] = l_col[idx];
        idx = lf[idx] as usize;
    }
    out
}

/// BWT -> MTF -> Zero-run binary encoding (0=RUNA, 1=RUNB, 2..255=mtf+1, with 256 escape? Keep byte alphabet:
/// 0=RUNA, 1=RUNB, 2..255=val+1 for 1..253, 255=esc+raw! Wait: simpler & lossless: standard bzip2 uses 257;
/// we pack 0=RUNA, 1=RUNB, 2..=255 -> mtf 1..=254, and store mtf==255 as (255, 255) — rare!)
fn mtf_zerorun_enc(l_col: &[u8]) -> Vec<u8> {
    let mut mtf: Vec<u8> = (0..=255).collect();
    let mut out = Vec::with_capacity(l_col.len());
    let mut zrun = 0usize;
    let flush_z = |mut zr: usize, dst: &mut Vec<u8>| {
        while zr > 0 {
            if (zr & 1) == 1 { dst.push(0); zr = (zr - 1) >> 1; }
            else { dst.push(1); zr = (zr - 2) >> 1; }
        }
    };
    for &b in l_col {
        let mut idx = 0usize;
        while mtf[idx] != b { idx += 1; }
        if idx == 0 {
            zrun += 1;
        } else {
            flush_z(zrun, &mut out);
            zrun = 0;
            // Move to front
            mtf.copy_within(0..idx, 1);
            mtf[0] = b;
            if idx < 254 { out.push((idx + 1) as u8); }
            else { out.push(255); out.push(idx as u8); }
        }
    }
    flush_z(zrun, &mut out);
    out
}

fn mtf_zerorun_dec(src: &[u8], n: usize) -> Result<Vec<u8>, &'static str> {
    let mut mtf: Vec<u8> = (0..=255).collect();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < src.len() {
        let s = src[i]; i += 1;
        if s == 0 || s == 1 {
            let mut z = 0usize; let mut mult = 1usize;
            let mut cur = s;
            loop {
                z += if cur == 0 { mult } else { 2 * mult };
                mult <<= 1;
                if i < src.len() && (src[i] == 0 || src[i] == 1) { cur = src[i]; i += 1; }
                else { break; }
            }
            out.resize(out.len() + z, mtf[0]);
        } else {
            let idx = if s == 255 {
                if i >= src.len() { return Err("MTF esc EOF"); }
                let v = src[i] as usize; i += 1; v
            } else { (s - 1) as usize };
            let b = mtf[idx];
            mtf.copy_within(0..idx, 1);
            mtf[0] = b;
            out.push(b);
        }
    }
    if out.len() != n { return Err("MTF len mismatch"); }
    Ok(out)
}

fn build_clusters(ctx: &[u8], syms: &[u8], max_k: usize) -> ([u8; 256], Vec<RansTbl>) {
    let mut act = [0u64; 256]; for &c in ctx { act[c as usize] += 1; }
    let mut map = [0u8; 256]; let mut cur = 0usize;
    let na = act.iter().filter(|&&v| v > 0).count();
    let k_init = if na <= max_k {
        for b in 0..256 { if act[b] > 0 { map[b] = cur as u8; cur += 1; } }
        cur.max(1)
    } else {
        let tot: u64 = act.iter().sum(); let tgt = (tot / max_k as u64).max(1); let mut acc = 0u64;
        for b in 0..256 { map[b] = cur.min(max_k - 1) as u8; acc += act[b]; if acc >= tgt && cur + 1 < max_k { cur += 1; acc = 0; } }
        max_k
    };
    let mut cnts = vec![[0u64; 256]; k_init];
    for i in 0..syms.len() { cnts[map[ctx[i] as usize] as usize][syms[i] as usize] += 1; }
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
    let mut remap = [0u8; 256]; let mut ft = Vec::new();
    for (ni, &oi) in alive.iter().enumerate() { remap[oi] = ni as u8; ft.push(tbls[oi].clone()); }
    for c in 0..256 { map[c] = remap[map[c] as usize]; }
    (map, ft)
}

fn encode_a05(data: &[u8], use_ctx: bool, tile_sz: usize) -> Vec<u8> {
    let ts = tile_sz.clamp(256, 65536);
    let nt = (data.len() + ts - 1) / ts;
    // BWT encode all tiles in parallel!
    let bwt_tiles: Vec<(Vec<u8>, u16)> = thread::scope(|sc| {
        let hs: Vec<_> = (0..nt).map(|i| {
            let sl = &data[i * ts .. ((i + 1) * ts).min(data.len())];
            sc.spawn(move || bwt_encode(sl))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let streams: Vec<Vec<u8>> = bwt_tiles.iter().map(|(l, _)| mtf_zerorun_enc(l)).collect();
    let mut all_ctx = Vec::new(); let mut all_sym = Vec::new();
    if use_ctx {
        for st in &streams {
            if st.len() > 1 {
                // Simple order-1 context on MTF+RUN stream (zero-run state vs small vs large MTF rank!)
                for i in 1..st.len() { all_ctx.push(st[i - 1]); all_sym.push(st[i]); }
            }
        }
    } else {
        for st in &streams { all_sym.extend_from_slice(st); }
    }
    let (map, tbls) = if use_ctx && !all_ctx.is_empty() {
        build_clusters(&all_ctx, &all_sym, 16)
    } else {
        let mut cnt = [0u64; 256]; for &b in &all_sym { cnt[b as usize] += 1; }
        ([0u8; 256], vec![RansTbl::from_counts(&cnt)])
    };
    let mut out = Vec::new();
    out.extend_from_slice(b"A05B");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.push(if use_ctx && tbls.len() > 1 { 1 } else { 0 });
    if tbls.len() > 1 && use_ctx {
        for i in (0..256).step_by(2) { out.push((map[i] & 0x0F) | ((map[i+1] & 0x0F) << 4)); }
        out.push(tbls.len() as u8);
        for t in &tbls { t.ser(&mut out); }
    } else {
        tbls[0].ser(&mut out);
    }
    out.extend_from_slice(&(nt as u32).to_le_bytes());
    let mut blobs = Vec::with_capacity(nt);
    for (ti, st) in streams.iter().enumerate() {
        let n_orig = ((ti + 1) * ts).min(data.len()) - ti * ts;
        let prim = bwt_tiles[ti].1;
        let enc = if use_ctx && tbls.len() > 1 {
            let mut v = vec![st[0]];
            if st.len() > 1 {
                let ctx: Vec<u8> = (1..st.len()).map(|i| map[st[i - 1] as usize]).collect();
                v.extend_from_slice(&rans_enc(&st[1..], &ctx, &tbls));
            }
            v
        } else {
            rans_enc(st, &vec![0u8; st.len()], &tbls)
        };
        let mut bl = Vec::with_capacity(12 + enc.len());
        // Per #255: store `len - 1` as u16 so tile=65536 never overflows!
        bl.extend_from_slice(&((n_orig - 1) as u16).to_le_bytes());
        bl.extend_from_slice(&prim.to_le_bytes());
        bl.extend_from_slice(&(st.len() as u32).to_le_bytes());
        bl.extend_from_slice(&(enc.len() as u32).to_le_bytes());
        bl.extend_from_slice(&enc);
        blobs.push(bl);
    }
    for bl in &blobs { out.extend_from_slice(&(bl.len() as u32).to_le_bytes()); }
    for bl in &blobs { out.extend_from_slice(bl); }
    eprintln!("  A05 K={} tiles={} tbl_hdr={} B", tbls.len(), nt, tbls.iter().map(|t| t.ser_bytes()).sum::<usize>());
    out
}

fn decode_a05(arch: &[u8], threads: usize) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 12 || &arch[..4] != b"A05B" { return Err("bad A05B"); }
    let raw_len = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let mode = arch[8]; let mut p = 9;
    let mut map = [0u8; 256]; let mut tbls = Vec::new();
    if mode == 1 {
        for i in (0..256).step_by(2) { let b = arch[p]; p += 1; map[i] = b & 0x0F; map[i+1] = b >> 4; }
        let k = arch[p] as usize; p += 1;
        for _ in 0..k { tbls.push(RansTbl::deser(arch, &mut p)?); }
    } else {
        tbls.push(RansTbl::deser(arch, &mut p)?);
    }
    let nt = u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize; p += 4;
    let mut lens = Vec::with_capacity(nt);
    for _ in 0..nt { lens.push(u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize); p += 4; }
    let mut slices = Vec::with_capacity(nt);
    for &l in &lens { slices.push(&arch[p..p+l]); p += l; }
    let (mr, tr) = (&map, &tbls);
    let dec_t = |bl: &[u8]| -> Result<Vec<u8>, &'static str> {
        let n_orig = u16::from_le_bytes(bl[0..2].try_into().unwrap()) as usize + 1;
        let prim = u16::from_le_bytes(bl[2..4].try_into().unwrap());
        let ns = u32::from_le_bytes(bl[4..8].try_into().unwrap()) as usize;
        let el = u32::from_le_bytes(bl[8..12].try_into().unwrap()) as usize;
        let ed = &bl[12..12 + el];
        let mut st = vec![0u8; ns];
        if mode == 1 {
            st[0] = ed[0];
            if ns > 1 {
                let d2 = &ed[1..];
                let mut rs = [u32::from_le_bytes(d2[0..4].try_into().unwrap()), u32::from_le_bytes(d2[4..8].try_into().unwrap()), u32::from_le_bytes(d2[8..12].try_into().unwrap()), u32::from_le_bytes(d2[12..16].try_into().unwrap())];
                let mut rp = 16; let mut prev = st[0];
                for i in 1..ns { let s = rans_step(&mut rs, (i - 1) & 3, &tr[mr[prev as usize] as usize], d2, &mut rp)?; st[i] = s; prev = s; }
            }
        } else {
            let mut rs = [u32::from_le_bytes(ed[0..4].try_into().unwrap()), u32::from_le_bytes(ed[4..8].try_into().unwrap()), u32::from_le_bytes(ed[8..12].try_into().unwrap()), u32::from_le_bytes(ed[12..16].try_into().unwrap())];
            let mut rp = 16;
            for i in 0..ns { st[i] = rans_step(&mut rs, i & 3, &tr[0], ed, &mut rp)?; }
        }
        let l_col = mtf_zerorun_dec(&st, n_orig)?;
        Ok(bwt_decode_u16(&l_col, prim))
    };
    let outs: Vec<Result<Vec<u8>, &'static str>> = if threads == 1 || nt == 1 {
        slices.iter().map(|&s| dec_t(s)).collect()
    } else {
        thread::scope(|sc| {
            let hs: Vec<_> = slices.iter().map(|&s| sc.spawn(move || dec_t(s))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let mut out = Vec::with_capacity(raw_len);
    for r in outs { out.extend_from_slice(&r?); }
    if out.len() != raw_len { return Err("a05 len mismatch"); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let use_ctx = args[2] == "ctx";
        let inp = fs::read(&args[3]).expect("read");
        let ts = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16384);
        let t0 = Instant::now();
        let out = encode_a05(&inp, use_ctx, ts);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[4], &out).expect("write");
        eprintln!("ENC mode={} ts={} raw={} arch={} ({:.2}%) enc_ms={:.1}", args[2], ts, inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let th = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let t0 = Instant::now();
        let out = decode_a05(&inp, th).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
